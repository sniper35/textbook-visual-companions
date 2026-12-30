"""Runnable multi-device JAX sharding examples for Austin et al., Chapter 3.

Runs locally on Apple M3 Max arm64 using 8 virtual XLA CPU devices (no physical
TPU ICI hardware). Verifies named-axis sharding, XLA SPMD collective insertion,
all four sharded matrix multiplication cases, the four core communication
primitives, and AllGather/ReduceScatter reverse-mode VJP duality.
"""

from __future__ import annotations

import os
import statistics
import time

# Expose 8 virtual XLA CPU devices before importing JAX.
if "--xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    existing = os.environ.get("XLA_FLAGS", "").strip()
    os.environ["XLA_FLAGS"] = (existing + " --xla_force_host_platform_device_count=8").strip()

import jax
import jax.numpy as jnp
import jax.sharding as shd
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


# [region: sharding_intro]
def run_sharding_intro() -> dict[str, object]:
    """Section 3.1.2 example: 4x2 mesh, NamedSharding, and XLA SPMD einsum."""
    assert len(jax.devices()) == 8
    mesh = Mesh(np.array(jax.devices()).reshape(4, 2), axis_names=("X", "Y"))

    def sharding(*axes: str | None) -> NamedSharding:
        return NamedSharding(mesh, P(*axes))

    key = jax.random.PRNGKey(301)
    k1, k2 = jax.random.split(key)
    A_host = jax.random.normal(k1, (8, 256), dtype=jnp.bfloat16)
    B_host = jax.random.normal(k2, (256, 512), dtype=jnp.bfloat16)

    # A[B_X, D_Y] has local shape (2, 128); B[D, F_Y] has local shape (256, 256).
    A = jax.device_put(A_host, sharding("X", "Y"))
    B = jax.device_put(B_host, sharding(None, "Y"))

    compiled = (
        jax.jit(
            lambda a, b: jnp.einsum("BD,DF->BF", a, b),
            out_shardings=sharding("X", "Y"),
        )
        .lower(A, B)
        .compile()
    )
    Y = compiled(A, B)
    Y_ref = jnp.einsum("BD,DF->BF", A_host, B_host)
    max_err = float(jnp.max(jnp.abs(Y.astype(jnp.float32) - Y_ref.astype(jnp.float32))))

    hlo_collectives = [
        line.strip()
        for line in compiled.as_text().splitlines()
        if "all-gather(" in line or "all-reduce(" in line or "reduce-scatter(" in line
    ]
    return {
        "A_global": A.shape,
        "A_local": A.addressable_shards[0].data.shape,
        "B_global": B.shape,
        "B_local": B.addressable_shards[0].data.shape,
        "Y_global": Y.shape,
        "Y_local": Y.addressable_shards[0].data.shape,
        "max_abs_err": max_err,
        "hlo_collective_count": len(hlo_collectives),
        "has_all_gather": any("all-gather(" in ln for ln in hlo_collectives),
    }
# [end]


# [region: four_cases]
def run_four_matmul_cases() -> dict[str, dict[str, float | tuple[int, int]]]:
    """Explicit shard_map implementations of all four Section 3.2 matmul cases."""
    mesh = Mesh(np.array(jax.devices()).reshape(4, 2), axis_names=("X", "Y"))
    S = lambda *axes: NamedSharding(mesh, P(*axes))

    key = jax.random.PRNGKey(302)
    k1, k2 = jax.random.split(key)
    I, J, K = 64, 128, 96
    A_ref = jax.random.normal(k1, (I, J), dtype=jnp.float32)
    B_ref = jax.random.normal(k2, (J, K), dtype=jnp.float32)
    C_ref = A_ref @ B_ref
    c_norm = float(jnp.linalg.norm(C_ref))

    # Case 1: A[I_X, J] . B[J, K_Y] -> C[I_X, K_Y] (zero communication).
    @jax.shard_map(
        mesh=mesh,
        in_specs=(P("X", None), P(None, "Y")),
        out_specs=P("X", "Y"),
        check_vma=False,
    )
    def case1(a_loc, b_loc):
        return a_loc @ b_loc

    # Case 2: A[I, J_X] . B[J, K] -> C[I, K] via AllGather_X(A).
    @jax.shard_map(
        mesh=mesh,
        in_specs=(P(None, "X"), P(None, None)),
        out_specs=P(None, None),
        check_vma=False,
    )
    def case2(a_loc, b_loc):
        a_full = jax.lax.all_gather(a_loc, "X", axis=1, tiled=True)
        return a_full @ b_loc

    # Case 3a: A[I, J_X] . B[J_X, K] -> C[I, K] via local dot + AllReduce_X.
    @jax.shard_map(
        mesh=mesh,
        in_specs=(P(None, "X"), P("X", None)),
        out_specs=P(None, None),
        check_vma=False,
    )
    def case3_allreduce(a_loc, b_loc):
        partial = a_loc @ b_loc
        return jax.lax.psum(partial, "X")

    # Case 3b: A[I, J_X] . B[J_X, K] -> C[I, K_X] via local dot + ReduceScatter.
    @jax.shard_map(
        mesh=mesh,
        in_specs=(P(None, "X"), P("X", None)),
        out_specs=P(None, "X"),
        check_vma=False,
    )
    def case3_reducescatter(a_loc, b_loc):
        partial = a_loc @ b_loc
        return jax.lax.psum_scatter(partial, "X", scatter_dimension=1, tiled=True)

    # Case 4: A[I_X, J] . B[J, K_X] -> resolve conflict by AllGather_X(A).
    @jax.shard_map(
        mesh=mesh,
        in_specs=(P("X", None), P(None, "X")),
        out_specs=P(None, "X"),
        check_vma=False,
    )
    def case4_gather_a(a_loc, b_loc):
        a_full = jax.lax.all_gather(a_loc, "X", axis=0, tiled=True)
        return a_full @ b_loc

    c1 = case1(jax.device_put(A_ref, S("X", None)), jax.device_put(B_ref, S(None, "Y")))
    c2 = case2(jax.device_put(A_ref, S(None, "X")), jax.device_put(B_ref, S(None, None)))
    c3a = case3_allreduce(
        jax.device_put(A_ref, S(None, "X")), jax.device_put(B_ref, S("X", None))
    )
    c3b = case3_reducescatter(
        jax.device_put(A_ref, S(None, "X")), jax.device_put(B_ref, S("X", None))
    )
    c4 = case4_gather_a(
        jax.device_put(A_ref, S("X", None)), jax.device_put(B_ref, S(None, "X"))
    )

    out = {}
    for name, arr in [
        ("case1_zero_comm", c1),
        ("case2_allgather", c2),
        ("case3_allreduce", c3a),
        ("case3_reducescatter", c3b),
        ("case4_gather_a", c4),
    ]:
        rel_err = float(jnp.linalg.norm(arr - C_ref)) / c_norm
        out[name] = {
            "local_shape": arr.addressable_shards[0].data.shape,
            "rel_err": rel_err,
        }
    return out
# [end]


# [region: collectives_bench]
def run_collectives_and_vjp(n_iters: int = 25) -> dict[str, object]:
    """Exercise 3.8 & Section 3.3.2: benchmark 4 collectives and test VJP duality."""
    mesh = Mesh(np.array(jax.devices()), axis_names=("X",))
    S = lambda *axes: NamedSharding(mesh, P(*axes))

    # 8 devices along X: global bf16[2048, 1024] = 4.194 MB total (524 KB/device).
    key = jax.random.PRNGKey(308)
    X_host = jax.random.normal(key, (2048, 1024), dtype=jnp.bfloat16)
    X_row = jax.device_put(X_host, S("X", None))   # local (256, 1024)
    X_rep = jax.device_put(X_host, S(None, None))  # local (2048, 1024)

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=(P("X", None),), out_specs=P(None, None), check_vma=False)
    def op_all_gather(x):
        return jax.lax.all_gather(x, "X", axis=0, tiled=True)

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=(P(None, None),), out_specs=P("X", None), check_vma=False)
    def op_reduce_scatter(x):
        return jax.lax.psum_scatter(x, "X", scatter_dimension=0, tiled=True)

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=(P(None, None),), out_specs=P(None, None), check_vma=False)
    def op_all_reduce(x):
        return jax.lax.psum(x, "X")

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=(P("X", None),), out_specs=P(None, "X"), check_vma=False)
    def op_all_to_all(x):
        return jax.lax.all_to_all(x, "X", split_axis=1, concat_axis=0, tiled=True)

    # Section 3.3.2 VJP duality: reverse-mode derivative of AllGather is ReduceScatter.
    # Each device holds a distinct upstream cotangent G_d on the replicated output.
    Z_host = jax.random.normal(jax.random.PRNGKey(309), (64, 64), dtype=jnp.float32)
    Z_sharded = jax.device_put(Z_host, S("X", None))
    G_shards = jax.random.normal(jax.random.PRNGKey(310), (8, 64, 64), dtype=jnp.float32)

    @jax.shard_map(
        mesh=mesh,
        in_specs=(P("X", None), P("X", None, None)),
        out_specs=(P("X", None), P("X", None)),
        check_vma=False,
    )
    def test_vjp_duality(x_loc, g_loc):
        g_mat = g_loc[0]  # per-device upstream gradient of shape (64, 64)
        _, vjp_fn = jax.vjp(lambda z: jax.lax.all_gather(z, "X", axis=0, tiled=True), x_loc)
        (grad_vjp,) = vjp_fn(g_mat)
        grad_rs = jax.lax.psum_scatter(g_mat, "X", scatter_dimension=0, tiled=True)
        return grad_vjp, grad_rs

    grad_vjp, grad_rs = test_vjp_duality(Z_sharded, jax.device_put(G_shards, S("X", None, None)))
    vjp_rel_err = float(jnp.linalg.norm(grad_vjp - grad_rs)) / float(jnp.linalg.norm(grad_rs))

    # Identity: AllReduce(u) == AllGather(ReduceScatter(u)) on distinct per-device partial sums.
    @jax.shard_map(
        mesh=mesh,
        in_specs=(P("X", None, None),),
        out_specs=(P(None, None), P(None, None)),
        check_vma=False,
    )
    def test_ar_decomp(u_loc):
        u = u_loc[0]
        direct = jax.lax.psum(u, "X")
        composed = jax.lax.all_gather(
            jax.lax.psum_scatter(u, "X", scatter_dimension=0, tiled=True),
            "X",
            axis=0,
            tiled=True,
        )
        return direct, composed

    ar_direct, ar_comp = test_ar_decomp(jax.device_put(G_shards, S("X", None, None)))
    ar_decomp_err = float(jnp.linalg.norm(ar_direct - ar_comp)) / float(jnp.linalg.norm(ar_direct))

    # Semantics checks on bf16 benchmark tensors.
    ag_out = op_all_gather(X_row).block_until_ready()
    rs_out = op_reduce_scatter(X_rep).block_until_ready()
    ar_out = op_all_reduce(X_rep).block_until_ready()
    a2a_out = op_all_to_all(X_row).block_until_ready()

    assert jnp.array_equal(ag_out, X_host)
    assert jnp.array_equal(a2a_out, X_host)
    assert a2a_out.addressable_shards[0].data.shape == (2048, 128)
    assert float(jnp.max(jnp.abs(rs_out.astype(jnp.float32) - 8.0 * X_host.astype(jnp.float32)))) < 1e-1
    assert float(jnp.max(jnp.abs(ar_out.astype(jnp.float32) - 8.0 * X_host.astype(jnp.float32)))) < 1e-1

    def time_op(fn, arg) -> dict[str, float]:
        for _ in range(5):
            fn(arg).block_until_ready()
        samples_us = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            fn(arg).block_until_ready()
            samples_us.append((time.perf_counter() - t0) * 1e6)
        samples_us.sort()
        q1 = samples_us[len(samples_us) // 4]
        q3 = samples_us[(3 * len(samples_us)) // 4]
        return {
            "median_us": statistics.median(samples_us),
            "iqr_us": q3 - q1,
            "min_us": samples_us[0],
            "max_us": samples_us[-1],
        }

    timings = {
        "all_gather": time_op(op_all_gather, X_row),
        "reduce_scatter": time_op(op_reduce_scatter, X_rep),
        "all_reduce": time_op(op_all_reduce, X_rep),
        "all_to_all": time_op(op_all_to_all, X_row),
    }
    return {
        "tensor_shape": (2048, 1024),
        "tensor_bytes": 2048 * 1024 * 2,
        "vjp_duality_rel_err": vjp_rel_err,
        "ar_decomp_rel_err": ar_decomp_err,
        "timings_virtual_cpu_us": timings,
    }
# [end]


def main() -> None:
    print("Chapter 3 JAX 8-virtual-CPU-device examples (Apple M3 Max arm64)")
    print(f"JAX version: {jax.__version__}, virtual devices: {len(jax.devices())}")
    print("-" * 72)

    intro = run_sharding_intro()
    print("[1] Section 3.1.2 NamedSharding + XLA SPMD einsum:")
    print(f"    A global={intro['A_global']}, local={intro['A_local']}")
    print(f"    B global={intro['B_global']}, local={intro['B_local']}")
    print(f"    Y global={intro['Y_global']}, local={intro['Y_local']}")
    print(f"    max abs error vs unsharded einsum: {intro['max_abs_err']:.6e}")
    print(f"    XLA inserted all-gather: {intro['has_all_gather']} (collectives={intro['hlo_collective_count']})")
    assert intro["A_local"] == (2, 128)
    assert intro["B_local"] == (256, 256)
    assert intro["Y_local"] == (2, 256)
    assert intro["has_all_gather"] is True
    assert intro["max_abs_err"] < 1e-3

    cases = run_four_matmul_cases()
    print("\n[2] Section 3.2 Four sharded-matmul cases (float32, 64x128 @ 128x96):")
    for name, info in cases.items():
        print(f"    {name:22s}: local_shape={str(info['local_shape']):10s} rel_err={info['rel_err']:.3e}")
        assert info["rel_err"] < 1e-5

    bench = run_collectives_and_vjp(n_iters=25)
    print("\n[3] Section 3.3 & Exercise 3.8 Four collectives + VJP duality (8 virtual CPU devices):")
    print(f"    VJP(AllGather) == ReduceScatter rel_err: {bench['vjp_duality_rel_err']:.3e}")
    print(f"    AllReduce == AllGather(ReduceScatter) rel_err: {bench['ar_decomp_rel_err']:.3e}")
    assert bench["vjp_duality_rel_err"] < 1e-6
    assert bench["ar_decomp_rel_err"] < 1e-6
    print(f"    Virtual CPU collective wall times on bf16{bench['tensor_shape']} ({bench['tensor_bytes']/1e6:.3f} MB):")
    for op_name, stats in bench["timings_virtual_cpu_us"].items():
        print(
            f"      {op_name:16s}: median={stats['median_us']:8.1f} us  "
            f"(IQR={stats['iqr_us']:6.1f} us, range=[{stats['min_us']:.1f}, {stats['max_us']:.1f}] us)"
        )
    print("\nAll Chapter 3 JAX multi-device examples passed.")


if __name__ == "__main__":
    main()
