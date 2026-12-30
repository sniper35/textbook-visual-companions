"""Runnable 8-device JAX 0.12.1 examples for Austin et al., Chapter 10.

Runs locally on Apple M3 Max arm64 using 8 virtual XLA CPU devices (no physical
Cloud TPU slice). Exercises both schools of JAX parallelism:
  1. Automatic GSPMD partitioning via jax.jit, NamedSharding, PartitionSpec,
     with_sharding_constraint, and real XLA HLO inspection (Section 10.1.1).
  2. Manual per-shard parallelism via jax.shard_map with explicit collectives
     (pmean, all_gather, psum, psum_scatter, ppermute, all_to_all), including
     the Section 10.1.2 AllGather collective matmul, 2D FSDP+TP gradient
     parity, and runnable solutions for Exercises 10.1 through 10.4.
"""

from __future__ import annotations

import functools
import math
import os
import statistics
import time

# Expose 8 virtual XLA CPU devices before importing JAX (book p. 121 fn. 4).
if "--xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    existing = os.environ.get("XLA_FLAGS", "").strip()
    os.environ["XLA_FLAGS"] = (existing + " --xla_force_host_platform_device_count=8").strip()

import jax
import jax.numpy as jnp
import jax.sharding as shd
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _auto_mesh(shape: tuple[int, ...], names: tuple[str, ...]) -> Mesh:
    """Create an Auto-axis Mesh compatible with GSPMD jax.jit in JAX 0.12.1."""
    n = math.prod(shape)
    devs = np.array(jax.devices()[:n]).reshape(shape)
    return Mesh(devs, axis_names=names)


def _hlo_ops(hlo_text: str) -> dict[str, int]:
    """Count XLA collective and dot instructions in compiled HLO text."""
    counts = {
        "all-reduce": 0,
        "all-gather": 0,
        "reduce-scatter": 0,
        "collective-permute": 0,
        "all-to-all": 0,
        "dot": 0,
    }
    for line in hlo_text.splitlines():
        s = line.strip()
        if "all-reduce(" in s:
            counts["all-reduce"] += 1
        if "all-gather(" in s:
            counts["all-gather"] += 1
        if "reduce-scatter(" in s:
            counts["reduce-scatter"] += 1
        if "collective-permute(" in s:
            counts["collective-permute"] += 1
        if "all-to-all(" in s:
            counts["all-to-all"] += 1
        if " dot(" in s:
            counts["dot"] += 1
    return counts


# [region: jit_matmul_hlo]
def run_jit_matmul_hlo(seed: int = 1001) -> dict[str, object]:
    """Section 10.1.1: 2x2 mesh jax.jit matmul_square with HLO inspection.

    Reproduces book pp. 119-120: In[B_X, D_Y] (8, 2048) and W[D_Y, F] (2048, 8192)
    in bf16, with out_shardings=P('X', None), forcing GSPMD to insert AllReduce_Y.
    Also verifies with_sharding_constraint on a 2-layer MLP (book p. 121).
    """
    mesh = _auto_mesh((2, 2), ("X", "Y"))
    S = lambda *axes: NamedSharding(mesh, P(*axes))

    k1, k2 = jax.random.split(jax.random.PRNGKey(seed), 2)
    x_host = jax.random.normal(k1, (8, 2048), dtype=jnp.bfloat16) * 0.25
    w_host = jax.random.normal(k2, (2048, 8192), dtype=jnp.bfloat16) * 0.05

    x_sh = jax.device_put(x_host, S("X", "Y"))
    w_sh = jax.device_put(w_host, S("Y", None))

    def matmul_square(In, W):
        return jnp.einsum("bd,df->bf", jnp.square(In), W)

    compiled = (
        jax.jit(matmul_square, out_shardings=S("X", None))
        .lower(x_sh, w_sh)
        .compile()
    )
    out = compiled(x_sh, w_sh)
    out_ref = matmul_square(x_host, w_host)

    hlo_text = compiled.as_text()
    ops = _hlo_ops(hlo_text)
    max_err = float(jnp.max(jnp.abs(out.astype(jnp.float32) - out_ref.astype(jnp.float32))))
    ref_norm = float(jnp.linalg.norm(out_ref.astype(jnp.float32)))
    rel_err = float(jnp.linalg.norm(out.astype(jnp.float32) - out_ref.astype(jnp.float32))) / ref_norm

    # Verify with_sharding_constraint on a 2-layer MLP (book p. 121).
    # Note: book p. 121 writes Wout as [D, F] with einsum 'bf,df->bd'.
    k3, k4, k5 = jax.random.split(jax.random.PRNGKey(seed + 1), 3)
    xm = jax.device_put(jax.random.normal(k3, (16, 128), dtype=jnp.float32), S("X", None))
    win = jax.device_put(jax.random.normal(k4, (128, 256), dtype=jnp.float32) / math.sqrt(128), S(None, "Y"))
    wout = jax.device_put(jax.random.normal(k5, (128, 256), dtype=jnp.float32) / math.sqrt(256), S(None, "Y"))

    def mlp_constrained_tp(x, w_in, w_out):
        hidden = jnp.einsum("bd,df->bf", x, w_in)
        hidden = jax.lax.with_sharding_constraint(hidden, S("X", "Y"))
        return jnp.einsum("bf,df->bd", hidden, w_out)

    def mlp_constrained_rep(x, w_in, w_out):
        hidden = jnp.einsum("bd,df->bf", x, w_in)
        hidden = jax.lax.with_sharding_constraint(hidden, S("X", None))
        return jnp.einsum("bf,df->bd", hidden, w_out)

    c_tp = jax.jit(mlp_constrained_tp, out_shardings=S("X", None)).lower(xm, win, wout).compile()
    c_rep = jax.jit(mlp_constrained_rep, out_shardings=S("X", None)).lower(xm, win, wout).compile()
    ops_tp = _hlo_ops(c_tp.as_text())
    ops_rep = _hlo_ops(c_rep.as_text())

    y_tp = c_tp(xm, win, wout)
    y_rep = c_rep(xm, win, wout)
    mlp_diff = float(jnp.max(jnp.abs(y_tp - y_rep)))

    return {
        "in_local": x_sh.addressable_shards[0].data.shape,
        "w_local": w_sh.addressable_shards[0].data.shape,
        "out_local": out.addressable_shards[0].data.shape,
        "ops": ops,
        "has_spmd_all_reduce": "all-reduce(" in hlo_text and 'is_spmd_generated="true"' in hlo_text,
        "max_abs_err": max_err,
        "rel_err": rel_err,
        "ops_tp": ops_tp,
        "ops_rep": ops_rep,
        "mlp_max_diff": mlp_diff,
    }
# [end]


# [region: shard_map_slice]
def run_shard_map_slice() -> dict[str, object]:
    """Section 10.1.2: local per-shard view with jax.shard_map (book p. 121).

    Shards arange(512) across a 2x4 mesh (64 elements per chip), slices the
    first 4 local elements x[:4] on each chip, and averages across ('x', 'y').
    """
    mesh = _auto_mesh((2, 4), ("x", "y"))
    x = jax.device_put(
        jnp.arange(0, 512, dtype=jnp.int32),
        NamedSharding(mesh, P(("x", "y"))),
    )

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=P(("x", "y")),
        out_specs=P(None),
        check_vma=False,
    )
    def slice_and_average(local_x):
        assert local_x.shape == (512 // 8,)
        return jax.lax.pmean(local_x[:4], axis_name=("x", "y"))

    out = slice_and_average(x)
    assert out.shape == (4,)

    # Independent closed-form check: mean of 64*k + [0,1,2,3] for k = 0..7.
    expected = np.mean([np.arange(64 * k, 64 * k + 4, dtype=np.float32) for k in range(8)], axis=0)
    max_err = float(np.max(np.abs(np.asarray(out) - expected)))
    return {
        "local_shape": x.addressable_shards[0].data.shape,
        "out_shape": out.shape,
        "out_values": [float(v) for v in np.asarray(out)],
        "expected": [float(v) for v in expected],
        "max_abs_err": max_err,
    }
# [end]


# [region: collective_matmul_ag]
def collective_matmul_allgather_lhs_contracting(lhs, rhs):
    """Section 10.1.2: AllGather collective matmul (book pp. 122-123).

    Computes A[B_X, D_Y] *_D W[D, F_Y] -> Out[B_X, F_Y] by overlapping
    local chunk matmuls with circular left ppermute of lhs along axis 'Y'.
    """
    axis_size = jax.lax.axis_size("Y")
    idx = jax.lax.axis_index("Y")
    chunk_size = lhs.shape[1]
    assert rhs.shape[0] % chunk_size == 0

    def step(i, carry):
        accum, cur_lhs = carry
        offset = ((idx + i) % axis_size) * chunk_size
        rhs_chunk = jax.lax.dynamic_slice_in_dim(rhs, offset, chunk_size, axis=0)
        update = cur_lhs @ rhs_chunk
        next_lhs = jax.lax.ppermute(
            cur_lhs,
            axis_name="Y",
            perm=[(j, (j - 1) % axis_size) for j in range(axis_size)],
        )
        return accum + update, next_lhs

    accum = jnp.zeros((lhs.shape[0], rhs.shape[1]), dtype=lhs.dtype)
    accum, cur_lhs = jax.lax.fori_loop(0, axis_size - 1, step, (accum, lhs), unroll=True)

    # Final chunk i = axis_size - 1; no trailing permute needed since lhs is discarded.
    last_offset = ((idx + axis_size - 1) % axis_size) * chunk_size
    rhs_last = jax.lax.dynamic_slice_in_dim(rhs, last_offset, chunk_size, axis=0)
    return accum + cur_lhs @ rhs_last


def run_collective_matmul_ag(B: int = 128, D: int = 256, F: int = 512, seed: int = 1002) -> dict[str, object]:
    """Verify Section 10.1.2 AllGather collective matmul (int32 exact + fp32 + HLO)."""
    mesh = _auto_mesh((2, 4), ("X", "Y"))
    S = lambda *axes: NamedSharding(mesh, P(*axes))

    # 1. Exact integer check matching book p. 122-123 pattern (small scale to avoid int32 overflow).
    A_int = jax.device_put(jnp.arange(16 * 32, dtype=jnp.int32).reshape(16, 32) % 7, S("X", "Y"))
    W_int = jax.device_put(jnp.arange(32 * 64, dtype=jnp.int32).reshape(32, 64) % 5, S(None, "Y"))

    shmapped_cm = jax.jit(
        jax.shard_map(
            collective_matmul_allgather_lhs_contracting,
            mesh=mesh,
            in_specs=(P("X", "Y"), P(None, "Y")),
            out_specs=P("X", "Y"),
            check_vma=False,
        )
    )
    jit_baseline = jax.jit(lambda a, w: a @ w, out_shardings=S("X", "Y"))

    int_cm = shmapped_cm(A_int, W_int)
    int_jit = jit_baseline(A_int, W_int)
    int_exact_equal = bool(np.array_equal(np.asarray(int_cm), np.asarray(int_jit)))

    # 2. Floating-point check + real HLO comparison.
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed), 2)
    A_f = jax.device_put(jax.random.normal(k1, (B, D), dtype=jnp.float32) * 0.5, S("X", "Y"))
    W_f = jax.device_put(jax.random.normal(k2, (D, F), dtype=jnp.float32) / math.sqrt(D), S(None, "Y"))

    c_cm = shmapped_cm.lower(A_f, W_f).compile()
    c_jit = jit_baseline.lower(A_f, W_f).compile()

    out_cm = c_cm(A_f, W_f)
    out_jit = c_jit(A_f, W_f)
    ref_norm = float(jnp.linalg.norm(out_jit))
    rel_err = float(jnp.linalg.norm(out_cm - out_jit)) / ref_norm
    max_err = float(jnp.max(jnp.abs(out_cm - out_jit)))

    return {
        "int_exact_equal": int_exact_equal,
        "rel_err": rel_err,
        "max_abs_err": max_err,
        "hlo_cm": _hlo_ops(c_cm.as_text()),
        "hlo_jit": _hlo_ops(c_jit.as_text()),
    }
# [end]


# [region: fsdp_tp_parity]
def run_fsdp_tp_parity(B: int = 32, D: int = 64, F: int = 128, seed: int = 1003) -> dict[str, object]:
    """Compare unsharded, jax.jit GSPMD, and explicit jax.shard_map on a 4x2 (FSDP x TP) MLP.

    Sharding: In[B_X, D] . W_in[D_X, F_Y] -> gelu -> W_out[F_Y, D_X] -> Out[B_X, D].
    Verifies forward loss, all three gradients (dX, dW_in, dW_out), and all_to_all resharding.
    """
    mesh = _auto_mesh((4, 2), ("X", "Y"))
    S = lambda *axes: NamedSharding(mesh, P(*axes))

    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
    x_ref = jax.random.normal(k1, (B, D), dtype=jnp.float32) * 0.5
    win_ref = jax.random.normal(k2, (D, F), dtype=jnp.float32) / math.sqrt(D)
    wout_ref = jax.random.normal(k3, (F, D), dtype=jnp.float32) / math.sqrt(F)

    def ref_loss(x, w_in, w_out):
        h = jax.nn.gelu(x @ w_in)
        y = h @ w_out
        return 0.5 * jnp.mean(y**2)

    loss_ref, (dx_ref, dwin_ref, dwout_ref) = jax.value_and_grad(ref_loss, argnums=(0, 1, 2))(
        x_ref, win_ref, wout_ref
    )

    x_sh = jax.device_put(x_ref, S("X", None))
    win_sh = jax.device_put(win_ref, S("X", "Y"))
    wout_sh = jax.device_put(wout_ref, S("Y", "X"))

    # Automatic jax.jit (GSPMD) with intermediate sharding constraint.
    def jit_loss(x, w_in, w_out):
        h = jax.nn.gelu(x @ w_in)
        h = jax.lax.with_sharding_constraint(h, S("X", "Y"))
        y = h @ w_out
        y = jax.lax.with_sharding_constraint(y, S("X", None))
        return 0.5 * jnp.mean(y**2)

    loss_jit, (dx_jit, dwin_jit, dwout_jit) = jax.jit(
        jax.value_and_grad(jit_loss, argnums=(0, 1, 2))
    )(x_sh, win_sh, wout_sh)

    # Explicit jax.shard_map using all_gather, psum, and psum_scatter.
    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(P("X", None), P("X", "Y"), P("Y", "X")),
        out_specs=(P(), P("X", None), P("X", "Y"), P("Y", "X")),
        check_vma=False,
    )
    def smap_value_and_grad(x_loc, win_loc, wout_loc):
        # Gather full weights along FSDP axis X; TP axis Y stays sharded.
        win_full = jax.lax.all_gather(win_loc, "X", axis=0, tiled=True)     # [D, F/Y]
        wout_full = jax.lax.all_gather(wout_loc, "X", axis=1, tiled=True)   # [F/Y, D]

        def local_forward(xl, wi, wo):
            h = jax.nn.gelu(xl @ wi)                                         # [B/X, F/Y]
            y_partial = h @ wo                                               # [B/X, D]{U_Y}
            y = jax.lax.psum(y_partial, "Y")                                 # [B/X, D]
            # Divide by X*Y: with check_vma=False the VJP of psum_Y is psum_Y, which sums Y copies.
            return 0.5 * jnp.mean(y**2) / (jax.lax.axis_size("X") * jax.lax.axis_size("Y"))

        # Forward + local VJP on the gathered weights, then reduce-scatter weight grads along X.
        loc_loss, (dx_partial, dwin_full, dwout_full) = jax.value_and_grad(
            local_forward, argnums=(0, 1, 2)
        )(x_loc, win_full, wout_full)
        total_loss = jax.lax.psum(loc_loss, ("X", "Y"))
        dx_loc = jax.lax.psum(dx_partial, "Y")
        dwin_sh = jax.lax.psum_scatter(dwin_full, "X", scatter_dimension=0, tiled=True)
        dwout_sh = jax.lax.psum_scatter(dwout_full, "X", scatter_dimension=1, tiled=True)
        return total_loss, dx_loc, dwin_sh, dwout_sh

    loss_sm, dx_sm, dwin_sm, dwout_sm = jax.jit(smap_value_and_grad)(x_sh, win_sh, wout_sh)

    # Also verify jax.lax.all_to_all: reshard [B, D_Y] -> [B_Y, D] along axis 'Y'.
    a2a_in = jax.device_put(x_ref, S(None, "Y"))

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=P(None, "Y"),
        out_specs=P("Y", None),
        check_vma=False,
    )
    def reshard_a2a(loc):
        return jax.lax.all_to_all(loc, "Y", split_axis=0, concat_axis=1, tiled=True)

    a2a_out = jax.jit(reshard_a2a)(a2a_in)
    a2a_err = float(jnp.max(jnp.abs(a2a_out - x_ref)))

    def _rel(a, b):
        return float(jnp.linalg.norm(a - b)) / float(jnp.linalg.norm(b))

    return {
        "loss_ref": float(loss_ref),
        "loss_jit_err": abs(float(loss_jit) - float(loss_ref)),
        "loss_sm_err": abs(float(loss_sm) - float(loss_ref)),
        "jit_dx_rel": _rel(dx_jit, dx_ref),
        "jit_dwin_rel": _rel(dwin_jit, dwin_ref),
        "jit_dwout_rel": _rel(dwout_jit, dwout_ref),
        "sm_dx_rel": _rel(dx_sm, dx_ref),
        "sm_dwin_rel": _rel(dwin_sm, dwin_ref),
        "sm_dwout_rel": _rel(dwout_sm, dwout_ref),
        "a2a_max_err": a2a_err,
    }
# [end]


# [region: ex10_1_allreduce_cm]
def collective_matmul_allreduce_tiled_psum(lhs, rhs, num_tiles: int = 4):
    """Exercise 10.1 (Route A): output-tiled AllReduce collective matmul via jax.lax.psum.

    Computes A[B_X, D_Y] *_D W[D_Y, F] -> Out[B_X, F] by tiling rhs along F into
    num_tiles chunks so each tile's psum can overlap with the next tile's local matmul.
    """
    F_total = rhs.shape[1]
    assert F_total % num_tiles == 0
    tile = F_total // num_tiles
    chunks = []
    for t in range(num_tiles):
        rhs_t = jax.lax.dynamic_slice_in_dim(rhs, t * tile, tile, axis=1)
        chunks.append(jax.lax.psum(lhs @ rhs_t, axis_name="Y"))
    return jnp.concatenate(chunks, axis=1)


def collective_matmul_allreduce_ring(lhs, rhs):
    """Exercise 10.1 (Route B): explicit ring ReduceScatter + ring AllGather collective matmul.

    Phase 1 overlaps all local matmuls with a ring ReduceScatter into Out[B_X, F_Y].
    Phase 2 gathers Out[B_X, F_Y] -> Out[B_X, F] via ring ppermute.
    """
    axis_size = jax.lax.axis_size("Y")
    idx = jax.lax.axis_index("Y")
    chunk_f = rhs.shape[1] // axis_size
    assert rhs.shape[1] % axis_size == 0
    perm_cw = [(j, (j + 1) % axis_size) for j in range(axis_size)]

    # Phase 1: overlapped ReduceScatter along Y -> local_shard[B/X, F/Y].
    def rs_step(i, accum):
        target = (idx + axis_size - 1 - i) % axis_size
        rhs_chunk = jax.lax.dynamic_slice_in_dim(rhs, target * chunk_f, chunk_f, axis=1)
        accum = accum + lhs @ rhs_chunk
        return jax.lax.ppermute(accum, axis_name="Y", perm=perm_cw)

    init = jnp.zeros((lhs.shape[0], chunk_f), dtype=lhs.dtype)
    accum = jax.lax.fori_loop(0, axis_size - 1, rs_step, init, unroll=True)
    rhs_last = jax.lax.dynamic_slice_in_dim(rhs, idx * chunk_f, chunk_f, axis=1)
    local_shard = accum + lhs @ rhs_last

    # Phase 2: ring AllGather along Y -> full Out[B/X, F].
    out = jnp.zeros((lhs.shape[0], rhs.shape[1]), dtype=lhs.dtype)
    out = jax.lax.dynamic_update_slice_in_dim(out, local_shard, idx * chunk_f, axis=1)

    def ag_step(i, carry):
        buf, cur = carry
        cur = jax.lax.ppermute(cur, axis_name="Y", perm=perm_cw)
        src = (idx - i - 1) % axis_size
        buf = jax.lax.dynamic_update_slice_in_dim(buf, cur, src * chunk_f, axis=1)
        return buf, cur

    out, _ = jax.lax.fori_loop(0, axis_size - 1, ag_step, (out, local_shard), unroll=True)
    return out
# [end]


# [region: ex10_2_reducescatter_cm]
def collective_matmul_reducescatter(lhs, rhs):
    """Exercise 10.2: ReduceScatter collective matmul (unidirectional ring).

    Computes Tmp[B_X, F_Y] *_F W2[F_Y, D] -> Out[B_X, D_Y].
    Permutes only the [B/X, D/Y] partial accumulator around the Y-ring, transferring
    the information-theoretic minimum ((Y-1)/Y) * (B/X) * D elements per chip.
    """
    axis_size = jax.lax.axis_size("Y")
    idx = jax.lax.axis_index("Y")
    chunk_d = rhs.shape[1] // axis_size
    assert rhs.shape[1] % axis_size == 0
    perm_cw = [(j, (j + 1) % axis_size) for j in range(axis_size)]

    def step(i, accum):
        # Accumulator on chip idx at step i will travel (axis_size - 1 - i) more CW hops.
        target = (idx + axis_size - 1 - i) % axis_size
        rhs_chunk = jax.lax.dynamic_slice_in_dim(rhs, target * chunk_d, chunk_d, axis=1)
        accum = accum + lhs @ rhs_chunk
        return jax.lax.ppermute(accum, axis_name="Y", perm=perm_cw)

    init = jnp.zeros((lhs.shape[0], chunk_d), dtype=lhs.dtype)
    accum = jax.lax.fori_loop(0, axis_size - 1, step, init, unroll=True)

    # Final step i = axis_size - 1: target is idx; no trailing permute.
    rhs_last = jax.lax.dynamic_slice_in_dim(rhs, idx * chunk_d, chunk_d, axis=1)
    return accum + lhs @ rhs_last
# [end]


# [region: ex10_3_transformer_mlp]
def collective_transformer_mlp_block(x_loc, w_in_loc, w_out_loc):
    """Exercise 10.3: end-to-end overlapped Transformer MLP block in shard_map.

    In[B_X, D_Y] *_D W_in[D, F_Y] -> gelu -> *_F W_out[F_Y, D] -> Out[B_X, D_Y].
    Chains Section 10.1.2 AllGather CM with Exercise 10.2 ReduceScatter CM.
    """
    hidden = collective_matmul_allgather_lhs_contracting(x_loc, w_in_loc)
    hidden = jax.nn.gelu(hidden)
    return collective_matmul_reducescatter(hidden, w_out_loc)
# [end]


# [region: ex10_4_bidirectional_cm]
def collective_matmul_reducescatter_bidi(lhs, rhs):
    """Exercise 10.4 (Part A): bidirectional dual-ring ReduceScatter collective matmul.

    Computes Tmp[B_X, F_Y] *_F W2[F_Y, D] -> Out[B_X, D_Y].
    Splits every target D/Y slice into CW and CCW half-slices of width D/(2Y),
    saturating both directional ICI links simultaneously (2x effective bandwidth).
    """
    axis_size = jax.lax.axis_size("Y")
    idx = jax.lax.axis_index("Y")
    chunk_d = rhs.shape[1] // axis_size
    assert rhs.shape[1] % (2 * axis_size) == 0
    half_d = chunk_d // 2
    perm_cw = [(j, (j + 1) % axis_size) for j in range(axis_size)]
    perm_ccw = [(j, (j - 1) % axis_size) for j in range(axis_size)]

    def step(i, carry):
        acc_cw, acc_ccw = carry
        t_cw = (idx + axis_size - 1 - i) % axis_size
        t_ccw = (idx + i + 1) % axis_size
        rhs_cw = jax.lax.dynamic_slice_in_dim(rhs, t_cw * chunk_d, half_d, axis=1)
        rhs_ccw = jax.lax.dynamic_slice_in_dim(rhs, t_ccw * chunk_d + half_d, half_d, axis=1)
        acc_cw = jax.lax.ppermute(acc_cw + lhs @ rhs_cw, axis_name="Y", perm=perm_cw)
        acc_ccw = jax.lax.ppermute(acc_ccw + lhs @ rhs_ccw, axis_name="Y", perm=perm_ccw)
        return acc_cw, acc_ccw

    z = jnp.zeros((lhs.shape[0], half_d), dtype=lhs.dtype)
    acc_cw, acc_ccw = jax.lax.fori_loop(0, axis_size - 1, step, (z, z), unroll=True)

    rhs_last_cw = jax.lax.dynamic_slice_in_dim(rhs, idx * chunk_d, half_d, axis=1)
    rhs_last_ccw = jax.lax.dynamic_slice_in_dim(rhs, idx * chunk_d + half_d, half_d, axis=1)
    out_cw = acc_cw + lhs @ rhs_last_cw
    out_ccw = acc_ccw + lhs @ rhs_last_ccw
    return jnp.concatenate([out_cw, out_ccw], axis=1)


def collective_matmul_allreduce_bidi(lhs, rhs):
    """Exercise 10.4 (Part B): bidirectional dual-ring AllReduce collective matmul.

    Computes A[B_X, D_Y] *_D W[D_Y, F] -> Out[B_X, F] via bidirectional ReduceScatter
    (overlapped with all matmul FLOPs) followed by bidirectional ring AllGather.
    """
    axis_size = jax.lax.axis_size("Y")
    idx = jax.lax.axis_index("Y")
    chunk_f = rhs.shape[1] // axis_size
    assert rhs.shape[1] % (2 * axis_size) == 0
    half_f = chunk_f // 2
    perm_cw = [(j, (j + 1) % axis_size) for j in range(axis_size)]
    perm_ccw = [(j, (j - 1) % axis_size) for j in range(axis_size)]

    # Phase 1: bidirectional overlapped ReduceScatter into Out[B_X, F_Y].
    local_shard = collective_matmul_reducescatter_bidi(lhs, rhs)
    cw_cur = local_shard[:, :half_f]
    ccw_cur = local_shard[:, half_f:]

    # Phase 2: bidirectional dual-ring AllGather into Out[B_X, F].
    out = jnp.zeros((lhs.shape[0], rhs.shape[1]), dtype=lhs.dtype)
    out = jax.lax.dynamic_update_slice_in_dim(out, local_shard, idx * chunk_f, axis=1)

    def ag_step(i, carry):
        buf, c_cw, c_ccw = carry
        c_cw = jax.lax.ppermute(c_cw, axis_name="Y", perm=perm_cw)
        c_ccw = jax.lax.ppermute(c_ccw, axis_name="Y", perm=perm_ccw)
        src_cw = (idx - i - 1) % axis_size
        src_ccw = (idx + i + 1) % axis_size
        buf = jax.lax.dynamic_update_slice_in_dim(buf, c_cw, src_cw * chunk_f, axis=1)
        buf = jax.lax.dynamic_update_slice_in_dim(buf, c_ccw, src_ccw * chunk_f + half_f, axis=1)
        return buf, c_cw, c_ccw

    out, _, _ = jax.lax.fori_loop(0, axis_size - 1, ag_step, (out, cw_cur, ccw_cur), unroll=True)
    return out
# [end]


def run_all_exercises(B: int = 64, D: int = 128, F: int = 256, seed: int = 1004) -> dict[str, object]:
    """Execute and verify Exercises 10.1 through 10.4 on a 2x4 virtual XLA CPU mesh."""
    mesh = _auto_mesh((2, 4), ("X", "Y"))
    S = lambda *axes: NamedSharding(mesh, P(*axes))
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)

    A_ref = jax.random.normal(k1, (B, D), dtype=jnp.float32) * 0.5
    W_in_ref = jax.random.normal(k2, (D, F), dtype=jnp.float32) / math.sqrt(D)
    W_out_ref = jax.random.normal(k3, (F, D), dtype=jnp.float32) / math.sqrt(F)

    def _rel(a, b):
        return float(jnp.linalg.norm(a - b)) / float(jnp.linalg.norm(b))

    # Exercise 10.1: A[B_X, D_Y] @ W[D_Y, F] -> Out[B_X, F]
    A_101 = jax.device_put(A_ref, S("X", "Y"))
    W_101 = jax.device_put(W_in_ref, S("Y", None))
    ref_101 = A_ref @ W_in_ref

    f_101_tiled = jax.jit(
        jax.shard_map(
            functools.partial(collective_matmul_allreduce_tiled_psum, num_tiles=4),
            mesh=mesh,
            in_specs=(P("X", "Y"), P("Y", None)),
            out_specs=P("X", None),
            check_vma=False,
        )
    )
    f_101_ring = jax.jit(
        jax.shard_map(
            collective_matmul_allreduce_ring,
            mesh=mesh,
            in_specs=(P("X", "Y"), P("Y", None)),
            out_specs=P("X", None),
            check_vma=False,
        )
    )
    c_101_tiled = f_101_tiled.lower(A_101, W_101).compile()
    c_101_ring = f_101_ring.lower(A_101, W_101).compile()
    out_101_tiled = c_101_tiled(A_101, W_101)
    out_101_ring = c_101_ring(A_101, W_101)

    # Exercise 10.2: Tmp[B_X, F_Y] @ W2[F_Y, D] -> Out[B_X, D_Y]
    Tmp_ref = jax.nn.gelu(A_ref @ W_in_ref)
    Tmp_102 = jax.device_put(Tmp_ref, S("X", "Y"))
    W_102 = jax.device_put(W_out_ref, S("Y", None))
    ref_102 = Tmp_ref @ W_out_ref

    f_102_rs = jax.jit(
        jax.shard_map(
            collective_matmul_reducescatter,
            mesh=mesh,
            in_specs=(P("X", "Y"), P("Y", None)),
            out_specs=P("X", "Y"),
            check_vma=False,
        )
    )
    c_102_rs = f_102_rs.lower(Tmp_102, W_102).compile()
    out_102_rs = c_102_rs(Tmp_102, W_102)

    # Exercise 10.3: In[B_X, D_Y] -> W_in[D, F_Y] -> gelu -> W_out[F_Y, D] -> Out[B_X, D_Y]
    In_103 = jax.device_put(A_ref, S("X", "Y"))
    Win_103 = jax.device_put(W_in_ref, S(None, "Y"))
    Wout_103 = jax.device_put(W_out_ref, S("Y", None))

    def ref_mlp_loss(x, wi, wo):
        y = jax.nn.gelu(x @ wi) @ wo
        return 0.5 * jnp.mean(y**2)

    loss_ref_103, (dx_ref_103, dwi_ref_103, dwo_ref_103) = jax.value_and_grad(
        ref_mlp_loss, argnums=(0, 1, 2)
    )(A_ref, W_in_ref, W_out_ref)

    f_103_fwd = jax.jit(
        jax.shard_map(
            collective_transformer_mlp_block,
            mesh=mesh,
            in_specs=(P("X", "Y"), P(None, "Y"), P("Y", None)),
            out_specs=P("X", "Y"),
            check_vma=False,
        )
    )
    c_103_fwd = f_103_fwd.lower(In_103, Win_103, Wout_103).compile()
    out_103 = c_103_fwd(In_103, Win_103, Wout_103)
    ref_103_out = jax.nn.gelu(A_ref @ W_in_ref) @ W_out_ref

    def cm_mlp_loss(x, wi, wo):
        y = f_103_fwd(x, wi, wo)
        return 0.5 * jnp.mean(y**2)

    loss_cm_103, (dx_cm_103, dwi_cm_103, dwo_cm_103) = jax.jit(
        jax.value_and_grad(cm_mlp_loss, argnums=(0, 1, 2))
    )(In_103, Win_103, Wout_103)

    # Exercise 10.4: Bidirectional ReduceScatter and Bidirectional AllReduce
    f_104_rs = jax.jit(
        jax.shard_map(
            collective_matmul_reducescatter_bidi,
            mesh=mesh,
            in_specs=(P("X", "Y"), P("Y", None)),
            out_specs=P("X", "Y"),
            check_vma=False,
        )
    )
    f_104_ar = jax.jit(
        jax.shard_map(
            collective_matmul_allreduce_bidi,
            mesh=mesh,
            in_specs=(P("X", "Y"), P("Y", None)),
            out_specs=P("X", None),
            check_vma=False,
        )
    )
    c_104_rs = f_104_rs.lower(Tmp_102, W_102).compile()
    c_104_ar = f_104_ar.lower(A_101, W_101).compile()
    out_104_rs = c_104_rs(Tmp_102, W_102)
    out_104_ar = c_104_ar(A_101, W_101)

    return {
        "ex10_1": {
            "tiled_rel_err": _rel(out_101_tiled, ref_101),
            "ring_rel_err": _rel(out_101_ring, ref_101),
            "hlo_tiled": _hlo_ops(c_101_tiled.as_text()),
            "hlo_ring": _hlo_ops(c_101_ring.as_text()),
        },
        "ex10_2": {
            "rel_err": _rel(out_102_rs, ref_102),
            "hlo": _hlo_ops(c_102_rs.as_text()),
        },
        "ex10_3": {
            "fwd_rel_err": _rel(out_103, ref_103_out),
            "loss_abs_err": abs(float(loss_cm_103) - float(loss_ref_103)),
            "dx_rel_err": _rel(dx_cm_103, dx_ref_103),
            "dwi_rel_err": _rel(dwi_cm_103, dwi_ref_103),
            "dwo_rel_err": _rel(dwo_cm_103, dwo_ref_103),
            "hlo_fwd": _hlo_ops(c_103_fwd.as_text()),
        },
        "ex10_4": {
            "rs_bidi_rel_err": _rel(out_104_rs, ref_102),
            "ar_bidi_rel_err": _rel(out_104_ar, ref_101),
            "hlo_rs_bidi": _hlo_ops(c_104_rs.as_text()),
            "hlo_ar_bidi": _hlo_ops(c_104_ar.as_text()),
        },
    }


def main() -> None:
    print(f"JAX {jax.__version__} on {len(jax.devices())} virtual XLA CPU devices ({jax.devices()[0].platform})")

    r1 = run_jit_matmul_hlo()
    print(
        f"[10.1.1 jit_matmul_hlo] local shapes In={r1['in_local']} W={r1['w_local']} Out={r1['out_local']} "
        f"| HLO={r1['ops']} | spmd_ar={r1['has_spmd_all_reduce']} | rel_err={r1['rel_err']:.3e}"
    )
    print(
        f"[10.1.1 with_sharding_constraint] TP HLO={r1['ops_tp']} vs Rep HLO={r1['ops_rep']} "
        f"| max_diff={r1['mlp_max_diff']:.3e}"
    )
    assert r1["has_spmd_all_reduce"]
    assert r1["ops"]["all-reduce"] == 1 and r1["ops"]["all-gather"] == 0
    assert r1["rel_err"] < 1e-2  # bf16 precision (eps ~ 7.8e-3)
    assert r1["mlp_max_diff"] < 1e-5

    r2 = run_shard_map_slice()
    print(
        f"[10.1.2 shard_map_slice] local={r2['local_shape']} out={r2['out_shape']} "
        f"values={r2['out_values']} max_err={r2['max_abs_err']:.3e}"
    )
    assert r2["max_abs_err"] == 0.0

    r3 = run_collective_matmul_ag()
    print(
        f"[10.1.2 collective_matmul_ag] int_exact={r3['int_exact_equal']} rel_err={r3['rel_err']:.3e} "
        f"| CM HLO={r3['hlo_cm']} | JIT HLO={r3['hlo_jit']}"
    )
    assert r3["int_exact_equal"]
    assert r3["rel_err"] < 1e-5
    assert r3["hlo_cm"]["collective-permute"] == 3 and r3["hlo_cm"]["all-gather"] == 0
    assert r3["hlo_jit"]["all-gather"] >= 1

    r4 = run_fsdp_tp_parity()
    print(
        f"[10.1.2 fsdp_tp_parity] loss={r4['loss_ref']:.6f} "
        f"| jit_err(loss={r4['loss_jit_err']:.2e}, dX={r4['jit_dx_rel']:.2e}, dWi={r4['jit_dwin_rel']:.2e}, dWo={r4['jit_dwout_rel']:.2e}) "
        f"| sm_err(loss={r4['loss_sm_err']:.2e}, dX={r4['sm_dx_rel']:.2e}, dWi={r4['sm_dwin_rel']:.2e}, dWo={r4['sm_dwout_rel']:.2e}) "
        f"| a2a_err={r4['a2a_max_err']:.2e}"
    )
    for k in ("jit_dx_rel", "jit_dwin_rel", "jit_dwout_rel", "sm_dx_rel", "sm_dwin_rel", "sm_dwout_rel"):
        assert r4[k] < 1e-5
    assert r4["a2a_max_err"] == 0.0

    r5 = run_all_exercises()
    print(
        f"[Ex 10.1 AllReduce CM] tiled_rel={r5['ex10_1']['tiled_rel_err']:.3e} (HLO={r5['ex10_1']['hlo_tiled']}) "
        f"| ring_rel={r5['ex10_1']['ring_rel_err']:.3e} (HLO={r5['ex10_1']['hlo_ring']})"
    )
    print(
        f"[Ex 10.2 ReduceScatter CM] rel_err={r5['ex10_2']['rel_err']:.3e} (HLO={r5['ex10_2']['hlo']})"
    )
    print(
        f"[Ex 10.3 Transformer MLP] fwd_rel={r5['ex10_3']['fwd_rel_err']:.3e} "
        f"loss_err={r5['ex10_3']['loss_abs_err']:.3e} "
        f"grads(dX={r5['ex10_3']['dx_rel_err']:.3e}, dWi={r5['ex10_3']['dwi_rel_err']:.3e}, dWo={r5['ex10_3']['dwo_rel_err']:.3e}) "
        f"HLO={r5['ex10_3']['hlo_fwd']}"
    )
    print(
        f"[Ex 10.4 Bidirectional CM] RS_bidi_rel={r5['ex10_4']['rs_bidi_rel_err']:.3e} (HLO={r5['ex10_4']['hlo_rs_bidi']}) "
        f"| AR_bidi_rel={r5['ex10_4']['ar_bidi_rel_err']:.3e} (HLO={r5['ex10_4']['hlo_ar_bidi']})"
    )
    assert r5["ex10_1"]["tiled_rel_err"] < 1e-5
    assert r5["ex10_1"]["ring_rel_err"] < 1e-5
    assert r5["ex10_2"]["rel_err"] < 1e-5
    assert r5["ex10_2"]["hlo"]["collective-permute"] == 3 and r5["ex10_2"]["hlo"]["reduce-scatter"] == 0
    assert r5["ex10_3"]["fwd_rel_err"] < 1e-5
    assert r5["ex10_3"]["dx_rel_err"] < 1e-5
    assert r5["ex10_3"]["dwi_rel_err"] < 1e-5
    assert r5["ex10_3"]["dwo_rel_err"] < 1e-5
    assert r5["ex10_4"]["rs_bidi_rel_err"] < 1e-5
    assert r5["ex10_4"]["ar_bidi_rel_err"] < 1e-5
    assert r5["ex10_4"]["hlo_rs_bidi"]["collective-permute"] == 6
    assert r5["ex10_4"]["hlo_ar_bidi"]["collective-permute"] == 12

    print("ALL CH10 EXAMPLES PASSED.")


if __name__ == "__main__":
    main()
