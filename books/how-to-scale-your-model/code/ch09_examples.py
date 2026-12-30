"""Runnable JAX + XLA HLO profiling examples for Austin et al.,
How to Scale Your Model, Chapter 9 (Profiling, book pp. 111-118).

Runs locally on Apple M3 Max (arm64) using virtual XLA CPU devices (no Cloud
TPU pod or XProf TensorBoard server required). Inspects genuine StableHLO,
compiled XLA HLO, fusion reduction, memory_analysis(), cost_analysis(),
8-device sharded collective lowering, and jax.checkpoint peak-memory savings.
"""

from __future__ import annotations

import math
import os
import statistics
import time

# Configure 8 virtual XLA CPU devices before importing jax so the sharded FFW
# example lowers real multi-device SPMD collectives locally.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


# [region: hlo_lowering]
def inspect_book_multiply():
    """Lower the Chapter 9.1 einsum (book p. 111) to StableHLO and XLA HLO."""
    def multiply(x, y):
        # f32[128, 256] (bf) contracted with bf16[256, 16] (fd) -> f32[16, 128] (db)
        return jnp.einsum("bf,fd->db", x, y)

    x = jnp.ones((128, 256), dtype=jnp.float32)
    y = jnp.ones((256, 16), dtype=jnp.bfloat16)

    lowered = jax.jit(multiply).lower(x, y)
    compiled = lowered.compile()

    out = compiled(x, y)
    out.block_until_ready()

    return {
        "stablehlo": lowered.as_text(),
        "hlo": compiled.as_text(),
        "memory": compiled.memory_analysis(),
        "cost": compiled.cost_analysis(),
        "out_shape": tuple(out.shape),
        "out_dtype": str(out.dtype),
        "out_val": float(out[0, 0]),
    }
# [end]


# [region: fusion_inspect]
def inspect_elementwise_fusion(rows: int = 512, cols: int = 1024, repeats: int = 25):
    """Compare unfused eager ops vs one XLA kLoop fusion op (HLO + timing)."""
    def elem_chain(x, a, b):
        # 18 StableHLO ops (mul, add, sigmoid/silu, sub, tanh, add, broadcasts)
        h1 = x * a + b
        h2 = jax.nn.silu(h1)
        h3 = h2 * h1 - 0.25 * x
        return jnp.tanh(h3) + h2

    key = jax.random.key(9)
    x = jax.random.normal(key, (rows, cols), dtype=jnp.float32)
    a = jnp.linspace(0.5, 1.5, cols, dtype=jnp.float32)[None, :]
    b = jnp.linspace(-0.2, 0.2, cols, dtype=jnp.float32)[None, :]

    lowered = jax.jit(elem_chain).lower(x, a, b)
    compiled = lowered.compile()

    shlo_ops = sum(
        1 for line in lowered.as_text().splitlines() if "stablehlo." in line
    )
    entry_block = compiled.as_text().split("ENTRY ")[1]
    hlo_entry_ops = [
        line.strip()
        for line in entry_block.splitlines()
        if "=" in line and "parameter(" not in line
    ]

    # Warm up both paths and check numerical agreement.
    y_eager = elem_chain(x, a, b)
    y_eager.block_until_ready()
    y_jit = compiled(x, a, b)
    y_jit.block_until_ready()
    max_abs_err = float(jnp.max(jnp.abs(y_eager - y_jit)))

    # Paired interleaved timing to cancel background jitter.
    eager_us, jit_us = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out_e = elem_chain(x, a, b)
        out_e.block_until_ready()
        eager_us.append((time.perf_counter() - t0) * 1e6)

        t0 = time.perf_counter()
        out_j = compiled(x, a, b)
        out_j.block_until_ready()
        jit_us.append((time.perf_counter() - t0) * 1e6)

    ratios = [e / j for e, j in zip(eager_us, jit_us)]
    return {
        "stablehlo_ops": shlo_ops,
        "hlo_entry_ops": len(hlo_entry_ops),
        "temp_bytes": int(compiled.memory_analysis().temp_size_in_bytes),
        "max_abs_err": max_abs_err,
        "eager_median_us": statistics.median(eager_us),
        "eager_iqr_us": float(np.subtract(*np.percentile(eager_us, [75, 25]))),
        "jit_median_us": statistics.median(jit_us),
        "jit_iqr_us": float(np.subtract(*np.percentile(jit_us, [75, 25]))),
        "paired_speedup_median": statistics.median(ratios),
    }
# [end]


# [region: tiling_audit]
def audit_xla_tiling(shape: tuple[int, ...], tile: tuple[int, int] = (8, 128),
                     dtype_bytes: int = 2) -> dict:
    """Compute exact XLA 2D minor-dimension padding for T(t0, t1) layouts."""
    if len(shape) < 2:
        raise ValueError("shape must have at least 2 dimensions for 2D tiling")
    if any(d <= 0 for d in shape):
        raise ValueError("all shape dimensions must be positive")
    t0, t1 = tile
    if t0 <= 0 or t1 <= 0:
        raise ValueError("tile dimensions must be positive")
    if dtype_bytes <= 0:
        raise ValueError("dtype_bytes must be positive")
    leading = shape[:-2]
    d0, d1 = shape[-2], shape[-1]
    p0 = math.ceil(d0 / t0) * t0
    p1 = math.ceil(d1 / t1) * t1

    lead_elems = math.prod(leading) if leading else 1
    logical_elems = lead_elems * d0 * d1
    padded_elems = lead_elems * p0 * p1
    expansion = padded_elems / logical_elems
    waste_frac = 1.0 - (logical_elems / padded_elems)
    return {
        "shape": shape,
        "padded_shape": leading + (p0, p1),
        "tile": tile,
        "logical_bytes": logical_elems * dtype_bytes,
        "padded_bytes": padded_elems * dtype_bytes,
        "expansion": expansion,
        "waste_pct": 100.0 * waste_frac,
    }


def two_level_tile_offsets(rows: int, cols: int, outer: tuple[int, int],
                           inner: tuple[int, int] | None = None) -> list[list[int]]:
    """Map logical (r, c) coordinates to sequential memory indices.

    Matches XLA row-major {1,0:T(o0,o1)(i0,i1)} layout on book p. 115:
    outer tiles walk row-major; within each outer tile, inner tiles walk
    row-major; inside each inner tile, elements walk row-major.
    """
    if rows <= 0 or cols <= 0:
        raise ValueError("rows and cols must be positive")
    o0, o1 = outer
    i0, i1 = inner if inner is not None else (1, 1)
    if o0 <= 0 or o1 <= 0 or i0 <= 0 or i1 <= 0:
        raise ValueError("outer and inner tile dimensions must be positive")
    if o0 % i0 != 0 or o1 % i1 != 0:
        raise ValueError("inner tile must evenly divide outer tile")
    p0 = math.ceil(rows / o0) * o0
    p1 = math.ceil(cols / o1) * o1

    grid = [[-1 for _ in range(p1)] for _ in range(p0)]
    addr = 0
    for tr in range(0, p0, o0):
        for tc in range(0, p1, o1):
            for ir in range(0, o0, i0):
                for ic in range(0, o1, i1):
                    for rr in range(i0):
                        for cc in range(i1):
                            grid[tr + ir + rr][tc + ic + cc] = addr
                            addr += 1
    return grid
# [end]


# [region: sharded_hlo_remat]
def inspect_sharded_ffw_and_remat():
    """Inspect 8-device (DP=4, MP=2) FFW HLO collectives and checkpoint memory."""
    devices = jax.devices()
    mesh = Mesh(np.array(devices[:8]).reshape(4, 2), ("dp", "mp"))

    def ffw_block(x, w_in, w_out):
        # Local DP=4 shards batch; MP=2 shards F so w_out triggers all-reduce + slice.
        h = jax.nn.gelu(jnp.einsum("btd,df->btf", x, w_in))
        return jnp.einsum("btf,fd->btd", h, w_out)

    key = jax.random.key(909)
    k1, k2, k3 = jax.random.split(key, 3)
    x_host = jax.random.normal(k1, (16, 64, 128), dtype=jnp.float32) * 0.1
    w1_host = jax.random.normal(k2, (128, 512), dtype=jnp.float32) * 0.1
    w2_host = jax.random.normal(k3, (512, 128), dtype=jnp.float32) * 0.1

    sx = NamedSharding(mesh, P("dp", None, None))
    sw1 = NamedSharding(mesh, P(None, "mp"))
    sw2 = NamedSharding(mesh, P("mp", None))
    sout = NamedSharding(mesh, P("dp", None, "mp"))

    x_sh = jax.device_put(x_host, sx)
    w1_sh = jax.device_put(w1_host, sw1)
    w2_sh = jax.device_put(w2_host, sw2)

    comp_ffw = jax.jit(ffw_block, out_shardings=sout).lower(x_sh, w1_sh, w2_sh).compile()
    hlo_text = comp_ffw.as_text()
    y_sh = np.asarray(comp_ffw(x_sh, w1_sh, w2_sh))
    y_ref = np.asarray(ffw_block(x_host, w1_host, w2_host))
    ffw_err = float(np.max(np.abs(y_sh - y_ref)))

    # Rematerialization: 12-layer MLP gradient peak temp_size_in_bytes
    def deep_mlp(params, x, use_ckpt: bool):
        def layer(h, w):
            return jax.nn.silu(h @ w)
        fn = jax.checkpoint(layer) if use_ckpt else layer
        h = x
        for w in params:
            h = fn(h, w)
        return jnp.sum(h * h)

    ws = [jnp.full((256, 256), 0.01 * (i + 1) / 12.0, dtype=jnp.float32) for i in range(12)]
    xin = jnp.ones((256, 256), dtype=jnp.float32) * 0.1

    c_no = jax.jit(jax.grad(lambda p, x: deep_mlp(p, x, False))).lower(ws, xin).compile()
    c_ck = jax.jit(jax.grad(lambda p, x: deep_mlp(p, x, True))).lower(ws, xin).compile()

    g_no = c_no(ws, xin)
    g_ck = c_ck(ws, xin)
    grad_err = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(g_no, g_ck))

    return {
        "n_devices": len(devices),
        "has_all_reduce": "all-reduce(" in hlo_text,
        "has_dynamic_slice": "dynamic-slice" in hlo_text,
        "ffw_max_abs_err": ffw_err,
        "ffw_temp_bytes": int(comp_ffw.memory_analysis().temp_size_in_bytes),
        "no_remat_temp_bytes": int(c_no.memory_analysis().temp_size_in_bytes),
        "remat_temp_bytes": int(c_ck.memory_analysis().temp_size_in_bytes),
        "remat_grad_max_err": grad_err,
    }
# [end]


def main():
    print("Chapter 9: Profiling (JAX + XLA CPU local verification on Apple M3 Max)")
    print(f"JAX {jax.__version__}, devices: {len(jax.devices())} virtual XLA CPU devices")
    print("=" * 72)

    # 1. Book p. 111 multiply lowering
    m = inspect_book_multiply()
    mem = m["memory"]
    cost = m["cost"]
    print("\n[1] Book 9.1 multiply(x, y) Lowering & Cost/Memory Analysis")
    print(f"  Output: {m['out_dtype']}{list(m['out_shape'])}, val[0,0] = {m['out_val']:.1f}")
    print(f"  Memory: args={mem.argument_size_in_bytes:,} B, "
          f"out={mem.output_size_in_bytes:,} B, temp={mem.temp_size_in_bytes:,} B")
    print(f"  Cost:   flops={int(cost['flops']):,}, "
          f"bytes_accessed={int(cost['bytes accessed']):,}")
    assert m["out_shape"] == (16, 128)
    assert abs(m["out_val"] - 256.0) < 1e-4
    assert mem.argument_size_in_bytes == 128 * 256 * 4 + 256 * 16 * 2
    assert mem.output_size_in_bytes == 16 * 128 * 4
    assert mem.temp_size_in_bytes == 256 * 16 * 4
    assert int(cost["flops"]) == 2 * 16 * 128 * 256 + 256 * 16

    # 2. Elementwise fusion inspection + timing
    f = inspect_elementwise_fusion()
    print("\n[2] Elementwise Chain Fusion (StableHLO -> Compiled HLO + Timing)")
    print(f"  StableHLO ops:   {f['stablehlo_ops']}")
    print(f"  HLO ENTRY ops:   {f['hlo_entry_ops']} (temp_size_in_bytes = {f['temp_bytes']})")
    print(f"  Max |eager-jit|: {f['max_abs_err']:.3e}")
    print(f"  Eager median:    {f['eager_median_us']:.1f} us (IQR {f['eager_iqr_us']:.1f} us)")
    print(f"  JIT median:      {f['jit_median_us']:.1f} us (IQR {f['jit_iqr_us']:.1f} us)")
    print(f"  Paired speedup:  {f['paired_speedup_median']:.2f}x")
    assert f["stablehlo_ops"] >= 10
    assert f["hlo_entry_ops"] == 1
    assert f["temp_bytes"] == 0
    assert f["max_abs_err"] < 1e-5

    # 3. XLA Tiling & Two-Level Word Packing
    t_demo = audit_xla_tiling((3, 5), tile=(2, 2), dtype_bytes=4)
    t_word = two_level_tile_offsets(4, 8, outer=(2, 4), inner=(2, 1))
    t_awk = audit_xla_tiling((3, 50), tile=(8, 128), dtype_bytes=2)
    t_q = audit_xla_tiling((8, 1024, 8192), tile=(8, 128), dtype_bytes=2)
    print("\n[3] XLA Tiling & Two-Level Word Packing (Book p. 115)")
    print(f"  f32[3,5] T(2,2): padded={t_demo['padded_shape']}, "
          f"expansion={t_demo['expansion']:.2f}x (waste {t_demo['waste_pct']:.1f}%)")
    print(f"  bf16[4,8] T(2,4)(2,1) row 0: {t_word[0]}")
    print(f"  bf16[4,8] T(2,4)(2,1) row 1: {t_word[1]}")
    print(f"  bf16[3,50] T(8,128): padded={t_awk['padded_shape']}, "
          f"expansion={t_awk['expansion']:.2f}x (waste {t_awk['waste_pct']:.1f}%)")
    print(f"  bf16[8,1024,8192] T(8,128): expansion={t_q['expansion']:.3f}x (waste {t_q['waste_pct']:.1f}%)")
    assert abs(t_demo["expansion"] - 1.6) < 1e-12
    assert t_word[0] == [0, 2, 4, 6, 8, 10, 12, 14]
    assert t_word[1] == [1, 3, 5, 7, 9, 11, 13, 15]
    assert t_word[2] == [16, 18, 20, 22, 24, 26, 28, 30]
    assert t_word[3] == [17, 19, 21, 23, 25, 27, 29, 31]
    assert abs(t_q["expansion"] - 1.0) < 1e-12

    # 4. 8-device sharded FFW HLO & Rematerialization
    s = inspect_sharded_ffw_and_remat()
    remat_ratio = s["no_remat_temp_bytes"] / s["remat_temp_bytes"]
    print("\n[4] 8-Device Sharded FFW HLO Collectives & Rematerialization Memory")
    print(f"  Virtual devices: {s['n_devices']} (4x2 mesh), "
          f"all-reduce={s['has_all_reduce']}, dynamic-slice={s['has_dynamic_slice']}")
    print(f"  Sharded vs unsharded FFW max err: {s['ffw_max_abs_err']:.3e}")
    print(f"  12-layer MLP grad temp bytes: no-ckpt={s['no_remat_temp_bytes']:,} B -> "
          f"ckpt={s['remat_temp_bytes']:,} B ({remat_ratio:.1f}x reduction)")
    print(f"  Grad max |no-ckpt - ckpt|: {s['remat_grad_max_err']:.3e}")
    assert s["has_all_reduce"] and s["has_dynamic_slice"]
    assert s["ffw_max_abs_err"] < 1e-5
    assert abs(remat_ratio - 12.0) < 1e-9
    assert s["remat_grad_max_err"] < 1e-5

    print("\nAll Chapter 9 example self-tests passed.")


if __name__ == "__main__":
    main()
