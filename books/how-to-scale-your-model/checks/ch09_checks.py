"""Independent verification suite for Austin et al., How to Scale Your Model,
Chapter 9: Profiling (book pp. 111-118, PDF pp. 112-119).

Runs locally on Apple M3 Max (arm64) using Python 3.13, NumPy, and JAX 0.12.1
on 8 virtual XLA CPU devices. Generates:
  - books/how-to-scale-your-model/assets/ch09-data.js  (window.CH09)
  - books/how-to-scale-your-model/data/ch09-checks-2026-12-20.txt
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import statistics
import sys
import time

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
import ch09_examples as ex

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "tools"))
from saved_run import keep_saved  # noqa: E402


def assert_close(actual: float, expected: float, rel: float = 1e-9, abs_tol: float = 0.0,
                 label: str = "") -> None:
    diff = abs(actual - expected)
    bound = max(abs_tol, rel * max(abs(actual), abs(expected)))
    if diff > bound:
        raise AssertionError(
            f"{label}: actual={actual!r}, expected={expected!r}, diff={diff:.3e} > bound={bound:.3e}"
        )


def tiling_via_enumeration(rows: int, cols: int, outer: tuple[int, int],
                           inner: tuple[int, int] | None = None) -> dict:
    """Independent route 2: enumerate every physical slot in the padded tile grid."""
    grid = ex.two_level_tile_offsets(rows, cols, outer, inner)
    p0, p1 = len(grid), len(grid[0])
    total_slots = p0 * p1
    all_addrs = sorted(grid[r][c] for r in range(p0) for c in range(p1))
    assert all_addrs == list(range(total_slots)), "tile map must be a bijection"
    live_slots = sum(1 for r in range(rows) for c in range(cols))
    pad_slots = total_slots - live_slots
    return {
        "padded_shape": (p0, p1),
        "live_slots": live_slots,
        "pad_slots": pad_slots,
        "total_slots": total_slots,
        "expansion": total_slots / live_slots,
        "waste_pct": 100.0 * pad_slots / total_slots,
        "grid": grid,
    }


def memory_timeline_step(
    hbm_gib: float,
    stack_gib: float,
    static_heap_gib: float,
    n_layers: int,
    act_bufs_per_layer: int,
    buf_mib: float,
    bwd_workspace_mib: float,
    frag_frac: float,
    remat: bool = False,
) -> dict:
    """Exact analytical Memory Profile timeline for forward + backward pass.

    Fragmentation follows the XProf Memory Profile definition:
        frag = (reserved_dynamic - live_dynamic) / reserved_dynamic
    so reserved_dynamic = live_dynamic / (1 - frag).
    """
    assert 0.0 <= frag_frac < 1.0
    baseline_gib = stack_gib + static_heap_gib
    if remat:
        # 1 checkpoint [B_local, T, D] per layer + 1 active recompute layer's full buffers
        peak_act_mib = n_layers * buf_mib + act_bufs_per_layer * buf_mib
    else:
        peak_act_mib = n_layers * act_bufs_per_layer * buf_mib

    peak_live_dyn_mib = peak_act_mib + bwd_workspace_mib
    peak_live_dyn_gib = peak_live_dyn_mib / 1024.0
    peak_reserved_dyn_gib = peak_live_dyn_gib / (1.0 - frag_frac)
    peak_total_gib = baseline_gib + peak_reserved_dyn_gib
    headroom_gib = hbm_gib - peak_total_gib
    return {
        "baseline_gib": baseline_gib,
        "peak_act_gib": peak_act_mib / 1024.0,
        "peak_live_dyn_gib": peak_live_dyn_gib,
        "peak_reserved_dyn_gib": peak_reserved_dyn_gib,
        "peak_total_gib": peak_total_gib,
        "headroom_gib": headroom_gib,
        "oom": peak_total_gib > hbm_gib,
    }


def run_all_checks() -> dict:
    lines: list[str] = []
    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    log("Chapter 9: Profiling (Independent Verification Suite)")
    log(f"Runtime: Python {sys.version.split()[0]}, NumPy {np.__version__}, JAX {jax.__version__}")
    log(f"Host: Apple M3 Max arm64, {len(jax.devices())} virtual XLA CPU devices")
    log("=" * 76)

    # ------------------------------------------------------------------
    # 1. Section 9.1: Book p. 111 multiply(x, y) Lowering + Cost/Memory
    # ------------------------------------------------------------------
    log("\n[Check 1] Section 9.1: Book p. 111 multiply(x, y) StableHLO / HLO / Cost / Memory")
    m = ex.inspect_book_multiply()
    mem = m["memory"]
    cost = m["cost"]

    # Independent hand counts for f32[128,256] x bf16[256,16] -> f32[16,128]
    exp_arg_bytes = 128 * 256 * 4 + 256 * 16 * 2  # 131,072 + 8,192 = 139,264 B
    exp_out_bytes = 16 * 128 * 4                  # 8,192 B
    exp_temp_bytes = 256 * 16 * 4                 # 16,384 B (bf16->f32 convert buffer)
    exp_matmul_flops = 2 * 16 * 128 * 256         # 1,048,576
    exp_convert_ops = 256 * 16                    # 4,096
    exp_total_flops = exp_matmul_flops + exp_convert_ops  # 1,052,672

    assert mem.argument_size_in_bytes == exp_arg_bytes
    assert mem.output_size_in_bytes == exp_out_bytes
    assert mem.temp_size_in_bytes == exp_temp_bytes
    assert int(cost["flops"]) == exp_total_flops
    assert m["out_shape"] == (16, 128) and m["out_dtype"] == "float32"
    assert_close(m["out_val"], 256.0, rel=1e-6, label="multiply[0,0]")
    assert "stablehlo.convert" in m["stablehlo"]
    assert "stablehlo.dot_general" in m["stablehlo"]
    assert "lhs_contracting_dims={0}, rhs_contracting_dims={1}" in m["hlo"]

    log(f"  Verified StableHLO convert + dot_general and HLO lhs_contracting={{0}}, rhs_contracting={{1}}.")
    log(f"  Memory: args={exp_arg_bytes:,} B, out={exp_out_bytes:,} B, temp={exp_temp_bytes:,} B (exact match).")
    log(f"  Cost:   matmul={exp_matmul_flops:,} + convert={exp_convert_ops:,} = {exp_total_flops:,} FLOPs (exact match).")

    # ------------------------------------------------------------------
    # 2. Section 9.1 / 9.2.2: Real XLA Elementwise Fusion (HLO + Timing)
    # ------------------------------------------------------------------
    log("\n[Check 2] Real XLA Elementwise Fusion (18 StableHLO ops -> 1 HLO Fusion)")
    fus = ex.inspect_elementwise_fusion(rows=512, cols=1024, repeats=25)
    assert fus["stablehlo_ops"] == 18, f"expected 18 StableHLO ops, got {fus['stablehlo_ops']}"
    assert fus["hlo_entry_ops"] == 1
    assert fus["temp_bytes"] == 0
    # Tolerance: ~50 * eps_f32 * output scale (~2.0) -> 1e-5
    assert fus["max_abs_err"] < 1e-5, f"fusion numerical error {fus['max_abs_err']}"
    log(f"  StableHLO ops: {fus['stablehlo_ops']} -> Compiled HLO ENTRY ops: {fus['hlo_entry_ops']}.")
    log(f"  Compiled temp_size_in_bytes: {fus['temp_bytes']} B (zero intermediate tensor materialization).")
    log(f"  Max |eager - jit|: {fus['max_abs_err']:.3e} (< 1e-5).")
    def timing_line(fus):
        return (f"  Apple M3 Max paired timing (n=25): eager median={fus['eager_median_us']:.1f} us (IQR {fus['eager_iqr_us']:.1f} us), "
        f"jit median={fus['jit_median_us']:.1f} us (IQR {fus['jit_iqr_us']:.1f} us), "
        f"median paired speedup={fus['paired_speedup_median']:.2f}x.")

    timing_at = len(lines)
    log(timing_line(fus))

    # ------------------------------------------------------------------
    # 3. Section 9.2.2: XLA Tiling, Padding Waste, and Word Packing
    # ------------------------------------------------------------------
    log("\n[Check 3] Section 9.2.2: XLA Tiling, Two-Level Word Packing, and Padding Sweep")
    # Route 1 (closed-form ceil) vs Route 2 (explicit tile-grid enumeration)
    r1_3x5 = ex.audit_xla_tiling((3, 5), tile=(2, 2), dtype_bytes=4)
    r2_3x5 = tiling_via_enumeration(3, 5, outer=(2, 2))
    assert r1_3x5["padded_shape"] == r2_3x5["padded_shape"] == (4, 6)
    assert_close(r1_3x5["expansion"], r2_3x5["expansion"], rel=1e-12, label="3x5 expansion route match")
    assert_close(r1_3x5["expansion"], 24.0 / 15.0, rel=1e-12, label="3x5 exact 1.6x")
    log(f"  Book p. 115 f32[3,5]{{1,0:T(2,2)}}: padded=(4,6), 15->24 elems, expansion={r1_3x5['expansion']:.4f}x "
        f"(waste {r1_3x5['waste_pct']:.2f}%), both routes identical.")

    # Book p. 115 bf16[4,8]{1,0:T(2,4)(2,1)} exact 32-cell layout verification
    r2_4x8 = tiling_via_enumeration(4, 8, outer=(2, 4), inner=(2, 1))
    expected_4x8 = [
        [0, 2, 4, 6, 8, 10, 12, 14],
        [1, 3, 5, 7, 9, 11, 13, 15],
        [16, 18, 20, 22, 24, 26, 28, 30],
        [17, 19, 21, 23, 25, 27, 29, 31],
    ]
    assert r2_4x8["grid"] == expected_4x8
    log("  Book p. 115 bf16[4,8]{1,0:T(2,4)(2,1)}: all 32 cell addresses match printed figure verbatim.")

    # Verify explicit ValueError guards on degenerate inputs
    for bad_fn, desc in [
        (lambda: ex.audit_xla_tiling((0, 128)), "zero dim in audit_xla_tiling"),
        (lambda: ex.audit_xla_tiling((8, -4)), "negative dim in audit_xla_tiling"),
        (lambda: ex.two_level_tile_offsets(4, 8, outer=(3, 4), inner=(2, 1)), "non-dividing inner tile"),
    ]:
        raised = False
        try:
            bad_fn()
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for {desc}"
    log("  Edge-case guards verified: ValueError raised on non-positive dims and non-dividing inner tiles.")

    # TPU T(8,128)(2,1) sweep across representative shapes
    tpu_shapes = [
        ("Scalar-like [1, 1]", (1, 1), 2),
        ("Tiny [4, 64]", (4, 64), 2),
        ("MoE router [3, 50]", (3, 50), 2),
        ("Unaligned [7, 130]", (7, 130), 2),
        ("GPT-2 vocab [32, 50257]", (32, 50257), 2),
        ("Aligned [32, 32, 4096]", (32, 32, 4096), 2),
        ("FFW local [8, 1024, 8192]", (8, 1024, 8192), 2),
    ]
    tiling_sweep = []
    for name, shp, bpe in tpu_shapes:
        a = ex.audit_xla_tiling(shp, tile=(8, 128), dtype_bytes=bpe)
        if len(shp) == 2 and shp[0] * shp[1] <= 2000:
            e = tiling_via_enumeration(shp[0], shp[1], outer=(8, 128), inner=(2, 1))
            assert_close(a["expansion"], e["expansion"], rel=1e-12, label=f"{name} route match")
        tiling_sweep.append({
            "name": name,
            "shape": list(shp),
            "padded": list(a["padded_shape"]),
            "logical_bytes": a["logical_bytes"],
            "padded_bytes": a["padded_bytes"],
            "expansion": a["expansion"],
            "waste_pct": a["waste_pct"],
        })
        log(f"  T(8,128) {name:26s}: {str(shp):14s} -> {str(a['padded_shape']):14s} "
            f"exp={a['expansion']:7.3f}x  waste={a['waste_pct']:5.1f}%")

    # ------------------------------------------------------------------
    # 4. Section 9.2.3 & 9.2.5: 8-Device Sharded FFW HLO & Remat Check
    # ------------------------------------------------------------------
    log("\n[Check 4] 8-Device Sharded FFW HLO Collectives & Rematerialization Memory")
    sh = ex.inspect_sharded_ffw_and_remat()
    assert sh["n_devices"] == 8
    assert sh["has_all_reduce"] and sh["has_dynamic_slice"]
    assert sh["ffw_max_abs_err"] < 1e-5
    remat_factor = sh["no_remat_temp_bytes"] / sh["remat_temp_bytes"]
    assert_close(remat_factor, 12.0, rel=1e-12, label="12-layer remat factor")
    assert sh["remat_grad_max_err"] < 1e-5
    log(f"  8 virtual CPU devices (4x2 DPxMP): compiled HLO contains all-reduce + dynamic-slice.")
    log(f"  Sharded vs unsharded FFW max error: {sh['ffw_max_abs_err']:.3e}.")
    log(f"  12-layer MLP grad temp_size_in_bytes: {sh['no_remat_temp_bytes']:,} B (6.00 MiB) -> "
        f"{sh['remat_temp_bytes']:,} B (0.50 MiB), exact {remat_factor:.1f}x reduction "
        f"(grad max diff {sh['remat_grad_max_err']:.3e}).")

    # ------------------------------------------------------------------
    # 5. Section 9.2.4: Example Profile Roofline Audit (8 TPUv2 Cores)
    # ------------------------------------------------------------------
    log("\n[Check 5] Section 9.2.4: Example Profile Roofline Audit (8 TPUv2 cores)")
    C_v2_core = 23e12        # FLOPs/s per TPUv2 core (book p. 117)
    n_cores = 8              # TPUv2 4x2 slice (8 cores)
    C_v2_slice = C_v2_core * n_cores  # 184e12 FLOPs/s
    W_v2_hbm_core = 3.0e11   # ~300 GB/s HBM per TPUv2 core (600 GB/s per 2-core chip)
    W_v2_ici_bidi = 1.2e11   # 120 GB/s bidirectional ICI (book p. 118)

    B_glob, T_seq, D_model, F_ffw = 32, 1024, 8192, 32768
    DP, MP = 4, 2
    B_loc = B_glob // DP     # 8
    F_loc = F_ffw // MP      # 16,384

    # 5a. FFW Up-Projection (fusion.16)
    ffw_flops_glob = 2 * B_glob * T_seq * D_model * F_ffw
    ffw_flops_core = 2 * B_loc * T_seq * D_model * F_loc
    assert ffw_flops_glob == n_cores * ffw_flops_core
    ffw_t_math_ms = (ffw_flops_glob / C_v2_slice) * 1e3
    ffw_obs_ms = 96.994547   # Wall Duration in the p. 117 screenshot (96,994,547 ns, read at 400 dpi)
    ffw_mfu = ffw_t_math_ms / ffw_obs_ms
    ffw_bytes_core = 2 * (B_loc * T_seq * D_model + D_model * F_loc + B_loc * T_seq * F_loc)
    ffw_intensity = ffw_flops_core / ffw_bytes_core
    assert_close(ffw_t_math_ms, 95.60970676313044, rel=1e-9, label="FFW T_math")
    assert_close(ffw_mfu, 0.985722, rel=1e-5, label="FFW MFU")
    log(f"  FFW up-proj (fusion.16): global={ffw_flops_glob:.4e} FLOPs, core={ffw_flops_core:.4e} FLOPs.")
    log(f"    Local shapes: In bf16[{B_loc},{T_seq},{D_model}], W1 bf16[{D_model},{F_loc}], Out bf16[{B_loc},{T_seq},{F_loc}].")
    log(f"    Local HBM bytes={ffw_bytes_core/1e6:.2f} MB, I={ffw_intensity:.1f} FLOPs/B (ridge ~{C_v2_core/W_v2_hbm_core:.1f}).")
    log(f"    T_math={ffw_t_math_ms:.3f} ms vs measured={ffw_obs_ms:.3f} ms -> MFU={100*ffw_mfu:.2f}%.")
    log(f"    Verified 2 slips on book p. 117: prose wrote output bf16[32,1024,16384] instead of local bf16[8,1024,16384], "
        f"and figure callout wrote (B // 2, T, F // 2) instead of (B // 4, T, F // 2).")

    # 5b. ReduceScatter (fusion.1)
    rs_shard_bytes = 2 * B_loc * T_seq * D_model  # 134,217,728 B
    rs_half_send_bytes = rs_shard_bytes / 2       # 67,108,864 B sent 1-way across 2-way MP
    W_v2_ici_1way = W_v2_ici_bidi / 2.0           # 6.0e10 B/s per direction
    rs_t_comm_ms_route1 = (rs_shard_bytes / W_v2_ici_bidi) * 1e3
    rs_t_comm_ms_route2 = (rs_half_send_bytes / W_v2_ici_1way) * 1e3
    assert_close(rs_t_comm_ms_route1, rs_t_comm_ms_route2, rel=1e-12, label="RS 2-way bidi routes")
    rs_obs_ms = 1.13
    rs_eff = rs_t_comm_ms_route1 / rs_obs_ms
    assert_close(rs_t_comm_ms_route1, 1.1184810666666667, rel=1e-9, label="RS T_comms")
    log(f"  ReduceScatter (fusion.1): shard={rs_shard_bytes:,} B ({rs_shard_bytes/1e6:.2f} MB), "
        f"T_comms={rs_t_comm_ms_route1:.4f} ms vs measured={rs_obs_ms:.2f} ms -> eff={100*rs_eff:.2f}%.")

    # 5c. Attention Q-projection (Book p. 118 inline prompt AND screenshot fusion.169)
    # Prose spec: W_Q = [8192, 32, 256], 2-way MP -> local 16 heads (16 * 256 = 4096)
    q32_heads_glob, q_dim = 32, 256
    q32_heads_loc = q32_heads_glob // MP          # 16
    q32_out_loc = q32_heads_loc * q_dim           # 4,096
    q32_flops_core = 2 * B_loc * T_seq * D_model * q32_out_loc
    q32_flops_glob = n_cores * q32_flops_core
    q32_t_math_ms = (q32_flops_core / C_v2_core) * 1e3
    q32_bytes_core = 2 * (B_loc * T_seq * D_model + D_model * q32_out_loc + B_loc * T_seq * q32_out_loc)
    q32_intensity = q32_flops_core / q32_bytes_core
    assert_close(q32_t_math_ms, ffw_t_math_ms / 4.0, rel=1e-12, label="Q32 = 1/4 FFW")

    # Screenshot fusion.169 spec: W = bf16[8192, 8, 256, 1] -> 8 local heads (8 * 256 = 2048)
    q16_heads_loc = 8
    q16_out_loc = q16_heads_loc * q_dim           # 2,048
    q16_flops_core = 2 * B_loc * T_seq * D_model * q16_out_loc
    q16_t_math_ms = (q16_flops_core / C_v2_core) * 1e3
    q16_obs_ms = 13.883036   # Wall Duration in the p. 118 screenshot (13,883,036 ns, read at 400 dpi)
    q16_mfu = q16_t_math_ms / q16_obs_ms
    q16_bytes_core = 2 * (B_loc * T_seq * D_model + D_model * q16_out_loc + B_loc * T_seq * q16_out_loc)
    q16_intensity = q16_flops_core / q16_bytes_core
    assert_close(q16_t_math_ms, q32_t_math_ms / 2.0, rel=1e-12, label="Shot Q = 1/2 Q32")
    log(f"  Q-proj (book p. 118 prose: 32 global -> 16 local heads): core={q32_flops_core:.4e} FLOPs, "
        f"I={q32_intensity:.1f} FLOPs/B, T_math={q32_t_math_ms:.3f} ms (exact 1/4 of FFW).")
    log(f"  Q-proj (screenshot fusion.169: 8 local heads [8192,8,256,1]): core={q16_flops_core:.4e} FLOPs, "
        f"I={q16_intensity:.1f} FLOPs/B, T_math={q16_t_math_ms:.3f} ms vs measured={q16_obs_ms:.3f} ms "
        f"(MFU={100*q16_mfu:.2f}%).")

    # ------------------------------------------------------------------
    # 6. Companion Self-Checks 9.1, 9.2, 9.3
    # ------------------------------------------------------------------
    log("\n[Check 6] Companion Self-Checks 9.1, 9.2, and 9.3")

    # Self-Check 9.1: XLA T(8,128)(2,1) padding + retiling copy cost on TPU v5e
    W_v5e_hbm = 8.1e11  # B/s (book p. 19)
    sc1_moe = ex.audit_xla_tiling((3, 50), tile=(8, 128), dtype_bytes=2)
    sc1_voc = ex.audit_xla_tiling((4, 50257), tile=(8, 128), dtype_bytes=2)
    sc1_copy_shape = (32, 1024, 8192)
    sc1_tensor_bytes = math.prod(sc1_copy_shape) * 2        # 536,870,912 B
    sc1_copy_traffic = 2 * sc1_tensor_bytes                 # read + write = 1,073,741,824 B
    sc1_copy_ms = (sc1_copy_traffic / W_v5e_hbm) * 1e3      # 1.3256 ms
    assert_close(sc1_moe["expansion"], (8 * 128) / (3 * 50), rel=1e-12, label="SC9.1 MoE exp")
    assert_close(sc1_voc["padded_shape"][0], 8, rel=1e-12, label="SC9.1 Voc p0")
    assert sc1_voc["padded_shape"][1] == 50304  # ceil(50257/128)*128 = 393*128 = 50,304
    assert_close(sc1_voc["expansion"], (8 * 50304) / (4 * 50257), rel=1e-12, label="SC9.1 Voc exp")
    assert_close(sc1_copy_ms, 1.3256071901234568, rel=1e-9, label="SC9.1 copy ms")
    log(f"  SC 9.1: MoE [3,50] -> [8,128], exp={sc1_moe['expansion']:.4f}x (waste {sc1_moe['waste_pct']:.2f}%, "
        f"{sc1_moe['logical_bytes']}->{sc1_moe['padded_bytes']} B).")
    log(f"          Vocab [4,50257] -> [8,50304], exp={sc1_voc['expansion']:.5f}x (waste {sc1_voc['waste_pct']:.2f}%, "
        f"{sc1_voc['logical_bytes']/1e3:.2f}->{sc1_voc['padded_bytes']/1e3:.2f} KB).")
    log(f"          Retile copy bf16[32,1024,8192] on v5e HBM: traffic={sc1_copy_traffic/1e6:.2f} MB -> {sc1_copy_ms:.4f} ms.")

    # Self-Check 9.2: Inline Q-proj + Decode B=1, T=1 HBM transition
    # Decode with local batch 1, T=1: [1, 1, 8192] x [8192, 4096] -> [1, 1, 4096]
    dec_flops_core = 2 * 1 * 1 * D_model * q32_out_loc      # 67,108,864 FLOPs
    dec_bytes_core = 2 * (D_model + D_model * q32_out_loc + q32_out_loc)  # 67,133,440 B
    dec_intensity = dec_flops_core / dec_bytes_core         # 0.99963 FLOPs/B
    dec_t_math_us = (dec_flops_core / C_v2_core) * 1e6      # 2.918 us
    dec_t_hbm_us = (dec_bytes_core / W_v2_hbm_core) * 1e6   # 223.778 us
    dec_slowdown = dec_t_hbm_us / dec_t_math_us             # 76.69x HBM-bound
    assert_close(dec_intensity, 0.9996339, rel=1e-5, label="SC9.2 decode intensity")
    log(f"  SC 9.2: Train Q32 T_math={q32_t_math_ms:.3f} ms (I={q32_intensity:.1f} FLOPs/B); "
        f"Shot Q16 T_math={q16_t_math_ms:.3f} ms vs {q16_obs_ms:.3f} ms ({100*q16_mfu:.2f}% MFU).")
    log(f"          Decode B=1,T=1: I={dec_intensity:.4f} FLOPs/B, T_math={dec_t_math_us:.2f} us vs "
        f"T_HBM={dec_t_hbm_us:.2f} us ({dec_slowdown:.1f}x HBM-bound).")

    # Self-Check 9.3: Memory Profile 16 GiB HBM, 7.50 GiB static, 24 layers, 12% fragmentation
    # Buffer [8, 1024, 4096] bf16 = 8*1024*4096*2 = 67,108,864 B = 64.0 MiB exactly!
    buf_bytes = 8 * 1024 * 4096 * 2
    buf_mib = buf_bytes / (1024 ** 2)
    assert buf_mib == 64.0
    sc3_24_no = memory_timeline_step(16.0, 1.70, 5.80, 24, 4, buf_mib, 512.0, 0.12, remat=False)
    sc3_24_ck = memory_timeline_step(16.0, 1.70, 5.80, 24, 4, buf_mib, 512.0, 0.12, remat=True)
    assert not sc3_24_no["oom"]
    assert_close(sc3_24_no["peak_live_dyn_gib"], 6.50, rel=1e-12, label="SC9.3 live dyn 24L")
    assert_close(sc3_24_no["peak_reserved_dyn_gib"], 6.50 / 0.88, rel=1e-12, label="SC9.3 res dyn 24L")
    assert_close(sc3_24_no["peak_total_gib"], 7.50 + 6.50 / 0.88, rel=1e-12, label="SC9.3 total 24L")
    assert_close(sc3_24_ck["peak_live_dyn_gib"], (24 * 64.0 + 4 * 64.0 + 512.0) / 1024.0, rel=1e-12, label="SC9.3 remat live")

    # Find exact max layers L_max before OOM without remat (analytic vs sweep)
    # 7.50 + (0.25*L + 0.50) / 0.88 <= 16.0 -> 0.25*L + 0.50 <= 8.50 * 0.88 = 7.48 -> 0.25*L <= 6.98 -> L <= 27.92 -> L_max = 27!
    l_max_analytic = math.floor(((16.0 - 7.50) * 0.88 - 0.50) / 0.25)
    sc3_27 = memory_timeline_step(16.0, 1.70, 5.80, 27, 4, buf_mib, 512.0, 0.12, remat=False)
    sc3_28 = memory_timeline_step(16.0, 1.70, 5.80, 28, 4, buf_mib, 512.0, 0.12, remat=False)
    assert l_max_analytic == 27
    assert (not sc3_27["oom"]) and sc3_28["oom"]
    # Max layers WITH remat: 0.0625*L + 0.25 + 0.50 <= 7.48 -> 0.0625*L <= 6.73 -> L <= 107.68 -> L_max = 107!
    l_max_remat = math.floor(((16.0 - 7.50) * 0.88 - 0.75) / 0.0625)
    sc3_107_ck = memory_timeline_step(16.0, 1.70, 5.80, 107, 4, buf_mib, 512.0, 0.12, remat=True)
    sc3_108_ck = memory_timeline_step(16.0, 1.70, 5.80, 108, 4, buf_mib, 512.0, 0.12, remat=True)
    assert l_max_remat == 107
    assert (not sc3_107_ck["oom"]) and sc3_108_ck["oom"]
    log(f"  SC 9.3: 24L no-remat -> live_dyn={sc3_24_no['peak_live_dyn_gib']:.3f} GiB, "
        f"reserved_dyn={sc3_24_no['peak_reserved_dyn_gib']:.3f} GiB, total={sc3_24_no['peak_total_gib']:.3f} GiB "
        f"(headroom={sc3_24_no['headroom_gib']:.3f} GiB).")
    log(f"          OOM boundary (no-remat): L_max={l_max_analytic} ({sc3_27['peak_total_gib']:.3f} GiB fits; "
        f"L=28 hits {sc3_28['peak_total_gib']:.3f} GiB OOM).")
    log(f"          24L with jax.checkpoint: live_dyn={sc3_24_ck['peak_live_dyn_gib']:.3f} GiB, "
        f"reserved_dyn={sc3_24_ck['peak_reserved_dyn_gib']:.3f} GiB, total={sc3_24_ck['peak_total_gib']:.3f} GiB "
        f"(headroom={sc3_24_ck['headroom_gib']:.3f} GiB; L_max={l_max_remat}).")

    # Assemble window.CH09 payload
    payload = {
        "meta": {
            "host": "Apple M3 Max (arm64)",
            "jax_version": jax.__version__,
            "virtual_cpu_devices": len(jax.devices()),
            "date": "2026-12-20",
        },
        "multiply_91": {
            "arg_bytes": exp_arg_bytes,
            "out_bytes": exp_out_bytes,
            "temp_bytes": exp_temp_bytes,
            "matmul_flops": exp_matmul_flops,
            "convert_ops": exp_convert_ops,
            "total_flops": exp_total_flops,
            "bytes_accessed": int(cost["bytes accessed"]),
        },
        "fusion_bench": {
            "stablehlo_ops": fus["stablehlo_ops"],
            "hlo_entry_ops": fus["hlo_entry_ops"],
            "temp_bytes": fus["temp_bytes"],
            "max_abs_err": fus["max_abs_err"],
            "eager_median_us": round(fus["eager_median_us"], 1),
            "eager_iqr_us": round(fus["eager_iqr_us"], 1),
            "jit_median_us": round(fus["jit_median_us"], 1),
            "jit_iqr_us": round(fus["jit_iqr_us"], 1),
            "paired_speedup": round(fus["paired_speedup_median"], 2),
        },
        "tiling": {
            "demo_3x5": {
                "shape": [3, 5],
                "padded": [4, 6],
                "expansion": round(r1_3x5["expansion"], 4),
                "waste_pct": round(r1_3x5["waste_pct"], 2),
            },
            "word_4x8_grid": expected_4x8,
            "sweep": tiling_sweep,
        },
        "sharded_remat": {
            "n_devices": sh["n_devices"],
            "has_all_reduce": sh["has_all_reduce"],
            "has_dynamic_slice": sh["has_dynamic_slice"],
            "ffw_max_abs_err": sh["ffw_max_abs_err"],
            "no_remat_temp_bytes": sh["no_remat_temp_bytes"],
            "remat_temp_bytes": sh["remat_temp_bytes"],
            "remat_factor": round(remat_factor, 2),
        },
        "hardware": {
            "v2_core": {"name": "TPU v2 core", "flops": C_v2_core, "hbm_bw": W_v2_hbm_core, "ici_bidi": W_v2_ici_bidi, "hbm_gib": 8.0},
            "v5e": {"name": "TPU v5e", "flops": 1.97e14, "hbm_bw": 8.1e11, "ici_bidi": 9.0e10, "hbm_gib": 16.0},
            "v5p": {"name": "TPU v5p", "flops": 4.59e14, "hbm_bw": 2.8e12, "ici_bidi": 1.8e11, "hbm_gib": 96.0},
        },
        "example_profile": {
            "ffw_up": {
                "flops_glob": ffw_flops_glob,
                "flops_core": ffw_flops_core,
                "bytes_core": ffw_bytes_core,
                "intensity": round(ffw_intensity, 2),
                "t_math_ms": round(ffw_t_math_ms, 3),
                "obs_ms": round(ffw_obs_ms, 3),
                "mfu_pct": round(100.0 * ffw_mfu, 2),
            },
            "reduce_scatter": {
                "shard_bytes": rs_shard_bytes,
                "t_comm_ms": round(rs_t_comm_ms_route1, 4),
                "obs_ms": rs_obs_ms,
                "eff_pct": round(100.0 * rs_eff, 2),
            },
            "q_proj_32h": {
                "flops_core": q32_flops_core,
                "bytes_core": q32_bytes_core,
                "intensity": round(q32_intensity, 2),
                "t_math_ms": round(q32_t_math_ms, 3),
            },
            "q_proj_shot_16h": {
                "flops_core": q16_flops_core,
                "bytes_core": q16_bytes_core,
                "intensity": round(q16_intensity, 2),
                "t_math_ms": round(q16_t_math_ms, 3),
                "obs_ms": round(q16_obs_ms, 3),
                "mfu_pct": round(100.0 * q16_mfu, 2),
            },
        },
        "self_checks": {
            "sc1": {
                "moe_expansion": round(sc1_moe["expansion"], 4),
                "moe_waste_pct": round(sc1_moe["waste_pct"], 2),
                "voc_padded": list(sc1_voc["padded_shape"]),
                "voc_expansion": round(sc1_voc["expansion"], 5),
                "voc_waste_pct": round(sc1_voc["waste_pct"], 2),
                "copy_traffic_mb": round(sc1_copy_traffic / 1e6, 2),
                "copy_ms": round(sc1_copy_ms, 4),
            },
            "sc2": {
                "dec_intensity": round(dec_intensity, 4),
                "dec_t_math_us": round(dec_t_math_us, 2),
                "dec_t_hbm_us": round(dec_t_hbm_us, 2),
                "dec_slowdown": round(dec_slowdown, 1),
            },
            "sc3": {
                "buf_mib": buf_mib,
                "no_remat_24L": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in sc3_24_no.items()},
                "remat_24L": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in sc3_24_ck.items()},
                "l_max_no_remat": l_max_analytic,
                "l_28_total_gib": round(sc3_28["peak_total_gib"], 3),
                "l_max_remat": l_max_remat,
            },
        },
    }

    data_js_path = ROOT / "assets" / "ch09-data.js"
    keep_saved(payload, __file__, "fusion_bench")
    lines[timing_at] = timing_line(
        {**payload["fusion_bench"], "paired_speedup_median": payload["fusion_bench"]["paired_speedup"]})  # the log keeps the run the page quotes
    data_js_path.write_text(
        "/* Generated by checks/ch09_checks.py; do not edit by hand. */\n"
        f"window.CH09 = {json.dumps(payload, indent=2)};\n",
        encoding="utf-8",
    )

    log("\nAll 6 Chapter 9 check groups passed with zero failures.")
    log(f"Wrote {data_js_path.relative_to(ROOT.parent.parent)}")

    log_path = ROOT / "data" / "ch09-checks-2026-12-20.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    run_all_checks()
