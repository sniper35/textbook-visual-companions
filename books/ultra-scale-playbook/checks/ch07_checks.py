"""Comprehensive verification suite for Chapter 7 of The Ultra-Scale Playbook (Tazi et al., 2025).

Verifies every numerical claim, analytical formula, algorithmic parity, HBM byte count,
FP8 Hadamard outlier reduction, Apple M3 Max C microbenchmark, and companion self-check,
and generates books/ultra-scale-playbook/assets/ch07-data.js (window.CH07).

Executed locally on Apple M3 Max arm64 CPU with .venv/bin/python (no H100 GPU execution).
"""
from __future__ import annotations

import json
import math
import os
import platform
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from saved_timings import keep_saved  # noqa: E402
from ch07_examples import (  # noqa: E402
    flash_attention_v1,
    flash_attention_v2,
    rmsnorm_swiglu_fused_ref,
    rmsnorm_swiglu_unfused,
    run_c_microbenchmarks,
    standard_attention_ref,
)


def exact_attention_hbm_bytes(
    n_seq: int,
    d_head: int,
    block_r: int,
    block_c: int,
    causal: bool = False,
    elem_bytes: int = 2,
    stat_bytes: int = 4,
) -> dict:
    """Closed-form exact HBM byte counts for Standard Attention, FA-1, and FA-2 (single head)."""
    t_r = math.ceil(n_seq / block_r)
    t_c = math.ceil(n_seq / block_c)

    # Standard: read Q,K (2Nd) + write S (N^2) + read S (N^2) + write P (N^2) + read P (N^2) + read V (Nd) + write O (Nd)
    std_elems = 4 * n_seq * d_head + 4 * n_seq * n_seq
    std_bytes = std_elems * elem_bytes
    std_peak_hbm = (4 * n_seq * d_head + 2 * n_seq * n_seq) * elem_bytes

    # Exact block-level sums (handles non-dividing N and causal upper-triangle skipping)
    fa1_tensor_elems = 2 * n_seq * d_head  # outer loop loads K_j, V_j once each across j
    fa1_stat_scalars = 0
    fa2_tensor_elems = 2 * n_seq * d_head  # outer loop reads Q_i once and writes O_i once
    fa2_stat_scalars = n_seq               # writes L_i once
    active_blocks = 0

    for i in range(t_r):
        r0 = i * block_r
        r1 = min(r0 + block_r, n_seq)
        nr = r1 - r0
        for j in range(t_c):
            c0 = j * block_c
            c1 = min(c0 + block_c, n_seq)
            nc = c1 - c0
            if causal and c0 > r1 - 1:
                continue
            active_blocks += 1
            # FA-1 inner loop: read Q_i, read O_i, write O_i (3*nr*d); read+write m_i, l_i (4*nr)
            fa1_tensor_elems += 3 * nr * d_head
            fa1_stat_scalars += 4 * nr
            # FA-2 inner loop: read K_j, V_j (2*nc*d); O_i, m_i, l_i stay in registers/SRAM
            fa2_tensor_elems += 2 * nc * d_head

    fa1_tensor_bytes = fa1_tensor_elems * elem_bytes
    fa1_stat_bytes = fa1_stat_scalars * stat_bytes
    fa2_tensor_bytes = fa2_tensor_elems * elem_bytes
    fa2_stat_bytes = fa2_stat_scalars * stat_bytes

    # Peak HBM memory: Q, K, V, O + LSE (FA-1 also holds m, l during fwd)
    fa1_peak_hbm = 4 * n_seq * d_head * elem_bytes + 2 * n_seq * stat_bytes
    fa2_peak_hbm = 4 * n_seq * d_head * elem_bytes + n_seq * stat_bytes

    return {
        "N": n_seq,
        "d": d_head,
        "Br": block_r,
        "Bc": block_c,
        "causal": causal,
        "Tr": t_r,
        "Tc": t_c,
        "active_blocks": active_blocks,
        "total_blocks": t_r * t_c,
        "std_tensor_bytes": std_bytes,
        "fa1_tensor_bytes": fa1_tensor_bytes,
        "fa1_total_bytes": fa1_tensor_bytes + fa1_stat_bytes,
        "fa2_tensor_bytes": fa2_tensor_bytes,
        "fa2_total_bytes": fa2_tensor_bytes + fa2_stat_bytes,
        "std_peak_hbm": std_peak_hbm,
        "fa1_peak_hbm": fa1_peak_hbm,
        "fa2_peak_hbm": fa2_peak_hbm,
        "std_over_fa2": std_bytes / fa2_tensor_bytes,
        "fa1_over_fa2": fa1_tensor_bytes / fa2_tensor_bytes,
    }


def hadamard_matrix(n: int) -> np.ndarray:
    """Normalized Walsh-Hadamard orthogonal matrix H of power-of-two size n (H @ H.T == I)."""
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(n)


def quantize_fp8_e4m3(x: np.ndarray, scale: np.ndarray | float) -> np.ndarray:
    """Simulate IEEE/OCP FP8 E4M3FN quantization (max finite value 448, 3 mantissa bits)."""
    y = x / np.maximum(scale, 1e-12)
    y_clip = np.clip(y, -448.0, 448.0)
    # Represent finite exponent/mantissa rounding for normal values (bias 7, min normal 2^-6)
    abs_y = np.abs(y_clip)
    sign = np.sign(y_clip)
    out = np.zeros_like(y_clip)
    sub = abs_y < (2.0 ** -6)
    norm = ~sub & (abs_y > 0)
    # Subnormal step 2^-9
    out[sub] = sign[sub] * np.round(abs_y[sub] / (2.0 ** -9)) * (2.0 ** -9)
    # Normal: exponent e = floor(log2(abs_y)), 3 mantissa bits -> step 2^(e-3)
    if np.any(norm):
        e = np.floor(np.log2(abs_y[norm]))
        step = np.power(2.0, e - 3.0)
        out[norm] = sign[norm] * np.round(abs_y[norm] / step) * step
    return np.clip(out, -448.0, 448.0) * np.maximum(scale, 1e-12)


def main() -> None:
    print(f"Ch 7 Verification Suite | Python {platform.python_version()} | "
          f"{platform.machine()} | PyTorch {torch.__version__} | NumPy {np.__version__}")
    print("Execution host: Apple M3 Max arm64 CPU (H100/A100 specs are inputs, not measurements).\n")

    # ======================================================================
    # CHECK 1: H100 SXM5 & A100 Compute/Memory Hierarchy and Roofline Model
    # ======================================================================
    h100 = {
        "sms": 132,
        "cuda_cores_per_sm": 128,
        "cuda_cores_total": 132 * 128,
        "tensor_cores_per_sm": 4,
        "tensor_cores_total": 132 * 4,
        "sub_partitions_per_sm": 4,
        "warp_size": 32,
        "regs_kib_per_sm": 256,
        "regs_mib_total": 132 * 256 / 1024.0,
        "regs_mb_total": 132 * 256 * 1024 / 1e6,
        "sram_kib_per_sm": 228,
        "sram_mib_total": 132 * 228 / 1024.0,
        "sram_mb_total": 132 * 228 * 1024 / 1e6,
        "sram_bw_tbps": 33.0,
        "l2_mb": 50.0,
        "hbm_gb": 80.0,
        "hbm_bw_tbps": 3.35,
        "fp32_tflops": 67.0,
        "bf16_tflops": 989.0,
        "fp8_tflops": 1979.0,
    }
    h100["ridge_fp32"] = h100["fp32_tflops"] / h100["hbm_bw_tbps"]
    h100["ridge_bf16"] = h100["bf16_tflops"] / h100["hbm_bw_tbps"]
    h100["ridge_fp8"] = h100["fp8_tflops"] / h100["hbm_bw_tbps"]

    a100_40 = {"hbm_gb": 40.0, "hbm_bw_tbps": 1.5, "sram_bw_tbps": 19.0, "bf16_tflops": 312.0}
    a100_80 = {"hbm_gb": 80.0, "hbm_bw_tbps": 2.039, "sram_bw_tbps": 19.0, "bf16_tflops": 312.0}

    assert h100["cuda_cores_total"] == 16896
    assert h100["tensor_cores_total"] == 528
    assert abs(h100["ridge_fp32"] - 20.0) < 1e-12
    assert abs(h100["ridge_bf16"] - 989.0 / 3.35) < 1e-12
    assert abs(h100["ridge_fp8"] - 1979.0 / 3.35) < 1e-12
    assert abs(a100_40["sram_bw_tbps"] / a100_40["hbm_bw_tbps"] - 19.0 / 1.5) < 1e-12

    # Shared-memory square tile B x B arithmetic intensity: 2*B^3 FLOPs / (2*B^2 * elem_bytes) = B / elem_bytes
    tiling_ai = []
    for bt in [1, 8, 16, 32, 64, 128, 256]:
        ai_fp32 = bt / 4.0
        ai_bf16 = bt / 2.0
        # Independent calculation from full K-slice matmul (M=N=K=4096) with B x B tile loads
        m_dim = 4096
        flops = 2.0 * (m_dim ** 3)
        n_tiles = m_dim / bt
        # Each C tile (bt x bt) loads n_tiles of A (bt x bt) and B (bt x bt) -> 2 * bt^2 * n_tiles elems
        # Total C tiles = (m_dim / bt)^2 -> total HBM loads = 2 * m_dim^3 / bt elems
        hbm_elems_tiled = 2.0 * (m_dim ** 3) / bt
        assert abs(flops / (hbm_elems_tiled * 4.0) - ai_fp32) < 1e-12
        assert abs(flops / (hbm_elems_tiled * 2.0) - ai_bf16) < 1e-12
        tiling_ai.append({
            "bt": bt,
            "ai_fp32": ai_fp32,
            "ai_bf16": ai_bf16,
            "fp32_tflops_cap": min(h100["fp32_tflops"], ai_fp32 * h100["hbm_bw_tbps"]),
            "bf16_tflops_cap": min(h100["bf16_tflops"], ai_bf16 * h100["hbm_bw_tbps"]),
        })

    print(f"Check 1 PASS | H100 SXM5: {h100['cuda_cores_total']} CUDA cores, {h100['tensor_cores_total']} Tensor Cores | "
          f"Ridges: FP32={h100['ridge_fp32']:.2f}, BF16={h100['ridge_bf16']:.2f}, FP8={h100['ridge_fp8']:.2f} FLOP/B")

    # ======================================================================
    # CHECK 2: Coalescing, Tiling, Coarsening & Warp Control Divergence
    # ======================================================================
    # Playbook ncu matmul progression (tiles 45-47, verified on high-res p-45.png..p-47.png)
    excessive_sectors = 60_144_222_208
    total_sectors = 70_883_737_600
    excessive_frac = excessive_sectors / total_sectors
    assert abs(excessive_frac - 0.84849112) < 1e-6
    coalesce_gain = 234.57 / 24.85
    assert abs(coalesce_gain - 9.4394366) < 1e-5
    tile_gain = 410.0 / 234.57
    assert abs(tile_gain - 1.747879) < 1e-5

    # Sector rule (CUDA C++ Best Practices Guide): memory is fetched in 32-byte sectors (8 FP32 floats)
    stride_model = []
    for s in [1, 2, 4, 8, 16, 32]:
        sectors = len({(t * s) // 8 for t in range(32)})
        eff = 128.0 / (32 * sectors)
        assert sectors == min(32, 4 * s)
        stride_model.append({"stride": s, "sectors": sectors, "eff": eff, "waste_pct": (1.0 - eff) * 100.0})
    # The rule reproduces both ncu counts on tile 45 exactly for M = N = K = 4096.
    # Per warp and step i: A 32 sectors (4 would do), B 1 broadcast sector. Stores to C: 32 per warp (4 would do).
    n3, n2 = 4096 ** 3, 4096 ** 2
    assert n3 * 33 // 32 + n2 == total_sectors
    assert (n3 + n2) * 28 // 32 == excessive_sectors

    # HBM bytes moved, from the playbook's own throughput and time ratios (tiled time = 0.57 x coalesced time)
    fpb_tiled = 6.6e12 / 410e9
    fpb_coalesced = 6.6e12 * 0.57 / 234.57e9
    assert abs(fpb_tiled / fpb_coalesced - 1.0) < 0.01 and 15.9 < fpb_coalesced < fpb_tiled < 16.2

    # Eager ELU: compare (4+1 B), exp (8), sub (8), mul (8), where (1+4+4+4) per FP32 element, against 8 B fused
    elu_traffic_ratio = (5 + 8 + 8 + 8 + 13) / 8
    assert elu_traffic_ratio == 5.25 and abs(2930 / 575 - 5.1) < 0.05
    # Register bandwidth needed by FP32 FMA at peak: 3 reads + 1 write of 4 B per 2 FLOP
    assert abs(67e12 / 2 * 16 / 1e12 - 536.0) < 1e-9

    # Thread coarsening (TM x TN register tile per thread): SRAM loads per FMA = (TM + TN) / (TM * TN)
    coarsen_model = []
    for tm, tn in [(1, 1), (2, 2), (4, 4), (8, 4), (8, 8)]:
        loads_per_fma = (tm + tn) / (tm * tn)
        reduction = 2.0 / loads_per_fma
        coarsen_model.append({"tm": tm, "tn": tn, "loads_per_fma": loads_per_fma, "mio_cut": reduction})
    assert abs(coarsen_model[2]["loads_per_fma"] - 0.5) < 1e-12
    assert abs(coarsen_model[4]["mio_cut"] - 8.0) < 1e-12

    # Warp divergence efficiency for k-way divergent branch inside 32-thread warp
    div_model = [{"k": k, "eff": 1.0 / k, "waste_pct": (1.0 - 1.0 / k) * 100.0} for k in [1, 2, 3, 4, 8]]
    assert abs(div_model[2]["eff"] - 1.0 / 3.0) < 1e-12

    print(f"Check 2 PASS | Playbook ncu: naive 24.85 GB/s ({excessive_frac*100:.2f}% excessive sectors) -> "
          f"coalesced 234.57 GB/s ({coalesce_gain:.2f}x) -> tiled 410 GB/s (6.6 TFLOP/s, MIO stall ~9.2 cyc/warp) | "
          f"sector rule gives both ncu counts exactly at N=4096 | FLOP/B coalesced {fpb_coalesced:.1f}, tiled {fpb_tiled:.1f} | "
          f"ELU eager/fused traffic {elu_traffic_ratio:.2f}x")

    # ======================================================================
    # CHECK 3: Kernel Fusion HBM Accounting & Real Apple M3 Max C Benchmark
    # ======================================================================
    torch.manual_seed(7)
    x = torch.randn(64, 1024, dtype=torch.float64)
    w_n = torch.randn(1024, dtype=torch.float64)
    gate = torch.randn(64, 1024, dtype=torch.float64)
    up = torch.randn(64, 1024, dtype=torch.float64)
    out_u, elems_u = rmsnorm_swiglu_unfused(x, w_n, gate, up)
    out_f, elems_f = rmsnorm_swiglu_fused_ref(x, w_n, gate, up)
    fusion_err = (out_u - out_f).abs().max().item()
    assert fusion_err < 100 * np.finfo(np.float64).eps * out_u.abs().max().item()
    assert elems_u == 11 * x.numel()
    assert elems_f == 4 * x.numel()
    fusion_traffic_ratio = elems_u / elems_f
    assert abs(fusion_traffic_ratio - 2.75) < 1e-12

    c_bench = run_c_microbenchmarks()
    assert c_bench["FUSION_MAX_DIFF"] < 1e-5
    assert c_bench["USEFUL_RATIO"] > 10
    assert c_bench["FUSION_SPEEDUP"] > 1.1

    print(f"Check 3 PASS | RMSNorm+SwiGLU traffic 11N vs 4N ({fusion_traffic_ratio:.2f}x), FP64 diff={fusion_err:.2e} | "
          f"M3 Max C: 1 float per 128 B line gives {c_bench['USEFUL_RATIO']:.1f}x less useful bandwidth, fusion speedup {c_bench['FUSION_SPEEDUP']:.2f}x")

    # ======================================================================
    # CHECK 4 & 5: FA-1 vs FA-2 vs Independent NumPy Dense Attention & Exact HBM Bytes
    # ======================================================================
    rng = np.random.default_rng(1234)
    test_cases = [
        ("non-causal regular", 128, 64, 32, 32, False),
        ("non-causal asym Br>Bc", 128, 64, 64, 32, False),
        ("non-causal non-dividing", 137, 64, 32, 24, False),
        ("causal regular", 128, 64, 32, 32, True),
        ("causal asym Br>Bc", 128, 64, 64, 32, True),
        ("causal non-dividing", 137, 64, 32, 24, True),
        ("boundary N=1", 1, 64, 32, 32, True),
    ]
    parity_rows = []
    for label, n_seq, d_head, br, bc, causal in test_cases:
        qn = rng.standard_normal((n_seq, d_head))
        kn = rng.standard_normal((n_seq, d_head))
        vn = rng.standard_normal((n_seq, d_head))
        # Independent NumPy dense attention + logsumexp reference
        s_np = (qn @ kn.T) / math.sqrt(d_head)
        if causal:
            s_np = np.where(np.triu(np.ones((n_seq, n_seq), dtype=bool), k=1), -np.inf, s_np)
        s_max = np.max(s_np, axis=-1, keepdims=True)
        e_np = np.exp(s_np - s_max)
        sum_e = np.sum(e_np, axis=-1, keepdims=True)
        lse_np = (s_max + np.log(sum_e)).squeeze(-1)
        out_np = (e_np / sum_e) @ vn

        qt, kt, vt = torch.from_numpy(qn), torch.from_numpy(kn), torch.from_numpy(vn)
        o_std, st_std = standard_attention_ref(qt, kt, vt, causal=causal)
        o_fa1, lse1, st_fa1 = flash_attention_v1(qt, kt, vt, br, bc, causal=causal)
        o_fa2, lse2, st_fa2 = flash_attention_v2(qt, kt, vt, br, bc, causal=causal)

        e1 = float(np.max(np.abs(o_fa1.numpy() - out_np)))
        e2 = float(np.max(np.abs(o_fa2.numpy() - out_np)))
        el1 = float(np.max(np.abs(lse1.numpy() - lse_np)))
        el2 = float(np.max(np.abs(lse2.numpy() - lse_np)))
        scale = max(1.0, float(np.max(np.abs(out_np))))
        tol64 = 500 * np.finfo(np.float64).eps * scale * math.sqrt(max(1, n_seq))
        assert e1 < tol64 and e2 < tol64, f"Output parity failed: {e1}, {e2}"
        assert el1 < tol64 and el2 < tol64, f"LSE parity failed: {el1}, {el2}"

        # Exact byte-for-byte parity between closed-form analytical formula and instrumented simulator
        ana = exact_attention_hbm_bytes(n_seq, d_head, br, bc, causal=causal, elem_bytes=2, stat_bytes=4)
        assert st_std.tensor_bytes(2) == ana["std_tensor_bytes"]
        assert st_fa1.tensor_bytes(2) == ana["fa1_tensor_bytes"]
        assert st_fa1.total_bytes(2, 4) == ana["fa1_total_bytes"]
        assert st_fa2.tensor_bytes(2) == ana["fa2_tensor_bytes"]
        assert st_fa2.total_bytes(2, 4) == ana["fa2_total_bytes"]
        assert st_fa1.active_blocks == ana["active_blocks"]
        assert st_fa2.active_blocks == ana["active_blocks"]

        parity_rows.append({
            "label": label, "N": n_seq, "d": d_head, "Br": br, "Bc": bc, "causal": causal,
            "err_fa1": e1, "err_fa2": e2, "lse_err_fa2": el2,
            "std_bytes": ana["std_tensor_bytes"],
            "fa1_bytes": ana["fa1_tensor_bytes"],
            "fa2_bytes": ana["fa2_tensor_bytes"],
        })

    # Scaling table: N in 512..65536, d=128, Br=128, Bc=64, BF16 (2B), single head
    flash_sweep = []
    for n_seq in [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]:
        nc_row = exact_attention_hbm_bytes(n_seq, 128, 128, 64, causal=False, elem_bytes=2)
        c_row = exact_attention_hbm_bytes(n_seq, 128, 128, 64, causal=True, elem_bytes=2)
        flash_sweep.append({
            "N": n_seq,
            "std_mb": nc_row["std_tensor_bytes"] / 1e6,
            "fa1_nc_mb": nc_row["fa1_tensor_bytes"] / 1e6,
            "fa2_nc_mb": nc_row["fa2_tensor_bytes"] / 1e6,
            "fa1_c_mb": c_row["fa1_tensor_bytes"] / 1e6,
            "fa2_c_mb": c_row["fa2_tensor_bytes"] / 1e6,
            "std_peak_mb": nc_row["std_peak_hbm"] / 1e6,
            "fa1_peak_mb": nc_row["fa1_peak_hbm"] / 1e6,
            "fa2_peak_mb": nc_row["fa2_peak_hbm"] / 1e6,
            "std_over_fa2_nc": nc_row["std_over_fa2"],
            "fa1_over_fa2_nc": nc_row["fa1_over_fa2"],
        })

    print(f"Check 4-5 PASS | All {len(test_cases)} FA-1/FA-2 parity & exact byte-count checks matched (0-byte discrepancy).")

    # ======================================================================
    # CHECK 6: FlashAttention-3 Hopper Pipeline & FP8 Incoherent Hadamard Processing
    # ======================================================================
    rng_fp8 = np.random.default_rng(2025)
    n_fp8, d_fp8 = 256, 64
    q_o = rng_fp8.standard_normal((n_fp8, d_fp8)) * 0.6
    k_o = rng_fp8.standard_normal((n_fp8, d_fp8)) * 0.6
    v_o = rng_fp8.standard_normal((n_fp8, d_fp8)) * 0.6
    # Inject realistic LLM channel outliers (2 channels with 14x amplitude)
    q_o[:, 3] *= 14.0
    q_o[:, 19] *= 12.0
    k_o[:, 3] *= 14.0
    k_o[:, 19] *= 12.0

    def attn_np(q_a, k_a, v_a):
        sc = (q_a @ k_a.T) / math.sqrt(q_a.shape[-1])
        sc -= np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr /= np.sum(pr, axis=-1, keepdims=True)
        return pr @ v_a

    ref_fp8 = attn_np(q_o, k_o, v_o)
    # Naive per-tensor FP8 E4M3 quantization of Q and K
    q_naive = quantize_fp8_e4m3(q_o, np.max(np.abs(q_o)) / 448.0)
    k_naive = quantize_fp8_e4m3(k_o, np.max(np.abs(k_o)) / 448.0)
    out_naive_fp8 = attn_np(q_naive, k_naive, v_o)
    rmse_naive = float(np.sqrt(np.mean((out_naive_fp8 - ref_fp8) ** 2)))

    # Incoherent processing: random sign flip + normalized Hadamard orthogonal transform
    signs = rng_fp8.choice([-1.0, 1.0], size=(d_fp8,))
    h_orth = hadamard_matrix(d_fp8) * signs[None, :]
    assert np.max(np.abs(h_orth @ h_orth.T - np.eye(d_fp8))) < 1e-13
    q_rot = q_o @ h_orth.T
    k_rot = k_o @ h_orth.T
    # Verify exact inner-product invariance before quantization
    assert np.max(np.abs(q_rot @ k_rot.T - q_o @ k_o.T)) < 1e-11 * np.max(np.abs(q_o @ k_o.T))
    # Quantize rotated Q, K in FP8 E4M3
    q_rot_q = quantize_fp8_e4m3(q_rot, np.max(np.abs(q_rot)) / 448.0)
    k_rot_q = quantize_fp8_e4m3(k_rot, np.max(np.abs(k_rot)) / 448.0)
    out_incoh_fp8 = attn_np(q_rot_q, k_rot_q, v_o)
    rmse_incoh = float(np.sqrt(np.mean((out_incoh_fp8 - ref_fp8) ** 2)))
    fp8_err_ratio = rmse_naive / rmse_incoh
    assert fp8_err_ratio > 2.0, f"Expected >2x FP8 error drop from incoherent processing, got {fp8_err_ratio}"

    # Hopper 2-stage pipeline overlap model: sequential (1.0 GEMM + 0.35 Softmax + 0.25 TMA) vs overlapped max
    t_gemm, t_soft, t_tma = 1.00, 0.35, 0.25
    t_seq_step = t_gemm + t_soft + t_tma
    t_pipe_step = max(t_gemm, t_soft, t_tma)
    hopper_pipe_speedup = t_seq_step / t_pipe_step
    assert abs(hopper_pipe_speedup - 1.60) < 1e-12

    print(f"Check 6 PASS | Per-tensor FP8 E4M3 (Q,K) outlier RMSE: naive={rmse_naive:.4e} -> Hadamard incoherent={rmse_incoh:.4e} "
          f"({fp8_err_ratio:.2f}x lower error) | Hopper pipeline overlap speedup={hopper_pipe_speedup:.2f}x")

    # ======================================================================
    # CHECK 7: Worked Scene Trace + Fresh Non-Spoiler Self-Checks 1, 2, 3
    # ======================================================================
    # Scene 7/8 worked hand trace (scores = [1, 0 | 2, 1])
    q_h = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    k_h = torch.tensor([
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [4.0, 0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0, 0.0],
    ], dtype=torch.float64)
    v_h = torch.tensor([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0],
        [3.0, 1.0, 0.0, 0.0],
        [1.0, 3.0, 0.0, 0.0],
    ], dtype=torch.float64)
    s_hand = (q_h @ k_h.T) / 2.0
    assert np.allclose(s_hand.numpy(), [[1.0, 0.0, 2.0, 1.0]], atol=1e-15)
    m0 = 1.0
    l0 = 1.0 + math.exp(-1.0)
    o_acc0 = np.array([1.0, 2.0 * math.exp(-1.0), 0.0, 0.0])
    m1 = 2.0
    alpha1 = math.exp(m0 - m1)
    p1 = np.array([1.0, math.exp(-1.0)])
    l1 = alpha1 * l0 + float(np.sum(p1))
    assert abs(l1 - (1.0 + math.exp(-1.0)) ** 2) < 1e-15
    o_acc1 = alpha1 * o_acc0 + p1 @ v_h[2:4].numpy()
    o_final = o_acc1 / l1
    o_fa2_h, _, _ = flash_attention_v2(q_h, k_h, v_h, block_r=1, block_c=2, causal=False)
    o_std_h, _ = standard_attention_ref(q_h, k_h, v_h, causal=False)
    hand_err_fa2 = float(np.max(np.abs(o_fa2_h.numpy()[0] - o_std_h.numpy()[0])))
    assert np.max(np.abs(o_final - o_std_h.numpy()[0])) < 1e-15
    assert hand_err_fa2 < 1e-15

    # Scene 8 benchmark config: N=8192, d=128, Br=128, Bc=64
    s8_nc = exact_attention_hbm_bytes(8192, 128, 128, 64, causal=False, elem_bytes=2, stat_bytes=4)
    s8_c = exact_attention_hbm_bytes(8192, 128, 128, 64, causal=True, elem_bytes=2, stat_bytes=4)
    assert s8_nc["std_tensor_bytes"] == 545_259_520
    assert s8_nc["fa1_tensor_bytes"] == 809_500_672
    assert s8_nc["fa2_tensor_bytes"] == 272_629_760
    assert s8_c["active_blocks"] == 4160
    assert s8_c["fa2_tensor_bytes"] == 140_509_184

    # Self-check 1 (fresh, zero spoilers above #selfchecks):
    # (a) H100 FP8 ridge (1979 / 3.35 = 590.75) vs A100 80GB BF16 ridge (312 / 2.039 = 153.02)
    sc1_ridge_h100_fp8 = 1979.0 / 3.35
    sc1_ridge_a100_bf16 = 312.0 / 2.039
    # (b) Square tile B_t needed to cross ridge: FP8 (1B) -> B_t >= 591; A100 BF16 (2B) -> B_t >= 307
    sc1_bt_fp8 = math.ceil(1.0 * sc1_ridge_h100_fp8)
    sc1_bt_a100 = math.ceil(2.0 * sc1_ridge_a100_bf16)
    assert sc1_bt_fp8 == 591 and sc1_bt_a100 == 307
    # (c) 5-stage unfused pointwise chain on N = 8,388,608 BF16 elems (bias+GeLU+dropout+scale+residual):
    # Unfused: (rd x, wr t1: 2N) + (rd t1, wr t2: 2N) + (rd t2, wr t3: 2N) + (rd t3, wr t4: 2N) + (rd t4, rd res, wr out: 3N) = 11N?
    # Better: explicit 4 intermediates + 2 inputs (x, res) + 1 output (out) -> unfused = (2+2+2+2+3) = 11N or with mask:
    # Let's make 4 sequential unary/binary ops with 2 inputs (x, res):
    # Op1: t1 = x + bias (rd x, wr t1: 2N, ignoring tiny 1D bias)
    # Op2: t2 = gelu(t1) (rd t1, wr t2: 2N)
    # Op3: t3 = dropout(t2) (rd t2, wr t3: 2N)
    # Op4: t4 = scale * t3 (rd t3, wr t4: 2N)
    # Op5: out = t4 + res (rd t4, rd res, wr out: 3N) -> Total unfused = 11N, wait: include rd mask (1N) or make Op1 x*w (rd x, rd g, wr t1: 3N) -> 12N!
    # Cleanest exact formula: 5 stages with 2 full-tensor inputs (x, res) and 1 full-tensor output (out):
    # Stage 1 (rd x, wr t1: 2N), Stage 2 (rd t1, wr t2: 2N), Stage 3 (rd t2, wr t3: 2N),
    # Stage 4 (rd t3, wr t4: 2N), Stage 5 (rd t4, rd res, wr out: 3N) -> 11N unfused vs 3N fused (rd x, rd res, wr out) = 3.6667x!
    sc1_n = 2048 * 4096  # 8,388,608 elems
    sc1_unfused_mb = (11 * sc1_n * 2) / 1e6  # 184.549376 MB
    sc1_fused_mb = (3 * sc1_n * 2) / 1e6     # 50.331648 MB
    sc1_speedup = 11.0 / 3.0
    sc1_t_unfused_us = (sc1_unfused_mb * 1e6 / 3.35e12) * 1e6
    sc1_t_fused_us = (sc1_fused_mb * 1e6 / 3.35e12) * 1e6
    assert abs(sc1_unfused_mb / sc1_fused_mb - sc1_speedup) < 1e-12

    # Self-check 2 (fresh, zero spoilers above #selfchecks):
    # N = 16,384, d = 64, Br = 128, Bc = 64, BF16 (2 B/elem), single head, non-causal & causal
    sc2_nc = exact_attention_hbm_bytes(16384, 64, 128, 64, causal=False, elem_bytes=2, stat_bytes=4)
    sc2_c = exact_attention_hbm_bytes(16384, 64, 128, 64, causal=True, elem_bytes=2, stat_bytes=4)
    assert sc2_nc["Tr"] == 128 and sc2_nc["Tc"] == 256
    # Standard: (4*16384*64 + 4*16384^2)*2 = (4,194,304 + 1,073,741,824)*2 = 2,155,872,256 B (2,155.87 MB)
    assert sc2_nc["std_tensor_bytes"] == 2_155_872_256
    # FA-1 non-causal: (2 + 3*256)*16384*64*2 = 770 * 2,097,152 = 1,614,807,040 B (1,614.81 MB)
    assert sc2_nc["fa1_tensor_bytes"] == 1_614_807_040
    # FA-2 non-causal: (2 + 2*128)*16384*64*2 = 258 * 2,097,152 = 541,065,216 B (541.07 MB -> 3.9845x < Std, 2.9845x < FA-1)
    assert sc2_nc["fa2_tensor_bytes"] == 541_065_216
    # Causal: Tr=128, Tc=256, each i in 0..127 attends to 2*(i+1) blocks -> 128*129 = 16,512 active blocks out of 32,768 (50.39%)
    assert sc2_c["active_blocks"] == 16512
    assert sc2_c["fa2_tensor_bytes"] == 274_726_912  # 274.73 MB (7.847x < Std!)
    assert sc2_c["fa1_tensor_bytes"] == 815_792_128  # 815.79 MB

    # Self-check 3 (fresh, zero spoilers above #selfchecks):
    # 2-block online softmax trace with scores S_0 = [0, 1], S_1 = [3, 1], V_0 = [[2, 0], [0, 4]], V_1 = [[1, 1], [3, 0]]
    q_sc3 = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    k_sc3 = torch.tensor([
        [0.0, 1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0, 0.0],
        [6.0, 0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0, 0.0],
    ], dtype=torch.float64)
    v_sc3 = torch.tensor([
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 4.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
        [3.0, 0.0, 0.0, 0.0],
    ], dtype=torch.float64)
    s_sc3 = (q_sc3 @ k_sc3.T) / 2.0
    assert np.allclose(s_sc3.numpy(), [[0.0, 1.0, 3.0, 1.0]], atol=1e-15)
    sc3_m0 = 1.0
    sc3_l0 = math.exp(-1.0) + 1.0
    sc3_oacc0 = np.array([2.0 * math.exp(-1.0), 4.0, 0.0, 0.0])
    sc3_m1 = 3.0
    sc3_alpha1 = math.exp(sc3_m0 - sc3_m1)  # e^-2
    sc3_p1 = np.array([1.0, math.exp(-2.0)])
    sc3_l1 = sc3_alpha1 * sc3_l0 + float(np.sum(sc3_p1))  # 1 + 2e^-2 + e^-3
    sc3_oacc1 = sc3_alpha1 * sc3_oacc0 + sc3_p1 @ v_sc3[2:4].numpy()
    sc3_ofinal = sc3_oacc1 / sc3_l1
    o_sc3_fa2, _, _ = flash_attention_v2(q_sc3, k_sc3, v_sc3, block_r=1, block_c=2, causal=False)
    o_sc3_std, _ = standard_attention_ref(q_sc3, k_sc3, v_sc3, causal=False)
    assert np.max(np.abs(sc3_ofinal - o_sc3_std.numpy()[0])) < 1e-15
    assert np.max(np.abs(o_sc3_fa2.numpy()[0] - o_sc3_std.numpy()[0])) < 1e-15
    # Part (b): stride-16 FP32 warp fetches 32 sectors (1,024 B) for 128 B: 87.5% waste; 3-way divergence = 1/3
    sc3_s16_waste = next(r["waste_pct"] for r in stride_model if r["stride"] == 16)
    assert sc3_s16_waste == 87.5
    sc3_div3_eff = (1.0 / 3.0) * 100.0

    print(f"Check 7 PASS | SC1: H100 FP8 ridge={sc1_ridge_h100_fp8:.2f} (Bt>={sc1_bt_fp8}), A100 BF16 ridge={sc1_ridge_a100_bf16:.2f} (Bt>={sc1_bt_a100}), "
          f"5-stage fusion 11N->3N ({sc1_speedup:.2f}x) | "
          f"SC2 (N=16384,d=64): Std={sc2_nc['std_tensor_bytes']/1e6:.2f}MB, FA1={sc2_nc['fa1_tensor_bytes']/1e6:.2f}MB, "
          f"FA2={sc2_nc['fa2_tensor_bytes']/1e6:.2f}MB (causal {sc2_c['fa2_tensor_bytes']/1e6:.2f}MB, 7.85x < Std) | "
          f"SC3: l1={sc3_l1:.6f}, O=[{sc3_ofinal[0]:.4f}, {sc3_ofinal[1]:.4f}], s16 waste={sc3_s16_waste:.2f}%, 3-way div={sc3_div3_eff:.2f}%")

    # ======================================================================
    # CHECK 8: Emit assets/ch07-data.js
    # ======================================================================
    payload = {
        "meta": {
            "host": f"Apple M3 Max ({platform.machine()})",
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "numpy": np.__version__,
        },
        "h100": h100,
        "a100_40": a100_40,
        "a100_80": a100_80,
        "tiling_ai": tiling_ai,
        "stride_model": stride_model,
        "coarsen_model": coarsen_model,
        "div_model": div_model,
        "ncu_playbook": {
            "naive_gbps": 24.85,
            "naive_excessive_sectors": excessive_sectors,
            "naive_total_sectors": total_sectors,
            "naive_excessive_pct": round(excessive_frac * 100.0, 2),
            "coalesced_gbps": 234.57,
            "coalesced_gain": round(coalesce_gain, 2),
            "tiled_gbps": 410.0,
            "tiled_tflops": 6.6,
            "stall_mio_cycles": 9.2,
            "elu_eager_n16k_gbps": 575.0,
            "elu_compile_n1k_gbps": 1270.0,
            "elu_triton_n1k_gbps": 1910.0,
            "elu_compiled_gbps": 2930.0,
        },
        "c_bench": c_bench,
        "parity_rows": parity_rows,
        "flash_sweep": flash_sweep,
        "fp8_incoherent": {
            "rmse_naive": rmse_naive,
            "rmse_incoh": rmse_incoh,
            "error_reduction": fp8_err_ratio,
            "hopper_pipe_speedup": hopper_pipe_speedup,
        },
        "hand_trace": {
            "scores": [1.0, 0.0, 2.0, 1.0],
            "m0": m0,
            "l0": l0,
            "o_acc0": o_acc0[:2].tolist(),
            "m1": m1,
            "alpha1": alpha1,
            "l1": l1,
            "o_acc1": o_acc1[:2].tolist(),
            "o_final": o_final[:2].tolist(),
            "err_fa2": hand_err_fa2,
        },
        "s8_nc": s8_nc,
        "s8_c": s8_c,
        "sc1": {
            "ridge_h100_fp8": sc1_ridge_h100_fp8,
            "ridge_a100_bf16": sc1_ridge_a100_bf16,
            "bt_fp8": sc1_bt_fp8,
            "bt_a100": sc1_bt_a100,
            "unfused_mb": sc1_unfused_mb,
            "fused_mb": sc1_fused_mb,
            "speedup": sc1_speedup,
            "t_unfused_us": sc1_t_unfused_us,
            "t_fused_us": sc1_t_fused_us,
        },
        "sc2": {
            "nc": sc2_nc,
            "c": sc2_c,
        },
        "sc3": {
            "m0": sc3_m0,
            "l0": sc3_l0,
            "o_acc0": sc3_oacc0[:2].tolist(),
            "m1": sc3_m1,
            "alpha1": sc3_alpha1,
            "l1": sc3_l1,
            "o_acc1": sc3_oacc1[:2].tolist(),
            "o_final": sc3_ofinal[:2].tolist(),
            "s16_waste": sc3_s16_waste,
            "div3_eff": sc3_div3_eff,
        },
    }

    out_js = ROOT / "assets" / "ch07-data.js"
    keep_saved(payload, out_js, ["c_bench"],
               [f"{k}_{f}" for k in ("STRIDE1", "STRIDE32", "FUSED", "UNFUSED") for f in ("MS", "IQR")]
               + ["STRIDE1_GBPS", "STRIDE32_GBPS", "FUSION_SPEEDUP", "USEFUL_RATIO"])
    out_js.write_text(
        "/* Auto-generated by books/ultra-scale-playbook/checks/ch07_checks.py; do not edit by hand. */\n"
        f"window.CH07 = {json.dumps(payload, indent=2)};\n",
        encoding="utf-8",
    )
    print(f"Check 8 PASS | Wrote {out_js.relative_to(ROOT)} ({out_js.stat().st_size} bytes).")
    print("\nALL 8 CH07 CHECKS PASSED.")


if __name__ == "__main__":
    main()
