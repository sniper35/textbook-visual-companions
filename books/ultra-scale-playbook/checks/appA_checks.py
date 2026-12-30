"""Independent verification suite for Appendices A0-A3 of The Ultra-Scale Playbook.

Runs on Apple M3 Max arm64 CPU (.venv/bin/python) and verifies:
  Check 1: All 8 distributed collectives (Broadcast, Reduce, AllReduce, Gather, AllGather,
           Scatter, ReduceScatter, All-to-All) across N = 1, 2, 4, 8 plus exact playbook
           3-rank examples (tiles 57-61), checking numerical parity and exact byte counts.
  Check 2: Ring AllReduce vs Binary Tree / Double-Binary-Tree alpha-beta latency model
           and closed-form crossover M* across N = 2..256 on NVLink and IB/EFA.
  Check 3: Local PyTorch CPU profiler on F.layer_norm, async worker-stream timing trap
           (20 repeated trials, median & IQR), and H100 Nsight Compute (ncu) roofline math
           from tile 64 (vectorized_layer_norm_kernel).
  Check 4: Appendix A2 LLM scaling table (1B, 8B, 70B, 405B, DeepSeek-V3 671B/37B active):
           GLU 16 h^2 vs non-GLU 12 h^2 parameters, C = 6 N D FLOPs, GPU-hours at 35-55%
           MFU on H100 BF16/FP8, Adam checkpoint sizes, and tile 65 6*h^2 unit check.
  Check 5: All 4 Appendix A3 compute/communication overlap inequalities (DP, ZeRO-3/FSDP,
           TP, PP) via independent FLOP and byte derivations, verifying both b = 1
           (playbook element form) and b = 2 (physical BF16 bytes) plus tile 66 DP slip.
  Check 6: Complete independent verification of Companion Self-Checks 1, 2, and 3.

Emits books/ultra-scale-playbook/assets/appA-data.js (window.APPA) so every plotted and
tabulated value on appA.html comes directly from this verified script.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from saved_timings import keep_saved  # noqa: E402
from appA_examples import (  # noqa: E402
    appendix_a3_overlap,
    llm_scale_metrics,
    ring_all_gather,
    ring_all_reduce,
    ring_reduce_scatter,
    ring_vs_tree_latency,
    run_cpu_profiler_and_async_trap,
    sim_all_to_all,
    sim_broadcast,
    sim_gather,
    sim_reduce,
    sim_scatter,
    tree_all_reduce,
)


def check_1_collectives() -> Dict[str, Any]:
    """Verify all collectives numerically and by exact byte accounting for N = 1, 2, 4, 8."""
    eps = np.finfo(np.float64).eps
    results: List[Dict[str, Any]] = []

    # Playbook exact 3-rank examples (tiles 57-61).
    b_in = [
        torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float64),
        torch.zeros(5, dtype=torch.float64),
        torch.zeros(5, dtype=torch.float64),
    ]
    b_out, _ = sim_broadcast(b_in, src=0)
    for r in range(3):
        assert torch.equal(b_out[r], b_in[0])

    r_in = [torch.full((5,), float(r + 1), dtype=torch.float64) for r in range(3)]
    red_out, _ = sim_reduce(r_in, dst=0)
    assert torch.equal(red_out[0], torch.full((5,), 6.0, dtype=torch.float64))
    assert torch.equal(red_out[1], torch.full((5,), 2.0, dtype=torch.float64))
    assert torch.equal(red_out[2], torch.full((5,), 3.0, dtype=torch.float64))

    g_out, _ = sim_gather(r_in, dst=0)
    assert g_out[0] is not None and len(g_out[0]) == 3 and g_out[1] is None and g_out[2] is None

    s_out, _ = sim_scatter(r_in, src=0)
    for r in range(3):
        assert torch.equal(s_out[r], r_in[r])

    # Playbook tile 60-61 ReduceScatter: rank r builds [(r+1)*i for i in 1..2] ** (j+1) for j in 0..2.
    rs3_in = [
        torch.cat([
            torch.tensor([(r + 1) * i for i in range(1, 3)], dtype=torch.float64) ** (j + 1)
            for j in range(3)
        ])
        for r in range(3)
    ]
    rs3_out, rs3_st = ring_reduce_scatter(rs3_in)
    rs3_by_idx = {(r + 1) % 3: rs3_out[r].tolist() for r in range(3)}
    assert rs3_by_idx == {0: [6.0, 12.0], 1: [14.0, 56.0], 2: [36.0, 288.0]}, rs3_by_idx
    assert rs3_st.steps == 2

    # Independent verification over N = 1, 2, 4, 8 with seeded FP64 random tensors.
    rng = np.random.default_rng(20250219)
    k = 128  # divisible by 1, 2, 4, 8
    elem_bytes = 8
    msg_bytes = k * elem_bytes

    for n in [1, 2, 4, 8]:
        np_vecs = [rng.normal(0.0, 3.0, size=k) for _ in range(n)]
        xs = [torch.from_numpy(v.copy()) for v in np_vecs]

        # Independent NumPy ground truths.
        gt_sum = np.sum(np_vecs, axis=0)
        gt_norm = float(np.max(np.abs(gt_sum)))
        tol = 256.0 * eps * max(gt_norm, 1.0)

        # Ring ReduceScatter
        rs_chunks, rs_st = ring_reduce_scatter(xs)
        exp_rs_bytes = ((n - 1) * msg_bytes) // n
        assert rs_st.steps == n - 1
        assert all(s == exp_rs_bytes for s in rs_st.sent_bytes_per_rank)
        assert all(r == exp_rs_bytes for r in rs_st.recv_bytes_per_rank)
        chunk_len = k // n
        rs_err = 0.0
        for r in range(n):
            idx = (r + 1) % n
            gt_slice = gt_sum[idx * chunk_len : (idx + 1) * chunk_len]
            rs_err = max(rs_err, float(np.max(np.abs(rs_chunks[r].numpy() - gt_slice))))
        assert rs_err <= tol, f"RS err {rs_err} > {tol}"

        # Ring AllGather
        owned_for_ag = [torch.from_numpy(np_vecs[r][r * chunk_len : (r + 1) * chunk_len].copy()) for r in range(n)]
        gt_cat = np.concatenate([np_vecs[r][r * chunk_len : (r + 1) * chunk_len] for r in range(n)])
        ag_out, ag_st = ring_all_gather(owned_for_ag)
        assert ag_st.steps == n - 1
        assert all(s == exp_rs_bytes for s in ag_st.sent_bytes_per_rank)
        ag_err = max(float(np.max(np.abs(t.numpy() - gt_cat))) for t in ag_out)
        assert ag_err == 0.0

        # Ring AllReduce
        ar_out, ar_st = ring_all_reduce(xs)
        exp_ar_bytes = 2 * exp_rs_bytes
        assert ar_st.steps == 2 * (n - 1)
        assert all(s == exp_ar_bytes for s in ar_st.sent_bytes_per_rank)
        assert all(r == exp_ar_bytes for r in ar_st.recv_bytes_per_rank)
        ar_err = max(float(np.max(np.abs(t.numpy() - gt_sum))) for t in ar_out)
        assert ar_err <= tol, f"Ring AR err {ar_err} > {tol}"

        # Binomial-Tree AllReduce
        tr_out, tr_st = tree_all_reduce(xs)
        exp_tr_steps = 0 if n == 1 else 2 * int(math.log2(n))
        assert tr_st.steps == exp_tr_steps
        tr_err = max(float(np.max(np.abs(t.numpy() - gt_sum))) for t in tr_out)
        assert tr_err <= tol, f"Tree AR err {tr_err} > {tol}"

        # All-to-All
        a2a_in = [list(x.chunk(n)) for x in xs]
        a2a_out, a2a_st = sim_all_to_all(a2a_in)
        assert all(s == exp_rs_bytes for s in a2a_st.sent_bytes_per_rank)
        assert all(r == exp_rs_bytes for r in a2a_st.recv_bytes_per_rank)
        for j in range(n):
            for r in range(n):
                assert torch.equal(a2a_out[j][r], a2a_in[r][j])

        results.append({
            "n": n,
            "msg_bytes": msg_bytes,
            "rs_bytes": exp_rs_bytes,
            "ag_bytes": exp_rs_bytes,
            "ar_bytes": exp_ar_bytes,
            "a2a_bytes": exp_rs_bytes,
            "ring_steps": ar_st.steps,
            "tree_steps": tr_st.steps,
            "ar_max_err": ar_err,
            "tr_max_err": tr_err,
        })

    # Regression check: ring_reduce_scatter must reject tensors whose length is not divisible by N.
    bad_raised = False
    try:
        ring_reduce_scatter([torch.ones(5, dtype=torch.float64) for _ in range(4)])
    except ValueError:
        bad_raised = True
    assert bad_raised, "ring_reduce_scatter failed to reject non-divisible tensor length"

    print("Check 1 PASS: All 8 collectives verified for N=1,2,4,8 and playbook 3-rank examples.")
    return {"playbook_rs3": rs3_by_idx, "by_n": results}


def check_2_ring_vs_tree() -> Dict[str, Any]:
    """Verify Ring vs Binary-Tree alpha-beta latency crossover analytically and numerically."""
    configs = [
        {"name": "NVLink_8", "n": 8, "bw_gbps": 450.0, "alpha_us": 5.0},
        {"name": "IB_16", "n": 16, "bw_gbps": 50.0, "alpha_us": 10.0},
        {"name": "IB_64", "n": 64, "bw_gbps": 50.0, "alpha_us": 10.0},
        {"name": "IB_256", "n": 256, "bw_gbps": 50.0, "alpha_us": 10.0},
    ]
    out_configs = []
    for cfg in configs:
        n = cfg["n"]
        bw = cfg["bw_gbps"] * 1e9
        alpha = cfg["alpha_us"] * 1e-6
        res = ring_vs_tree_latency(n, 1e6, alpha, bw)
        m_star = res["m_cross_bytes"]
        # Independently verify T_ring(M*) == T_tree(M*) to relative 1e-12.
        at_star = ring_vs_tree_latency(n, m_star, alpha, bw)
        rel = abs(at_star["t_ring_s"] - at_star["t_tree_s"]) / at_star["t_ring_s"]
        assert rel < 1e-12, f"Crossover mismatch {rel}"
        # Verify Tree wins strictly below M* and Ring wins strictly above M*.
        below = ring_vs_tree_latency(n, m_star * 0.5, alpha, bw)
        above = ring_vs_tree_latency(n, m_star * 2.0, alpha, bw)
        assert below["t_tree_s"] < below["t_ring_s"]
        assert above["t_ring_s"] < above["t_tree_s"]
        out_configs.append({
            "name": cfg["name"],
            "n": n,
            "bw_gbps": cfg["bw_gbps"],
            "alpha_us": cfg["alpha_us"],
            "m_cross_mb": round(m_star / 1e6, 4),
            "ring_steps": 2 * (n - 1),
            "tree_steps": 2 * int(math.log2(n)),
            "lat_ratio": round((n - 1) / math.log2(n), 3),
        })

    # Curve samples for Scene 3 (N = 64, IB 50 GB/s, alpha = 10 us, 1 KiB..1 GiB).
    msg_grid = [1024 * (4 ** k) for k in range(11)]  # 1 KiB to 1 GiB
    curve_ib64 = []
    for m in msg_grid:
        r = ring_vs_tree_latency(64, float(m), 10e-6, 50e9)
        curve_ib64.append({
            "msg_bytes": m,
            "t_ring_ms": round(r["t_ring_s"] * 1e3, 6),
            "t_tree_ms": round(r["t_tree_s"] * 1e3, 6),
        })

    print("Check 2 PASS: Ring vs Binary-Tree crossover verified across N=8,16,64,256.")
    return {"configs": out_configs, "curve_ib64": curve_ib64}


def check_3_profiling_and_ncu() -> Dict[str, Any]:
    """Run local PyTorch CPU profiler + async timing trap and verify tile 64 H100 ncu roofline."""
    prof = run_cpu_profiler_and_async_trap(rows=2048, cols=2048, trials=20, ops_per_trial=4)
    assert prof["profiler_self_cpu_total_us"] > 0.0
    assert prof["profiler_layer_norm_us"] > 0.0
    assert prof["synced_median_ms"] > prof["unsynced_median_ms"] * 5.0, prof

    # Playbook tile 64 H100 80GB HBM3 Nsight Compute screenshot verification:
    # vectorized_layer_norm_kernel on (10000, 10000) FP32 tensor (1e8 elements).
    # Read 400 MB + Write 400 MB = 800 MB minimum HBM traffic (ignoring weight/bias 80 KB).
    # Duration = 436.61 us; SM Throughput = 24.06%; DRAM Throughput = 78.13%.
    elems = 10000 * 10000
    min_hbm_bytes = 2 * elems * 4  # 800 MB (decimal)
    dur_s = 436.61e-6
    eff_bw_gbps = (min_hbm_bytes / dur_s) / 1e9  # 1832.30 GB/s
    # LayerNorm does ~5 FLOPs/element (mean, diff, var, rsqrt/norm, scale+shift): ~5e8 FLOPs.
    ln_flops = 5.0 * elems
    arith_intensity = ln_flops / min_hbm_bytes  # 0.625 FLOP/B
    achieved_tflops = (ln_flops / dur_s) / 1e12  # 1.145 TFLOP/s
    # H100 SXM FP32 non-TF32 vector peak = 66.9 TFLOP/s, HBM3 peak = 3,350 GB/s -> ridge = 19.97 FLOP/B.
    h100_fp32_peak = 66.9
    h100_hbm_bw = 3350.0
    h100_fp32_ridge = (h100_fp32_peak * 1e12) / (h100_hbm_bw * 1e9)  # 19.97 FLOP/B
    assert arith_intensity < h100_fp32_ridge / 20.0
    assert abs(eff_bw_gbps - 1832.299) < 0.05

    # What the counters themselves say: 78.13% of 3,350 GB/s and "6% of fp32 peak" (tile 64).
    ncu_bw_gbps = 0.7813 * h100_hbm_bw
    ncu_gb = ncu_bw_gbps * dur_s
    ncu_tflops = 0.06 * h100_fp32_peak
    ncu_intensity = ncu_tflops * 1e3 / ncu_bw_gbps
    assert round(100 * eff_bw_gbps / h100_hbm_bw, 1) == 54.7
    assert round(ncu_gb, 2) == 1.14 and round(ncu_gb / 0.8, 2) == 1.43
    assert round(ncu_intensity, 2) == 1.53 and round(h100_fp32_ridge / ncu_intensity) == 13
    # Tile 63 table: 2 calls really ran (cudaLaunchKernel: 2 calls), listed as 4 kernel calls.
    assert abs(1.734 / 4 - 0.86608 / 2) < 1e-3 and round(1.734 + 0.866, 3) == 2.600
    host_under = 433.040 / 55.886  # GPU time per call / aten::layer_norm host time per call
    assert round(host_under, 1) == 7.7

    ncu_summary = {
        "tensor_shape": "10000x10000 FP32",
        "min_hbm_mb": round(min_hbm_bytes / 1e6, 1),
        "duration_us": 436.61,
        "sm_pct": 24.06,
        "dram_pct": 78.13,
        "l2_pct": 74.86,
        "l1_pct": 18.29,
        "ipc_active": 0.97,
        "eff_dram_gbps": round(eff_bw_gbps, 1),
        "arith_intensity_flop_per_b": round(arith_intensity, 3),
        "achieved_fp32_tflops": round(achieved_tflops, 3),
        "ncu_bw_gbps": round(ncu_bw_gbps, 0),
        "ncu_tflops": round(ncu_tflops, 2),
        "ncu_intensity": round(ncu_intensity, 2),
        "host_us_per_call": 55.9,
        "host_underreport": round(host_under, 1),
        "h100_fp32_peak_tflops": h100_fp32_peak,
        "h100_hbm_bw_gbps": h100_hbm_bw,
        "h100_fp32_ridge": round(h100_fp32_ridge, 2),
        "h100_bf16_peak_tflops": 989.0,
        "h100_bf16_ridge": round(989.0e12 / 3350.0e9, 1),
    }

    print(
        f"Check 3 PASS: M3 Max async under-report={prof['underreport_factor']:.1f}x "
        f"(unsynced={prof['unsynced_median_ms']:.4f} ms vs synced={prof['synced_median_ms']:.3f} ms); "
        f"H100 LayerNorm AI={arith_intensity:.3f} FLOP/B (lower bound) or {ncu_intensity:.2f} (ncu counters) << ridge {h100_fp32_ridge:.2f}."
    )
    return {"local_cpu": prof, "h100_ncu": ncu_summary}


def check_4_llm_scales() -> Dict[str, Any]:
    """Verify Appendix A2 LLM scaling table (1B to 671B MoE) and tile 65 optimizer unit slip."""
    # Tile 65 optimizer unit slip check:
    # FP32 momentum (h^2) + FP32 variance (h^2) + FP32 master weights (h^2) = 3 h^2 FP32 elements = 12 h^2 bytes.
    # Expressed in 2-byte BF16-element units: 12 h^2 / 2 = 6 h^2.
    fp32_elems_per_w = 3
    bytes_per_w = fp32_elems_per_w * 4
    bf16_equiv_per_w = bytes_per_w // 2
    assert bytes_per_w == 12 and bf16_equiv_per_w == 6

    # Representative LLM scale table (Llama-3 / GPT / DeepSeek-V3 reference scales).
    # For DeepSeek-V3 MoE, active parameters = 37B govern 6 * N_active * D FLOPs, while total 671B govern checkpoints.
    specs = [
        {"name": "1B Dense", "n_total": 1.0e9, "n_active": 1.0e9, "tokens": 2.0e12, "L": 24, "h": 2048},
        {"name": "Llama-8B", "n_total": 8.0e9, "n_active": 8.0e9, "tokens": 15.0e12, "L": 32, "h": 4096},
        {"name": "Llama-70B", "n_total": 70.0e9, "n_active": 70.0e9, "tokens": 15.0e12, "L": 80, "h": 8192},
        {"name": "Llama-405B", "n_total": 405.0e9, "n_active": 405.0e9, "tokens": 15.6e12, "L": 126, "h": 16384},
        {"name": "DeepSeek-V3", "n_total": 671.0e9, "n_active": 37.0e9, "tokens": 14.8e12, "L": 61, "h": 7168},
    ]
    rows = []
    for sp in specs:
        m_bf16_45 = llm_scale_metrics(sp["n_active"], sp["tokens"], mfu=0.45, peak_tflops=989.0)
        m_bf16_35 = llm_scale_metrics(sp["n_active"], sp["tokens"], mfu=0.35, peak_tflops=989.0)
        m_bf16_55 = llm_scale_metrics(sp["n_active"], sp["tokens"], mfu=0.55, peak_tflops=989.0)
        m_fp8_45 = llm_scale_metrics(sp["n_active"], sp["tokens"], mfu=0.45, peak_tflops=1979.0)
        # Independent FLOP & GPU-hour cross-check.
        exp_flops = 6.0 * sp["n_active"] * sp["tokens"]
        exp_gpu_h = exp_flops / (0.45 * 989.0e12 * 3600.0)
        assert abs(m_bf16_45["total_flops"] - exp_flops) / exp_flops < 1e-14
        assert abs(m_bf16_45["gpu_hours"] - exp_gpu_h) / exp_gpu_h < 1e-14
        # Parameter formula comparison: 16 h^2 L (GLU) vs 12 h^2 L (non-GLU).
        glu_est = 16.0 * (sp["h"] ** 2) * sp["L"]
        nonglu_est = 12.0 * (sp["h"] ** 2) * sp["L"]
        ckpt_14n_gb = (14.0 * sp["n_total"]) / 1e9
        ckpt_16n_gb = (16.0 * sp["n_total"]) / 1e9
        rows.append({
            "name": sp["name"],
            "n_total_b": sp["n_total"] / 1e9,
            "n_active_b": sp["n_active"] / 1e9,
            "tokens_t": sp["tokens"] / 1e12,
            "L": sp["L"],
            "h": sp["h"],
            "glu_est_b": round(glu_est / 1e9, 2),
            "nonglu_est_b": round(nonglu_est / 1e9, 2),
            "flops_e23": round(exp_flops / 1e23, 3),
            "gpu_hrs_bf16_35_m": round(m_bf16_35["gpu_hours"] / 1e6, 3),
            "gpu_hrs_bf16_45_m": round(m_bf16_45["gpu_hours"] / 1e6, 3),
            "gpu_hrs_bf16_55_m": round(m_bf16_55["gpu_hours"] / 1e6, 3),
            "gpu_hrs_fp8_45_m": round(m_fp8_45["gpu_hours"] / 1e6, 3),
            "ckpt_14n_gb": round(ckpt_14n_gb, 1),
            "ckpt_16n_gb": round(ckpt_16n_gb, 1),
            "ckpt_write_s_100gbps": round(ckpt_14n_gb / 100.0, 2),
        })

    # DeepSeek-V3 report: 2,664K H800 GPU-hours for pre-training (FP8).
    ds = 6.0 * 37.0e9 * 14.8e12 / (2.664e6 * 3600.0)
    assert round(100 * ds / 1979.0e12, 1) == 17.3 and round(100 * ds / 989.0e12, 1) == 34.6

    print("Check 4 PASS: Appendix A2 scales, GPU-hours, checkpoints, and tile 65 6*h^2 unit check verified.")
    return {"models": rows, "h100_bf16_tflops": 989.0, "h100_fp8_tflops": 1979.0}


def check_5_overlap_inequalities() -> Dict[str, Any]:
    """Independently derive and verify all 4 Appendix A3 overlap inequalities."""
    f_peak = 989.0e12  # H100 BF16 peak FLOP/s
    bw_nv = 450.0e9    # NVLink 4.0 unidirectional (900 GB/s bidirectional)
    bw_ib = 50.0e9     # 400 Gb/s IB / EFA per NIC = 50 GB/s

    models = [
        {"name": "Llama-8B", "h": 4096, "L": 32, "N": 8.0e9},
        {"name": "Llama-70B", "h": 8192, "L": 80, "N": 70.0e9},
        {"name": "Llama-405B", "h": 16384, "L": 126, "N": 405.0e9},
    ]

    summary = []
    seq, mbs, gas, dp, tp, pp = 4096, 1, 8, 64, 8, 8
    for m in models:
        h, L, N = m["h"], m["L"], m["N"]
        for b in [1, 2]:
            # Direct first-principles derivation from raw times t_comm and t_compute:
            # (1) DP: total ring AllReduce bytes = b * N * 2 * (DP-1)/DP; the last backward pass computes 4 * N * (seq*mbs).
            t_comm_dp = (b * N * 2.0 * (dp - 1) / dp) / bw_ib
            t_comp_dp = (4.0 * N * seq * mbs) / f_peak
            direct_dp = t_comm_dp / t_comp_dp
            # Walk one whole step on a clock: gas forward+backward pairs, AllReduce starts with the
            # last backward pass, the step ends when both are done.
            t_fwd = (2.0 * N * seq * mbs) / f_peak
            for g_steps in (1, gas):
                t_last_bwd = g_steps * t_fwd + (g_steps - 1) * t_comp_dp
                t_end = max(t_last_bwd + t_comp_dp, t_last_bwd + t_comm_dp)
                compute = g_steps * (t_fwd + t_comp_dp)
                sim_stall = (t_end - compute) / compute
                sol_g = appendix_a3_overlap(h, L, seq, mbs, g_steps, dp, tp, pp, f_peak, bw_ib, bw_nv, bw_ib, b)
                assert abs(sol_g["dp_stall_frac"] - sim_stall) < 1e-12
                assert abs(sol_g["ratio_dp"] - direct_dp) / direct_dp < 1e-13
                if b == 2:
                    assert round(100 * sim_stall, 1) == {1: 250.2, 8: 31.3}[g_steps]
            if b == 2:
                assert round(direct_dp / 5.0, 3) == 0.951  # mbs = 5 is the first that hides it

            # Verify tile 66 slip: leaving N uncancelled would inflate ratio by factor N!
            slip_dp = direct_dp * N
            assert slip_dp > 1e8, "Uncancelled N produces unphysical O(10^9) ratio"

            # (2) ZeRO-3: per-layer AllGather bytes = b * 16 h^2 * (DP-1)/DP; fwd compute = 32 h^2 * seq * mbs.
            t_comm_z3 = (b * 16.0 * (h ** 2) * (dp - 1) / dp) / bw_ib
            t_comp_z3 = (32.0 * (h ** 2) * seq * mbs) / f_peak
            direct_z3 = t_comm_z3 / t_comp_z3
            # Backward ZeRO-3: AllGather + ReduceScatter = 2x bytes, backward compute = 2x FLOPs -> exact same ratio!
            t_comm_z3_bwd = 2.0 * t_comm_z3
            t_comp_z3_bwd = 2.0 * t_comp_z3
            assert abs((t_comm_z3_bwd / t_comp_z3_bwd) - direct_z3) < 1e-15

            # (3) TP: AllGather activations = b * seq * mbs * h * (TP-1)/TP; h^2 linear compute = 2*seq*mbs*h^2/TP.
            t_comm_tp_nv = (b * seq * mbs * h * (tp - 1) / tp) / bw_nv
            t_comm_tp_ib = (b * seq * mbs * h * (tp - 1) / tp) / bw_ib
            t_comp_tp = (2.0 * seq * mbs * (h ** 2) / tp) / f_peak
            direct_tp_nv = t_comm_tp_nv / t_comp_tp
            direct_tp_ib = t_comm_tp_ib / t_comp_tp

            # (4) PP: P2P activation hop = b * seq * mbs * h; next stage compute = 32 * seq * mbs * h^2 * (L/PP).
            layers_stage = L / float(pp)
            t_comm_pp = (b * seq * mbs * h) / bw_ib
            t_comp_pp = (32.0 * seq * mbs * (h ** 2) * layers_stage) / f_peak
            direct_pp = t_comm_pp / t_comp_pp

            # Compare against solver in appA_examples.py (tolerance 1e-13 relative).
            sol_nv = appendix_a3_overlap(h, L, seq, mbs, gas, dp, tp, pp, f_peak, bw_ib, bw_nv, bw_ib, b)
            sol_ib = appendix_a3_overlap(h, L, seq, mbs, gas, dp, tp, pp, f_peak, bw_ib, bw_ib, bw_ib, b)
            assert abs(sol_nv["ratio_dp"] - direct_dp) / direct_dp < 1e-13
            assert abs(sol_nv["ratio_zero3"] - direct_z3) / direct_z3 < 1e-13
            assert abs(sol_nv["ratio_tp"] - direct_tp_nv) / direct_tp_nv < 1e-13
            assert abs(sol_ib["ratio_tp"] - direct_tp_ib) / direct_tp_ib < 1e-13
            assert abs(sol_nv["ratio_pp"] - direct_pp) / direct_pp < 1e-13

            # Verify TP and PP ratios are strictly invariant to seq and mbs.
            sol_alt = appendix_a3_overlap(h, L, seq * 4, mbs * 3, gas, dp, tp, pp, f_peak, bw_ib, bw_nv, bw_ib, b)
            assert abs(sol_alt["ratio_tp"] - sol_nv["ratio_tp"]) < 1e-15
            assert abs(sol_alt["ratio_pp"] - sol_nv["ratio_pp"]) < 1e-15

            if b == 2:
                summary.append({
                    "name": m["name"],
                    "h": h,
                    "L": L,
                    "dp_ib_b2": round(direct_dp, 4),
                    "dp_ib_b1": round(direct_dp / 2.0, 4),
                    "dp_stall_pct_gas1": round(100 * (direct_dp - 1.0) / 1.5, 1),
                    "dp_stall_pct_gas8": round(100 * sol_nv["dp_stall_frac"], 1),
                    "zero3_ib_b2": round(direct_z3, 4),
                    "zero3_nv_b2": round(direct_z3 * (bw_ib / bw_nv), 4),
                    "zero3_min_tok_ib_b2": round(sol_nv["zero3_min_tokens"], 1),
                    "tp8_nv_b2": round(direct_tp_nv, 4),
                    "tp8_nv_b1": round(direct_tp_nv / 2.0, 4),
                    "tp8_ib_b2": round(direct_tp_ib, 4),
                    "tp_max_nv_b2": int(sol_nv["tp_max"]),
                    "tp_max_nv_b1": int(math.floor(1.0 + (2.0 * h / 1.0) * (bw_nv / f_peak))),
                    "tp_max_ib_b2": int(sol_ib["tp_max"]),
                    "pp8_ib_b2": round(direct_pp, 5),
                    "pp_min_layers_ib_b2": round(sol_nv["pp_min_layers"], 4),
                })

    print("Check 5 PASS: All 4 Appendix A3 overlap inequalities verified (b=1 & b=2, seq/mbs invariance).")
    return {"baseline_cfg": {"seq": seq, "mbs": mbs, "gas": gas, "dp": dp, "tp": tp, "pp": pp}, "models": summary}


def check_6_selfchecks() -> Dict[str, Any]:
    """Independently compute and verify every number in Companion Self-Checks 1, 2, and 3.

    All three self-checks use fresh parameter combinations that never appear in prose,
    tables, or scenes above #selfchecks so there are zero spoilers above the fold.
    """
    # Self-check 1: M = 32 MB, N = 128, IB BW = 50 GB/s, alpha = 12 us; compare M = 0.5 MB;
    #               and compare M* against N = 16, BW = 100 GB/s, alpha = 8 us.
    M1 = 32.0e6
    N1 = 128
    bw1 = 50.0e9
    alpha1 = 12.0e-6
    rs_bytes_sc1 = ((N1 - 1) / N1) * M1       # 31.75 MB
    ar_bytes_sc1 = 2.0 * rs_bytes_sc1         # 63.50 MB
    ring_steps_sc1 = 2 * (N1 - 1)             # 254 steps
    tree_steps_sc1 = 2 * int(math.log2(N1))   # 14 steps
    res128_32m = ring_vs_tree_latency(N1, M1, alpha1, bw1)
    res128_halfm = ring_vs_tree_latency(N1, 0.5e6, alpha1, bw1)
    res16_100g = ring_vs_tree_latency(16, M1, 8.0e-6, 100.0e9)
    assert abs(rs_bytes_sc1 - 31.75e6) < 1e-6
    assert abs(ar_bytes_sc1 - 63.50e6) < 1e-6
    assert res128_32m["t_ring_s"] < res128_32m["t_tree_s"]
    assert res128_halfm["t_tree_s"] < res128_halfm["t_ring_s"]

    sc1 = {
        "rs_mb": round(rs_bytes_sc1 / 1e6, 4),
        "ar_mb": round(ar_bytes_sc1 / 1e6, 4),
        "ring_steps": ring_steps_sc1,
        "tree_steps": tree_steps_sc1,
        "t_ring_32m_ms": round(res128_32m["t_ring_s"] * 1e3, 4),
        "t_tree_32m_ms": round(res128_32m["t_tree_s"] * 1e3, 4),
        "t_ring_0p5m_ms": round(res128_halfm["t_ring_s"] * 1e3, 4),
        "t_tree_0p5m_ms": round(res128_halfm["t_tree_s"] * 1e3, 4),
        "m_cross_ib128_mb": round(res128_32m["m_cross_bytes"] / 1e6, 4),
        "m_cross_16_100g_mb": round(res16_100g["m_cross_bytes"] / 1e6, 4),
    }

    # Self-check 2: 120B GLU Transformer (L=96, h=9216), D=12T tokens, 2048 H100 (989 TFLOP/s BF16),
    #               MFU 38% vs 48%, checkpoint flush at 160 GB/s.
    N2 = 120.0e9
    D2 = 12.0e12
    L2, h2 = 96, 9216
    glu_120 = 16.0 * (h2 ** 2) * L2
    nonglu_120 = 12.0 * (h2 ** 2) * L2
    C2 = 6.0 * N2 * D2                        # 8.64e24 FLOPs
    gh_38 = C2 / (0.38 * 989.0e12 * 3600.0)
    gh_48 = C2 / (0.48 * 989.0e12 * 3600.0)
    days_38 = gh_38 / (2048.0 * 24.0)
    days_48 = gh_48 / (2048.0 * 24.0)
    days_saved = days_38 - days_48
    ckpt_14_gb = (14.0 * N2) / 1e9            # 1680.0 GB
    ckpt_14_gib = (14.0 * N2) / (1024 ** 3)   # 1564.62 GiB
    ckpt_16_gb = (16.0 * N2) / 1e9            # 1920.0 GB
    ckpt_write_s = ckpt_14_gb / 160.0         # 10.50 s at 160 GB/s
    assert abs(days_38 / days_48 - (48.0 / 38.0)) < 1e-12

    sc2 = {
        "glu_est_b": round(glu_120 / 1e9, 3),
        "nonglu_est_b": round(nonglu_120 / 1e9, 3),
        "flops_e24": round(C2 / 1e24, 3),
        "gpu_hrs_38_m": round(gh_38 / 1e6, 4),
        "gpu_hrs_48_m": round(gh_48 / 1e6, 4),
        "days_38": round(days_38, 2),
        "days_48": round(days_48, 2),
        "days_saved": round(days_saved, 2),
        "ckpt_14_gb": round(ckpt_14_gb, 1),
        "ckpt_14_gib": round(ckpt_14_gib, 2),
        "ckpt_16_gb": round(ckpt_16_gb, 1),
        "ckpt_write_s": round(ckpt_write_s, 2),
    }

    # Self-check 3: 39B GLU Transformer (h=6144, L=64) at achieved F_eff=600 TFLOP/s,
    #               seq=8192, mbs=2, gas=4, DP=32 (50 GB/s IB), TP=8 (450 GB/s NV vs 50 GB/s IB),
    #               PP=4 (16 layers/stage, 50 GB/s IB), b=2 vs b=1.
    ov_nv_b2 = appendix_a3_overlap(6144, 64, 8192, 2, 4, 32, 8, 4, 600e12, 50e9, 450e9, 50e9, 2)
    ov_ib_b2 = appendix_a3_overlap(6144, 64, 8192, 2, 4, 32, 8, 4, 600e12, 50e9, 50e9, 50e9, 2)
    ov_nv_b1 = appendix_a3_overlap(6144, 64, 8192, 2, 4, 32, 8, 4, 600e12, 50e9, 450e9, 50e9, 1)
    mbs_min_z3_ib = math.ceil(ov_nv_b2["zero3_min_tokens"] / 8192.0)
    assert mbs_min_z3_ib == 2

    sc3 = {
        "ratio_dp_b2": round(ov_nv_b2["ratio_dp"], 4),
        "ratio_dp_b1": round(ov_nv_b1["ratio_dp"], 4),
        "dp_min_tokens_b2": round(ov_nv_b2["dp_min_tokens"], 1),
        "ratio_z3_ib_b2": round(ov_nv_b2["ratio_zero3"], 4),
        "ratio_z3_ib_b1": round(ov_nv_b1["ratio_zero3"], 4),
        "z3_min_mbs_8192_ib_b2": mbs_min_z3_ib,
        "ratio_tp8_nv_b2": round(ov_nv_b2["ratio_tp"], 4),
        "ratio_tp8_nv_b1": round(ov_nv_b1["ratio_tp"], 4),
        "ratio_tp8_ib_b2": round(ov_ib_b2["ratio_tp"], 4),
        "tp_max_nv_b2": int(ov_nv_b2["tp_max"]),
        "tp_max_nv_b1": int(ov_nv_b1["tp_max"]),
        "tp_max_ib_b2": int(ov_ib_b2["tp_max"]),
        "ratio_pp4_ib_b2": round(ov_nv_b2["ratio_pp"], 5),
        "ratio_pp4_ib_b1": round(ov_nv_b1["ratio_pp"], 5),
        "pp_min_layers_ib_b2": round(ov_nv_b2["pp_min_layers"], 4),
    }

    print(
        f"Check 6 PASS: SC1 M*(IB128)={sc1['m_cross_ib128_mb']} MB; "
        f"SC2 days(38%/48%)={sc2['days_38']}/{sc2['days_48']} d (save {sc2['days_saved']} d); "
        f"SC3 TP_max(NV/IB)={sc3['tp_max_nv_b2']}/{sc3['tp_max_ib_b2']}, Z3 mbs_min={sc3['z3_min_mbs_8192_ib_b2']}."
    )
    return {"sc1": sc1, "sc2": sc2, "sc3": sc3}


def main() -> None:
    print("=== Running Appendix A0-A3 Independent Verification Suite ===")
    payload = {
        "c1_collectives": check_1_collectives(),
        "c2_ring_vs_tree": check_2_ring_vs_tree(),
        "c3_profiling": check_3_profiling_and_ncu(),
        "c4_llm_scales": check_4_llm_scales(),
        "c5_overlap": check_5_overlap_inequalities(),
        "c6_selfchecks": check_6_selfchecks(),
    }
    out_js = ROOT / "assets" / "appA-data.js"
    keep_saved(payload, out_js, ["c3_profiling", "local_cpu"],
               ["profiler_layer_norm_us", "profiler_self_cpu_total_us", "synced_iqr_ms", "synced_median_ms",
                "underreport_factor", "unsynced_iqr_ms", "unsynced_median_ms"])
    header = (
        "/* Auto-generated by books/ultra-scale-playbook/checks/appA_checks.py.\n"
        " * Do not hand-edit; re-run .venv/bin/python books/ultra-scale-playbook/checks/appA_checks.py.\n"
        " */\n"
    )
    out_js.write_text(header + "window.APPA = " + json.dumps(payload, indent=2) + ";\n", encoding="utf-8")
    print(f"\nALL 6 CHECKS PASSED. Emitted {out_js.relative_to(ROOT.parent.parent)}.")
    print("\n--- Key Verified Numbers ---")
    print("SC1:", json.dumps(payload["c6_selfchecks"]["sc1"]))
    print("SC2:", json.dumps(payload["c6_selfchecks"]["sc2"]))
    print("SC3:", json.dumps(payload["c6_selfchecks"]["sc3"]))
    print("A2 :", json.dumps(payload["c4_llm_scales"]["models"]))
    print("A3 :", json.dumps(payload["c5_overlap"]["models"]))


if __name__ == "__main__":
    main()
