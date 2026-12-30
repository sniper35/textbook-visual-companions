"""Deterministic verification script for Austin et al., How to Scale Your Model, Chapter 1.

Computes and verifies every numerical claim in ch01.html, cross-checks all five exercises
(1.1 through 1.5) against Chapter 12 printed solutions and independent numerical root finding,
runs a real local fp32 GEMM roofline sweep on Apple M3 Max (arm64, NumPy Accelerate BLAS),
and writes:
  - books/how-to-scale-your-model/assets/ch01-data.js  (window.CH01)
  - books/how-to-scale-your-model/data/ch01-checks.json
"""

from __future__ import annotations

import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from saved_run import keep_saved  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "assets"
SEED = 20261220

# Hardware specs from book p. 19 (Ch 2 table, PDF p. 20) and H100 SXM5 from book p. 7 & p. 128.
# All rates in SI decimal units (FLOPs/s, bytes/s) matching the book's scientific notation.
HARDWARE = {
    "tpu_v3": {
        "label": "TPU v3",
        "hbm_gb": 32,
        "hbm_bw": 9.0e11,
        "bf16_flops": 1.40e14,
        "int8_ops": 1.40e14,
        "ici_1way": 1.0e11,
        "ici_bidi": 2.0e11,
    },
    "tpu_v4p": {
        "label": "TPU v4p",
        "hbm_gb": 32,
        "hbm_bw": 1.2e12,
        "bf16_flops": 2.75e14,
        "int8_ops": 2.75e14,
        "ici_1way": 4.5e10,
        "ici_bidi": 9.0e10,
    },
    "tpu_v5e": {
        "label": "TPU v5e",
        "hbm_gb": 16,
        "hbm_bw": 8.1e11,          # Ch 2 table p. 19 and Exercise 1.1 p. 11 (p. 8 text writes 8.2e11)
        "hbm_bw_ch1_text": 8.2e11, # Book pp. 8 and 10 rounded value
        "bf16_flops": 1.97e14,
        "int8_ops": 3.94e14,
        "ici_1way": 4.5e10,
        "ici_bidi": 9.0e10,
    },
    "tpu_v5p": {
        "label": "TPU v5p",
        "hbm_gb": 96,
        "hbm_bw": 2.8e12,
        "bf16_flops": 4.59e14,
        "int8_ops": 9.18e14,
        "ici_1way": 9.0e10,
        "ici_bidi": 1.8e11,
        "vpu_flops": 7.0e12,       # Book p. 8 footnote 8
    },
    "tpu_v6e": {
        "label": "TPU v6e",
        "hbm_gb": 32,
        "hbm_bw": 1.6e12,
        "bf16_flops": 9.20e14,          # Ch 2 table p. 19 (book p. 7 text writes 9.1e14)
        "bf16_flops_ch1_text": 9.10e14, # Book p. 7 text value
        "int8_ops": 1.84e15,
        "ici_1way": 9.0e10,
        "ici_bidi": 1.8e11,
    },
    "h100_sxm": {
        "label": "NVIDIA H100 SXM5",
        "hbm_gb": 80,
        "hbm_bw": 3.35e12,              # Book p. 7 & Ch 12 Solution 1.5 p. 128
        "bf16_flops": 9.89e14,          # Book p. 7 (dense; spec sheet 1,979 TFLOPS is 2:4 sparse)
        "bf16_flops_sol15": 1.0e15,     # Ch 12 Solution 1.5 p. 128 rounding
        "int8_ops": 1.979e15,           # Dense FP8/INT8 (half of 3,958 sparse)
        "ici_1way": 4.5e11,             # NVLink 4th gen unidirectional (900 GB/s bidi, disclosed)
        "ici_bidi": 9.0e11,
    },
}


def matmul_metrics(
    B: float,
    D: float,
    F: float,
    peak: float,
    bw: float,
    act_b: int = 2,
    w_b: int = 2,
    out_b: int = 2,
) -> dict[str, float]:
    """Exact single-chip roofline metrics for [B, D] @ [D, F] -> [B, F]."""
    assert B > 0 and D > 0 and F > 0 and peak > 0 and bw > 0
    flops = 2.0 * B * D * F
    nbytes = B * D * act_b + D * F * w_b + B * F * out_b
    intensity = flops / nbytes
    ridge = peak / bw
    t_math = flops / peak
    t_comms = nbytes / bw
    t_lower = max(t_math, t_comms)
    t_upper = t_math + t_comms
    achieved = flops / t_lower
    return {
        "flops": flops,
        "bytes": nbytes,
        "intensity": intensity,
        "ridge": ridge,
        "t_math": t_math,
        "t_comms": t_comms,
        "t_lower": t_lower,
        "t_upper": t_upper,
        "achieved_flops": achieved,
        "utilization": achieved / peak,
    }


def solve_bcrit_exact(
    D: float,
    F: float,
    ridge: float,
    act_b: int = 2,
    w_b: int = 2,
    out_b: int = 2,
) -> float | None:
    """Closed-form critical batch size cross-checked via Brent root finding."""
    denom = 2.0 * D * F - ridge * (D * act_b + F * out_b)
    if denom <= 0.0:
        # Verify asymptotically: as B -> inf, I(B) -> 2*D*F / (D*act_b + F*out_b) <= ridge.
        i_inf = 2.0 * D * F / (D * act_b + F * out_b)
        assert i_inf <= ridge + 1e-12
        return None
    b_closed = (ridge * D * F * w_b) / denom

    # Independent verification via scalar root finding on I(B) - ridge = 0.
    def residual(b: float) -> float:
        return (2.0 * b * D * F) / (b * D * act_b + D * F * w_b + b * F * out_b) - ridge

    b_root = brentq(residual, 1e-6, max(10.0 * b_closed, 1e9), xtol=1e-12, rtol=1e-12)
    rel_err = abs(b_closed - b_root) / b_closed
    assert rel_err < 1e-11, f"Closed-form vs Brent mismatch: {rel_err}"
    return float(b_closed)


def check_hardware_and_bounds() -> dict:
    """Verify hardware ridge points, 1e12 FLOP timings, and factor-of-2 overlap sandwich."""
    hw_summary = {}
    for key, h in HARDWARE.items():
        ridge_bf16 = h["bf16_flops"] / h["hbm_bw"]
        ridge_int8 = h["int8_ops"] / h["hbm_bw"]
        ridge_ici = h["bf16_flops"] / h["ici_1way"]
        entry = {
            "label": h["label"],
            "hbm_gb": h["hbm_gb"],
            "hbm_bw": h["hbm_bw"],
            "bf16_flops": h["bf16_flops"],
            "int8_ops": h["int8_ops"],
            "ici_1way": h["ici_1way"],
            "ici_bidi": h["ici_bidi"],
            "ridge_bf16": ridge_bf16,
            "ridge_int8": ridge_int8,
            "ridge_ici_1way": ridge_ici,
            "ridge_ici_bidi": h["bf16_flops"] / h["ici_bidi"],
        }
        if "hbm_bw_ch1_text" in h:
            entry["ridge_bf16_ch1_text"] = h["bf16_flops"] / h["hbm_bw_ch1_text"]
        if "bf16_flops_ch1_text" in h:
            entry["ridge_bf16_ch1_text"] = h["bf16_flops_ch1_text"] / h["hbm_bw"]
        if "bf16_flops_sol15" in h:
            entry["ridge_bf16_sol15"] = h["bf16_flops_sol15"] / h["hbm_bw"]
        hw_summary[key] = entry

    # Verify book p. 7 1e12 FLOPs examples.
    t_h100_1t = 1e12 / HARDWARE["h100_sxm"]["bf16_flops"]
    t_v6e_1t_p7 = 1e12 / HARDWARE["tpu_v6e"]["bf16_flops_ch1_text"]
    t_v6e_1t_tbl = 1e12 / HARDWARE["tpu_v6e"]["bf16_flops"]
    assert abs(t_h100_1t * 1e3 - 1.0111223) < 1e-4
    assert abs(t_v6e_1t_p7 * 1e3 - 1.0989011) < 1e-4
    assert abs(t_v6e_1t_tbl * 1e3 - 1.0869565) < 1e-4

    # Verify factor-of-2 overlap bound T_upper / T_lower = 1 + min(r, 1/r) <= 2.
    ratios = np.logspace(-2, 2, 401)
    upper_over_lower = (ratios + 1.0) / np.maximum(ratios, 1.0)
    assert np.max(upper_over_lower) <= 2.0 + 1e-15
    assert abs(float(upper_over_lower[200]) - 2.0) < 1e-15  # Exact equality at r = 1

    # Verify TPU v5e HBM slip numbers (p. 8 vs p. 19).
    v5e_ridge_tbl = hw_summary["tpu_v5e"]["ridge_bf16"]
    v5e_ridge_p8 = hw_summary["tpu_v5e"]["ridge_bf16_ch1_text"]
    assert abs(v5e_ridge_tbl - 243.2098765) < 1e-4
    assert abs(v5e_ridge_p8 - 240.2439024) < 1e-4

    # Verify dot product arithmetic intensity convergence (book p. 8).
    dot_ns = [16, 128, 1024, 65536]
    dot_rows = []
    for n in dot_ns:
        fl = 2 * n - 1
        nb = 4 * n + 2
        ai = fl / nb
        assert ai < 0.5
        dot_rows.append({"N": n, "flops": fl, "bytes": nb, "intensity": ai})
    # Footnote 8: TPU v5p VPU ridge.
    v5p_vpu_ridge = HARDWARE["tpu_v5p"]["vpu_flops"] / HARDWARE["tpu_v5p"]["hbm_bw"]
    assert abs(v5p_vpu_ridge - 2.5) < 1e-12

    return {
        "hardware": hw_summary,
        "one_tflop_ms": {
            "h100": t_h100_1t * 1e3,
            "v6e_p7": t_v6e_1t_p7 * 1e3,
            "v6e_table": t_v6e_1t_tbl * 1e3,
        },
        "overlap_peak_ratio": float(np.max(upper_over_lower)),
        "dot_product": {
            "rows": dot_rows,
            "limit": 0.5,
            "v5p_vpu_ridge": v5p_vpu_ridge,
        },
    }


def check_matmul_and_network() -> dict:
    """Verify single-chip matmul roofline, finite (D, F) limits, and 2-chip ICI split."""
    v5e = HARDWARE["tpu_v5e"]
    ridge_tbl = v5e["bf16_flops"] / v5e["hbm_bw"]
    ridge_p10 = v5e["bf16_flops"] / v5e["hbm_bw_ch1_text"]

    # Finite (D, F) critical batch sizes for bf16 matmul on TPU v5e.
    shapes = [
        ("LLaMA 3-70B MLP (8192, 28672)", 8192, 28672),
        ("4096 x 16384 MLP", 4096, 16384),
        ("2048 x 2048 Square", 2048, 2048),
        ("1024 x 1024 Small", 1024, 1024),
        ("512 x 512 Tiny", 512, 512),
        ("256 x 256 Impossible", 256, 256),
    ]
    bf16_shapes = []
    for label, D, F in shapes:
        bc_tbl = solve_bcrit_exact(D, F, ridge_tbl, 2, 2, 2)
        bc_p10 = solve_bcrit_exact(D, F, ridge_p10, 2, 2, 2)
        i_max = (D * F) / (D + F)  # Asymptotic ceiling of bf16 intensity as B -> inf
        bf16_shapes.append({
            "label": label,
            "D": D,
            "F": F,
            "i_max": i_max,
            "b_crit_table": bc_tbl,
            "b_crit_p10": bc_p10,
        })

    # Verify 2-chip ICI contracting-dimension split (book pp. 10-11).
    ici_ridge = v5e["bf16_flops"] / v5e["ici_1way"]
    d_crit_exact = 2.0 * ici_ridge
    assert abs(ici_ridge - 4377.7777778) < 1e-4
    assert abs(d_crit_exact - 8755.5555556) < 1e-4

    # Verify B and F cancellation across distinct (B, F) pairs at fixed D.
    ici_points = []
    for D in [2048, 4096, 8192, 8756, 16384]:
        # Compute at two completely different (B, F) pairs to confirm invariance.
        m1_fl = 128 * D * 4096
        m1_by = 2 * 128 * 4096
        m2_fl = 1024 * D * 28672
        m2_by = 2 * 1024 * 28672
        i1 = m1_fl / m1_by
        i2 = m2_fl / m2_by
        assert abs(i1 - D / 2.0) < 1e-12 and abs(i2 - D / 2.0) < 1e-12
        t_math = m1_fl / v5e["bf16_flops"]
        t_comms = m1_by / v5e["ici_1way"]
        util = min(1.0, i1 / ici_ridge)
        # Footnote 11 check: partial-sum addition FLOPs are B*F (not D*F).
        add_frac_true = (128 * 4096) / (2.0 * 128 * D * 4096)  # Exact 1 / (2*D)
        assert abs(add_frac_true - 1.0 / (2.0 * D)) < 1e-15
        ici_points.append({
            "D": D,
            "net_intensity": i1,
            "utilization": util,
            "compute_bound": bool(i1 > ici_ridge),
            "add_frac_true": add_frac_true,
        })

    # Verify book Fig. 2 comparison: BW1 = v5e (8.1e11) vs BW2 = v5p (2.8e12) at fixed C = v5e.
    bw1, bw2, peak = v5e["hbm_bw"], HARDWARE["tpu_v5p"]["hbm_bw"], v5e["bf16_flops"]
    r1, r2 = peak / bw1, peak / bw2
    algo1_i, algo_m_i, algo2_i = 40.0, 120.0, 1200.0
    fig2_check = {
        "bw1": bw1,
        "bw2": bw2,
        "peak": peak,
        "ridge1": r1,
        "ridge2": r2,
        "bw_gain": bw2 / bw1,
        "algo1_gain": min(peak, bw2 * algo1_i) / min(peak, bw1 * algo1_i),
        "algo_m_u1": min(peak, bw1 * algo_m_i) / peak,
        "algo_m_u2": min(peak, bw2 * algo_m_i) / peak,
        "algo2_gain": min(peak, bw2 * algo2_i) / min(peak, bw1 * algo2_i),
    }
    assert abs(fig2_check["algo1_gain"] - bw2 / bw1) < 1e-12
    assert abs(fig2_check["algo2_gain"] - 1.0) < 1e-12

    return {
        "bf16_shapes": bf16_shapes,
        "ici_2chip": {
            "ici_1way": v5e["ici_1way"],
            "bf16_flops": v5e["bf16_flops"],
            "ici_ridge": ici_ridge,
            "d_crit_exact": d_crit_exact,
            "d_crit_int": int(math.ceil(d_crit_exact)),
            "points": ici_points,
        },
        "fig2_check": fig2_check,
    }


def check_exercises() -> dict:
    """Verify all five exercises (1.1 through 1.5) independently and against Ch 12."""
    v5e = HARDWARE["tpu_v5e"]
    h100 = HARDWARE["h100_sxm"]

    # Exercise 1.1: int8[B, D] @_D int8[D, F] -> int8[B, F] on TPU v5e (8.1e11 B/s, 3.94e14 OPs/s).
    ex11_ridge = v5e["int8_ops"] / v5e["hbm_bw"]
    ex11_bcrit_asymp = ex11_ridge / 2.0
    ex11_bcrit_70b = solve_bcrit_exact(8192, 28672, ex11_ridge, act_b=1, w_b=1, out_b=1)
    ex11_concrete = matmul_metrics(512, 8192, 28672, v5e["int8_ops"], v5e["hbm_bw"], 1, 1, 1)
    assert abs(ex11_ridge - 486.4197531) < 1e-4
    assert abs(ex11_bcrit_asymp - 243.2098765) < 1e-4
    # Confirm bf16 and int8 have identical asymptotic critical batch size on TPU v5e.
    assert abs(ex11_bcrit_asymp - (v5e["bf16_flops"] / v5e["hbm_bw"])) < 1e-12

    # Exercise 1.2: W8A16 bf16[B, D] * int8[D, F] -> bf16[B, F] at bf16 peak 1.97e14 FLOPs/s.
    ex12_ridge_tbl = v5e["bf16_flops"] / v5e["hbm_bw"]
    ex12_ridge_p8 = v5e["bf16_flops"] / v5e["hbm_bw_ch1_text"]
    ex12_bcrit_tbl = ex12_ridge_tbl / 2.0
    ex12_bcrit_p8 = ex12_ridge_p8 / 2.0
    ex12_bcrit_70b = solve_bcrit_exact(8192, 28672, ex12_ridge_tbl, act_b=2, w_b=1, out_b=2)
    assert abs(ex12_bcrit_tbl - 121.6049383) < 1e-4
    assert abs(ex12_bcrit_p8 - 120.1219512) < 1e-4

    # Exercise 1.3: W8A16 achievable FLOPs/s vs B for several (D, F) pairs on TPU v5e.
    ex13_bs = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    ex13_configs = [
        ("D=8192, F=28672", 8192, 28672),
        ("D=4096, F=16384", 4096, 16384),
        ("D=2048, F=2048", 2048, 2048),
        ("D=512, F=512", 512, 512),
        ("D=256, F=256", 256, 256),
    ]
    ex13_curves = []
    for label, D, F in ex13_configs:
        b_crit = solve_bcrit_exact(D, F, ex12_ridge_tbl, act_b=2, w_b=1, out_b=2)
        i_asymp_b_inf = (D * F) / (D + F)  # As B -> inf, 2BDF/(2BD + DF + 2BF) -> DF/(D + F)
        peak_ceiling_flops = min(v5e["bf16_flops"], v5e["hbm_bw"] * i_asymp_b_inf)
        pts = []
        for b in ex13_bs:
            m = matmul_metrics(b, D, F, v5e["bf16_flops"], v5e["hbm_bw"], 2, 1, 2)
            pts.append({
                "B": b,
                "intensity": m["intensity"],
                "achieved_tflops": m["achieved_flops"] / 1e12,
                "utilization": m["utilization"],
            })
        ex13_curves.append({
            "label": label,
            "D": D,
            "F": F,
            "b_crit": b_crit,
            "i_max": i_asymp_b_inf,
            "ceiling_tflops": peak_ceiling_flops / 1e12,
            "points": pts,
        })
    # Verify D=256, F=256 never reaches peak (ceiling = 128 * 8.1e11 = 103.68 TFLOPs/s < 197).
    assert ex13_curves[-1]["b_crit"] is None
    assert abs(ex13_curves[-1]["ceiling_tflops"] - 103.68) < 1e-6

    # Exercise 1.4: int8[B, D] *_D int8[B, D, F] -> int8[B, F] (per-example weight matrix).
    # Intensity = 2*B*D*F / (B*D + B*D*F + B*F) = 2 / (1 + 1/F + 1/D), independent of B.
    ex14_cases = []
    for D, F in [(256, 256), (1024, 4096), (4096, 16384), (8192, 28672)]:
        i_b1 = (2.0 * 1 * D * F) / (1 * D + 1 * D * F + 1 * F)
        i_b4096 = (2.0 * 4096 * D * F) / (4096 * D + 4096 * D * F + 4096 * F)
        assert abs(i_b1 - i_b4096) < 1e-15
        assert i_b1 < 2.0
        util_v5e = (v5e["hbm_bw"] * i_b1) / v5e["int8_ops"]
        ex14_cases.append({
            "D": D,
            "F": F,
            "intensity": i_b1,
            "v5e_int8_util": util_v5e,
        })

    # Exercise 1.5: NVIDIA H100 SXM5 memory rooflines (bf16, fp8/int8, W8A16).
    h100_bf16_ridge = h100["bf16_flops"] / h100["hbm_bw"]
    h100_bf16_sol15 = h100["bf16_flops_sol15"] / h100["hbm_bw"]
    h100_int8_ridge = h100["int8_ops"] / h100["hbm_bw"]
    h100_int8_bcrit = h100_int8_ridge / 2.0
    h100_w8a16_bcrit = h100_bf16_ridge / 2.0
    h100_bf16_70b = solve_bcrit_exact(8192, 28672, h100_bf16_ridge, 2, 2, 2)
    assert abs(h100_bf16_ridge - 295.2238806) < 1e-4
    assert abs(h100_bf16_sol15 - 298.5074627) < 1e-4
    assert abs(h100_w8a16_bcrit - 147.6119403) < 1e-4

    return {
        "ex11": {
            "hbm_bw": v5e["hbm_bw"],
            "int8_ops": v5e["int8_ops"],
            "ridge": ex11_ridge,
            "b_crit_asymp": ex11_bcrit_asymp,
            "b_crit_70b": ex11_bcrit_70b,
            "concrete_512_70b": ex11_concrete,
        },
        "ex12": {
            "ridge_table": ex12_ridge_tbl,
            "ridge_p8": ex12_ridge_p8,
            "b_crit_table": ex12_bcrit_tbl,
            "b_crit_p8": ex12_bcrit_p8,
            "b_crit_70b": ex12_bcrit_70b,
        },
        "ex13": {
            "batch_sizes": ex13_bs,
            "curves": ex13_curves,
        },
        "ex14": {
            "limit": 2.0,
            "v5e_int8_ridge": ex11_ridge,
            "max_util_v5e_int8": 2.0 / ex11_ridge,
            "cases": ex14_cases,
        },
        "ex15": {
            "h100_bf16_dense": h100["bf16_flops"],
            "h100_bf16_sparse_spec": 1.979e15,
            "h100_hbm_bw": h100["hbm_bw"],
            "b_crit_bf16_exact": h100_bf16_ridge,
            "b_crit_bf16_sol15": h100_bf16_sol15,
            "b_crit_bf16_70b": h100_bf16_70b,
            "ridge_fp8_int8": h100_int8_ridge,
            "b_crit_fp8_int8": h100_int8_bcrit,
            "b_crit_w8a16": h100_w8a16_bcrit,
        },
    }


def benchmark_m3_gemm_roofline() -> dict:
    """Measure real fp32 GEMM roofline on Apple M3 Max arm64 via NumPy Accelerate BLAS."""
    rng = np.random.default_rng(SEED)
    D, F = 4096, 4096
    Y = rng.standard_normal((D, F), dtype=np.float32)
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    trials = 15

    # Warm up BLAS threads and AMX unit.
    x_warm = rng.standard_normal((256, D), dtype=np.float32)
    for _ in range(5):
        _ = x_warm @ Y

    rows = []
    for B in batch_sizes:
        X = rng.standard_normal((B, D), dtype=np.float32)
        # Repeat small-B matmuls inside one timing bracket so clock quantization is negligible.
        reps = 8 if B <= 32 else (4 if B <= 128 else 1)
        _ = X @ Y  # Per-shape warmup
        times_s = []
        for _ in range(trials):
            t0 = time.perf_counter()
            for _ in range(reps):
                out = X @ Y
            t1 = time.perf_counter()
            # Keep out live against dead-code elimination.
            assert out.shape == (B, F)
            times_s.append((t1 - t0) / reps)

        arr = np.array(times_s, dtype=np.float64)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        flops = 2.0 * B * D * F
        nbytes = 4.0 * (B * D + D * F + B * F)  # fp32 = 4 bytes/element
        ai = flops / nbytes
        gflops_med = (flops / med) / 1e9
        gflops_lo = (flops / q75) / 1e9  # Slower time -> lower throughput
        gflops_hi = (flops / q25) / 1e9  # Faster time -> higher throughput
        eff_bw_gbs = (nbytes / med) / 1e9
        rows.append({
            "B": B,
            "intensity": float(ai),
            "median_ms": float(med * 1e3),
            "q25_ms": float(q25 * 1e3),
            "q75_ms": float(q75 * 1e3),
            "gflops_med": float(gflops_med),
            "gflops_lo": float(gflops_lo),
            "gflops_hi": float(gflops_hi),
            "eff_bw_gbs": float(eff_bw_gbs),
        })

    # Verify roofline qualitative shape: throughput at large B greatly exceeds B=1.
    speedup = rows[-1]["gflops_med"] / rows[0]["gflops_med"]
    assert speedup > 10.0, f"Expected >10x GEMM throughput ramp from B=1 to B=2048, got {speedup:.1f}x"
    peak_measured_gflops = max(r["gflops_med"] for r in rows)
    low_b_bw_gbs = float(np.median([r["eff_bw_gbs"] for r in rows[:4]]))
    band_8_32_bw_gbs = float(np.median([r["eff_bw_gbs"] for r in rows if 8 <= r["B"] <= 32]))
    empirical_ridge = peak_measured_gflops / band_8_32_bw_gbs

    return {
        "host": f"Apple Silicon ({platform.machine()}, Python {sys.version.split()[0]}, NumPy {np.__version__})",
        "dtype": "float32",
        "D": D,
        "F": F,
        "trials": trials,
        "peak_measured_gflops": float(peak_measured_gflops),
        "low_b_eff_bw_gbs": low_b_bw_gbs,
        "band_8_32_eff_bw_gbs": band_8_32_bw_gbs,
        "empirical_ridge_flops_per_byte": float(empirical_ridge),
        "speedup_b1_to_b2048": float(speedup),
        "rows": rows,
    }


def main() -> None:
    print(f"=== Chapter 1 verification (seed={SEED}) ===")
    print(f"Runtime: Python {sys.version.split()[0]} ({platform.machine()}), NumPy {np.__version__}")

    sec1 = check_hardware_and_bounds()
    sec2 = check_matmul_and_network()
    ex = check_exercises()
    m3 = benchmark_m3_gemm_roofline()

    payload = {
        "seed": SEED,
        "hardware": sec1["hardware"],
        "one_tflop_ms": sec1["one_tflop_ms"],
        "overlap_peak_ratio": sec1["overlap_peak_ratio"],
        "dot_product": sec1["dot_product"],
        "bf16_shapes": sec2["bf16_shapes"],
        "ici_2chip": sec2["ici_2chip"],
        "fig2_check": sec2["fig2_check"],
        "exercises": ex,
        "m3_gemm": m3,
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    keep_saved(payload, __file__, "m3_gemm")
    (DATA_DIR / "ch01-checks.json").write_text(json.dumps(payload, indent=2) + "\n")
    js_header = (
        "/* Generated by checks/ch01_checks.py (seed 20261220). Do not edit by hand. */\n"
        "window.CH01 = "
    )
    (ASSETS_DIR / "ch01-data.js").write_text(js_header + json.dumps(payload, indent=2) + ";\n")

    # Print structured human-readable log for data/ch01-checks-2026-12-20.txt.
    print("\n--- Hardware bf16 / int8 / ICI ridge points (SI decimal) ---")
    for key, h in sec1["hardware"].items():
        print(
            f"  {h['label']:18s}: C_bf16={h['bf16_flops']:.2e}, W_HBM={h['hbm_bw']:.2e}, "
            f"I_bf16={h['ridge_bf16']:6.2f}, I_int8={h['ridge_int8']:6.2f}, "
            f"I_ICI_1way={h['ridge_ici_1way']:7.2f}"
        )

    print("\n--- Book p. 7 1e12 FLOPs timings & overlap sandwich ---")
    print(
        f"  H100 (9.89e14): {sec1['one_tflop_ms']['h100']:.4f} ms | "
        f"TPU v6e p.7 (9.1e14): {sec1['one_tflop_ms']['v6e_p7']:.4f} ms | "
        f"TPU v6e table (9.20e14): {sec1['one_tflop_ms']['v6e_table']:.4f} ms"
    )
    print(f"  Max (T_math + T_comms) / max(T_math, T_comms) across r in [0.01, 100]: {sec1['overlap_peak_ratio']:.6f}")

    print("\n--- Book p. 8 dot product intensity & TPU v5p VPU ridge ---")
    for r in sec1["dot_product"]["rows"]:
        print(f"  N={r['N']:6d}: FLOPs={r['flops']:7d}, Bytes={r['bytes']:7d}, I={r['intensity']:.6f} FLOPs/B")
    print(f"  TPU v5p VPU ridge (7e12 / 2.8e12): {sec1['dot_product']['v5p_vpu_ridge']:.2f} FLOPs/B")

    print("\n--- Section 1.1.2 bf16 matmul exact B_crit on TPU v5e (table 8.1e11 vs p.10 8.2e11) ---")
    for s in sec2["bf16_shapes"]:
        bt = f"{s['b_crit_table']:.2f}" if s["b_crit_table"] is not None else "inf (impossible)"
        bp = f"{s['b_crit_p10']:.2f}" if s["b_crit_p10"] is not None else "inf (impossible)"
        print(f"  {s['label']:30s}: I_max={s['i_max']:8.2f}, B_crit(table)={bt:>16s}, B_crit(p.10)={bp:>16s}")

    print("\n--- Section 1.1.3 2-chip ICI contracting split (TPU v5e, 4.5e10 B/s) ---")
    ici = sec2["ici_2chip"]
    print(f"  ICI ridge = {ici['ici_ridge']:.2f} FLOPs/B, exact D_crit = {ici['d_crit_exact']:.2f} (int D >= {ici['d_crit_int']})")
    for pt in ici["points"]:
        print(
            f"  D={pt['D']:5d}: I_net={pt['net_intensity']:7.1f}, util={pt['utilization']*100:5.1f}%, "
            f"bound={'compute' if pt['compute_bound'] else 'ICI    '}, partial_add_frac=1/(2D)={pt['add_frac_true']:.6f}"
        )

    print("\n--- Exercises 1.1 through 1.5 verification ---")
    print(
        f"  Ex 1.1 (int8 TPU v5e): ridge={ex['ex11']['ridge']:.2f}, "
        f"B_crit_asymp={ex['ex11']['b_crit_asymp']:.2f}, B_crit(8192,28672)={ex['ex11']['b_crit_70b']:.2f}"
    )
    print(
        f"  Ex 1.2 (W8A16 TPU v5e): B_crit_table={ex['ex12']['b_crit_table']:.2f}, "
        f"B_crit_p8={ex['ex12']['b_crit_p8']:.2f}, B_crit(8192,28672)={ex['ex12']['b_crit_70b']:.2f}"
    )
    print("  Ex 1.3 (W8A16 TPU v5e curves):")
    for c in ex["ex13"]["curves"]:
        bc = f"{c['b_crit']:.2f}" if c["b_crit"] is not None else "inf (never compute-bound)"
        print(
            f"    {c['label']:16s}: I_max={c['i_max']:7.2f}, ceiling={c['ceiling_tflops']:6.2f} TFLOPs/s, B_crit={bc}"
        )
    print(
        f"  Ex 1.4 (per-example int8): asymptotic I={ex['ex14']['limit']:.1f} OPs/B, "
        f"max TPU v5e int8 util={ex['ex14']['max_util_v5e_int8']*100:.3f}%"
    )
    for c in ex["ex14"]["cases"]:
        print(f"    D={c['D']:5d}, F={c['F']:5d}: I={c['intensity']:.5f} OPs/B, util={c['v5e_int8_util']*100:.3f}%")
    print(
        f"  Ex 1.5 (H100 SXM5): bf16 B_crit(9.89e14)={ex['ex15']['b_crit_bf16_exact']:.2f}, "
        f"Sol1.5(1e15)={ex['ex15']['b_crit_bf16_sol15']:.2f}, "
        f"bf16(8192,28672)={ex['ex15']['b_crit_bf16_70b']:.2f}, "
        f"fp8/int8 B_crit={ex['ex15']['b_crit_fp8_int8']:.2f}, W8A16 B_crit={ex['ex15']['b_crit_w8a16']:.2f}"
    )

    print("\n--- Since the book: bf16 HBM ridges of later chips (published per-chip figures) ---")
    tpu7x = 2307e12 / 7380e9  # docs.cloud.google.com/tpu/docs/tpu7x, read 2026-12-22
    b200 = 2.25e15 / 8.0e12  # secondary spec tables, not an NVIDIA per-GPU datasheet
    v6e = sec1["hardware"]["tpu_v6e"]["ridge_bf16"]
    assert tpu7x < v6e and b200 < ex["ex15"]["b_crit_bf16_exact"]
    print(f"  TPU7x (Ironwood): {tpu7x:.1f} FLOPs/B vs v6e {v6e:.1f} | B200: {b200:.1f} vs H100 {ex['ex15']['b_crit_bf16_exact']:.1f}")

    print(f"\n--- Local Apple M3 Max fp32 GEMM roofline ({m3['D']}x{m3['F']}, {m3['trials']} trials) ---")
    print(
        f"  Peak measured={m3['peak_measured_gflops']:.1f} GFLOPs/s, "
        f"B=8..32 effective BW={m3['band_8_32_eff_bw_gbs']:.1f} GB/s (B=1..8 med={m3['low_b_eff_bw_gbs']:.1f} GB/s), "
        f"empirical ridge={m3['empirical_ridge_flops_per_byte']:.2f} FLOPs/B, "
        f"B=1->2048 speedup={m3['speedup_b1_to_b2048']:.1f}x"
    )
    for r in m3["rows"]:
        print(
            f"  B={r['B']:4d}: I={r['intensity']:6.2f} FLOPs/B, "
            f"med={r['median_ms']:6.3f} ms (IQR {r['q25_ms']:.3f}-{r['q75_ms']:.3f}), "
            f"{r['gflops_med']:6.1f} GFLOPs/s"
        )

    print("\nALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
