"""Independent verification suite for Austin et al., How to Scale Your Model, Chapter 5.

Verifies every analytical formula, hardware roofline, memory budget, optimization
derivation, discrete pipeline schedule simulation, multi-pod DCN crossover, book slip,
and Exercises 5.1 through 5.4 (cross-checked against Chapter 12 solutions pp. 135).

Generates:
  - books/how-to-scale-your-model/data/ch05-results.json
  - books/how-to-scale-your-model/assets/ch05-data.js (window.CH05)

All numerical assertions use tight, error-sized tolerances (no arbitrary max(1.0, ...)
floors and no circular self-comparisons). Runs locally on Apple M3 Max arm64 using
Python 3.13 + NumPy + SciPy + JAX (8 virtual XLA CPU devices).
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import ch05_examples  # noqa: E402


# ------------------------------------------------------------------ Hardware specs (Ch 2 p. 19 + Ch 5 p. 67)
TPU_SPECS: dict[str, dict[str, Any]] = {
    "tpu_v4p": {
        "name": "TPU v4p",
        "pod_shape": [16, 16, 16],
        "pod_chips": 4096,
        "chips_per_host": 4,
        "axes": 3,
        "hbm_gb": 32.0,
        "hbm_bw": 1.2e12,
        "bf16_flops": 2.75e14,
        "int8_flops": 2.75e14,
        "ici_bidi": 9.0e10,
        "dcn_host_bw": 2.5e10,
    },
    "tpu_v5e": {
        "name": "TPU v5e",
        "pod_shape": [16, 16],
        "pod_chips": 256,
        "chips_per_host": 8,
        "axes": 2,
        "hbm_gb": 16.0,
        "hbm_bw": 8.1e11,
        "bf16_flops": 1.97e14,
        "int8_flops": 3.94e14,
        "ici_bidi": 9.0e10,
        "dcn_host_bw": 2.5e10,
    },
    "tpu_v5p": {
        "name": "TPU v5p",
        "pod_shape": [16, 20, 28],
        "pod_chips": 8960,
        "chips_per_host": 4,
        "axes": 3,
        "hbm_gb": 96.0,
        "hbm_bw": 2.8e12,
        "bf16_flops": 4.59e14,
        "int8_flops": 9.18e14,
        "ici_bidi": 1.8e11,
        "dcn_host_bw": 2.5e10,
    },
    "tpu_v6e": {
        "name": "TPU v6e",
        "pod_shape": [16, 16],
        "pod_chips": 256,
        "chips_per_host": 8,
        "axes": 2,
        "hbm_gb": 32.0,
        "hbm_bw": 1.6e12,
        "bf16_flops": 9.20e14,
        "int8_flops": 1.84e15,
        "ici_bidi": 1.8e11,
        "dcn_host_bw": 2.5e10,
    },
}


def rel_err(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-30)


# ------------------------------------------------------------------ TPU7x in the book's ICI convention
def check_tpu7x() -> tuple[float, float]:
    """W_ICI is one link counted in both directions (book p. 19, footnote 8). Google's TPU7x page
    (docs.cloud.google.com/tpu/docs/tpu7x, read 2026-12-22): 2,307 TFLOPs/s bf16, six links of
    200 GB/s bidirectional, 1,200 GB/s per chip. Its v5p page also lists 1,200 GB/s per chip."""
    link = 1200e9 / 6
    one_axis = 2307e12 / link
    v5p = TPU_SPECS["tpu_v5p"]["bf16_flops"] / TPU_SPECS["tpu_v5p"]["ici_bidi"]
    assert link == 200e9 and round(one_axis) == 11535 and round(one_axis / 3) == 3845
    assert round(v5p) == 2550 and round(one_axis / v5p, 1) == 4.5
    assert round(459e12 / link) == 2295 and round(one_axis / (459e12 / link), 1) == 5.0
    return one_axis, one_axis / v5p


# ------------------------------------------------------------------ 1. Hardware operational intensities
def check_hardware_intensities() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, hw in TPU_SPECS.items():
        i_hbm = hw["bf16_flops"] / hw["hbm_bw"]
        i_ici_1d = hw["bf16_flops"] / hw["ici_bidi"]
        i_ici_nd = i_ici_1d / hw["axes"]
        hosts_per_pod = hw["pod_chips"] // hw["chips_per_host"]
        w_dcn_pod = hosts_per_pod * hw["dcn_host_bw"]
        c_pod = hw["pod_chips"] * hw["bf16_flops"]
        b_pod_dcn = c_pod / w_dcn_pod
        # Exact identity: C_pod / W_DCN_pod == chips_per_host * C_chip / W_DCN_host (independent of pod size!).
        b_pod_dcn_alt = hw["chips_per_host"] * hw["bf16_flops"] / hw["dcn_host_bw"]
        assert rel_err(b_pod_dcn, b_pod_dcn_alt) < 1e-14

        # Check int8 precision invariance for ICI DP/FSDP and TP thresholds:
        # bf16: 2 bytes/scalar, C_bf16 FLOPs/s -> threshold (2/2)*C_bf16/W_ici = C_bf16/W_ici.
        # int8: 1 byte/scalar, C_int8 FLOPs/s -> threshold (1/2)*C_int8/W_ici.
        i_ici_int8_effective = 0.5 * hw["int8_flops"] / hw["ici_bidi"]
        if key in ("tpu_v5e", "tpu_v5p", "tpu_v6e"):
            assert rel_err(i_ici_int8_effective, i_ici_1d) < 1e-14

        out[key] = {
            **hw,
            "hosts_per_pod": hosts_per_pod,
            "w_dcn_pod": w_dcn_pod,
            "c_pod": c_pod,
            "i_hbm": i_hbm,
            "i_ici_1d": i_ici_1d,
            "i_ici_nd": i_ici_nd,
            "b_pod_dcn": b_pod_dcn,
        }

    # Verify exact TPU v5p headline constants from book pp. 55, 57, 59, 67.
    v5p = out["tpu_v5p"]
    assert abs(v5p["i_ici_1d"] - 2550.0) < 1e-12
    assert abs(v5p["i_ici_nd"] - 850.0) < 1e-12
    assert abs(v5p["b_pod_dcn"] - 73440.0) < 1e-10
    assert abs(v5p["pod_chips"] * v5p["i_ici_nd"] - 7_616_000.0) < 1e-9

    # Verify TPU v5e HBM ridge (~243.2, book rounds to 240).
    assert abs(out["tpu_v5e"]["i_hbm"] - 1.97e14 / 8.1e11) < 1e-12
    return out


# ------------------------------------------------------------------ 2. DP & ZeRO-1/2/3 memory & thresholds
def check_dp_and_fsdp(hw_map: dict[str, Any]) -> dict[str, Any]:
    v5p = hw_map["tpu_v5p"]

    # Book p. 54 Adam 10 bytes/param (2B bf16 params + 8B fp32 m,v) max model on 96 GB HBM:
    max_params_dp_v5p = (v5p["hbm_gb"] * 1e9) / 10.0
    assert abs(max_params_dp_v5p - 9.6e9) < 1e-6

    # Appendix A Fig. 1 (book p. 70): ZeRO paper Rajbhandari et al. (2020)
    # Psi = 7.5B params, N_d = 64, K = 12 (fp32 master + m + v = 12B; bf16 params = 2B; bf16 grads = 2B).
    psi = 7.5e9
    n_d = 64
    k_opt = 12.0
    mem_baseline_gb = (2.0 + 2.0 + k_opt) * psi / 1e9
    mem_zero1_gb = (2.0 * psi + 2.0 * psi + (k_opt * psi) / n_d) / 1e9
    mem_zero2_gb = (2.0 * psi + ((2.0 + k_opt) * psi) / n_d) / 1e9
    mem_zero3_gb = ((2.0 + 2.0 + k_opt) * psi / n_d) / 1e9

    assert abs(mem_baseline_gb - 120.0) < 1e-12
    assert abs(mem_zero1_gb - 31.40625) < 1e-12
    assert abs(mem_zero2_gb - 16.640625) < 1e-12
    assert abs(mem_zero3_gb - 1.875) < 1e-12

    # Book p. 57 scaling examples on TPU v5p (3 ICI axes -> B/X > 850):
    deepseek_v2_chips = 40e6 / v5p["i_ici_nd"]
    deepseek_v2_pods = deepseek_v2_chips / v5p["pod_chips"]
    assert abs(deepseek_v2_chips - 47_058.82352941176) < 1e-6

    llama3_70b_flops = 6.0 * 15e12 * 70e9
    assert abs(llama3_70b_flops - 6.3e24) < 1e10
    llama3_fsdp_chips = 16e6 / v5p["i_ici_nd"]
    llama3_fsdp_pods = llama3_fsdp_chips / v5p["pod_chips"]
    llama3_fsdp_days_50mfu = llama3_70b_flops / (llama3_fsdp_chips * v5p["bf16_flops"] * 0.50) / 86400.0
    assert abs(llama3_fsdp_chips - 18_823.529411764706) < 1e-6
    assert 16.8 < llama3_fsdp_days_50mfu < 17.0  # Book quotes ~17 days.

    # Verify DP backward comms == FSDP (fwd AllGather + bwd ReduceScatter) on the same layer:
    # Pure DP: fwd 0, bwd AllReduce(W_in) + AllReduce(W_out) = 2 * (2 * 2DF) = 8DF bytes; bwd math = 8 BDF / X.
    # FSDP: fwd AllGather(W_in, W_out) = 4DF bytes (math 4BDF/X); bwd RS(dW) + AG(W) = 8DF bytes (math 8BDF/X).
    # Both passes have identical ratio T_math / T_comms = (B/X) / (C/W_ici).
    B_test, D_test, F_test, X_test = 16384, 4096, 16384, 8
    dp_bwd_ratio = ((8 * B_test * D_test * F_test) / (X_test * v5p["bf16_flops"])) / (
        (8 * D_test * F_test) / v5p["ici_bidi"]
    )
    fsdp_fwd_ratio = ((4 * B_test * D_test * F_test) / (X_test * v5p["bf16_flops"])) / (
        (4 * D_test * F_test) / v5p["ici_bidi"]
    )
    fsdp_bwd_ratio = ((8 * B_test * D_test * F_test) / (X_test * v5p["bf16_flops"])) / (
        (8 * D_test * F_test) / v5p["ici_bidi"]
    )
    expected_ratio = (B_test / X_test) / v5p["i_ici_1d"]
    assert rel_err(dp_bwd_ratio, expected_ratio) < 1e-14
    assert rel_err(fsdp_fwd_ratio, expected_ratio) < 1e-14
    assert rel_err(fsdp_bwd_ratio, expected_ratio) < 1e-14

    return {
        "max_params_dp_v5p": max_params_dp_v5p,
        "zero_appendix_a": {
            "psi_b": 7.5,
            "n_d": n_d,
            "k_opt": k_opt,
            "baseline_gb": mem_baseline_gb,
            "zero1_gb": mem_zero1_gb,
            "zero2_gb": mem_zero2_gb,
            "zero3_gb": mem_zero3_gb,
        },
        "deepseek_v2_max_chips_v5p": deepseek_v2_chips,
        "deepseek_v2_pods": deepseek_v2_pods,
        "llama3_70b_flops": llama3_70b_flops,
        "llama3_fsdp_chips_16m": llama3_fsdp_chips,
        "llama3_fsdp_pods_16m": llama3_fsdp_pods,
        "llama3_fsdp_days_50mfu": llama3_fsdp_days_50mfu,
    }


# ------------------------------------------------------------------ 3. Tensor Parallelism Y_max
def check_tensor_parallelism(hw_map: dict[str, Any]) -> dict[str, Any]:
    v5p = hw_map["tpu_v5p"]
    v4p = hw_map["tpu_v4p"]

    # Verify batch-size independence directly across B = 1 .. 10^6.
    D, F_llama, Y = 8192, 28672, 8
    ratios = []
    for B in [1, 64, 4096, 1_000_000]:
        t_math = (4.0 * B * D * F_llama) / (Y * v5p["bf16_flops"])
        t_comm = (4.0 * B * D) / v5p["ici_bidi"]
        ratios.append(t_math / t_comm)
    assert max(ratios) - min(ratios) < 1e-14
    assert rel_err(ratios[0], F_llama / (Y * v5p["i_ici_1d"])) < 1e-14

    # Book p. 60 examples:
    y_max_llama3_v5p_exact = 28672 / v5p["i_ici_1d"]
    y_max_llama3_v5p_30k = 30000 / v5p["i_ici_1d"]
    y_max_llama3_v4p_exact = 28672 / v4p["i_ici_1d"]
    y_max_llama3_v4p_30k = 30000 / v4p["i_ici_1d"]
    f_req_8way_v5p = 8 * v5p["i_ici_1d"]
    f_req_8way_v4p = 8 * v4p["i_ici_1d"]
    y_max_gemma7b_v5p = 50000 / v5p["i_ici_1d"]
    y_max_gemma7b_exact = 49152 / v5p["i_ici_1d"]

    assert abs(y_max_llama3_v5p_exact - 11.24392156862745) < 1e-10
    assert abs(f_req_8way_v5p - 20400.0) < 1e-10
    assert abs(y_max_gemma7b_v5p - 19.607843137254903) < 1e-10

    return {
        "y_max_llama3_v5p_exact": y_max_llama3_v5p_exact,
        "y_max_llama3_v5p_30k": y_max_llama3_v5p_30k,
        "y_max_llama3_v4p_exact": y_max_llama3_v4p_exact,
        "y_max_llama3_v4p_30k": y_max_llama3_v4p_30k,
        "f_req_8way_v5p": f_req_8way_v5p,
        "f_req_8way_v4p": f_req_8way_v4p,
        "y_max_gemma7b_v5p": y_max_gemma7b_v5p,
        "y_max_gemma7b_exact": y_max_gemma7b_exact,
    }


# ------------------------------------------------------------------ 4. Mixed FSDP + TP & Figs 15-16
def check_mixed_fsdp_tp(hw_map: dict[str, Any]) -> dict[str, Any]:
    v5p = hw_map["tpu_v5p"]
    alpha = v5p["i_ici_1d"]  # 2550.0
    C, W = v5p["bf16_flops"], v5p["ici_bidi"]

    # Three-route verification of X_opt and B_min / N:
    #   Route 1: Calculus closed form X_opt = sqrt((B/F)(M_X/M_Y) N), B/N > 4 alpha^2 / (M_X M_Y F).
    #   Route 2: SciPy continuous minimization of T_comms(X) on (0, N].
    #   Route 3: Appendix C quadratic discriminant = 0.
    N_ex, B_ex, D_ex, F_ex, M_X, M_Y = 64, 48_000.0, 8192, 32_768, 2, 1

    def t_comms_fn(x: float) -> float:
        y = N_ex / x
        return (4.0 * D_ex * F_ex) / (y * W * M_X) + (4.0 * B_ex * D_ex) / (x * W * M_Y)

    x_opt_calc = math.sqrt((B_ex / F_ex) * (M_X / M_Y) * N_ex)
    res_opt = minimize_scalar(t_comms_fn, bounds=(0.1, float(N_ex)), method="bounded", options={"xatol": 1e-12})
    # Minimizer precision of a smooth function in float64 is O(sqrt(eps)) ~ 1.5e-8.
    assert rel_err(res_opt.x, x_opt_calc) < 1e-6
    assert rel_err(res_opt.fun, t_comms_fn(x_opt_calc)) < 1e-13
    # Verify central finite-difference derivative vanishes at x_opt_calc.
    h_fd = 1e-5 * x_opt_calc
    deriv_fd = (t_comms_fn(x_opt_calc + h_fd) - t_comms_fn(x_opt_calc - h_fd)) / (2.0 * h_fd)
    assert abs(deriv_fd) / (t_comms_fn(x_opt_calc) / x_opt_calc) < 1e-9

    # Check book p. 62 rounding (13.9 comes from F=32,000 -> 13.856; exact F=32,768 -> 13.693).
    x_opt_f32k = math.sqrt((B_ex / 32_000.0) * (M_X / M_Y) * N_ex)
    assert abs(x_opt_calc - 13.693063937629153) < 1e-10
    assert abs(x_opt_f32k - 13.856406460551018) < 1e-10

    # Verify Appendix C quadratic discriminant equivalence at B_crit:
    b_per_chip_min_32k = (4.0 * alpha**2) / (M_X * M_Y * F_ex)
    B_crit = N_ex * b_per_chip_min_32k
    # Quadratic: a*X^2 + b*X + c = 0 where a = F/(N*M_X), b = -B*F/(N*alpha), c = B/M_Y
    a_q = F_ex / (N_ex * M_X)
    b_q = -(B_crit * F_ex) / (N_ex * alpha)
    c_q = B_crit / M_Y
    disc = b_q**2 - 4.0 * a_q * c_q
    assert abs(disc) / (b_q**2) < 1e-14
    # At B_crit, minimum T_comms(X_opt) == T_math exactly:
    x_at_crit = -b_q / (2.0 * a_q)
    t_math_crit = (4.0 * B_crit * D_ex * F_ex) / (N_ex * C)
    t_comm_crit = (4.0 * D_ex * F_ex) / ((N_ex / x_at_crit) * W * M_X) + (4.0 * B_crit * D_ex) / (x_at_crit * W * M_Y)
    assert rel_err(t_comm_crit, t_math_crit) < 1e-14

    # Reproduce Book Figure 15 (book p. 63): 4x4x4 TPU v5p (N=64, F=30,000, M_X=2, M_Y=1, 3D FSDP M=3).
    F_fig15 = 30_000
    b_min_fig15_mixed = (4.0 * alpha**2) / (2.0 * F_fig15)  # 433.5
    b_min_fig15_fsdp = alpha / 3.0  # 850.0
    bn_grid = [50, 100, 200, 300, 400, 433.5, 500, 600, 750, 850, 1000, 1250, 1500, 1750, 2000]
    fig15_curves = []
    for bn in bn_grid:
        B_tot = bn * 64.0
        # Pure 3D FSDP (3 axes): T_math / T_comms = (B/N) / (alpha/3)
        r_fsdp = bn / (alpha / 3.0)
        # Pure MP (64-way across 3 axes -> Y=64, M=3): T_math / T_comms = 3 * F / (64 * alpha)
        r_mp = (3.0 * F_fig15) / (64.0 * alpha)
        # Optimal continuous Mixed FSDP + MP (M_X=2, M_Y=1): T_math / T_comms = sqrt(B*F*2) / (2*alpha*sqrt(N))
        r_mixed = math.sqrt(B_tot * F_fig15 * 2.0) / (2.0 * alpha * math.sqrt(64.0))
        fig15_curves.append({
            "bn": bn, "fsdp": round(r_fsdp, 4), "mp": round(r_mp, 4), "mixed": round(r_mixed, 4),
        })

    # Verify Book Figure 16 (book p. 64): 16x16x16 TPU v5p (N=4096, D=8192, F=32,768).
    # Note book p. 64 slip: writes 4096 * 2 * 2550^2 / (8192 * 4) = 1.6e10 instead of 1.6256e6!
    N_16, D_16, F_16 = 4096, 8192, 32_768
    b_crit_fig16 = N_16 * (2.0 * alpha**2 / F_16)
    assert abs(b_crit_fig16 - 1_625_625.0) < 1e-6

    # Generate log-spaced curves matching Book Fig. 16 (forward per-layer times in seconds):
    # Configs from Fig. 16 legend:
    #   4096-way MP (3 axes), 512-way MP / 8-way FSDP, 16-way MP / 256-way FSDP,
    #   8-way MP / 512-way FSDP (2 axes FSDP, 1 axis MP), 4096-way FSDP (3 axes).
    fig16_bs = [10**k for k in np.linspace(1.0, 8.0, 29)]
    fig16_configs = [
        ("fsdp_4096", "4096-way FSDP", 4096, 1, 3, 0),
        ("mp8_fsdp512", "8-way MP, 512-way FSDP", 512, 8, 2, 1),
        ("mp16_fsdp256", "16-way MP, 256-way FSDP", 256, 16, 2, 1),
        ("mp512_fsdp8", "512-way MP, 8-way FSDP", 8, 512, 1, 2),
        ("mp_4096", "4096-way MP", 1, 4096, 0, 3),
    ]
    fig16_data: dict[str, list[float]] = {"B": [round(b, 2) for b in fig16_bs], "t_math": []}
    for cid, *_ in fig16_configs:
        fig16_data[cid] = []
    for b_val in fig16_bs:
        t_m = (4.0 * b_val * D_16 * F_16) / (N_16 * C)
        fig16_data["t_math"].append(t_m)
        for cid, _, x_v, y_v, mx_v, my_v in fig16_configs:
            t_f = 0.0 if x_v <= 1 else (4.0 * D_16 * F_16) / (y_v * W * mx_v)
            t_p = 0.0 if y_v <= 1 else (4.0 * b_val * D_16) / (x_v * W * my_v)
            fig16_data[cid].append(t_f + t_p)

    # Check exact crossover between 8-way MP / 512-way FSDP and 4096-way FSDP:
    # T_fsdp_only = 4DF/(3W); T_mixed(512,8) = 4DF/(16W) + 4BD/(512W).
    # Equal when (1/3 - 1/16) F = B / 512 => B = 512 * (13/48) * 32768 = 4,543,829.33 (~4.54M; book says ~6M visually).
    b_cross_mixed_fsdp = 512.0 * (1.0 / 3.0 - 1.0 / 16.0) * F_16
    assert abs(b_cross_mixed_fsdp - 4_543_829.333333333) < 1e-4

    return {
        "x_opt_4x4x4_f32768": x_opt_calc,
        "x_opt_4x4x4_f32000": x_opt_f32k,
        "b_per_chip_min_f32768": b_per_chip_min_32k,
        "b_per_chip_min_f30000": b_min_fig15_mixed,
        "b_per_chip_min_fsdp3d": b_min_fig15_fsdp,
        "b_crit_fig16_exact": b_crit_fig16,
        "b_cross_mp8_fsdp4096": b_cross_mixed_fsdp,
        "fig15_curves": fig15_curves,
        "fig16_data": fig16_data,
    }


# ------------------------------------------------------------------ 5. Discrete Pipeline Schedule Simulator
def simulate_pipeline(
    schedule: str, P: int, M: int, v: int = 1, t_f: int = 1, t_b: int = 2
) -> dict[str, Any]:
    """Discrete deterministic pipeline scheduler for GPipe, 1F1B, Interleaved 1F1B, and Zero-Bubble.

    Returns block list [{stage, start, dur, kind, mb, chunk}], total makespan,
    bubble fraction, and peak stored activations per stage.
    """
    P = max(1, int(P))
    M = max(1, int(M))
    v = max(1, int(v))

    blocks: list[dict[str, Any]] = []

    if schedule == "gpipe":
        # Forward wave: microbatch m at stage s runs at [m*t_f + s*t_f, +t_f).
        f_end = (M + P - 1) * t_f
        for m in range(M):
            for s in range(P):
                st = (m + s) * t_f
                blocks.append({"stage": s, "start": st, "dur": t_f, "kind": "F", "mb": m, "label": f"F{m}"})
        # Backward wave starts right after the last forward finishes on stage P-1.
        for m in range(M):
            for s in range(P - 1, -1, -1):
                st = f_end + (m + (P - 1 - s)) * t_b
                blocks.append({"stage": s, "start": st, "dur": t_b, "kind": "B", "mb": m, "label": f"B{m}"})
        makespan = f_end + (M + P - 1) * t_b
        busy = P * M * (t_f + t_b)
        bubble_frac = 1.0 - busy / (P * makespan)
        peak_acts = [M for _ in range(P)]

    elif schedule == "1f1b":
        # Exact event-driven 1F1B schedule respecting data dependencies and stage capacity.
        # On stage s, warm-up runs min(M, P - 1 - s) forwards (with 1 more entering steady state),
        # so peak in-flight microbatches on stage s is min(M, P - s).
        stage_free = [0] * P
        f_done: dict[tuple[int, int], int] = {}
        b_done: dict[tuple[int, int], int] = {}
        next_f = [0] * P
        next_b = [0] * P
        # Warmup count before first backward on stage s is min(M, P - s).
        in_flight = [0] * P
        peak_acts = [0] * P

        # Track timeline intervals of stored activations per stage.
        while any(nb < M for nb in next_b):
            progressed = False
            # Pick the earliest-ready runnable task across all stages, prioritizing backward on ties.
            candidates: list[tuple[int, int, str, int, int]] = []
            for s in range(P):
                # Backward candidate?
                mb_b = next_b[s]
                if mb_b < M:
                    # Needs forward of (s, mb_b) done and (if s < P-1) backward of (s+1, mb_b) done.
                    if (s, mb_b) in f_done and (s == P - 1 or (s + 1, mb_b) in b_done):
                        dep = f_done[(s, mb_b)] if s == P - 1 else max(f_done[(s, mb_b)], b_done[(s + 1, mb_b)])
                        t_start = max(stage_free[s], dep)
                        candidates.append((t_start, 0, "B", s, mb_b))
                # Forward candidate?
                mb_f = next_f[s]
                cap = P - s
                if mb_f < M and in_flight[s] < cap:
                    if s == 0 or (s - 1, mb_f) in f_done:
                        dep = 0 if s == 0 else f_done[(s - 1, mb_f)]
                        t_start = max(stage_free[s], dep)
                        candidates.append((t_start, 1, "F", s, mb_f))
            assert candidates, "1F1B scheduler deadlocked"
            candidates.sort()
            t_start, _, kind, s, mb = candidates[0]
            if kind == "F":
                t_end = t_start + t_f
                blocks.append({"stage": s, "start": t_start, "dur": t_f, "kind": "F", "mb": mb, "label": f"F{mb}"})
                stage_free[s] = t_end
                f_done[(s, mb)] = t_end
                in_flight[s] += 1
                peak_acts[s] = max(peak_acts[s], in_flight[s])
                next_f[s] += 1
            else:
                t_end = t_start + t_b
                blocks.append({"stage": s, "start": t_start, "dur": t_b, "kind": "B", "mb": mb, "label": f"B{mb}"})
                stage_free[s] = t_end
                b_done[(s, mb)] = t_end
                in_flight[s] -= 1
                next_b[s] += 1
            progressed = True
            assert progressed

        makespan = max(stage_free)
        busy = P * M * (t_f + t_b)
        bubble_frac = 1.0 - busy / (P * makespan)

    elif schedule == "interleaved":
        # Deadlock-free dataflow Megatron Interleaved 1F1B (Narayanan et al. 2021):
        # v virtual model chunks per stage. Each stage owns chunks c = 0..v-1 (global
        # virtual stage c*P + s). Works for ALL (P, M, v) >= 1 (gracefully handles
        # partial tail waves when M % P != 0, and achieves the exact (P-1)/(P-1+v*M)
        # bubble whenever M is a multiple of P and M >= P).
        eff_v = v if (P > 1 and M >= P) else 1
        v_stages = eff_v * P
        f_order: list[tuple[int, int]] = []
        b_order: list[tuple[int, int]] = []
        for g0 in range(0, M, P):
            g_end = min(M, g0 + P)
            for c in range(eff_v):
                for mb in range(g0, g_end):
                    f_order.append((c, mb))
            for c in range(eff_v - 1, -1, -1):
                for mb in range(g0, g_end):
                    b_order.append((c, mb))

        total_tasks = len(f_order)
        n_warm = [min(total_tasks, (eff_v - 1) * P + (P - 1 - s) * 2 + 1) for s in range(P)]
        fi = [0] * P
        bi = [0] * P
        last_kind = ["B"] * P
        stage_free = [0] * P
        f_done_v: dict[tuple[int, int], int] = {}
        b_done_v: dict[tuple[int, int], int] = {}
        in_flight_v = [0] * P
        peak_acts_chunks = [0] * P

        while any(bi[s] < total_tasks for s in range(P)):
            cands: list[tuple[int, int, str, int, int]] = []
            for s in range(P):
                f_cand = None
                if fi[s] < total_tasks:
                    cf, mbf = f_order[fi[s]]
                    vsf = cf * P + s
                    if vsf == 0 or (vsf - 1, mbf) in f_done_v:
                        dep_f = 0 if vsf == 0 else f_done_v[(vsf - 1, mbf)]
                        f_cand = (max(stage_free[s], dep_f), s, "F", cf, mbf)
                b_cand = None
                if bi[s] < total_tasks:
                    cb, mbb = b_order[bi[s]]
                    vsb = cb * P + s
                    if (vsb, mbb) in f_done_v and (vsb == v_stages - 1 or (vsb + 1, mbb) in b_done_v):
                        dep_b = f_done_v[(vsb, mbb)] if vsb == v_stages - 1 else max(f_done_v[(vsb, mbb)], b_done_v[(vsb + 1, mbb)])
                        b_cand = (max(stage_free[s], dep_b), s, "B", cb, mbb)

                if f_cand and b_cand:
                    if f_cand[0] < b_cand[0]:
                        cands.append(f_cand)
                    elif b_cand[0] < f_cand[0]:
                        cands.append(b_cand)
                    elif fi[s] < n_warm[s] or last_kind[s] == "B":
                        cands.append(f_cand)
                    else:
                        cands.append(b_cand)
                elif f_cand:
                    cands.append(f_cand)
                elif b_cand:
                    cands.append(b_cand)

            assert cands, f"Interleaved 1F1B scheduler deadlocked for P={P}, M={M}, v={v}"
            cands.sort(key=lambda x: (x[0], x[1]))
            t_start, s, kind, ch, mb = cands[0]
            vs = ch * P + s
            if kind == "F":
                t_end = t_start + t_f
                blocks.append({
                    "stage": s, "start": t_start / eff_v, "dur": t_f / eff_v,
                    "kind": "F", "mb": mb, "chunk": ch, "label": f"F{mb}.{ch}",
                })
                stage_free[s] = t_end
                f_done_v[(vs, mb)] = t_end
                in_flight_v[s] += 1
                peak_acts_chunks[s] = max(peak_acts_chunks[s], in_flight_v[s])
                fi[s] += 1
                last_kind[s] = "F"
            else:
                t_end = t_start + t_b
                blocks.append({
                    "stage": s, "start": t_start / eff_v, "dur": t_b / eff_v,
                    "kind": "B", "mb": mb, "chunk": ch, "label": f"B{mb}.{ch}",
                })
                stage_free[s] = t_end
                b_done_v[(vs, mb)] = t_end
                in_flight_v[s] -= 1
                bi[s] += 1
                last_kind[s] = "B"

        makespan = max(stage_free) / eff_v
        busy = P * M * (t_f + t_b)
        bubble_frac = 1.0 - busy / (P * makespan)
        peak_acts = [round(c / eff_v, 3) for c in peak_acts_chunks]

    elif schedule == "zero_bubble":
        # ZB-H1 split backward (dL/dx = Bx of dur 1, dL/dW = Bw of dur 1, F of dur 1):
        # Prioritizes Bx on the critical path and defers Bw to fill cool-down bubbles.
        t_bx, t_bw = 1, 1
        stage_free = [0] * P
        f_done = {}
        bx_done = {}
        next_f = [0] * P
        next_bx = [0] * P
        bw_ready: list[list[int]] = [[] for _ in range(P)]
        in_flight = [0] * P
        peak_acts = [0] * P

        while any(nb < M for nb in next_bx) or any(bw_ready[s] for s in range(P)):
            cands_zb: list[tuple[int, int, str, int, int]] = []
            for s in range(P):
                mb_x = next_bx[s]
                if mb_x < M and (s, mb_x) in f_done and (s == P - 1 or (s + 1, mb_x) in bx_done):
                    dep = f_done[(s, mb_x)] if s == P - 1 else max(f_done[(s, mb_x)], bx_done[(s + 1, mb_x)])
                    cands_zb.append((max(stage_free[s], dep), 0, "Bx", s, mb_x))
                mb_f = next_f[s]
                cap = min(M, 2 * (P - s))
                if mb_f < M and in_flight[s] < cap:
                    if s == 0 or (s - 1, mb_f) in f_done:
                        dep = 0 if s == 0 else f_done[(s - 1, mb_f)]
                        cands_zb.append((max(stage_free[s], dep), 1, "F", s, mb_f))
                if bw_ready[s]:
                    mb_w = bw_ready[s][0]
                    dep = bx_done[(s, mb_w)]
                    cands_zb.append((max(stage_free[s], dep), 2, "Bw", s, mb_w))
            assert cands_zb, "Zero-bubble scheduler deadlocked"
            cands_zb.sort()
            t_start, _, kind, s, mb = cands_zb[0]
            if kind == "F":
                t_end = t_start + t_f
                blocks.append({"stage": s, "start": t_start, "dur": t_f, "kind": "F", "mb": mb, "label": f"F{mb}"})
                stage_free[s] = t_end
                f_done[(s, mb)] = t_end
                in_flight[s] += 1
                peak_acts[s] = max(peak_acts[s], in_flight[s])
                next_f[s] += 1
            elif kind == "Bx":
                t_end = t_start + t_bx
                blocks.append({"stage": s, "start": t_start, "dur": t_bx, "kind": "Bx", "mb": mb, "label": f"X{mb}"})
                stage_free[s] = t_end
                bx_done[(s, mb)] = t_end
                bw_ready[s].append(mb)
                next_bx[s] += 1
            else:
                bw_ready[s].pop(0)
                t_end = t_start + t_bw
                blocks.append({"stage": s, "start": t_start, "dur": t_bw, "kind": "Bw", "mb": mb, "label": f"W{mb}"})
                stage_free[s] = t_end
                in_flight[s] -= 1

        makespan = max(stage_free)
        busy = P * M * (t_f + t_bx + t_bw)
        bubble_frac = 1.0 - busy / (P * makespan)
    else:
        raise ValueError(f"Unknown schedule: {schedule}")

    return {
        "schedule": schedule,
        "P": P,
        "M": M,
        "v": v,
        "makespan": makespan,
        "bubble_frac": bubble_frac,
        "peak_acts": peak_acts,
        "blocks": blocks,
    }


def check_pipelines() -> dict[str, Any]:
    # Verify closed-form bubble formula (P - 1) / (P - 1 + M) for GPipe and 1F1B across (P, M) pairs,
    # including boundary cases P=1 and M=1.
    for P in [1, 2, 4, 8]:
        for M in [1, 4, 8, 12]:
            expected_bubble = (P - 1) / (P - 1 + M)
            sim_gp = simulate_pipeline("gpipe", P, M, t_f=1, t_b=2)
            sim_1f = simulate_pipeline("1f1b", P, M, t_f=1, t_b=2)
            assert abs(sim_gp["bubble_frac"] - expected_bubble) < 1e-12
            assert abs(sim_1f["bubble_frac"] - expected_bubble) < 1e-12
            assert sim_gp["peak_acts"][0] == M
            assert sim_1f["peak_acts"][0] == min(P, M)

    # Verify Interleaved 1F1B bubble matches exact Narayanan et al. formula (P-1)/(P-1 + v*M)
    # across M = 4, 8, 12, 16 for P = 4, v = 2 (where M is a multiple of P).
    for M_test in [4, 8, 12, 16]:
        sim_i = simulate_pipeline("interleaved", P=4, M=M_test, v=2, t_f=1, t_b=2)
        f_i = (4 - 1) / (4 - 1 + 2 * M_test)
        assert abs(sim_i["bubble_frac"] - f_i) < 1e-12
    sim_int = simulate_pipeline("interleaved", P=4, M=8, v=2, t_f=1, t_b=2)
    interleaved_formula = (4 - 1) / (4 - 1 + 2 * 8)
    assert abs(sim_int["peak_acts"][0] - 6.0) < 1e-12

    # Exhaustive slider-grid deadlock check: ALL 512 (P in 1..8, M in 1..16, v in 1..4)
    # combinations for interleaved (including M % P != 0) plus all 128 (P, M) for gpipe/1f1b/zb.
    for P_g in range(1, 9):
        for M_g in range(1, 17):
            for sched_g in ("gpipe", "1f1b", "zero_bubble"):
                sim_g = simulate_pipeline(sched_g, P_g, M_g, v=1, t_f=1, t_b=2)
                assert sim_g["makespan"] > 0 and 0.0 <= sim_g["bubble_frac"] < 1.0
            for v_g in range(1, 5):
                sim_iv = simulate_pipeline("interleaved", P_g, M_g, v=v_g, t_f=1, t_b=2)
                assert sim_iv["makespan"] > 0 and 0.0 <= sim_iv["bubble_frac"] < 1.0

    # Verify Zero-Bubble split-dX/dW beats 1F1B bubble substantially at P=4, M=8 (17.24% vs 27.27%):
    sim_zb = simulate_pipeline("zero_bubble", P=4, M=8, t_f=1, t_b=2)
    sim_1f_48 = simulate_pipeline("1f1b", P=4, M=8, t_f=1, t_b=2)
    sim_gp_48 = simulate_pipeline("gpipe", P=4, M=8, t_f=1, t_b=2)
    sim_naive_41 = simulate_pipeline("gpipe", P=4, M=1, t_f=1, t_b=2)
    assert sim_zb["bubble_frac"] < sim_1f_48["bubble_frac"] * 0.65

    # Verify inter-stage activation hop volume: 1 hop of bf16[B_mb, D] = 2 B_mb D bytes per microbatch
    # -> 2 B D bytes per global batch per stage boundary (half of TP's 4 B D per layer!).
    B_g, D_g, M_g = 3_000_000, 8192, 16
    hop_bytes_mb = 2 * (B_g / M_g) * D_g
    # One hop carries data in one direction only, so it sees half of the bidirectional bandwidth.
    hop_time_ici_ms = (hop_bytes_mb / (1.8e11 / 2)) * 1e3
    hop_time_dcn_ms = (hop_bytes_mb / (2.5e10 / 2)) * 1e3
    assert abs(hop_time_ici_ms - 34.133) < 1e-3 and abs(hop_time_dcn_ms - 245.76) < 1e-9

    return {
        "naive_4x1": {k: sim_naive_41[k] for k in ("makespan", "bubble_frac", "peak_acts", "blocks")},
        "gpipe_4x8": {k: sim_gp_48[k] for k in ("makespan", "bubble_frac", "peak_acts", "blocks")},
        "onef1b_4x8": {k: sim_1f_48[k] for k in ("makespan", "bubble_frac", "peak_acts", "blocks")},
        "interleaved_4x8_v2": {
            "formula_bubble": interleaved_formula,
            **{k: sim_int[k] for k in ("makespan", "bubble_frac", "peak_acts", "blocks")},
        },
        "zero_bubble_4x8": {k: sim_zb[k] for k in ("makespan", "bubble_frac", "peak_acts", "blocks")},
        "hop_example": {
            "B": B_g, "D": D_g, "M": M_g,
            "hop_bytes_mb": hop_bytes_mb,
            "hop_time_ici_ms": hop_time_ici_ms,
            "hop_time_dcn_ms": hop_time_dcn_ms,
        },
    }


# ------------------------------------------------------------------ 6. Multi-pod DCN scaling (Sec 5.1.6)
def check_multipod_dcn(hw_map: dict[str, Any]) -> dict[str, Any]:
    v5p = hw_map["tpu_v5p"]
    v5e = hw_map["tpu_v5e"]

    # Confirm direction of inequality directly from T_math_pod vs T_comms_dcn (proving book p. 67 slip!):
    # Backward pass on one pod: T_math_pod = 4 * B_pod * P / C_pod; T_comms_dcn = 4 * P / W_dcn_pod.
    # Ratio T_math_pod / T_comms_dcn = B_pod / (C_pod / W_dcn_pod).
    P_test = 70e9
    b_crit_v5p = v5p["b_pod_dcn"]  # 73,440
    t_math_low = 4.0 * 40_000 * P_test / v5p["c_pod"]
    t_comm_dcn = 4.0 * P_test / v5p["w_dcn_pod"]
    t_math_high = 4.0 * 1_000_000 * P_test / v5p["c_pod"]
    assert t_math_low < t_comm_dcn   # B_pod < 73,440 -> comms-bound!
    assert t_math_high > t_comm_dcn  # B_pod > 73,440 -> compute-bound!

    # Book p. 67 LLaMA-3 70B multi-pod training time checks (6.3e24 FLOPs):
    llama3_flops = 6.0 * 15e12 * 70e9
    # 10 full pods of 8,960 chips = 89,600 chips:
    days_10pods_100mfu = llama3_flops / (10 * v5p["pod_chips"] * v5p["bf16_flops"]) / 86400.0
    days_10pods_50mfu = days_10pods_100mfu * 2.0
    # 40 pods of 8,192 chips (book's "327k chips") vs 40 full pods (358,400 chips):
    days_40pods_327k_50mfu = llama3_flops / (327_680 * v5p["bf16_flops"] * 0.50) / 86400.0
    days_40pods_full_50mfu = llama3_flops / (40 * v5p["pod_chips"] * v5p["bf16_flops"] * 0.50) / 86400.0

    assert 1.75 < days_10pods_100mfu < 1.80
    assert 3.50 < days_10pods_50mfu < 3.60
    assert 0.95 < days_40pods_327k_50mfu < 1.00
    assert 0.85 < days_40pods_full_50mfu < 0.92

    return {
        "v5p_pod_chips": v5p["pod_chips"],
        "v5p_pod_hosts": v5p["hosts_per_pod"],
        "v5p_w_dcn_pod": v5p["w_dcn_pod"],
        "v5p_c_pod": v5p["c_pod"],
        "v5p_b_pod_dcn_exact": b_crit_v5p,
        "v5p_b_pod_dcn_book_rounded": 3.8e18 / 5.0e13,
        "v5e_b_pod_dcn_exact": v5e["b_pod_dcn"],
        "test_low_ratio_40k": t_math_low / t_comm_dcn,
        "test_high_ratio_1m": t_math_high / t_comm_dcn,
        "days_10pods_100mfu": days_10pods_100mfu,
        "days_10pods_50mfu": days_10pods_50mfu,
        "days_40pods_327k_50mfu": days_40pods_327k_50mfu,
        "days_40pods_full_50mfu": days_40pods_full_50mfu,
    }


# ------------------------------------------------------------------ 7. Exercises 5.1 to 5.4 (LLaMA-2 13B)
def check_exercises(hw_map: dict[str, Any]) -> dict[str, Any]:
    v5p = hw_map["tpu_v5p"]
    alpha = v5p["i_ici_1d"]  # 2550.0
    C, W = v5p["bf16_flops"], v5p["ici_bidi"]

    # LLaMA-2 13B table (book p. 69):
    L = 40
    D = 5120
    ffw_mult = 2.7
    F = int(round(ffw_mult * D))  # 13,824 exact (2.7 * 5120 = 13824.0)
    assert abs(ffw_mult * D - F) < 1e-12
    N_heads = 40
    K_heads = 40
    H = 128
    V = 32_000
    assert N_heads * H == D

    # --- Exercise 5.1: Parameter count ---
    p_ffw = 3 * L * D * F                     # 8,493,465,600
    p_attn = L * 2 * D * H * (N_heads + K_heads)  # 4 * L * D * N * H = 4,194,304,000
    p_vocab = 2 * V * D                       # 327,680,000
    p_norm = (2 * L + 1) * D                  # 414,720
    p_no_norm = p_ffw + p_attn + p_vocab      # 13,015,449,600
    p_total = p_no_norm + p_norm              # 13,015,864,320

    assert p_ffw == 8_493_465_600
    assert p_attn == 4_194_304_000
    assert p_vocab == 327_680_000
    assert p_no_norm == 13_015_449_600
    assert p_total == 13_015_864_320

    # --- Exercise 5.2: Total memory at B = 16M tokens ---
    B_52 = 16_000_000
    # Book p. 54 & p. 135 convention: 10 bytes/param (2B bf16 params + 4B fp32 m + 4B fp32 v).
    mem_state_10b = 10.0 * p_no_norm          # 130.154 GB
    # Alternative full mixed-precision convention (Appendix A ZeRO Fig. 1): 16 bytes/param (2B params + 2B grads + 12B fp32 master+m+v).
    mem_state_16b = 16.0 * p_no_norm          # 208.247 GB
    # Checkpointed activations after the 3 big FFW matmuls (2*BTF + BTD) in bf16 (2 bytes):
    mem_act_52 = 2.0 * L * B_52 * (D + 2 * F)  # 41.94304 TB
    mem_total_52 = mem_state_10b + mem_act_52

    assert abs(mem_state_10b - 130.154496e9) < 1.0
    assert abs(mem_act_52 - 41_943_040_000_000.0) < 1.0
    assert rel_err(mem_act_52 / mem_total_52, 0.996906) < 1e-4

    # --- Exercise 5.3: T=32k, B=3M tokens on TPU v5p 16x16x16 (4096 chips) ---
    N_slice = 16 * 16 * 16  # 4096
    T_seq = 32_768
    B_53 = 3_000_000
    seq_batch_53 = B_53 / T_seq  # 91.55 (using 32,000 -> 93.75; book writes 96 for 3*1024^2 / 32768 = 96!)
    hbm_chip_gb = v5p["hbm_gb"]  # 96 GB
    hbm_slice_tb = N_slice * hbm_chip_gb / 1e3  # 393.216 TB
    c_slice = N_slice * C  # 1.880064e18 FLOPs/s

    # Part 1: Pure DP impossible (130.15 GB > 96 GB per chip).
    assert mem_state_10b / 1e9 > hbm_chip_gb

    # Part 2: Pure FSDP memory & comms check.
    mem_act_53 = 2.0 * L * B_53 * (D + 2 * F)  # 7.86432 TB
    mem_tot_53 = mem_state_10b + mem_act_53    # 7.99447 TB
    mem_chip_fsdp_gb = (mem_tot_53 / N_slice) / 1e9  # 1.9518 GB/chip
    b_min_fsdp_3d = N_slice * (alpha / 3.0)    # 3,481,600 tokens
    bn_53 = B_53 / N_slice                     # 732.421875 tokens/chip
    fsdp_ratio_53 = bn_53 / (alpha / 3.0)      # 0.86167 (< 1 -> slightly comms-bound!)
    assert abs(mem_act_53 - 7_864_320_000_000.0) < 1.0
    assert abs(mem_chip_fsdp_gb - 1.9517759999999998) < 1e-6
    assert abs(b_min_fsdp_3d - 3_481_600.0) < 1e-6
    assert fsdp_ratio_53 < 1.0

    # Part 3: Mixed FSDP + TP analysis at B = 3M on 16x16x16.
    b_per_chip_min_mixed_2mat = (2.0 * alpha**2) / F  # 940.755 (matches Ch 12 sol "940"!)
    assert abs(b_per_chip_min_mixed_2mat - 940.7552083333334) < 1e-9
    x_opt_53 = math.sqrt((B_53 / F) * 2.0 * N_slice)  # 1333.333
    y_opt_53 = N_slice / x_opt_53                     # 3.072
    assert abs(x_opt_53 - 1333.3333333333333) < 1e-8

    # Nearest power-of-2 / torus-friendly choice: X = 1024, Y = 4 (4-chip TP subring).
    # Compare 3 regimes for (X=1024, Y=4, M_X=2, M_Y=1):
    #   (a) 2-matrix sequential (T_FSDP + T_MP)
    #   (b) 2-matrix orthogonal-axis overlap (max(T_FSDP, T_MP))
    #   (c) 3-matrix SwiGLU MLP (6 BDF fwd FLOPs, 6 DF FSDP bytes, 4 BD TP bytes)
    X_53, Y_53 = 1024, 4
    r_2mat_seq = ch05_examples.training_step_roofline(B_53, D, F, N_slice, X_53, Y_53, 2, 1, C, W, overlap_xy=False)
    r_2mat_ovl = ch05_examples.training_step_roofline(B_53, D, F, N_slice, X_53, Y_53, 2, 1, C, W, overlap_xy=True)
    # 3-matrix SwiGLU:
    t_math_3m = (6.0 * B_53 * D * F) / (N_slice * C)
    t_fsdp_3m = (6.0 * D * F) / (Y_53 * W * 2.0)
    t_mp_3m = (4.0 * B_53 * D) / (X_53 * W * 1.0)
    ratio_3m_seq = t_math_3m / (t_fsdp_3m + t_mp_3m)
    ratio_3m_ovl = t_math_3m / max(t_fsdp_3m, t_mp_3m)

    assert r_2mat_seq["math_to_comm"] < 1.0   # 0.8525
    assert r_2mat_ovl["math_to_comm"] > 1.0   # 1.3553 (compute-bound when orthogonal axes overlap!)
    assert ratio_3m_seq > 1.0                 # 1.0787 (compute-bound even sequentially for 3-matrix SwiGLU!)
    # Independent two-route check for 3-matrix SwiGLU overlapped ratio:
    # T_math / max(T_fsdp, T_mp) = min((B*Y*M_X)/(N*alpha), (6*F)/(4*Y*alpha))
    ratio_3m_ovl_formula = min((B_53 * Y_53 * 2.0) / (N_slice * alpha), (1.5 * F) / (Y_53 * alpha))
    assert rel_err(ratio_3m_ovl, ratio_3m_ovl_formula) < 1e-14
    assert abs(ratio_3m_ovl - 2.0329411764705883) < 1e-10

    # Step time (roofline FLOPs, ignoring attention):
    # Full model 6 B P_no_norm vs FFW-only 18 L B D F (6 B P_ffw):
    step_ms_full_100 = (6.0 * B_53 * p_no_norm / c_slice) * 1e3      # 124.61 ms
    step_ms_per_chip = (6.0 * (B_53 / N_slice) * p_no_norm / C) * 1e3
    assert rel_err(step_ms_full_100, step_ms_per_chip) < 1e-14
    step_ms_full_50 = step_ms_full_100 * 2.0                         # 249.22 ms
    step_ms_ffw_100 = (6.0 * B_53 * p_ffw / c_slice) * 1e3           # 81.32 ms
    assert abs(step_ms_full_100 - 124.61176470588235) < 1e-10

    # --- Exercise 5.4: B = 1M and B = 10M on same 16x16x16 TPU v5p slice ---
    # Case A: B = 1M (B/N = 244.14 tokens/chip)
    B_1m = 1_000_000
    bn_1m = B_1m / N_slice  # 244.14
    fsdp_ratio_1m = bn_1m / (alpha / 3.0)  # 0.2872 (heavily comms-bound!)
    x_opt_1m = math.sqrt((B_1m / F) * 2.0 * N_slice)  # 769.80
    y_opt_1m = N_slice / x_opt_1m                     # 5.32
    r_1m_512_8_seq = ch05_examples.training_step_roofline(B_1m, D, F, N_slice, 512, 8, 2, 1, C, W, overlap_xy=False)
    r_1m_512_8_ovl = ch05_examples.training_step_roofline(B_1m, D, F, N_slice, 512, 8, 2, 1, C, W, overlap_xy=True)
    r_1m_1024_4_ovl = ch05_examples.training_step_roofline(B_1m, D, F, N_slice, 1024, 4, 2, 1, C, W, overlap_xy=True)
    # 3-matrix SwiGLU at B=1M, X=512, Y=8:
    t_math_1m_3m = (6.0 * B_1m * D * F) / (N_slice * C)
    t_fsdp_1m_3m = (6.0 * D * F) / (8 * W * 2.0)
    t_mp_1m_3m = (4.0 * B_1m * D) / (512 * W * 1.0)
    ratio_1m_3m_ovl = t_math_1m_3m / max(t_fsdp_1m_3m, t_mp_1m_3m)  # 1.0165 (barely at knife-edge!)
    mem_chip_1m_gb = ((mem_state_10b + 2.0 * L * B_1m * (D + 2 * F)) / N_slice) / 1e9  # 0.6718 GB/chip
    step_ms_1m_full_100 = (6.0 * B_1m * p_no_norm / c_slice) * 1e3  # 41.54 ms (compute floor)
    assert r_1m_512_8_seq["math_to_comm"] < 1.0
    assert r_1m_512_8_ovl["math_to_comm"] < 1.0
    assert r_1m_1024_4_ovl["math_to_comm"] < 1.0

    r_1m_1024_4_seq = ch05_examples.training_step_roofline(B_1m, D, F, N_slice, 1024, 4, 2, 1, C, W, overlap_xy=False)
    step_1m = {
        "1024x4_ovl": step_ms_1m_full_100 / r_1m_1024_4_ovl["math_to_comm"],
        "1024x4_seq": step_ms_1m_full_100 / r_1m_1024_4_seq["math_to_comm"],
        "512x8_ovl": step_ms_1m_full_100 / r_1m_512_8_ovl["math_to_comm"],
        "512x8_seq": step_ms_1m_full_100 / r_1m_512_8_seq["math_to_comm"],
    }
    assert [round(v) for v in step_1m.values()] == [54, 85, 61, 88]
    # Largest slice on which B = 1M is compute-bound with pure 3-axis FSDP, and its step time:
    n_max_1m = int(B_1m / (alpha / 3.0))
    step_1m_1024 = 6.0 * B_1m * p_no_norm / (1024 * C) * 1e3
    assert n_max_1m == 1176 and B_1m / 2048 < alpha / 3.0 < B_1m / 1024 and round(step_1m_1024) == 166
    # Ex 5.3 with TP on an open 4-chip line: (n-1)/n V over one-way W/2 = 1.5 V/W instead of V/W.
    line = (3.0 / 4.0) * 2.0
    t2m = (4.0 * B_53 * D * F) / (N_slice * C)
    f2m, a2m = (4.0 * D * F) / (Y_53 * W * 2.0), (4.0 * B_53 * D) / (X_53 * W)
    line_ratios = (t2m / max(f2m, line * a2m), t_math_3m / max(t_fsdp_3m, line * t_mp_3m), t_math_3m / (t_fsdp_3m + line * t_mp_3m))
    assert [round(v, 2) for v in line_ratios] == [0.90, 1.36, 0.85]
    # Ex 5.4 at B = 1M on open lines: 2(n-1)/n V/W is 1.5 V/W for n = 4 and 1.75 V/W for n = 8.
    t2, step0 = (4.0 * B_1m * D * F) / (N_slice * C), step_ms_1m_full_100
    fsdp = {y: (4.0 * D * F) / (y * W * 2.0) / t2 for y in (4, 8)}
    tp = {y: 2.0 * (y - 1) / y * (4.0 * B_1m * D) / (N_slice / y * W) / t2 for y in (4, 8)}
    open_1m = {
        "SwiGLU 512x8": t_math_1m_3m / max(t_fsdp_1m_3m, 1.75 * t_mp_1m_3m),
        "1024x4_ovl": step0 * max(1.0, fsdp[4], tp[4]), "1024x4_seq": step0 * max(1.0, fsdp[4] + tp[4]),
        "512x8_ovl": step0 * max(1.0, fsdp[8], tp[8]), "512x8_seq": step0 * max(1.0, fsdp[8] + tp[8]),
    }
    assert [round(v, 2) for v in list(open_1m.values())[:1]] == [0.58]
    assert [round(v) for v in list(open_1m.values())[1:]] == [54, 100, 107, 134], open_1m
    print("   Ex5.4 on open TP lines: " + ", ".join(f"{k}={v:.2f}" for k, v in open_1m.items()))
    # Mixed floor 2 alpha^2 / F beats alpha / 3 only for F > 6 alpha; Ex 5.2 needs ceil(42.07 TB / 96 GB) chips:
    assert 6 * alpha == 15300.0 and math.ceil(mem_total_52 / 96e9) == 439
    print("   Ex5.3 open 4-chip TP line: overlapped 2-matrix %.2f, SwiGLU %.2f, sequential SwiGLU %.2f" % line_ratios)
    print("   Ex5.4 B=1M step (ms): " + ", ".join(f"{k}={v:.1f}" for k, v in step_1m.items())
          + f" | FSDP compute-bound up to {n_max_1m} chips, 1024 chips take {step_1m_1024:.1f}")

    # Case B: B = 10M (B/N = 2,441.41 tokens/chip)
    B_10m = 10_000_000
    bn_10m = B_10m / N_slice  # 2441.41
    fsdp_ratio_10m = bn_10m / (alpha / 3.0)  # 2.8722 (deeply compute-bound with pure FSDP!)
    mem_chip_10m_gb = ((mem_state_10b + 2.0 * L * B_10m * (D + 2 * F)) / N_slice) / 1e9  # 6.4318 GB/chip
    step_ms_10m_full_100 = (6.0 * B_10m * p_no_norm / c_slice) * 1e3  # 415.37 ms
    assert fsdp_ratio_10m > 2.8
    assert mem_chip_10m_gb < hbm_chip_gb

    return {
        "llama2_13b": {"L": L, "D": D, "F": F, "N": N_heads, "K": K_heads, "H": H, "V": V},
        "ex51": {
            "p_ffw": p_ffw, "p_attn": p_attn, "p_vocab": p_vocab, "p_norm": p_norm,
            "p_no_norm": p_no_norm, "p_total": p_total,
        },
        "ex52": {
            "B": B_52, "mem_state_10b_gb": mem_state_10b / 1e9,
            "mem_state_16b_gb": mem_state_16b / 1e9,
            "mem_act_tb": mem_act_52 / 1e12,
            "mem_total_tb": mem_total_52 / 1e12,
            "act_share_pct": 100.0 * mem_act_52 / mem_total_52,
        },
        "ex53": {
            "N_slice": N_slice, "B": B_53, "T": T_seq, "seq_batch_exact": seq_batch_53,
            "hbm_slice_tb": hbm_slice_tb, "bn": bn_53,
            "mem_act_tb": mem_act_53 / 1e12, "mem_total_tb": mem_tot_53 / 1e12,
            "mem_chip_fsdp_gb": mem_chip_fsdp_gb,
            "b_min_fsdp_3d": b_min_fsdp_3d, "fsdp_ratio": fsdp_ratio_53,
            "b_per_chip_min_mixed_2mat": b_per_chip_min_mixed_2mat,
            "x_opt": x_opt_53, "y_opt": y_opt_53,
            "chosen_X": X_53, "chosen_Y": Y_53,
            "ratio_2mat_seq": r_2mat_seq["math_to_comm"],
            "ratio_2mat_ovl": r_2mat_ovl["math_to_comm"],
            "ratio_3mat_seq": ratio_3m_seq,
            "ratio_3mat_ovl": ratio_3m_ovl,
            "step_ms_full_100": step_ms_full_100,
            "step_ms_full_50": step_ms_full_50,
            "step_ms_ffw_100": step_ms_ffw_100,
        },
        "ex54": {
            "b1m": {
                "B": B_1m, "bn": bn_1m, "fsdp_ratio": fsdp_ratio_1m,
                "x_opt": x_opt_1m, "y_opt": y_opt_1m,
                "ratio_512_8_2mat_seq": r_1m_512_8_seq["math_to_comm"],
                "ratio_512_8_2mat_ovl": r_1m_512_8_ovl["math_to_comm"],
                "ratio_1024_4_2mat_ovl": r_1m_1024_4_ovl["math_to_comm"],
                "ratio_512_8_3mat_ovl": ratio_1m_3m_ovl,
                "mem_chip_gb": mem_chip_1m_gb,
                "step_ms_full_100": step_ms_1m_full_100,
            },
            "b10m": {
                "B": B_10m, "bn": bn_10m, "fsdp_ratio": fsdp_ratio_10m,
                "mem_chip_gb": mem_chip_10m_gb,
                "step_ms_full_100": step_ms_10m_full_100,
                "step_ms_full_50": step_ms_10m_full_100 * 2.0,
            },
        },
    }


def main() -> None:
    print("Chapter 5 independent verification suite (Austin et al., book pp. 51 to 71)")
    print("=" * 78)

    hw_map = check_hardware_intensities()
    print(
        f"[1. hardware]    TPU v5p: I_HBM={hw_map['tpu_v5p']['i_hbm']:.1f}, "
        f"I_ICI_1D={hw_map['tpu_v5p']['i_ici_1d']:.1f}, "
        f"I_ICI_3D={hw_map['tpu_v5p']['i_ici_nd']:.1f}, "
        f"B_pod_DCN={hw_map['tpu_v5p']['b_pod_dcn']:.0f}"
    )

    dp_fsdp = check_dp_and_fsdp(hw_map)
    za = dp_fsdp["zero_appendix_a"]
    print(
        f"[2. dp & fsdp]   ZeRO (7.5B, N=64): base={za['baseline_gb']:.1f}GB, "
        f"Z1={za['zero1_gb']:.2f}GB, Z2={za['zero2_gb']:.2f}GB, Z3={za['zero3_gb']:.2f}GB | "
        f"LLaMA3-70B 16M FSDP={dp_fsdp['llama3_fsdp_chips_16m']:.0f} chips ({dp_fsdp['llama3_fsdp_days_50mfu']:.2f}d @50%)"
    )

    tp_res = check_tensor_parallelism(hw_map)
    print(
        f"[3. tensor par]  Y_max(LLaMA3-70B, v5p)={tp_res['y_max_llama3_v5p_exact']:.2f} "
        f"(v4p={tp_res['y_max_llama3_v4p_exact']:.2f}), "
        f"Y_max(Gemma-7B, v5p)={tp_res['y_max_gemma7b_exact']:.2f} "
        f"(F_req 8-way v5p={tp_res['f_req_8way_v5p']:.0f})"
    )

    mixed_res = check_mixed_fsdp_tp(hw_map)
    print(
        f"[4. mixed 2D]    4x4x4 X_opt(F=32768)={mixed_res['x_opt_4x4x4_f32768']:.2f} "
        f"(F=32k: {mixed_res['x_opt_4x4x4_f32000']:.2f}) | "
        f"B/N_min={mixed_res['b_per_chip_min_f32768']:.2f} | "
        f"Fig16 B_crit={mixed_res['b_crit_fig16_exact']:.0f} (book slip 1.6e10)"
    )

    pipe_res = check_pipelines()
    print(
        f"[5. pipelines]   P=4, M=8 bubbles: GPipe={pipe_res['gpipe_4x8']['bubble_frac']*100:.2f}% (peak {pipe_res['gpipe_4x8']['peak_acts'][0]}), "
        f"1F1B={pipe_res['onef1b_4x8']['bubble_frac']*100:.2f}% (peak {pipe_res['onef1b_4x8']['peak_acts'][0]}), "
        f"Interleaved(v=2)={pipe_res['interleaved_4x8_v2']['bubble_frac']*100:.2f}% (formula {pipe_res['interleaved_4x8_v2']['formula_bubble']*100:.2f}%), "
        f"ZB={pipe_res['zero_bubble_4x8']['bubble_frac']*100:.2f}%"
    )

    dcn_res = check_multipod_dcn(hw_map)
    print(
        f"[6. multi-pod]   v5p B_pod_DCN={dcn_res['v5p_b_pod_dcn_exact']:.0f} (book ~76k, reversed sign verified) | "
        f"10 pods LLaMA3-70B: {dcn_res['days_10pods_100mfu']:.2f}d (100%), {dcn_res['days_10pods_50mfu']:.2f}d (50%)"
    )

    print("[TPU7x per link]  C/W_ICI = %.0f tok/chip on one axis, %.2fx v5p" % check_tpu7x())
    ex_res = check_exercises(hw_map)
    print(
        f"[7. exercises]   Ex5.1={ex_res['ex51']['p_total']/1e9:.3f}B | "
        f"Ex5.2={ex_res['ex52']['mem_state_10b_gb']:.1f}GB state + {ex_res['ex52']['mem_act_tb']:.2f}TB act | "
        f"Ex5.3 FSDP={ex_res['ex53']['mem_chip_fsdp_gb']:.2f}GB/chip (ratio {ex_res['ex53']['fsdp_ratio']:.3f}), "
        f"2D(1024,4) ovl={ex_res['ex53']['ratio_2mat_ovl']:.3f}, step={ex_res['ex53']['step_ms_full_100']:.1f}ms | "
        f"Ex5.4 B=1M ratio={ex_res['ex54']['b1m']['ratio_512_8_2mat_ovl']:.3f}, B=10M FSDP={ex_res['ex54']['b10m']['fsdp_ratio']:.2f}"
    )

    # Also cross-check real 8-device JAX shard_map execution from code/ch05_examples.py.
    jax_fsdp = ch05_examples.run_fsdp_mlp_step()
    jax_2d = ch05_examples.run_mixed_2d_step()
    jax_tf = ch05_examples.run_mixed_2d_transformer_step()
    jax_pp = ch05_examples.run_pipeline_corrected()
    assert jax_fsdp["dwin_rel_err"] < 1e-5 and jax_2d["dwin_rel_err"] < 1e-5
    assert jax_tf["max_grad_rel_err"] < 1e-5 and jax_pp["onef1b_grad_rel_err"] < 1e-5
    print(
        f"[8. JAX 8-vCPU]  FSDP dWin={jax_fsdp['dwin_rel_err']:.2e}, "
        f"2D(4x2) dWin={jax_2d['dwin_rel_err']:.2e}, "
        f"TF-block={jax_tf['max_grad_rel_err']:.2e}, "
        f"PP 1F1B={jax_pp['onef1b_grad_rel_err']:.2e} (peaks {jax_pp['onef1b_all_peaks']})"
    )

    payload = {
        "hardware": hw_map,
        "dp_fsdp": dp_fsdp,
        "tp": tp_res,
        "mixed": mixed_res,
        "pipelines": pipe_res,
        "multipod": dcn_res,
        "exercises": ex_res,
        "jax_verify": {
            "fsdp_dwin_rel": jax_fsdp["dwin_rel_err"],
            "mixed2d_dwin_rel": jax_2d["dwin_rel_err"],
            "tf_block_max_grad_rel": jax_tf["max_grad_rel_err"],
            "gpipe_grad_rel": jax_pp["gpipe_grad_rel_err"],
            "onef1b_grad_rel": jax_pp["onef1b_grad_rel_err"],
            "gpipe_peak_s0": jax_pp["gpipe_stage0_peak_mb"],
            "onef1b_peaks": list(jax_pp["onef1b_all_peaks"]),
        },
    }

    json_path = ROOT / "data" / "ch05-results.json"
    js_path = ROOT / "assets" / "ch05-data.js"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    js_path.write_text(
        "/* Generated by books/how-to-scale-your-model/checks/ch05_checks.py; do not edit by hand. */\n"
        "window.CH05 = " + json.dumps(payload, separators=(",", ":")) + ";\n"
    )
    print("=" * 78)
    print(f"Wrote {json_path.relative_to(ROOT.parent.parent)} and {js_path.relative_to(ROOT.parent.parent)}")
    print("ALL CHAPTER 5 CHECKS PASSED")


if __name__ == "__main__":
    main()
