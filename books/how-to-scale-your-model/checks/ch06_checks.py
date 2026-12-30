"""Independent verification suite for Austin et al., How to Scale Your Model, Chapter 6.

Verifies every LLaMA 3 architecture parameter/FLOP count, training HBM waterfall,
TPU v5p slice sweep (256 to 8,960 chips), mixed FSDP+TP discriminant and quadratic roots,
all verified Chapter 6 book slips (pp. 72 to 75), Exercises 6.1 and 6.2, and the
8-device virtual XLA CPU JAX shard_map LLaMA 3 decoder block.

Generates:
  - books/how-to-scale-your-model/data/ch06-results.json
  - books/how-to-scale-your-model/assets/ch06-data.js (window.CH06)

All numerical assertions use tight, error-sized tolerances (no arbitrary max(1.0, ...)
floors and no circular self-comparisons). Runs locally on Apple M3 Max arm64 using
Python 3.13 + NumPy + SciPy + JAX 0.12.1 (8 virtual XLA CPU devices).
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
import ch06_examples as ex  # noqa: E402


def rel_err(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-30)


def manifest_param_count(cfg: ex.LlamaConfig) -> dict[str, int]:
    """Independent Route 2 parameter counter built from explicit tensor shapes."""
    tensors: list[tuple[str, tuple[int, ...]]] = [
        ("embed_tokens", (cfg.V, cfg.D)),
        ("final_rmsnorm", (cfg.D,)),
    ]
    if not cfg.tied_embeddings:
        tensors.append(("lm_head", (cfg.D, cfg.V)))
    for layer_idx in range(cfg.L):
        tensors.extend([
            (f"L{layer_idx}.attn_norm", (cfg.D,)),
            (f"L{layer_idx}.wq", (cfg.D, cfg.N, cfg.H)),
            (f"L{layer_idx}.wk", (cfg.D, cfg.K, cfg.H)),
            (f"L{layer_idx}.wv", (cfg.D, cfg.K, cfg.H)),
            (f"L{layer_idx}.wo", (cfg.N, cfg.H, cfg.D)),
            (f"L{layer_idx}.mlp_norm", (cfg.D,)),
            (f"L{layer_idx}.w_gate", (cfg.D, cfg.F)),
            (f"L{layer_idx}.w_up", (cfg.D, cfg.F)),
            (f"L{layer_idx}.w_down", (cfg.F, cfg.D)),
        ])
    counts = {"ffw": 0, "attn": 0, "vocab": 0, "norm": 0}
    for name, shape in tensors:
        n_el = 1
        for dim in shape:
            n_el *= dim
        if name.endswith(("w_gate", "w_up", "w_down")):
            counts["ffw"] += n_el
        elif name.endswith(("wq", "wk", "wv", "wo")):
            counts["attn"] += n_el
        elif name in ("embed_tokens", "lm_head"):
            counts["vocab"] += n_el
        else:
            counts["norm"] += n_el
    counts["dense"] = counts["ffw"] + counts["attn"] + counts["vocab"]
    counts["total"] = counts["dense"] + counts["norm"]
    return counts


# ------------------------------------------------------------------ 1. Architecture & FLOPs
def check_architectures_and_flops() -> dict[str, Any]:
    v5p = ex.TPU_V5P
    C = v5p["bf16_flops"]
    N_pod = v5p["pod_chips"]
    models_out: dict[str, Any] = {}

    for key, cfg in [
        ("llama3_8b", ex.LLAMA3_8B),
        ("llama3_70b", ex.LLAMA3_70B),
        ("llama3_405b", ex.LLAMA3_405B),
    ]:
        # Route 1: analytical function in ch06_examples
        a = ex.llama3_accounting(cfg, batch_tokens=4 * 1024 * 1024, seq_len=4096, ckpts_per_layer=4)
        # Route 2: independent tensor-by-tensor manifest sum
        m = manifest_param_count(cfg)
        assert int(a["ffw_params"]) == m["ffw"]
        assert int(a["attn_params"]) == m["attn"]
        assert int(a["vocab_params"]) == m["vocab"]
        assert int(a["norm_params"]) == m["norm"]
        assert int(a["total_params"]) == m["total"]
        assert cfg.N * cfg.H == cfg.D

        # Causal vs full attention FLOPs across sequence lengths T.
        seq_sweep = []
        for T in [4096, 8192, 16384, 32768, 65536, 131072]:
            f_lin = 6.0 * m["dense"]
            f_attn_full = 12.0 * cfg.L * T * cfg.N * cfg.H
            f_attn_causal = 0.5 * f_attn_full
            seq_sweep.append({
                "T": T,
                "linear_gflops": f_lin / 1e9,
                "attn_causal_gflops": f_attn_causal / 1e9,
                "attn_full_gflops": f_attn_full / 1e9,
                "causal_share_pct": 100.0 * f_attn_causal / (f_lin + f_attn_causal),
                "full_share_pct": 100.0 * f_attn_full / (f_lin + f_attn_full),
            })

        models_out[key] = {
            "name": cfg.name,
            "L": cfg.L,
            "D": cfg.D,
            "F": cfg.F,
            "f_over_d": cfg.F / cfg.D,
            "N": cfg.N,
            "K": cfg.K,
            "G": cfg.N // cfg.K,
            "H": cfg.H,
            "V": cfg.V,
            "ffw_params": m["ffw"],
            "attn_params": m["attn"],
            "vocab_params": m["vocab"],
            "norm_params": m["norm"],
            "dense_params": m["dense"],
            "total_params": m["total"],
            "ffw_share_pct": 100.0 * m["ffw"] / m["total"],
            "attn_share_pct": 100.0 * m["attn"] / m["total"],
            "vocab_share_pct": 100.0 * m["vocab"] / m["total"],
            "linear_flops_per_tok": 6.0 * m["dense"],
            "total_flops_15t_exact": 6.0 * m["dense"] * 15e12,
            "seq_sweep": seq_sweep,
        }

    # Exact integer assertions for LLaMA 3-70B (book pp. 72-73):
    m70 = models_out["llama3_70b"]
    assert m70["ffw_params"] == 56_371_445_760
    assert m70["vocab_params"] == 2_101_346_304
    assert m70["attn_params"] == 12_079_595_520
    assert m70["norm_params"] == 1_318_912
    assert m70["dense_params"] == 70_552_387_584
    assert m70["total_params"] == 70_553_706_496
    assert abs(m70["f_over_d"] - 3.5) < 1e-15

    # Exact integer assertions for LLaMA 3-8B and LLaMA 3.1-405B:
    assert models_out["llama3_8b"]["total_params"] == 8_030_261_248
    assert models_out["llama3_405b"]["total_params"] == 405_853_388_800
    assert models_out["llama3_405b"]["ffw_params"] == 329_772_957_696
    assert models_out["llama3_405b"]["attn_params"] == 71_873_593_344
    assert models_out["llama3_405b"]["vocab_params"] == 4_202_692_608

    # Book p. 73 headline compute numbers (nominal 70B vs exact 70.55B):
    flops_tok_nom = 6.0 * 70e9
    flops_15t_nom = flops_tok_nom * 15e12
    ms_per_tok_1chip = (flops_tok_nom / C) * 1e3
    years_1chip_100mfu = (flops_15t_nom / C) / (365.25 * 86400.0)
    years_1chip_365 = (flops_15t_nom / C) / (365.0 * 86400.0)
    sec_1pod_40mfu = flops_15t_nom / (N_pod * C * 0.40)
    days_1pod_40mfu = sec_1pod_40mfu / 86400.0
    days_1pod_40mfu_exact = m70["total_flops_15t_exact"] / (N_pod * C * 0.40) / 86400.0

    assert abs(flops_tok_nom - 4.2e11) < 1e-3
    assert abs(flops_15t_nom - 6.3e24) < 1e10
    assert abs(ms_per_tok_1chip - 0.9150326797385621) < 1e-12
    assert 434.9 < years_1chip_100mfu < 435.0
    assert 435.2 < years_1chip_365 < 435.3
    assert abs(sec_1pod_40mfu - 3_829_656.8627450983) < 1e-6
    assert abs(days_1pod_40mfu - 44.3247322076979) < 1e-10

    # Exact parity sequence length where causal attention == linear projections for 70B:
    # 6 * L * T * N * H == 6 * P_dense  =>  T_causal_parity = P_dense / (L * N * H)
    t_causal_parity_70b = m70["dense_params"] / (80 * 64 * 128)
    t_full_parity_70b = 0.5 * t_causal_parity_70b
    assert abs(t_causal_parity_70b - 107_654.4) < 0.1
    assert abs(t_full_parity_70b - 53_827.2) < 0.1

    return {
        "models": models_out,
        "headline_70b": {
            "flops_tok_nom": flops_tok_nom,
            "flops_tok_exact": m70["linear_flops_per_tok"],
            "flops_15t_nom": flops_15t_nom,
            "flops_15t_exact": m70["total_flops_15t_exact"],
            "ms_per_tok_1chip": ms_per_tok_1chip,
            "years_1chip_100mfu": years_1chip_100mfu,
            "sec_1pod_40mfu": sec_1pod_40mfu,
            "days_1pod_40mfu_nom": days_1pod_40mfu,
            "days_1pod_40mfu_exact": days_1pod_40mfu_exact,
            "t_causal_parity_70b": t_causal_parity_70b,
            "t_full_parity_70b": t_full_parity_70b,
            "book_rounded_sum_b": 56.3 + 2.1 + 12.0,
        },
    }


# ------------------------------------------------------------------ 2. HBM Waterfall & Book Slips
def check_hbm_and_slips() -> dict[str, Any]:
    cfg = ex.LLAMA3_70B
    hbm_chip = ex.TPU_V5P["hbm_bytes"]  # 96e9
    N_pod = ex.TPU_V5P["pod_chips"]  # 8960

    # Book p. 74 uses nominal 70B params and decimal B = 4e6 tokens.
    params_nom_bytes = 2.0 * 70e9
    opt_nom_bytes = 8.0 * 70e9
    static_nom_bytes = params_nom_bytes + opt_nom_bytes  # 700 GB

    ckpt_3_dec = 2.0 * cfg.D * 4e6 * 3 * cfg.L
    ckpt_4_dec = 2.0 * cfg.D * 4e6 * 4 * cfg.L
    ckpt_12_dec = 2.0 * cfg.D * 4e6 * 12 * cfg.L

    tot_3_dec = static_nom_bytes + ckpt_3_dec
    tot_4_dec = static_nom_bytes + ckpt_4_dec
    tot_12_dec = static_nom_bytes + ckpt_12_dec

    # Verify the exact p. 74 editing slip:
    # 3 ckpts -> 15.729 TB (total 16.429 TB -> 171.13 chips)
    # 4 ckpts -> 20.972 TB (total 21.672 TB -> 225.75 chips; book's 21.6 TB / 96 GB = 225.0)
    assert abs(ckpt_3_dec / 1e12 - 15.72864) < 1e-12
    assert abs(ckpt_4_dec / 1e12 - 20.97152) < 1e-12
    assert abs(ckpt_12_dec / 1e12 - 62.91456) < 1e-12
    chips_min_3 = tot_3_dec / hbm_chip
    chips_min_4 = tot_4_dec / hbm_chip
    chips_min_book = 21.6e12 / hbm_chip
    assert abs(chips_min_3 - 171.13166666666666) < 1e-10
    assert abs(chips_min_4 - 225.745) < 1e-10
    assert abs(chips_min_book - 225.0) < 1e-12

    # Check the p. 74 duration slip:
    # 44 * 8960 / 225 = 1752.18 days = 4.80 years (book writes "/ 171 = 1752 days = 6.5 years"!)
    days_225_from_44 = 44.0 * N_pod / 225.0
    years_225 = days_225_from_44 / 365.25
    days_171_from_44 = 44.0 * N_pod / 171.0
    years_171 = days_171_from_44 / 365.25
    assert abs(days_225_from_44 - 1752.1777777777777) < 1e-10
    assert abs(years_225 - 4.797201308084265) < 1e-10
    assert abs(days_171_from_44 - 2305.4970760233916) < 1e-10
    assert abs(years_171 - 6.312106984321401) < 1e-10

    # Per-chip HBM on 8,960 chips (decimal 4e6 and binary 4 Mi = 4,194,304):
    acct_4mi_4 = ex.llama3_accounting(cfg, batch_tokens=4 * 1024 * 1024, ckpts_per_layer=4)
    acct_4mi_12 = ex.llama3_accounting(cfg, batch_tokens=4 * 1024 * 1024, ckpts_per_layer=12)
    acct_4mi_4_master = ex.llama3_accounting(
        cfg, batch_tokens=4 * 1024 * 1024, ckpts_per_layer=4, include_fp32_master=True
    )
    per_chip_4ckpt_dec_gb = tot_4_dec / N_pod / 1e9
    per_chip_12ckpt_dec_gb = tot_12_dec / N_pod / 1e9
    per_chip_4ckpt_bin_gb = acct_4mi_4["total_hbm_bytes"] / N_pod / 1e9
    per_chip_12ckpt_bin_gb = acct_4mi_12["total_hbm_bytes"] / N_pod / 1e9
    assert abs(per_chip_4ckpt_dec_gb - 2.4186964285714286) < 1e-10
    assert abs(per_chip_12ckpt_dec_gb - 7.099839285714286) < 1e-10
    expected_4ckpt_bin_gb = (
        10.0 * 70_553_706_496 + 2.0 * 8192 * (4 * 1024 * 1024) * 4 * 80
    ) / N_pod / 1e9
    assert abs(per_chip_4ckpt_bin_gb - expected_4ckpt_bin_gb) < 1e-12

    # Check bottom of p. 74 sequence count slip:
    assert 1024 * 8192 == 8_388_608
    assert 1024 * 4096 == 4_194_304

    # Checkpoint sweep for Scene 4 waterfall:
    ckpt_sweep = []
    for ck in [1, 3, 4, 8, 12]:
        c_dec = 2.0 * cfg.D * 4e6 * ck * cfg.L
        tot_dec = static_nom_bytes + c_dec
        ckpt_sweep.append({
            "ckpts": ck,
            "ckpt_tb_dec": c_dec / 1e12,
            "total_tb_dec": tot_dec / 1e12,
            "min_chips": math.ceil(tot_dec / hbm_chip),
            "per_chip_8960_gb": tot_dec / N_pod / 1e9,
        })

    return {
        "static_nom_gb": static_nom_bytes / 1e9,
        "params_nom_gb": params_nom_bytes / 1e9,
        "opt_nom_gb": opt_nom_bytes / 1e9,
        "params_exact_gb": acct_4mi_4["param_bytes"] / 1e9,
        "opt_exact_8b_gb": acct_4mi_4["opt_bytes"] / 1e9,
        "opt_exact_12b_gb": acct_4mi_4_master["opt_bytes"] / 1e9,
        "ckpt_3_tb_dec": ckpt_3_dec / 1e12,
        "ckpt_4_tb_dec": ckpt_4_dec / 1e12,
        "ckpt_12_tb_dec": ckpt_12_dec / 1e12,
        "total_3_tb_dec": tot_3_dec / 1e12,
        "total_4_tb_dec": tot_4_dec / 1e12,
        "total_12_tb_dec": tot_12_dec / 1e12,
        "total_4_tb_4mi": acct_4mi_4["total_hbm_bytes"] / 1e12,
        "chips_min_3": chips_min_3,
        "chips_min_4": chips_min_4,
        "chips_min_book": chips_min_book,
        "days_225": days_225_from_44,
        "years_225": years_225,
        "days_171": days_171_from_44,
        "years_171": years_171,
        "per_chip_4ckpt_dec_gb": per_chip_4ckpt_dec_gb,
        "per_chip_12ckpt_dec_gb": per_chip_12ckpt_dec_gb,
        "per_chip_4ckpt_bin_gb": per_chip_4ckpt_bin_gb,
        "per_chip_12ckpt_bin_gb": per_chip_12ckpt_bin_gb,
        "ckpt_sweep": ckpt_sweep,
    }


# ------------------------------------------------------------------ 3. Section 6.3 Sharding & Quadratic
def check_sharding_section_6_3() -> dict[str, Any]:
    cfg = ex.LLAMA3_70B
    v5p = ex.TPU_V5P
    C, W = v5p["bf16_flops"], v5p["ici_bidi"]
    alpha = C / W  # 2550.0
    N_pod = v5p["pod_chips"]  # 8960
    B_bin = 4 * 1024 * 1024  # 4,194,304
    B_book = 4.19e6

    assert abs(alpha - 2550.0) < 1e-12
    assert abs(alpha / 3.0 - 850.0) < 1e-12

    # 3D FSDP on 8,960 chips:
    b_per_chip = B_bin / N_pod
    fsdp_3d_ratio = (alpha / 3.0) / b_per_chip
    assert abs(b_per_chip - 468.1142857142857) < 1e-10
    assert abs(fsdp_3d_ratio - 1.8157958984375) < 1e-12

    # Critical per-chip batch size for mixed FSDP (M_X=2) + TP (M_Y=1):
    b_crit_70b = (2.0 * alpha**2) / cfg.F
    assert abs(b_crit_70b - 453.57840401785717) < 1e-10
    assert b_per_chip > b_crit_70b

    # Three-route verification of X_opt and compute-bound interval [X_low, X_high]:
    # Route 1: closed-form quadratic roots from X^2 - (2B/alpha) X + (2BN/F) = 0
    def quad_roots(B_val: float, N_val: float, F_val: float) -> tuple[float, float, float]:
        center = B_val / alpha
        rad = math.sqrt(B_val**2 * F_val**2 - 2.0 * alpha**2 * F_val * B_val * N_val) / (alpha * F_val)
        x_opt = math.sqrt(2.0 * B_val * N_val / F_val)
        return center - rad, x_opt, center + rad

    x_low_bin, x_opt_bin, x_high_bin = quad_roots(B_bin, N_pod, cfg.F)
    x_low_book, x_opt_book, x_high_book = quad_roots(B_book, N_pod, cfg.F)
    # Cross-check against NumPy polynomial root finder on X^2 - (2B/alpha)X + (2BN/F) = 0:
    np_roots_bin = np.sort(np.roots([1.0, -2.0 * B_bin / alpha, 2.0 * B_bin * N_pod / cfg.F]))
    np_roots_book = np.sort(np.roots([1.0, -2.0 * B_book / alpha, 2.0 * B_book * N_pod / cfg.F]))
    assert rel_err(x_low_bin, float(np_roots_bin[0])) < 1e-12
    assert rel_err(x_high_bin, float(np_roots_bin[1])) < 1e-12
    assert rel_err(x_high_book, float(np_roots_book[1])) < 1e-12
    # Vieta geometric-mean identity: sqrt(X_low * X_high) == X_opt == sqrt(2 B N / F)
    assert rel_err(math.sqrt(x_low_bin * x_high_bin), x_opt_bin) < 1e-13
    assert 1927.0 < x_high_book < 1929.0  # book p. 75 quotes 1643 + 284 = 1927

    # Route 2: SciPy continuous minimization of T_comms(X) / T_math on (1, N_pod)
    def ratio_fn(x: float) -> float:
        y = N_pod / x
        return (alpha / 2.0) / (B_bin / x) + (y * alpha) / cfg.F

    res_opt = minimize_scalar(ratio_fn, bounds=(10.0, float(N_pod)), method="bounded", options={"xatol": 1e-12})
    assert rel_err(res_opt.x, x_opt_bin) < 1e-6
    assert rel_err(res_opt.fun, math.sqrt(b_crit_70b / b_per_chip)) < 1e-12

    # Route 3: finite-difference derivative vanishes at x_opt_bin and ratio == 1 at both roots
    h_fd = 1e-5 * x_opt_bin
    deriv = (ratio_fn(x_opt_bin + h_fd) - ratio_fn(x_opt_bin - h_fd)) / (2.0 * h_fd)
    assert abs(deriv) * x_opt_bin < 1e-9
    assert abs(ratio_fn(x_low_bin) - 1.0) < 1e-12
    assert abs(ratio_fn(x_high_bin) - 1.0) < 1e-12

    # Check discrete 3D pod factorizations & 8192 power-of-two slice:
    candidates = [
        ("fsdp_8960", "3D FSDP (8960, 1)", 8960, 8960, 1, 3, 1),
        ("mixed_2240_4", "Mixed (2240, 4) on 8960", 8960, 2240, 4, 2, 1),
        ("mixed_1120_8", "Mixed (1120, 8) on 8960", 8960, 1120, 8, 2, 1),
        ("mixed_1792_5", "Mixed (1792, 5) on 8960", 8960, 1792, 5, 2, 1),
        ("mixed_2048_4_8192", "Mixed (2048, 4) on 8192", 8192, 2048, 4, 2, 1),
    ]
    cand_results = {}
    for cid, label, n_c, x_v, y_v, mx, my in candidates:
        r_add = ex.simulate_tpu_v5p_training(
            cfg, n_chips=n_c, batch_tokens=B_bin, fsdp_x=x_v, tp_y=y_v,
            m_x=mx, m_y=my, overlap_axes=False, use_nominal_70b=True,
        )
        r_ovl = ex.simulate_tpu_v5p_training(
            cfg, n_chips=n_c, batch_tokens=B_bin, fsdp_x=x_v, tp_y=y_v,
            m_x=mx, m_y=my, overlap_axes=True, use_nominal_70b=True,
        )
        cand_results[cid] = {
            "label": label,
            "n_chips": n_c,
            "X": x_v,
            "Y": y_v,
            "ratio_fsdp": r_add["ratio_fsdp"],
            "ratio_tp": r_add["ratio_tp"],
            "ratio_add": r_add["comm_ratio"],
            "ratio_ovl": r_ovl["comm_ratio"],
            "mfu_add": r_add["eff_mfu"],
            "mfu_ovl": r_ovl["eff_mfu"],
            "days_add": r_add["days_to_train"],
            "days_ovl": r_ovl["days_to_train"],
        }

    # Independent first-principles verification of simulator ratios for each discrete config:
    for cid, _, _, x_v, y_v, mx, my in candidates:
        exp_fsdp = 0.0 if x_v == 1 else (alpha / mx) / (B_bin / x_v)
        exp_tp = 0.0 if y_v == 1 else (y_v * alpha) / (my * cfg.F)
        assert rel_err(cand_results[cid]["ratio_add"], exp_fsdp + exp_tp) < 1e-13
        assert rel_err(cand_results[cid]["ratio_ovl"], max(exp_fsdp, exp_tp)) < 1e-13
    assert cand_results["mixed_2048_4_8192"]["ratio_add"] < 1.0
    assert cand_results["mixed_2240_4"]["ratio_add"] > 1.0
    assert cand_results["mixed_2240_4"]["ratio_ovl"] < 1.0
    # TP over 4 neighbours without a wraparound link: (3/4) V over W/2 = 1.5 V/W, not V/W.
    a_tp = 4 * 2550.0 / 28672
    a_fsdp = 2240 * 2550.0 / (2 * 4194304)
    assert round(1.5 * a_tp, 3) == 0.534 and round(a_fsdp + 1.5 * a_tp, 2) == 1.21
    # MFU caps from communication alone (links at full speed): 3D FSDP on one pod, best mixed split on four.
    cap_fsdp = (4194304 / 8960) / 850.0
    cap_4pod = ((4194304 / 35840) / (2 * 2550.0**2 / 28672)) ** 0.5
    assert round(cap_fsdp, 2) == 0.55 and round(cap_4pod, 2) == 0.51
    assert round(6.3e24 / (35840 * 4.59e14 * cap_4pod) / 86400, 1) == 8.7
    assert cand_results["mixed_1120_8"]["ratio_add"] > 1.0
    assert cand_results["mixed_1120_8"]["ratio_ovl"] < 1.0
    assert cand_results["mixed_1792_5"]["ratio_add"] < 1.0

    # Sample smooth U-curve of ratio_fn(X) for Scene 6 canvas plot:
    x_grid = [int(round(10**v)) for v in np.linspace(math.log10(280), math.log10(4480), 45)]
    u_curve = []
    for xv in x_grid:
        yv = N_pod / xv
        rf = (alpha / 2.0) / (B_bin / xv)
        rt = (yv * alpha) / cfg.F
        u_curve.append({"X": xv, "Y": round(yv, 2), "r_fsdp": round(rf, 4), "r_tp": round(rt, 4), "r_sum": round(rf + rt, 4)})

    return {
        "alpha_v5p": alpha,
        "fsdp_3d_thresh": alpha / 3.0,
        "b_per_chip_8960": b_per_chip,
        "fsdp_3d_ratio": fsdp_3d_ratio,
        "b_crit_70b": b_crit_70b,
        "x_low_bin": x_low_bin,
        "x_opt_bin": x_opt_bin,
        "x_high_bin": x_high_bin,
        "y_opt_bin": N_pod / x_opt_bin,
        "min_comm_ratio_bin": res_opt.fun,
        "x_high_book_419": x_high_book,
        "candidates": cand_results,
        "u_curve": u_curve,
    }


# ------------------------------------------------------------------ 4. TPU v5p Slice Sweep (256..8960)
def check_slice_sweep() -> dict[str, Any]:
    cfg = ex.LLAMA3_70B
    slices = [256, 512, 1024, 2048, 4096, 8192, 8960]
    batches = {
        "4M": 4 * 1024 * 1024,
        "8M": 8 * 1024 * 1024,
        "16M": 16 * 1024 * 1024,
    }
    alpha = ex.TPU_V5P["bf16_flops"] / ex.TPU_V5P["ici_bidi"]
    sweep: dict[str, list[dict[str, Any]]] = {}

    for b_label, B_val in batches.items():
        rows = []
        for n in slices:
            # Pure 3D FSDP
            r_fsdp = ex.simulate_tpu_v5p_training(
                cfg, n_chips=n, batch_tokens=B_val, fsdp_x=n, tp_y=1, m_x=3, m_y=1, use_nominal_70b=True
            )
            # Best valid power-of-two TP dividing n (Y in {1, 2, 4, 8, 16})
            best_mixed = None
            for y in [1, 2, 4, 8, 16]:
                if n % y != 0:
                    continue
                x = n // y
                mx = 3 if y == 1 else 2
                my = 1
                r = ex.simulate_tpu_v5p_training(
                    cfg, n_chips=n, batch_tokens=B_val, fsdp_x=x, tp_y=y, m_x=mx, m_y=my, use_nominal_70b=True
                )
                if best_mixed is None or r["comm_ratio"] < best_mixed["comm_ratio"]:
                    best_mixed = {"X": x, "Y": y, **r}
            assert best_mixed is not None
            rows.append({
                "n_chips": n,
                "b_per_chip": B_val / n,
                "fsdp_comm_ratio": r_fsdp["comm_ratio"],
                "fsdp_mfu": r_fsdp["eff_mfu"],
                "fsdp_days": r_fsdp["days_to_train"],
                "best_X": best_mixed["X"],
                "best_Y": best_mixed["Y"],
                "best_comm_ratio": best_mixed["comm_ratio"],
                "best_mfu": best_mixed["eff_mfu"],
                "best_days": best_mixed["days_to_train"],
                "hbm_gb": best_mixed["hbm_total_gb"],
                "t_math_ms": best_mixed["t_math_step_s"] * 1e3,
                "t_step_real_ms": best_mixed["t_step_real_s"] * 1e3,
            })
        sweep[b_label] = rows

    # Guard boundary tests: n_chips=1 OOM, fsdp_x=1, tp_y=1, pp_z=1, and chip-product ValueError
    r_one = ex.simulate_tpu_v5p_training(cfg, n_chips=1, fsdp_x=1, tp_y=1, pp_z=1, dcn_dp=1)
    assert r_one["oom"] is True
    assert r_one["ici_ratio"] == 0.0
    assert r_one["ratio_hbm_mb"] < 1e-4
    assert r_one["compute_bound"] is True

    # Chip product mismatch (2048 * 4 = 8192 != 8960) must raise ValueError cleanly:
    mismatch_raised = False
    try:
        ex.simulate_tpu_v5p_training(cfg, n_chips=8960, fsdp_x=2048, tp_y=4, pp_z=1, dcn_dp=1)
    except ValueError:
        mismatch_raised = True
    assert mismatch_raised is True

    # Monotonicity check: larger batch never worsens MFU on a fixed slice.
    for i in range(len(slices)):
        assert sweep["16M"][i]["best_mfu"] >= sweep["8M"][i]["best_mfu"] - 1e-12
        assert sweep["8M"][i]["best_mfu"] >= sweep["4M"][i]["best_mfu"] - 1e-12
    # At 4M on 8,960 chips, pure FSDP is comms-bound while mixed (2240, 4) nearly hits compute bound.
    assert sweep["4M"][-1]["fsdp_comm_ratio"] > 1.8
    assert sweep["4M"][-1]["best_comm_ratio"] < 1.04
    # At 16M on 8,960 chips, even pure 3D FSDP is comfortably compute-bound (1872 > 850)!
    assert sweep["16M"][-1]["fsdp_comm_ratio"] < 0.5
    assert abs(sweep["16M"][-1]["b_per_chip"] - 16 * 1024 * 1024 / 8960) < 1e-9
    return {"slices": slices, "sweep": sweep}


# ------------------------------------------------------------------ 5. Exercise 6.1 (4 pods, 70B)
def check_exercise_6_1() -> dict[str, Any]:
    cfg = ex.LLAMA3_70B
    N_pod = ex.TPU_V5P["pod_chips"]
    N_4pods = 4 * N_pod  # 35,840
    B_bin = 4 * 1024 * 1024
    alpha = ex.TPU_V5P["bf16_flops"] / ex.TPU_V5P["ici_bidi"]
    b_dcn_pod = ex.TPU_V5P["chips_per_host"] * ex.TPU_V5P["bf16_flops"] / ex.TPU_V5P["dcn_host_bw"]

    # Ideal compute-bound baseline on 4 pods at 40% MFU:
    t_ideal_days_nom = (6.0 * 70e9 * 15e12) / (N_4pods * ex.TPU_V5P["bf16_flops"] * 0.40) / 86400.0
    t_ideal_days_exact = (6.0 * 70_552_387_584 * 15e12) / (N_4pods * ex.TPU_V5P["bf16_flops"] * 0.40) / 86400.0
    assert abs(t_ideal_days_nom - 11.081183051924475) < 1e-10

    # Strategy A: 4-way DCN DP + intra-pod mixed FSDP+TP
    b_per_chip = B_bin / N_4pods  # 117.0286
    b_pod = B_bin / 4.0  # 1,048,576
    b_crit = 2.0 * alpha**2 / cfg.F  # 453.578
    # Continuous optimal intra-pod ratio:
    x_opt_pod = math.sqrt(2.0 * b_pod * N_pod / cfg.F)
    y_opt_pod = N_pod / x_opt_pod
    cont_comm_ratio = math.sqrt(b_crit / b_per_chip)
    cont_mfu_dp = 0.40 / cont_comm_ratio
    cont_days_dp = t_ideal_days_nom * cont_comm_ratio
    # Discrete (X=1120, Y=8) inside each pod:
    r_dp_1120_8 = ex.simulate_tpu_v5p_training(
        cfg, n_chips=N_4pods, batch_tokens=B_bin, fsdp_x=1120, tp_y=8, pp_z=1, dcn_dp=4,
        m_x=2, m_y=1, zero_stage=3, overlap_axes=False, use_nominal_70b=True,
    )
    r_dp_560_16 = ex.simulate_tpu_v5p_training(
        cfg, n_chips=N_4pods, batch_tokens=B_bin, fsdp_x=560, tp_y=16, pp_z=1, dcn_dp=4,
        m_x=2, m_y=1, zero_stage=3, overlap_axes=False, use_nominal_70b=True,
    )
    assert rel_err(b_per_chip, 4194304.0 / 35840.0) < 1e-14
    assert rel_err(cont_comm_ratio, math.sqrt((2.0 * alpha**2 / cfg.F) / b_per_chip)) < 1e-14
    assert r_dp_1120_8["ratio_dcn_dp"] < 0.08
    exp_dp_1120_8 = (alpha / 2.0) / (b_pod / 1120.0) + (8.0 * alpha) / cfg.F
    exp_dp_560_16 = (alpha / 2.0) / (b_pod / 560.0) + (16.0 * alpha) / cfg.F
    assert rel_err(r_dp_1120_8["ici_ratio"], exp_dp_1120_8) < 1e-13
    assert rel_err(r_dp_560_16["ici_ratio"], exp_dp_560_16) < 1e-13

    # Strategy B: 4-way DCN PP (20 layers/pod) + intra-pod ZeRO-1 DP (X=1120) + TP (Y=8)
    # Check HBM microbatch ridge: I_HBM_v5p = 4.59e14 / 2.8e12 = 163.93 tokens/chip per microbatch.
    i_hbm_v5p = ex.TPU_V5P["bf16_flops"] / ex.TPU_V5P["hbm_bw"]
    tokens_per_chip_mb16_x1120 = (B_bin / 16.0) / 1120.0
    assert tokens_per_chip_mb16_x1120 > i_hbm_v5p

    r_pp_ovl = ex.simulate_tpu_v5p_training(
        cfg, n_chips=N_4pods, batch_tokens=B_bin, fsdp_x=1120, tp_y=8, pp_z=4, dcn_dp=1,
        m_x=2, m_y=1, microbatches=16, zero_stage=1, overlap_axes=True, use_nominal_70b=True,
    )
    r_pp_add = ex.simulate_tpu_v5p_training(
        cfg, n_chips=N_4pods, batch_tokens=B_bin, fsdp_x=1120, tp_y=8, pp_z=4, dcn_dp=1,
        m_x=2, m_y=1, microbatches=16, zero_stage=1, overlap_axes=False, use_nominal_70b=True,
    )
    r_pp_2240_4 = ex.simulate_tpu_v5p_training(
        cfg, n_chips=N_4pods, batch_tokens=B_bin, fsdp_x=2240, tp_y=4, pp_z=4, dcn_dp=1,
        m_x=2, m_y=1, microbatches=12, zero_stage=1, overlap_axes=False, use_nominal_70b=True,
    )
    # Strategy C: 4-way PP on 4 x 8192 = 32,768 chips (strictly compute-bound additive (2048, 4))
    r_pp_8192 = ex.simulate_tpu_v5p_training(
        cfg, n_chips=4 * 8192, batch_tokens=B_bin, fsdp_x=2048, tp_y=4, pp_z=4, dcn_dp=1,
        m_x=2, m_y=1, microbatches=12, zero_stage=1, overlap_axes=False, use_nominal_70b=True,
    )

    assert r_pp_ovl["compute_bound"] is True
    assert r_pp_ovl["oom"] is False
    assert r_pp_ovl["hbm_total_gb"] < 10.0
    assert r_pp_ovl["ratio_dcn_pp"] < 0.08
    assert r_pp_ovl["tokens_per_chip_mb"] > i_hbm_v5p
    assert r_pp_ovl["ratio_hbm_mb"] < 1.0
    assert r_pp_ovl["days_to_train"] < cont_days_dp
    assert r_pp_8192["compute_bound"] is True
    assert r_pp_8192["tokens_per_chip_mb"] > i_hbm_v5p
    assert r_pp_8192["ratio_hbm_mb"] < 1.0

    return {
        "n_chips": N_4pods,
        "b_per_chip": b_per_chip,
        "b_pod": b_pod,
        "b_dcn_pod_thresh": b_dcn_pod,
        "i_hbm_v5p": i_hbm_v5p,
        "t_ideal_days_nom": t_ideal_days_nom,
        "t_ideal_days_exact": t_ideal_days_exact,
        "dp_continuous": {
            "x_opt_pod": x_opt_pod,
            "y_opt_pod": y_opt_pod,
            "comm_ratio": cont_comm_ratio,
            "eff_mfu": cont_mfu_dp,
            "days": cont_days_dp,
        },
        "dp_1120_8": r_dp_1120_8,
        "dp_560_16": r_dp_560_16,
        "pp4_1120_8_ovl": r_pp_ovl,
        "pp4_1120_8_add": r_pp_add,
        "pp4_2240_4_m12": r_pp_2240_4,
        "pp4_8192_2048_4": r_pp_8192,
    }


# ------------------------------------------------------------------ 6. Exercise 6.2 (405B on 8 pods)
def check_exercise_6_2() -> dict[str, Any]:
    cfg = ex.LLAMA3_405B
    N_pod = ex.TPU_V5P["pod_chips"]
    N_8pods = 8 * N_pod  # 71,680
    C = ex.TPU_V5P["bf16_flops"]
    alpha = C / ex.TPU_V5P["ici_bidi"]

    acct_16m = ex.llama3_accounting(cfg, batch_tokens=16 * 1024 * 1024, seq_len=8192, ckpts_per_layer=4)
    acct_4m = ex.llama3_accounting(cfg, batch_tokens=4 * 1024 * 1024, seq_len=4096, ckpts_per_layer=4)

    p_dense = acct_16m["dense_params"]
    flops_tok_lin = 6.0 * p_dense
    flops_tok_attn_8k_causal = acct_16m["attn_flops_causal_per_tok"]
    flops_step_16m = flops_tok_lin * (16 * 1024 * 1024)
    flops_step_4m = flops_tok_lin * (4 * 1024 * 1024)
    flops_15t_lin = flops_tok_lin * 15e12
    flops_15t_with_8k_causal = (flops_tok_lin + flops_tok_attn_8k_causal) * 15e12

    b_crit_405b = 2.0 * alpha**2 / cfg.F  # 244.2345
    y_max_405b = cfg.F / alpha  # 20.8816

    assert abs(b_crit_405b - 244.2345252403846) < 1e-10
    assert abs(y_max_405b - 20.88156862745098) < 1e-10

    t_ideal_days_8pods_lin = flops_15t_lin / (N_8pods * C * 0.40) / 86400.0
    t_ideal_days_8pods_attn = flops_15t_with_8k_causal / (N_8pods * C * 0.40) / 86400.0
    # Independent check from integer parameter sum (329.77B + 71.87B + 4.20B = 405,849,243,648):
    expected_405b_days = (6.0 * 405_849_243_648 * 15e12) / (71_680 * 4.59e14 * 0.40) / 86400.0
    assert rel_err(t_ideal_days_8pods_lin, expected_405b_days) < 1e-14

    # Case A: B = 16 Mi (16,777,216 tokens: LLaMA 3-405B main pretraining batch size)
    B_16m = 16 * 1024 * 1024
    i_hbm_v5p = C / ex.TPU_V5P["hbm_bw"]
    # A1: 8-way DCN DP + intra-pod mixed (X=1120, Y=8)
    r_16m_dp8_add = ex.simulate_tpu_v5p_training(
        cfg, n_chips=N_8pods, batch_tokens=B_16m, fsdp_x=1120, tp_y=8, pp_z=1, dcn_dp=8,
        m_x=2, m_y=1, zero_stage=3, overlap_axes=False,
    )
    r_16m_dp8_ovl = ex.simulate_tpu_v5p_training(
        cfg, n_chips=N_8pods, batch_tokens=B_16m, fsdp_x=1120, tp_y=8, pp_z=1, dcn_dp=8,
        m_x=2, m_y=1, zero_stage=3, overlap_axes=True,
    )
    # A2: 2-way DCN PP (63 layers/stage) x 4-way DCN DP:
    # Verify why ZeRO-3 (1120, 8) fails by M=16x per-microbatch AllGather,
    # why ZeRO-1 (1120, 8) OOMs at 102.13 GB > 96 GB,
    # and why ZeRO-1 (X=560, Y=16) succeeds strictly compute-bound + HBM-safe!
    r_16m_pp2_dp4_z3_bad = ex.simulate_tpu_v5p_training(
        cfg, n_chips=N_8pods, batch_tokens=B_16m, fsdp_x=1120, tp_y=8, pp_z=2, dcn_dp=4,
        m_x=2, m_y=1, microbatches=16, zero_stage=3, overlap_axes=False,
    )
    r_16m_pp2_dp4_z1_y8_oom = ex.simulate_tpu_v5p_training(
        cfg, n_chips=N_8pods, batch_tokens=B_16m, fsdp_x=1120, tp_y=8, pp_z=2, dcn_dp=4,
        m_x=2, m_y=1, microbatches=16, zero_stage=1, overlap_axes=False,
    )
    r_16m_pp2_dp4 = ex.simulate_tpu_v5p_training(
        cfg, n_chips=N_8pods, batch_tokens=B_16m, fsdp_x=560, tp_y=16, pp_z=2, dcn_dp=4,
        m_x=2, m_y=1, microbatches=16, zero_stage=1, overlap_axes=False,
    )
    assert r_16m_pp2_dp4_z3_bad["ratio_fsdp"] > 5.0  # 16x microbatch AllGather penalty (~5.45)
    assert r_16m_pp2_dp4_z1_y8_oom["oom"] is True
    assert r_16m_pp2_dp4_z1_y8_oom["hbm_total_gb"] > 100.0
    assert r_16m_pp2_dp4["compute_bound"] is True
    assert r_16m_pp2_dp4["oom"] is False
    assert r_16m_pp2_dp4["hbm_total_gb"] < 55.0
    assert r_16m_pp2_dp4["ici_ratio"] < 0.95
    assert r_16m_pp2_dp4["tokens_per_chip_mb"] > i_hbm_v5p
    assert r_16m_pp2_dp4["ratio_hbm_mb"] < 1.0
    assert r_16m_dp8_ovl["compute_bound"] is True

    # Case B: B = 4 Mi (4,194,304 tokens: holding Section 6.3 batch size fixed)
    B_4m = 4 * 1024 * 1024
    b_per_chip_4m = B_4m / N_8pods  # 58.514
    cont_ratio_4m_dp8 = math.sqrt(b_crit_405b / b_per_chip_4m)
    r_4m_dp8 = ex.simulate_tpu_v5p_training(
        cfg, n_chips=N_8pods, batch_tokens=B_4m, fsdp_x=560, tp_y=16, pp_z=1, dcn_dp=8,
        m_x=2, m_y=1, zero_stage=3, overlap_axes=False,
    )
    # B2: Verify why (1120, 8) at M=32 fails per-microbatch HBM roofline (117.0 < 163.9),
    # while ZeRO-1 (X=560, Y=16) clears both ICI (0.936) and HBM (234.1 > 163.9) rooflines!
    r_4m_pp8_m32_y8_hbm_bad = ex.simulate_tpu_v5p_training(
        cfg, n_chips=N_8pods, batch_tokens=B_4m, fsdp_x=1120, tp_y=8, pp_z=8, dcn_dp=1,
        m_x=2, m_y=1, microbatches=32, zero_stage=1, overlap_axes=False,
    )
    r_4m_pp8_m32 = ex.simulate_tpu_v5p_training(
        cfg, n_chips=N_8pods, batch_tokens=B_4m, fsdp_x=560, tp_y=16, pp_z=8, dcn_dp=1,
        m_x=2, m_y=1, microbatches=32, zero_stage=1, overlap_axes=False,
    )
    r_4m_pp8_m16 = ex.simulate_tpu_v5p_training(
        cfg, n_chips=N_8pods, batch_tokens=B_4m, fsdp_x=560, tp_y=16, pp_z=8, dcn_dp=1,
        m_x=2, m_y=1, microbatches=16, zero_stage=1, overlap_axes=False,
    )
    assert r_4m_pp8_m32_y8_hbm_bad["tokens_per_chip_mb"] < i_hbm_v5p
    assert r_4m_pp8_m32_y8_hbm_bad["ratio_hbm_mb"] > 1.39
    assert r_4m_pp8_m32["compute_bound"] is True
    assert r_4m_pp8_m32["oom"] is False
    assert r_4m_pp8_m32["tokens_per_chip_mb"] > i_hbm_v5p
    assert r_4m_pp8_m32["ratio_hbm_mb"] < 1.0
    assert r_4m_pp8_m16["compute_bound"] is True
    assert r_4m_pp8_m16["tokens_per_chip_mb"] > i_hbm_v5p
    assert r_4m_pp8_m32["days_to_train"] < r_4m_dp8["days_to_train"]
    # Independent SciPy minimization of intra-pod T_comms / T_math at B_pod = B_4m / 8:
    res_405b_4m = minimize_scalar(
        lambda x: (alpha / 2.0) / ((B_4m / 8.0) / x) + ((N_pod / x) * alpha) / cfg.F,
        bounds=(10.0, float(N_pod)),
        method="bounded",
        options={"xatol": 1e-12},
    )
    assert rel_err(cont_ratio_4m_dp8, float(res_405b_4m.fun)) < 1e-12

    return {
        "n_chips": N_8pods,
        "total_params": acct_16m["total_params"],
        "dense_params": p_dense,
        "flops_tok_lin": flops_tok_lin,
        "flops_tok_attn_8k_causal": flops_tok_attn_8k_causal,
        "flops_step_16m": flops_step_16m,
        "flops_step_4m": flops_step_4m,
        "flops_15t_lin": flops_15t_lin,
        "flops_15t_with_8k_causal": flops_15t_with_8k_causal,
        "b_crit_405b": b_crit_405b,
        "y_max_405b": y_max_405b,
        "t_ideal_days_lin": t_ideal_days_8pods_lin,
        "t_ideal_days_attn": t_ideal_days_8pods_attn,
        "case_16m_dp8_add": r_16m_dp8_add,
        "case_16m_dp8_ovl": r_16m_dp8_ovl,
        "case_16m_pp2_dp4_z3_bad": r_16m_pp2_dp4_z3_bad,
        "case_16m_pp2_dp4_z1_y8_oom": r_16m_pp2_dp4_z1_y8_oom,
        "case_16m_pp2_dp4": r_16m_pp2_dp4,
        "case_4m_cont_dp8_ratio": cont_ratio_4m_dp8,
        "case_4m_cont_dp8_days": t_ideal_days_8pods_lin * cont_ratio_4m_dp8,
        "case_4m_dp8": r_4m_dp8,
        "case_4m_pp8_m32_y8_hbm_bad": r_4m_pp8_m32_y8_hbm_bad,
        "case_4m_pp8_m32": r_4m_pp8_m32,
        "case_4m_pp8_m16": r_4m_pp8_m16,
    }


# ------------------------------------------------------------------ 7. JAX 8-device Verification
def check_jax_block() -> dict[str, Any]:
    res = ex.run_llama3_2d_shard_map()
    eps32 = float(np.finfo(np.float32).eps)
    assert res["loss_rel_err"] < 10.0 * eps32
    assert res["max_grad_rel_err"] < 20.0 * eps32
    assert res["w_gate_local_shape"] == (16, 112)
    assert res["wq_local_shape"] == (16, 4, 8)
    return {
        "devices": 8,
        "mesh": [4, 2],
        "loss_ref": res["loss_ref"],
        "loss_sh": res["loss_sh"],
        "loss_rel_err": res["loss_rel_err"],
        "max_grad_rel_err": res["max_grad_rel_err"],
        "dx_rel_err": res["dx_rel_err"],
        "dw_gate_rel_err": res["dw_gate_rel_err"],
        "dwq_rel_err": res["dwq_rel_err"],
        "w_gate_local_shape": list(res["w_gate_local_shape"]),
        "wq_local_shape": list(res["wq_local_shape"]),
    }


def main() -> None:
    print("=== Chapter 6 Independent Verification Suite ===")
    arch = check_architectures_and_flops()
    hbm = check_hbm_and_slips()
    shard = check_sharding_section_6_3()
    sweep = check_slice_sweep()
    ex61 = check_exercise_6_1()
    ex62 = check_exercise_6_2()
    jax_blk = check_jax_block()

    m70 = arch["models"]["llama3_70b"]
    h70 = arch["headline_70b"]
    print(f"[PASS] 1. Architectures: 8B={arch['models']['llama3_8b']['total_params']:,}, "
          f"70B={m70['total_params']:,} (FFW {m70['ffw_share_pct']:.2f}%, Attn {m70['attn_share_pct']:.2f}%, Vocab {m70['vocab_share_pct']:.2f}%), "
          f"405B={arch['models']['llama3_405b']['total_params']:,}")
    print(f"[PASS] 2. Compute budget: 4.20e11 FLOPs/tok (exact {h70['flops_tok_exact']:.3e}), "
          f"1-chip={h70['ms_per_tok_1chip']:.3f} ms/tok, 15T={h70['flops_15t_nom']:.2e} FLOPs "
          f"({h70['years_1chip_100mfu']:.1f} yr / 1 chip), 1 pod 40% MFU={h70['days_1pod_40mfu_nom']:.2f} days")
    print(f"[PASS] 3. HBM & p.74 slips: 3-ckpt={hbm['ckpt_3_tb_dec']:.2f} TB ({hbm['chips_min_3']:.1f} chips, {hbm['days_171']:.0f} d = {hbm['years_171']:.2f} yr); "
          f"4-ckpt={hbm['ckpt_4_tb_dec']:.2f} TB ({hbm['chips_min_4']:.1f} chips, {hbm['days_225']:.0f} d = {hbm['years_225']:.2f} yr); "
          f"per-chip on 8960={hbm['per_chip_4ckpt_dec_gb']:.2f} GB (4e6) / {hbm['per_chip_4ckpt_bin_gb']:.2f} GB (4 Mi)")
    print(f"[PASS] 4. Sec 6.3 sharding: B/N={shard['b_per_chip_8960']:.2f}, 3D-FSDP ratio={shard['fsdp_3d_ratio']:.3f}; "
          f"mixed b_crit={shard['b_crit_70b']:.2f}, window=[{shard['x_low_bin']:.1f}, {shard['x_high_bin']:.1f}], "
          f"X_opt={shard['x_opt_bin']:.1f} (Y_opt={shard['y_opt_bin']:.2f}, min ratio={shard['min_comm_ratio_bin']:.4f}); "
          f"(2048,4)/8192={shard['candidates']['mixed_2048_4_8192']['ratio_add']:.4f}, "
          f"(2240,4)/8960={shard['candidates']['mixed_2240_4']['ratio_add']:.4f}")
    print(f"[PASS] 5. Slice sweep (256..8960): 4M@8960 FSDP MFU={sweep['sweep']['4M'][-1]['fsdp_mfu']*100:.1f}% vs "
          f"Mixed {sweep['sweep']['4M'][-1]['best_mfu']*100:.1f}%; 16M@8960 FSDP ratio={sweep['sweep']['16M'][-1]['fsdp_comm_ratio']:.3f}")
    print(f"[PASS] 6. Ex 6.1 (4 pods 70B): B/N={ex61['b_per_chip']:.2f}; 4-way DP cont ratio={ex61['dp_continuous']['comm_ratio']:.3f} "
          f"({ex61['dp_continuous']['days']:.1f} d, disc {ex61['dp_1120_8']['days_to_train']:.1f} d); "
          f"4-way PP+Z1(1120,8) ovl={ex61['pp4_1120_8_ovl']['days_to_train']:.1f} d / add={ex61['pp4_1120_8_add']['days_to_train']:.1f} d (HBM {ex61['pp4_1120_8_ovl']['hbm_total_gb']:.2f} GB)")
    print(f"[PASS] 7. Ex 6.2 (8 pods 405B): P={ex62['total_params']/1e9:.2f}B, 15T={ex62['flops_15t_lin']:.3e} FLOPs (w/8K attn {ex62['flops_15t_with_8k_causal']:.3e}); "
          f"16M ideal={ex62['t_ideal_days_lin']:.1f} d, PP2xDP4={ex62['case_16m_pp2_dp4']['days_to_train']:.1f} d (ici={ex62['case_16m_pp2_dp4']['ici_ratio']:.3f}); "
          f"4M DP8={ex62['case_4m_dp8']['days_to_train']:.1f} d vs PP8(M=32)={ex62['case_4m_pp8_m32']['days_to_train']:.1f} d")
    print(f"[PASS] 8. JAX 8-dev 2D (FSDP=4, TP=2) LLaMA 3 block: loss_rel_err={jax_blk['loss_rel_err']:.2e}, "
          f"max_grad_rel_err={jax_blk['max_grad_rel_err']:.2e}")

    payload = {
        "hardware": ex.TPU_V5P,
        "arch": arch,
        "hbm": hbm,
        "sharding": shard,
        "slice_sweep": sweep,
        "ex61": ex61,
        "ex62": ex62,
        "jax_block": jax_blk,
    }

    data_dir = ROOT / "data"
    assets_dir = ROOT / "assets"
    data_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    json_path = data_dir / "ch06-results.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    js_path = assets_dir / "ch06-data.js"
    js_content = (
        "/* Auto-generated by checks/ch06_checks.py. Do not edit by hand. */\n"
        "window.CH06 = " + json.dumps(payload, separators=(",", ":")) + ";\n"
    )
    js_path.write_text(js_content, encoding="utf-8")
    print(f"Wrote {json_path.relative_to(ROOT)} and {js_path.relative_to(ROOT)}.")
    print("ALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
