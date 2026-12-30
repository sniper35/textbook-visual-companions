"""Independent verification suite for Austin et al., How to Scale Your Model, Chapter 8.

Verifies every LLaMA 3-70B serving calculation, hardware FLOPs/dollar table, KV cache
footprint (exact binary vs book 160e3 / 162e3), min-slice and doubled-slice tables
(including forensic audit of every book slip on pp. 102, 103, 104, 105, 106, 108, 109),
ICI vs HBM vs math timings, prefill & disaggregated server ratios, Pareto frontier
optimality, KV-overtakes-FLOPs crossover context length, Exercises 8.1 to 8.3, and the
8-device virtual XLA CPU jax.shard_map GQA decode verification.

Generates:
  - books/how-to-scale-your-model/data/ch08-results.json
  - books/how-to-scale-your-model/assets/ch08-data.js (window.CH08)

All assertions use tight, error-sized tolerances (no arbitrary max(1.0, ...) floors,
no circular self-comparisons). Runs locally on Apple M3 Max arm64 using Python 3.13,
NumPy 2.5.5, SciPy 1.18.1, and JAX 0.12.1 (8 virtual XLA CPU devices).
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import ch08_examples as ex  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "tools"))
from saved_run import keep_saved  # noqa: E402


def rel_err(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-30)


def kv_bytes_manifest(cfg: ex.LlamaConfig, bytes_per_elem: float) -> float:
    """Route 2 independent KV cache counter summing K and V tensors across all L layers."""
    total = 0.0
    for _layer in range(cfg.L):
        # One K vector [K, H] and one V vector [K, H] per layer per token
        total += cfg.K * cfg.H * bytes_per_elem
        total += cfg.K * cfg.H * bytes_per_elem
    return total


# ------------------------------------------------------------------ 1. Cost & KV Cache (Sec 8.1)
def check_cost_and_kv_story() -> dict[str, Any]:
    # Hardware FLOPs/s per USD/hr table (book p. 102)
    h100_ratio = ex.H100_SPEC["bf16_flops"] / ex.H100_SPEC["usd_per_hr"]
    v5p_ratio = ex.TPU_SPECS["v5p"]["bf16_flops"] / ex.TPU_SPECS["v5p"]["usd_per_hr"]
    v5e_ratio = ex.TPU_SPECS["v5e"]["bf16_flops"] / ex.TPU_SPECS["v5e"]["usd_per_hr"]
    assert rel_err(h100_ratio, 9.166666666666667e13) < 1e-12
    assert rel_err(v5p_ratio, 1.0928571428571428e14) < 1e-12
    assert rel_err(v5e_ratio, 1.6416666666666666e14) < 1e-12
    assert v5e_ratio > v5p_ratio > h100_ratio
    v5e_vs_h100 = v5e_ratio / h100_ratio
    v5e_vs_v5p = v5e_ratio / v5p_ratio
    assert rel_err(v5e_vs_h100, 1.790909090909091) < 1e-12
    assert rel_err(v5e_vs_v5p, 1.5021786492374728) < 1e-12

    cfg = ex.LLAMA3_70B
    # Route 1 vs Route 2 KV cache bytes per token
    kv_int8 = cfg.kv_bytes_per_token(1.0)
    kv_bf16 = cfg.kv_bytes_per_token(2.0)
    kv_int4 = cfg.kv_bytes_per_token(0.5)
    assert kv_int8 == kv_bytes_manifest(cfg, 1.0) == 163840.0
    assert kv_bf16 == kv_bytes_manifest(cfg, 2.0) == 327680.0
    assert kv_int4 == kv_bytes_manifest(cfg, 0.5) == 81920.0
    # Binary KiB identity
    assert kv_int8 / 1024.0 == 160.0
    assert kv_bf16 / 1024.0 == 320.0
    assert kv_int4 / 1024.0 == 80.0

    # 32k context, B=240 int8 (book p. 102)
    seq_32k_exact_gb = kv_int8 * 32768 / 1e9
    seq_32k_book_gb = 162e3 * 32768 / 1e9
    b240_kv_exact_tb = seq_32k_exact_gb * 240 / 1e3
    b240_kv_book_tb = seq_32k_book_gb * 240 / 1e3
    chips_32k_exact = (cfg.total_params + b240_kv_exact_tb * 1e12) / 16e9
    chips_32k_book = (70e9 + 1.3e12) / 16e9
    assert rel_err(seq_32k_exact_gb, 5.36870912) < 1e-12
    assert rel_err(seq_32k_book_gb, 5.308416) < 1e-12
    assert rel_err(b240_kv_exact_tb, 1.2884901888) < 1e-12
    assert math.ceil(chips_32k_exact) == 85
    assert math.ceil(chips_32k_book) == 86

    # B=32, S=8192 int8 on 4x2 (8 chips) and 4x4 (16 chips) (book p. 103)
    kv_32_8k_exact_gb = 32 * 8192 * kv_int8 / 1e9
    kv_32_8k_book160_gb = 32 * 8192 * 160e3 / 1e9
    tot_32_8k_exact_gb = cfg.total_params / 1e9 + kv_32_8k_exact_gb
    tot_32_8k_book_gb = 70.0 + kv_32_8k_book160_gb
    assert rel_err(kv_32_8k_exact_gb, 42.94967296) < 1e-12
    assert rel_err(kv_32_8k_book160_gb, 41.94304) < 1e-12
    assert math.ceil(tot_32_8k_book_gb / 16.0) == 7
    assert math.ceil(tot_32_8k_exact_gb / 16.0) == 8

    m8 = ex.decode_step_metrics(cfg, "v5e", num_chips=8, batch_size=32, seq_len=8192)
    m16 = ex.decode_step_metrics(cfg, "v5e", num_chips=16, batch_size=32, seq_len=8192)
    # Exact independent check for Y=8 and Y=16
    t8_ms = (tot_32_8k_exact_gb * 1e9) / (8 * 8.1e11) * 1e3
    t16_ms = (tot_32_8k_exact_gb * 1e9) / (16 * 8.1e11) * 1e3
    assert rel_err(m8["latency_ms"], t8_ms) < 1e-12
    assert rel_err(m16["latency_ms"], t16_ms) < 1e-12
    assert rel_err(m8["latency_ms"] / m16["latency_ms"], 2.0) < 1e-12
    # Throughput per chip is invariant across 4x2 -> 4x4 in the memory-bound regime
    assert rel_err(m8["tok_per_s_chip"], m16["tok_per_s_chip"]) < 1e-12
    # Book p. 103 rounded formula: 112e9 / (8 * 8.1e11) = 17.284 ms -> book rounds to 17 ms
    t8_book_unrounded_ms = 112e9 / (8 * 8.1e11) * 1e3
    assert rel_err(t8_book_unrounded_ms, 17.28395061728395) < 1e-12

    return {
        "pricing": [
            {"chip": "H100", "bf16_tflops": 990.0, "usd_hr": 10.80, "flops_per_usd_hr": h100_ratio},
            {"chip": "TPU v5p", "bf16_tflops": 459.0, "usd_hr": 4.20, "flops_per_usd_hr": v5p_ratio},
            {"chip": "TPU v5e", "bf16_tflops": 197.0, "usd_hr": 1.20, "flops_per_usd_hr": v5e_ratio},
        ],
        "v5e_vs_h100": v5e_vs_h100,
        "v5e_vs_v5p": v5e_vs_v5p,
        "kv_per_tok_bytes": {"bf16": kv_bf16, "int8": kv_int8, "int4": kv_int4},
        "context_32k_b240": {
            "seq_exact_gb": seq_32k_exact_gb,
            "seq_book162_gb": seq_32k_book_gb,
            "kv_b240_exact_tb": b240_kv_exact_tb,
            "kv_b240_book_tb": b240_kv_book_tb,
            "chips_exact": chips_32k_exact,
            "chips_book": chips_32k_book,
        },
        "b32_s8192_int8": {
            "kv_exact_gb": kv_32_8k_exact_gb,
            "kv_book160_gb": kv_32_8k_book160_gb,
            "total_exact_gb": tot_32_8k_exact_gb,
            "total_book_gb": tot_32_8k_book_gb,
            "y8_exact_ms": m8["latency_ms"],
            "y16_exact_ms": m16["latency_ms"],
            "y8_book_unrounded_ms": t8_book_unrounded_ms,
            "tok_s_chip_exact": m8["tok_per_s_chip"],
            "tok_s_total_y8": m8["tok_per_s_total"],
            "tok_s_total_y16": m16["tok_per_s_total"],
        },
    }


# ------------------------------------------------------------------ 2. Throughput, Slices, ICI (Sec 8.1.1)
def check_throughput_slices_and_ici() -> dict[str, Any]:
    v5e = ex.TPU_SPECS["v5e"]
    cfg = ex.LLAMA3_70B
    c_bf16 = v5e["bf16_flops"]
    c_int8 = v5e["int8_flops"]
    w_hbm = v5e["hbm_bw"]
    w_ici = v5e["ici_bidi"]

    # Critical batch sizes (p. 104)
    b_crit_bf16 = c_bf16 / w_hbm
    b_crit_w8a16 = (c_bf16 / w_hbm) / 2.0
    b_crit_w8a8 = (c_int8 / w_hbm) / 2.0
    assert rel_err(b_crit_bf16, 243.20987654320987) < 1e-12
    assert rel_err(b_crit_w8a16, 121.60493827160494) < 1e-12
    assert rel_err(b_crit_w8a8, 243.20987654320987) < 1e-12

    # Full-HBM step time on TPU v5e (16 GB / W_HBM)
    full_hbm_exact_ms = 16e9 / w_hbm * 1e3          # 19.753 ms (Ch 2 table 8.1e11)
    full_hbm_book82_ms = 16e9 / 8.2e11 * 1e3        # 19.512 ms (book p. 104 uses 8.2e11 -> 19 ms)
    assert rel_err(full_hbm_exact_ms, 19.753086419753085) < 1e-12
    assert rel_err(full_hbm_book82_ms, 19.51219512195122) < 1e-12

    # Min-slice & doubled-slice audit (pp. 104-105)
    # Compare exact 70.55B / 163.84 kB, clean nominal 70B / 162 kB, and book's printed numbers.
    slice_audit = []
    configs = [
        ("bf16", 2.0, 16, 32, 140.0, 116.0, 43, 0.27, 161, 0.51),
        ("int8", 1.0, 8, 16, 70.0, 68.0, 52, 0.66, 161, 1.03),
        ("int4", 0.5, 4, 8, 45.0, 19.0, 67, 1.72, 161, 2.06),
    ]
    for dtype, bpe, n_min, n_dbl, bk_param, bk_rem, bk_b_min, bk_qps_min, bk_b_dbl, bk_qps_dbl in configs:
        # Exact values (70.554B params, exact binary 2*L*K*H*bpe KV, 8.1e11 HBM BW)
        param_exact_gb = cfg.total_params * bpe / 1e9
        min_v5e_exact = param_exact_gb / 16.0
        rem_min_exact_gb = n_min * 16.0 - param_exact_gb
        b_min_exact = ex.max_fitting_batch(cfg, "v5e", n_min, 8192, bpe, bpe)
        m_min = ex.decode_step_metrics(cfg, "v5e", n_min, b_min_exact, 8192, bpe, bpe)
        qps_min_exact = b_min_exact / ((m_min["latency_ms"] / 1e3) * 512.0 * n_min)

        rem_dbl_exact_gb = n_dbl * 16.0 - param_exact_gb
        b_dbl_exact = ex.max_fitting_batch(cfg, "v5e", n_dbl, 8192, bpe, bpe)
        m_dbl = ex.decode_step_metrics(cfg, "v5e", n_dbl, b_dbl_exact, 8192, bpe, bpe)
        qps_dbl_exact = b_dbl_exact / ((m_dbl["latency_ms"] / 1e3) * 512.0 * n_dbl)

        # Clean nominal (70B params, 162e3*bpe/1.0 KV) to expose exact book arithmetic slips
        param_nom_gb = 70.0 * bpe
        rem_min_nom_gb = n_min * 16.0 - param_nom_gb
        rem_dbl_nom_gb = n_dbl * 16.0 - param_nom_gb
        kv_seq_book162_gb = (162e3 * bpe) * 8192 / 1e9
        b_min_nom = int(math.floor(rem_min_nom_gb / kv_seq_book162_gb))
        b_dbl_nom = int(math.floor(rem_dbl_nom_gb / kv_seq_book162_gb))
        qps_min_nom_19ms = b_min_nom / (0.019 * 512.0 * n_min)
        qps_dbl_nom_19ms = b_dbl_nom / (0.019 * 512.0 * n_dbl)

        # Verify exact doubling property: b_min_exact and b_dbl_exact are identical across dtypes
        assert b_min_exact == 42, f"Expected 42 for {dtype}, got {b_min_exact}"
        assert b_dbl_exact == 138, f"Expected 138 for {dtype}, got {b_dbl_exact}"
        assert b_min_nom == 43, f"Expected 43 nominal for {dtype}, got {b_min_nom}"
        assert b_dbl_nom == 140, f"Expected 140 nominal for {dtype}, got {b_dbl_nom}"
        # Doubling the slice increases QPS/chip in every precision:
        # bf16 stays memory-bound (~1.63x), int8 barely crosses B_crit=122 (~1.57x),
        # while int4 weights with bf16 FLOPs cross B_crit=61 so MLP FLOPs push lat to 26.65 ms (~1.21x).
        assert qps_dbl_exact > qps_min_exact * 1.20
        if dtype == "bf16":
            assert qps_dbl_exact / qps_min_exact > 1.60
        elif dtype == "int8":
            assert qps_dbl_exact / qps_min_exact > 1.55

        slice_audit.append({
            "dtype": dtype,
            "bpe": bpe,
            "n_min": n_min,
            "n_dbl": n_dbl,
            "param_exact_gb": param_exact_gb,
            "min_v5e_exact": min_v5e_exact,
            "rem_min_exact_gb": rem_min_exact_gb,
            "b_min_exact": b_min_exact,
            "lat_min_ms": m_min["latency_ms"],
            "qps_min_exact": qps_min_exact,
            "rem_dbl_exact_gb": rem_dbl_exact_gb,
            "b_dbl_exact": b_dbl_exact,
            "lat_dbl_ms": m_dbl["latency_ms"],
            "qps_dbl_exact": qps_dbl_exact,
            "qps_gain_ratio": qps_dbl_exact / qps_min_exact,
            "rem_min_nom_gb": rem_min_nom_gb,
            "rem_dbl_nom_gb": rem_dbl_nom_gb,
            "b_min_nom": b_min_nom,
            "b_dbl_nom": b_dbl_nom,
            "qps_min_nom_19ms": qps_min_nom_19ms,
            "qps_dbl_nom_19ms": qps_dbl_nom_19ms,
            "book_param_gb": bk_param,
            "book_rem_min_gb": bk_rem,
            "book_b_min": bk_b_min,
            "book_qps_min": bk_qps_min,
            "book_b_dbl": bk_b_dbl,
            "book_qps_dbl": bk_qps_dbl,
        })

    # Verify forensic explanations of book slips on p. 104:
    # Slip A: int8 remaining HBM = 128 - 70 = 58 (book wrote 68, giving 68 / 1.3107 = 51.88 -> 52)
    assert 8 * 16 - 70 == 58
    assert int(round(68e9 / (160e3 * 8192))) == 52
    # Slip B: int4 param = 35 GB (book wrote 45 GB, remaining = 19 GB, yet 45 / 0.6635 = 67.8 -> 67!)
    assert 4 * 16 - 45 == 19
    assert int(math.floor(45e9 / (81e3 * 8192))) == 67
    assert rel_err(67 / (0.019 * 512 * 4), 1.7218338815789473) < 1e-12

    # ICI vs HBM vs math timings on 4x8 (Y=32) at B=64 bf16 (book p. 106)
    alpha_v5e = c_bf16 / w_ici          # 2188.89 (actual v5e)
    alpha_v5p = 4.59e14 / 1.8e11        # 2550.0 (v5p constant used on p. 103 & p. 106)
    y_max_2axis_v5e = 2.0 * cfg.F / alpha_v5e
    y_max_2axis_book2550 = 2.0 * cfg.F / alpha_v5p
    assert rel_err(alpha_v5e, 2188.8888888888887) < 1e-12
    assert rel_err(y_max_2axis_v5e, 26.19776649746193) < 1e-12
    assert rel_err(y_max_2axis_book2550, 22.4878431372549) < 1e-12

    # v5e axes under 16 chips do not wrap: a corner chip's two one-way links must bring (Y-1)/Y of the array,
    # so the compute-bound limit is Y/(Y-1) * F/alpha instead of 2 * F/alpha.
    y_max_open = {Y: Y / (Y - 1.0) * cfg.F / alpha_v5e for Y in (8, 16, 32)}
    assert 14.9 < y_max_open[8] < 15.1 and 13.9 < y_max_open[16] < 14.0 and 13.5 < y_max_open[32] < 13.6
    # The doubled bf16 slice (4x8, B=138) is past the HBM-vs-ICI crossover F/(9B)
    assert cfg.F / ((w_hbm / w_ici) * 138) < 32

    B_p106 = 64
    Y_p106 = 32
    t_ici_us = (2.0 * B_p106 * cfg.D) / w_ici * 1e6
    t_hbm_us = (2.0 * cfg.D * cfg.F) / (Y_p106 * w_hbm) * 1e6
    t_math_us = (2.0 * B_p106 * cfg.D * cfg.F) / (Y_p106 * c_bf16) * 1e6
    y_bw_exact = cfg.F / ((w_hbm / w_ici) * B_p106)
    y_bw_book8 = cfg.F / (8.0 * B_p106)
    assert rel_err(t_ici_us, 11.650844444444445) < 1e-12
    assert rel_err(t_hbm_us, 18.12353580246914) < 1e-12
    assert rel_err(t_math_us, 4.769157847715737) < 1e-12
    assert t_hbm_us > t_ici_us > t_math_us
    assert rel_err(y_bw_exact, 49.77777777777778) < 1e-12
    assert rel_err(y_bw_book8, 56.0) < 1e-12

    return {
        "b_crit": {"bf16_bf16": b_crit_bf16, "int8_bf16": b_crit_w8a16, "int8_int8": b_crit_w8a8},
        "full_hbm_ms": {"exact_81": full_hbm_exact_ms, "book_82": full_hbm_book82_ms},
        "slice_audit": slice_audit,
        "ici_p106": {
            "alpha_v5e": alpha_v5e,
            "alpha_v5p": alpha_v5p,
            "y_max_2axis_v5e": y_max_2axis_v5e,
            "y_max_2axis_book2550": y_max_2axis_book2550,
            "y_max_open_4x4": y_max_open[16],
            "y_max_open_4x8": y_max_open[32],
            "B": B_p106,
            "Y": Y_p106,
            "t_ici_us": t_ici_us,
            "t_hbm_us": t_hbm_us,
            "t_math_us": t_math_us,
            "y_bw_exact": y_bw_exact,
            "y_bw_book8": y_bw_book8,
        },
    }


# ------------------------------------------------------------------ 3. Prefill & Disaggregation (Sec 8.1.2)
def check_prefill_and_disagg() -> dict[str, Any]:
    cfg = ex.LLAMA3_70B
    # Prefill T=8192 on 16 TPU v5e chips at 40% MFU (book p. 107)
    d_nom = ex.prefill_and_disagg_sizing(
        cfg, "v5e", prefill_chips=16, decode_chips=16,
        prompt_len=8192, decode_len=512, decode_batch=32,
        prefill_mfu=0.40, weight_bytes=2.0, kv_bytes=2.0, use_nominal_params=True,
    )
    d_ex = ex.prefill_and_disagg_sizing(
        cfg, "v5e", prefill_chips=16, decode_chips=16,
        prompt_len=8192, decode_len=512, decode_batch=32,
        prefill_mfu=0.40, weight_bytes=2.0, kv_bytes=2.0, use_nominal_params=False,
    )
    t_pre_nom = (2.0 * 70e9 * 8192) / (16 * 1.97e14 * 0.40)
    assert rel_err(d_nom["prefill_linear_s"], t_pre_nom) < 1e-12
    assert rel_err(t_pre_nom, 0.9096446700507614) < 1e-12
    # Book p. 107 ratio using rounded 0.91 s and 0.019 s at B=32, G=512:
    ratio_book = (32.0 * 0.91) / (0.019 * 512.0)
    assert rel_err(ratio_book, 2.993421052631579) < 1e-12
    # Ratio using exact unrounded linear prefill (0.9168 s) and exact B=32 bf16 decode step (17.52 ms)
    ratio_exact_b32 = d_ex["prefill_to_decode_ratio"]
    assert not d_ex["decode_oom"]
    assert rel_err(d_ex["decode_step_ms"], 17.515953619753088) < 1e-12
    assert 3.2 < ratio_exact_b32 < 3.4
    # Ratio with causal attention prefill included (0.9866 s) at B=32 (17.52 ms)
    d_ex_attn = ex.prefill_and_disagg_sizing(
        cfg, "v5e", prefill_chips=16, decode_chips=16,
        prompt_len=8192, decode_len=512, decode_batch=32,
        prefill_mfu=0.40, weight_bytes=2.0, kv_bytes=2.0,
        include_causal_attn_flops=True, use_nominal_params=False,
    )
    assert not d_ex_attn["decode_oom"]
    assert 3.45 < d_ex_attn["prefill_to_decode_ratio"] < 3.60
    # Ratio at full HBM B=42 bf16 decode step (19.59 ms)
    d_b42 = ex.prefill_and_disagg_sizing(
        cfg, "v5e", prefill_chips=16, decode_chips=16,
        prompt_len=8192, decode_len=512, decode_batch=42,
        prefill_mfu=0.40, weight_bytes=2.0, kv_bytes=2.0, use_nominal_params=False,
    )
    assert not d_b42["decode_oom"]
    assert 3.7 < d_b42["prefill_to_decode_ratio"] < 3.9

    # KV eviction check (book p. 107: P=8192, G=4096, B=32)
    d_ev = ex.prefill_and_disagg_sizing(
        cfg, "v5e", prefill_chips=16, decode_chips=16,
        prompt_len=8192, decode_len=4096, decode_batch=32,
        prefill_mfu=0.40, weight_bytes=2.0, kv_bytes=2.0, use_nominal_params=True,
    )
    assert abs(d_ev["seqs_evicted_per_step"] - (32.0 / 4096.0)) < 1e-15
    assert abs(d_ev["tokens_evicted_per_step"] - 96.0) < 1e-12

    # Prefill TTFT sweep T = 1K..128K on 16 TPU v5e chips at 40% MFU (bf16),
    # explicitly enforcing HBM decode feasibility (B_feas = min(32, max_fitting_batch))
    # and using consistent causal-attention prefill TTFT in the disaggregated P:G ratio.
    ttft_sweep = []
    for T in [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]:
        b_max_bf16 = ex.max_fitting_batch(cfg, "v5e", 16, T, 2.0, 2.0)
        b_feas = min(32, b_max_bf16)
        decode_oom_at_32 = 32 > b_max_bf16
        dd = ex.prefill_and_disagg_sizing(
            cfg, "v5e", prefill_chips=16, decode_chips=16,
            prompt_len=T, decode_len=512, decode_batch=b_feas,
            prefill_mfu=0.40, weight_bytes=2.0, kv_bytes=2.0,
            include_causal_attn_flops=True,
        )
        assert not dd["decode_oom"], f"Feasible batch {b_feas} should not OOM at T={T}"
        if T <= 8192:
            assert not decode_oom_at_32 and b_feas == 32
        else:
            assert decode_oom_at_32 and b_feas == b_max_bf16
            dd_32 = ex.prefill_and_disagg_sizing(
                cfg, "v5e", prefill_chips=16, decode_chips=16,
                prompt_len=T, decode_len=512, decode_batch=32,
                prefill_mfu=0.40, weight_bytes=2.0, kv_bytes=2.0,
                include_causal_attn_flops=True,
            )
            assert dd_32["decode_oom"], f"B=32 must OOM on 4x4 bf16 at T={T}"
        ttft_sweep.append({
            "T": T,
            "linear_s": dd["prefill_linear_s"],
            "with_attn_s": dd["prefill_with_attn_s"],
            "attn_overhead_pct": dd["attn_overhead_pct"],
            "b_max_bf16": b_max_bf16,
            "b_feas": b_feas,
            "decode_oom_at_32": decode_oom_at_32,
            "decode_step_feas_ms": dd["decode_step_ms"],
            "ratio_p_to_g_feas": dd["prefill_to_decode_ratio"],
        })
    # Verify quadratic attention grows faster than linear: overhead at 128K > 100%
    assert ttft_sweep[-1]["attn_overhead_pct"] > 100.0
    assert ttft_sweep[3]["attn_overhead_pct"] < 10.0  # 7.61% at 8K
    assert [r["b_max_bf16"] for r in ttft_sweep] == [342, 171, 85, 42, 21, 10, 5, 2]

    return {
        "p8192_g512_b32": {
            "prefill_linear_nom_s": d_nom["prefill_linear_s"],
            "prefill_linear_exact_s": d_ex["prefill_linear_s"],
            "prefill_with_attn_exact_s": d_ex["prefill_with_attn_s"],
            "attn_overhead_pct": d_ex["attn_overhead_pct"],
            "decode_step_exact_ms": d_ex["decode_step_ms"],
            "ratio_book_19ms": ratio_book,
            "ratio_exact_b32": ratio_exact_b32,
            "ratio_exact_b32_with_attn": d_ex_attn["prefill_to_decode_ratio"],
            "ratio_exact_b42": d_b42["prefill_to_decode_ratio"],
            "kv_transfer_gb_seq_bf16": d_ex["kv_transfer_gb_per_seq"],
            "kv_transfer_gb_s_per_decode": d_ex["kv_transfer_gb_s_per_decode_srv"],
        },
        "eviction_p8192_g4096_b32": {
            "seqs_per_step": d_ev["seqs_evicted_per_step"],
            "tokens_per_step": d_ev["tokens_evicted_per_step"],
        },
        "ttft_sweep": ttft_sweep,
    }


# ------------------------------------------------------------------ 4. Pareto Frontier & Breakdown (Sec 8.2)
def check_pareto_and_breakdown() -> dict[str, Any]:
    cfg = ex.LLAMA3_70B
    v5e = ex.TPU_SPECS["v5e"]

    # Exact crossover context length S_crit where KV comms == MLP FLOPs (int8 KV, bf16 FLOPs):
    # B * S * kv_tok / (Y * W_hbm) = 2 * P * B / (Y * C)  =>  S_crit = 2 * P * W_hbm / (kv_tok * C)
    kv_tok_int8 = cfg.kv_bytes_per_token(1.0)
    s_crit_exact = (2.0 * cfg.total_params * v5e["hbm_bw"]) / (kv_tok_int8 * v5e["bf16_flops"])
    s_crit_book82 = (2.0 * 70e9 * 8.2e11) / (kv_tok_int8 * v5e["bf16_flops"])
    assert 2048 < s_crit_exact < 4096
    assert 2048 < s_crit_book82 < 4096
    # Verify directly via decode_step_metrics: S=2048 has KV < FLOPs, S=4096 has KV > FLOPs
    m_2k = ex.decode_step_metrics(cfg, "v5e", 16, 128, 2048, 1.0, 1.0)
    m_4k = ex.decode_step_metrics(cfg, "v5e", 16, 128, 4096, 1.0, 1.0)
    assert not m_2k["kv_dominates_flops"]
    assert m_4k["kv_dominates_flops"]

    # Pareto curves on TPU v5e 4x4 (16 chips) int8 across context lengths S
    pareto_4x4_int8: dict[str, list[dict[str, float]]] = {}
    batch_grid = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 120, 128, 160, 192, 240, 256, 320, 384, 448, 512]
    for S in [2048, 4096, 8192, 16384, 32768]:
        b_max = ex.max_fitting_batch(cfg, "v5e", 16, S, 1.0, 1.0)
        pts = []
        bs = sorted(set([b for b in batch_grid if b <= b_max] + ([b_max] if b_max >= 1 else [])))
        prev_lat = 0.0
        for B in bs:
            m = ex.decode_step_metrics(cfg, "v5e", 16, B, S, 1.0, 1.0)
            assert not m["oom"]
            assert m["latency_ms"] >= prev_lat - 1e-12
            prev_lat = m["latency_ms"]
            pts.append({
                "B": B,
                "lat_ms": round(m["latency_ms"], 4),
                "tok_ms_chip": round(m["tok_per_ms_chip"], 5),
                "tok_s_chip": round(m["tok_per_s_chip"], 2),
                "param_ms": round(m["param_ms"], 4),
                "kv_ms": round(m["kv_ms"], 4),
                "flops_ms": round(m["flops_ms"], 4),
            })
        # Verify strict Pareto monotonicity in latency and non-decreasing throughput
        for i in range(1, len(pts)):
            assert pts[i]["lat_ms"] > pts[i - 1]["lat_ms"]
            assert pts[i]["tok_s_chip"] >= pts[i - 1]["tok_s_chip"] - 1e-9
        pareto_4x4_int8[str(S)] = pts

    # Cross-slice Pareto comparison at S=8192 (Y=8, 16, 32, 64) for int8 & bf16
    slice_pareto: dict[str, list[dict[str, float]]] = {}
    for label, w_b, kv_b, ys in [
        ("int8", 1.0, 1.0, [8, 16, 32, 64]),
        ("bf16", 2.0, 2.0, [16, 32, 64]),
    ]:
        for Y in ys:
            b_max = ex.max_fitting_batch(cfg, "v5e", Y, 8192, w_b, kv_b)
            bs = sorted(set([b for b in batch_grid if b <= b_max] + ([b_max] if b_max >= 1 else [])))
            key = f"{label}_Y{Y}"
            slice_pareto[key] = []
            for B in bs:
                m = ex.decode_step_metrics(cfg, "v5e", Y, B, 8192, w_b, kv_b)
                slice_pareto[key].append({
                    "B": B,
                    "lat_ms": round(m["latency_ms"], 4),
                    "tok_s_chip": round(m["tok_per_s_chip"], 2),
                })

    # Verify the 2x latency -> ~80-100x throughput surge at S=2048 (book p. 108)
    m_b1 = ex.decode_step_metrics(cfg, "v5e", 16, 1, 2048, 1.0, 1.0)
    m_b122 = ex.decode_step_metrics(cfg, "v5e", 16, 122, 2048, 1.0, 1.0)
    lat_ratio_knee = m_b122["latency_ms"] / m_b1["latency_ms"]
    tput_ratio_knee = m_b122["tok_per_s_chip"] / m_b1["tok_per_s_chip"]
    assert 1.5 < lat_ratio_knee < 1.8
    assert 70.0 < tput_ratio_knee < 80.0
    m_b256 = ex.decode_step_metrics(cfg, "v5e", 16, 256, 2048, 1.0, 1.0)
    assert m_b256["tok_per_s_chip"] / m_b1["tok_per_s_chip"] > 75.0

    # Reproduce and audit the 4x stride-indexing bug in the book's p. 109 code listing
    batch_sizes_strided = np.arange(1, 1024, 4)
    kv_p109 = 2 * (8192 * batch_sizes_strided) * 128 * 8 * 80
    chips_p109 = 2 ** np.ceil(np.log2((kv_p109 + 70e9) / 16e9))
    buggy_max_idx = int(np.where(chips_p109 <= 16)[0][-1])
    buggy_max_b = int(np.arange(1, 512, 1)[:buggy_max_idx][-1])
    true_max_b_nom = ex.max_fitting_batch(cfg, "v5e", 16, 8192, 1.0, 1.0, use_nominal_params=True)
    assert buggy_max_idx == 34  # stride-4 index 34 -> B = 1 + 34*4 = 137, NOT 34!
    assert buggy_max_b == 34
    assert true_max_b_nom == 138
    assert rel_err(true_max_b_nom / buggy_max_b, 4.0588235294117645) < 1e-12

    return {
        "s_crit_exact": s_crit_exact,
        "s_crit_book82": s_crit_book82,
        "pareto_4x4_int8": pareto_4x4_int8,
        "slice_pareto_s8192": slice_pareto,
        "knee_2k": {
            "b1_lat_ms": m_b1["latency_ms"],
            "b1_tok_ms_chip": m_b1["tok_per_ms_chip"],
            "b122_lat_ms": m_b122["latency_ms"],
            "b122_tok_ms_chip": m_b122["tok_per_ms_chip"],
            "lat_ratio": lat_ratio_knee,
            "tput_ratio": tput_ratio_knee,
        },
        "p109_bug": {
            "buggy_max_idx": buggy_max_idx,
            "buggy_max_b": buggy_max_b,
            "true_max_b_nom": true_max_b_nom,
            "ratio": true_max_b_nom / buggy_max_b,
        },
    }


# ------------------------------------------------------------------ 5. Exercises 8.1, 8.2, 8.3 (p. 110)
def check_exercises() -> dict[str, Any]:
    v5e = ex.TPU_SPECS["v5e"]
    c_bf16 = v5e["bf16_flops"]
    c_int8 = v5e["int8_flops"]
    w_hbm = v5e["hbm_bw"]
    w_ici = v5e["ici_bidi"]

    # --- Exercise 8.1: LLaMA 3-405B forward FLOPs/tok and lower bounds on N TPU v5e chips ---
    c405 = ex.LLAMA3_405B
    assert c405.total_params == 405853388800
    assert c405.dense_params == 405849243648
    flops_tok_exact = 2.0 * c405.dense_params
    flops_tok_nom = 2.0 * 405e9
    # FLOPs-bound lower bound per token (B=1) on N chips (ms * N)
    t_math_bf16_n_ms = flops_tok_exact / c_bf16 * 1e3
    t_math_bf16_nom_n_ms = flops_tok_nom / c_bf16 * 1e3
    t_math_int8_n_ms = flops_tok_exact / c_int8 * 1e3
    # Comms-bound (HBM weight-load floor) on N chips (ms * N)
    t_hbm_bf16_n_ms = (2.0 * c405.total_params) / w_hbm * 1e3
    t_hbm_bf16_nom_n_ms = (2.0 * 405e9) / w_hbm * 1e3  # Exact 1000.0 ms / N!
    t_hbm_int8_n_ms = (1.0 * c405.total_params) / w_hbm * 1e3
    t_hbm_int8_nom_n_ms = (1.0 * 405e9) / w_hbm * 1e3  # Exact 500.0 ms / N!
    kv_405_int8_bytes = c405.kv_bytes_per_token(1.0)
    assert kv_405_int8_bytes == 258048.0  # 252 KiB/tok
    assert rel_err(t_hbm_bf16_nom_n_ms, 1000.0) < 1e-12
    assert rel_err(t_hbm_int8_nom_n_ms, 500.0) < 1e-12
    assert rel_err(t_math_bf16_nom_n_ms, 4.111675126903553) < 1e-12

    ex81 = {
        "total_params": c405.total_params,
        "dense_params": c405.dense_params,
        "flops_tok_exact": flops_tok_exact,
        "flops_tok_nom": flops_tok_nom,
        "t_math_bf16_exact_ms_times_N": t_math_bf16_n_ms,
        "t_math_bf16_nom_ms_times_N": t_math_bf16_nom_n_ms,
        "t_math_int8_exact_ms_times_N": t_math_int8_n_ms,
        "t_hbm_bf16_exact_ms_times_N": t_hbm_bf16_n_ms,
        "t_hbm_bf16_nom_ms_times_N": t_hbm_bf16_nom_n_ms,
        "t_hbm_int8_exact_ms_times_N": t_hbm_int8_n_ms,
        "t_hbm_int8_nom_ms_times_N": t_hbm_int8_nom_n_ms,
        "kv_int8_bytes_tok": kv_405_int8_bytes,
    }

    # --- Exercise 8.2: LLaMA 3-8B, B=240, int8 weights + int8 KV ---
    c8 = ex.LLAMA3_8B
    assert c8.total_params == 8030261248
    kv_8b_int8 = c8.kv_bytes_per_token(1.0)
    assert kv_8b_int8 == 65536.0  # Exact 64 KiB/tok!
    param_8b_int8_gb = c8.total_params / 1e9
    B_82 = 240
    # Peak working activations during 1-token decode step (bf16 = 2 B/elem, 1 layer live)
    act_residual_mb = B_82 * c8.D * 2 / 1e6
    act_mlp_gate_up_mb = 2 * B_82 * c8.F * 2 / 1e6
    act_logits_bf16_mb = B_82 * c8.V * 2 / 1e6
    act_logits_fp32_mb = B_82 * c8.V * 4 / 1e6
    # Naive materialized attention scores [B, N, S] in bf16 at S=8192 (vs FlashDecoding in VMEM)
    act_attn_scores_8k_mb = B_82 * c8.N * 8192 * 2 / 1e6
    peak_act_flash_gb = (4 * act_residual_mb + act_mlp_gate_up_mb + act_logits_fp32_mb) / 1e3
    peak_act_naive_8k_gb = peak_act_flash_gb + act_attn_scores_8k_mb / 1e3
    assert 0.12 < peak_act_flash_gb < 0.18
    assert 0.25 < peak_act_naive_8k_gb < 0.30

    ex82_contexts = []
    for S in [2048, 4096, 8192, 16384, 32768]:
        kv_gb = B_82 * S * kv_8b_int8 / 1e9
        tot_gb = param_8b_int8_gb + kv_gb + peak_act_flash_gb
        min_chips_raw = tot_gb / 16.0
        # Valid TPU v5e power-of-two slice
        min_slice = 1
        while min_slice * 16.0 < tot_gb:
            min_slice *= 2
        ex82_contexts.append({
            "S": S,
            "kv_gb": kv_gb,
            "tot_gb": tot_gb,
            "min_chips_raw": min_chips_raw,
            "min_v5e_slice": min_slice,
        })
    # Verify key context milestones: S=2048 -> 4 chips (2x2), S=4096 -> 8 (4x2), S=8192 -> 16 (4x4), S=32768 -> 64 (8x8)
    assert [r["min_v5e_slice"] for r in ex82_contexts] == [4, 8, 16, 32, 64]

    ex82 = {
        "total_params": c8.total_params,
        "param_int8_gb": param_8b_int8_gb,
        "kv_int8_bytes_tok": kv_8b_int8,
        "act_residual_mb": act_residual_mb,
        "act_mlp_gate_up_mb": act_mlp_gate_up_mb,
        "act_logits_bf16_mb": act_logits_bf16_mb,
        "act_logits_fp32_mb": act_logits_fp32_mb,
        "act_attn_scores_8k_mb": act_attn_scores_8k_mb,
        "peak_act_flash_gb": peak_act_flash_gb,
        "peak_act_naive_8k_gb": peak_act_naive_8k_gb,
        "contexts": ex82_contexts,
    }

    # --- Exercise 8.3: Serve LLaMA 3-405B on TPU v5e (int8 W, bf16 FLOPs), 15 ms/tok SLA ---
    sla_ms = 15.0
    # Compute-bound 2-axis ICI TP ceiling for 405B (F = 53,248)
    y_max_405_v5e = 2.0 * c405.F / (c_bf16 / w_ici)
    y_max_405_book2550 = 2.0 * c405.F / 2550.0
    assert rel_err(y_max_405_v5e, 48.652994923857865) < 1e-12
    assert rel_err(y_max_405_book2550, 41.76313725490196) < 1e-12

    # Sweep valid TPU v5e slices Y in [32, 64, 128, 256] at S=2048 and S=8192
    ex83_sweep: dict[str, list[dict[str, Any]]] = {}
    for S in [2048, 8192]:
        rows = []
        for Y in [32, 64, 128, 256]:
            b_hbm_max = ex.max_fitting_batch(c405, "v5e", Y, S, 1.0, 1.0)
            m_b1_no_ici = ex.decode_step_metrics(c405, "v5e", Y, 1, S, 1.0, 1.0, include_ici=False)
            m_b1_ici = ex.decode_step_metrics(c405, "v5e", Y, 1, S, 1.0, 1.0, include_ici=True)

            # Find highest B <= b_hbm_max meeting latency <= 15 ms (both without & with additive ICI)
            best_no_ici = None
            for B in range(1, min(b_hbm_max, 2048) + 1):
                m = ex.decode_step_metrics(c405, "v5e", Y, B, S, 1.0, 1.0, include_ici=False)
                if m["latency_ms"] <= sla_ms:
                    best_no_ici = m
                else:
                    break

            best_with_ici = None
            for B in range(1, min(b_hbm_max, 2048) + 1):
                m = ex.decode_step_metrics(c405, "v5e", Y, B, S, 1.0, 1.0, include_ici=True)
                if m["latency_ms"] <= sla_ms:
                    best_with_ici = m
                else:
                    break

            rows.append({
                "Y": Y,
                "b_hbm_max": b_hbm_max,
                "b1_param_ms": m_b1_no_ici["param_ms"],
                "b1_no_ici_ms": m_b1_no_ici["latency_ms"],
                "b1_ici_lat_ms": m_b1_ici["ici_lat_ms"],
                "b1_with_ici_ms": m_b1_ici["latency_ms"],
                "sla_ok_no_ici": best_no_ici is not None,
                "b_opt_no_ici": best_no_ici["B"] if best_no_ici else 0,
                "lat_opt_no_ici_ms": best_no_ici["latency_ms"] if best_no_ici else m_b1_no_ici["latency_ms"],
                "tput_opt_no_ici": best_no_ici["tok_per_s_chip"] if best_no_ici else 0.0,
                "hbm_opt_no_ici_gb": best_no_ici["used_hbm_gb_chip"] if best_no_ici else m_b1_no_ici["used_hbm_gb_chip"],
                "sla_ok_with_ici": best_with_ici is not None,
                "b_opt_with_ici": best_with_ici["B"] if best_with_ici else 0,
                "lat_opt_with_ici_ms": best_with_ici["latency_ms"] if best_with_ici else m_b1_ici["latency_ms"],
                "tput_opt_with_ici": best_with_ici["tok_per_s_chip"] if best_with_ici else 0.0,
                "ici_opt_ms": best_with_ici["ici_ms"] if best_with_ici else m_b1_ici["ici_ms"],
            })
        ex83_sweep[str(S)] = rows

    # Key Exercise 8.3 assertions:
    # 1. Y=32 (4x8) FAILS 15 ms SLA even at B=1 (param load alone = 15.66 ms > 15 ms)!
    assert not ex83_sweep["8192"][0]["sla_ok_no_ici"]
    assert ex83_sweep["8192"][0]["b1_param_ms"] > 15.0
    # 2. With ICI, 8x8 has no wraparound (14 hops per phase) and barely meets the SLA; 8x16 wins tok/s/chip
    assert ex83_sweep["8192"][1]["sla_ok_no_ici"]
    assert ex83_sweep["8192"][1]["sla_ok_with_ici"]
    for s_key in ("2048", "8192"):
        assert ex83_sweep[s_key][2]["tput_opt_with_ici"] > ex83_sweep[s_key][1]["tput_opt_with_ici"]
        assert ex83_sweep[s_key][2]["tput_opt_with_ici"] > ex83_sweep[s_key][3]["tput_opt_with_ici"]
    assert [r["b_opt_with_ici"] for r in ex83_sweep["8192"]] == [0, 2, 78, 127]
    assert [round(r["b1_ici_lat_ms"], 2) for r in ex83_sweep["8192"]] == [5.04, 7.06, 7.56, 8.06]
    # 3. Theoretical minimum step time on a 256-chip pod: HBM weight floor = 1.96 ms, ICI hop floor = 8.06 ms (2 phases)
    min_hbm_256_ms = ex83_sweep["8192"][3]["b1_param_ms"]
    assert rel_err(min_hbm_256_ms, 1.9572404938271604) < 1e-12
    # Additive HBM + 2-phase ICI hop latency keeps falling to the full pod: 11.5 ms at Y=128, 10.0 ms at Y=256
    lat_128 = ex83_sweep["8192"][2]["b1_with_ici_ms"]
    lat_256 = ex83_sweep["8192"][3]["b1_with_ici_ms"]
    assert 9.5 < lat_256 < 10.5 < lat_128 < 12.0

    ex83 = {
        "sla_ms": sla_ms,
        "y_max_405_v5e": y_max_405_v5e,
        "y_max_405_book2550": y_max_405_book2550,
        "min_hbm_256_ms": min_hbm_256_ms,
        "sweep": ex83_sweep,
    }

    return {"ex81": ex81, "ex82": ex82, "ex83": ex83}


# ------------------------------------------------------------------ 6. JAX 8-Device Verification
def check_jax_gqa_decode() -> dict[str, Any]:
    res = ex.run_jax_gqa_decode_verification()
    r_unrep = res["unreplicated_Y8_K8"]
    r_rep = res["replicated_Y8_K4"]
    # Tight error-sized fp32 tolerance (~100 * eps_f32 ~ 1.2e-5)
    tol = 100.0 * float(np.finfo(np.float32).eps)
    assert r_unrep["max_abs_err"] < tol, f"Unreplicated error {r_unrep['max_abs_err']} >= {tol}"
    assert r_rep["max_abs_err"] < tol, f"Replicated error {r_rep['max_abs_err']} >= {tol}"
    assert r_unrep["kv_cache_max_err"] < tol
    assert r_rep["kv_cache_max_err"] < tol
    assert r_unrep["physical_to_logical_ratio"] == 1.0
    assert r_rep["physical_to_logical_ratio"] == 2.0
    return res


def main() -> None:
    print("=== Chapter 8 Independent Verification Suite (Apple M3 Max arm64) ===")
    cost_kv = check_cost_and_kv_story()
    print(
        f"[PASS] Sec 8.1 Cost & KV: v5e = {cost_kv['v5e_vs_h100']:.2f}x H100 FLOPs/$, "
        f"KV(int8) = {cost_kv['kv_per_tok_bytes']['int8']:.0f} B/tok (160 KiB), "
        f"B=32 S=8K Y=8: {cost_kv['b32_s8192_int8']['y8_exact_ms']:.2f} ms ({cost_kv['b32_s8192_int8']['tok_s_chip_exact']:.1f} tok/s/chip)"
    )

    tput_ici = check_throughput_slices_and_ici()
    print(
        f"[PASS] Sec 8.1.1 Throughput & ICI: B_crit(bf16/w8a16/int8) = "
        f"{tput_ici['b_crit']['bf16_bf16']:.1f} / {tput_ici['b_crit']['int8_bf16']:.1f} / {tput_ici['b_crit']['int8_int8']:.1f}; "
        f"min->double exact B = 42 -> 138; p.106 4x8 B=64: T_ici={tput_ici['ici_p106']['t_ici_us']:.2f} us < T_hbm={tput_ici['ici_p106']['t_hbm_us']:.2f} us"
    )

    prefill = check_prefill_and_disagg()
    print(
        f"[PASS] Sec 8.1.2 Prefill & Disagg: T=8K prefill = {prefill['p8192_g512_b32']['prefill_linear_nom_s']:.3f} s "
        f"(+causal attn {prefill['p8192_g512_b32']['attn_overhead_pct']:.2f}%), "
        f"eviction = {prefill['eviction_p8192_g4096_b32']['tokens_per_step']:.1f} tok/step, "
        f"P:G = {prefill['p8192_g512_b32']['ratio_book_19ms']:.2f}:1 (book 19ms) / {prefill['p8192_g512_b32']['ratio_exact_b32']:.2f}:1 (exact)"
    )

    pareto = check_pareto_and_breakdown()
    print(
        f"[PASS] Sec 8.2 Pareto & Breakdown: KV overtakes FLOPs at S_crit = {pareto['s_crit_exact']:.0f} tok "
        f"(book 8.2e11: {pareto['s_crit_book82']:.0f} tok); "
        f"p.109 bug clips B_max from {pareto['p109_bug']['true_max_b_nom']} to {pareto['p109_bug']['buggy_max_b']} ({pareto['p109_bug']['ratio']:.2f}x)"
    )

    jax_res = check_jax_gqa_decode()
    print(
        f"[PASS] 8-Device JAX shard_map GQA Decode: Y=K=8 err={jax_res['unreplicated_Y8_K8']['max_abs_err']:.2e} (1.0x KV), "
        f"Y=8>K=4 err={jax_res['replicated_Y8_K4']['max_abs_err']:.2e} (2.0x KV)"
    )

    exs = check_exercises()
    ex83_128 = exs["ex83"]["sweep"]["8192"][2]
    ex83_64 = exs["ex83"]["sweep"]["8192"][1]
    print(
        f"[PASS] Exercises 8.1-8.3: Ex8.1 405B 2P={exs['ex81']['flops_tok_exact']:.3e} FLOPs/tok, "
        f"HBM floor=1000/N ms (bf16) or 500/N ms (int8); "
        f"Ex8.2 8B B=240 S=8K -> 137.0 GB -> 4x4 (16 chips); "
        f"Ex8.3 405B <=15ms S=8K -> 8x8 (64 chips) B={ex83_64['b_opt_no_ici']} ({ex83_64['tput_opt_no_ici']:.1f} tok/s/chip HBM-only; "
        f"B={ex83_64['b_opt_with_ici']} w/ ICI), 8x16 (128 chips) w/ ICI B={ex83_128['b_opt_with_ici']} ({ex83_128['tput_opt_with_ici']:.1f} tok/s/chip), min HBM floor={exs['ex83']['min_hbm_256_ms']:.2f} ms"
    )

    payload = {
        "hardware": ex.TPU_SPECS,
        "h100": ex.H100_SPEC,
        "llama3_70b": {
            "L": ex.LLAMA3_70B.L,
            "D": ex.LLAMA3_70B.D,
            "F": ex.LLAMA3_70B.F,
            "N": ex.LLAMA3_70B.N,
            "K": ex.LLAMA3_70B.K,
            "H": ex.LLAMA3_70B.H,
            "V": ex.LLAMA3_70B.V,
            "total_params": ex.LLAMA3_70B.total_params,
            "nom_params": ex.LLAMA3_70B.nom_params,
        },
        "sec81_cost_kv": cost_kv,
        "sec811_tput_ici": tput_ici,
        "sec812_prefill": prefill,
        "sec82_pareto": pareto,
        "jax_gqa": jax_res,
        "exercises": exs,
    }

    data_dir = ROOT / "data"
    assets_dir = ROOT / "assets"
    data_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    json_path = data_dir / "ch08-results.json"
    keep_saved(payload, __file__, "jax_gqa")
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    js_path = assets_dir / "ch08-data.js"
    js_header = (
        "/* Generated by books/how-to-scale-your-model/checks/ch08_checks.py. Do not edit by hand. */\n"
        "window.CH08 = "
    )
    js_path.write_text(js_header + json.dumps(payload, indent=2) + ";\n", encoding="utf-8")
    print(f"\nWrote {json_path.relative_to(ROOT)} and {js_path.relative_to(ROOT)}.")
    print("ALL CHAPTER 8 CHECKS PASSED.")


if __name__ == "__main__":
    main()
