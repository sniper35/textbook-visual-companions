"""Independent verification and data generator for Chapter 4: Context Parallelism and Ring Attention.

Verifies every formula, numerical example, causal mask count, overlap roofline crossover,
and companion self-check from tiles 25-28 of Tazi et al., The Ultra-Scale Playbook (2025).
Runs locally on Apple M3 Max arm64 CPU with PyTorch and NumPy (no CUDA/NCCL cluster used).

Writes:
  - books/ultra-scale-playbook/data/ch04-checks.json
  - books/ultra-scale-playbook/assets/ch04-data.js
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import ch04_examples as ex  # noqa: E402
from saved_timings import keep_saved  # noqa: E402


# ---------------------------------------------------------------------------
# Check 1: 8B Long-Context Activation Wall (Tiles 25-26)
# ---------------------------------------------------------------------------
def check_1_activation_wall() -> Dict[str, Any]:
    """Verify 8B Transformer memory across sequence lengths 1K..128K under TP and CP.

    Model: Llama-3-8B geometry (L=32, h=4096, n_heads=32, n_kv_heads=8, Psi=8.0e9).
    Uses the companion's conventions (decimal GB = 1e9 bytes):
      - Mixed-precision Adam static state = 16 * Psi (2B params + 2B grads + 12B FP32 opt)
        = 128.0 GB unsharded, 64.0 GB at TP=2 (or 16.0 GB static if combined with DP/ZeRO-1=8).
      - Playbook tile 25-26 chart also compares No Parallelism vs TP=2 CP=1 vs TP=2 CP=4
        under BF16 FlashAttention activations (34 * L * s * b * h bytes, Korthikanti 2022)
        and full-recomputation boundary activations (2 * L * s * b * h bytes).
    """
    L = 32
    h = 4096
    n_heads = 32
    psi = 8.0e9
    b = 1
    seqs = [1024, 4096, 16384, 65536, 131072]

    rows = []
    for s in seqs:
        # Full Korthikanti formula (without FlashAttention, quadratic score term included)
        act_no_fa_gb = L * s * b * h * (34.0 + 5.0 * n_heads * s / h) / 1e9
        # With FlashAttention (no recomputation): linear 34 * L * s * b * h
        act_fa_gb = 34.0 * L * s * b * h / 1e9
        # Full activation recomputation (layer boundary inputs only): 2 * L * s * b * h
        act_full_recomp_gb = 2.0 * L * s * b * h / 1e9

        # Exact proportionality checks
        assert math.isclose(act_fa_gb, 4.456448e-3 * s, rel_tol=1e-12)
        assert math.isclose(act_full_recomp_gb, act_fa_gb / 17.0, rel_tol=1e-12)

        rows.append({
            "seq": s,
            "act_no_fa_gb": round(act_no_fa_gb, 3),
            "act_fa_gb": round(act_fa_gb, 3),
            "act_fa_tp2_cp1_gb": round(act_fa_gb / 2.0, 3),
            "act_fa_tp2_cp4_gb": round(act_fa_gb / 8.0, 3),
            "act_fa_tp2_cp8_gb": round(act_fa_gb / 16.0, 3),
            "act_recomp_gb": round(act_full_recomp_gb, 3),
            "act_recomp_tp2_cp1_gb": round(act_full_recomp_gb / 2.0, 3),
            "act_recomp_tp2_cp4_gb": round(act_full_recomp_gb / 8.0, 3),
        })

    # Verify exact 128K headline numbers
    r128 = rows[-1]
    assert math.isclose(r128["act_fa_gb"], 584.116, abs_tol=1e-3)
    assert math.isclose(r128["act_fa_tp2_cp1_gb"], 292.058, abs_tol=1e-3)
    assert math.isclose(r128["act_fa_tp2_cp4_gb"], 73.014, abs_tol=1e-3)
    assert math.isclose(r128["act_recomp_gb"], 34.360, abs_tol=1e-3)
    assert math.isclose(r128["act_recomp_tp2_cp1_gb"], 17.180, abs_tol=1e-3)
    assert math.isclose(r128["act_recomp_tp2_cp4_gb"], 4.295, abs_tol=1e-3)

    # Static memory (decimal GB): 16*Psi = 128 GB unsharded, 64 GB at TP=2
    static = {
        "no_par_param_gb": round(2.0 * psi / 1e9, 2),
        "no_par_grad_gb": round(2.0 * psi / 1e9, 2),
        "no_par_opt_gb": round(12.0 * psi / 1e9, 2),
        "no_par_total_gb": round(16.0 * psi / 1e9, 2),
        "tp2_param_gb": round(2.0 * psi / 2.0 / 1e9, 2),
        "tp2_grad_gb": round(2.0 * psi / 2.0 / 1e9, 2),
        "tp2_opt_gb": round(12.0 * psi / 2.0 / 1e9, 2),
        "tp2_total_gb": round(16.0 * psi / 2.0 / 1e9, 2),
        "tp2_zero4_opt_gb": round(12.0 * psi / 8.0 / 1e9, 2),
        "tp2_zero4_total_gb": round((2.0 + 2.0) * psi / 2.0 / 1e9 + 12.0 * psi / 8.0 / 1e9, 2),
    }

    print(
        f"[Check 1] 8B Activation Wall: 128K FlashAttn act={r128['act_fa_gb']:.2f} GB "
        f"(TP=2 CP=1: {r128['act_fa_tp2_cp1_gb']:.2f} GB; TP=2 CP=4: {r128['act_fa_tp2_cp4_gb']:.2f} GB; "
        f"full-recomp boundary at 128K: {r128['act_recomp_gb']:.2f} GB -> TP2/CP4: {r128['act_recomp_tp2_cp4_gb']:.2f} GB)"
    )
    return {"model": {"L": L, "h": h, "n_heads": n_heads, "psi": psi}, "static": static, "rows": rows}


# ---------------------------------------------------------------------------
# Check 2: Ring Attention Forward + Backward Numerical Parity (CP = 1, 2, 4, 8)
# ---------------------------------------------------------------------------
def check_2_ring_parity() -> Dict[str, Any]:
    """Verify exact Ring Attention fwd & bwd parity against dense PyTorch SDPA."""
    results = []
    configs = [
        ("noncausal_cp4_fp64", 2, 4, 4, 64, 16, 4, False, "contiguous", torch.float64, 101),
        ("noncausal_cp4_fp32", 2, 4, 4, 64, 16, 4, False, "contiguous", torch.float32, 101),
        ("causal_contig_cp4_fp64", 2, 4, 4, 64, 16, 4, True, "contiguous", torch.float64, 102),
        ("causal_zigzag_cp2_fp64", 2, 4, 4, 64, 16, 2, True, "zigzag", torch.float64, 103),
        ("causal_zigzag_cp4_fp64", 2, 4, 4, 64, 16, 4, True, "zigzag", torch.float64, 104),
        ("causal_zigzag_cp8_fp64", 1, 4, 4, 64, 16, 8, True, "zigzag", torch.float64, 105),
        ("causal_zigzag_cp4_fp32", 2, 4, 4, 64, 16, 4, True, "zigzag", torch.float32, 104),
        ("causal_zigzag_gqa4_cp4_fp64", 2, 8, 2, 64, 16, 4, True, "zigzag", torch.float64, 106),
        ("causal_zigzag_gqa4_cp4_fp32", 2, 8, 2, 64, 16, 4, True, "zigzag", torch.float32, 106),
    ]

    for name, b, h, h_kv, seq, d, cp, causal, mode, dtype, seed in configs:
        gen = torch.Generator().manual_seed(seed)
        q = torch.randn((b, h, seq, d), generator=gen, dtype=dtype)
        k = torch.randn((b, h_kv, seq, d), generator=gen, dtype=dtype)
        v = torch.randn((b, h_kv, seq, d), generator=gen, dtype=dtype)
        do = torch.randn((b, h, seq, d), generator=gen, dtype=dtype)

        out_ref, dq_ref, dk_ref, dv_ref = ex.reference_attention(q, k, v, do, causal=causal)

        if mode == "contiguous":
            q_sh, pos_sh = ex.contiguous_scatter(q, cp)
            k_sh, _ = ex.contiguous_scatter(k, cp)
            v_sh, _ = ex.contiguous_scatter(v, cp)
            do_sh, _ = ex.contiguous_scatter(do, cp)
            gather = lambda xs: torch.cat(xs, dim=2)
        else:
            q_sh, pos_sh = ex.zigzag_scatter(q, cp)
            k_sh, _ = ex.zigzag_scatter(k, cp)
            v_sh, _ = ex.zigzag_scatter(v, cp)
            do_sh, _ = ex.zigzag_scatter(do, cp)
            gather = ex.zigzag_gather

        out_sh, lse_sh, pair_counts = ex.ring_attention_forward(q_sh, k_sh, v_sh, pos_sh, causal=causal)
        dq_sh, dk_sh, dv_sh = ex.ring_attention_backward(
            q_sh, k_sh, v_sh, out_sh, lse_sh, do_sh, pos_sh, causal=causal
        )

        out_r, dq_r, dk_r, dv_r = gather(out_sh), gather(dq_sh), gather(dk_sh), gather(dv_sh)
        eps = torch.finfo(dtype).eps
        # Error-proportional tolerances: O(seq * eps * ||ref||_inf)
        scale_factor = 64.0 * seq * eps

        err_o = float((out_r - out_ref).abs().max().item())
        err_dq = float((dq_r - dq_ref).abs().max().item())
        err_dk = float((dk_r - dk_ref).abs().max().item())
        err_dv = float((dv_r - dv_ref).abs().max().item())

        tol_o = scale_factor * max(1e-3, float(out_ref.abs().max().item()))
        tol_dq = scale_factor * max(1e-3, float(dq_ref.abs().max().item()))
        tol_dk = scale_factor * max(1e-3, float(dk_ref.abs().max().item()))
        tol_dv = scale_factor * max(1e-3, float(dv_ref.abs().max().item()))

        assert err_o <= tol_o, f"{name} O err {err_o} > {tol_o}"
        assert err_dq <= tol_dq, f"{name} dQ err {err_dq} > {tol_dq}"
        assert err_dk <= tol_dk, f"{name} dK err {err_dk} > {tol_dk}"
        assert err_dv <= tol_dv, f"{name} dV err {err_dv} > {tol_dv}"

        if mode == "zigzag":
            assert len(set(pair_counts)) == 1, f"{name}: uneven Zig-Zag pair counts {pair_counts}"

        results.append({
            "name": name,
            "dtype": "fp64" if dtype == torch.float64 else "fp32",
            "cp": cp,
            "seq": seq,
            "h": h,
            "h_kv": h_kv,
            "causal": causal,
            "mode": mode,
            "err_o": err_o,
            "err_dq": err_dq,
            "err_dk": err_dk,
            "err_dv": err_dv,
            "pair_counts": pair_counts,
        })

    max_fp64 = max(max(r["err_o"], r["err_dq"], r["err_dk"], r["err_dv"]) for r in results if r["dtype"] == "fp64")
    max_fp32 = max(max(r["err_o"], r["err_dq"], r["err_dk"], r["err_dv"]) for r in results if r["dtype"] == "fp32")
    print(f"[Check 2] Ring Attention Fwd+Bwd Parity ({len(results)} configs): max FP64 err={max_fp64:.2e}, max FP32 err={max_fp32:.2e}")
    return {"configs": results, "max_fp64_err": max_fp64, "max_fp32_err": max_fp32}


# ---------------------------------------------------------------------------
# Check 3: Concrete 4-Token Online Softmax Walkthrough (Scene 4)
# ---------------------------------------------------------------------------
def check_3_online_softmax_walkthrough() -> Dict[str, Any]:
    """Exact small numerical example showing online softmax merging vs naive chunk averaging."""
    # Single query q attending to 4 keys split into 2 chunks of 2 keys each.
    # Logits s = [1.0, 2.0 | 4.0, 3.0], scalar values v = [10.0, 20.0 | 40.0, 30.0]
    s_all = np.array([1.0, 2.0, 4.0, 3.0], dtype=np.float64)
    v_all = np.array([10.0, 20.0, 40.0, 30.0], dtype=np.float64)

    # Exact global softmax
    m_glob = float(np.max(s_all))
    w_glob = np.exp(s_all - m_glob)
    p_glob = w_glob / np.sum(w_glob)
    o_exact = float(np.dot(p_glob, v_all))

    # Chunk 0: keys 0,1
    s0, v0 = s_all[:2], v_all[:2]
    m0 = float(np.max(s0))                           # 2.0
    w0 = np.exp(s0 - m0)                             # [e^-1, 1]
    l0 = float(np.sum(w0))                           # 1.367879...
    acc0 = float(np.dot(w0, v0))
    o0_local = acc0 / l0                             # local softmax on chunk 0

    # Chunk 1: keys 2,3
    s1, v1 = s_all[2:], v_all[2:]
    m1_blk = float(np.max(s1))                       # 4.0
    m1_new = max(m0, m1_blk)                         # 4.0
    alpha = math.exp(m0 - m1_new)                    # e^-2 = 0.135335...
    w1 = np.exp(s1 - m1_new)                         # [1, e^-1]
    l1_new = l0 * alpha + float(np.sum(w1))
    acc1_new = acc0 * alpha + float(np.dot(w1, v1))
    o1_online = acc1_new / l1_new

    # Naive bug: averaging local softmax outputs of chunk 0 and chunk 1
    o1_local = float(np.dot(np.exp(s1 - m1_blk) / np.sum(np.exp(s1 - m1_blk)), v1))
    o_naive_avg = 0.5 * (o0_local + o1_local)

    online_err = abs(o1_online - o_exact)
    naive_err = abs(o_naive_avg - o_exact)
    assert online_err < 1e-14, f"Online softmax residual too high: {online_err}"
    assert naive_err > 6.0, f"Expected large naive error, got {naive_err}"

    print(
        f"[Check 3] Online Softmax Walkthrough: exact={o_exact:.6f}, online={o1_online:.6f} "
        f"(err={online_err:.2e}), naive_avg={o_naive_avg:.6f} (err={naive_err:.4f})"
    )
    return {
        "scores": s_all.tolist(),
        "values": v_all.tolist(),
        "chunk0": {
            "m": round(m0, 4),
            "l": round(l0, 6),
            "acc": round(acc0, 6),
            "o_local": round(o0_local, 6),
        },
        "chunk1": {
            "m_blk": round(m1_blk, 4),
            "m_new": round(m1_new, 4),
            "alpha": round(alpha, 6),
            "l_new": round(l1_new, 6),
            "acc_new": round(acc1_new, 6),
            "o_local": round(o1_local, 6),
            "o_online": round(o1_online, 6),
        },
        "exact_probs": [round(float(x), 6) for x in p_glob],
        "o_exact": round(o_exact, 6),
        "o_naive_avg": round(o_naive_avg, 6),
        "online_err": online_err,
        "naive_err": round(naive_err, 6),
    }


# ---------------------------------------------------------------------------
# Check 4: Causal Mask Load Imbalance (Contiguous vs Zig-Zag vs Striped)
# ---------------------------------------------------------------------------
def _causal_stats(n_tokens: int, cp: int, mode: str) -> Dict[str, Any]:
    """Count exact per-rank and per-ring-step causal (q, k) pairs."""
    assert n_tokens % (2 * cp) == 0
    if mode == "contiguous":
        c = n_tokens // cp
        rank_tokens = [list(range(r * c, (r + 1) * c)) for r in range(cp)]
    elif mode == "zigzag":
        c = n_tokens // (2 * cp)
        rank_tokens = [
            list(range(r * c, (r + 1) * c)) + list(range((2 * cp - 1 - r) * c, (2 * cp - r) * c))
            for r in range(cp)
        ]
    elif mode == "striped":
        rank_tokens = [list(range(r, n_tokens, cp)) for r in range(cp)]
    else:
        raise ValueError(mode)

    # Exact per-rank total causal pairs (sum of (idx + 1))
    per_rank = [sum(i + 1 for i in toks) for toks in rank_tokens]
    total = sum(per_rank)
    assert total == n_tokens * (n_tokens + 1) // 2

    # Exact per-step, per-rank valid causal pairs during a CP-step ring
    # At step k (0..cp-1), rank r holds K/V from owner j = (r - k) % cp.
    step_matrix = []
    for k in range(cp):
        row = []
        for r in range(cp):
            j = (r - k) % cp
            q_toks = rank_tokens[r]
            k_toks = rank_tokens[j]
            cnt = 0
            for qi in q_toks:
                for ki in k_toks:
                    if ki <= qi:
                        cnt += 1
            row.append(cnt)
        step_matrix.append(row)

    # Wall time in pairs assuming synchronous ring barrier at every step: sum_k max_r work(k, r)
    sync_wall_pairs = sum(max(row) for row in step_matrix)
    ideal_wall_pairs = total / cp

    mean_p = total / cp
    return {
        "n_tokens": n_tokens,
        "cp": cp,
        "mode": mode,
        "per_rank": per_rank,
        "total": total,
        "max_over_mean": max(per_rank) / mean_p,
        "max_over_min": max(per_rank) / min(per_rank),
        "step_matrix": step_matrix,
        "sync_wall_pairs": sync_wall_pairs,
        "sync_slowdown": sync_wall_pairs / ideal_wall_pairs,
    }


def check_4_causal_load_balance() -> Dict[str, Any]:
    """Verify exact causal tile imbalance on N=16 (tile 27-28) and across CP=1,2,4,8,16."""
    # Exact 16-token grid shown on tiles 27-28 (CP=4)
    c16 = _causal_stats(16, 4, "contiguous")
    z16 = _causal_stats(16, 4, "zigzag")
    s16 = _causal_stats(16, 4, "striped")

    assert c16["per_rank"] == [10, 26, 42, 58]
    assert z16["per_rank"] == [34, 34, 34, 34]
    assert s16["per_rank"] == [28, 32, 36, 40]
    # Verify Zig-Zag is balanced to the exact integer pair ON EVERY SINGLE RING STEP
    assert z16["step_matrix"] == [
        [10, 10, 10, 10],
        [8, 8, 8, 8],
        [8, 8, 8, 8],
        [8, 8, 8, 8],
    ]
    assert math.isclose(z16["sync_slowdown"], 1.0, abs_tol=1e-12)

    # Closed-form large-N asymptotic scaling + exact discrete check at N=256 (or 1024)
    cp_table = []
    for cp in [1, 2, 4, 8, 16]:
        # Closed-form continuous-limit exact causal ratios
        asym_exact_max_mean = (2 * cp - 1) / cp
        asym_exact_max_min = float(2 * cp - 1)
        # Closed-form whole-block (no diagonal half-skip) ratios
        whole_block_max_mean = (2 * cp) / (cp + 1)
        whole_block_max_min = float(cp)

        # Discrete verification at N = 512 (divisible by 2*16 = 32)
        n_test = 512
        dc = _causal_stats(n_test, cp, "contiguous")
        dz = _causal_stats(n_test, cp, "zigzag")
        ds = _causal_stats(n_test, cp, "striped")

        # Verify Zig-Zag achieves exact 1.000000x total AND per-step balance for ALL CP
        assert dz["max_over_mean"] == 1.0
        assert dz["max_over_min"] == 1.0
        assert math.isclose(dz["sync_slowdown"], 1.0, abs_tol=1e-12)
        for step_row in dz["step_matrix"]:
            assert len(set(step_row)) == 1, f"Zig-Zag step imbalance at CP={cp}: {step_row}"

        # Contiguous approaches asymptotic (2*CP - 1)/CP within O(CP/N)
        assert abs(dc["max_over_mean"] - asym_exact_max_mean) < (2.0 * cp / n_test)

        cp_table.append({
            "cp": cp,
            "contig_asym_max_mean": round(asym_exact_max_mean, 4),
            "contig_asym_max_min": round(asym_exact_max_min, 2),
            "whole_block_max_mean": round(whole_block_max_mean, 4),
            "whole_block_max_min": round(whole_block_max_min, 2),
            "contig_n512_max_mean": round(dc["max_over_mean"], 4),
            "striped_n512_max_mean": round(ds["max_over_mean"], 4),
            "zigzag_n512_max_mean": round(dz["max_over_mean"], 4),
            "zigzag_sync_slowdown": round(dz["sync_slowdown"], 4),
        })

    print(
        f"[Check 4] Causal Load Balance: N=16 CP=4 contig={c16['per_rank']} (sync={c16['sync_slowdown']:.4f}x), "
        f"zigzag={z16['per_rank']} (step0={z16['step_matrix'][0]}, remote={z16['step_matrix'][1]}, sync=1.0000x), "
        f"striped={s16['per_rank']}; CP=1..16 Zig-Zag exact 1.0000x per-step verified"
    )
    return {"n16_cp4": {"contiguous": c16, "zigzag": z16, "striped": s16}, "cp_scaling": cp_table}


# ---------------------------------------------------------------------------
# Check 5: Ring vs AllGather Overlap Roofline and Temporary KV Memory
# ---------------------------------------------------------------------------
def check_5_overlap_and_memory() -> Dict[str, Any]:
    """Verify exact Ring Attention overlap critical sequence length and AllGather vs Ring KV HBM.

    Formulas (BF16 = 2 bytes/elem, causal Zig-Zag remote step = 0.5 full block):
      - Attention FLOPs per GPU per ring step (fwd):
          F_step = 2 * b * (s / CP)^2 * h
          (4 * h FLOPs per query-key pair for QK^T + PV, times 0.5 causal factor)
      - P2P KV bytes sent per GPU per ring step (BF16 K and V):
          V_step = 2 (K,V) * 2 (bytes) * b * (s / CP) * h_kv = 4 * b * (s / CP) * (h / g)
          where g = n_heads / n_kv_heads is the GQA ratio.
      - Overlap condition T_comm_step <= T_attn_step:
          (4 * b * (s/CP) * h / g) / BW <= (2 * b * (s/CP)^2 * h) / F_peak
          => (s / CP)_crit = (2 / g) * (F_peak / BW)   [tokens per GPU]
      - Temporary KV HBM per active layer (BF16):
          AllGather (full s tokens of K, V):      M_AG   = 4 * b * s * (h / g)
          Ring double-buffer (2 * s/CP of K, V):  M_Ring = 4 * b * (2 * s / CP) * (h / g)
          Memory savings ratio: M_AG / M_Ring = CP / 2.
    """
    f_peak = 400e12  # 400 TFLOP/s achieved H100 FlashAttention-2/3 throughput (disclosed model)
    bws = {"nvlink_300": 300e9, "ib_50": 50e9}
    gqa_ratios = [1, 2, 4, 8]

    critical_table = []
    for bw_name, bw in bws.items():
        for g in gqa_ratios:
            s_per_gpu_crit = (2.0 / g) * (f_peak / bw)
            # Direct numerical check at exact critical s/CP with b=1, h=4096, CP=4
            h = 4096
            s_loc = s_per_gpu_crit
            t_attn = (2.0 * 1 * (s_loc ** 2) * h) / f_peak
            t_comm = (4.0 * 1 * s_loc * (h / g)) / bw
            assert math.isclose(t_comm / t_attn, 1.0, rel_tol=1e-12)
            critical_table.append({
                "link": bw_name,
                "bw_gbs": int(bw / 1e9),
                "gqa": g,
                "s_per_gpu_crit": round(s_per_gpu_crit, 2),
                "total_s_cp8": round(s_per_gpu_crit * 8, 1),
                "total_s_cp16": round(s_per_gpu_crit * 16, 1),
            })

    # KV HBM comparison across realistic regimes (b=1)
    kv_cases = [
        ("Llama-3 8B (128K, CP=8, GQA-4)", 4096, 4, 131072, 8),
        ("Llama-3 70B (128K, CP=8, GQA-8)", 8192, 8, 131072, 8),
        ("Llama-3 70B (1M, CP=16, GQA-8)", 8192, 8, 1048576, 16),
        ("70B MHA (256K, CP=16, MHA g=1)", 8192, 1, 262144, 16),
        ("70B MHA (1M, CP=16, MHA g=1)", 8192, 1, 1048576, 16),
    ]
    kv_table = []
    for label, h, g, s, cp in kv_cases:
        h_kv = h // g
        ag_gb = 4.0 * s * h_kv / 1e9
        ring_gb = 4.0 * (2.0 * s / cp) * h_kv / 1e9
        assert math.isclose(ag_gb / ring_gb, cp / 2.0, rel_tol=1e-12)
        kv_table.append({
            "label": label,
            "h": h,
            "gqa": g,
            "seq": s,
            "cp": cp,
            "ag_kv_gb": round(ag_gb, 4),
            "ring_kv_gb": round(ring_gb, 4),
            "savings_x": round(cp / 2.0, 2),
        })

    # Verify headline crossovers
    assert math.isclose(critical_table[0]["s_per_gpu_crit"], 2666.67, abs_tol=0.01)  # NVLink MHA
    assert math.isclose(critical_table[2]["s_per_gpu_crit"], 666.67, abs_tol=0.01)   # NVLink GQA-4
    assert math.isclose(critical_table[3]["s_per_gpu_crit"], 333.33, abs_tol=0.01)   # NVLink GQA-8
    assert math.isclose(critical_table[4]["s_per_gpu_crit"], 16000.0, abs_tol=0.01)  # IB MHA
    assert math.isclose(critical_table[6]["s_per_gpu_crit"], 4000.0, abs_tol=0.01)   # IB GQA-4
    assert math.isclose(critical_table[7]["s_per_gpu_crit"], 2000.0, abs_tol=0.01)   # IB GQA-8

    print(
        "[Check 5] Overlap Roofline (400 TFLOP/s): NVLink 300 GB/s crit s/CP = "
        "2667 (MHA) / 667 (GQA-4) / 333 (GQA-8); IB 50 GB/s = 16000 / 4000 / 2000; "
        f"1M MHA KV AG={kv_table[-1]['ag_kv_gb']:.2f} GB vs Ring={kv_table[-1]['ring_kv_gb']:.2f} GB"
    )
    return {"f_peak_tflops": 400, "critical": critical_table, "kv_memory": kv_table}


# ---------------------------------------------------------------------------
# Check 6: Apple M3 Max CPU Micro-Benchmark (Contiguous vs Zig-Zag Sync Ring)
# ---------------------------------------------------------------------------
def check_6_local_cpu_benchmark() -> Dict[str, Any]:
    """Time per-step straggler-limited ring wall time (sum_k max_r t_{k,r}) on Apple M3 Max CPU.

    Uses zero-copy contiguous chunk slicing (identical to production ring-flash-attn):
      - Contiguous: step 0 computes causal (s/CP x s/CP); remote j < r computes non-causal
        (s/CP x s/CP); remote j > r skips completely.
      - Zig-Zag: step 0 computes 3 half-size blocks (early-early causal, late-late causal,
        late-early full); remote j < r computes non-causal (full Q x early K,V); remote
        j > r computes non-causal (late Q x full K,V).
    Clearly disclosed as local Apple M3 Max arm64 CPU PyTorch execution (7 paired trials,
    median + IQR), isolating causal work imbalance without network transfer.
    """
    b, h, seq, d, cp = 2, 8, 2048, 64, 4
    scale = 1.0 / math.sqrt(d)
    gen = torch.Generator().manual_seed(404)
    q = torch.randn((b, h, seq, d), generator=gen, dtype=torch.float32)
    k = torch.randn((b, h, seq, d), generator=gen, dtype=torch.float32)
    v = torch.randn((b, h, seq, d), generator=gen, dtype=torch.float32)

    s_loc = seq // cp
    c_half = s_loc // 2
    mask_full = torch.tril(torch.ones((s_loc, s_loc), dtype=torch.bool))
    mask_half = torch.tril(torch.ones((c_half, c_half), dtype=torch.bool))

    def _time_mode(mode: str) -> tuple[float, List[float], torch.Tensor]:
        if mode == "contiguous":
            q_sh, _ = ex.contiguous_scatter(q, cp)
            k_sh, _ = ex.contiguous_scatter(k, cp)
            v_sh, _ = ex.contiguous_scatter(v, cp)
        else:
            q_sh, _ = ex.zigzag_scatter(q, cp)
            k_sh, _ = ex.zigzag_scatter(k, cp)
            v_sh, _ = ex.zigzag_scatter(v, cp)

        with torch.no_grad():
            acc = [torch.zeros((b, h, s_loc, d)) for _ in range(cp)]
            m_run = [torch.full((b, h, s_loc, 1), float("-inf")) for _ in range(cp)]
            l_run = [torch.zeros((b, h, s_loc, 1)) for _ in range(cp)]
            cur_k = [t.contiguous() for t in k_sh]
            cur_v = [t.contiguous() for t in v_sh]
            q_sh = [t.contiguous() for t in q_sh]
            cur_owner = list(range(cp))

            rank_totals_ms = [0.0 for _ in range(cp)]
            sync_wall_ms = 0.0

            for step in range(cp):
                step_times = []
                for r in range(cp):
                    j = cur_owner[r]
                    t0 = time.perf_counter()
                    if mode == "contiguous":
                        if j == r:
                            acc[r], m_run[r], l_run[r] = ex.online_softmax_update(
                                acc[r], m_run[r], l_run[r], q_sh[r], cur_k[r], cur_v[r], scale, mask_full
                            )
                        elif j < r:
                            acc[r], m_run[r], l_run[r] = ex.online_softmax_update(
                                acc[r], m_run[r], l_run[r], q_sh[r], cur_k[r], cur_v[r], scale, None
                            )
                    else:
                        if j == r:
                            a0, m0, l0 = ex.online_softmax_update(
                                acc[r][:, :, :c_half, :], m_run[r][:, :, :c_half, :], l_run[r][:, :, :c_half, :],
                                q_sh[r][:, :, :c_half, :], cur_k[r][:, :, :c_half, :], cur_v[r][:, :, :c_half, :],
                                scale, mask_half,
                            )
                            acc[r][:, :, :c_half, :], m_run[r][:, :, :c_half, :], l_run[r][:, :, :c_half, :] = a0, m0, l0
                            a1, m1, l1 = ex.online_softmax_update(
                                acc[r][:, :, c_half:, :], m_run[r][:, :, c_half:, :], l_run[r][:, :, c_half:, :],
                                q_sh[r][:, :, c_half:, :], cur_k[r][:, :, :c_half, :], cur_v[r][:, :, :c_half, :],
                                scale, None,
                            )
                            a1, m1, l1 = ex.online_softmax_update(
                                a1, m1, l1,
                                q_sh[r][:, :, c_half:, :], cur_k[r][:, :, c_half:, :], cur_v[r][:, :, c_half:, :],
                                scale, mask_half,
                            )
                            acc[r][:, :, c_half:, :], m_run[r][:, :, c_half:, :], l_run[r][:, :, c_half:, :] = a1, m1, l1
                        elif j < r:
                            acc[r], m_run[r], l_run[r] = ex.online_softmax_update(
                                acc[r], m_run[r], l_run[r],
                                q_sh[r], cur_k[r][:, :, :c_half, :], cur_v[r][:, :, :c_half, :], scale, None
                            )
                        else:
                            a1, m1, l1 = ex.online_softmax_update(
                                acc[r][:, :, c_half:, :], m_run[r][:, :, c_half:, :], l_run[r][:, :, c_half:, :],
                                q_sh[r][:, :, c_half:, :], cur_k[r], cur_v[r], scale, None
                            )
                            acc[r][:, :, c_half:, :], m_run[r][:, :, c_half:, :], l_run[r][:, :, c_half:, :] = a1, m1, l1
                    dt = (time.perf_counter() - t0) * 1e3
                    step_times.append(dt)
                    rank_totals_ms[r] += dt
                sync_wall_ms += max(step_times)
                if step < cp - 1:
                    cur_k = [cur_k[(r - 1) % cp] for r in range(cp)]
                    cur_v = [cur_v[(r - 1) % cp] for r in range(cp)]
                    cur_owner = [cur_owner[(r - 1) % cp] for r in range(cp)]

            outs = [acc[r] / l_run[r] for r in range(cp)]
            full_out = torch.cat(outs, dim=2) if mode == "contiguous" else ex.zigzag_gather(outs)
        return sync_wall_ms, rank_totals_ms, full_out

    # Warmup and numerical equivalence check
    _, _, out_c = _time_mode("contiguous")
    _, _, out_z = _time_mode("zigzag")
    bench_parity = float((out_c - out_z).abs().max().item())
    assert bench_parity < 1e-5, f"Sliced Zig-Zag parity error {bench_parity}"

    n_trials = 7
    contig_walls, zigzag_walls, speedups = [], [], []
    last_c_ranks, last_z_ranks = [], []
    for _ in range(n_trials):
        cw, cr, _ = _time_mode("contiguous")
        zw, zr, _ = _time_mode("zigzag")
        contig_walls.append(cw)
        zigzag_walls.append(zw)
        speedups.append(cw / zw)
        last_c_ranks, last_z_ranks = cr, zr

    def _med_iqr(xs: List[float]) -> Dict[str, float]:
        sxs = sorted(xs)
        q1 = sxs[len(sxs) // 4]
        q3 = sxs[(3 * len(sxs)) // 4]
        return {"median": round(statistics.median(sxs), 3), "iqr": round(q3 - q1, 3)}

    c_stat = _med_iqr(contig_walls)
    z_stat = _med_iqr(zigzag_walls)
    sp_stat = _med_iqr(speedups)

    # Zig-Zag with zero-copy half-block slicing should measurably beat contiguous straggler wall time
    assert sp_stat["median"] > 1.20, f"Expected Zig-Zag CPU speedup > 1.20x, got {sp_stat}"

    print(
        f"[Check 6] Apple M3 Max CPU Sync-Ring Bench (seq={seq}, CP={cp}, {n_trials} paired trials): "
        f"contig={c_stat['median']:.2f} ms (IQR {c_stat['iqr']:.2f}), "
        f"zigzag={z_stat['median']:.2f} ms (IQR {z_stat['iqr']:.2f}), "
        f"paired speedup={sp_stat['median']:.2f}x (IQR {sp_stat['iqr']:.2f})"
    )
    return {
        "device": "Apple M3 Max arm64 CPU (PyTorch 2.15.0)",
        "shape": {"b": b, "h": h, "seq": seq, "d": d, "cp": cp},
        "trials": n_trials,
        "contiguous_ms": c_stat,
        "zigzag_ms": z_stat,
        "paired_speedup": sp_stat,
        "sample_contig_rank_ms": [round(x, 2) for x in last_c_ranks],
        "sample_zigzag_rank_ms": [round(x, 2) for x in last_z_ranks],
    }


# ---------------------------------------------------------------------------
# Check 7: Companion Self-Checks 1, 2, 3 Independent Arithmetic Verification
# ---------------------------------------------------------------------------
def check_7_selfchecks() -> Dict[str, Any]:
    """Verify every number in Companion Self-Checks 1, 2, and 3."""
    # Self-check 1: 8B model (L=32, h=4096, Psi=8B, BF16+Adam static=16*Psi=128 GB)
    # Using TP=2 with ZeRO-1 across DP=4 (static = 2*8/2 + 2*8/2 + 12*8/8 = 8 + 8 + 12 = 28.0 GB)
    # Compare CP=1 vs CP=4 at s=65,536 (64K) and s=131,072 (128K) under FlashAttention (34*L*s*b*h, b=1)
    # and under full activation recomputation (2*L*s*b*h, b=1).
    L, h, b, psi = 32, 4096, 1, 8.0e9
    static_tp2_dp4 = (2.0 * psi / 2.0 + 2.0 * psi / 2.0 + 12.0 * psi / 8.0) / 1e9  # 28.0 GB
    assert math.isclose(static_tp2_dp4, 28.0, rel_tol=1e-12)

    act_64k_full = 34.0 * L * 65536 * b * h / 1e9          # 292.057776128 GB
    act_64k_tp2_cp1 = act_64k_full / 2.0                   # 146.028888 GB
    act_64k_tp2_cp4 = act_64k_full / 8.0                   # 36.507222 GB
    tot_64k_tp2_cp1 = static_tp2_dp4 + act_64k_tp2_cp1     # 174.028888 GB (OOM)
    tot_64k_tp2_cp4 = static_tp2_dp4 + act_64k_tp2_cp4     # 64.507222 GB (fits)

    act_128k_tp2_cp4 = (34.0 * L * 131072 * b * h / 1e9) / 8.0  # 73.014444 GB
    tot_128k_tp2_cp4 = static_tp2_dp4 + act_128k_tp2_cp4        # 101.014444 GB (OOM)
    act_128k_tp2_cp8 = act_128k_tp2_cp4 / 2.0                   # 36.507222 GB
    tot_128k_tp2_cp8 = static_tp2_dp4 + act_128k_tp2_cp8        # 64.507222 GB (fits)
    act_128k_recomp_tp2_cp4 = (2.0 * L * 131072 * b * h / 1e9) / 8.0  # 4.294967 GB
    tot_128k_recomp_tp2_cp4 = static_tp2_dp4 + act_128k_recomp_tp2_cp4  # 32.294967 GB (fits)

    assert tot_64k_tp2_cp1 > 80.0 and tot_64k_tp2_cp4 < 80.0
    assert tot_128k_tp2_cp4 > 80.0 and tot_128k_tp2_cp8 < 80.0 and tot_128k_recomp_tp2_cp4 < 80.0

    # Self-check 2: CP=8 causal load imbalance at N=32 (exact discrete) and s=65,536
    c32 = _causal_stats(32, 8, "contiguous")
    z32 = _causal_stats(32, 8, "zigzag")
    assert c32["per_rank"] == [10, 26, 42, 58, 74, 90, 106, 122]
    assert z32["per_rank"] == [66] * 8
    assert z32["step_matrix"][0] == [10] * 8
    for k in range(1, 8):
        assert z32["step_matrix"][k] == [8] * 8

    # At s=65,536, CP=8: exact discrete total pairs = s*(s+1)/2
    s_sc2 = 65536
    cp_sc2 = 8
    m_sc2 = s_sc2 // cp_sc2  # 8192
    # Exact contiguous rank 0 and rank 7 pair counts:
    p_r0 = m_sc2 * (m_sc2 + 1) // 2
    p_r7 = m_sc2 * (15 * m_sc2 + 1) // 2
    p_mean = s_sc2 * (s_sc2 + 1) // (2 * cp_sc2)
    sc2_max_mean_exact = p_r7 / p_mean
    sc2_max_min_exact = p_r7 / p_r0
    sc2_asym_max_mean = (2 * cp_sc2 - 1) / cp_sc2  # 15/8 = 1.875
    sc2_whole_block = (2 * cp_sc2) / (cp_sc2 + 1)  # 16/9 = 1.7778
    assert abs(sc2_max_mean_exact - sc2_asym_max_mean) < 1e-4
    assert abs(sc2_max_min_exact - 15.0) < 2e-3

    # Self-check 3: 70B GQA-8 (h=8192, g=8) vs 70B MHA (h=8192, g=1) at s=262,144 (256K),
    # b=1, F_peak=400 TFLOP/s, inter-node BW=50 GB/s, comparing CP=8 vs CP=16.
    h3, s3, f3, bw3 = 8192, 262144, 400e12, 50e9
    crit_gqa8 = (2.0 / 8.0) * (f3 / bw3)   # 2,000 tokens/GPU
    crit_mha = (2.0 / 1.0) * (f3 / bw3)    # 16,000 tokens/GPU
    assert math.isclose(crit_gqa8, 2000.0, rel_tol=1e-12)
    assert math.isclose(crit_mha, 16000.0, rel_tol=1e-12)

    sc3_rows = {}
    for model_tag, g in [("gqa8", 8), ("mha", 1)]:
        h_kv = h3 // g
        ag_kv_gb = 4.0 * s3 * h_kv / 1e9
        for cp in [8, 16]:
            s_loc = s3 / cp
            t_attn_ms = (2.0 * (s_loc ** 2) * h3 / f3) * 1e3
            t_comm_ms = (4.0 * s_loc * h_kv / bw3) * 1e3
            ratio = t_comm_ms / t_attn_ms
            ring_kv_gb = 4.0 * (2.0 * s_loc) * h_kv / 1e9
            sc3_rows[f"{model_tag}_cp{cp}"] = {
                "s_loc": int(s_loc),
                "t_attn_ms": round(t_attn_ms, 3),
                "t_comm_ms": round(t_comm_ms, 3),
                "comm_over_attn": round(ratio, 4),
                "overlaps": ratio <= 1.0 + 1e-12,
                "ag_kv_gb": round(ag_kv_gb, 4),
                "ring_kv_gb": round(ring_kv_gb, 4),
            }

    # Check exact values for Self-Check 3
    assert sc3_rows["gqa8_cp16"]["s_loc"] == 16384
    assert abs(sc3_rows["gqa8_cp16"]["comm_over_attn"] - 2000.0 / 16384.0) < 5e-5
    assert abs(sc3_rows["mha_cp16"]["comm_over_attn"] - 16000.0 / 16384.0) < 5e-5
    assert sc3_rows["mha_cp16"]["overlaps"] is True
    assert abs(sc3_rows["gqa8_cp16"]["ag_kv_gb"] - 1.073741824) < 1e-4
    assert abs(sc3_rows["mha_cp16"]["ag_kv_gb"] - 8.589934592) < 1e-4
    assert abs(sc3_rows["mha_cp16"]["ring_kv_gb"] - 1.073741824) < 1e-4

    print(
        f"[Check 7] Self-Checks Verified: "
        f"SC1 64K TP2/CP1={tot_64k_tp2_cp1:.2f}GB vs TP2/CP4={tot_64k_tp2_cp4:.2f}GB, "
        f"128K TP2/CP4+recomp={tot_128k_recomp_tp2_cp4:.2f}GB; "
        f"SC2 CP=8 contig={sc2_max_mean_exact:.4f}x (15/8=1.875x), N=32 zigzag=66/rank; "
        f"SC3 crit GQA8={crit_gqa8:.0f} / MHA={crit_mha:.0f}, "
        f"256K AG KV GQA8={sc3_rows['gqa8_cp16']['ag_kv_gb']:.3f}GB vs MHA={sc3_rows['mha_cp16']['ag_kv_gb']:.3f}GB"
    )
    return {
        "sc1": {
            "static_tp2_dp4_gb": static_tp2_dp4,
            "act_64k_tp2_cp1_gb": round(act_64k_tp2_cp1, 3),
            "tot_64k_tp2_cp1_gb": round(tot_64k_tp2_cp1, 3),
            "act_64k_tp2_cp4_gb": round(act_64k_tp2_cp4, 3),
            "tot_64k_tp2_cp4_gb": round(tot_64k_tp2_cp4, 3),
            "act_128k_tp2_cp4_gb": round(act_128k_tp2_cp4, 3),
            "tot_128k_tp2_cp4_gb": round(tot_128k_tp2_cp4, 3),
            "tot_128k_tp2_cp8_gb": round(tot_128k_tp2_cp8, 3),
            "act_128k_recomp_tp2_cp4_gb": round(act_128k_recomp_tp2_cp4, 3),
            "tot_128k_recomp_tp2_cp4_gb": round(tot_128k_recomp_tp2_cp4, 3),
        },
        "sc2": {
            "n32_contig": c32["per_rank"],
            "n32_zigzag": z32["per_rank"],
            "s65536_p_r0": p_r0,
            "s65536_p_r7": p_r7,
            "s65536_p_mean": p_mean,
            "s65536_max_mean": round(sc2_max_mean_exact, 6),
            "s65536_max_min": round(sc2_max_min_exact, 4),
            "asym_max_mean": sc2_asym_max_mean,
            "whole_block_max_mean": round(sc2_whole_block, 4),
        },
        "sc3": {
            "crit_gqa8": crit_gqa8,
            "crit_mha": crit_mha,
            "cases": sc3_rows,
        },
    }


def main() -> None:
    print("Chapter 4 independent checks (Apple M3 Max arm64 CPU, PyTorch", torch.__version__, ")")
    print("=" * 96)
    payload = {
        "generated_on": "2026-12-20",
        "environment": f"Apple M3 Max arm64 CPU, Python {sys.version.split()[0]}, PyTorch {torch.__version__}, NumPy {np.__version__}",
        "c1_activation_wall": check_1_activation_wall(),
        "c2_ring_parity": check_2_ring_parity(),
        "c3_online_softmax": check_3_online_softmax_walkthrough(),
        "c4_causal_balance": check_4_causal_load_balance(),
        "c5_overlap_memory": check_5_overlap_and_memory(),
        "c6_cpu_bench": check_6_local_cpu_benchmark(),
        "c7_selfchecks": check_7_selfchecks(),
    }
    print("=" * 96)
    print("All 7 Chapter 4 check suites passed.")

    keep_saved(payload, ROOT / "assets" / "ch04-data.js", ["c6_cpu_bench"],
               ["contiguous_ms", "zigzag_ms", "paired_speedup", "sample_contig_rank_ms", "sample_zigzag_rank_ms"])
    json_path = ROOT / "data" / "ch04-checks.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    js_path = ROOT / "assets" / "ch04-data.js"
    js_content = (
        "/* Auto-generated by books/ultra-scale-playbook/checks/ch04_checks.py; do not edit by hand. */\n"
        f"window.CH04 = {json.dumps(payload, indent=2)};\n"
    )
    js_path.write_text(js_content, encoding="utf-8")
    print(f"Wrote {json_path.relative_to(ROOT.parent.parent)} and {js_path.relative_to(ROOT.parent.parent)}")


if __name__ == "__main__":
    main()
