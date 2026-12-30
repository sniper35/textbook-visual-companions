"""Chapter 7 verification suite: All about Transformer inference.

Independently verifies every formula, hardware table, roofline crossover,
Pop Quiz, Exercises 7.1-7.7, book-slip audit, JAX multi-device sharded KV-cache
decode equivalence, speculative sampling exactness, and Appendix A-C bounds for
Austin et al., *How to Scale Your Model: A Systems View of LLMs on TPUs*
(Google DeepMind, 2025), Chapter 7 (book pp. 77-101, PDF pp. 78-102).

Saves a clean JS data bundle to `books/how-to-scale-your-model/assets/ch07-data.js`.
Runs locally on Apple M3 Max (arm64) with 8 virtual XLA CPU devices; no physical
Cloud TPU or external GPU box is used.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from ch07_examples import (
    HardwareSpec,
    ModelSpec,
    PagedPrefixCache,
    decode_step_metrics,
    dense_prefill_reference,
    expected_speculative_tokens,
    init_gqa_block,
    make_2d_kv_decode_step,
    speculative_step_sample,
)

# ---------------------------------------------------------------------------
# Hardware specs from Chapter 2 (book p. 19, PDF p. 20)
# ---------------------------------------------------------------------------
TPU_V5E = HardwareSpec("TPU v5e", 16e9, 8.1e11, 1.97e14, 3.94e14, 9.0e10, 1e-6)
TPU_V5P = HardwareSpec("TPU v5p", 96e9, 2.8e12, 4.59e14, 9.18e14, 1.8e11, 1e-6)
TPU_V6E = HardwareSpec("TPU v6e", 32e9, 1.6e12, 9.20e14, 1.84e15, 1.8e11, 1e-6)
# Book p. 8 / p. 80 / p. 85 rounded TPU v5e spec (0.82 TB/s HBM, 1.97e14 FLOPs/s)
TPU_V5E_BOOK82 = HardwareSpec("TPU v5e (p.85 rounded)", 16e9, 8.2e11, 1.97e14, 3.94e14, 9.0e10, 1e-6)

LLAMA2_13B_MHA = ModelSpec("LLaMA 2-13B (MHA)", 40, 5120, 13824, 40, 40, 128, 32000, 3, False)
LLAMA2_13B_GQA = ModelSpec("LLaMA 2-13B (1:5 GQA)", 40, 5120, 13824, 40, 8, 128, 32000, 3, False)
LLAMA3_8B = ModelSpec("LLaMA 3-8B", 32, 4096, 14336, 32, 8, 128, 128256, 3, False)
LLAMA3_70B = ModelSpec("LLaMA 3-70B", 80, 8192, 28672, 64, 8, 128, 128256, 3, False)
EX7_MODEL = ModelSpec("Ch 7 Exercise Model", 64, 4096, 16384, 32, 8, 256, 32128, 3, True)


def check_7_1_rooflines() -> dict:
    print("=== 7.1 Linear & Attention Rooflines (pp. 79-82) ===")
    # Linear matmul critical batch size B_crit = (w_bytes * C) / (2 * W_HBM)
    b_crit_v5e_bf16 = TPU_V5E.flops_bf16 / TPU_V5E.hbm_bw
    b_crit_v5e_w8a16 = (1.0 * TPU_V5E.flops_bf16) / (2.0 * TPU_V5E.hbm_bw)
    b_crit_v5e_w8a8 = (1.0 * TPU_V5E.flops_int8) / (2.0 * TPU_V5E.hbm_bw)
    b_crit_v5e_w4a8 = (0.5 * TPU_V5E.flops_int8) / (2.0 * TPU_V5E.hbm_bw)
    b_crit_v5e_book82 = TPU_V5E_BOOK82.flops_bf16 / TPU_V5E_BOOK82.hbm_bw
    b_crit_v5p_bf16 = TPU_V5P.flops_bf16 / TPU_V5P.hbm_bw
    b_crit_v6e_bf16 = TPU_V6E.flops_bf16 / TPU_V6E.hbm_bw

    # Independent finite-D,F check of exact arithmetic intensity 2BDF / (2BD + 2DF + 2BF)
    D, F = 8192, 28672
    B_test = 240
    ai_exact = (2 * B_test * D * F) / (2 * B_test * D + 2 * D * F + 2 * B_test * F)
    ai_approx = float(B_test)
    rel_diff = abs(ai_exact - ai_approx) / ai_approx
    assert rel_diff < 0.04, f"large D,F approx error too big: {rel_diff}"

    # Verify Flash Attention arithmetic intensity I = ST / (S + T)
    for T in [64, 240, 480, 1024, 8192]:
        # Prefill: S = T -> 4 B T^2 D / (8 B T D) = T / 2
        ai_prefill = (4.0 * T * T) / (4.0 * T + 4.0 * T)
        assert abs(ai_prefill - T / 2.0) < 1e-12
    # Decode: T = 1, S = 8192 -> S / (S + 1)
    ai_decode_8k = 8192.0 / 8193.0
    assert 0.999 < ai_decode_8k < 1.0
    # Prefill attention becomes compute-bound on v5e bf16 when T/2 >= I_crit
    t_attn_crit_v5e = 2.0 * b_crit_v5e_bf16
    t_attn_crit_book = 2.0 * b_crit_v5e_book82

    print(f"TPU v5e (Ch 2 W=8.1e11): bf16 B_crit = {b_crit_v5e_bf16:.2f}, "
          f"W8A16 = {b_crit_v5e_w8a16:.2f}, W8A8 = {b_crit_v5e_w8a8:.2f}, W4A8 = {b_crit_v5e_w4a8:.2f}")
    print(f"TPU v5e (p.80 W=8.2e11): bf16 B_crit = {b_crit_v5e_book82:.2f} (book rounds to 240)")
    print(f"TPU v5p bf16 B_crit = {b_crit_v5p_bf16:.2f}; TPU v6e bf16 B_crit = {b_crit_v6e_bf16:.2f}")
    print(f"Prefill Flash Attention compute-bound cutoff: T > {t_attn_crit_v5e:.1f} "
          f"(book p. 81: > 480 using {t_attn_crit_book:.1f})")
    print(f"Decode Flash Attention intensity at S=8192: I = {ai_decode_8k:.5f} FLOPs/byte "
          f"({b_crit_v5e_bf16 / ai_decode_8k:.1f}x below v5e ridge)")

    assert abs(b_crit_v5e_book82 - 240.2439) < 1e-3
    assert abs(b_crit_v5e_bf16 - 243.2099) < 1e-3
    assert abs(b_crit_v5e_w8a16 - 121.6049) < 1e-3
    assert abs(b_crit_v5p_bf16 - 163.9286) < 1e-3
    assert abs(b_crit_v6e_bf16 - 575.0) < 1e-9

    return {
        "v5e": {
            "hbm_bw": TPU_V5E.hbm_bw, "flops_bf16": TPU_V5E.flops_bf16,
            "flops_int8": TPU_V5E.flops_int8, "ici_bidi": TPU_V5E.ici_bidi_bw,
            "b_crit_bf16": round(b_crit_v5e_bf16, 2),
            "b_crit_w8a16": round(b_crit_v5e_w8a16, 2),
            "b_crit_w8a8": round(b_crit_v5e_w8a8, 2),
            "b_crit_w4a8": round(b_crit_v5e_w4a8, 2),
            "t_attn_crit": round(t_attn_crit_v5e, 1),
        },
        "v5p": {
            "hbm_bw": TPU_V5P.hbm_bw, "flops_bf16": TPU_V5P.flops_bf16,
            "flops_int8": TPU_V5P.flops_int8, "ici_bidi": TPU_V5P.ici_bidi_bw,
            "b_crit_bf16": round(b_crit_v5p_bf16, 2),
        },
        "v6e": {
            "hbm_bw": TPU_V6E.hbm_bw, "flops_bf16": TPU_V6E.flops_bf16,
            "flops_int8": TPU_V6E.flops_int8, "ici_bidi": TPU_V6E.ici_bidi_bw,
            "b_crit_bf16": round(b_crit_v6e_bf16, 2),
        },
        "ai_decode_8k": round(ai_decode_8k, 5),
    }


def check_pop_quiz() -> dict:
    print("\n=== Pop Quiz (book p. 82, PDF p. 83) ===")
    P_params = 30e9
    w_bytes = 1.0  # int8 weights -> 30 GB
    kv_per_tok = 100e3  # 100 kB/tok
    S = 8192
    kv_per_seq_exact = kv_per_tok * S  # 819.2 MB
    kv_per_seq_book = 819e6            # book rounds 819.2 MB -> 819 MB
    n_chips = 16
    W_tot = n_chips * TPU_V5E.hbm_bw       # 1.296e13 B/s
    C_tot = n_chips * TPU_V5E.flops_bf16   # 3.152e15 FLOPs/s

    # B = 4 (both attention and MLP are HBM-bound)
    t_b4_attn = (4 * kv_per_seq_exact) / W_tot
    t_b4_mlp_hbm = (P_params * w_bytes) / W_tot
    t_b4_mlp_math = (2 * 4 * P_params) / C_tot
    t_b4_exact = t_b4_attn + max(t_b4_mlp_math, t_b4_mlp_hbm)
    t_b4_book = (4 * kv_per_seq_book + P_params * w_bytes) / W_tot
    assert t_b4_mlp_hbm > t_b4_mlp_math

    # B = 256 (MLP is compute-bound since 256 > B_crit = 121.6 for W8A16)
    t_b256_attn = (256 * kv_per_seq_exact) / W_tot
    t_b256_mlp_hbm = (P_params * w_bytes) / W_tot
    t_b256_mlp_math = (2 * 256 * P_params) / C_tot
    t_b256_exact = t_b256_attn + max(t_b256_mlp_math, t_b256_mlp_hbm)
    t_b256_book = (256 * kv_per_seq_book) / W_tot + (2 * 256 * P_params) / C_tot
    assert t_b256_mlp_math > t_b256_mlp_hbm

    # Check HBM capacity at B=256: 30 GB + 256 * 0.8192 GB = 239.72 GB <= 256 GB
    hbm_b256_gb = (P_params * w_bytes + 256 * kv_per_seq_exact) / 1e9
    assert hbm_b256_gb < 16 * 16.0

    print(f"B=4  : T_attn={t_b4_attn*1e3:.3f} ms, T_mlp_hbm={t_b4_mlp_hbm*1e3:.3f} ms, "
          f"T_mlp_math={t_b4_mlp_math*1e3:.3f} ms -> T_step={t_b4_exact*1e3:.3f} ms "
          f"(book ~2.5 ms; book expr={t_b4_book*1e3:.3f} ms), thr={4/t_b4_exact:.1f} tok/s")
    print(f"B=256: T_attn={t_b256_attn*1e3:.3f} ms, T_mlp_math={t_b256_mlp_math*1e3:.3f} ms "
          f"(> HBM {t_b256_mlp_hbm*1e3:.3f} ms) -> T_step={t_b256_exact*1e3:.3f} ms "
          f"(book ~21 ms; book expr={t_b256_book*1e3:.3f} ms), thr={256/t_b256_exact:.1f} tok/s")
    print(f"HBM at B=256: {hbm_b256_gb:.2f} GB / 256.00 GB (fits)")

    assert abs(t_b4_exact * 1e3 - 2.5677) < 1e-3
    assert abs(t_b256_exact * 1e3 - 21.0548) < 1e-3

    return {
        "b4_ms": round(t_b4_exact * 1e3, 3),
        "b4_thr": round(4.0 / t_b4_exact, 1),
        "b256_ms": round(t_b256_exact * 1e3, 3),
        "b256_thr": round(256.0 / t_b256_exact, 1),
        "hbm_b256_gb": round(hbm_b256_gb, 2),
    }


def check_llama2_13b_tables() -> dict:
    print("\n=== 7.1.6-7.1.7 LLaMA 2-13B Memory & Step-Time Tables (pp. 84-85) ===")
    m = LLAMA2_13B_MHA
    ffw = m.L * 3 * m.D * m.F
    attn = m.L * 2 * m.D * m.H * (m.N + m.K)
    vocab = 2 * m.V * m.D
    tot = ffw + attn + vocab
    assert tot == m.total_params
    kv_8k_bytes = m.kv_bytes_per_token(2.0) * 8192
    act_8k_bytes = 8192 * m.D * 2

    print(f"LLaMA 2-13B exact params: FFW={ffw:,} ({ffw/1e9:.2f}B), "
          f"Attn={attn:,} ({attn/1e9:.2f}B), Vocab={vocab:,} ({vocab/1e9:.2f}B), "
          f"Total={tot:,} ({tot/1e9:.2f}B)")
    print(f"Book p.84 slip check: printed 80*(2*5120*40*128 + 2*51220*40*128) = "
          f"{80*(2*5120*40*128 + 2*51220*40*128):,} (46.1B, not 4.2B); "
          f"true L=40, D=5120 gives {attn:,} (4.19B)")
    print(f"Single activation [8192, 5120] bf16: {act_8k_bytes:,} B = {act_8k_bytes/2**20:.1f} MiB = {act_8k_bytes/1e6:.2f} MB")
    print(f"KV cache (8192 tok, bf16): {kv_8k_bytes:,.0f} B = {kv_8k_bytes/1e9:.3f} GB = {kv_8k_bytes/2**30:.3f} GiB")

    # Verify BOTH book's simplified numbers (13B->26GB, 6.7GB KV, W=6.56 TB/s) and exact Ch 2 specs
    batches = [1, 8, 16, 32, 64, 240]
    book_mha_ms = [4.98, 12.13, 20.30, 36.65, 69.33, 249.09]
    book_gqa_ms = [4.17, 5.60, 7.23, 10.50, 17.04, 52.99]

    mha_rows, gqa_rows = [], []
    W_book = 8 * 8.2e11  # 6.56 TB/s
    for idx, B in enumerate(batches):
        # Book simplified reproduction
        t_mha_book = (B * 6.7e9 + 26.0e9) / W_book * 1e3
        t_gqa_book = (B * 1.34e9 + 26.0e9) / W_book * 1e3
        assert abs(t_mha_book - book_mha_ms[idx]) < 0.015, f"MHA B={B}: {t_mha_book} vs {book_mha_ms[idx]}"
        assert abs(t_gqa_book - book_gqa_ms[idx]) < 0.015, f"GQA B={B}: {t_gqa_book} vs {book_gqa_ms[idx]}"

        # Exact Ch 2 TPU v5e (8.1e11 B/s, 1.97e14 FLOPs/s) + exact model params
        r_mha = decode_step_metrics(LLAMA2_13B_MHA, TPU_V5E, 8, B, 8192, 2.0, 2.0, False)
        r_gqa = decode_step_metrics(LLAMA2_13B_GQA, TPU_V5E, 8, B, 8192, 2.0, 2.0, False)
        # Note: in the book's hypothetical 1:5 GQA comparison, total params are held fixed at 13B
        # while KV cache shrinks 5x. Compare both exact GQA params and fixed-param GQA.
        mha_rows.append({
            "B": B, "kv_gb": round(r_mha["kv_gb"], 2), "hbm_gb": round(r_mha["total_hbm_gb"], 2),
            "ms": round(r_mha["t_step_ms"], 2), "thr": round(r_mha["throughput_tok_s"], 1),
            "book_ms": book_mha_ms[idx], "book_thr": round(B / (t_mha_book * 1e-3), 2),
            "fits": bool(r_mha["fits_hbm"]),
        })
        gqa_rows.append({
            "B": B, "kv_gb": round(r_gqa["kv_gb"], 2), "hbm_gb": round(r_gqa["total_hbm_gb"], 2),
            "ms": round(r_gqa["t_step_ms"], 2), "thr": round(r_gqa["throughput_tok_s"], 1),
            "book_ms": book_gqa_ms[idx], "book_thr": round(B / (t_gqa_book * 1e-3), 2),
            "fits": bool(r_gqa["fits_hbm"]),
        })
    # Largest 8K batch that fits 8x v5e (128 GB): MHA stops at B = 15, one short of the table's OOM row
    mha15 = decode_step_metrics(LLAMA2_13B_MHA, TPU_V5E, 8, 15, 8192, 2.0, 2.0, False)
    b_fit_mha = int((128e9 - LLAMA2_13B_MHA.total_params * 2.0) // (LLAMA2_13B_MHA.kv_bytes_per_token(2.0) * 8192))
    assert b_fit_mha == 15 and not mha_rows[2]["fits"]
    assert 4.9 < gqa_rows[4]["thr"] / mha15["throughput_tok_s"] < 5.1
    print(f"Largest MHA batch that fits 128 GB: B={b_fit_mha} -> {mha15['t_step_ms']:.2f} ms, "
          f"{mha15['throughput_tok_s']:.1f} tok/s; GQA B=64 is {gqa_rows[4]['thr']/mha15['throughput_tok_s']:.2f}x that")
    print("Book p.85 MHA & 1:5 GQA tables reproduced to < 0.015 ms at all 6 batch sizes (W=6.56 TB/s).")
    print(f"Exact Ch 2 v5e (W=6.48 TB/s): MHA B=1 -> {mha_rows[0]['ms']} ms ({mha_rows[0]['thr']} tok/s), "
          f"B=240 -> {mha_rows[-1]['ms']} ms ({mha_rows[-1]['thr']} tok/s)")
    print(f"Exact Ch 2 v5e (W=6.48 TB/s): GQA B=1 -> {gqa_rows[0]['ms']} ms ({gqa_rows[0]['thr']} tok/s), "
          f"B=64 -> {gqa_rows[4]['ms']} ms ({gqa_rows[4]['thr']} tok/s, fits={gqa_rows[4]['fits']})")

    return {"mha": mha_rows, "gqa": gqa_rows, "exact_params": tot, "kv_8k_gb": round(kv_8k_bytes / 1e9, 3)}


def check_speculative_sampling() -> dict:
    print("\n=== 7.2.1 Speculative Sampling Exactness & Speedup (pp. 88-90) ===")
    p = np.array([0.42, 0.25, 0.16, 0.10, 0.05, 0.02], dtype=np.float64)
    q = np.array([0.28, 0.35, 0.12, 0.15, 0.07, 0.03], dtype=np.float64)
    # Analytical marginal distribution check:
    # P_out(v) = q(v) * min(1, p(v)/q(v)) + (1 - alpha) * max(0, p(v) - q(v)) / (1 - alpha)
    alpha = float(np.minimum(p, q).sum())
    accept_part = np.minimum(p, q)
    reject_prob = 1.0 - alpha
    residual = np.maximum(0.0, p - q) / reject_prob
    p_marginal = accept_part + reject_prob * residual
    max_analytic_err = float(np.max(np.abs(p_marginal - p)))
    assert max_analytic_err < 1e-15

    # Empirical Monte Carlo check (200,000 draws)
    rng = np.random.default_rng(707)
    n_draws = 200_000
    counts = np.zeros(len(p), dtype=np.int64)
    accepted = 0
    for _ in range(n_draws):
        tok, ok = speculative_step_sample(p, q, rng)
        counts[tok] += 1
        accepted += int(ok)
    emp_p = counts / n_draws
    emp_alpha = accepted / n_draws
    tv = 0.5 * float(np.abs(emp_p - p).sum())
    se_alpha = math.sqrt(alpha * (1.0 - alpha) / n_draws)
    assert abs(emp_alpha - alpha) < 4.0 * se_alpha
    assert tv < 0.005

    # Speedup curves vs lookahead K using Fig 23's measured loop-time ratio c = 2.0 / 14.0 = 0.143
    # (14 ms target step at K=0 rising to 28 ms at K=7 on Chinchilla 70B + 4B drafter, p. 89)
    c = 2.0 / 14.0
    curves = {}
    for label, a in [("xsum_like", 0.70), ("humaneval_like", 0.88)]:
        pts = []
        best_k, best_sp = 0, 1.0
        for K in range(0, 11):
            etok = expected_speculative_tokens(a, K)
            speedup = etok / (1.0 + K * c)
            pts.append({"K": K, "etok": round(etok, 3), "speedup": round(speedup, 3)})
            if speedup > best_sp:
                best_sp, best_k = speedup, K
        curves[label] = {"alpha": a, "c": round(c, 4), "best_K": best_k, "best_speedup": round(best_sp, 3), "pts": pts}
        print(f"Speculative ({label}, alpha={a}, c={c:.3f}): optimal K*={best_k}, "
              f"E[tok]={pts[best_k]['etok']:.2f}, speedup={best_sp:.2f}x")
    assert curves["xsum_like"]["best_K"] == 3
    assert curves["humaneval_like"]["best_K"] == 7
    # Guard boundaries alpha = 0 and alpha = 1
    assert expected_speculative_tokens(0.0, 5) == 1.0
    assert expected_speculative_tokens(1.0, 5) == 6.0

    print(f"Analytical marginal max error: {max_analytic_err:.2e}; "
          f"200k MC alpha={emp_alpha:.4f} (exact {alpha:.4f}, SE={se_alpha:.4f}), TV={tv:.5f}")
    return {
        "alpha_exact": alpha,
        "alpha_emp": round(emp_alpha, 4),
        "se_alpha": round(se_alpha, 4),
        "tv_dist": round(tv, 5),
        "p": p.tolist(),
        "q": q.tolist(),
        "curves": curves,
    }


def check_7_3_distributed_and_jax() -> dict:
    print("\n=== 7.3 Distributed Inference & 8-Device JAX shard_map (pp. 90-93) ===")
    # FLOPs-ICI alpha = C / W_ICI_bidi and HBM-ICI beta = W_HBM / W_ICI_bidi
    alpha_v5e = TPU_V5E.flops_bf16 / TPU_V5E.ici_bidi_bw   # 2188.9
    alpha_v5p = TPU_V5P.flops_bf16 / TPU_V5P.ici_bidi_bw   # 2550.0
    alpha_v6e = TPU_V6E.flops_bf16 / TPU_V6E.ici_bidi_bw   # 5111.1
    beta_v5e = TPU_V5E.hbm_bw / TPU_V5E.ici_bidi_bw        # 9.0
    beta_v5p = TPU_V5P.hbm_bw / TPU_V5P.ici_bidi_bw        # 15.56
    beta_v6e = TPU_V6E.hbm_bw / TPU_V6E.ici_bidi_bw        # 8.89

    # TPU7x in the same per-link convention (Google's TPU7x page, read 2026-12-22: 2,307 TFLOPs/s bf16,
    # 7,380 GB/s HBM, six ICI links of 200 GB/s bidirectional = 1,200 GB/s per chip, as on the v5p page)
    alpha_7x, beta_7x = 2307e12 / 200e9, 7380e9 / 200e9
    assert abs(alpha_7x - 11535) < 0.5 and abs(beta_7x - 36.9) < 0.05 and abs(beta_v5p - 15.6) < 0.05
    assert round(2307e12 / TPU_V5P.flops_bf16) == 5 and round(7380e9 / TPU_V5P.hbm_bw, 1) == 2.6

    # Book p. 91 example: F = 16384, B = 32, beta ~ 8 -> Y_max = 64 (exact v5e beta=9 -> 56.9)
    y_max_book_ex = 16384.0 / (32.0 * 8.0)
    y_max_v5e_ex = 16384.0 / (32.0 * beta_v5e)
    assert abs(y_max_book_ex - 64.0) < 1e-12
    assert abs(y_max_v5e_ex - 56.8889) < 1e-3

    # Real 4-device (Z=1, Y=4: pure head-sharded) AND 8-device (Z=2, Y=4: batch-sharded KV, TP=8 > K=4)
    B, T_seq, D, F, N_h, K_h, H_d = 4, 12, 64, 128, 16, 4, 16
    k_p, k_x = jax.random.split(jax.random.PRNGKey(733))
    params = init_gqa_block(k_p, D, F, N_h, K_h, H_d)
    x_seq = jax.random.normal(k_x, (B, T_seq, D), jnp.float32)
    ref_out, ref_k, ref_v = dense_prefill_reference(x_seq, params)

    # 4-device pure head sharding (Z=1, Y=4, K=4)
    mesh4 = Mesh(np.array(jax.devices()[:4]).reshape(1, 4), ("z", "y"))
    step4 = make_2d_kv_decode_step(mesh4, K=K_h, N=N_h)
    kc4 = jnp.zeros((B, T_seq, K_h, H_d), jnp.float32)
    vc4 = jnp.zeros((B, T_seq, K_h, H_d), jnp.float32)
    o4 = []
    for t in range(T_seq):
        yt, kc4, vc4 = step4(x_seq[:, t, :], kc4, vc4, params, t)
        o4.append(yt)
    err4 = float(jnp.max(jnp.abs(jnp.stack(o4, axis=1) - ref_out)))

    # 8-device 2D KV batch sharding (Z=2, Y=4, TP=8 > K=4)
    mesh8 = Mesh(np.array(jax.devices()).reshape(2, 4), ("z", "y"))
    step8 = make_2d_kv_decode_step(mesh8, K=K_h, N=N_h)
    kc8 = jnp.zeros((B, T_seq, K_h, H_d), jnp.float32)
    vc8 = jnp.zeros((B, T_seq, K_h, H_d), jnp.float32)
    o8 = []
    for t in range(T_seq):
        yt, kc8, vc8 = step8(x_seq[:, t, :], kc8, vc8, params, t)
        o8.append(yt)
    err8 = float(jnp.max(jnp.abs(jnp.stack(o8, axis=1) - ref_out)))
    kerr8 = float(jnp.max(jnp.abs(kc8 - ref_k)))
    verr8 = float(jnp.max(jnp.abs(vc8 - ref_v)))

    # Scale-appropriate float32 tolerance: O(100 * eps_f32 * ||out||_inf)
    eps_f32 = float(np.finfo(np.float32).eps)
    out_norm = float(jnp.max(jnp.abs(ref_out)))
    tol = 250.0 * eps_f32 * max(1.0, out_norm)
    assert err4 < tol, f"4-dev err {err4} >= tol {tol}"
    assert err8 < tol, f"8-dev err {err8} >= tol {tol}"
    assert kerr8 < tol and verr8 < tol

    # KV batch-sharding replication guard: cannot shard K*B independent KV streams past K*B chips
    def kv_replication_factor(Y: int, K: int, B: int, use_batch_shard: bool) -> float:
        kv_shards = min(Y, K * B) if use_batch_shard else min(Y, K)
        return float(Y) / float(max(1, kv_shards))

    assert abs(kv_replication_factor(16, 8, 32, True) - 1.0) < 1e-12
    assert abs(kv_replication_factor(16, 8, 32, False) - 2.0) < 1e-12
    assert abs(kv_replication_factor(64, 1, 1, True) - 64.0) < 1e-12   # B=1 < Y/K=64 cannot batch-shard
    assert abs(kv_replication_factor(64, 8, 4, True) - 2.0) < 1e-12    # B=4 < Y/K=8 -> 2x residual replication
    assert abs(kv_replication_factor(4, 8, 1, True) - 1.0) < 1e-12

    print(f"alpha (C/W_ICI): v5e={alpha_v5e:.1f}, v5p={alpha_v5p:.1f}, v6e={alpha_v6e:.1f}")
    print(f"beta (W_HBM/W_ICI): v5e={beta_v5e:.2f}, v5p={beta_v5p:.2f}, v6e={beta_v6e:.2f}")
    print(f"KV batch-sharding guard verified: (Y=64,K=1,B=1) -> 64.0x rep; (Y=64,K=8,B=4) -> 2.0x rep; (Y=16,K=8,B=32) -> 1.0x rep")
    print(f"Real JAX shard_map (4-dev Z=1,Y=4): max |decode - prefill| = {err4:.3e} (tol {tol:.3e})")
    print(f"Real JAX shard_map (8-dev Z=2,Y=4, TP=8>K=4): max |decode - prefill| = {err8:.3e}, "
          f"K err = {kerr8:.3e}, V err = {verr8:.3e}")

    return {
        "alpha": {"v5e": round(alpha_v5e, 1), "v5p": round(alpha_v5p, 1), "v6e": round(alpha_v6e, 1)},
        "beta": {"v5e": round(beta_v5e, 2), "v5p": round(beta_v5p, 2), "v6e": round(beta_v6e, 2)},
        "jax_err4": float(f"{err4:.3e}"),
        "jax_err8": float(f"{err8:.3e}"),
        "jax_tol": float(f"{tol:.3e}"),
    }


def check_7_4_serving_engine() -> dict:
    print("\n=== 7.4 Inference Engine, PagedAttention & Prefix Cache (pp. 93-97) ===")
    # Compare static max-length padding vs PagedAttention (block_size=16) on realistic lengths
    rng = np.random.default_rng(740)
    max_ctx = 8192
    block_size = 16
    seq_lens = rng.integers(128, 4096, size=64)
    static_alloc = int(len(seq_lens) * max_ctx)
    actual_toks = int(seq_lens.sum())
    paged_blocks = sum((int(s) + block_size - 1) // block_size for s in seq_lens)
    paged_alloc = paged_blocks * block_size
    static_waste_pct = 100.0 * (static_alloc - actual_toks) / static_alloc
    paged_waste_pct = 100.0 * (paged_alloc - actual_toks) / paged_alloc
    assert static_waste_pct > 50.0 and paged_waste_pct < 1.0

    # Prefix caching on shared system prompt (48 tok prefix on 69-tok & 61-tok prompts)
    cache = PagedPrefixCache(num_blocks=32, block_size=16)
    sys_p = list(range(100, 148))
    r1 = cache.allocate_sequence(sys_p + list(range(1000, 1021)))
    r2 = cache.allocate_sequence(sys_p + list(range(2000, 2013)))
    assert r2["hit_tokens"] == 48 and r2["prefill_tokens"] == 13
    saved_pct = 100.0 * r2["hit_tokens"] / r2["tokens"]

    # Verify PagedPrefixCache OOM guard raises MemoryError on uncached partial-block exhaustion
    tiny_cache = PagedPrefixCache(num_blocks=2, block_size=16)
    tiny_cache.allocate_sequence([1, 2, 3])
    tiny_cache.allocate_sequence([4, 5, 6])
    raised_oom = False
    try:
        tiny_cache.allocate_sequence([7, 8, 9])
    except MemoryError:
        raised_oom = True
    assert raised_oom, "PagedPrefixCache failed to raise MemoryError on exhaustion"

    # Disaggregated KV transfer time for LLaMA 3-70B (bf16 & int8) at S=8192 over one host's DCN link.
    # The book's 2.5e10 B/s is ingress + egress, so a one-way copy sees half of it.
    kv_70b_8k_bf16 = LLAMA3_70B.kv_bytes_per_token(2.0) * 8192  # 2.684 GB
    kv_70b_8k_int8 = LLAMA3_70B.kv_bytes_per_token(1.0) * 8192  # 1.342 GB
    dcn_bw = 2.5e10 / 2.0  # one-way B/s per host (Ch 5 p. 67)
    t_xfer_bf16_ms = kv_70b_8k_bf16 / dcn_bw * 1e3
    t_xfer_int8_ms = kv_70b_8k_int8 / dcn_bw * 1e3

    print(f"64 requests (len 128..4096 vs max 8192): static padding waste = {static_waste_pct:.1f}%, "
          f"PagedAttention (blk=16) waste = {paged_waste_pct:.2f}%")
    print(f"Prefix cache hit on 61-tok follow-up: {r2['hit_tokens']}/61 tokens ({saved_pct:.1f}% saved)")
    print(f"LLaMA 3-70B 8K KV transfer over 12.5 GB/s one-way DCN: {kv_70b_8k_bf16/1e9:.2f} GB -> "
          f"{t_xfer_bf16_ms:.1f} ms (bf16), {kv_70b_8k_int8/1e9:.2f} GB -> {t_xfer_int8_ms:.1f} ms (int8)")

    return {
        "static_waste_pct": round(static_waste_pct, 1),
        "paged_waste_pct": round(paged_waste_pct, 2),
        "prefix_saved_pct": round(saved_pct, 1),
        "kv_70b_8k_bf16_gb": round(kv_70b_8k_bf16 / 1e9, 3),
        "t_xfer_bf16_ms": round(t_xfer_bf16_ms, 1),
        "t_xfer_int8_ms": round(t_xfer_int8_ms, 1),
    }


def check_exercises() -> dict:
    print("\n=== 7.5 Worked Problems: Exercises 7.1-7.7 (pp. 97-99, Solutions pp. 135-136) ===")
    m = EX7_MODEL
    # --- Exercise 7.1 ---
    mlp_p = m.L * 3 * m.D * m.F
    attn_p = m.L * 2 * m.D * m.H * (m.N + m.K)
    vocab_p = m.D * m.V  # tied input and output embeddings
    total_p = mlp_p + attn_p + vocab_p
    assert total_p == m.total_params
    # Verify Book Solution 7.1 slip (multiplying V by L)
    book_sol71_slip = m.L * m.D * (3 * m.F + 2 * m.H * (m.N + m.K) + m.V)
    phantom_vocab = (m.L - 1) * m.D * m.V
    assert book_sol71_slip - total_p == phantom_vocab
    kv_tok_bf16 = m.kv_bytes_per_token(2.0)  # 524,288 B = 512 KiB
    kv_tok_int8 = m.kv_bytes_per_token(1.0)  # 262,144 B = 256 KiB
    assert kv_tok_bf16 == 524_288 and kv_tok_int8 == 262_144
    print(f"Ex 7.1: True params = {total_p:,} ({total_p/1e9:.2f}B) "
          f"[MLP {mlp_p/1e9:.2f}B + Attn {attn_p/1e9:.2f}B + Tied Vocab {vocab_p/1e9:.3f}B]")
    print(f"        Book Sol 7.1 slip: {book_sol71_slip:,} ({book_sol71_slip/1e9:.2f}B, "
          f"+{phantom_vocab/1e9:.2f}B from multiplying V by L=64)")
    print(f"        KV cache/token: {int(kv_tok_bf16):,} B (512 KiB) bf16, "
          f"{int(kv_tok_int8):,} B (256 KiB) int8")

    # --- Exercise 7.2 ---
    slice_hbm = 16 * TPU_V5E.hbm_bytes  # 256 GB
    free_hbm_int8 = slice_hbm - total_p  # 237.615 GB
    max_toks_k8 = int(free_hbm_int8 // kv_tok_int8)
    bmax_k8_8k = max_toks_k8 // 8192
    bmax_k8_4k = max_toks_k8 // 4096
    bmax_k8_32k = max_toks_k8 // 32768
    # Under book's 26.7B slip for reference
    bmax_slip_8k = int((slice_hbm - book_sol71_slip) // kv_tok_int8) // 8192
    # Drop K = 8 -> K = 1 (MQA)
    m_mqa = ModelSpec("Ex7 MQA", m.L, m.D, m.F, m.N, 1, m.H, m.V, 3, True)
    kv_tok_mqa_int8 = m_mqa.kv_bytes_per_token(1.0)  # 32,768 B
    free_hbm_mqa = slice_hbm - m_mqa.total_params
    max_toks_k1 = int(free_hbm_mqa // kv_tok_mqa_int8)
    bmax_k1_8k = max_toks_k1 // 8192
    assert kv_tok_mqa_int8 == 32_768
    assert bmax_k8_8k == 110 and bmax_k1_8k == 888
    print(f"Ex 7.2: 4x4 v5e (256 GB, int8): free={free_hbm_int8/1e9:.3f} GB -> "
          f"{max_toks_k8:,} toks -> B_max={bmax_k8_8k} (S=8192), {bmax_k8_4k} (S=4096), "
          f"{bmax_k8_32k} (S=32768) [with 26.7B slip: {bmax_slip_8k} at S=8192]")
    print(f"        K=1 MQA: params={m_mqa.total_params/1e9:.3f}B, KV={int(kv_tok_mqa_int8):,} B/tok, "
          f"{max_toks_k1:,} toks -> B_max={bmax_k1_8k} at S=8192 ({bmax_k1_8k/bmax_k8_8k:.2f}x)")

    # --- Exercise 7.3 ---
    bw_4x4 = 16 * TPU_V5E.hbm_bw  # 1.296e13 B/s
    t_load_int8_ms = (total_p * 1.0) / bw_4x4 * 1e3
    t_load_bf16_ms = (total_p * 2.0) / bw_4x4 * 1e3
    t_load_slip_int8_ms = (book_sol71_slip * 1.0) / bw_4x4 * 1e3
    assert abs(t_load_int8_ms - 1.4186) < 1e-3
    assert abs(t_load_bf16_ms - 2.8372) < 1e-3
    print(f"Ex 7.3: HBM weight load on 4x4 v5e: {t_load_int8_ms:.3f} ms (int8), "
          f"{t_load_bf16_ms:.3f} ms (bf16) [26.7B slip: {t_load_slip_int8_ms:.3f} ms int8]")

    # --- Exercise 7.4 ---
    alpha_v5e = TPU_V5E.flops_bf16 / TPU_V5E.ici_bidi_bw  # 2188.9
    beta_v5e = TPU_V5E.hbm_bw / TPU_V5E.ici_bidi_bw       # 9.0
    ymax_1axis_compute = m.F / alpha_v5e                  # 7.485
    ymax_2axis_compute = 2.0 * m.F / alpha_v5e            # 14.970
    ymax_2axis_hbm_b32 = 2.0 * m.F / (32.0 * beta_v5e)    # 113.78
    # Step latencies on 4x4 v5e (int8 weights & KV, bf16 FLOPs, S=8192)
    ex74_lat = {}
    for B in [1, 16, 32, 64, 110]:
        r = decode_step_metrics(m, TPU_V5E, 16, B, 8192, w_bytes=1.0, kv_bytes=1.0, act_is_int8=False)
        ex74_lat[B] = {"ms": round(r["t_step_ms"], 2), "thr": round(r["throughput_tok_s"], 1)}
    # A v5e 4x4 slice has no wraparound. A corner chip receives (15/16) V over two one-way links, so an
    # AllGather over both axes costs at least (15/16) V / W_bidi, and the farthest chip is 6 hops away.
    open_mesh = 15.0 / 16.0
    ymax_open_compute = m.F / alpha_v5e / open_mesh             # 7.98
    ymax_open_hbm_b32 = m.F / (32.0 * beta_v5e) / open_mesh     # 60.7 (bf16 weights), half for int8
    b_open_int8_16way = 0.5 * m.F / (16.0 * beta_v5e) / open_mesh  # B where 16-way int8 weight load = ICI
    assert abs(ymax_open_compute - 7.98) < 0.01 and abs(ymax_open_hbm_b32 - 60.7) < 0.05
    hops = 3 + 3
    ici_lat_floor_ms = 64 * 4 * hops * 1e-3
    for B in ex74_lat:
        t_coll = max(hops * TPU_V5E.ici_hop_lat_s, open_mesh * 2.0 * B * m.D / TPU_V5E.ici_bidi_bw)
        eq4 = decode_step_metrics(m, TPU_V5E, 16, B, 8192, w_bytes=1.0, kv_bytes=1.0, act_is_int8=False)["t_step_ms"]
        ex74_lat[B]["ms_ici"] = round(eq4 + 64 * 4 * t_coll * 1e3, 2)
    print(f"Ex 7.4: TP ICI compute limit: {ymax_1axis_compute:.2f} (1-axis), {ymax_2axis_compute:.2f} (2-axis); "
          f"HBM-ICI decode limit at B=32 (2-axis): {ymax_2axis_hbm_b32:.1f}")
    print(f"        Open 4x4 mesh (no wraparound): compute limit {ymax_open_compute:.2f}, HBM limit at B=32 "
          f"{ymax_open_hbm_b32:.1f} (bf16) / {ymax_open_hbm_b32/2:.1f} (int8); 16-way int8 crossover B={b_open_int8_16way:.1f}")
    print(f"        KV sharding: K=8 heads across 8 chips x B across 2 chips -> KV[2, B_2, S, K_8, H]")
    print(f"        Step latencies (S=8192, int8, W8A16): {ex74_lat}; ICI hop floor ~{ici_lat_floor_ms:.2f} ms")

    # --- Exercise 7.5 (MoE E=16, k=2) ---
    E, k = 16, 2
    moe_mlp_p = E * mlp_p
    moe_total_p = moe_mlp_p + attn_p + vocab_p
    moe_active_p = k * mlp_p + attn_p + vocab_p
    moe_active_no_vocab = k * mlp_p + attn_p
    b_crit_v5e_bf16 = TPU_V5E.flops_bf16 / TPU_V5E.hbm_bw
    b_crit_v5e_w8a16 = b_crit_v5e_bf16 / 2.0
    moe_b_crit_bf16 = (E / k) * b_crit_v5e_bf16
    moe_b_crit_w8a16 = (E / k) * b_crit_v5e_w8a16
    flops_lin_per_tok = 2.0 * moe_active_no_vocab
    flops_lin_with_vocab = 2.0 * moe_active_p
    flops_attn_causal_coeff = 2.0 * m.L * m.N * m.H  # per T^2
    flops_attn_full_coeff = 4.0 * m.L * m.N * m.H    # per T^2
    flops_t8k_causal = flops_lin_with_vocab * 8192 + flops_attn_causal_coeff * (8192 ** 2)

    assert moe_total_p == 211_658_735_616
    assert abs(moe_b_crit_bf16 - 1945.679) < 1e-2
    assert abs(moe_b_crit_w8a16 - 972.8395) < 1e-2
    print(f"Ex 7.5: MoE (E=16, k=2): total={moe_total_p:,} ({moe_total_p/1e9:.2f}B), "
          f"active={moe_active_p/1e9:.2f}B")
    print(f"        FLOPs-bound B >= (E/k)*B_crit = 8*B_crit: {moe_b_crit_bf16:.1f} (bf16/W8A8, book ~1920), "
          f"{moe_b_crit_w8a16:.1f} (W8A16, book ~960)")
    print(f"        KV cache/tok unchanged: 512 KiB (bf16), 256 KiB (int8)")
    print(f"        Forward FLOPs(T): {flops_lin_per_tok/1e9:.3f}e9*T (or {flops_lin_with_vocab/1e9:.3f}e9*T w/ vocab) "
          f"+ {flops_attn_causal_coeff/1e6:.3f}e6*T^2 (causal) [at T=8192: {flops_t8k_causal/1e15:.3f} PFLOPs]")

    # --- Exercise 7.6 (Expert sharding [E_Z, D_X, F_Y]) ---
    # 8x16 slice: 128 chips, Y=8, Z=16
    per_chip_mlp = moe_mlp_p / (8 * 16)              # 1.6106B
    per_chip_attn_repZ = attn_p / 8                  # 0.6711B (sharded Y=8, replicated across Z=16)
    per_chip_vocab_repZ = vocab_p / 8                # 0.0164B
    per_chip_tot_repZ = per_chip_mlp + per_chip_attn_repZ + per_chip_vocab_repZ  # 2.2981B
    per_chip_tot_full = moe_total_p / 128            # 1.6536B (if attn+vocab sharded over all 128)

    t_moe_load_int8_repZ = (per_chip_tot_repZ * 1.0) / TPU_V5E.hbm_bw * 1e3
    t_moe_load_bf16_repZ = (per_chip_tot_repZ * 2.0) / TPU_V5E.hbm_bw * 1e3
    t_moe_load_int8_full = (per_chip_tot_full * 1.0) / TPU_V5E.hbm_bw * 1e3
    free_hbm_int8_repZ = 16.0 - per_chip_tot_repZ / 1e9
    free_hbm_bf16_repZ = 16.0 - 2.0 * per_chip_tot_repZ / 1e9
    free_hbm_int8_full = 16.0 - per_chip_tot_full / 1e9

    # Smallest TPU v5e slice to fit 211.66B weights:
    # int8: 211.66 GB -> ceil(211.66/16)=14 -> 4x4 (16 chips, 256 GB). Check Y=4, Z=4 with attn rep over Z:
    per_chip_4x4_int8_repZ = (moe_mlp_p / 16 + attn_p / 4 + vocab_p / 4) / 1e9  # 14.26 GB <= 16 GB!
    # bf16: 423.32 GB -> ceil(423.32/16)=27 -> 4x8 (32 chips, 512 GB). Check Y=8, Z=4 with attn rep over Z:
    per_chip_4x8_bf16_repZ = 2.0 * (moe_mlp_p / 32 + attn_p / 8 + vocab_p / 8) / 1e9  # 14.26 GB <= 16 GB!
    assert per_chip_4x4_int8_repZ < 16.0
    assert per_chip_4x8_bf16_repZ < 16.0

    print(f"Ex 7.6: 8x16 (Y=8, Z=16) attn-rep-Z: {per_chip_tot_repZ/1e9:.3f}B/chip -> "
          f"int8 load={t_moe_load_int8_repZ:.3f} ms (free {free_hbm_int8_repZ:.2f} GB/chip), "
          f"bf16 load={t_moe_load_bf16_repZ:.3f} ms (free {free_hbm_bf16_repZ:.2f} GB/chip)")
    print(f"        If attn fully sharded over 128: {per_chip_tot_full/1e9:.3f}B/chip -> "
          f"int8 load={t_moe_load_int8_full:.3f} ms (free {free_hbm_int8_full:.2f} GB/chip)")
    print(f"        Smallest slice: 4x4 (16 chips, {per_chip_4x4_int8_repZ:.2f} GB/chip) in int8; "
          f"4x8 (32 chips, {per_chip_4x8_bf16_repZ:.2f} GB/chip) in bf16")

    # --- Exercise 7.7 (2D Weight-Stationary Sharding) ---
    # T_2D_comms(X) = 2BD/(X W_ICI) + 4BF/((N/X) W_ICI) = (B/W_ICI) * (2D/X + 4F*X/N)
    # Verify closed-form optimum against dense numerical minimization
    F_over_D = 4.0
    for N_chips in [16, 64, 72, 81, 128, 256]:
        X_opt = math.sqrt(N_chips / (2.0 * F_over_D))
        xs = np.linspace(0.1, N_chips, 50_000)
        vals = 2.0 / xs + 4.0 * F_over_D * xs / N_chips
        idx_min = int(np.argmin(vals))
        num_min = float(vals[idx_min])
        analytic_min = math.sqrt(32.0 * F_over_D / N_chips)
        assert abs(num_min - analytic_min) / analytic_min < 1e-6
        assert abs(xs[idx_min] - X_opt) / X_opt < 1e-2

    # Crossover vs 3D 1D-WS (T_1D = 4BD / (3 W_ICI)):
    # sqrt(32 * (F/D) / N) < 4/3  <=>  N > 32 * (F/D) * (3/4)^2 = 18 * (F/D)
    n_cross_exact = 32.0 * F_over_D * (3.0 / 4.0) ** 2
    assert abs(n_cross_exact - 72.0) < 1e-12
    # Verify directly at N=71, 72, 73:
    t1d_coeff = 4.0 / 3.0
    t2d_71 = math.sqrt(128.0 / 71.0)
    t2d_72 = math.sqrt(128.0 / 72.0)
    t2d_73 = math.sqrt(128.0 / 73.0)
    assert t2d_71 > t1d_coeff and abs(t2d_72 - t1d_coeff) < 1e-12 and t2d_73 < t1d_coeff

    # Sweep N for plotting 1D-WS vs 2D-WS comms
    ws_sweep = []
    for N_chips in [8, 16, 32, 64, 72, 96, 128, 256, 512]:
        ws_sweep.append({
            "N": N_chips,
            "t1d": round(4.0 / 3.0, 4),
            "t2d": round(math.sqrt(128.0 / N_chips), 4),
            "X_opt": round(math.sqrt(N_chips / 8.0), 2),
        })

    print(f"Ex 7.7: 2D-WS optimal X* = sqrt(N*D/(2F)), crossover N > 32*(F/D)*(3/4)^2 = 18*(F/D) = {n_cross_exact:.1f} (for F=4D)")
    print(f"        Book Sol 7.7 slip: writes 128 * (3/4)^2 = 81, whereas 128 * 9 / 16 = 72 exact.")
    print(f"        Check at N=72: T_2D coeff = {t2d_72:.6f} == T_1D coeff = {t1d_coeff:.6f}")

    return {
        "ex71": {
            "mlp": mlp_p, "attn": attn_p, "vocab": vocab_p, "total": total_p,
            "book_slip_total": book_sol71_slip, "phantom_vocab": phantom_vocab,
            "kv_bf16": int(kv_tok_bf16), "kv_int8": int(kv_tok_int8),
        },
        "ex72": {
            "free_gb": round(free_hbm_int8 / 1e9, 3), "max_toks_k8": max_toks_k8,
            "bmax_k8_8k": bmax_k8_8k, "bmax_k8_4k": bmax_k8_4k, "bmax_k8_32k": bmax_k8_32k,
            "bmax_slip_8k": bmax_slip_8k, "mqa_params": m_mqa.total_params,
            "max_toks_k1": max_toks_k1, "bmax_k1_8k": bmax_k1_8k,
        },
        "ex73": {
            "int8_ms": round(t_load_int8_ms, 3), "bf16_ms": round(t_load_bf16_ms, 3),
            "slip_int8_ms": round(t_load_slip_int8_ms, 3),
        },
        "ex74": {
            "ymax_1axis": round(ymax_1axis_compute, 2), "ymax_2axis": round(ymax_2axis_compute, 2),
            "ymax_hbm_b32": round(ymax_2axis_hbm_b32, 1),
            "ymax_open_compute": round(ymax_open_compute, 2), "ymax_open_hbm_b32": round(ymax_open_hbm_b32, 1), "lat": ex74_lat,
            "ici_lat_floor_ms": round(ici_lat_floor_ms, 2),
        },
        "ex75": {
            "total": moe_total_p, "active": moe_active_p,
            "b_crit_bf16": round(moe_b_crit_bf16, 1), "b_crit_w8a16": round(moe_b_crit_w8a16, 1),
            "flops_lin_per_tok": flops_lin_per_tok, "flops_lin_with_vocab": flops_lin_with_vocab,
            "flops_attn_causal_coeff": flops_attn_causal_coeff,
            "flops_t8k_pflops": round(flops_t8k_causal / 1e15, 3),
        },
        "ex76": {
            "repZ_params_b": round(per_chip_tot_repZ / 1e9, 3),
            "repZ_int8_ms": round(t_moe_load_int8_repZ, 3),
            "repZ_bf16_ms": round(t_moe_load_bf16_repZ, 3),
            "repZ_free_int8_gb": round(free_hbm_int8_repZ, 2),
            "repZ_free_bf16_gb": round(free_hbm_bf16_repZ, 2),
            "full_int8_ms": round(t_moe_load_int8_full, 3),
            "full_free_int8_gb": round(free_hbm_int8_full, 2),
            "min_4x4_int8_gb_per_chip": round(per_chip_4x4_int8_repZ, 2),
            "min_4x8_bf16_gb_per_chip": round(per_chip_4x8_bf16_repZ, 2),
        },
        "ex77": {
            "n_cross_exact": int(n_cross_exact),
            "book_slip_n": 81,
            "sweep": ws_sweep,
        },
    }


def check_appendices() -> dict:
    print("\n=== 7.6 Appendices A-C (pp. 99-101) ===")
    # Appendix A: 600M param layer sharded 4 ways on TPU v5e
    params_600m = 600e6
    bytes_600m_bf16 = params_600m * 2.0  # 1.2 GB
    t_min_us_book82 = bytes_600m_bf16 / (4.0 * TPU_V5E_BOOK82.hbm_bw) * 1e6  # 365.9 us
    t_min_us_exact = bytes_600m_bf16 / (4.0 * TPU_V5E.hbm_bw) * 1e6          # 370.4 us
    assert abs(t_min_us_book82 - 365.85) < 0.1
    assert abs(t_min_us_exact - 370.37) < 0.1

    # Synthetic Appendix A roofline sweep for 600M layer (4x TPU v5e, bf16)
    appA_pts = []
    for B in [1, 16, 64, 128, 240, 384, 512, 768, 1024]:
        t_hbm_us = bytes_600m_bf16 / (4.0 * TPU_V5E.hbm_bw) * 1e6
        t_math_us = (2.0 * B * params_600m) / (4.0 * TPU_V5E.flops_bf16) * 1e6
        t_us = max(t_hbm_us, t_math_us)
        appA_pts.append({"B": B, "t_us": round(t_us, 1), "thr_tok_per_us": round(B / t_us, 4)})

    # The book's measured layer time, read off the p. 99 plot by eye (about +-30 us)
    appA_book = [{"B": b, "t_us": t} for b, t in
                 [(16, 505), (32, 530), (64, 615), (128, 670), (256, 990), (512, 1945), (1024, 3870)]]
    appA_ratio = appA_book[-1]["t_us"] / appA_pts[-1]["t_us"]
    assert 2.3 < appA_ratio < 2.7

    # Appendix C: Latency-bound ICI crossover on TPU v5e (W_ICI_uni = 4.5e10, T_min = 1e-6)
    w_uni = TPU_V5E.ici_bidi_bw / 2.0  # 4.5e10 B/s
    t_min = TPU_V5E.ici_hop_lat_s      # 1e-6 s
    bytes_per_shard_cut = w_uni * t_min  # 45,000 B
    y8_cut_kb = (8 * bytes_per_shard_cut) / 1e3  # 360 kB
    act_b16_d8192_int8_kb = (16 * 8192 * 1) / 1e3  # 131.072 kB
    y_lat_b16_d8192 = (16 * 8192) / bytes_per_shard_cut  # 2.913
    assert abs(bytes_per_shard_cut - 45_000.0) < 1e-9
    assert abs(y8_cut_kb - 360.0) < 1e-9
    assert act_b16_d8192_int8_kb < y8_cut_kb

    print(f"App A: 600M bf16 layer on 4x v5e -> min latency {t_min_us_book82:.1f} us (W=8.2e11, book ~365 us), "
          f"{t_min_us_exact:.1f} us (Ch 2 W=8.1e11)")
    print(f"App A: book's measured plot at B=1024 is ~{appA_book[-1]['t_us']} us, {appA_ratio:.1f}x the "
          f"{appA_pts[-1]['t_us']:.0f} us roofline; both turn near B=240")
    print(f"App C: v5e ICI latency floor = {bytes_per_shard_cut/1e3:.0f} kB/shard -> "
          f"8-way TP cutoff = {y8_cut_kb:.0f} kB; B=16, D=8192 int8 = {act_b16_d8192_int8_kb:.1f} kB "
          f"(latency-bound for Y > {y_lat_b16_d8192:.2f})")

    return {
        "appA": {
            "t_min_us_book82": round(t_min_us_book82, 1),
            "t_min_us_exact": round(t_min_us_exact, 1),
            "pts": appA_pts,
            "book_plot": appA_book,
        },
        "appC": {
            "bytes_per_shard_cut": int(bytes_per_shard_cut),
            "y8_cut_kb": int(y8_cut_kb),
            "act_b16_d8192_kb": round(act_b16_d8192_int8_kb, 1),
            "y_lat_b16_d8192": round(y_lat_b16_d8192, 2),
        },
    }


def main() -> None:
    print("Chapter 7 Verification Suite (Austin et al., 2025, pp. 77-101)")
    print(f"Local platform: Apple M3 Max (arm64), JAX {jax.__version__}, {jax.device_count()} virtual XLA CPU devices\n")
    data = {
        "meta": {
            "chapter": "ch07",
            "bookPages": "77-101",
            "pdfPages": "78-102",
            "jaxVersion": jax.__version__,
            "virtualDevices": int(jax.device_count()),
        },
        "rooflines": check_7_1_rooflines(),
        "popQuiz": check_pop_quiz(),
        "llama2_13b": check_llama2_13b_tables(),
        "speculative": check_speculative_sampling(),
        "distributed": check_7_3_distributed_and_jax(),
        "serving": check_7_4_serving_engine(),
        "exercises": check_exercises(),
        "appendices": check_appendices(),
    }

    out_js = ROOT / "assets" / "ch07-data.js"
    header = (
        "/* Generated by books/how-to-scale-your-model/checks/ch07_checks.py.\n"
        " * Do not edit by hand; rerun the check script to regenerate. */\n"
        "window.CH07 = "
    )
    out_js.write_text(header + json.dumps(data, indent=2) + ";\n", encoding="utf-8")
    print(f"\nWrote {out_js.relative_to(ROOT.parent.parent)}")
    print("ALL CHAPTER 7 CHECKS PASSED.")


if __name__ == "__main__":
    main()
