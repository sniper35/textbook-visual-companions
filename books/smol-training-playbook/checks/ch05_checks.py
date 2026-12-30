"""Verification suite and data generator for Allal et al., The Smol Training Playbook, Ch 5.

Runs locally on Apple M3 Max arm64 CPU via .venv/bin/python.
Outputs:
  - books/smol-training-playbook/assets/ch05-data.js (window.CH05 for scenes and widgets)
  - books/smol-training-playbook/data/ch05-checks-2026-12-21.txt (logged stdout)
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time
import numpy as np
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from ch05_examples import (  # noqa: E402
    TP2TwoLayerMLP,
    attention_quad_ratio,
    blend_annealing_mix,
    lsh_collision_prob,
    max_repeated_ngram_count,
    max_share_for_epochs,
    minhash_signature,
    rope_wavelengths,
    run_tp2_seed_experiment,
    simulate_shuffling_variance,
    stage_epoch_report,
    yarn_effective_inv_freq,
)


def section(title: str) -> None:
    print(f"\n--- {title} ---")


def check_data_curation() -> dict:
    section("1. Data curation, Stage 1/2/3 mixtures, and finite-pool epochs (pp. 98-99, 111)")
    pools_b = {"english": 5100.0, "multilingual": 628.0, "code": math.inf, "math": 54.0}
    s1_prose = {"english": 0.75, "multilingual": 0.12, "code": 0.10, "math": 0.03}
    r8 = stage_epoch_report(8.0, s1_prose, pools_b)
    r9 = stage_epoch_report(9.0, s1_prose, pools_b)

    assert math.isclose(r8["math"]["drawn_b"], 240.0, abs_tol=1e-9)
    assert math.isclose(r8["math"]["epochs"], 240.0 / 54.0, abs_tol=1e-9)
    assert math.isclose(r9["math"]["drawn_b"], 270.0, abs_tol=1e-9)
    assert math.isclose(r9["math"]["epochs"], 5.0, abs_tol=1e-9)
    assert max_share_for_epochs(9.0, 54.0, 5.0) == 0.03
    assert max_share_for_epochs(8.0, 54.0, 5.0) > 0.03

    print(f"Stage 1 (8T, 75/12/10/3): en={r8['english']['drawn_b']:.0f}B ({r8['english']['epochs']:.2f} ep), "
          f"multi={r8['multilingual']['drawn_b']:.0f}B ({r8['multilingual']['epochs']:.2f} ep), "
          f"code={r8['code']['drawn_b']:.0f}B, math={r8['math']['drawn_b']:.0f}B ({r8['math']['epochs']:.2f} ep)")
    print(f"Stage 1 (9T, 75/12/10/3): en={r9['english']['drawn_b']:.0f}B ({r9['english']['epochs']:.2f} ep), "
          f"multi={r9['multilingual']['drawn_b']:.0f}B ({r9['multilingual']['epochs']:.2f} ep), "
          f"math={r9['math']['drawn_b']:.0f}B ({r9['math']['epochs']:.2f} ep)")
    print(f"Max math share for <= 5.0 epochs: 8T -> {100*max_share_for_epochs(8.0, 54.0, 5.0):.3f}%, "
          f"9T -> {100*max_share_for_epochs(9.0, 54.0, 5.0):.3f}%")

    # Sweep math share 1..10% at 8T and 9T for Scene 2
    math_sweep = []
    for pct in [1, 2, 3, 4, 5, 6, 8, 10]:
        math_sweep.append({
            "pct": pct,
            "ep8": round((8000.0 * pct / 100.0) / 54.0, 3),
            "ep9": round((9000.0 * pct / 100.0) / 54.0, 3),
            "drawn8_b": round(8000.0 * pct / 100.0, 1),
            "drawn9_b": round(9000.0 * pct / 100.0, 1),
        })

    # Annealing 40% Stage 1 + 60% MegaMath (p. 99)
    anneal = blend_annealing_mix(s1_prose, {"megamath": 1.0}, new_weight=0.60)
    assert math.isclose(sum(anneal.values()), 1.0, abs_tol=1e-12)
    assert math.isclose(anneal["english"], 0.30, abs_tol=1e-12)
    assert math.isclose(anneal["multilingual"], 0.048, abs_tol=1e-12)
    assert math.isclose(anneal["code"], 0.040, abs_tol=1e-12)
    assert math.isclose(anneal["math"], 0.012, abs_tol=1e-12)
    assert math.isclose(anneal["megamath"], 0.60, abs_tol=1e-12)
    print(f"Anneal 40/60 MegaMath: en={100*anneal['english']:.1f}%, multi={100*anneal['multilingual']:.1f}%, "
          f"code={100*anneal['code']:.1f}%, math_s1={100*anneal['math']:.1f}%, megamath={100*anneal['megamath']:.1f}%")

    # Stage totals and pixel read-offs of p. 111 stacked chart (h=137 px)
    stage_sum_t = 8.0 + 2.0 + 1.1
    assert math.isclose(stage_sum_t, 11.1, abs_tol=1e-12)
    flops_11 = 6.0 * 3e9 * 11e12
    flops_11_1 = 6.0 * 3e9 * 11.1e12
    print(f"Stage token sum: 8 + 2 + 1.1 = {stage_sum_t:.1f}T (plot axis rounds to 11T)")
    print(f"6ND FLOPs: 11.0T -> {flops_11:.3e}, 11.1T -> {flops_11_1:.3e}")

    # Pixel read-offs measured directly on p-111.png (y=112..247, h=136 px; excludes 1 px white dividers:
    # Stage 1 raw colored pixels: 83.8% web / 11.0% code / 2.2% math + 4 px white dividers).
    p111_readoff = [
        {"stage": "Stage 1", "tokensT": 8.0, "ctx": "4k", "web": 84.0, "code": 12.5, "math": 3.5},
        {"stage": "Stage 2", "tokensT": 2.0, "ctx": "4k", "web": 74.5, "code": 15.3, "math": 10.2},
        {"stage": "Stage 3", "tokensT": 1.1, "ctx": "4k", "web": 62.0, "code": 24.1, "math": 13.9},
    ]
    for row in p111_readoff:
        assert math.isclose(row["web"] + row["code"] + row["math"], 100.0, abs_tol=1e-9)
    print("p-111 midpoint-to-midpoint read-offs (approx +/-1 pp): "
          + "; ".join(f"{r['stage']} ({r['tokensT']}T): {r['web']:.1f}/{r['code']:.1f}/{r['math']:.1f}" for r in p111_readoff))
    print("p-111 Stage 1 colored-only pixels (136 px, excl. 4 px white dividers): 83.8% web / 11.0% code / 2.2% math")
    print("Compare Stage 1 prose p. 99 (75% EN + 12% multi = 87% web / 10% code / 3% math) vs p. 111 (~84/12.5/3.5)")
    # Multilingual at 12% of 11T (before FineWeb2 extra 10 langs)
    print(f"Multilingual 12% of 11T = {0.12*11000:.0f}B -> {0.12*11000/628:.2f} ep on 628B FineWeb2-HQ")

    print("PASS: section 1")
    return {
        "poolsB": {"english": 5100, "multilingual": 628, "math": 54},
        "stage1Prose": {"english": 75.0, "multilingual": 12.0, "code": 10.0, "math": 3.0},
        "p111ReadOff": p111_readoff,
        "mathSweep": math_sweep,
        "anneal": {k: round(v * 100, 1) for k, v in anneal.items()},
        "stageSumT": stage_sum_t,
    }


def check_dedup_and_ngram() -> dict:
    section("2. MinHash near-duplicate detection and OLMo2 repeated n-gram filter (p. 109)")
    # Exact character 5-shingle Jaccard vs MinHash estimates (64 and 256 hashes)
    t_a = "the quick brown fox jumps over the lazy dog near the old river bridge in paris france"
    t_b = "the quick brown fox jumps over the lazy dog near the old river bridge in lyon france"
    t_c = "tiled matrix multiplication loads sub-blocks into shared memory to reuse global bandwidth"

    def exact_jaccard(x: str, y: str, k: int = 5) -> float:
        sx = {x[i : i + k] for i in range(len(x) - k + 1)}
        sy = {y[i : i + k] for i in range(len(y) - k + 1)}
        return len(sx & sy) / len(sx | sy)

    j_ab = exact_jaccard(t_a, t_b)
    j_ac = exact_jaccard(t_a, t_c)
    s_a64, s_b64, s_c64 = minhash_signature(t_a, 5, 64), minhash_signature(t_b, 5, 64), minhash_signature(t_c, 5, 64)
    est_ab64 = float((s_a64 == s_b64).mean())
    est_ac64 = float((s_a64 == s_c64).mean())
    se_ab64 = math.sqrt(j_ab * (1.0 - j_ab) / 64.0)
    assert abs(est_ab64 - j_ab) <= 3.5 * se_ab64
    assert est_ac64 <= 0.10

    s_a256, s_b256 = minhash_signature(t_a, 5, 256), minhash_signature(t_b, 5, 256)
    est_ab256 = float((s_a256 == s_b256).mean())
    se_ab256 = math.sqrt(j_ab * (1.0 - j_ab) / 256.0)
    assert abs(est_ab256 - j_ab) <= 3.5 * se_ab256

    print(f"Exact J(a,b)={j_ab:.4f}, MinHash(64)={est_ab64:.4f} (SE={se_ab64:.4f}), MinHash(256)={est_ab256:.4f} (SE={se_ab256:.4f})")
    print(f"Exact J(a,c)={j_ac:.4f}, MinHash(64)={est_ac64:.4f}")

    # LSH S-curve: b=16, r=4 (64 hashes) and b=20, r=5 (100 hashes)
    scurve = []
    for s in [i / 20.0 for i in range(21)]:
        scurve.append({
            "s": round(s, 2),
            "b16r4": round(lsh_collision_prob(s, 16, 4), 4),
            "b20r5": round(lsh_collision_prob(s, 20, 5), 4),
        })
    p_80_b16 = lsh_collision_prob(0.8, 16, 4)
    p_20_b16 = lsh_collision_prob(0.2, 16, 4)
    print(f"LSH (b=16,r=4): P(0.8)={p_80_b16:.4f}, P(0.2)={p_20_b16:.4f}, threshold~(1/b)^(1/r)={(1/16)**0.25:.3f}")

    # OLMo2 repeated n-gram filter (>= 32 reps of 1..13 token spans)
    clean = [f"w{i}" for i in range(180)]
    border_31 = list(range(13)) * 31
    spam_32 = list(range(13)) * 32
    c_clean, n_clean = max_repeated_ngram_count(clean)
    c_31, n_31 = max_repeated_ngram_count(border_31)
    c_32, n_32 = max_repeated_ngram_count(spam_32)
    assert c_clean == 1 and c_31 == 31 and c_32 == 32
    # Check 13-token count specifically
    span13 = tuple(range(13))
    cnt13_31 = sum(1 for i in range(len(border_31) - 12) if tuple(border_31[i : i + 13]) == span13)
    cnt13_32 = sum(1 for i in range(len(spam_32) - 12) if tuple(spam_32[i : i + 13]) == span13)
    assert cnt13_31 == 31 and cnt13_32 == 32
    print(f"OLMo2 n-gram rule (>=32 reps, n=1..13): clean={c_clean} (keep), 31x13-gram={c_31} (keep), 32x13-gram={c_32} (drop)")

    print("PASS: section 2")
    return {
        "jAbExact": round(j_ab, 3),
        "jAbMh64": round(est_ab64, 3),
        "jAbMh256": round(est_ab256, 3),
        "jAcExact": round(j_ac, 3),
        "jAcMh64": round(est_ac64, 3),
        "p80": round(p_80_b16, 4),
        "p20": round(p_20_b16, 4),
        "thresh16_4": round((1 / 16) ** 0.25, 3),
        "lshCurve": scurve,
    }


def check_storage_and_throughput() -> dict:
    section("3. Storage tiers, node swap, throughput/MFU, and p. 103 diff slip (pp. 100-108, 199)")
    nvme_tb = 8 * 3.5
    dataset_tb = 24.0
    headroom_tb = nvme_tb - dataset_tb
    assert math.isclose(nvme_tb, 28.0, abs_tol=1e-9)
    bw_s3 = (dataset_tb * 1000.0) / (3.0 * 3600.0)
    bw_fpsync = (dataset_tb * 1000.0) / (1.5 * 3600.0)
    print(f"Local NVMe RAID: 8 x 3.5 TB = {nvme_tb:.1f} TB raw, dataset={dataset_tb:.1f} TB, headroom={headroom_tb:.1f} TB ({100*headroom_tb/nvme_tb:.1f}%)")
    print(f"24 TB copy rates: S3 s5cmd 3.0 h = {bw_s3:.2f} GB/s; peer fpsync 1.5 h = {bw_fpsync:.2f} GB/s; spare node = ~0 s")

    # Throughput / MFU / wall-clock checks
    n_gpus = 384
    n_params = 3.0e9
    total_tokens = 11.0e12
    peak_720 = 720e12   # p. 199 H100 realistic peak used by SmolLM3 sizing
    peak_989 = 989e12   # H100 SXM BF16 tensor core peak
    for tps_gpu in [12000, 13500, 14000, 15500]:
        total_tps = tps_gpu * n_gpus
        days = total_tokens / total_tps / 86400.0
        tflops = 6.0 * n_params * tps_gpu / 1e12
        mfu_720 = 100.0 * tflops / 720.0
        mfu_989 = 100.0 * tflops / 989.0
        print(f"{tps_gpu:,} tok/s/GPU -> {total_tps/1e6:.3f}M tok/s total | 11T={days:.1f} days | "
              f"{tflops:.1f} TFLOPS/GPU ({mfu_720:.1f}% of 720, {mfu_989:.1f}% of 989)")
    assert 23.0 < total_tokens / (14000 * n_gpus) / 86400.0 < 25.0
    # 50% throughput drop doubles wall time (p. 101)
    assert math.isclose(
        (total_tokens / (7000 * n_gpus)) / (total_tokens / (14000 * n_gpus)),
        2.0,
        abs_tol=1e-12,
    )
    # p. 103 diff slip verification
    assert 3_200_000 / 32_000 == 100
    assert math.isclose(640_000 / 3_200_000, 0.20, abs_tol=1e-12)
    assert math.isclose(6_000 / 32_000, 0.1875, abs_tol=1e-12)
    print("p. 103 diff slip: '-' lines labeled 'Short run (32k)' actually hold 3,200,000 steps (20.0% decay); "
          "'+' lines labeled 'Long run (3.2M)' hold 32,000 steps (18.75% decay)")

    print("PASS: section 3")
    return {
        "nvmeTb": nvme_tb,
        "datasetTb": dataset_tb,
        "bwS3Gbs": round(bw_s3, 2),
        "bwFpsyncGbs": round(bw_fpsync, 2),
        "days13500": round(total_tokens / (13500 * n_gpus) / 86400.0, 1),
        "days14000": round(total_tokens / (14000 * n_gpus) / 86400.0, 1),
        "mfu720_14k": round(100.0 * (6 * 3e9 * 14000) / peak_720, 1),
        "mfu989_14k": round(100.0 * (6 * 3e9 * 14000) / peak_989, 1),
    }


def check_shuffling() -> dict:
    section("4. Document-level vs sequence-level shuffling variance (pp. 104-105)")
    base = simulate_shuffling_variance(num_docs=64, batch_size=16, num_epochs=4, seed=42)
    assert base["variance_ratio"] > 8.0
    print(f"Base (64 docs, B=16, 4 ep, n_seq={base['n_sequences']}): "
          f"doc_var={base['doc_batch_var']:.4f}, seq_var={base['seq_batch_var']:.4f}, "
          f"ratio={base['variance_ratio']:.1f}x, max|mean| doc={base['doc_max_batch_mean']:.2f} vs seq={base['seq_max_batch_mean']:.2f}")

    # Verify global corpus mean invariance across shuffles
    rng = np.random.default_rng(42)
    arr = rng.normal(0.0, 1.0, size=256)
    perm = rng.permutation(arr)
    eps = np.finfo(np.float64).eps
    assert abs(float(arr.mean() - perm.mean())) <= 200 * eps * max(1.0, float(np.abs(arr).mean()))

    # Sweep batch size and long-doc count for Widget 2 tab 2
    sweep_b = []
    for bs in [4, 8, 16, 32, 64]:
        res = simulate_shuffling_variance(num_docs=64, batch_size=bs, num_epochs=8, seed=42)
        sweep_b.append({
            "batchSize": bs,
            "docVar": round(res["doc_batch_var"], 4),
            "seqVar": round(res["seq_batch_var"], 4),
            "ratio": round(res["variance_ratio"], 2),
        })
        print(f"  B={bs:2d}: doc_var={res['doc_batch_var']:.4f}, seq_var={res['seq_batch_var']:.4f}, ratio={res['variance_ratio']:.1f}x")

    # Build a single-epoch trace (first 12 batches of 16 seqs) for Scene 5
    rng2 = np.random.default_rng(42)
    doc_seqs = []
    for d in range(64):
        if d < 2:
            doc_seqs.append((1, rng2.normal(2.5, 0.25, size=24)))  # type 1: long +spike code
        elif d < 4:
            doc_seqs.append((2, rng2.normal(-2.0, 0.25, size=24)))  # type 2: long -spike code
        else:
            ns = int(rng2.integers(1, 4))
            doc_seqs.append((0, rng2.normal(float(rng2.normal(0.0, 0.35)), 0.35, size=ns)))
    ep_rng = np.random.default_rng(42 + 1009)
    order = ep_rng.permutation(64)
    flat_doc = np.concatenate([doc_seqs[i][1] for i in order])
    flat_seq = ep_rng.permutation(flat_doc)
    nb = len(flat_doc) // 16
    doc_trace = [round(float(flat_doc[b * 16 : (b + 1) * 16].mean()), 3) for b in range(nb)]
    seq_trace = [round(float(flat_seq[b * 16 : (b + 1) * 16].mean()), 3) for b in range(nb)]

    # 30-trial distribution check for unbiased noise bar (mean ratio ± SE)
    ratios = []
    for sd in range(100, 130):
        r = simulate_shuffling_variance(num_docs=64, batch_size=16, num_epochs=4, seed=sd)
        ratios.append(r["variance_ratio"])
    mean_r = float(np.mean(ratios))
    se_r = float(np.std(ratios, ddof=1) / math.sqrt(len(ratios)))
    print(f"30-seed B=16 variance ratio: {mean_r:.2f} +/- {se_r:.2f}x (SE)")

    print("PASS: section 4")
    return {
        "base": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in base.items()},
        "meanRatio30": round(mean_r, 2),
        "seRatio30": round(se_r, 2),
        "sweepB": sweep_b,
        "docTrace": doc_trace,
        "seqTrace": seq_trace,
    }


def check_tp2_seed_bug() -> dict:
    section("5. TP=2 identical-seed symmetry collapse and p. 107 eval gaps (pp. 105-107)")
    single = run_tp2_seed_experiment(steps=80, lr=0.015)
    assert single["bug_shard_diff_final"] == 0.0
    assert single["fix_shard_diff_final"] > 2.0
    assert single["fix_final_loss"] < single["bug_final_loss"]
    print(f"Single run (seed=1234, 80 steps): bug ||W0-W1||={single['bug_shard_diff_final']:.2e} loss={single['bug_final_loss']:.5f}, "
          f"fix ||W0-W1||={single['fix_shard_diff_final']:.3f} loss={single['fix_final_loss']:.5f}")

    # Paired 5-seed check including TP=1 half-width (h=16) and TP=1 full-width (h=32) references
    def train_ref(hidden: int, x: torch.Tensor, y: torch.Tensor, seed: int, steps: int = 80, lr: float = 0.015) -> float:
        g = torch.Generator().manual_seed(seed)
        d_in, d_out = x.shape[1], y.shape[1]
        w1 = nn.Parameter(torch.randn(d_in, hidden, generator=g) / math.sqrt(d_in))
        w2 = nn.Parameter(torch.randn(hidden, d_out, generator=g) / math.sqrt(hidden))
        opt = torch.optim.AdamW([w1, w2], lr=lr, weight_decay=0.0)
        loss_val = 0.0
        for _ in range(steps):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(torch.nn.functional.gelu(x @ w1) @ w2, y)
            loss.backward()
            opt.step()
            loss_val = float(loss.item())
        return loss_val

    bugs, fixes, halfs, fulls = [], [], [], []
    for sd in [11, 22, 33, 44, 55]:
        torch.manual_seed(sd)
        d_in, d_shard, d_out = 16, 16, 12
        x = torch.randn(192, d_in)
        w1_t = torch.randn(d_in, 2 * d_shard) / math.sqrt(d_in)
        w2_t = torch.randn(2 * d_shard, d_out) / math.sqrt(2 * d_shard)
        with torch.no_grad():
            y = torch.nn.functional.gelu(x @ w1_t) @ w2_t
        m_bug = TP2TwoLayerMLP(d_in, d_shard, d_out, seed=sd + 500, shared_tp_seed=True)
        m_fix = TP2TwoLayerMLP(d_in, d_shard, d_out, seed=sd + 500, shared_tp_seed=False)
        for m, bucket in [(m_bug, bugs), (m_fix, fixes)]:
            opt = torch.optim.AdamW(m.parameters(), lr=0.015, weight_decay=0.0)
            lv = 0.0
            for _ in range(80):
                opt.zero_grad()
                l = torch.nn.functional.mse_loss(m(x), y)
                l.backward()
                opt.step()
                lv = float(l.item())
            bucket.append(lv)
        assert m_bug.shard_diff_norm() == 0.0
        halfs.append(train_ref(d_shard, x, y, sd + 500))
        fulls.append(train_ref(2 * d_shard, x, y, sd + 500))

    diffs = np.array(bugs) - np.array(fixes)
    print(f"5-seed final MSE: bug(TP2 same)={np.mean(bugs):.4f}+/-{np.std(bugs, ddof=1)/math.sqrt(5):.4f}, "
          f"fix(TP2 diff)={np.mean(fixes):.4f}+/-{np.std(fixes, ddof=1)/math.sqrt(5):.4f}")
    print(f"5-seed refs: TP1 half(h=16)={np.mean(halfs):.4f}, TP1 full(h=32)={np.mean(fulls):.4f}")
    print(f"Paired (bug - fix) MSE={np.mean(diffs):.4f} +/- {np.std(diffs, ddof=1)/math.sqrt(5):.4f}")
    assert np.mean(diffs) > 3.0 * (np.std(diffs, ddof=1) / math.sqrt(5))

    # Dataloader divergence caveat: if TP ranks also diverge on batch sampling, loss explodes vs shared batch
    torch.manual_seed(99)
    x0 = torch.randn(32, 16)
    x1 = torch.randn(32, 16)  # different batch on tp_rank=1
    w1_c = torch.randn(16, 16)
    w2_c = torch.randn(16, 12)
    # Correct TP=2 sees identical x0 on both ranks:
    y_ok = torch.nn.functional.gelu(x0 @ w1_c) @ w2_c + torch.nn.functional.gelu(x0 @ w1_c) @ w2_c
    # Broken dataloader TP=2 mixes x0 and x1 inside the same forward:
    y_mix = torch.nn.functional.gelu(x0 @ w1_c) @ w2_c + torch.nn.functional.gelu(x1 @ w1_c) @ w2_c
    mismatch = float((y_ok - y_mix).norm().item() / y_ok.norm().item())
    assert mismatch > 0.5
    print(f"Caveat check (if dataloader diverges across TP ranks): relative output error = {100*mismatch:.1f}%")

    # Pixel read-offs from p-107.png (smoothed eval curves, approx +/-0.5-1 pp)
    evals_p107 = [
        {"bench": "HellaSwag", "fix100": 61.8, "bug100": 57.9, "s2_100": 55.4, "fix150": 64.6, "bug150": 60.5},
        {"bench": "MMLU", "fix100": 35.3, "bug100": 33.5, "s2_100": 33.2, "fix150": 36.1, "bug150": 34.3},
        {"bench": "ARC", "fix100": 52.1, "bug100": 49.4, "s2_100": 48.7, "fix150": 53.6, "bug150": 50.2},
        {"bench": "PIQA", "fix100": 74.0, "bug100": 72.2, "s2_100": 72.7, "fix150": 74.5, "bug150": 72.8},
        {"bench": "OpenBookQA", "fix100": 32.7, "bug100": 31.7, "s2_100": 31.0, "fix150": 34.0, "bug150": 33.2},
        {"bench": "WinoGrande", "fix100": 52.4, "bug100": 51.5, "s2_100": 52.5, "fix150": 52.7, "bug150": 51.3},
    ]
    for e in evals_p107:
        e["gap150"] = round(e["fix150"] - e["bug150"], 1)
    print("p-107 150B read-off gaps (fix - bug, approx pp): "
          + ", ".join(f"{e['bench']} +{e['gap150']:.1f}" for e in evals_p107))

    # Downsample PyTorch loss curves (every 4th step + final) for Scene 6
    idxs = list(range(0, 80, 4)) + [79]
    curve_bug = [[i + 1, round(single["losses_bug"][i], 4)] for i in idxs]
    curve_fix = [[i + 1, round(single["losses_fix"][i], 4)] for i in idxs]

    print("PASS: section 5")
    return {
        "bugDiff": 0.0,
        "fixDiff": round(single["fix_shard_diff_final"], 3),
        "bugLoss": round(single["bug_final_loss"], 4),
        "fixLoss": round(single["fix_final_loss"], 4),
        "meanBug5": round(float(np.mean(bugs)), 4),
        "meanFix5": round(float(np.mean(fixes)), 4),
        "meanHalf5": round(float(np.mean(halfs)), 4),
        "meanFull5": round(float(np.mean(fulls)), 4),
        "pairedDiff": round(float(np.mean(diffs)), 4),
        "pairedSe": round(float(np.std(diffs, ddof=1) / math.sqrt(5)), 4),
        "dlMismatchPct": round(100 * mismatch, 1),
        "curveBug": curve_bug,
        "curveFix": curve_fix,
        "evalsP107": evals_p107,
    }


def check_rope_abf_yarn_and_pareto() -> dict:
    section("6. Mid-training RoPE ABF, YaRN, attention cost, and p. 113 Pareto frontier (pp. 110-113)")
    d_head = 128
    bases = [10_000, 50_000, 100_000, 500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000]
    wl_table = {}
    for b in bases:
        wls = rope_wavelengths(d_head, float(b))
        wl_table[str(b)] = [round(float(v), 2) for v in wls]

    ratios = {str(s): int(round(attention_quad_ratio(s, 4096))) for s in [4096, 8192, 16384, 32768, 65536, 131072, 262144]}
    print("Quadratic self-attention ratio (S/4096)^2: " + ", ".join(f"{k}:{v}x" for k, v in ratios.items()))
    # Fixed token budget: forward FLOPs per token = 2N (weights) + 4*S*h*L (QK^T and AV over all heads).
    n_par, h_dim, n_lay = 3.0e9, 2048, 36

    def flops_per_token(s: int) -> float:
        return 2.0 * n_par + 4.0 * s * h_dim * n_lay

    for s, want in ((32768, 2.17), (65536, 3.51), (131072, 6.20)):
        rel = flops_per_token(s) / flops_per_token(4096)
        assert abs(rel - want) < 0.01, (s, rel)
        assert math.isclose((s / 4096) ** 2 / (s / 4096), s / 4096)
        print(f"  Per token at S={s}: attention x{s // 4096}, whole 3B model x{rel:.2f} (vs 4k)")
    ext_frac = 100.0 * (100e9 / 11e12)
    print(f"Long-context stage budget: 2 x 50B = 100B tokens ({ext_frac:.2f}% of 11T)")

    # Verify inverse formula consistency: at k=r_high, orig_ctx/lambda_k == beta; at k=r_low, == alpha
    for orig, b, s in [(32768, 2e6, 2.0), (65536, 5e6, 2.0), (65536, 5e6, 4.0)]:
        eff, ms, rh, rl = yarn_effective_inv_freq(d_head, b, s, orig, alpha=1.0, beta=32.0)
        n_rot_rh = orig / (2.0 * math.pi * (b ** (2.0 * rh / d_head)))
        n_rot_rl = orig / (2.0 * math.pi * (b ** (2.0 * rl / d_head)))
        assert math.isclose(n_rot_rh, 32.0, rel_tol=1e-9)
        assert math.isclose(n_rot_rl, 1.0, rel_tol=1e-9)

    # Check high-freq invariance & low-freq scaling at s=2, orig=65536, b=5M
    eff, ms, _, _ = yarn_effective_inv_freq(d_head, 5e6, 2.0, 65536)
    raw = 5e6 ** (-2.0 * np.arange(64) / d_head)
    assert math.isclose(float(eff[0] / raw[0]), 1.0, abs_tol=1e-12)
    assert math.isclose(float(eff[-1] / raw[-1]), 0.5, abs_tol=1e-12)

    # p-113.png Pareto frontier pixel read-offs (6 base models, 12 benchmarks)
    pareto = [
        {"name": "Qwen3 1.7B", "sizeB": 1.70, "score": 2.12, "color": "dim", "smol": False},
        {"name": "SmolLM3 3B", "sizeB": 3.00, "score": 4.00, "color": "hi", "smol": True},
        {"name": "Qwen2.5 3B", "sizeB": 3.10, "score": 3.12, "color": "data", "smol": False},
        {"name": "Llama3.2 3B", "sizeB": 3.20, "score": 2.30, "color": "base", "smol": False},
        {"name": "Qwen3 4B", "sizeB": 4.00, "score": 4.91, "color": "data", "smol": False},
        {"name": "Gemma3 4B", "sizeB": 4.29, "score": 4.50, "color": "cand", "smol": False},
    ]
    mean_s = sum(p["score"] for p in pareto) / len(pareto)
    print(f"p-113 Pareto read-off sum={sum(p['score'] for p in pareto):.2f}, mean={mean_s:.3f} (axis prints 'Win Rate (%)' with values 2.0-5.0)")

    print("PASS: section 6")
    return {
        "dHead": d_head,
        "bases": bases,
        "wavelengths": wl_table,
        "quadRatios": ratios,
        "extPct": round(ext_frac, 2),
        "pareto": pareto,
    }


def check_selfchecks() -> None:
    section("7. Companion Self-Checks (EX1, EX2, EX3 — kept strictly inside #selfchecks folds)")

    # EX1: Finite-pool epoch budget on 9.0T Stage 1 + 1.5T Stage 2
    p_en, p_ml, p_ma = 5100.0, 628.0, 54.0
    s1_t = 9.0
    d_en_1 = s1_t * 1000.0 * (1.0 - 0.18 - 0.10 - 0.045)  # 67.5% = 6075B
    d_ml_1 = s1_t * 1000.0 * 0.18                         # 1620B
    d_ma_1 = s1_t * 1000.0 * 0.045                        # 405B
    ep_en_1, ep_ml_1, ep_ma_1 = d_en_1 / p_en, d_ml_1 / p_ml, d_ma_1 / p_ma
    max_ma_4ep = max_share_for_epochs(s1_t, p_ma, 4.0)
    # Stage 2: 1.5T, 9% math on 54B + 90B = 144B combined pool
    s2_t = 1.5
    d_ma_2 = s2_t * 1000.0 * 0.09                         # 135B
    cum_ma_tot = d_ma_1 + d_ma_2                          # 540B
    comb_pool = p_ma + 90.0                               # 144B
    ep_comb = cum_ma_tot / comb_pool
    # Proportional sampling across 144B in Stage 2: 54/144 = 0.375 of 135B goes to original 54B pool
    add_orig_prop = d_ma_2 * (p_ma / comb_pool)
    ep_orig_prop = (d_ma_1 + add_orig_prop) / p_ma
    # Baseline 3% Stage 1 (270B) + proportional Stage 2:
    ep_orig_base_prop = (270.0 + add_orig_prop) / p_ma
    print(f"EX1(a) 9T @ 67.5/18/10/4.5: EN={d_en_1:.1f}B ({ep_en_1:.3f} ep), "
          f"ML={d_ml_1:.1f}B ({ep_ml_1:.3f} ep), Math={d_ma_1:.1f}B ({ep_ma_1:.2f} ep)")
    print(f"EX1(a) max math share for <=4.0 ep @ 9T = {100*max_ma_4ep:.2f}% ({4.0*p_ma:.0f}B tokens)")
    print(f"EX1(b) Stage 2 (1.5T, 9% math = {d_ma_2:.0f}B), combined pool={comb_pool:.0f}B: "
          f"cum_math={cum_ma_tot:.0f}B -> {ep_comb:.2f} ep combined; "
          f"original 54B proportional draw adds {add_orig_prop:.3f}B -> {ep_orig_prop:.4f} ep total "
          f"(vs {ep_orig_base_prop:.4f} ep if Stage 1 used 3%)")
    assert math.isclose(max_ma_4ep, 0.024, abs_tol=1e-9)
    assert math.isclose(ep_comb, 3.75, abs_tol=1e-9)

    # EX2: Rewind-and-skip compute waste vs TP=2 restart cost
    n_gpus = 384
    tps_gpu = 13_800.0
    gbs = 2_359_296.0  # 576 * 4096 (p. 92: 2.36M tokens)
    total_tps = n_gpus * tps_gpu
    ckpt_hr = 2.0
    ckpt_toks = total_tps * ckpt_hr * 3600.0
    skip_batches = 400
    skip_toks = skip_batches * gbs
    rewind_gpu_hr = n_gpus * ckpt_hr  # skipped batches are never trained on, so they cost no GPU time
    falcon_batches = 1.0e9 / gbs
    # Restart at 1.0T tokens
    restart_toks = 1.0e12
    restart_sec = restart_toks / total_tps
    restart_hr = restart_sec / 3600.0
    restart_days = restart_hr / 24.0
    restart_gpu_hr = n_gpus * restart_hr
    print(f"EX2(a) total_tps={total_tps:,.0f} tok/s; 2h ckpt={ckpt_toks/1e9:.2f}B tok ({rewind_gpu_hr:.0f} H100-h); "
          f"{100*ckpt_toks/1e12:.2f}% of 1T; 400 skipped batches={skip_toks/1e9:.4f}B tok of data "
          f"({100*skip_toks/11e12:.4f}% of 11T, no compute)")
    print(f"EX2(a) Falcon 1B skip = {falcon_batches:.1f} batches")
    print(f"EX2(b) 1.0T restart = {restart_hr:.2f} h = {restart_days:.3f} days = {restart_gpu_hr:,.0f} H100-h "
          f"({100*restart_toks/11e12:.2f}% of 11T, {restart_gpu_hr/rewind_gpu_hr:.1f}x one rewind)")

    # EX3: RoPE ABF wavelengths and YaRN band for d_head=128
    d_head = 128
    for b in [50_000.0, 2_000_000.0, 5_000_000.0]:
        wls = rope_wavelengths(d_head, b)
        counts = {L: int(np.sum(wls > L)) for L in [4096, 32768, 65536]}
        print(f"EX3(a) b={b:,.0f}: lambda_0={wls[0]:.4f}, lambda_63={wls[-1]:,.1f} | "
              f"#pairs(lambda_k > L): 4k->{counts[4096]}, 32k->{counts[32768]}, 64k->{counts[65536]}")
    _, mscale, r_high, r_low = yarn_effective_inv_freq(d_head, 5_000_000.0, 2.0, 65_536, alpha=1.0, beta=32.0)
    k_untouched = [k for k in range(64) if k <= r_high]
    k_interp = [k for k in range(64) if r_high < k < r_low]
    k_scaled = [k for k in range(64) if k >= r_low]
    assert len(k_untouched) + len(k_interp) + len(k_scaled) == 64
    print(f"EX3(b) YaRN 64k->128k (b=5M, s=2, alpha=1, beta=32): r_high={r_high:.3f}, r_low={r_low:.3f} | "
          f"untouched={len(k_untouched)} (k=0..{k_untouched[-1]}), interp={len(k_interp)} (k={k_interp[0]}..{k_interp[-1]}), "
          f"scaled={len(k_scaled)} (k={k_scaled[0]}..{k_scaled[-1]}) | mscale={mscale:.4f}")
    # Also compute exact integer threshold check for gamma(k) at k=24, 25, 38, 39
    k_arr = np.arange(64, dtype=np.float64)
    gamma = np.clip((r_low - k_arr) / (r_low - r_high), 0.0, 1.0)
    print(f"  gamma check: k=24->{gamma[24]:.4f}, k=25->{gamma[25]:.4f}, k=38->{gamma[38]:.4f}, k=39->{gamma[39]:.4f}")

    print("PASS: section 7")


def main() -> None:
    t0 = time.perf_counter()
    print("=== Ch 5 Verification Suite (Apple M3 Max arm64 CPU, PyTorch/NumPy) ===")
    data = {
        "curation": check_data_curation(),
        "dedup": check_dedup_and_ngram(),
        "storage": check_storage_and_throughput(),
        "shuffle": check_shuffling(),
        "tp2": check_tp2_seed_bug(),
        "context": check_rope_abf_yarn_and_pareto(),
        "meta": {
            "device": "Apple M3 Max arm64 CPU",
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
    }
    check_selfchecks()
    section("8. Boundary input validation regression tests")
    bad_calls = [
        ("stage_epoch_report horizon<=0", lambda: stage_epoch_report(0.0, {"a": 1.0}, {"a": 10.0})),
        ("stage_epoch_report pool<=0", lambda: stage_epoch_report(1.0, {"a": 1.0}, {"a": -5.0})),
        ("stage_epoch_report neg share", lambda: stage_epoch_report(1.0, {"a": 1.2, "b": -0.2}, {"a": 10.0})),
        ("max_share_for_epochs pool<=0", lambda: max_share_for_epochs(8.0, 0.0, 5.0)),
        ("blend_annealing_mix w>1", lambda: blend_annealing_mix({"a": 1.0}, {"b": 1.0}, new_weight=1.5)),
        ("max_repeated_ngram min>max", lambda: max_repeated_ngram_count([1, 2], min_n=5, max_n=2)),
        ("minhash_signature k<=0", lambda: minhash_signature("hello", k_shingle=0)),
        ("lsh_collision_prob s>1", lambda: lsh_collision_prob(1.2, 16, 4)),
        ("simulate_shuffling_variance B<=0", lambda: simulate_shuffling_variance(batch_size=0)),
        ("simulate_shuffling_variance B>n_seq", lambda: simulate_shuffling_variance(num_docs=2, batch_size=1000)),
        ("rope_wavelengths odd d_head", lambda: rope_wavelengths(63, 10000.0)),
        ("yarn_effective_inv_freq scale<=0", lambda: yarn_effective_inv_freq(128, 5e6, 0.0, 65536)),
        ("attention_quad_ratio len<=0", lambda: attention_quad_ratio(0, 4096)),
    ]
    for label, fn in bad_calls:
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {label}")
    print(f"Verified {len(bad_calls)} boundary ValueError guards.")
    print("PASS: section 8")

    out_js = ROOT / "assets" / "ch05-data.js"
    payload = json.dumps(data, indent=2)
    out_js.write_text(
        "/* Generated by checks/ch05_checks.py. Do not edit by hand. */\n"
        f"window.CH05 = {payload};\n",
        encoding="utf-8",
    )
    dt = time.perf_counter() - t0
    print(f"\nWrote {out_js.relative_to(ROOT)} ({out_js.stat().st_size:,} bytes)")
    print(f"ALL CHECKS PASSED in {dt:.2f}s")


if __name__ == "__main__":
    main()
