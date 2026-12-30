#!/usr/bin/env python3
"""Appendix C (Practical issues), Lambert RLHF: the arithmetic behind C.1 and C.2, checked two ways where possible.

    python3 books/lambert-rlhf/checks/appC_evalnoise.py | tee books/lambert-rlhf/data/appC-evalnoise-2026-11-29.txt

1. The Olmo 3 compute accounting quoted on p. 247, in GPU-hours, plus the Olmo 3 report's own totals
   (Olmo Team, 2025, arXiv 2512.13961: 1,024 H100s, ~56 days, $2 per H100-hour -> $2.75M; ~47 days pre-, ~9 post-).
2. The binomial model of evaluation noise: a benchmark of n prompts, prompt i solved with probability p_i, k samples
   per prompt (Avg@k). One run's score has standard deviation 100 * sqrt(sum_i p_i (1 - p_i) / k) / n points.
   Checked against a Monte Carlo of 200,000 runs for the 30-prompt example drawn in Scene 2.
3. Table 10 (p. 248) is the mean over 14 models of a standard deviation computed from 3 runs. How biased and how
   noisy is that statistic? Closed form (c4 for n = 3) and Monte Carlo.
4. For benchmarks whose public size is unambiguous: the largest standard deviation the binomial model allows,
   50 / sqrt(n k), and the average per-prompt variance p(1 - p) that Table 10 implies.
5. The rerun arithmetic: Avg@10 divides the standard deviation by sqrt(10).
Writes data/appC-evalnoise.json.
"""
import json
import math
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent

# Table 10, p. 248 (read from the page image): category, benchmark, standard deviation in points.
TABLE10 = [("High Variance", "GPQA", 1.48), ("High Variance", "AlpacaEval 3", 1.24), ("High Variance", "IFEval", 0.88),
           ("Stable", "ZebraLogic", 0.56), ("Stable", "Omega", 0.56), ("Stable", "AIME 24 (Avg@32)", 0.54),
           ("Stable", "HumanEvalPlus", 0.46), ("Stable", "AgiEval", 0.43), ("Stable", "BigBenchHard", 0.39),
           ("Very Stable", "LiveCodeBench (Avg@10)", 0.29), ("Very Stable", "MBPPPlus", 0.27), ("Very Stable", "MATH", 0.25),
           ("Very Stable", "MMLU", 0.22), ("Very Stable", "PopQA", 0.16)]
# Public sizes where the benchmark has one standard form (n prompts, k samples per prompt as named in Table 10).
# Olmo 3's exact subsets are not given in the book; GPQA, AlpacaEval 3, Omega, AgiEval, LiveCodeBench and MATH have
# several common versions and are left out.
SIZES = {"IFEval": (541, 1), "ZebraLogic": (1000, 1), "AIME 24 (Avg@32)": (30, 32), "HumanEvalPlus": (164, 1),
         "BigBenchHard": (6511, 1), "MBPPPlus": (378, 1), "MMLU": (14042, 1), "PopQA": (14267, 1)}

# Scene 2's benchmark: 30 prompts, the size of AIME. 14 always solved, 10 never, 6 in between.
SCENE_P = [1, 0, 1, 0.5, 1, 0, 1, 1, 0.2, 0, 1, 0, 0.9, 1, 1, 0, 0.35, 1, 0, 1, 0.75, 0, 1, 1, 0, 0.6, 1, 0, 1, 0]


def sd_binomial(p, k=1):
    p = np.asarray(p, float)
    return 100 * math.sqrt(float(np.sum(p * (1 - p))) / k) / len(p)


def main():
    rng = np.random.default_rng(20261129)
    out = {"date": time.strftime("%Y-%m-%d"), "numpy": np.__version__}
    print(f"# Appendix C arithmetic · numpy {np.__version__} · {out['date']}")

    # ---- 1. compute accounting
    sft = 4 * 256 * 36
    dpo_job = 64 * 18
    olmo31 = 224 * 21 * 24
    cluster = 1024 * 56 * 24
    post_ceiling = 1024 * 9 * 24
    acc = {"sft": sft, "dpo_job": dpo_job, "olmo31": olmo31, "cluster_total": cluster, "cluster_cost_usd": cluster * 2,
           "post_ceiling": post_ceiling, "pre_days": 47, "post_days": 9, "total_days": 56,
           "sft_cluster_days": sft / (1024 * 24), "olmo31_cluster_days": olmo31 / (1024 * 24),
           "dev10": 10 * post_ceiling, "dev100": 100 * post_ceiling}
    print(f"SFT sweep: 4 learning rates x 256 GPUs x 36 h = {sft:,} GPU-hours "
          f"(= {acc['sft_cluster_days']:.2f} days of the whole 1,024-GPU cluster)")
    print(f"DPO: 64 GPUs x 18 h = {dpo_job:,} GPU-hours per job (number of jobs not stated)")
    print(f"Olmo 3.1 continuation: 224 GPUs x 21 days x 24 h = {olmo31:,} GPU-hours "
          f"(= {acc['olmo31_cluster_days']:.2f} cluster-days; {100 * olmo31 / cluster:.1f}% of the Olmo 3 cluster total)")
    print(f"Olmo 3 report: 1,024 H100 x 56 days = {cluster:,} GPU-hours x $2 = ${cluster * 2 / 1e6:.3f}M (report: $2.75M)")
    print(f"post-training wall clock ~9 of 56 days = {100 * 9 / 56:.0f}%; if it had used the whole cluster: {post_ceiling:,} GPU-hours "
          f"-> 10x-100x development = {10 * post_ceiling / 1e6:.1f}M to {100 * post_ceiling / 1e6:.1f}M GPU-hours")
    assert sft == 36864 and olmo31 == 112896 and abs(cluster * 2 - 2.75e6) < 0.01e6
    out["compute"] = acc

    # ---- 2. binomial model: closed form against Monte Carlo
    p = np.array(SCENE_P, float)
    runs = 200_000
    res = {}
    for k in (1, 32):
        scores = 100 * (rng.random((runs, len(p), k)) < p[None, :, None]).mean(axis=(1, 2)) if k == 1 else None
        if k == 32:   # 200,000 x 30 x 32 is large; use binomial counts per prompt instead (same distribution)
            scores = 100 * (rng.binomial(k, p, size=(runs, len(p))) / k).mean(1)
        mc, cf = float(scores.std(ddof=1)), sd_binomial(p, k)
        res[k] = {"mc": mc, "closed": cf, "mean": float(scores.mean())}
        print(f"scene benchmark (30 prompts, {int((p == 1).sum())} always solved, {int((p == 0).sum())} never, "
              f"{int(((p > 0) & (p < 1)).sum())} uncertain), k = {k}: closed form sd {cf:.4f} points, "
              f"Monte Carlo {mc:.4f} ({runs:,} runs), mean score {scores.mean():.3f} (expected {100 * p.mean():.3f})")
        assert abs(mc - cf) / cf < 0.01
    ceiling30 = 50 / math.sqrt(30)
    print(f"for comparison, 30 prompts all at p = 0.5: {ceiling30:.3f} points (k = 1), {ceiling30 / math.sqrt(32):.3f} (k = 32)")
    out["scene"] = {"p": SCENE_P, "sd1": res[1]["closed"], "sd32": res[32]["closed"], "mc1": res[1]["mc"], "mc32": res[32]["mc"],
                    "mean": float(100 * p.mean()), "ceiling1": ceiling30, "ceiling32": ceiling30 / math.sqrt(32)}

    # ---- 3. the Table 10 statistic: mean over 14 models of a 3-run sample standard deviation
    c4 = math.sqrt(2 / 2) * math.gamma(1.5) / math.gamma(1.0)
    sd_s = math.sqrt(1 - c4 ** 2)
    cv14 = sd_s / math.sqrt(14) / c4
    sims = rng.standard_normal((200_000, 14, 3)).std(axis=2, ddof=1).mean(axis=1)
    print(f"Table 10 statistic, true sd = 1: expected value c4(3) = {c4:.4f} (Monte Carlo {sims.mean():.4f}); "
          f"sd of one 3-run sd {sd_s:.4f}; sd of the 14-model mean {sd_s / math.sqrt(14):.4f} (Monte Carlo {sims.std():.4f}); "
          f"relative standard error {100 * cv14:.1f}%")
    out["table_stat"] = {"c4": c4, "mc_mean": float(sims.mean()), "sd_one": sd_s, "sd_mean14": sd_s / math.sqrt(14),
                         "mc_sd_mean14": float(sims.std()), "cv14": cv14}
    # When can two entries be told apart? Probability that the observed order of two entries is reversed, given
    # true values in the ratio of the observed ones (a rough guide; both entries carry relative error cv14).
    pairs = [("IFEval", "ZebraLogic"), ("ZebraLogic", "AIME 24 (Avg@32)"), ("GPQA", "AlpacaEval 3"), ("BigBenchHard", "LiveCodeBench (Avg@10)"),
             ("MMLU", "PopQA"), ("AlpacaEval 3", "IFEval")]
    T = {b: v for _, b, v in TABLE10}
    flips = {}
    for a, b in pairs:
        za = 1 + cv14 * rng.standard_normal(400_000)
        zb = 1 + cv14 * rng.standard_normal(400_000)
        flip = float(np.mean(T[a] * za < T[b] * zb))
        flips[f"{a} > {b}"] = flip
        print(f"  {a} {T[a]} vs {b} {T[b]}: chance a rerun of the whole table would reverse the order {100 * flip:.1f}%")
    out["flips"] = flips

    # ---- 4. ceilings and implied per-prompt variance
    rows = []
    for cat, b, v in TABLE10:
        r = {"cat": cat, "bench": b, "sd": v}
        if b in SIZES:
            n, k = SIZES[b]
            sigma = v / c4                                      # undo the small-sample bias
            r.update(n=n, k=k, ceiling=50 / math.sqrt(n * k), implied_pq=(sigma / 100) ** 2 * n * k,
                     coinflip_share=(sigma / 100) ** 2 * n * k / 0.25)
            print(f"{b:24s} n={n:6d} k={k:2d}: table {v:.2f}, bias-corrected {sigma:.3f}; binomial ceiling {r['ceiling']:.3f}; "
                  f"implied mean p(1-p) {r['implied_pq']:.4f} = {100 * r['coinflip_share']:.1f}% of a coin flip per prompt")
            assert sigma <= r["ceiling"], b                     # sampling alone could produce every listed value
        rows.append(r)
    out["table10"] = rows

    # ---- 5. reruns
    lcb1 = 0.29 * math.sqrt(10)
    aime1 = 0.54 * math.sqrt(32)
    print(f"LiveCodeBench Avg@10 0.29 -> a single run would be 0.29 x sqrt(10) = {lcb1:.3f} (IFEval 0.88, AlpacaEval 3 1.24)")
    print(f"AIME 24 Avg@32 0.54 -> a single sample per problem would be 0.54 x sqrt(32) = {aime1:.3f}")
    out["reruns"] = {"lcb_single": lcb1, "aime_single": aime1}

    # ---- C.4: a 10-20 point drop on a very stable evaluation, in units of its run-to-run standard deviation
    z = {b: (10 / T[b], 20 / T[b]) for b in ("MMLU", "PopQA", "GPQA")}
    for b, (lo, hi) in z.items():
        print(f"a 10-20 point drop on {b} (sd {T[b]}) is {lo:.0f} to {hi:.0f} standard deviations")
    out["drop_z"] = z

    (HERE / "data/appC-evalnoise.json").write_text(json.dumps(out, indent=1))
    print("wrote data/appC-evalnoise.json")


if __name__ == "__main__":
    main()
