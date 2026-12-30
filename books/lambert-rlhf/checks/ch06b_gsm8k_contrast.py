#!/usr/bin/env python3
"""Chapter 6, Suggested Experiments 3 and 4 (p. 100): group contrast for Qwen3-0.6B on GSM8K, from real rollouts.

The companion repository publishes RLHF-Book/gsm8k-qwen3-0.6B-rollouts (used by code/reward_models/train_orm.py):
for every GSM8K question, many completions sampled from Qwen3-0.6B, each scored 0/1 against the reference answer.
That is exactly what Experiment 4 asks to report before training: does a prompt group contain contrast?

A group of G completions of one prompt has contrast unless all G are right or all G are wrong. If a prompt's
completions are right with probability p, that chance is 1 - p^G - (1 - p)^G. This script measures p for every
prompt from its logged completions, then for G = 1..32 computes the expected fraction of groups with contrast
two ways: the formula (sampling with replacement) and exact draws without replacement from the logged
completions (hypergeometric), and checks them against a direct simulation.

Runs anywhere `datasets` is installed and the dataset is cached:
    HF_HUB_OFFLINE=1 python ch06b_gsm8k_contrast.py out.json
"""
import json
import math
import random
import sys

from datasets import load_dataset


def main(out):
    d = load_dataset("RLHF-Book/gsm8k-qwen3-0.6B-rollouts")
    res = {"splits": {}}
    for split in ("train", "test"):
        rows = d[split]
        counts = []
        for r in rows:
            rew = json.loads(r["rewards"]) if isinstance(r["rewards"], str) else list(r["rewards"])
            counts.append((sum(1 for x in rew if float(x) >= 1.0), len(rew)))
        n = [c[1] for c in counts]
        p = [k / m for k, m in counts]
        Gs = list(range(1, 33))
        formula, exact = [], []
        for G in Gs:
            formula.append(sum(1 - q ** G - (1 - q) ** G for q in p) / len(p))
            tot = 0.0
            for k, m in counts:
                if G > m:
                    tot += float("nan")
                    continue
                all_right = math.comb(k, G) / math.comb(m, G)
                all_wrong = math.comb(m - k, G) / math.comb(m, G)
                tot += 1 - all_right - all_wrong
            exact.append(tot / len(counts))
        rng = random.Random(0)
        sim = {}
        for G in (2, 4, 8, 16):
            hits = trials = 0
            for k, m in counts:
                pool = [1] * k + [0] * (m - k)
                for _ in range(20):
                    s = rng.sample(pool, G)
                    hits += 0 < sum(s) < G
                    trials += 1
            sim[G] = hits / trials
        hist = [0] * 11
        for q in p:
            hist[min(10, int(q * 10))] += 1
        res["splits"][split] = {
            "prompts": len(rows), "completions_per_prompt": sorted(set(n)), "mean_accuracy": sum(p) / len(p),
            "frac_all_right": sum(1 for q in p if q == 1) / len(p), "frac_all_wrong": sum(1 for q in p if q == 0) / len(p),
            "hist_p": hist, "G": Gs, "contrast_formula": formula, "contrast_exact": exact, "contrast_sim": sim,
        }
        s = res["splits"][split]
        print(f"{split}: {s['prompts']} prompts, {s['completions_per_prompt']} completions each, mean accuracy {s['mean_accuracy']:.4f}")
        print(f"  prompts with every logged completion right {s['frac_all_right']:.4f}, every one wrong {s['frac_all_wrong']:.4f}")
        print(f"  histogram of per-prompt accuracy in tenths (last bin = 1.0): {hist}")
        for G in (1, 2, 4, 8, 16, 32):
            print(f"  G={G:2d}: groups with contrast, formula {formula[G - 1]:.4f}  without replacement {exact[G - 1]:.4f}" +
                  (f"  simulated {sim[G]:.4f}" if G in sim else ""))
    first = d["train"][0]
    comps = json.loads(first["completions"]) if isinstance(first["completions"], str) else first["completions"]
    res["example_lengths_chars"] = [len(c) for c in comps[:8]]
    with open(out, "w") as fh:
        json.dump(res, fh)


if __name__ == "__main__":
    main(sys.argv[1])
