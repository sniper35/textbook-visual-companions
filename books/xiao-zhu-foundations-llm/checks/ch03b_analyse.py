#!/usr/bin/env python3
"""Turn the GSM8K runs of checks/ch03b_gsm8k.py into the numbers on the ch03b page.

    python3 books/xiao-zhu-foundations-llm/checks/ch03b_analyse.py

Reads  data/ch03b-gsm8k-q05.json, data/ch03b-gsm8k-q15.json   (raw per-problem predictions from the box)
Writes data/ch03b-gsm8k-<date>.txt (log), data/ch03b-gsm8k.json, assets/ch03b-data.js (window.CH03B)

Self-consistency accuracy at n samples is the exact average over every n-subset of the 16 drawn paths,
with ties broken uniformly at random, so it carries no extra sampling noise from choosing subsets.
Standard errors are over problems; differences between methods are paired by problem.
"""
import datetime
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
DATE = "2026-11-29"
MODELS = {"q05": "Qwen2.5-0.5B-Instruct", "q15": "Qwen2.5-1.5B-Instruct"}
log_lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    log_lines.append(s)


def correct(pred, gold):
    return pred is not None and abs(pred - gold) < 1e-6


def mean_se(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))


def vote_accuracy(samples, gold, n):
    """Exact expected accuracy of a majority vote over a random n-subset of `samples`."""
    ids = {}
    codes = np.array([ids.setdefault(a, len(ids)) if a is not None else -1 for a in samples])
    good = {ids[a] for a in ids if correct(a, gold)}
    D = max(len(ids), 1)
    combos = np.array(list(itertools.combinations(range(len(samples)), n)))      # (C, n)
    sub = codes[combos]                                                            # (C, n) answer ids
    counts = np.zeros((len(combos), D))
    for j in range(n):
        valid = sub[:, j] >= 0
        np.add.at(counts, (np.nonzero(valid)[0], sub[valid, j]), 1)
    top = counts.max(1, keepdims=True)
    winners = (counts == top) & (top > 0)
    if not good:
        return 0.0
    g = sorted(good)
    win_good = winners[:, g].sum(1)
    return float(np.mean(win_good / np.maximum(winners.sum(1), 1)))


def pass_at(samples, gold, n):
    N, c = len(samples), sum(correct(a, gold) for a in samples)
    return 1.0 - math.comb(N - c, n) / math.comb(N, n)


def analyse(key):
    R = json.load(open(HERE / f"data/ch03b-gsm8k-{key}.json"))
    gold, n = R["gold"], R["n"]
    S = R["samples"]
    out = {"model": MODELS[key], "n": n, "samples": S, "temperature": R["temperature"], "seconds": R["seconds"], "gpu": R.get("gpu")}
    log(f"\n## {MODELS[key]}: {n} GSM8K test problems, {S} sampled paths each at T = {R['temperature']}, run {R['seconds']} s on {R.get('gpu')}")
    per = {}
    for c in ["direct", "zs_cot", "cot_A", "cot_B", "cot_C"]:
        per[c] = np.array([correct(p, g) for p, g in zip(R[c], gold)], float)
        m, se = mean_se(per[c])
        out[c] = {"acc": m, "se": se}
        log(f"{c:8s} accuracy {100 * m:5.1f}% ± {100 * se:.1f}")
    # prompt ensembling: vote over the three greedy CoT answers (different demonstrations)
    pe = []
    for i, g in enumerate(gold):
        pe.append(vote_accuracy([R["cot_A"][i], R["cot_B"][i], R["cot_C"][i]], g, 3))
    per["prompt_ens3"] = np.array(pe)
    out["prompt_ens3"] = dict(zip(["acc", "se"], mean_se(pe)))
    log(f"prompt ensemble of A, B, C (vote, Eq. 3.6): {100 * out['prompt_ens3']['acc']:.1f}% ± {100 * out['prompt_ens3']['se']:.1f}")
    # self-consistency curve and pass@n
    sc = np.array([[vote_accuracy(R["sc"][i], gold[i], k) for k in range(1, S + 1)] for i in range(n)])   # (n, S)
    pa = np.array([[pass_at(R["sc"][i], gold[i], k) for k in range(1, S + 1)] for i in range(n)])
    out["sc_curve"] = [float(v) for v in sc.mean(0)]
    out["sc_se"] = [float(v) for v in sc.std(0, ddof=1) / math.sqrt(n)]
    out["pass_curve"] = [float(v) for v in pa.mean(0)]
    log("self-consistency, accuracy of the vote over n sampled paths (exact mean over all n-subsets):")
    log("  n   " + "  ".join(f"{k:>5d}" for k in [1, 2, 3, 4, 5, 8, 12, 16]))
    log("  SC  " + "  ".join(f"{100 * sc[:, k - 1].mean():5.1f}" for k in [1, 2, 3, 4, 5, 8, 12, 16]))
    log("  any " + "  ".join(f"{100 * pa[:, k - 1].mean():5.1f}" for k in [1, 2, 3, 4, 5, 8, 12, 16]))
    per["sc1"], per["sc3"], per["sc16"] = sc[:, 0], sc[:, 2], sc[:, S - 1]
    # paired differences
    diffs = {}
    for a, b in [("cot_A", "direct"), ("zs_cot", "direct"), ("cot_A", "cot_B"), ("cot_A", "cot_C"), ("cot_B", "cot_C"), ("zs_cot", "cot_A"),
                 ("sc16", "cot_A"), ("sc1", "cot_A"), ("sc3", "prompt_ens3"), ("prompt_ens3", "cot_A")]:
        m, se = mean_se(per[a] - per[b])
        diffs[f"{a}-{b}"] = {"diff": m, "se": se}
        log(f"paired {a} − {b}: {100 * m:+.1f} ± {100 * se:.1f} points")
    out["diffs"] = diffs
    # agreement as confidence: bin problems by the share of the 16 votes the winning answer got
    shares, right = [], []
    for i in range(n):
        vals = [a for a in R["sc"][i] if a is not None]
        if not vals:
            shares.append(0.0); right.append(0.0); continue
        cnt = {}
        for a in vals:
            cnt[a] = cnt.get(a, 0) + 1
        top = max(cnt.values())
        shares.append(top / S)
        right.append(sc[i, S - 1])
    shares, right = np.array(shares), np.array(right)
    bins = [(0, 0.375), (0.375, 0.625), (0.625, 0.875), (0.875, 1.01)]
    names = ["≤ 5 of 16", "6–9", "10–13", "14–16"]
    cal = []
    log("accuracy of the 16-sample vote, by the winning answer's share of the votes:")
    for (lo, hi), nm in zip(bins, names):
        m = (shares > lo - 1e-9) & (shares < hi) if lo > 0 else shares < hi
        if lo > 0:
            m = (shares >= lo) & (shares < hi)
        k = int(m.sum())
        acc = float(right[m].mean()) if k else float("nan")
        cal.append({"bin": nm, "count": k, "acc": acc})
        log(f"  winner has {nm:9s} votes: {k:3d} problems, vote correct {100 * acc:5.1f}%")
    out["agreement"] = cal
    # where voting cannot help: the right answer was sampled but lost
    lost = int(((pa[:, S - 1] > 0.5) & (sc[:, S - 1] < 0.5)).sum())
    never = int((pa[:, S - 1] < 0.5).sum())
    out["lost"], out["never"] = lost, never
    log(f"problems where some path was right but the vote was wrong: {lost}; no path right: {never}")
    # one worked example for the page: a problem where greedy CoT was wrong and the vote right
    ex = None
    for i in range(min(12, n)):
        if not correct(R["cot_A"][i], gold[i]) and sc[i, S - 1] > 0.99:
            cnt = {}
            for a in R["sc"][i]:
                k2 = "none" if a is None else (str(int(a)) if float(a).is_integer() else str(a))
                cnt[k2] = cnt.get(k2, 0) + 1
            ex = {"i": i, "question": R["questions"][i], "gold": gold[i], "greedy": R["cot_A"][i], "votes": cnt}
            break
    out["example"] = ex
    if ex:
        log(f"example problem {ex['i']}: gold {ex['gold']}, greedy CoT {ex['greedy']}, votes {ex['votes']}")
    out["texts"] = {"question0": R["questions"][0], "direct0": R["texts"]["direct"][0], "cot0": R["texts"]["cot_A"][0],
                    "zs0": R["texts"]["zs_cot"][0], "gold0": gold[0]}
    return out


def main():
    res = {}
    for key in MODELS:
        if (HERE / f"data/ch03b-gsm8k-{key}.json").exists():
            res[key] = analyse(key)
    head = (f"# ch03b GSM8K measurements, analysed {datetime.date.today()} (runs dated {DATE})\n"
            "# accuracy = exact match of the extracted number with the GSM8K answer; ± is one standard error over problems\n"
            "# sampled paths: temperature 0.7, top-k 20 (the model default, not overridden; see checks/ch03b_gsm8k.py), top-p 1.0, no repetition penalty")
    (HERE / f"data/ch03b-gsm8k-{DATE}.txt").write_text(head + "\n" + "\n".join(log_lines) + "\n")
    json.dump(res, open(HERE / "data/ch03b-gsm8k.json", "w"), indent=1)
    (HERE / "assets/ch03b-data.js").write_text(
        "/* Generated by checks/ch03b_analyse.py from the GSM8K runs of checks/ch03b_gsm8k.py. Do not edit. */\n"
        "window.CH03B = " + json.dumps(res, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    main()
