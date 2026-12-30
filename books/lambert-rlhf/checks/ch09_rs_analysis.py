#!/usr/bin/env python3
"""Chapter 9: analyse the box runs of checks/ch09_box_rs.py and build assets/ch09-data.js.

    python3 books/lambert-rlhf/checks/ch09_rs_analysis.py > books/lambert-rlhf/data/ch09-rs-2026-11-29.txt

Inputs (copied from the box into data/):
  data/ch09-box-rollouts-0.6b.json      Qwen3-0.6B, 500 GSM8K train prompts x 8, T = 0.8   (Experiments 1-3)
  data/ch09-box-rollouts-0.6b-t1.json   Qwen3-0.6B, 200 prompts x 8, T = 1.0               (Experiment 3)
  data/ch09-box-rollouts-1.7b.json      Qwen3-1.7B, 500 prompts x 8, T = 0.8               (Experiment 4)
  data/ch09-box-train.json              SFT + eval on 200 GSM8K test questions             (Experiment 2)
  data/ch09-selection.json              from checks/ch09_selection.py
Every rollout record holds the reward-model score r, whether its final answer matches the gold answer (ok),
its length in characters, and whether it used \\boxed{}. Correctness is the repository's own
extract_gsm8k_answer + answers_match, applied on the box.
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "data"


def load(name):
    p = DATA / name
    return json.loads(p.read_text()) if p.exists() else None


def rollout_stats(R, label):
    r = [np.array(x["r"]) for x in R["rows"]]
    ok = [np.array(x["ok"]) for x in R["rows"]]
    ln = [np.array(x["len"]) for x in R["rows"]]
    M, N = len(r), len(r[0])
    rr, oo, ll = np.array(r), np.array(ok), np.array(ln)                       # (M, N)
    top = rr.argmax(1)
    st = {"label": label, "policy": R["policy"], "M": M, "N": N, "T": R["temperature"], "seconds": R.get("seconds")}
    st["acc"] = float(oo.mean())
    st["top1"] = float(oo[np.arange(M), top].mean())
    st["pass8"] = float(oo.max(1).mean())
    st["decidable"] = float(((oo.max(1) == 1) & (oo.min(1) == 0)).mean())
    st["all_wrong"] = float((oo.max(1) == 0).mean())
    st["all_right"] = float((oo.min(1) == 1).mean())
    dec = (oo.max(1) == 1) & (oo.min(1) == 0)
    st["top1_on_decidable"] = float(oo[np.arange(M), top][dec].mean())
    st["random_on_decidable"] = float(oo[dec].mean())
    # within-prompt pairwise accuracy: a correct completion outscoring a wrong one of the same prompt
    wins = ties = pairs = 0
    for i in range(M):
        a, b = rr[i][oo[i] == 1], rr[i][oo[i] == 0]
        if len(a) and len(b):
            d = a[:, None] - b[None, :]
            wins += int((d > 0).sum()); ties += int((d == 0).sum()); pairs += d.size
    st["pair_acc"] = (wins + 0.5 * ties) / pairs if pairs else float("nan")
    st["pairs"] = pairs
    # standard error of top1 - acc, prompt by prompt
    diff = oo[np.arange(M), top] - oo.mean(1)
    st["top1_minus_random"] = float(diff.mean()); st["top1_minus_random_se"] = float(diff.std(ddof=1) / math.sqrt(M))
    # top-K overall with K = M
    flat = rr.reshape(-1)
    k = np.argsort(-flat, kind="stable")[:M]
    st["topk_acc"] = float(oo.reshape(-1)[k].mean())
    st["topk_prompts"] = int(len(set((k // N).tolist())))
    st["topk_max_per_prompt"] = int(np.bincount(k // N, minlength=M).max())
    st["topk_sweep"] = []
    for K in (M // 4, M // 2, M, 2 * M, 4 * M):
        kk = np.argsort(-flat, kind="stable")[:K]
        st["topk_sweep"].append({"K": int(K), "correct": float(oo.reshape(-1)[kk].mean()), "prompts": int(len(set((kk // N).tolist())))})
    # hard prompts: at most 2 of 8 correct but at least one
    hard = (oo.sum(1) >= 1) & (oo.sum(1) <= 2)
    st["hard_prompts"] = int(hard.sum())
    st["hard_top1"] = float(oo[np.arange(M), top][hard].mean()) if hard.any() else None
    st["hard_random"] = float(oo[hard].mean()) if hard.any() else None
    # length: does the reward model prefer long completions?
    st["len_mean"] = float(ll.mean()); st["len_top1"] = float(ll[np.arange(M), top].mean())
    st["len_top1_correct_only"] = None
    zs = []
    for i in range(M):
        if ll[i].std() > 0 and rr[i].std() > 0:
            zs.append(np.corrcoef(ll[i], rr[i])[0, 1])
    st["len_r_corr_within"] = float(np.mean(zs))
    st["boxed"] = float(np.array([x["boxed"] for x in R["rows"]]).mean())
    # reward histograms, correct against wrong
    lo, hi = math.floor(flat.min()), math.ceil(flat.max())
    w = (hi - lo) / 40
    st["hist"] = {"lo": lo, "w": w, "ok": np.histogram(flat[oo.reshape(-1) == 1], bins=40, range=(lo, hi))[0].tolist(),
                  "bad": np.histogram(flat[oo.reshape(-1) == 0], bins=40, range=(lo, hi))[0].tolist(),
                  "ticks": list(range(lo, hi + 1, max(1, (hi - lo) // 8)))}
    st["n_ok"], st["n_bad"] = int(oo.sum()), int(oo.size - oo.sum())
    st["r_mean_ok"], st["r_mean_bad"] = float(flat[oo.reshape(-1) == 1].mean()), float(flat[oo.reshape(-1) == 0].mean())
    # selection against N, averaged exactly over every subset of size n of the 8 samples
    curves = {"N": [1, 2, 4, 8], "top": [], "oracle": [], "random": []}
    for n in curves["N"]:
        t = o = 0.0; cnt = 0
        for sub in itertools.combinations(range(N), n):
            s = list(sub)
            sr, so = rr[:, s], oo[:, s]
            t += so[np.arange(M), sr.argmax(1)].mean(); o += so.max(1).mean(); cnt += 1
        curves["top"].append(t / cnt); curves["oracle"].append(o / cnt); curves["random"].append(float(oo.mean()))
    st["curves"] = curves
    # padding with score_batch_size 8, char lengths as the proxy for tokens
    L = ll.reshape(-1)

    def waste(order):
        tot = pad = 0
        for b in range(0, len(order), 8):
            seg = L[order[b:b + 8]]
            pad += int((seg.max() - seg).sum()); tot += int(seg.sum())
        return pad / (pad + tot)
    st["pad_unsorted"] = waste(np.arange(len(L))); st["pad_sorted"] = waste(np.argsort(L, kind="stable"))
    return st


def show(st):
    print(f"\n## {st['label']}: {st['policy']}, {st['M']} prompts x {st['N']}, T = {st['T']}, generate + score {st['seconds']} s")
    print(f"completions correct {st['acc']:.3f} ({st['n_ok']} of {st['n_ok'] + st['n_bad']}); \\boxed used {st['boxed']:.3f}")
    print(f"prompts: all 8 right {st['all_right']:.3f}, all 8 wrong {st['all_wrong']:.3f}, decidable (mixed) {st['decidable']:.3f}; pass@8 {st['pass8']:.3f}")
    print(f"top per prompt: kept completion correct {st['top1']:.3f} vs random {st['acc']:.3f}: +{st['top1_minus_random']:.3f} +- {st['top1_minus_random_se']:.3f}")
    print(f"  on decidable prompts only: top {st['top1_on_decidable']:.3f} vs random {st['random_on_decidable']:.3f}")
    print(f"  within-prompt pairwise accuracy of the reward model (correct over wrong): {st['pair_acc']:.3f} over {st['pairs']} pairs")
    print(f"  mean score correct {st['r_mean_ok']:.3f}, wrong {st['r_mean_bad']:.3f}")
    print(f"top-{st['M']} overall: correct {st['topk_acc']:.3f}, covers {st['topk_prompts']} prompts, at most {st['topk_max_per_prompt']} from one prompt")
    print("top-K overall sweep: " + "; ".join(f"K={d['K']}: {d['correct']:.3f} correct, {d['prompts']} prompts" for d in st["topk_sweep"]))
    if st["hard_top1"] is not None:
        print(f"hard prompts (1-2 of 8 correct): {st['hard_prompts']}; top pick correct {st['hard_top1']:.3f} vs random {st['hard_random']:.3f}")
    print(f"length: mean {st['len_mean']:.0f} chars, top pick {st['len_top1']:.0f}; within-prompt corr(length, score) {st['len_r_corr_within']:.3f}")
    c = st["curves"]
    print("against N (exact average over subsets): " + "; ".join(f"N={n}: top {t:.3f}, oracle {o:.3f}" for n, t, o in zip(c["N"], c["top"], c["oracle"])))
    print(f"padding share of scored characters, batches of 8: unsorted {st['pad_unsorted']:.3f}, sorted by length {st['pad_sorted']:.3f}")


def train_stats(T):
    print("\n## Experiment 2: SFT on the selected pairs, Qwen3-0.6B, exact match on 200 GSM8K test questions (greedy)")
    out = {}
    base = np.array(T["base"]["ok"])
    print(f"base model, no SFT: {base.mean():.3f} ({base.sum()}/200)")
    out["base"] = {"acc": float(base.mean())}
    for prec in ("bf16", "fp32"):
        for s in ("top_per_prompt", "random_per_prompt", "top_k_overall", "random_k_overall"):
            e = T.get(f"{s}_{prec}")
            if not e:
                continue
            ok = np.array(e["ok"]); d = ok - base
            row = {"acc": float(ok.mean()), "vs_base": float(d.mean()), "vs_base_se": float(d.std(ddof=1) / math.sqrt(len(d))),
                   "pairs": e["pairs"], "pairs_correct": e["pairs_correct"] / e["pairs"], "prompts": e["distinct_prompts"],
                   "changed": e["changed_fraction"], "mean_abs_change": e["mean_abs_change"], "mean_len": e["mean_len"], "sft_seconds": e.get("sft_seconds")}
            out[f"{s}_{prec}"] = row
            print(f"{prec} {s:18s}: {ok.mean():.3f}  vs base {d.mean():+.3f} +- {row['vs_base_se']:.3f}; training pairs {e['pairs']} "
                  f"({row['pairs_correct']:.3f} correct, {e['distinct_prompts']} prompts); weights changed {e['changed_fraction']:.4f}, "
                  f"mean |dw| {e['mean_abs_change']:.2e}")
        for a, b in (("top_per_prompt", "random_per_prompt"), ("top_k_overall", "random_k_overall")):
            if f"{a}_{prec}" in T and f"{b}_{prec}" in T:
                d = np.array(T[f"{a}_{prec}"]["ok"]) - np.array(T[f"{b}_{prec}"]["ok"])
                se = d.std(ddof=1) / math.sqrt(len(d))
                out[f"{a}_vs_{b}_{prec}"] = {"diff": float(d.mean()), "se": float(se), "disagree": int((d != 0).sum())}
                print(f"{prec} {a} - {b}: {d.mean():+.3f} +- {se:.3f} (paired; the runs disagree on {(d != 0).sum()} of 200 questions)")
    return out


if __name__ == "__main__":
    print("# checks/ch09_rs_analysis.py (numpy " + np.__version__ + ")")
    box = {}
    for key, name, label in (("r06", "ch09-box-rollouts-0.6b.json", "Qwen3-0.6B, T = 0.8"),
                             ("r06t1", "ch09-box-rollouts-0.6b-t1.json", "Qwen3-0.6B, T = 1.0"),
                             ("r17", "ch09-box-rollouts-1.7b.json", "Qwen3-1.7B, T = 0.8")):
        R = load(name)
        if R:
            st = rollout_stats(R, label)
            show(st)
            box[key] = st
    if "r06" in box:
        c = {"N": box["r06"]["curves"]["N"], "top_06": box["r06"]["curves"]["top"], "oracle_06": box["r06"]["curves"]["oracle"], "random_06": box["r06"]["curves"]["random"]}
        if "r06t1" in box:
            c["top_06_t1"], c["oracle_06_t1"] = box["r06t1"]["curves"]["top"], box["r06t1"]["curves"]["oracle"]
            c["random_06_t1"] = box["r06t1"]["curves"]["random"]
            R = load("ch09-box-rollouts-0.6b.json")
            M1 = box["r06t1"]["M"]
            assert all(len(x["r"]) == 8 for x in R["rows"])
            sub = dict(R, rows=R["rows"][:M1])           # the T = 1.0 run used the first 200 of the same 500 prompts
            st = rollout_stats(sub, f"Qwen3-0.6B, T = 0.8, the same first {M1} prompts")
            show(st)
            box["r06_200"] = {k: st[k] for k in ("acc", "top1", "pass8", "decidable", "pair_acc", "top1_minus_random", "top1_minus_random_se")}
            c["top_06_200"], c["oracle_06_200"], c["random_06_200"] = st["curves"]["top"], st["curves"]["oracle"], st["curves"]["random"]
            # paired comparison of the two temperatures on the same prompts (prompt-level)
            Rt = load("ch09-box-rollouts-0.6b-t1.json")
            def per_prompt(rows):
                ok = np.array([x["ok"] for x in rows]); r = np.array([x["r"] for x in rows])
                return ok[np.arange(len(rows)), r.argmax(1)], ok.max(1), ok.mean(1)
            a8, p8, m8 = per_prompt(sub["rows"]); a1, p1, m1 = per_prompt(Rt["rows"])
            for name, x, y in (("top-scored correct", a1, a8), ("pass@8", p1, p8), ("mean correct", m1, m8)):
                d = x - y
                print(f"T=1.0 minus T=0.8 on the same {M1} prompts, {name}: {d.mean():+.3f} +- {d.std(ddof=1) / math.sqrt(M1):.3f}")
        box["curves"] = c
    T = load("ch09-box-train.json")
    if T:
        box["train"] = train_stats(T)
    sel = load("ch09-selection.json") or {}
    text = json.dumps({"sel": sel, "box": box}, separators=(",", ":"))
    (HERE / "assets" / "ch09-data.js").write_text(
        "/* Generated by checks/ch09_rs_analysis.py from data/ch09-selection.json and data/ch09-box-*.json. Do not edit. */\nwindow.CH09 = " + text + ";\n", encoding="utf-8")
    print(f"\nwrote assets/ch09-data.js ({len(text)} bytes)")
