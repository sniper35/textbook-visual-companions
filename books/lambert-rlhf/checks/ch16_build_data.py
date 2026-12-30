#!/usr/bin/env python3
"""Chapter 16: collect the measured numbers into assets/ch16-data.js (window.CH16) and print the derived ones.

    python3 books/lambert-rlhf/checks/ch16_build_data.py > books/lambert-rlhf/data/ch16-build-2026-11-29.txt

Inputs, all in data/ (each written by the script named, its log beside it):
  ch16-examples.json     code/ch16_examples.py --json      Qwen3-0.6B-Base on the book's p. 195 question
  ch16-rollouts.json     checks/ch16_rollouts.py           GSM8K rollouts: noise, best-of-K, scorers, budgets, n-grams
  ch16-mmlu.json         checks/ch16_box_mmlu.py           MMLU, 1,000 questions, every method, per-question bits
  ch16-mmlu-first.json   checks/ch16_box_mmlu.py --first-only   the first 8 of those questions with their answers
  ch16-shots.json        checks/ch16_box_shots.py          letter bias of the few-shot examples
Derived here: standard errors, paired differences between methods and models (question by question), seed spreads.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "code"))
from ch16_examples import paired_diff, score_se  # noqa: E402

D = HERE / "data"
load = lambda name: json.loads((D / name).read_text()) if (D / name).exists() else None
out = {"ex": load("ch16-examples.json"), "first": load("ch16-mmlu-first.json")}

ro = load("ch16-rollouts.json")
deco = ro["decontam"]
out["ro"] = {k: ro[k] for k in ("n", "samples", "acc", "c", "seeds", "avgk", "sizes", "scorers", "budget", "curse")}
out["ro"]["decontam"] = {"n_train": deco["n_train"], "n_test": deco["n_test"],
                         "flag8": deco["8gram"]["flagged"], "flag13": deco["13gram"]["flagged"], "flag50": deco["char50"]["flagged"],
                         "ex8": deco["8gram"]["examples"][:3], "ex13": deco["13gram"]["examples"][:3],
                         "perturbed": deco["perturbed"]}
s = ro["seeds"]
print(f"GSM8K reruns: sd {100 * s['sd']:.3f} points (formula {100 * s['pred_sd']:.3f}); range {100 * s['min']:.1f}-{100 * s['max']:.1f}%")
p = np.array(ro["c"]) / ro["samples"]
var_p = p.var(ddof=1) - (p * (1 - p)).mean() / (ro["samples"] - 1)     # spread of the true p_i: remove the noise of 100 samples
between = math.sqrt(var_p / len(p))
total = math.sqrt(p.mean() * (1 - p.mean()) / len(p))
out["ro"]["between_se"], out["ro"]["total_se"] = between, total
print(f"  standard error over questions of one run {100 * total:.3f} points = sqrt(rerun {100 * s['pred_sd']:.3f}^2 + "
      f"question choice {100 * between:.3f}^2) -> {100 * math.hypot(s['pred_sd'], between):.3f}")
for K, v in ro["curse"]["by_K"].items():
    print(f"  best of {K:>3}: public {100 * v['public']:.2f}%  held-out {100 * v['held']:.2f}%  gap {100 * v['gap']:.2f} ± {100 * v['gap_se']:.2f}")

M = load("ch16-mmlu.json")
bits = lambda b: np.array([c == "1" for c in b], dtype=float)
if M:
    mm = {"n": M["n"], "n_gen": M["n_gen"], "gold_counts": M["gold_counts"], "models": {}}
    for tag, m in M["models"].items():
        acc = {}
        for k, b in m["bits"].items():
            a, se = score_se(bits(b))
            acc[k] = [a, se]
            print(f"MMLU {tag:4} {k:16} {100 * a:5.1f}% ± {100 * se:.1f}  (n = {len(b)})")
        e = {"acc": acc, "examples": m["examples"], "gen_5_no_letter": m.get("gen_5_no_letter"), "gen_0_no_letter": m.get("gen_0_no_letter"),
             "cot_tokens": m.get("cot_tokens"), "cot_phrase_found": m.get("cot_phrase_found")}
        if m.get("cot_seeds"):
            accs = [x["acc"] for x in m["cot_seeds"]]
            e["seeds"] = {"acc": accs, "sd": float(np.std(accs, ddof=1))}
            print(f"MMLU {tag} CoT at T = 0.7, three seeds: {[round(100 * a, 1) for a in accs]}, sd {100 * e['seeds']['sd']:.2f} points")
        mm["models"][tag] = e
    # paired comparisons, question by question
    pairs = {}
    def pair(name, a, b):
        A, B = bits(a), bits(b)
        d, dse = paired_diff(A, B)
        un = math.hypot(score_se(A)[1], score_se(B)[1])
        cats = "".join(str(int(x) * 2 + int(y)) for x, y in zip(A, B))      # 3 both right, 2 only A, 1 only B, 0 neither
        pairs[name] = {"diff": d, "paired_se": dse, "unpaired_se": un, "a": float(A.mean()), "b": float(B.mean()),
                       "both": cats.count("3"), "only_a": cats.count("2"), "only_b": cats.count("1"), "neither": cats.count("0"), "cats": cats}
        print(f"paired {name:28} A − B = {100 * d:+.1f} ± {100 * dse:.2f} paired, ± {100 * un:.2f} unpaired; "
              f"only A {cats.count('2')}, only B {cats.count('1')}")
    B_, P_ = M["models"]["base"]["bits"], M["models"]["post"]["bits"]
    pair("base_vs_post_ll5", B_["ll_letter_5"], P_["ll_letter_5"])
    pair("base_ll5_vs_text_norm", B_["ll_letter_5"], B_["ll_text_5_norm"])
    pair("post_cot_any_vs_phrase", P_["cot_any"], P_["cot_phrase"])
    pair("base_cot_any_vs_phrase", B_["cot_any"], B_["cot_phrase"])
    mm["pairs"] = pairs
    out["mmlu"] = mm

S = load("ch16-shots.json")
if S:
    out["shots"] = {"n": S["n"], "gold_hist": S["gold_hist"],
                    "models": {t: {k: {"acc": v["acc"], "pred_hist": v["pred_hist"]} for k, v in m.items()} for t, m in S["models"].items()}}
    for t, m in S["models"].items():
        for k, v in m.items():
            print(f"shots {t:4} {k:8} acc {100 * v['acc']:.1f}%  predicted A..D {v['pred_hist']}  (right answers {S['gold_hist']})")
        d, dse = paired_diff(bits(m["rotated"]["bits"]), bits(m["book"]["bits"]))
        print(f"  {t}: rotated − book examples, accuracy {100 * d:+.1f} ± {100 * dse:.1f} points (paired)")
        out["shots"]["models"][t]["rot_minus_book"] = [d, dse]

text = json.dumps(out, separators=(",", ":"))
(HERE / "assets" / "ch16-data.js").write_text(
    "/* Generated by checks/ch16_build_data.py from data/ch16-*.json. Do not edit. */\nwindow.CH16 = " + text + ";\n", encoding="utf-8")
print(f"wrote assets/ch16-data.js ({len(text)} bytes)")
