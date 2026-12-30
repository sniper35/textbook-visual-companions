#!/usr/bin/env python3
"""Chapter 7: every number the page measures on real rollouts.

Data: the Hugging Face dataset RLHF-Book/gsm8k-qwen3-0.6B-rollouts (README: Qwen/Qwen3-0.6B in thinking mode,
vLLM, temperature 1.0, up to 16,384 new tokens, 100 completions per GSM8K prompt, each labelled 1 if its final
numeric answer matches GSM8K). Train: 7,473 prompts; test: 1,319 prompts.

    # on the box (no GPU needed), from a folder holding this file and code/ch07_examples.py:
    ~/.local/bin/uv run --no-project --with pyarrow --with numpy --with tokenizers python ch07_rollouts.py out.json

What it measures
  1. The verifier: how often each extraction rule of code/ch07_examples.py agrees with the dataset's labels.
  2. Offline difficulty filtering (p. 110): the distribution of pass rates over the 7,473 train prompts, what the
     book's 16-sample estimate keeps, and how many GRPO groups would carry no signal without filtering.
  3. Parallel test-time scaling (p. 111): majority vote over N rollouts against pass@N and one sample.
  4. Length (p. 106): completion length in tokens against correctness.
Everything is seeded.
"""
import glob
import json
import math
import os
import sys
import time
from collections import Counter

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from ch07_examples import extract_answer, majority_vote, math_reward, p_no_signal, pass_at_k, to_number  # noqa: E402

SNAP = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--RLHF-Book--gsm8k-qwen3-0.6B-rollouts/snapshots/*/data"))[0]
TOK = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*/tokenizer.json"))
OUT = sys.argv[1] if len(sys.argv) > 1 else "ch07-rollouts.json"
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def read(split, cols):
    files = sorted(glob.glob(f"{SNAP}/{split}-*.parquet"))
    return [r for f in files for r in pq.read_table(f, columns=cols).to_pylist()]


res = {"source": "RLHF-Book/gsm8k-qwen3-0.6B-rollouts (Hugging Face); Qwen3-0.6B, thinking mode, T = 1.0, 100 samples per prompt"}

# ------------------------------------------------------------------ 2. train pass rates and filtering
train = read("train", ["rewards"])
c_train = np.array([sum(r["rewards"]) for r in train])
n = 100
p_train = c_train / n
log("train prompts", len(train), "rollouts", n * len(train), "correct", int(c_train.sum()))
rng = np.random.default_rng(7)
sub16 = np.array([rng.choice(np.array(r["rewards"]), 16, replace=False).sum() for r in train])
band100 = (p_train >= 0.2) & (p_train <= 0.8)
band16 = (sub16 / 16 >= 0.2) & (sub16 / 16 <= 0.8)
groups = {}
for G in (4, 8, 16, 32):
    g = np.array([rng.choice(np.array(r["rewards"]), G, replace=False) for r in train])
    measured = float(np.mean((g.sum(1) == 0) | (g.sum(1) == G)))
    predicted = float(np.mean(p_no_signal(p_train, G)))           # with replacement; close for G << 100
    groups[G] = {"no_signal_measured": measured, "no_signal_formula": predicted}
    log(f"G={G}: groups with no signal {measured:.4f} (formula on the 100-sample rates {predicted:.4f})")
res["train"] = {
    "prompts": len(train), "rollouts": int(n * len(train)), "correct": int(c_train.sum()),
    "hist_c": np.bincount(c_train, minlength=101).tolist(),          # prompts with c of 100 correct, c = 0..100
    "frac_zero": float(np.mean(c_train == 0)), "frac_all": float(np.mean(c_train == 100)),
    "frac_band100": float(band100.mean()), "frac_band16": float(band16.mean()),
    "band16_and_band100": float((band16 & band100).mean()), "band16_not_band100": float((band16 & ~band100).mean()),
    "band100_not_band16": float((band100 & ~band16).mean()),
    "frac_ge90": float(np.mean(p_train >= 0.9)),
    "mean_pass": float(p_train.mean()), "groups": groups,
    # the signal-weighted view: E[p(1-p)] is proportional to the expected squared policy gradient of a binary reward
    "mean_var_all": float(np.mean(p_train * (1 - p_train))), "mean_var_band": float(np.mean((p_train * (1 - p_train))[band16])),
}
log("train: zero", res["train"]["frac_zero"], "all", res["train"]["frac_all"], "band100", res["train"]["frac_band100"], "band16", res["train"]["frac_band16"])
del train

# ------------------------------------------------------------------ 1. the verifier on the test split
test = read("test", ["prompt", "answer", "completions", "rewards"])
log("test prompts", len(test))
RULES = ["hash", "boxed", "answer_is", "last_number", "flexible"]
agree = {r: [0, 0, 0, 0] for r in RULES}     # [both 1, both 0, mine 1 label 0, mine 0 label 1]
fmt = Counter()
answers, labels, golds = [], [], []
lengths_chars = []
mismatch = []
for row in test:
    gold = row["answer"].split("####")[-1].strip()
    golds.append(gold)
    ans_row = []
    for comp, lab in zip(row["completions"], row["rewards"]):
        tail = comp.split("</think>")[-1] if "</think>" in comp else None
        fmt["finished thinking" if tail is not None else "no </think> (truncated)"] += 1
        if tail is not None:
            fmt["has ####" if "####" in tail else "no ####"] += 1
            fmt["has \\boxed" if "\\boxed{" in tail else "no \\boxed"] += 1
            fmt["has <<n>>" if "<<" in tail else "no <<n>>"] += 1
        for r in RULES:
            mine = math_reward(comp, gold, r)
            k = 0 if (mine and lab) else 1 if (not mine and not lab) else 2 if mine else 3
            agree[r][k] += 1
        if lab and not math_reward(comp, gold) and len(mismatch) < 12:
            mismatch.append({"gold": gold, "tail": comp.split("</think>")[-1][-160:], "got": extract_answer(comp)})
        a = to_number(extract_answer(comp, "flexible"))
        ans_row.append(None if a is None else round(a, 6))
        lengths_chars.append(len(comp))
    answers.append(ans_row)
    labels.append(list(row["rewards"]))
golds_num = [round(to_number(g), 6) for g in golds]
labels = np.array(labels)
total = labels.size
res["verifier"] = {r: {"agree": (v[0] + v[1]) / total, "mine1_label0": v[2], "mine0_label1": v[3], "reward_rate": (v[0] + v[2]) / total} for r, v in agree.items()}
res["verifier_label_rate"] = float(labels.mean())
res["formats"] = dict(fmt)
for r in RULES:
    log(f"rule {r:12} agrees {res['verifier'][r]['agree']:.4f}  reward rate {res['verifier'][r]['reward_rate']:.4f}  (+{agree[r][2]} / -{agree[r][3]})")
log("formats", dict(fmt))
res["mismatch_examples"] = mismatch
for m in mismatch:
    log("label 1, flexible 0:", repr(m["got"]), "gold", m["gold"], "|", repr(m["tail"][-90:]))

# ------------------------------------------------------------------ 3. majority vote, pass@N
Ns = [1, 2, 4, 8, 16, 32, 64]
R = 64
rng = np.random.default_rng(11)
maj = {N: np.zeros(len(test)) for N in Ns}
for i, (ans, gold) in enumerate(zip(answers, golds_num)):
    arr = np.array([np.nan if a is None else a for a in ans])
    for N in Ns:
        hits = 0
        for _ in range(R):
            pick = rng.choice(100, N, replace=False)
            v = majority_vote([None if math.isnan(x) else x for x in arr[pick]], rng)
            hits += v is not None and abs(v - gold) < 1e-6
        maj[N][i] = hits / R
c_test = labels.sum(1)
passk = {N: np.array([pass_at_k(100, int(c), N) for c in c_test]) for N in Ns}
se = lambda x: float(np.std(x, ddof=1) / math.sqrt(len(x)))
res["scaling"] = {"N": Ns, "subsets_per_problem": R,
                  "maj": [float(maj[N].mean()) for N in Ns], "maj_se": [se(maj[N]) for N in Ns],
                  "pass": [float(passk[N].mean()) for N in Ns], "pass_se": [se(passk[N]) for N in Ns],
                  "mean1": float(labels.mean()), "maj100": None}
full = [majority_vote([a for a in ans]) for ans in answers]
res["scaling"]["maj100"] = float(np.mean([v is not None and abs(v - g) < 1e-6 for v, g in zip(full, golds_num)]))
# paired: majority@16 minus one sample, per problem
d = maj[16] - labels.mean(1)
res["scaling"]["gain16"] = float(d.mean()); res["scaling"]["gain16_se"] = se(d)
for N in Ns:
    log(f"N={N:3}: majority {maj[N].mean():.4f}  pass@N {passk[N].mean():.4f}")
log("majority over all 100:", res["scaling"]["maj100"])
# problems where the majority is confidently wrong: the most common answer is wrong in all 100
wrong_major = [i for i, (v, g) in enumerate(zip(full, golds_num)) if v is not None and abs(v - g) > 1e-6]
res["scaling"]["maj100_wrong_but_some_right"] = int(sum(c_test[i] > 0 for i in wrong_major))
res["scaling"]["never_right"] = int(np.sum(c_test == 0))

# Two worked examples for the voting scene: the first 16 rollouts of a problem, searched in order.
# Items excluded after reading them: 255 says "ten stalls" and then "twenty stalls", so its reference answer is
# one reading of an inconsistent question (reported on the page, not used as the clean example).
EXCLUDE = {255}


def example(cond, many=False):
    found = []
    for i, (ans, gold) in enumerate(zip(answers, golds_num)):
        if i in EXCLUDE:
            continue
        a16 = ans[:16]
        votes = Counter(a for a in a16 if a is not None)
        if not votes:
            continue
        top, ntop = votes.most_common(1)[0]
        second = votes.most_common(2)[1][1] if len(votes) > 1 else 0
        right = sum(a is not None and abs(a - gold) < 1e-6 for a in a16)
        if cond(top, ntop, second, right, gold, votes) and len(test[i]["prompt"]) < 260:
            found.append({"i": i, "prompt": test[i]["prompt"], "gold": gold, "answers": a16, "right16": right,
                          "rate100": int(c_test[i]), "distinct": len(votes), "top": top})
            if not many:
                return found[0]
            if len(found) == 6:
                return found
    return found if many else None
res["vote_examples"] = {
    "rescued": example(lambda top, nt, s, right, g, v: abs(top - g) < 1e-6 and 6 <= right <= 8 and nt > s + 1 and 3 <= len(v) <= 5),
    "fooled": example(lambda top, nt, s, right, g, v: abs(top - g) > 1e-6 and 3 <= right <= 6 and nt > right and len(v) <= 5),
}
res["vote_candidates"] = {"fooled": example(lambda top, nt, s, right, g, v: abs(top - g) > 1e-6 and 3 <= right <= 6 and nt > right and len(v) <= 5, many=True)}
for c in res["vote_candidates"]["fooled"]:
    log("fooled candidate", c["i"], "gold", c["gold"], "top", c["top"], "right16", c["right16"], "|", c["prompt"][:200])
res["ambiguous_item"] = {"i": 255, "prompt": test[255]["prompt"], "gold": golds_num[255], "answers": answers[255][:16], "rate100": int(c_test[255])}
log("vote examples", {k: (v and (v["i"], v["right16"], v["gold"])) for k, v in res["vote_examples"].items()})

# Short real endings for the extractor figure: one per format, first found in order.
endings = {}
want = {
    "hash": lambda t: "####" in t and "\\boxed" not in t,
    "boxed": lambda t: "\\boxed{" in t,
    "angle": lambda t: "<<" in t and "####" not in t and "\\boxed" not in t,
    "prose": lambda t: "####" not in t and "<<" not in t and "\\boxed" not in t,
}
for i, row in enumerate(test):
    for j, comp in enumerate(row["completions"][:20]):
        if "</think>" not in comp:
            if "truncated" not in endings and len(comp) > 2000:
                endings["truncated"] = {"tail": comp[-220:], "gold": golds[i], "label": int(row["rewards"][j]), "chars": len(comp)}
            continue
        tail = comp.split("</think>")[-1].strip()
        if len(tail) > 240:
            continue
        for k, f in want.items():
            if k not in endings and f(tail):
                endings[k] = {"tail": tail, "gold": golds[i], "label": int(row["rewards"][j]), "chars": len(comp)}
    if len(endings) == 5:
        break
res["endings"] = endings
log("endings found:", list(endings))

# ------------------------------------------------------------------ 4. length
if TOK:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK[0])
    flat = [c for row in test for c in row["completions"]]
    lens = np.array([len(e.ids) for e in tok.encode_batch(flat)])
    unit = "tokens"
else:
    lens = np.array(lengths_chars)
    unit = "characters"
lab = labels.reshape(-1)
edges = [0, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 10 ** 9]
buckets = []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (lens >= lo) & (lens < hi)
    if m.sum():
        buckets.append({"lo": lo, "hi": hi, "n": int(m.sum()), "acc": float(lab[m].mean())})
per_prob_len = lens.reshape(len(test), 100).mean(1)
p_test = c_test / 100
res["length"] = {
    "unit": unit, "buckets": buckets, "median": float(np.median(lens)), "mean": float(lens.mean()),
    "median_correct": float(np.median(lens[lab == 1])), "median_wrong": float(np.median(lens[lab == 0])),
    "frac_cap": float(np.mean(lens >= 16384)), "acc_cap": float(lab[lens >= 16384].mean()) if np.any(lens >= 16384) else None,
    # across problems: is a harder problem (lower pass rate) answered at greater length?
    "corr_problem": float(np.corrcoef(per_prob_len, p_test)[0, 1]),
    "by_difficulty": [{"lo": lo, "hi": hi, "n": int(((p_test >= lo) & (p_test < hi)).sum()),
                       "len": float(np.median(per_prob_len[(p_test >= lo) & (p_test < hi)]))}
                      for lo, hi in [(0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.01)] if ((p_test >= lo) & (p_test < hi)).sum()],
    # within a problem: among its own 100 rollouts, are the longer ones more often wrong? (problems with mixed results)
}
within = []
L2 = lens.reshape(len(test), 100)
for i in range(len(test)):
    if 0 < c_test[i] < 100:
        within.append(np.median(L2[i][labels[i] == 1]) < np.median(L2[i][labels[i] == 0]))
res["length"]["within_shorter_correct"] = float(np.mean(within)); res["length"]["within_n"] = len(within)
# Within-problem AUC: chance that a random correct rollout is shorter than a random wrong one of the same problem.
auc = []
for i in range(len(test)):
    if 0 < c_test[i] < 100:
        a, b = L2[i][labels[i] == 1], L2[i][labels[i] == 0]
        auc.append(float(np.mean((a[:, None] < b[None, :]) + 0.5 * (a[:, None] == b[None, :]))))
res["length"]["within_auc"] = float(np.mean(auc)); res["length"]["within_auc_se"] = se(np.array(auc))
# Selecting by length: the shortest of N rollouts, against one at random and the majority.
rng = np.random.default_rng(13)
short = {N: [] for N in Ns}
for i in range(len(test)):
    for N in Ns:
        hits = 0
        for _ in range(16):
            pick = rng.choice(100, N, replace=False)
            hits += labels[i][pick[np.argmin(L2[i][pick])]]
        short[N].append(hits / 16)
res["scaling"]["shortest"] = [float(np.mean(short[N])) for N in Ns]
res["scaling"]["shortest_se"] = [se(np.array(short[N])) for N in Ns]
log("within-problem AUC (correct shorter than wrong)", round(res["length"]["within_auc"], 4), "±", round(res["length"]["within_auc_se"], 4))
log("shortest-of-N", [round(v, 4) for v in res["scaling"]["shortest"]])
res["test"] = {"prompts": len(test), "rollouts": int(total), "correct": int(labels.sum()),
               "hist_c": np.bincount(c_test, minlength=101).tolist()}
log("length", unit, "median", res["length"]["median"], "correct", res["length"]["median_correct"], "wrong", res["length"]["median_wrong"],
    "corr(problem length, pass rate)", round(res["length"]["corr_problem"], 3), "within", res["length"]["within_shorter_correct"])
for b in buckets:
    log(f"  {b['lo']:>6}-{b['hi']:<10} n={b['n']:6}  acc={b['acc']:.3f}")
json.dump(res, open(OUT, "w"), indent=1, default=float)
log("wrote", OUT)
