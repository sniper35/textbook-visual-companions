#!/usr/bin/env python3
"""Chapter 16, Sections 16.2-16.4, measured on real completions: how noisy a benchmark score is, what picking the best
of many runs does to it, what the token budget and the scorer do to it, and what n-gram decontamination catches.

Data: the Hugging Face dataset RLHF-Book/gsm8k-qwen3-0.6B-rollouts (Qwen/Qwen3-0.6B in thinking mode, vLLM,
temperature 1.0, up to 16,384 new tokens, 100 completions per GSM8K prompt, each labelled 1 if its final answer matches
GSM8K). Test: 1,319 prompts; train: 7,473 prompts (only their text is used here, for decontamination).

    # on the box (CPU only), from a folder holding checks/ch16_rollouts.py, code/ch16_examples.py, code/ch07_examples.py:
    ~/.local/bin/uv run --no-project --with pyarrow --with numpy --with tokenizers python checks/ch16_rollouts.py out.json

Everything is seeded. "Seed j" below means completion j of every prompt: the dataset drew 100 independent samples per
prompt, so column j is exactly what a rerun of the whole benchmark with a new sampling seed would have produced.
"""
import glob
import json
import os
import re
import sys
import time

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from ch16_examples import build_index, contaminated, ngrams, paired_diff, rerun_sd, score_se  # noqa: E402
from ch07_examples import math_reward  # noqa: E402

SNAP = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--RLHF-Book--gsm8k-qwen3-0.6B-rollouts/snapshots/*/data"))[0]
TOK = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*/tokenizer.json"))[0]
OUT = sys.argv[1]
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)
res = {"source": "RLHF-Book/gsm8k-qwen3-0.6B-rollouts; Qwen3-0.6B, thinking mode, T = 1.0, 100 samples per prompt"}


def read(split, cols):
    return [r for f in sorted(glob.glob(f"{SNAP}/{split}-*.parquet")) for r in pq.read_table(f, columns=cols).to_pylist()]


test = read("test", ["prompt", "answer", "completions", "rewards"])
R = np.array([r["rewards"] for r in test], dtype=np.int8)          # (1319, 100): question x seed
N, S = R.shape
c = R.sum(1)                                                        # correct samples per question, 0..100
p = c / S
log(f"test: {N} prompts x {S} samples, accuracy {R.mean():.4f}")
res["n"], res["samples"], res["acc"] = N, S, float(R.mean())
res["c"] = c.tolist()                                               # the widgets rebuild everything from these counts

# ------------------------------------------------------------------ 1. how much one run's score moves between seeds
seed_scores = R.mean(0)                                             # (100,) the score of each one-sample run
p_unb = p * (1 - p) * S / (S - 1)                                   # unbiased estimate of p(1-p) from 100 samples
pred = np.sqrt(p_unb.sum()) / N
res["seeds"] = {"scores": seed_scores.round(5).tolist(), "sd": float(seed_scores.std(ddof=1)), "pred_sd": pred,
                "pred_sd_naive": rerun_sd(p), "min": float(seed_scores.min()), "max": float(seed_scores.max()),
                "always": int((c == S).sum()), "never": int((c == 0).sum()), "mixed": int(((c > 0) & (c < S)).sum()),
                "question_se": float(score_se(R[:, 0])[1])}
log("one-sample runs: sd over 100 seeds", round(100 * seed_scores.std(ddof=1), 3), "points; formula", round(100 * pred, 3))
# averaging k samples per question (avg@k), and smaller benchmarks
rng = np.random.default_rng(0)
avgk = {}
for k in (1, 2, 4, 8, 16):
    runs = [R[:, rng.permutation(S)[:k]].mean() for _ in range(2000)]
    avgk[k] = {"sd": float(np.std(runs, ddof=1)), "pred": float(pred / np.sqrt(k))}
res["avgk"] = avgk
sizes = {}
for n in (100, 200, 500, 1000, N):
    sub = rng.permutation(N)[:n]                                    # one fixed subset per size, as a smaller benchmark
    sc = R[sub].mean(0)
    sizes[n] = {"sd": float(sc.std(ddof=1)), "pred": float(np.sqrt(p_unb[sub].sum()) / n),
                "question_se": float(np.sqrt(p[sub].mean() * (1 - p[sub].mean()) / n))}
res["sizes"] = sizes
log("avg@k", {k: round(100 * v["sd"], 3) for k, v in avgk.items()}, "sizes", {k: round(100 * v["sd"], 3) for k, v in sizes.items()})

# ------------------------------------------------------------------ 2. pick the best of K equal runs on a public split
perm = np.random.default_rng(1).permutation(N)
pub, held = perm[: N // 2], perm[N // 2:]
pub_s, held_s = R[pub].mean(0), R[held].mean(0)                     # (100,) each seed on each half
curse = {}
for K in (1, 2, 5, 10, 20, 50, 100):
    gaps, picks, helds = [], [], []
    for _ in range(4000 if K < 100 else 1):
        cand = rng.permutation(S)[:K]
        best = cand[np.argmax(pub_s[cand])]
        picks.append(pub_s[best]); helds.append(held_s[best]); gaps.append(pub_s[best] - held_s[best])
    curse[K] = {"public": float(np.mean(picks)), "held": float(np.mean(helds)), "gap": float(np.mean(gaps)),
                "gap_se": float(np.std(gaps, ddof=1) / np.sqrt(len(gaps))) if len(gaps) > 1 else 0.0}
res["curse"] = {"n_public": len(pub), "n_held": len(held), "mean_public": float(pub_s.mean()), "mean_held": float(held_s.mean()),
                "by_K": curse, "public_by_seed": pub_s.round(5).tolist(), "held_by_seed": held_s.round(5).tolist()}
log("best of K on the public half, gap to held-out half:", {k: round(100 * v["gap"], 2) for k, v in curse.items()})

# ------------------------------------------------------------------ 3. paired against unpaired: the same model, two scorers
# Scorer A: the dataset's label (flexible extraction). Scorer B: only a final "#### n" counts (the GSM8K reference format).
golds = [t["answer"].split("####")[-1].strip() for t in test]
scorers = {"label": None, "last_number": "last_number", "hash": "hash", "boxed": "boxed", "answer_is": "answer_is"}
rates = {k: np.zeros((N, S), dtype=np.int8) for k in scorers}
for i, t in enumerate(test):
    for j, comp in enumerate(t["completions"]):
        rates["label"][i, j] = R[i, j]
        for k, rule in scorers.items():
            if rule:
                rates[k][i, j] = math_reward(comp, golds[i], rule)
res["scorers"] = {k: {"acc": float(v.mean()), "seed0": float(v[:, 0].mean()),
                      "agree_label": float((v == R).mean())} for k, v in rates.items()}
log("scorers:", {k: round(v["acc"], 4) for k, v in res["scorers"].items()})
d, d_se = paired_diff(rates["label"][:, 0], rates["hash"][:, 0])
un = np.hypot(score_se(rates["label"][:, 0])[1], score_se(rates["hash"][:, 0])[1])
res["paired_example"] = {"a": "label", "b": "hash", "diff": d, "paired_se": d_se, "unpaired_se": float(un)}

# ------------------------------------------------------------------ 4. the token budget
from tokenizers import Tokenizer  # noqa: E402
tk = Tokenizer.from_file(TOK)
flat = [comp for t in test for comp in t["completions"]]
lens = np.array([len(e.ids) for e in tk.encode_batch(flat)]).reshape(N, S)
budgets = [256, 512, 1024, 2048, 4096, 8192, 16384]
res["budget"] = {"budgets": budgets, "acc": [float(((lens <= b) & (R == 1)).mean()) for b in budgets],
                 "finished": [float((lens <= b).mean()) for b in budgets], "mean_tokens": float(lens.mean()),
                 "median_tokens": float(np.median(lens)), "mean_tokens_right": float(lens[R == 1].mean()),
                 "mean_tokens_wrong": float(lens[R == 0].mean())}
log("budget", dict(zip(budgets, [round(a, 4) for a in res["budget"]["acc"]])), "mean tokens", round(lens.mean()))

# ------------------------------------------------------------------ 5. decontamination: GSM8K train prompts against test
train = [r["prompt"] for r in read("train", ["prompt"])]
tests = [t["prompt"] for t in test]
deco = {"n_train": len(train), "n_test": N}
for n in (8, 13):
    idx = build_index(train, n)
    hits = contaminated(tests, idx, n)
    deco[f"{n}gram"] = {"flagged": len(hits), "examples": [{"test": tests[i], "train": train[j], "ngram": g} for i, j, g in hits[:6]]}
    log(f"{n}-gram: {len(hits)} of {N} test prompts share an n-gram with train")


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


L = 50
train_sub = set()
for s in train:
    s = norm(s)
    train_sub.update(s[k:k + L] for k in range(0, max(1, len(s) - L + 1)))
hit50 = [i for i, s in enumerate(tests) if any(norm(s)[k:k + L] in train_sub for k in range(0, max(1, len(norm(s)) - L + 1)))]
deco["char50"] = {"flagged": len(hit50), "examples": [tests[i] for i in hit50[:3]]}
log(f"50-char: {len(hit50)} flagged")


# Same words, new numbers (p. 202): would each detector still recognise a test prompt after its numbers change?
def perturb(s, r):
    return re.sub(r"\d+", lambda m: str(int(m.group()) + int(r.integers(1, 9))), s)


r2 = np.random.default_rng(2)
pert = [perturb(s, r2) for s in tests]
deco["perturbed"] = {}
for n in (8, 13):
    still = [i for i in range(N) if ngrams(tests[i], n) & ngrams(pert[i], n)]
    shared = [len(ngrams(tests[i], n) & ngrams(pert[i], n)) / max(1, len(ngrams(tests[i], n))) for i in range(N)]
    deco["perturbed"][f"{n}gram"] = {"still_flagged": len(still), "mean_shared_frac": float(np.mean(shared))}
still50 = sum(any(norm(pert[i])[k:k + L] in norm(tests[i]) for k in range(0, max(1, len(norm(pert[i])) - L + 1))) for i in range(N))
deco["perturbed"]["char50"] = {"still_flagged": int(still50)}
deco["perturbed"]["example"] = {"original": tests[0], "perturbed": pert[0]}
log("perturbed numbers, still flagged:", {k: v for k, v in deco["perturbed"].items() if k != "example"})
res["decontam"] = deco
res["seconds"] = time.time() - T0
with open(OUT, "w") as f:
    json.dump(res, f)
log("wrote", OUT)
