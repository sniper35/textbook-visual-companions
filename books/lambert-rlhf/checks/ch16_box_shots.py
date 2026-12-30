#!/usr/bin/env python3
"""Chapter 16, p. 195: the book's two worked examples both answer (A). Does that pull a model toward (A)?

Run on the box next to checks/ch16_box_mmlu.py (same 1,000 MMLU test questions, same seed, same scoring code):

    CUDA_VISIBLE_DEVICES=<gpu> ~/.local/bin/uv run --no-project --with numpy --with torch --with transformers \
        --with pyarrow python ch16_box_shots.py out.json

Log-likelihood of " (A)" .. " (D)" after four prompts that differ only in their examples:
  zero      no examples
  book      the book's two examples, as printed: right answers (A) and (A)
  rotated   the same two examples with their choices rotated so the right answers are (C) and (B)
  dev5      the 5 MMLU dev questions of the same subject (the standard 5-shot setup)
Reports accuracy and how often each letter is predicted, against how often it is right.
"""
import glob
import json
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "code")):
    sys.path.insert(0, p)
from ch16_examples import BOOK_SHOTS, continuation_logprobs, fewshot_prompt, pick  # noqa: E402

OUT = sys.argv[1]
T0 = time.time()
snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--cais--mmlu/snapshots/*/all"))[0]
test = pq.read_table(f"{snap}/test-00000-of-00001.parquet").to_pylist()
dev = pq.read_table(f"{snap}/dev-00000-of-00001.parquet").to_pylist()
shots_by = {}
for r in dev:
    shots_by.setdefault(r["subject"], []).append((r["question"], list(r["choices"]), int(r["answer"])))
Q = [test[i] for i in np.random.default_rng(0).permutation(len(test))[:1000]]     # the same 1,000 as ch16_box_mmlu.py
gold = np.array([int(q["answer"]) for q in Q])


def rotate(shot, k):
    q, ch, a = shot
    ch2 = ch[-k:] + ch[:-k]                       # move every choice k places down; the right one moves with it
    return q, ch2, (a + k) % len(ch)


rot = [rotate(BOOK_SHOTS[0], 2), rotate(BOOK_SHOTS[1], 1)]
assert [s[2] for s in rot] == [2, 1] and rot[0][1][2] == "5" and rot[1][1][1] == "Na"
res = {"n": len(Q), "gold_hist": np.bincount(gold, minlength=4).tolist(), "models": {}}
letters = [f" ({L})" for L in "ABCD"]
for name in ("Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B"):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()
    M = res["models"]["base" if name.endswith("Base") else "post"] = {}
    for key in ("zero", "book", "rotated", "dev5"):
        preds = []
        for q in Q:
            shots = {"zero": [], "book": BOOK_SHOTS, "rotated": rot, "dev5": shots_by[q["subject"]]}[key]
            lp = continuation_logprobs(model, tok, fewshot_prompt(shots, q["question"], list(q["choices"])), letters)
            preds.append(pick(lp, letters))
        preds = np.array(preds)
        M[key] = {"acc": float((preds == gold).mean()), "pred_hist": np.bincount(preds, minlength=4).tolist(),
                  "bits": "".join("1" if x else "0" for x in preds == gold)}
        print(f"[{time.time() - T0:6.1f}s] {name} {key}: acc {M[key]['acc']:.3f} predicted {M[key]['pred_hist']} gold {res['gold_hist']}", flush=True)
    del model
    torch.cuda.empty_cache()
with open(OUT, "w") as f:
    json.dump(res, f)
