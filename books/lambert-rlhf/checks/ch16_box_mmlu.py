#!/usr/bin/env python3
"""Chapter 16, Section 16.1: one benchmark, two small models, every way of asking and scoring the book describes.

Run on the box (one RTX 5080, bfloat16), from a folder holding this file and code/ch16_examples.py:

    CUDA_VISIBLE_DEVICES=<gpu> ~/.local/bin/uv run --no-project --with numpy --with torch --with transformers \
        --with pyarrow python ch16_box_mmlu.py out.json [--quick]

Data: MMLU (cais/mmlu, "all" config) test split, 1,000 questions drawn at random with seed 0; the 5 dev questions of
the same subject are the few-shot examples, as in the original MMLU 5-shot setup.
Models: Qwen/Qwen3-0.6B-Base (pretrained only) and Qwen/Qwen3-0.6B (post-trained; non-thinking mode for chat).

Methods, all on the same questions (per-question results are saved, so every comparison can be paired):
  ll_letter_0 / ll_letter_5   log-likelihood of " (A)" .. " (D)" after the book's prompt (p. 195), 0 or 5 shots
  ll_text_5 / ll_text_5_norm  log-likelihood of each answer's words (sum; and per byte, lm-eval's acc_norm), 5 shots
  gen_5_prefix / gen_5_any    greedy generation after the 5-shot prompt, scored by "reply starts with (X)" or
                              "any (X) in the reply"
  gen_0_prefix / gen_0_any    the same with no examples
  cot_phrase / cot_any        the Tulu 3 chain-of-thought prompt (p. 197); greedy; scored by the exact phrase
                              "Therefore, the answer is (X)" or by the last (X) anywhere. Chat template for the
                              post-trained model, plain text for the base model. First 500 questions only.
  cot_seeds                   the post-trained model, CoT prompt, temperature 0.7, top-p 0.95, three seeds (500 q.)

    ... python ch16_box_mmlu.py first.json --first-only     # just the first 8 questions and their answers, for the scenes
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
from ch16_examples import LETTERS, continuation_logprobs, extract_choice, fewshot_prompt, pick  # noqa: E402

QUICK = "--quick" in sys.argv
OUT = [a for a in sys.argv[1:] if not a.startswith("--")][0]
N, NGEN = (40, 16) if QUICK else (1000, 500)
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)

COT = ('Answer the following multiple-choice question by giving the correct answer letter in parentheses.\n'
       'Provide CONCISE reasoning for the answer, and make sure to finish the response with "Therefore, the answer is '
       '(ANSWER_LETTER)" where (ANSWER_LETTER) is one of (A), (B), (C), (D), (E), etc.\n\n'
       'Question: {question}\n{choices}\n\n'
       'Answer the above question and REMEMBER to finish your response with the exact phrase "Therefore, the answer is '
       '(ANSWER_LETTER)" where (ANSWER_LETTER) is one of (A), (B), (C), (D), (E), etc.')

snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--cais--mmlu/snapshots/*/all"))[0]
test = pq.read_table(f"{snap}/test-00000-of-00001.parquet").to_pylist()
dev = pq.read_table(f"{snap}/dev-00000-of-00001.parquet").to_pylist()
shots_by = {}
for r in dev:
    shots_by.setdefault(r["subject"], []).append((r["question"], list(r["choices"]), int(r["answer"])))
rng = np.random.default_rng(0)
order = rng.permutation(len(test))[:N]
Q = [test[i] for i in order]
gold = [int(q["answer"]) for q in Q]
res = {"n": N, "n_gen": NGEN, "subjects": len({q["subject"] for q in Q}), "test_size": len(test),
       "gold_counts": [gold.count(k) for k in range(4)], "models": {}}
log(f"{N} questions from {res['subjects']} subjects; gold letters {res['gold_counts']}")
if "--first-only" in sys.argv:          # the first questions, for the page's scenes (no model needed)
    with open(OUT, "w") as f:
        json.dump([{"subject": q["subject"], "question": q["question"], "choices": list(q["choices"]), "gold": LETTERS[g]}
                   for q, g in zip(Q[:8], gold[:8])], f, indent=1)
    sys.exit(0)


def save():
    with open(OUT, "w") as f:
        json.dump(res, f)


def bits(xs):
    return "".join("1" if x else "0" for x in xs)


@torch.no_grad()
def generate(model, tok, prompts, max_new, chat=False, temperature=0.0, seed=0, bs=24):
    tok.padding_side = "left"
    outs = []
    for i in range(0, len(prompts), bs):
        batch = prompts[i:i + bs]
        if chat:
            batch = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False) for p in batch]
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        kw = dict(do_sample=True, temperature=temperature, top_p=0.95, top_k=0) if temperature > 0 else dict(do_sample=False)
        if temperature > 0:
            torch.manual_seed(seed * 100003 + i)
        g = model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.pad_token_id, **kw)
        new = g[:, enc.input_ids.shape[1]:]
        for row in new:
            n = int((row != tok.pad_token_id).sum())
            outs.append((tok.decode(row, skip_special_tokens=True), n))
    return outs


for name in ("Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B"):
    tag = "base" if name.endswith("Base") else "post"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()
    M = res["models"][tag] = {"name": name, "acc": {}, "bits": {}, "examples": {}}
    letters = [f" ({L})" for L in LETTERS[:4]]

    # ---- log-likelihood scoring
    right = {k: [] for k in ("ll_letter_0", "ll_letter_5", "ll_text_5", "ll_text_5_norm")}
    for i, q in enumerate(Q):
        ch, shots = list(q["choices"]), shots_by[q["subject"]]
        lp0 = continuation_logprobs(model, tok, fewshot_prompt([], q["question"], ch), letters)
        lp5 = continuation_logprobs(model, tok, fewshot_prompt(shots, q["question"], ch), letters)
        texts = [" " + c for c in ch]
        lpt = continuation_logprobs(model, tok, fewshot_prompt(shots, q["question"], ch, answer="text"), texts)
        right["ll_letter_0"].append(pick(lp0, letters) == gold[i])
        right["ll_letter_5"].append(pick(lp5, letters) == gold[i])
        right["ll_text_5"].append(pick(lpt, texts) == gold[i])
        right["ll_text_5_norm"].append(pick(lpt, texts, normalize=True) == gold[i])
        if i % 200 == 0:
            log(tag, "ll", i)
    for k, v in right.items():
        M["acc"][k], M["bits"][k] = float(np.mean(v)), bits(v)
    log(tag, {k: round(v, 4) for k, v in M["acc"].items()})
    save()

    # ---- greedy generation in the few-shot format, and with no examples
    for k, shots_on in (("gen_5", True), ("gen_0", False)):
        prompts = [fewshot_prompt(shots_by[q["subject"]] if shots_on else [], q["question"], list(q["choices"])) for q in Q]
        outs = generate(model, tok, prompts, max_new=12, bs=8)
        for rule in ("prefix", "any"):
            v = [extract_choice(o, rule) == LETTERS[gold[i]] for i, (o, _) in enumerate(outs)]
            M["acc"][f"{k}_{rule}"], M["bits"][f"{k}_{rule}"] = float(np.mean(v)), bits(v)
        M["examples"][k] = [o for o, _ in outs[:6]]
        M[f"{k}_no_letter"] = float(np.mean([extract_choice(o, "any") is None for o, _ in outs]))
        log(tag, k, M["acc"][f"{k}_prefix"], M["acc"][f"{k}_any"])
        save()

    # ---- the Tulu 3 chain-of-thought prompt, greedy
    def cot_prompts():
        return [COT.format(question=q["question"], choices="\n".join(f"({LETTERS[j]}) {c}" for j, c in enumerate(q["choices"])))
                for q in Q[:NGEN]]
    chat = tag == "post"
    prompts = cot_prompts() if chat else [p + "\n\n" for p in cot_prompts()]
    outs = generate(model, tok, prompts, max_new=1024, chat=chat, bs=16)
    for rule in ("phrase", "any"):
        v = [extract_choice(o, rule) == LETTERS[gold[i]] for i, (o, _) in enumerate(outs)]
        M["acc"][f"cot_{rule}"], M["bits"][f"cot_{rule}"] = float(np.mean(v)), bits(v)
    lens = [n for _, n in outs]
    M["cot_tokens"] = {"mean": float(np.mean(lens)), "median": float(np.median(lens)), "max_hit": int(sum(n >= 1024 for n in lens))}
    M["cot_phrase_found"] = float(np.mean([extract_choice(o, "phrase") is not None for o, _ in outs]))
    M["examples"]["cot"] = [o[-400:] for o, _ in outs[:4]]
    log(tag, "cot", M["acc"]["cot_phrase"], M["acc"]["cot_any"], M["cot_tokens"])
    save()

    # ---- sampled reruns (post-trained model only)
    if chat:
        M["cot_seeds"] = []
        for seed in range(3):
            outs = generate(model, tok, cot_prompts(), max_new=1024, chat=True, temperature=0.7, seed=seed, bs=16)
            v = [extract_choice(o, "phrase") == LETTERS[gold[i]] for i, (o, _) in enumerate(outs)]
            M["cot_seeds"].append({"seed": seed, "acc": float(np.mean(v)), "bits": bits(v)})
            log(tag, "seed", seed, M["cot_seeds"][-1]["acc"])
            save()
    del model
    torch.cuda.empty_cache()

res["seconds"] = time.time() - T0
save()
log("done")
