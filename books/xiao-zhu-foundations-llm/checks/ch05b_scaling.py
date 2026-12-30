#!/usr/bin/env python3
"""Section 5.3.4 measured with real models: parallel scaling with verifiers (5.38, 5.39) and sequential
self-refinement (5.40), on GSM8K.

Runs on the box (one shared RTX 5080, about 25 minutes):
    HF_HUB_OFFLINE=1 uv run --no-project --with torch --with transformers --with datasets --with numpy \
        python ch05b_scaling.py out.json [--n 300]

Generator  Qwen/Qwen2.5-0.5B-Instruct, zero-shot, the question followed by the instruction INSTR below.
Verifier   Skywork/Skywork-Reward-V2-Qwen3-1.7B, a Bradley-Terry outcome reward model, scoring (question, solution).
Part P     16 solutions per problem sampled at temperature 0.8 (top-p 1), at most 768 new tokens. For each:
           the extracted answer, the reward-model score, and the mean log-probability per token of the solution
           under the generator at temperature 1 (the "likelihood" verifier).
Part S     Sequential scaling: a greedy solution, then two rounds in which the same model sees its previous
           solution and is asked to check it and write a corrected one (critique and refine by the same LLM).
The scores and answers are written per problem; checks/ch05b_analyse.py turns them into the page's numbers.
Seeds are fixed; GPU sampling kernels are not bit-reproducible, so a rerun differs slightly.
"""
import argparse
import json
import re
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

GEN, RM = "Qwen/Qwen2.5-0.5B-Instruct", "Skywork/Skywork-Reward-V2-Qwen3-1.7B"
INSTR = "\nSolve the problem step by step. End with: The answer is <number>."
REFINE = ("Check your solution above step by step. If you find a mistake, correct it. "
          "Then write the full corrected solution and end with: The answer is <number>.")
NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"


def extract(text):
    m = re.search(r"answer is[:\s]*\**\s*(" + NUM + ")", text, re.I)
    s = m.group(1) if m else (re.findall(NUM, text) or [None])[-1]
    if s is None:
        return None
    try:
        return float(s.replace("$", "").replace(",", "").rstrip("."))
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--max_new", type=int, default=768)     # a first run at 320 cut off half the solutions
    a = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(0)
    test = load_dataset("openai/gsm8k", "main", split="test").select(range(a.n))
    gold = [float(x["answer"].split("####")[-1].strip().replace(",", "")) for x in test]
    qs = [x["question"] for x in test]

    tok = AutoTokenizer.from_pretrained(GEN)
    tok.padding_side = "left"
    gen = AutoModelForCausalLM.from_pretrained(GEN, dtype=torch.bfloat16).cuda().eval()

    def prompt(msgs):
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

    @torch.no_grad()
    def generate(texts, sample, n_ret=1):
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        kw = dict(do_sample=True, temperature=a.temp, top_p=1.0, top_k=0) if sample else dict(do_sample=False)
        out = gen.generate(**enc, max_new_tokens=a.max_new, num_return_sequences=n_ret, pad_token_id=tok.pad_token_id, **kw)
        comp = out[:, enc["input_ids"].shape[1]:]
        return out, comp, enc["input_ids"].shape[1]

    @torch.no_grad()
    def mean_logprob(seqs, plen, comp):
        """Mean log-probability per generated token, under the generator at temperature 1."""
        mask = (seqs != tok.pad_token_id).long()
        mask[:, plen:] = 1
        pos = (mask.cumsum(-1) - 1).clamp(min=0)                 # left padding: positions start at the first real token
        hid = gen.model(input_ids=seqs, attention_mask=mask, position_ids=pos).last_hidden_state
        res = []
        for b in range(seqs.shape[0]):
            c = comp[b]
            n = int((c != tok.pad_token_id).sum())               # tokens up to and including <|im_end|>
            n = max(1, min(n, c.shape[0]))
            lg = gen.lm_head(hid[b, plen - 1:plen - 1 + n]).float().log_softmax(-1)
            res.append(float(lg.gather(1, c[:n, None]).mean()))
        return res

    # ---- Part P: parallel sampling
    per = [dict(gold=gold[i], answers=[], lens=[], logp=[], texts=[]) for i in range(a.n)]
    B = 8                                                         # problems per batch: 8 x 16 = 128 sequences
    for s in range(0, a.n, B):
        idx = list(range(s, min(a.n, s + B)))
        torch.manual_seed(1000 + s)
        seqs, comp, plen = generate([prompt([{"role": "user", "content": qs[i] + INSTR}]) for i in idx], True, a.samples)
        lp = mean_logprob(seqs, plen, comp)
        texts = tok.batch_decode(comp, skip_special_tokens=True)
        for j, t in enumerate(texts):
            p = per[idx[j // a.samples]]
            p["answers"].append(extract(t)); p["texts"].append(t); p["logp"].append(lp[j])
            p["lens"].append(int((comp[j] != tok.pad_token_id).sum()))
        if s % 40 == 0:
            print(f"sampled {s + len(idx)}/{a.n}  {time.time() - t0:.0f}s", flush=True)

    # ---- Part S: sequential self-refinement, greedy
    rounds = []
    cur = [None] * a.n
    for r in range(3):
        texts_r = []
        for s in range(0, a.n, 32):
            idx = list(range(s, min(a.n, s + 32)))
            if r == 0:
                ps = [prompt([{"role": "user", "content": qs[i] + INSTR}]) for i in idx]
            else:
                ps = [prompt([{"role": "user", "content": qs[i] + INSTR}, {"role": "assistant", "content": cur[i]},
                              {"role": "user", "content": REFINE}]) for i in idx]
            _, comp, _ = generate(ps, False)
            texts_r += tok.batch_decode(comp, skip_special_tokens=True)
        cur = texts_r
        rounds.append([extract(t) for t in texts_r])
        acc = sum(x is not None and abs(x - g) < 1e-6 for x, g in zip(rounds[-1], gold)) / a.n
        print(f"refine round {r}: accuracy {acc:.3f}  {time.time() - t0:.0f}s", flush=True)
    refine_texts = cur
    del gen
    torch.cuda.empty_cache()

    # ---- the verifier: an outcome reward model
    rtok = AutoTokenizer.from_pretrained(RM)
    rtok.padding_side = "right"
    rm = AutoModelForSequenceClassification.from_pretrained(RM, dtype=torch.bfloat16, num_labels=1).cuda().eval()
    with torch.no_grad():
        for i, p in enumerate(per):
            convs = [rtok.apply_chat_template([{"role": "user", "content": qs[i]}, {"role": "assistant", "content": t}], tokenize=False)
                     for t in p["texts"]]
            if rtok.bos_token and convs[0].startswith(rtok.bos_token):
                convs = [c[len(rtok.bos_token):] for c in convs]
            enc = rtok(convs, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
            p["rm"] = rm(**enc).logits[:, 0].float().tolist()
            if i % 50 == 0:
                print(f"scored {i + 1}/{a.n}  {time.time() - t0:.0f}s", flush=True)

    for p in per[3:]:                                             # keep three full texts for the page; drop the rest
        del p["texts"]
    res = dict(generator=GEN, verifier=RM, n=a.n, samples=a.samples, temperature=a.temp, max_new=a.max_new,
               instruction=INSTR, refine_prompt=REFINE, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
               date=time.strftime("%Y-%m-%d"), seconds=round(time.time() - t0), problems=per,
               refine=rounds, refine_example=refine_texts[:3], questions_head=qs[:3])
    json.dump(res, open(a.out, "w"))
    print("done", res["seconds"], "s")


if __name__ == "__main__":
    main()
