#!/usr/bin/env python3
"""Chapter 3.2 measured: direct answers, chain of thought, prompt ensembling and self-consistency
on GSM8K with a small open instruct model.

Runs on a GPU machine (the box). Usage:
    python ch03b_gsm8k.py --model Qwen/Qwen2.5-0.5B-Instruct --n 300 --samples 16 --out out.json

Conditions, all on the same first n problems of the GSM8K test split:
  direct     4 demonstrations whose answers are the bare number; the reply is pre-filled with
             "The answer is" so the model cannot write reasoning first (Section 3.2.1, first prompts)
  cot_A/B/C  4 demonstrations with worked reasoning (few-shot CoT), greedy; three different demo sets
             (prompt ensembling, Eq. 3.6 / Fig. 3.2b)
  zs_cot     no demonstrations, "Let's think step by step." (zero-shot CoT), greedy
  sc         demo set A, sampled at temperature 0.7, `samples` paths per problem (self-consistency,
             output ensembling, Fig. 3.2c)
The answer of a reasoning path is the number after "The answer is", else the last number in the text.
Writes per-problem predictions; checks/ch03b_analyse.py turns them into the page's numbers.

Two notes added after the 2026-11-29 run, which used this code unchanged apart from comments:
  * In transformers 5, a GenerationConfig field left at None is filled from the model's own defaults.
    top_k=None therefore became the Qwen2.5 default top_k=20 for the sampled paths (checked by printing
    model._prepare_generation_config). top_p=1.0 and repetition_penalty=1.0 did override the defaults.
    Use top_k=0 to disable the filter.
  * The '# [region: ...]' comment markers were added afterwards so tools/listings.py can quote the code.
"""
import argparse
import json
import re
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"


def gold_of(solution):
    return float(solution.split("####")[-1].strip().replace(",", ""))


def clean_solution(solution):
    body, ans = solution.split("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()             # drop the calculator annotations
    return f"{body}\nThe answer is {ans.strip()}."


def extract(text):
    m = re.search(r"answer is[:\s]*(" + NUM + ")", text, re.I)
    if not m:
        nums = re.findall(NUM, text)
        if not nums:
            return None
        s = nums[-1]
    else:
        s = m.group(1)
    s = s.replace("$", "").replace(",", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(0)

    test = load_dataset("openai/gsm8k", "main", split="test").select(range(a.n))
    train = load_dataset("openai/gsm8k", "main", split="train")
    demo_sets = {k: [train[i] for i in range(4 * j, 4 * j + 4)] for j, k in enumerate("ABC")}

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    eos = model.generation_config.eos_token_id

    # [region: hf_chat]
    def chat(question, demos, reasoning, zero_shot=False):
        msgs = []
        for d in demos:
            msgs.append({"role": "user", "content": d["question"]})
            msgs.append({"role": "assistant", "content": clean_solution(d["answer"]) if reasoning
                         else f"The answer is {d['answer'].split('####')[-1].strip()}."})
        q = question + ("\nLet's think step by step." if zero_shot else "")
        msgs.append({"role": "user", "content": q})
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return text if reasoning or zero_shot else text + "The answer is"
    # [end]

    # [region: hf_sample]
    def run(prompts, max_new, sample=False, k=1):
        cfg = GenerationConfig(max_new_tokens=max_new, do_sample=sample, temperature=a.temp if sample else None,
                               top_p=1.0, top_k=None, repetition_penalty=1.0, num_return_sequences=k,
                               eos_token_id=eos, pad_token_id=tok.pad_token_id)
        # ... then, per batch of prompts: g = model.generate(**enc, generation_config=cfg)
        # [end]
        outs = []
        bs = max(1, a.batch // k)                              # a.batch sequences per generate call
        i = 0
        while i < len(prompts):                                # the box is shared: halve the batch on OOM
            enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True).to("cuda")
            try:
                with torch.no_grad():
                    g = model.generate(**enc, generation_config=cfg)
            except torch.OutOfMemoryError:
                del enc
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                print(f"OOM: batch now {bs} prompts", flush=True)
                continue
            texts = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            outs += [texts[j * k:(j + 1) * k] for j in range(len(texts) // k)]
            i += bs
        return outs

    qs = [x["question"] for x in test]
    res = {"model": a.model, "n": a.n, "samples": a.samples, "temperature": a.temp,
           "gold": [gold_of(x["answer"]) for x in test], "demo_ids": {k: list(range(4 * j, 4 * j + 4)) for j, k in enumerate("ABC")}}
    out_direct = run([chat(q, demo_sets["A"], False) for q in qs], 16)
    res["direct"] = [extract(o[0]) for o in out_direct]
    print(f"direct done {time.time() - t0:.0f}s", flush=True)
    texts = {}
    for k in "ABC":
        o = run([chat(q, demo_sets[k], True) for q in qs], 320)
        res[f"cot_{k}"] = [extract(x[0]) for x in o]
        texts[f"cot_{k}"] = [x[0] for x in o[:12]]
        print(f"cot_{k} done {time.time() - t0:.0f}s", flush=True)
    o = run([chat(q, [], True, zero_shot=True) for q in qs], 400)
    res["zs_cot"] = [extract(x[0]) for x in o]
    texts["zs_cot"] = [x[0] for x in o[:12]]
    print(f"zs_cot done {time.time() - t0:.0f}s", flush=True)
    o = run([chat(q, demo_sets["A"], True) for q in qs], 320, sample=True, k=a.samples)
    res["sc"] = [[extract(x) for x in row] for row in o]
    texts["sc"] = [row[:4] for row in o[:12]]
    texts["direct"] = [x[0] for x in out_direct[:12]]
    res["texts"] = texts
    res["questions"] = qs[:12]
    res["seconds"] = round(time.time() - t0)
    res["torch"] = torch.__version__
    res["gpu"] = torch.cuda.get_device_name(0)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"all done {res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
