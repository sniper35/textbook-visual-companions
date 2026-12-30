#!/usr/bin/env python3
"""Chapter 9, Suggested Experiments 1-4 (pp. 130-131), run against the book's own companion code at reduced size.

Runs on the box (one RTX 5080, shared with other jobs) inside a clone of github.com/natolambert/rlhf-book at
commit b0926fd (18 Nov 2026), from its code/ folder and its uv environment:

    cd rlhf-book/code
    WANDB_MODE=disabled .venv/bin/python ch09_box_rs.py rollouts Qwen/Qwen3-0.6B 500 0.8 out.json   # Experiment 1
    WANDB_MODE=disabled .venv/bin/python ch09_box_rs.py train    bf16 out.json                      # Experiment 2
    WANDB_MODE=disabled .venv/bin/python ch09_box_rs.py train    fp32 out.json                      # Experiment 2, fp32 weights

Every part starts from the book's YAML configs (rejection_sampling/configs/*.yaml), changes only the fields in
REDUCED, and calls the repository's own functions: preprocess.run (generate + score + cache), selection.select,
train.sft. The evaluation loop is train.evaluate copied with one change: it returns the per-question result, so two
runs can be compared question by question (paired standard error).

What was reduced, and why:
  * reward model: nvidia/AceMath-7B-RM (15.2 GB in bf16) does not fit beside other jobs on a 16 GB card, so
    Skywork/Skywork-Reward-V2-Qwen3-1.7B (a general preference RM, 3.4 GB) scores the rollouts instead.
  * policy: Qwen/Qwen3-0.6B for the training runs (the configs say Qwen3-1.7B); Qwen3-1.7B is used for rollouts
    and scoring only, which is the part of Experiment 4 that needs no training.
  * prompts: 500 GSM8K train prompts (configs: 1,000) and top_k = 500 for the *_k_overall strategies (configs: 1,000
    of 8,000 rollouts; the same one-in-eight share). 200 test questions, as in the configs.
  * SFT micro-batches of 1 with 8 accumulation steps (configs: 2 x 4): the same 8 pairs per optimizer step.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.getcwd())

import torch  # noqa: E402
import wandb  # noqa: E402
from datasets import load_dataset  # noqa: E402
from rich.console import Console  # noqa: E402

from rejection_sampling import preprocess  # noqa: E402
from rejection_sampling import train as rs_train  # noqa: E402
from rejection_sampling.config import load_config  # noqa: E402
from rejection_sampling.selection import select  # noqa: E402
from rejection_sampling.utils import (  # noqa: E402
    answers_match,
    extract_gsm8k_answer,
    format_gsm8k_gold,
    free_memory,
    load_model,
    resolve_device,
    seed_everything,
)

RM = "Skywork/Skywork-Reward-V2-Qwen3-1.7B"
POLICY = "Qwen/Qwen3-0.6B"
M_TRAIN = 500
OUT_DIR = str(Path("../../ch09-output").resolve())
STRATEGIES = ["top_per_prompt", "random_per_prompt", "top_k_overall", "random_k_overall"]


def make_cfg(strategy, policy=POLICY, m=M_TRAIN, temperature=0.8, n=8):
    cfg = load_config(f"rejection_sampling/configs/{strategy}.yaml")
    cfg.model_name, cfg.reward_model_name = policy, RM
    cfg.data.max_train_samples, cfg.data.max_test_samples = m, 200
    cfg.temperature, cfg.num_completions_per_prompt = temperature, n
    cfg.rollout_batch_size, cfg.score_batch_size, cfg.eval_batch_size = int(os.environ.get("RB", 4)), 8, 25
    cfg.selection.top_k = m                       # configs: top_k 1000 with 1,000 prompts x 8
    cfg.train_batch_size, cfg.batch_acc = 1, 8     # configs: 2 x 4; the same 8 pairs per update, less memory
    cfg.output_dir, cfg.wandb_project = OUT_DIR, None
    return cfg


def rollouts(policy, m, temperature, out):
    """Experiment 1 (and 3, 4): generate and score once, then record reward and correctness of every rollout."""
    cfg = make_cfg("top_per_prompt", policy, m, temperature)
    t0 = time.time()
    path = preprocess.run(cfg)
    secs = time.time() - t0
    recs = preprocess.load_cached_records(cfg)
    rows = []
    for r in recs:
        correct = [int(answers_match(extract_gsm8k_answer(c), r["answer"])) for c in r["completions"]]
        rows.append({"r": [round(float(x), 4) for x in r["rewards"]], "ok": correct,
                     "len": [len(c) for c in r["completions"]], "boxed": [int("\\boxed" in c) for c in r["completions"]]})
    res = {"policy": policy, "reward_model": RM, "prompts": len(rows), "n": cfg.num_completions_per_prompt,
           "temperature": temperature, "max_new_tokens": cfg.max_new_tokens, "cache": str(path), "seconds": round(secs),
           "rows": rows}
    Path(out).write_text(json.dumps(res))
    print(f"wrote {out}: {len(rows)} prompts in {secs:.0f}s")


def evaluate_items(cfg, model, tokenizer):
    """rejection_sampling.train.evaluate, returning one 0/1 per test question (and the completion lengths)."""
    ds = load_dataset(cfg.data.name, cfg.data.subset, split=cfg.data.test_split)
    ds = ds.select(range(min(cfg.data.max_test_samples, len(ds))))
    rows = [{"question": x["question"], "gold": format_gsm8k_gold(x["answer"])} for x in ds]
    model.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ok, lens = [], []
    for s in range(0, len(rows), cfg.eval_batch_size):
        batch = rows[s:s + cfg.eval_batch_size]
        chats = [rs_train._build_eval_prompt(r["question"], tokenizer) for r in batch]
        inputs = tokenizer(chats, return_tensors="pt", padding=True, padding_side="left",
                           return_attention_mask=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=cfg.eval_max_new_tokens, do_sample=False,
                                 temperature=cfg.eval_temperature, pad_token_id=pad_id)
        texts = tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, t in zip(batch, texts, strict=True):
            ok.append(int(answers_match(extract_gsm8k_answer(t), r["gold"])))
            lens.append(len(t))
    return ok, lens


def train(precision, out):
    """Experiment 2: the four matched configs, plus the untrained model, each evaluated on the same 200 questions."""
    res = json.loads(Path(out).read_text()) if Path(out).exists() else {}
    console = Console()
    wandb.init(mode="disabled")
    for strategy in ["base"] + STRATEGIES:
        key = f"{strategy}_{precision}" if strategy != "base" else "base"
        if key in res:
            continue
        cfg = make_cfg(strategy if strategy != "base" else "top_per_prompt")
        seed_everything(cfg.seed)
        device = resolve_device(0, "auto")
        model, tok = load_model(cfg.model_name, device, gradient_checkpointing=strategy != "base")
        entry = {"strategy": strategy, "precision": precision}
        t0 = time.time()
        if strategy != "base":
            recs = preprocess.load_cached_records(cfg)
            lookup = {(r["question"], c): int(answers_match(extract_gsm8k_answer(c), r["answer"]))
                      for r in recs for c in r["completions"]}
            pairs = select(recs, cfg)
            entry.update(pairs=len(pairs), pairs_correct=sum(lookup[p] for p in pairs),
                         distinct_prompts=len({q for q, _ in pairs}))
            if precision == "fp32":
                model = model.float()
            before = [p.detach().to("cpu", torch.bfloat16).clone() for p in model.parameters()]
            rs_train.sft(cfg, model, tok, pairs, console, start_time=t0)
            changed = total = 0
            dsum = 0.0
            for p, b in zip(model.parameters(), before, strict=True):
                a = p.detach().to("cpu", torch.bfloat16)          # the weights that are evaluated
                changed += int((a != b).sum())
                total += a.numel()
                dsum += float((a.float() - b.float()).abs().sum())
            entry.update(changed_fraction=changed / total, mean_abs_change=dsum / total, sft_seconds=round(time.time() - t0))
            del before
            model.gradient_checkpointing_disable()
            model.config.use_cache = True
            model = model.to(torch.bfloat16)
        ok, lens = evaluate_items(cfg, model, tok)
        entry.update(ok=ok, mean_len=sum(lens) / len(lens), accuracy=sum(ok) / len(ok), seconds=round(time.time() - t0))
        print(json.dumps({k: v for k, v in entry.items() if k != "ok"}), flush=True)
        res[key] = entry
        Path(out).write_text(json.dumps(res))
        del model, tok
        free_memory()


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "rollouts":
        rollouts(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5])
    elif part == "train":
        train(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(f"unknown part {part}")
