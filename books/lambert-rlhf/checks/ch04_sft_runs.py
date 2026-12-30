#!/usr/bin/env python3
"""Chapter 4, Suggested Experiments 1 and 2 (pp. 37-38): the book's SFT run and its learning-rate sweep.

Runs on the box, inside the companion repository's `code/` folder, so that the model loading, chat
template, prompt masking, loss and learning-rate schedule are the repository's own functions:

    cd rlhf-book/code     # github.com/natolambert/rlhf-book at b0926fd, `uv sync`
    WANDB_MODE=disabled .venv/bin/python /path/to/ch04_sft_runs.py --lr 5e-6 --gpu 1 --out ch04-sft-lr5e-6.json

What is reduced (a 16 GB RTX 5080 shared with other jobs; the repository's config wants ~14-18 GB and
about an hour per run):
  * max_samples: the first 3,000 of the 9,500 training rows of HuggingFaceH4/no_robots (3 epochs kept),
  * micro-batch 1 with 32 accumulation steps, so the effective batch is still 32 conversations (each
    conversation's mean loss then counts equally; with micro-batches of 4 the repository averages tokens
    within each group of 4),
  * AdamW with foreach=False (same update, lower peak memory),
everything else is configs/sft_olmo2_1b.yaml: OLMo-2-0425-1B base, max_length 2048, AdamW, warmup 10%
then linear decay, bf16, gradient checkpointing, seed 42.

What is measured, at step 0 and every `--every` optimizer steps:
  * held-out loss: the same masked cross-entropy on the first 300 rows of the no_robots test split,
  * generations for a fixed pool of 24 prompts (the repository's four, then 20 single-turn test prompts),
    greedy decoding, at most 200 new tokens: how many stop with <|endoftext|>, how many write a role
    marker (<|user|>, <|assistant|>, <|system|>) inside the reply, the mean reply length,
  * "pretraining" loss: next-token loss on 64 windows of 256 tokens from wikitext-2 test, a proxy for
    how far the model has moved from what it knew before SFT.
"""
import argparse
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.getcwd())   # run from rlhf-book/code

import torch
import torch.nn.functional as F
from datasets import load_dataset

from instruction_tuning.config import load_config
from instruction_tuning.utils import (
    DEFAULT_SAMPLE_PROMPTS,
    compute_loss,
    create_dataloader,
    load_model,
    make_lr_scheduler,
    resolve_device,
    seed_everything,
)

ROLE_MARKERS = ("<|user|>", "<|assistant|>", "<|system|>")


def prompt_pool(n_test=20):
    test = load_dataset("HuggingFaceH4/no_robots", split="test")
    pool = list(DEFAULT_SAMPLE_PROMPTS)
    for row in test:
        m = row["messages"]
        if len(m) == 2 and m[0]["role"] == "user" and len(m[0]["content"]) < 400:
            pool.append(m[0]["content"])
        if len(pool) >= 4 + n_test:
            break
    return pool


@torch.no_grad()
def generate(model, tok, prompts, max_new=200):
    model.eval()
    side = tok.padding_side
    tok.padding_side = "left"
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
    out = []
    for i in range(0, len(texts), 12):
        enc = tok(texts[i:i + 12], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id,
                             eos_token_id=tok.eos_token_id)
        for row in gen[:, enc["input_ids"].shape[1]:]:
            ids = row.tolist()
            stop = tok.eos_token_id in ids
            ids = ids[:ids.index(tok.eos_token_id)] if stop else ids
            ids = [t for t in ids if t != tok.pad_token_id]
            text = tok.decode(ids, skip_special_tokens=False)
            out.append({"stop": stop, "len": len(ids), "marker": any(m in text for m in ROLE_MARKERS), "text": text})
    tok.padding_side = side
    model.train()
    return out


@torch.no_grad()
def heldout_loss(model, loader, device):
    model.eval()
    tot = n = 0.0
    for batch in loader:
        batch = batch.to(device)
        out = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False)
        logits, labels = out.logits[:, :-1], batch.labels[:, 1:]
        tot += F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100, reduction="sum").item()
        n += (labels != -100).sum().item()
    model.train()
    return tot / n          # mean over every completion token of the held-out set


PROBE = [{"role": "user", "content": "What is the capital of France?"},
         {"role": "assistant", "content": "The capital of France is Paris."}]


def probe_ids(tok):
    """The book's p. 33 example as the repository would train on it: ids, and where the reply starts."""
    p = tok.apply_chat_template(PROBE[:1], tokenize=True, add_generation_prompt=True, return_dict=False)
    f = tok.apply_chat_template(PROBE, tokenize=True, add_generation_prompt=False, return_dict=False)
    assert f[:len(p)] == p
    return f, len(p)


@torch.no_grad()
def probe_probs(model, ids, device):
    """Probability the model gives to each actual next token of the probe conversation."""
    model.eval()
    x = torch.tensor([ids], device=device)
    logp = torch.log_softmax(model(input_ids=x, use_cache=False).logits[0, :-1].float(), -1)
    model.train()
    return logp.gather(1, x[0, 1:, None])[:, 0].exp().tolist()     # entry t: p(token t+1 | tokens <= t)


@torch.no_grad()
def wiki_windows(tok, n=64, L=256):
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "".join(r["text"] for r in ds)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    step = (len(ids) - L) // n
    return torch.tensor([ids[i * step:i * step + L] for i in range(n)])


@torch.no_grad()
def wiki_loss(model, windows, device):
    model.eval()
    tot = 0.0
    for i in range(0, len(windows), 8):
        x = windows[i:i + 8].to(device)
        logits = model(input_ids=x, use_cache=False).logits[:, :-1].float()
        tot += F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item()
    model.train()
    return tot / (windows.shape[0] * (windows.shape[1] - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--gpu", type=int, default=-1)
    ap.add_argument("--max-samples", type=int, default=3000)
    ap.add_argument("--micro", type=int, default=1)
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0, help="0 = the config's seed (42)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (timing tests)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = load_config("instruction_tuning/configs/sft_olmo2_1b.yaml")
    if a.gpu < 0:                                   # wait for a card with 13 GB free, then take the freest
        free = lambda i: torch.cuda.mem_get_info(i)[0]
        while max(free(i) for i in range(torch.cuda.device_count())) < 13 * 2**30:
            print("waiting for a card with 13 GB free", flush=True)
            time.sleep(60)
        a.gpu = max(range(torch.cuda.device_count()), key=free)
        print("using GPU", a.gpu, f"{torch.cuda.mem_get_info(a.gpu)[0] / 2**30:.1f} GB free", flush=True)
    cfg.lr, cfg.max_samples, cfg.model_device_id = a.lr, a.max_samples, a.gpu
    cfg.batch_size, cfg.gradient_accumulation_steps = a.micro, 32 // a.micro
    if a.seed:
        cfg.seed = a.seed
    seed_everything(cfg.seed)
    device = resolve_device(cfg.model_device_id, cfg.device)
    model, tok = load_model(cfg, device)
    loader = create_dataloader(cfg, tok)
    tcfg = cfg.model_copy(update={"dataset_split": "test", "max_samples": 300, "batch_size": 1})
    test_loader = create_dataloader(tcfg, tok)
    pool = prompt_pool()
    windows = wiki_windows(tok)
    pids, pstart = probe_ids(tok)

    accum = cfg.gradient_accumulation_steps
    # foreach=False: the same AdamW update, one parameter at a time, so the peak memory fits a shared 16 GB card
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, foreach=False)
    total = (len(loader) // accum) * cfg.num_epochs
    sched = make_lr_scheduler(opt, total, cfg.warmup_ratio)
    rec = {"config": {"lr": cfg.lr, "rows": len(loader.dataset), "max_samples": cfg.max_samples, "epochs": cfg.num_epochs,
                      "micro_batch": cfg.batch_size, "accum": accum, "total_steps": total, "warmup_steps": int(total * cfg.warmup_ratio),
                      "model": cfg.model_name, "max_length": cfg.max_length, "seed": cfg.seed,
                      "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device)},
           "prompts": pool, "train": [], "evals": [],
           "probe": {"tokens": [tok.decode([i]) for i in pids], "reply_start": pstart}}

    def evaluate(step):
        t0 = time.time()
        g = generate(model, tok, pool)
        e = {"step": step, "heldout": heldout_loss(model, test_loader, device), "wiki": wiki_loss(model, windows, device),
             "stop": sum(x["stop"] for x in g) / len(g), "marker": sum(x["marker"] for x in g) / len(g),
             "mean_len": sum(x["len"] for x in g) / len(g), "probe": probe_probs(model, pids, device), "gens": g}
        rec["evals"].append(e)
        with open(a.out + ".partial", "w") as f:
            json.dump(rec, f)
        print(f"[eval] step {step:4d} heldout {e['heldout']:.4f} wiki {e['wiki']:.4f} stop {e['stop']:.2f} "
              f"marker {e['marker']:.2f} len {e['mean_len']:.0f}  ({time.time() - t0:.0f}s)\n       France: {g[0]['text'][:160]!r}", flush=True)

    def retry(fn, what):
        """Other jobs share the card: on running out of memory, free the cache, wait and try again."""
        for attempt in range(60):
            try:
                return fn()
            except torch.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                rec.setdefault("oom_retries", []).append({"what": what, "step": step, "attempt": attempt})
                print(f"OOM during {what} at step {step}; waiting 30 s", flush=True)
                time.sleep(30)
        raise RuntimeError("gave up after 60 out-of-memory retries")

    def one_step(group):
        """The repository's step: mean loss per micro-batch, scaled by 1/accum, then clip and AdamW."""
        opt.zero_grad(set_to_none=True)
        losses = []
        for b in group:
            loss = compute_loss(model, b.to(device))
            if loss.isfinite():
                (loss / accum).backward()
                losses.append(loss.item())
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        opt.step()
        return sum(losses) / max(1, len(losses)), float(gn)

    start = time.time()
    step = 0
    retry(lambda: evaluate(0), "eval")
    model.train()
    for epoch in range(cfg.num_epochs):
        group = []
        for i, batch in enumerate(loader):
            group.append(batch)
            if len(group) < accum:
                continue
            loss, gn = retry(lambda: one_step(group), "train step")   # redo the whole step if memory runs out
            sched.step(); opt.zero_grad(set_to_none=True)
            group = []
            step += 1
            rec["train"].append({"step": step, "loss": loss, "grad_norm": gn,
                                 "lr": sched.get_last_lr()[0], "epoch": epoch + (i + 1) / len(loader), "sec": time.time() - start})
            if step % 10 == 0:
                print(f"step {step}/{total} loss {loss:.4f} gn {gn:.2f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{time.time() - start:.0f}s mem {torch.cuda.max_memory_allocated(device) / 2**30:.1f}GB", flush=True)
            if step % a.every == 0 or step == total:
                retry(lambda: evaluate(step), "eval")
            if a.max_steps and step >= a.max_steps:
                break
        if a.max_steps and step >= a.max_steps:
            break
    rec["seconds"] = time.time() - start
    rec["peak_mem_gb"] = torch.cuda.max_memory_allocated(device) / 2**30
    with open(a.out, "w") as f:
        json.dump(rec, f)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
