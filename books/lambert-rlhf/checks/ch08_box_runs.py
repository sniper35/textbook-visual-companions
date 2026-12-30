#!/usr/bin/env python3
"""Chapter 8 suggested experiments (book pp. 123-124), run with the book's own trainer at reduced size.

Runs on the box (one RTX 5080, shared), from the `code/` folder of a clone of
https://github.com/natolambert/rlhf-book (commit b0926fd, 18 Nov 2026):

    cd rlhf-book/code
    WANDB_MODE=disabled .venv/bin/python /path/to/ch08_box_runs.py RUN OUT_DIR      # one run
    .venv/bin/python /path/to/ch08_box_runs.py --list                                  # the run names

Each run calls `direct_alignment.train.main` unchanged, with three hooks added from outside:
  * `wandb.log` is replaced by a recorder, so every logged step (loss, accuracy, margins,
    chosen_rewards, rejected_rewards, grad_norm) is kept;
  * `load_model` is wrapped so the freshly loaded policy is scored on a held-out set *before* training;
  * after training the same policy object is scored again and asked for greedy completions.

Reduced size, stated on the page: the model is HuggingFaceTB/SmolLM2-360M-Instruct (the configs name
allenai/OLMo-2-0425-1B-SFT, whose policy + reference + AdamW states do not fit beside the other jobs
on a 16 GB card), max_length 512 and 2,000 training pairs for one epoch. Held-out set: the last 400
pairs of argilla/ultrafeedback-binarized-preferences-cleaned, never inside the first 6,000 that
training draws from. Everything is seeded; the trainer shuffles with the run's seed.
"""
import json
import os
import sys
import time

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
sys.path.insert(0, os.getcwd())                      # run from rlhf-book/code

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
UF = "argilla/ultrafeedback-binarized-preferences-cleaned"
HELD, GEN, GEN_TOKENS, EVAL_LEN = 400, 32, 256, 1024

# Shared reduction for the config-file runs: same model, data size, length and effective batch (32).
SMALL = dict(model_name=MODEL, max_samples=2000, max_length=512, num_epochs=1,
             batch_size=4, gradient_accumulation_steps=8, sample_every=0, wandb_project=None)

RUNS = {}
# Exercise 1: the book's command, `--loss dpo --max_samples 1000`, on the Config defaults
# (lr 5e-7, beta 0.1, 1 epoch, batch 4 x 4, max_length 512). Three seeds.
for s in (42, 43, 44):
    RUNS[f"ex1_dpo_default_s{s}"] = dict(cli=dict(loss="dpo", max_samples=1000, model_name=MODEL,
                                                  sample_every=0, seed=s))
# Exercise 2: the three config files, reduced as SMALL. Two seeds each.
for name in ("dpo", "ipo", "dpo_norm"):
    for s in (42, 43):
        RUNS[f"ex2_{name}_s{s}"] = dict(config=f"direct_alignment/configs/{name}.yaml", cli=dict(SMALL, seed=s))
# Exercise 3: the reference-free configs, reduced as SMALL, at their own learning rate and at DPO's 5e-6.
for name in ("simpo", "orpo"):
    RUNS[f"ex3_{name}_s42"] = dict(config=f"direct_alignment/configs/{name}.yaml", cli=dict(SMALL, seed=42))
    RUNS[f"ex3_{name}_lr5e-6_s42"] = dict(config=f"direct_alignment/configs/{name}.yaml",
                                          cli=dict(SMALL, seed=42, learning_rate=5e-6))
# Exercise 4: dpo.yaml fixed (reduced as SMALL), vary the data.
for n in (500, 6000):
    RUNS[f"ex4_samples{n}_s42"] = dict(config="direct_alignment/configs/dpo.yaml", cli=dict(SMALL, seed=42, max_samples=n))
for L in (256, 1024):
    RUNS[f"ex4_len{L}_s42"] = dict(config="direct_alignment/configs/dpo.yaml",
                                   cli=dict(SMALL, seed=42, max_length=L, batch_size=2 if L > 512 else 4,
                                            gradient_accumulation_steps=32 if L > 512 else 16))
RUNS["ex4_hh_s42"] = dict(config="direct_alignment/configs/dpo.yaml", cli=dict(SMALL, seed=42, dataset_name="Anthropic/hh-rlhf"))

# The runs above keep the trainer's bf16 weights, and almost no weight moves at these learning rates (the page
# measures it). The same experiments again with the trainer's own `bf16: false` option (float32 weights, AdamW
# states and log-probs) on the 135M model, which fits a shared 16 GB card in float32. Everything else as above.
F32 = dict(SMALL, model_name="HuggingFaceTB/SmolLM2-135M-Instruct", bf16=False, batch_size=2, gradient_accumulation_steps=16)
RUNS["f32_ex1_dpo_default_s42"] = dict(cli=dict(loss="dpo", max_samples=1000, model_name=F32["model_name"], bf16=False, sample_every=0, seed=42))
for name in ("dpo", "ipo", "dpo_norm"):
    for s in (42, 43):
        RUNS[f"f32_ex2_{name}_s{s}"] = dict(config=f"direct_alignment/configs/{name}.yaml", cli=dict(F32, seed=s))
for name in ("simpo", "orpo"):
    RUNS[f"f32_ex3_{name}_s42"] = dict(config=f"direct_alignment/configs/{name}.yaml", cli=dict(F32, seed=42))
    RUNS[f"f32_ex3_{name}_lr5e-6_s42"] = dict(config=f"direct_alignment/configs/{name}.yaml", cli=dict(F32, seed=42, learning_rate=5e-6))
for n in (500, 6000):
    RUNS[f"f32_ex4_samples{n}_s42"] = dict(config="direct_alignment/configs/dpo.yaml", cli=dict(F32, seed=42, max_samples=n))
for L in (256, 1024):
    RUNS[f"f32_ex4_len{L}_s42"] = dict(config="direct_alignment/configs/dpo.yaml",
                                       cli=dict(F32, seed=42, max_length=L, batch_size=1 if L > 512 else 2,
                                                gradient_accumulation_steps=32 if L > 512 else 16))
RUNS["f32_ex4_hh_s42"] = dict(config="direct_alignment/configs/dpo.yaml", cli=dict(F32, seed=42, dataset_name="Anthropic/hh-rlhf"))


def heldout(tok):
    """The last HELD pairs of UltraFeedback, formatted and tokenised exactly as the trainer does."""
    from datasets import load_dataset
    from torch.utils.data import DataLoader
    from direct_alignment import data as D
    ds = load_dataset(UF, split="train")
    n = len(ds)
    sub = ds.select(range(n - HELD, n)).map(D.extract_ultrafeedback_pairs, remove_columns=ds.column_names)
    pairs = D.PreferenceDataset(sub, tok, max_length=EVAL_LEN)
    return sub, DataLoader(pairs, batch_size=2, shuffle=False, collate_fn=D.collate_preference_batch)


def score(model, tok, cache, with_bf16=False):
    """Summed log-probs and token counts of every held-out chosen and rejected completion.

    The trainer's own compute_logprobs runs log_softmax and the sum in the model's dtype (bf16), which rounds a
    sum of a few hundred token log-probs to the nearest 1 or 2 nats. Held-out scores here are computed in float32
    from the same logits; with_bf16 also keeps the trainer's bf16 numbers, to measure that rounding.
    """
    import torch
    from direct_alignment import train as T
    if "loader" not in cache:
        cache["sub"], cache["loader"] = heldout(tok)
    dev = next(model.parameters()).device
    was = model.training
    model.eval()
    out = {"chosen": [], "rejected": [], "n_chosen": [], "n_rejected": []}
    if with_bf16:
        out.update(chosen_bf16=[], rejected_bf16=[])
    with torch.no_grad():
        for b in cache["loader"]:
            b = b.to(dev)
            for side in ("chosen", "rejected"):
                ids, am, rm = getattr(b, f"{side}_input_ids"), getattr(b, f"{side}_attention_mask"), getattr(b, f"{side}_response_mask")
                logits = model(input_ids=ids, attention_mask=am, use_cache=False).logits[:, :-1].float()   # (B, L-1, V) fp32
                tok_lp = torch.gather(logits, 2, ids[:, 1:, None]).squeeze(-1) - torch.logsumexp(logits, -1)   # (B, L-1)
                del logits
                out[side] += (tok_lp * rm[:, 1:]).sum(-1).cpu().tolist()
                out[f"n_{side}"] += rm[:, 1:].sum(-1).cpu().tolist()
                if with_bf16:
                    out[side + "_bf16"] += T.forward_pass(model, ids, am, rm).float().cpu().tolist()
    model.train(was)
    return out


def generate(model, tok, cache):
    """Sampled completions (temperature 0.7, top-p 0.9, the trainer's in-loop settings; seeded) for the first GEN
    held-out prompts: length, how often the cap is hit, repetition."""
    import torch
    from direct_alignment import data as D
    prompts = [cache["sub"][i]["prompt"] for i in range(GEN)]
    texts = [D.format_prompt_only(p, tok) for p in prompts]
    dev = next(model.parameters()).device
    side, tok.padding_side = tok.padding_side, "left"
    was = model.training
    model.eval()
    res = []
    # fork_rng: the seeds below must not reset the global generator, which the trainer's shuffle uses next.
    # (Runs made before this line was added all shuffled the same way whatever their seed; see the page.)
    with torch.no_grad(), torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        for i in range(0, GEN, 8):
            enc = tok(texts[i:i + 8], return_tensors="pt", padding=True, add_special_tokens=False,
                      truncation=True, max_length=512).to(dev)
            torch.manual_seed(1000 + i)
            gen = model.generate(**enc, max_new_tokens=GEN_TOKENS, do_sample=True, temperature=0.7, top_p=0.9,
                                 pad_token_id=tok.pad_token_id, use_cache=True)
            for row in gen[:, enc["input_ids"].shape[1]:].tolist():
                if tok.eos_token_id in row:
                    row = row[:row.index(tok.eos_token_id)]
                grams = [tuple(row[j:j + 4]) for j in range(len(row) - 3)]
                rep = 1 - len(set(grams)) / len(grams) if grams else 0.0      # share of repeated 4-grams
                res.append({"tokens": len(row), "capped": len(row) >= GEN_TOKENS, "rep4": rep,
                            "text": tok.decode(row, skip_special_tokens=True)[:600]})
    tok.padding_side = side
    model.train(was)
    return {"prompts": [p[:300] for p in prompts[:4]], "samples": res}


def run(name, out_dir):
    import torch
    from direct_alignment import train as T
    from direct_alignment.config import Config, load_config

    spec = RUNS[name]
    cfg = load_config(spec["config"]) if "config" in spec else Config()
    for k, v in spec["cli"].items():                  # the same override rule as train.main_cli
        setattr(cfg, k, v)
    # train.main_cli applies --model_name after Config.__post_init__ has already copied the default
    # model into ref_model_name, so the reference would stay OLMo-2-1B (with another tokenizer).
    cfg.ref_model_name = cfg.model_name

    log, cache, cap = [], {}, {}
    record = lambda d, step=None, **kw: log.append(dict({k: v for k, v in d.items() if isinstance(v, (int, float))}, step=step))
    init = T.wandb.init

    def wandb_init(*a, **k):                          # wandb.init rebinds wandb.log, so patch after it
        r = init(*a, **k)
        T.wandb.log = record
        return r
    T.wandb.init = wandb_init
    orig = T.load_model

    def load_model(*a, **k):
        model, tok = orig(*a, **k)
        cap["model"], cap["tok"] = model, tok
        t0 = time.time()
        cap["before"] = score(model, tok, cache, with_bf16=True)
        cap["gen_before"] = generate(model, tok, cache)
        cap["init"] = {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters()}   # bf16 copy of the start
        cap["eval_s"] = time.time() - t0
        return model, tok
    T.load_model = load_model

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    T.main(cfg)
    train_s = time.time() - t0 - cap["eval_s"]
    after = score(cap["model"], cap["tok"], cache)
    gen_after = generate(cap["model"], cap["tok"], cache)
    # How many bf16 weights did training move at all? An AdamW step of size ~lr is lost to rounding when it is
    # smaller than half the bf16 spacing of the weight (about |w| / 256).
    changed = total = 0
    for n, p in cap["model"].named_parameters():
        diff = p.detach().cpu() != cap["init"][n]
        changed += int(diff.sum()); total += diff.numel()
    result = dict(name=name, config={k: getattr(cfg, k) for k in ("model_name", "loss", "beta", "gamma", "learning_rate",
                  "max_samples", "max_length", "num_epochs", "batch_size", "gradient_accumulation_steps", "dataset_name", "seed", "bf16")},
                  changed_fraction=changed / total, n_params=total,
                  log=log, before=cap["before"], after=after, gen_before=cap["gen_before"], gen_after=gen_after,
                  train_seconds=round(train_s, 1), peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name + ".json"), "w") as f:
        json.dump(result, f)
    print(f"[ch08] {name}: {train_s:.0f}s, peak {result['peak_gb']} GB, {len(log)} logged steps")


def memory(out_dir):
    """Section 8.3: peak memory of DPO training steps (the trainer's own train_step and AdamW) with the
    reference model resident, against the same steps fed reference log-probs computed beforehand, with
    the reference model deleted. Same model, batches and length."""
    import gc
    import torch
    from direct_alignment import train as T
    from direct_alignment.data import create_dataloader
    from direct_alignment.loss import DPOLoss
    rows, dev = [], torch.device("cuda")
    orig_fp = T.forward_pass
    for model_name, L, B in ((MODEL, 512, 4), (MODEL, 1024, 4), ("Qwen/Qwen3-0.6B", 512, 2)):
        for cached in (False, True):
            gc.collect(); torch.cuda.empty_cache()
            policy, tok = T.load_model(model_name, dev, gradient_checkpointing=True, bf16=True)
            policy.train()                           # as train.main does; HF checkpoints activations only in train mode
            batches = list(b.to(dev) for _, b in zip(range(3), create_dataloader(UF, tok, max_samples=64, max_length=L, batch_size=B, shuffle=False)))
            ref = T.load_ref_model(model_name, dev, bf16=True)
            if cached:
                store = []
                with torch.no_grad():
                    for b in batches:
                        store += [orig_fp(ref, b.chosen_input_ids, b.chosen_attention_mask, b.chosen_response_mask),
                                  orig_fp(ref, b.rejected_input_ids, b.rejected_attention_mask, b.rejected_response_mask)]
                del ref
                ref = object()                       # train_step only passes it on to forward_pass
                T.forward_pass = lambda m, *a, **k: store.pop(0) if m is ref else orig_fp(m, *a, **k)
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            opt = torch.optim.AdamW(policy.parameters(), lr=1e-7, weight_decay=0.0)
            for b in batches:
                T.train_step(policy, ref, b, DPOLoss(0.1), opt, 1.0, 1, 0)
            T.forward_pass = orig_fp
            params = sum(p.numel() for p in policy.parameters())
            rows.append(dict(model=model_name, params=params, cached=cached, max_length=L, batch=B,
                             peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 3)))
            print(rows[-1], flush=True)
            del policy, ref, opt, batches
    with open(os.path.join(out_dir, "memory.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "--list":
        print(" ".join(RUNS))
    elif sys.argv[1] == "--memory":
        memory(sys.argv[2])
    else:
        run(sys.argv[1], sys.argv[2])
