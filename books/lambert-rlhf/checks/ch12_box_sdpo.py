#!/usr/bin/env python3
"""Chapter 12, Suggested Experiments 1 and 2 (pp. 158-160), run against the book's own companion code at reduced size.

Runs on the box (RTX 5080, 16 GB, shared with other jobs) inside a clone of github.com/natolambert/rlhf-book at
commit b0926fd (18 Nov 2026), from its code/ folder and its uv environment:

    cd rlhf-book/code
    WANDB_MODE=disabled .venv/bin/python ch12_box_sdpo.py train  out.json [key=value ...]   # Experiment 1 (and 2's runs)
    WANDB_MODE=disabled .venv/bin/python ch12_box_sdpo.py probe  out.json                   # Experiment 2: num_rollouts
    WANDB_MODE=disabled .venv/bin/python ch12_box_sdpo.py topk   out.json                   # Experiment 2: kl_top_k

`train` starts from the book's distillation/configs/sdpo.yaml, changes only the fields in REDUCED (and any
key=value given on the command line), and runs the loop of the repository's `distillation.train.main` with the
repository's own functions (generate_batch, SDPOLoss, Adam, clip_grad_norm_). It records every metric the trainer
logs, and every environment score by wrapping `distillation.rollout.compute_score`, so the skipped prompts' groups
are kept too (the trainer discards them). The only addition is a retry of a step that runs out of GPU memory.

`probe` samples 16 rollouts for each of 48 prompts with the untrained model and the same sampler, and records each
group's scores: from these the chance that a group of n has no exact answer is predicted, (1 - p)^n averaged over
prompts, and compared with what subsets of n of the 16 rollouts actually show.

`topk` builds SDPO batches with the untrained model and, on the same rollouts, compares the repository's top-K
reverse KL (K kept logits + one tail bucket) with the exact reverse KL over the whole vocabulary: the loss value,
the cosine between the two gradients, and the time and peak memory of one forward and backward.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import distillation.rollout as R  # noqa: E402
import distillation.train as T  # noqa: E402
from distillation.config import load_config  # noqa: E402
from distillation.data import create_dataset  # noqa: E402
from distillation.loss import SDPOLoss, add_tail  # noqa: E402
from distillation.utils import load_model, seed_everything  # noqa: E402

# The book's sdpo.yaml: Qwen3-1.7B, 16 prompts per step, 8 rollouts, 200 steps, 512 new tokens, thinking on.
# A full fine-tune of 1.7B (bf16 weights, gradients and Adam state) does not fit beside the other jobs on a 16 GB
# card, and the README's reference run took under 20 hours on a 24 GB card. Reduced here: Qwen3-0.6B, 4 prompts per
# step, 60 steps, rollouts in chunks of 2. Everything else (task, sampler, lr 1e-6, kl_top_k 20, 8 rollouts) is the
# book's.
REDUCED = dict(model_name="Qwen/Qwen3-0.6B", prompts_per_step=4, num_steps=60, rollout_chunk=2)


def pick_gpu():
    free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
    best = max(range(len(free)), key=lambda i: free[i])
    return best, free[best] / 2**30


def config(overrides):
    cfg = load_config("distillation/configs/sdpo.yaml")
    for k, v in {**REDUCED, **overrides}.items():
        setattr(cfg, k, v)
    cfg.model_device_id, free = pick_gpu()
    print(f"GPU {cfg.model_device_id}, {free:.1f} GB free", flush=True)
    return cfg


def parse_overrides(args):
    out = {}
    for a in args:
        k, v = a.split("=", 1)
        out[k] = int(v) if v.lstrip("-").isdigit() else float(v) if v.replace(".", "", 1).replace("e-", "", 1).isdigit() else v
    return out


def dump(path, obj):
    tmp = Path(str(path) + ".partial")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def run_train(out, overrides):
    """The loop of distillation.train.main, line for line, with two additions: every metric and score is recorded,
    and an out-of-memory error (the card is shared) discards the half-done step, waits, and redoes it with the same
    weights and optimizer state. Nothing about the algorithm changes; only the random draws of a redone step do."""
    import random
    import torch.optim as optim
    from torch.nn.utils import clip_grad_norm_
    from distillation.data import build_dataloader
    from distillation.utils import get_loss_objective, resolve_device

    cfg = config(overrides)
    rec = {"config": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in vars(cfg).items()},
           "reduced": {**REDUCED, **overrides}, "steps": [], "groups": [], "samples": [], "oom_retries": 0}
    scores, step_groups = [], []
    orig_score = R.compute_score

    def score(c, ds, entry):
        sc = orig_score(c, ds, entry)
        scores.append(sc)
        if len(scores) == cfg.num_rollouts:                     # one polled prompt = one group of num_rollouts scores
            step_groups.append({"step": len(rec["steps"]), "answer": entry["answer"], "scores": [round(x, 3) for x in scores]})
            scores.clear()
        return sc

    R.compute_score = score
    seed_everything(cfg.seed)
    device = resolve_device(cfg.model_device_id, cfg.device)
    model, tokenizer = load_model(cfg.model_name, device)
    dataset = create_dataset(cfg)
    loader = build_dataloader(dataset, batch_size=cfg.prompts_per_step, shuffle=True)
    objective = get_loss_objective(cfg.loss, kl_top_k=cfg.kl_top_k, rollout_chunk=cfg.rollout_chunk).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)          # warmup_ratio is 0 in sdpo.yaml: constant lr

    def _prompt_stream():
        while True:
            for prompts in loader:
                yield from prompts

    prompts = _prompt_stream()
    t0 = time.time()
    step = 0
    while step < cfg.num_steps:
        try:
            torch.cuda.empty_cache()
            model.eval()
            max_polls = cfg.prompts_per_step * 100
            batches, polled = [], 0
            step_groups.clear()
            while len(batches) < cfg.prompts_per_step:
                if polled >= max_polls:
                    raise RuntimeError("too many polls without a correct rollout")
                batch = R.generate_batch(model, tokenizer, dataset, next(prompts), cfg)
                polled += 1
                if batch is not None:
                    batches.append(batch)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            accumulated_loss = 0.0
            for b in batches:
                accumulated_loss += objective(model, b, scale=1.0 / len(batches))
            grad_norm = clip_grad_norm_(model.parameters(), cfg.max_norm)
            optimizer.step()
        except torch.OutOfMemoryError as e:
            del e
            batches = None
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            rec["oom_retries"] += 1
            print(f"OOM at step {step}; waiting 60 s and redoing the step (retry {rec['oom_retries']})", flush=True)
            time.sleep(60)
            continue
        m = {"reward": torch.cat([b["reward"] for b in batches]).mean().item(), "loss": accumulated_loss,
             "grad_norm": float(grad_norm), "lr": cfg.lr, "skipped": polled - len(batches),
             "wall_s": round(time.time() - t0, 1), "peak_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2)}
        rec["steps"].append(m)
        rec["groups"].extend(step_groups)
        if step in (0, 1, 2) or step % 10 == 9:
            smp = random.choice(batches)["sample"]
            rec["samples"].append({"step": step, "question": smp["question"], "answer": smp["answer"], "completion": smp["completion"][-600:]})
        print(json.dumps(m), flush=True)
        dump(out, rec)
        del batches
        step += 1
    rec["done"] = True
    dump(out, rec)


def run_probe(out, n_prompts=48, n=16):
    cfg = config({"num_rollouts": n})
    seed_everything(cfg.seed)
    device = torch.device(f"cuda:{cfg.model_device_id}")
    model, tok = load_model(cfg.model_name, device)
    model.eval()
    ds = create_dataset(cfg)
    rec = {"config": {"model": cfg.model_name, "n": n, "prompts": n_prompts, "max_new_tokens": cfg.max_new_tokens,
                      "temperature": cfg.temperature, "top_p": cfg.top_p, "top_k": cfg.top_k}, "groups": []}
    scores = []
    orig_score = R.compute_score
    R.compute_score = lambda c, d, e: (scores.append(orig_score(c, d, e)), scores[-1])[1]
    t0 = time.time()
    for i in range(n_prompts):
        entry = ds[i]
        scores.clear()
        b = R.generate_batch(model, tok, ds, entry, cfg)
        lens = b["action_mask"].sum(1).tolist() if b is not None else None
        rec["groups"].append({"answer": entry["answer"], "scores": [round(x, 3) for x in scores], "lens": lens})
        print(i, entry["answer"], sum(s >= 1 for s in scores), "of", n, f"{time.time() - t0:.0f}s", flush=True)
        dump(out, rec)
    rec["done"] = True
    dump(out, rec)


class SDPOLossFP32(SDPOLoss):
    """The repository's SDPOLoss with one change: the logits are cast to float32 before top-k, logsumexp and the
    tail bucket. Used to separate the effect of truncation (kl_top_k) from the effect of bfloat16 arithmetic."""

    def _chunk_loss(self, model, batch, sl, A, denom):
        s_logits = model(input_ids=batch["s_ids"][sl], attention_mask=batch["s_mask"][sl], use_cache=False,
                         logits_to_keep=A + 1).logits[:, :-1, :].float()
        s_topk, idx = s_logits.topk(self.kl_top_k, dim=-1)
        s_logp = s_topk - s_logits.logsumexp(dim=-1, keepdim=True)
        with torch.no_grad():
            t_logits = model(input_ids=batch["t_ids"][sl], attention_mask=batch["t_mask"][sl], use_cache=False,
                             logits_to_keep=A + 1).logits[:, :-1, :].float()
            t_logp = t_logits.gather(-1, idx) - t_logits.logsumexp(dim=-1, keepdim=True)
        s_logp, t_logp = add_tail(s_logp), add_tail(t_logp)
        kl = F.kl_div(t_logp, s_logp, reduction="none", log_target=True).sum(-1)
        return (kl * batch["action_mask"][sl]).sum() / denom


def run_topk(out, n_batches=6, ks=(1, 5, 20, 100, 1000)):
    cfg = config({"num_rollouts": 4})
    seed_everything(cfg.seed)
    device = torch.device(f"cuda:{cfg.model_device_id}")
    model, tok = load_model(cfg.model_name, device)
    ds = create_dataset(cfg)
    batches, i = [], 0
    model.eval()
    while len(batches) < n_batches and i < 200:
        b = R.generate_batch(model, tok, ds, ds[i], cfg)
        i += 1
        if b is not None:
            batches.append(b)
    print(f"{len(batches)} batches with a demo after {i} prompts", flush=True)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]

    def full_loss_backward(b):
        """Exact reverse KL over the whole vocabulary, one rollout at a time (backward per rollout, like SDPOLoss)."""
        A, m = b["action_mask"].shape[1], b["action_mask"]
        denom, total = m.sum().clamp_min(1.0), 0.0
        for r in range(m.shape[0]):
            sl = slice(r, r + 1)
            s = model(input_ids=b["s_ids"][sl], attention_mask=b["s_mask"][sl], use_cache=False, logits_to_keep=A + 1).logits[:, :-1, :].float()
            with torch.no_grad():
                t = model(input_ids=b["t_ids"][sl], attention_mask=b["t_mask"][sl], use_cache=False, logits_to_keep=A + 1).logits[:, :-1, :].float()
            s_lp, t_lp = s.log_softmax(-1), t.log_softmax(-1)
            kl = (s_lp.exp() * (s_lp - t_lp)).sum(-1)        # KL(student || teacher), every token of the vocabulary
            loss = (kl * m[sl]).sum() / denom
            loss.backward()
            total += float(loss)
            del s, t, s_lp, t_lp, kl, loss
        return total

    def grad_of(fn):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        val = fn()
        torch.cuda.synchronize(device)
        el, mem = time.time() - t0, torch.cuda.max_memory_allocated(device) / 2**30
        g = [p.grad.detach().float().cpu() if p.grad is not None else None for p in params]   # kept on the CPU (2.4 GB)
        model.zero_grad(set_to_none=True)
        return val, g, el, mem

    def cos_ratio(ga, gb):
        dot = na = nb = 0.0
        for a, b in zip(ga, gb):
            if a is None or b is None:
                continue
            dot += float((a * b).sum()); na += float((a * a).sum()); nb += float((b * b).sum())
        return dot / math.sqrt(na * nb), math.sqrt(na / nb)

    rec = {"config": {"model": cfg.model_name, "batches": len(batches), "rollouts": cfg.num_rollouts, "ks": list(ks)}, "rows": []}
    for bi, b in enumerate(batches):
        vf, gf, tf, mf = grad_of(lambda: full_loss_backward(b))
        row = {"batch": bi, "tokens": int(b["action_mask"].sum()), "full": {"loss": vf, "s": tf, "gb": mf}, "k": {}}
        for k in ks:
            obj = SDPOLoss(kl_top_k=k, rollout_chunk=1)
            vk, gk, tk, mk = grad_of(lambda: obj(model, b))
            cos, ratio = cos_ratio(gk, gf)
            row["k"][str(k)] = {"loss": vk, "cos": cos, "norm_ratio": ratio, "s": tk, "gb": mk}
            del gk
            obj32 = SDPOLossFP32(kl_top_k=k, rollout_chunk=1)
            v32, g32, t32, m32 = grad_of(lambda: obj32(model, b))
            cos32, ratio32 = cos_ratio(g32, gf)
            row["k32"] = row.get("k32", {})
            row["k32"][str(k)] = {"loss": v32, "cos": cos32, "norm_ratio": ratio32, "s": t32, "gb": m32}
            del g32
        del gf
        rec["rows"].append(row)
        print(json.dumps(row), flush=True)
        dump(out, rec)
    model.zero_grad(set_to_none=True)
    rec["done"] = True
    dump(out, rec)


if __name__ == "__main__":
    mode, out = sys.argv[1], Path(sys.argv[2])
    if mode == "train":
        run_train(out, parse_overrides(sys.argv[3:]))
    elif mode == "probe":
        run_probe(out)
    elif mode == "topk":
        run_topk(out)
    else:
        raise SystemExit("mode: train | probe | topk")
