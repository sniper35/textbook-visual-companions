#!/usr/bin/env python3
"""Chapter 6, Suggested Experiments 1-3 (pp. 99-100): the companion repository's policy-gradient runs, at reduced size.

Runs on the box, inside the companion repository's `code/` folder, so that the rollout engine, reward
functions (reasoning-gym `spell_backward`, format tags), advantage functions and losses are the
repository's own code (github.com/natolambert/rlhf-book at b0926fd, `uv sync`):

    cd rlhf-book/code
    WANDB_MODE=disabled .venv/bin/python /path/to/ch06b_box_runs.py --config policy_gradients/configs/grpo.yaml \
        --steps 30 --gpu 1 --out ch06b-grpo.json [--set num_rollouts=4 temperature=1.0 ...]

What is reduced, and why (one 16 GB RTX 5080 shared with other jobs):
  * model Qwen/Qwen3-0.6B instead of Qwen/Qwen3-1.7B (full fine-tuning of 1.7B with Adam does not fit
    beside other jobs),
  * a fixed number of rollout steps (`--steps`) instead of a pass over the whole dataset,
  * max_new_tokens as given by `--max-new-tokens` (default: the config's 512).
Everything else is the config file plus any `--set key=value` overrides.

What is recorded per rollout step (the repository's train.py only sends these to Weights & Biases;
this driver captures the same calls): avg_total, avg_correctness, avg_format, avg_binary, avg_penalty,
then per optimizer step the loss and grad_norm. In addition, for every prompt group: the correctness
of each completion, its length in tokens, and whether the group has contrast (not every completion
scored the same), which is the diagnostic Experiment 1 asks about.
"""
import argparse
import itertools
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())   # run from rlhf-book/code
os.environ.setdefault("WANDB_MODE", "disabled")

import torch  # noqa: E402

import policy_gradients.train as T  # noqa: E402
from policy_gradients.config import load_config  # noqa: E402
from policy_gradients.rollout import RolloutEngine  # noqa: E402


def parse_value(v):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()

    cfg = load_config(a.config)
    cfg.model_name = a.model
    cfg.model_device_id = cfg.ref_model_device_id = cfg.val_model_device_id = 0
    if a.max_new_tokens:
        cfg.max_new_tokens = a.max_new_tokens
    for kv in a.set:
        k, v = kv.split("=", 1)
        setattr(cfg, k, parse_value(v))
    cfg.wandb_project = None
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(a.gpu), "launch with CUDA_VISIBLE_DEVICES=<gpu>"

    rec = {"config": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in vars(cfg).items()},
           "steps": [], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    rec["config"]["data"] = cfg.data.model_dump()
    cur = {"groups": []}
    t0 = time.time()

    # Capture each prompt group's correctness and lengths.
    orig_gen = RolloutEngine._generate_experience

    def gen(self, entry):
        exp = orig_gen(self, entry)
        c = exp.rewards["correctness"].squeeze(-1).tolist()
        f = exp.rewards["format"].squeeze(-1).tolist()
        lens = exp.action_mask.sum(dim=1).tolist()
        cur["groups"].append({"correctness": [round(x, 4) for x in c], "format": f, "len": lens,
                              "contrast": len(set(round(x, 6) for x in c)) > 1})
        return exp
    RolloutEngine._generate_experience = gen

    # Stop after --steps rollout steps.
    orig_iter = RolloutEngine.__iter__
    RolloutEngine.__iter__ = lambda self: itertools.islice(orig_iter(self), a.steps)

    def log(d, *args, **kw):
        if "avg_correctness" in d:                       # one call per rollout step, before training on it
            step = {k: round(float(v), 5) for k, v in d.items() if k.startswith("avg_")}
            step["groups"] = cur["groups"]
            step["contrast_frac"] = sum(g["contrast"] for g in cur["groups"]) / max(1, len(cur["groups"]))
            step["mean_len"] = sum(sum(g["len"]) for g in cur["groups"]) / max(1, sum(len(g["len"]) for g in cur["groups"]))
            step["loss"], step["grad_norm"] = [], []
            step["t"] = round(time.time() - t0, 1)
            rec["steps"].append(step)
            cur["groups"] = []
            print(f"step {len(rec['steps']):3d}  t={step['t']:7.1f}s  correct {step['avg_correctness']:.3f}  format {step['avg_format']:.3f}  "
                  f"binary {step['avg_binary']:.3f}  contrast {step['contrast_frac']:.2f}  len {step['mean_len']:.0f}", flush=True)
        elif "loss" in d and rec["steps"]:
            rec["steps"][-1]["loss"].append(round(float(d["loss"]), 5))
            rec["steps"][-1]["grad_norm"].append(round(float(d["grad_norm"]), 5))
        with open(a.out, "w") as fh:
            json.dump(rec, fh)
    # train.py calls wandb.init(mode="disabled"), which rebinds wandb.log to a no-op run method; skip init so
    # that the log hook stays in place. (The first box attempts on 2026-11-29 lacked this line and so wrote no JSON;
    # their per-step numbers were recovered from the "Rollout Results" panels the repository prints.)
    T.wandb.init = lambda *a, **k: None
    T.wandb.log = log

    # Memory only: the repository's compute_log_probs materialises float32 log-softmax over the whole
    # vocabulary for every sequence of the batch at once (8 x ~700 x 151,936 floats = 3.4 GB). Doing the
    # same computation one sequence at a time gives identical numbers and fits beside other jobs.
    import policy_gradients.rollout as R
    import policy_gradients.utils as U
    orig_lp = U.compute_log_probs

    def chunked_log_probs(model, sequence_ids, attention_mask):
        if not model:
            return None
        return torch.cat([orig_lp(model, sequence_ids[i:i + 1], attention_mask[i:i + 1]) for i in range(sequence_ids.shape[0])])
    U.compute_log_probs = R.compute_log_probs = T.compute_log_probs = chunked_log_probs

    T.main(cfg)
    rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    rec["seconds"] = round(time.time() - t0, 1)
    with open(a.out, "w") as fh:
        json.dump(rec, fh)
    print("done", a.out, rec["seconds"], "s")


if __name__ == "__main__":
    main()
