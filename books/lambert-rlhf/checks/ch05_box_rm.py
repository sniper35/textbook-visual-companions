#!/usr/bin/env python3
"""Chapter 5, Suggested Experiments 1-3 (pp. 54-55), run against the book's own companion code at reduced size.

Runs on the box (one RTX 5080, shared with other jobs) inside a clone of github.com/natolambert/rlhf-book at
commit b0926fd (18 Nov 2026), from its code/ folder and its uv environment:

    cd rlhf-book/code
    WANDB_MODE=disabled .venv/bin/python ch05_box_rm.py bt   out.json    # Experiments 1 and 3
    WANDB_MODE=disabled .venv/bin/python ch05_box_rm.py orm  out.json    # Experiment 2, outcome model
    WANDB_MODE=disabled .venv/bin/python ch05_box_rm.py prm  out.json    # Experiment 2, process model
    WANDB_MODE=disabled .venv/bin/python ch05_box_rm.py cli  out.json    # the book's PRM command, verbatim

Each part starts from the book's YAML config (reward_models/configs/*.yaml), changes only the fields listed in
REDUCED below, calls the repository's own training function, and records every metric the trainer logs by
replacing its `log_metrics`. Experiment 3's held-out eval is `pairwise_eval` from code/ch05_examples.py
(copied next to this file), scored on 200 UltraFeedback pairs that no run trained on.
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from reward_models.base import BaseRewardModel  # noqa: E402
from reward_models.config import load_config  # noqa: E402

# The box is shared with other jobs and a full fine-tune of a 0.6B model (FP32 weights, gradients and AdamW
# state, about 13 GB here) rarely found a free card. LEAN freezes the token embeddings (155M of the 596M
# parameters; Qwen3 ties them to the output layer, which a reward head never uses) and turns on gradient
# checkpointing, which recomputes activations and does not change the result. That brings a run to about 8 GB.
LEAN = True
_orig_init = BaseRewardModel.__init__


def _lean_init(self, *a, **k):
    _orig_init(self, *a, **k)
    if LEAN:
        self.model.get_input_embeddings().weight.requires_grad_(False)
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


BaseRewardModel.__init__ = _lean_init

REDUCED = {
    # Experiment 1: the book's preference_rm.yaml is 5,000 pairs x 2 epochs; here 2,000 pairs x 1 epoch, and
    # micro-batches of 1 x 16 accumulation steps in place of 2 x 8 (the same 16 pairs per update, half the memory).
    "bt": dict(samples=2000, epochs=1, batch_size=1, grad_accum_steps=16, eval_interval=10, use_wandb=False, skip_demo=True),
    # Experiment 2: orm.yaml is 2,000 prompts x 100 rollouts at 2,048 tokens; here 200 prompts x 8 rollouts at 1,024.
    "orm": dict(samples=200, rollouts_per_prompt=8, max_length=1024, eval_interval=10, use_wandb=False, skip_demo=True),
    # A second, larger ORM run, because the first one learned only the base rate: 800 prompts x 16 rollouts.
    "orm_big": dict(samples=800, rollouts_per_prompt=16, max_length=1024, eval_interval=25, use_wandb=False, skip_demo=True),
    # Experiment 2: the book's command asks for 500 problems and 2 epochs; prm.yaml supplies the rest.
    "prm": dict(samples=500, epochs=2, eval_interval=25, use_wandb=False, skip_demo=True),
}
LR_SWEEP = [5e-6, 5e-5, 5e-4]          # Experiment 1 asks to vary lr; 5e-5 is the config's own value
HELDOUT = (5000, 5200)                   # positions in the seeded shuffle that no run trains on (runs use < 2000)


def pick_gpu():
    free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
    best = max(range(len(free)), key=lambda i: free[i])
    return best, free[best] / 2**30


def with_retry(train_fn, cfg, rows, tries=12):
    """The box is shared: on out-of-memory, free everything, wait, move to the emptiest GPU and start again."""
    import gc
    for attempt in range(tries):
        failed = None
        try:
            return train_fn(cfg)
        except torch.OutOfMemoryError as e:
            failed = str(e)[:90]
        # outside the except block, so the traceback (and the half-built model it holds) can be freed
        print(f"out of memory on cuda:{cfg.device_id} (attempt {attempt + 1}): {failed}", flush=True)
        rows.clear()
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(60)
        cfg.device_id = pick_gpu()[0]
    raise RuntimeError("no GPU had room")


def recorder(module):
    rows = []

    def log_metrics(metrics, step=None):
        rows.append({"step": step, **{k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}})

    module.log_metrics = log_metrics
    return rows


def run_bt(out):
    import reward_models.train_preference_rm as trp
    from datasets import load_dataset

    from ch05_examples import paired_difference, pairwise_eval

    res = {"commit": "b0926fd", "reduced": REDUCED["bt"], "lean": LEAN, "runs": {}}
    base = load_config("reward_models/configs/preference_rm.yaml")
    tok = trp.load_tokenizer(base.model_id)
    raw = load_dataset(base.dataset_name, split=base.dataset_split).shuffle(seed=base.seed)
    held = raw.select(range(*HELDOUT))
    pairs = []
    for ex in held:
        if isinstance(ex["chosen"], str):                       # the trainer accepts both formats; so do we
            msgs = [[{"role": "user", "content": ex["prompt"]}, {"role": "assistant", "content": ex[k]}] for k in ("chosen", "rejected")]
        else:
            msgs = [ex["chosen"], ex["rejected"]]
        c = trp.tokenize_messages(tok, msgs[0], base.max_length)
        r = trp.tokenize_messages(tok, msgs[1], base.max_length)
        if c["input_ids"] != r["input_ids"]:
            pairs.append((c, r))
    res["heldout_pairs"] = len(pairs)
    lens = torch.tensor([[len(c["input_ids"]), len(r["input_ids"])] for c, r in pairs], dtype=torch.float)
    longer = (lens[:, 0] > lens[:, 1]).float() + 0.5 * (lens[:, 0] == lens[:, 1]).float()
    res["baseline_longer_wins"] = {"accuracy": longer.mean().item(), "se": longer.std().item() / math.sqrt(len(longer))}
    print(f"held-out pairs {len(pairs)}; 'longer response wins' accuracy {longer.mean():.3f}", flush=True)

    @torch.no_grad()
    def score(model, which):
        model.eval()
        out_r = []
        for i in range(0, len(pairs), 8):
            batch = trp.collate_fn([{"chosen_ids": p[0]["input_ids"], "chosen_mask": p[0]["attention_mask"],
                                     "rejected_ids": p[1]["input_ids"], "rejected_mask": p[1]["attention_mask"]}
                                    for p in pairs[i:i + 8]], tok)
            dev = model.device
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_r.append(model.get_reward(batch[f"{which}_ids"].to(dev), batch[f"{which}_mask"].to(dev)).float().cpu())
        return torch.cat(out_r)

    corrects = {}
    settings = [("lr", lr, dict(lr=lr)) for lr in LR_SWEEP] + [("samples", 500, dict(samples=500, lr=5e-5))]
    for kind, val, upd in settings:
        name = f"{kind}={val:g}"
        cfg = load_config("reward_models/configs/preference_rm.yaml")
        for k, v in {**REDUCED["bt"], **upd}.items():
            setattr(cfg, k, v)
        gpu, free = pick_gpu()
        cfg.device_id = gpu
        rows = recorder(trp)
        t0 = time.time()
        print(f"\n=== Experiment 1: {name} on cuda:{gpu} ({free:.1f} GiB free) ===", flush=True)
        model = with_retry(trp.train_preference_rm, cfg, rows)
        secs = time.time() - t0
        ev = pairwise_eval(score(model, "chosen"), score(model, "rejected"))
        corrects[name] = ev.pop("correct")
        res["runs"][name] = {"config": {k: getattr(cfg, k) for k in ["model_id", "samples", "epochs", "lr", "batch_size",
                                                                      "grad_accum_steps", "max_length", "seed"]},
                             "seconds": secs, "log": rows, "heldout": ev}
        print(f"{name}: {secs:.0f}s; held-out accuracy {ev['accuracy']:.3f} +- {ev['se']:.3f}, margin {ev['mean_margin']:.3f}", flush=True)
        if name == "lr=5e-05":                                   # the untrained model: same weights, fresh head
            import gc; gc.collect(); torch.cuda.empty_cache()
            fresh = trp.PreferenceRewardModel(model_id=cfg.model_id, device=model.device).to(model.device)
            ev0 = pairwise_eval(score(fresh, "chosen"), score(fresh, "rejected"))
            corrects["untrained"] = ev0.pop("correct")
            res["untrained"] = ev0
            del fresh
        del model
        torch.cuda.empty_cache()
        out.write_text(json.dumps(res))
    ref = corrects["lr=5e-05"]
    res["paired_vs_default"] = {k: dict(zip(["diff", "se"], paired_difference(v, ref))) for k, v in corrects.items() if k != "lr=5e-05"}
    longer_c = longer
    res["paired_vs_default"]["longer_wins"] = dict(zip(["diff", "se"], paired_difference(longer_c, ref)))
    out.write_text(json.dumps(res))


def run_orm(out, key="orm"):
    import reward_models.train_orm as tro
    from datasets import load_dataset

    cfg = load_config("reward_models/configs/orm.yaml")
    for k, v in REDUCED[key].items():
        setattr(cfg, k, v)
    gpu, free = pick_gpu()
    cfg.device_id = gpu
    rows = recorder(tro)
    t0 = time.time()
    print(f"=== Experiment 2: ORM on cuda:{gpu} ({free:.1f} GiB free) ===", flush=True)
    model = with_retry(tro.train_orm, cfg, rows)
    res = {"commit": "b0926fd", "reduced": REDUCED[key], "seconds": time.time() - t0, "log": rows}
    # Baselines on the same validation rollouts: pick a rollout at random, and the best possible pick.
    tok = tro.load_tokenizer(cfg.model_id)
    _, val = tro.build_orm_dataset(tok, cfg)
    groups = {}
    for pid, o in zip(val["prompt_id"], val["outcome"]):
        groups.setdefault(pid, []).append(bool(o))
    res["val_rollouts"] = len(val)
    res["val_prompts"] = len(groups)
    res["val_correct_rate"] = sum(sum(g) for g in groups.values()) / len(val)
    res["random_pick_top1"] = sum(sum(g) / len(g) for g in groups.values()) / len(groups)
    res["oracle_top1"] = sum(any(g) for g in groups.values()) / len(groups)
    # Per-token probabilities along one correct and one wrong rollout of the same validation prompt (fig. 16 analogue).
    dev = model.device
    model.eval()
    traces = []
    for pid, g in groups.items():
        if any(g) and not all(g):
            idx = [i for i, p in enumerate(val["prompt_id"]) if p == pid]
            for want in (True, False):
                i = next(j for j in idx if bool(val["outcome"][j]) == want)
                ids = torch.tensor([val["input_ids"][i]], device=dev)
                lab = val["labels"][i]
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, logits = model(ids, torch.ones_like(ids))
                p = torch.sigmoid(logits[0].float()).cpu().tolist()
                comp = [k for k, v in enumerate(lab) if v != -100]
                traces.append({"correct": want, "tokens": [tok.decode([val["input_ids"][i][k]]) for k in comp],
                               "p": [p[k] for k in comp]})
            break
    res["traces"] = traces
    out.write_text(json.dumps(res))


def run_prm(out):
    import reward_models.train_prm as trm
    from torch.utils.data import DataLoader

    cfg = load_config("reward_models/configs/prm.yaml")
    for k, v in REDUCED["prm"].items():
        setattr(cfg, k, v)
    gpu, free = pick_gpu()
    cfg.device_id = gpu
    rows = recorder(trm)
    t0 = time.time()
    print(f"=== Experiment 2: PRM on cuda:{gpu} ({free:.1f} GiB free) ===", flush=True)
    model = with_retry(trm.train_prm, cfg, rows)
    res = {"commit": "b0926fd", "reduced": REDUCED["prm"], "seconds": time.time() - t0, "log": rows}
    # Per-class recall on the validation split: step accuracy alone hides a majority class.
    tok = trm.load_tokenizer(cfg.model_id)
    built = trm.build_prm_dataset(tok, dataset_name=cfg.dataset_name, split=cfg.dataset_split, limit=cfg.samples,
                                  max_steps_per_sample=cfg.max_steps, max_tokens_per_sample=cfg.max_tokens,
                                  val_ratio=cfg.val_ratio, seed=cfg.seed)          # the same split the trainer made
    conf = [[0] * 3 for _ in range(3)]
    if isinstance(built, tuple) and built[1] is not None:
        loader = DataLoader(built[1], batch_size=1, collate_fn=lambda b: trm.collate_fn(b, tok))
        model.eval()
        for batch in loader:
            batch = {k: v.to(model.device) for k, v in batch.items()}
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, logits = model(**batch)
            m = batch["labels"] != -100
            for t, p in zip(batch["labels"][m].tolist(), logits[m].argmax(-1).tolist()):
                conf[t][p] += 1
    res["confusion_true_by_pred"] = conf            # rows: true class 0 (-1), 1 (0), 2 (+1); columns: predicted
    # One test trace, scored step by step, as the repository's demo does.
    import random as _r
    _r.seed(cfg.seed)
    stream = trm._stream_prm_jsonl(trm.DEFAULT_PRM_DATASET, "test")
    target = _r.randint(0, 500)
    sample = next(item for i, item in enumerate(stream) if i == target)
    problem = trm.get_problem_text(sample).strip()
    steps, labels = trm.get_steps_and_labels(sample)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        scores = trm.score_trace(model, tok, problem, steps[:cfg.max_steps], model.device)
    res["trace"] = {"problem": problem[:400], "steps": [s[:160] for s in steps[:cfg.max_steps]],
                    "labels": labels[:cfg.max_steps], "probs": [{str(k): float(v) for k, v in s.items()} for s in scores]}
    out.write_text(json.dumps(res))


def run_cli(out):
    cmd = [sys.executable, "-m", "reward_models.train_prm", "--samples", "500", "--epochs", "2"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    res = {"command": "uv run python -m reward_models.train_prm --samples 500 --epochs 2",
           "returncode": p.returncode, "stderr_tail": p.stderr.strip().splitlines()[-3:]}
    print(json.dumps(res, indent=1))
    out.write_text(json.dumps(res))


if __name__ == "__main__":
    part, path = sys.argv[1], Path(sys.argv[2])
    torch.manual_seed(0)
    {"bt": run_bt, "orm": run_orm, "orm_big": lambda o: run_orm(o, "orm_big"), "prm": run_prm, "cli": run_cli}[part](path)
    print(f"wrote {path}", flush=True)
