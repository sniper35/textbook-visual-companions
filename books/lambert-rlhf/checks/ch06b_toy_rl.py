#!/usr/bin/env python3
"""Chapter 6, Suggested Experiments 1-3 (pp. 99-100), as a small analogue that runs on a laptop CPU.

The book's experiments train Qwen3-1.7B on reasoning-gym's `spell_backward` with the companion repository's
REINFORCE, RLOO and GRPO configs. This script keeps the repository's training loop and swaps the language
model for a policy small enough to train in seconds, so every config and sweep can be run with several seeds:

  * task: spell a word of 3-8 random letters backwards (3,000 words, `data.size`),
  * policy: for each output position t of a word of length n, a soft-max over which input position j to copy
    (a table of logits P[n, t, j]), plus four independent "tag" decisions (<think>, </think>, <answer>,
    </answer>). It starts out biased toward copying forwards, so it begins mostly wrong but not hopeless,
  * rewards as in the repository: correctness = fraction of characters in the right place (spell_backward
    gives partial credit), format = 0.25 per tag, total = correctness + format_weight * format,
    binary = 1 when correctness and format are both 1,
  * advantages as in the repository: REINFORCE uses the total reward, RLOO K/(K-1)(r - group mean), GRPO
    (r - group mean) / (group std + 1e-8); GRPO uses the clipped ratio with eps 0.2,
  * batching as in the repository: prompts_per_step x num_rollouts completions per rollout step, micro-batches
    of train_batch_size, an optimizer step every batch_acc micro-batches, Adam, gradient clipping at 1.0,
  * the loss is the masked mean over a completion's tokens, then the mean over the micro-batch.

Temperature divides the logits when sampling and when computing log-probabilities.
Writes data/ch06b-toy-rl.json and prints a log.

    uv run --no-project --with numpy --with torch python books/lambert-rlhf/checks/ch06b_toy_rl.py
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
torch.set_num_threads(2)
NMIN, NMAX, TAGS = 3, 10, 4
LMAX = NMAX + TAGS
QUICK = "--quick" in sys.argv

BASE = dict(loss="grpo", lr=0.02, temperature=0.6, prompts_per_step=4, num_rollouts=8, train_batch_size=2,
            batch_acc=4, max_norm=1.0, format_weight=0.5, data_size=3000, clip_eps=0.2, steps=200)
CONFIGS = {   # the repository's three matched configs (pp. 99-100): only these keys differ
    "reinforce": dict(loss="reinforce", prompts_per_step=8, num_rollouts=1),
    "rloo": dict(loss="rloo"),
    "grpo": dict(loss="grpo"),
}


def make_words(n, seed):
    g = np.random.default_rng(seed)
    lens = g.integers(NMIN, NMAX + 1, n)
    return [g.integers(0, 26, L).tolist() for L in lens]


class Policy(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        P = 0.3 * torch.randn(NMAX + 1, NMAX, NMAX, generator=g)
        for t in range(NMAX):
            P[:, t, t] += 1.5                                  # a habit of copying forwards
        self.P = torch.nn.Parameter(P)
        self.tag = torch.nn.Parameter(torch.full((TAGS,), -0.5))

    def logits(self, n):
        """(len(n), NMAX, NMAX) pointer logits with positions >= n masked out."""
        L = self.P[n]
        j = torch.arange(NMAX)
        return L.masked_fill(j[None, None, :] >= n[:, None, None], -1e9)

    def logp(self, n, choice, tags, T):
        """Per-token log-probabilities (B, LMAX) of the given completion, and its token mask."""
        lp_ptr = torch.log_softmax(self.logits(n) / T, -1).gather(-1, choice[..., None])[..., 0]   # (B, NMAX)
        lp_tag = torch.nn.functional.logsigmoid(torch.where(tags > 0, self.tag, -self.tag) / T)   # (B, TAGS)
        mask_ptr = (torch.arange(NMAX)[None, :] < n[:, None]).float()
        return torch.cat([lp_ptr * mask_ptr, lp_tag], 1), torch.cat([mask_ptr, torch.ones_like(lp_tag)], 1)

    @torch.no_grad()
    def sample(self, n, T, g):
        probs = torch.softmax(self.logits(n) / T, -1)
        choice = torch.multinomial(probs.view(-1, NMAX), 1, generator=g).view(len(n), NMAX)
        tags = (torch.rand(len(n), TAGS, generator=g) < torch.sigmoid(self.tag / T)).float()
        return choice, tags


def rewards(words, n, choice, tags, fw):
    corr = []
    for w, L, c in zip(words, n.tolist(), choice.tolist()):
        out = [w[j] for j in c[:L]]
        corr.append(sum(o == t for o, t in zip(out, w[::-1])) / L)
    corr = torch.tensor(corr)
    fmt = tags.mean(1)
    return corr + fw * fmt, corr, fmt, ((corr == 1) & (fmt == 1)).float()


def advantages(total, cfg):
    G = cfg["num_rollouts"]
    r = total.view(-1, G)                                      # (prompts, G): a prompt's group is contiguous
    if cfg["loss"] == "reinforce":
        a = r
    elif cfg["loss"] == "rloo":
        a = G / (G - 1) * (r - r.mean(1, keepdim=True))
    else:
        a = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-8)
    return a.reshape(-1)


def train(cfg, seed, log_every=0):
    cfg = dict(BASE, **cfg)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 1)
    words = make_words(cfg["data_size"], 1000 + seed)
    pol = Policy(seed)
    opt = torch.optim.Adam(pol.parameters(), lr=cfg["lr"])
    G, Pn, T = cfg["num_rollouts"], cfg["prompts_per_step"], cfg["temperature"]
    order = torch.randperm(len(words), generator=g).tolist()
    hist = {k: [] for k in ("correctness", "format", "binary", "total", "contrast", "loss", "grad_norm", "clip_frac", "samples")}
    seen = 0
    for step in range(cfg["steps"]):
        idx = [order[(step * Pn + i) % len(order)] for i in range(Pn)]
        batch = [words[i] for i in idx for _ in range(G)]
        n = torch.tensor([len(w) for w in batch])
        choice, tags = pol.sample(n, T, g)
        total, corr, fmt, binary = rewards(batch, n, choice, tags, cfg["format_weight"])
        adv = advantages(total, cfg)
        with torch.no_grad():
            old, mask = pol.logp(n, choice, tags, T)
        cg = corr.view(-1, G)
        hist["contrast"].append(float(((cg.max(1).values - cg.min(1).values) > 1e-9).float().mean()) if G > 1 else float("nan"))
        for k, v in (("correctness", corr), ("format", fmt), ("binary", binary), ("total", total)):
            hist[k].append(float(v.mean()))
        seen += len(batch)
        hist["samples"].append(seen)
        perm = torch.randperm(len(batch), generator=g)
        mb = cfg["train_batch_size"]
        losses, norms, clips = [], [], []
        opt.zero_grad()
        nmb = len(batch) // mb
        acc = 0.0
        for k in range(nmb):
            ii = perm[k * mb:(k + 1) * mb]
            new, m = pol.logp(n[ii], choice[ii], tags[ii], T)
            a = adv[ii][:, None]
            if cfg["loss"] == "grpo":
                ratio = torch.exp(new - old[ii])
                l1, l2 = ratio * a, ratio.clamp(1 - cfg["clip_eps"], 1 + cfg["clip_eps"]) * a
                per_tok = -torch.min(l1, l2)
                clips.append(float((((l2 < l1).float()) * m).sum() / m.sum()))
            else:
                per_tok = -new * a
            loss = ((per_tok * m).sum(1) / m.sum(1)).mean()
            (loss / cfg["batch_acc"]).backward()
            acc += float(loss)
            if (k + 1) % cfg["batch_acc"] == 0 or k + 1 == nmb:
                norms.append(float(torch.nn.utils.clip_grad_norm_(pol.parameters(), cfg["max_norm"])))
                opt.step()
                opt.zero_grad()
                losses.append(acc / min(cfg["batch_acc"], k % cfg["batch_acc"] + 1))
                acc = 0.0
        hist["loss"].append(losses)
        hist["grad_norm"].append(float(np.mean(norms)))
        hist["clip_frac"].append(float(np.mean(clips)) if clips else 0.0)
        if log_every and (step + 1) % log_every == 0:
            print(f"    step {step + 1:4d}  correct {np.mean(hist['correctness'][-log_every:]):.3f}  format {np.mean(hist['format'][-log_every:]):.3f}  "
                  f"contrast {np.nanmean(hist['contrast'][-log_every:]) if G > 1 else float('nan'):.2f}  clip {np.mean(hist['clip_frac'][-log_every:]):.3f}")
    return hist


def smooth(x, w=10):
    x = np.asarray(x, float)
    return [float(np.mean(x[max(0, i - w + 1):i + 1])) for i in range(len(x))]


def summarize(runs, key="correctness", last=20):
    finals = np.array([np.mean(r[key][-last:]) for r in runs])
    return float(finals.mean()), float(finals.std(ddof=1) / math.sqrt(len(finals))), finals


def main():
    t0 = time.time()
    seeds = list(range(3 if QUICK else 8))
    out = {"base": BASE, "seeds": len(seeds), "configs": {}, "sweeps": {}}
    print(f"# ch06b toy RL analogue of the suggested experiments, {len(seeds)} seeds per setting, {BASE['steps']} rollout steps")
    # Experiments 1 and 2: the three matched configs.
    for name, c in CONFIGS.items():
        print(f"\n## {name}: {dict(BASE, **c)['prompts_per_step']} prompts x {dict(BASE, **c)['num_rollouts']} rollouts per step")
        runs = [train(c, s, log_every=50 if s == 0 else 0) for s in seeds]
        m, se, finals = summarize(runs)
        loss_sd = float(np.mean([np.std([l for ls in r["loss"] for l in ls]) for r in runs]))
        out["configs"][name] = {
            "cfg": dict(BASE, **c),
            "correctness": [float(np.mean([r["correctness"][i] for r in runs])) for i in range(BASE["steps"])],
            "correctness_seeds": [smooth(r["correctness"]) for r in runs],
            "format": [float(np.mean([r["format"][i] for r in runs])) for i in range(BASE["steps"])],
            "binary": [float(np.mean([r["binary"][i] for r in runs])) for i in range(BASE["steps"])],
            "contrast": [float(np.nanmean([r["contrast"][i] for r in runs])) for i in range(BASE["steps"])],
            "loss_seed0": [l for ls in runs[0]["loss"] for l in ls],
            "clip_frac": [float(np.mean([r["clip_frac"][i] for r in runs])) for i in range(BASE["steps"])],
            "samples": runs[0]["samples"],
            "final": m, "final_se": se, "finals": finals.tolist(), "loss_sd": loss_sd,
        }
        print(f"  final correctness (mean of the last 20 steps) {m:.3f} +- {se:.3f} (se over seeds); sd of the logged loss {loss_sd:.3f}")
    # Paired differences (same seed = same words, same initial policy).
    for a_, b_ in (("grpo", "rloo"), ("grpo", "reinforce"), ("rloo", "reinforce")):
        d = np.array(out["configs"][a_]["finals"]) - np.array(out["configs"][b_]["finals"])
        out["configs"][a_][f"minus_{b_}"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))]
        print(f"  {a_} - {b_}: {d.mean():+.3f} +- {d.std(ddof=1) / math.sqrt(len(d)):.3f} (paired over seeds)")
    # Equal samples: REINFORCE sees 8 completions per step, RLOO/GRPO 32. Compare REINFORCE at step 150 with the others at the same sample count.
    for name in ("rloo", "grpo"):
        k = BASE["steps"] * 8 // 32
        v = out["configs"][name]["correctness"][k - 5:k + 5]
        out["configs"][name]["at_reinforce_samples"] = float(np.mean(v))
        print(f"  {name} at {BASE['steps'] * 8} samples (step {k}): correctness {np.mean(v):.3f}")

    # Experiment 3: sweep the contrast knobs on GRPO.
    # num_rollouts twice: with 4 prompts per step (the knob alone, so more rollouts also means more samples), and with
    # prompts_per_step = 32 / num_rollouts (32 completions per step whatever the group size).
    sweeps = {"num_rollouts": [2, 4, 8, 16], "num_rollouts_matched": [2, 4, 8, 16], "temperature": [0.2, 0.6, 1.0, 1.6],
              "format_weight": [0.0, 0.5, 2.0], "data_size": [8, 3000]}
    for knob, values in sweeps.items():
        print(f"\n## sweep {knob} (GRPO)")
        rows = []
        for v in values:
            c = {"loss": "grpo", "num_rollouts": v, "prompts_per_step": 32 // v} if knob == "num_rollouts_matched" else {"loss": "grpo", knob: v}
            runs = [train(c, s) for s in seeds]
            m, se, finals = summarize(runs)
            fm, fse, _ = summarize(runs, "format")
            first = float(np.nanmean([np.nanmean(r["contrast"][:10]) for r in runs]))
            rows.append({"v": v, "final": m, "se": se, "format": fm, "format_se": fse, "contrast_first10": first,
                         "contrast_last20": float(np.nanmean([np.nanmean(r["contrast"][-20:]) for r in runs])),
                         "correctness": smooth([float(np.mean([r["correctness"][i] for r in runs])) for i in range(BASE["steps"])], 5)})
            print(f"  {knob} = {v}: final correctness {m:.3f} +- {se:.3f}  format {fm:.3f}  contrast first 10 steps {first:.2f}, last 20 {rows[-1]['contrast_last20']:.2f}")
        out["sweeps"][knob] = rows
    # Held-out check for data_size: the policy has no word-specific parameters, so a tiny data set cannot be memorised.
    out["seconds"] = round(time.time() - t0, 1)
    print(f"\nwrote data/ch06b-toy-rl.json  ({out['seconds']} s)")
    (HERE / "data" / "ch06b-toy-rl.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
