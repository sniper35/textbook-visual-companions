#!/usr/bin/env python3
"""Chapter 7: a toy RLVR run, to measure two claims of the chapter where no real run fits on a laptop.

    python3 books/lambert-rlhf/checks/ch07_toy_rlvr.py          # under a minute; writes data/ch07-toy.json

The toy. A "model" chooses one of M = 8 solution strategies with probabilities softmax(theta); theta is shared by
every prompt, so what it learns on one prompt carries to others. Strategy j solves prompt i with probability
s_ij = sigmoid(q_j - d_i + e_ij): q_j is how good the strategy is, d_i how hard the prompt is, e_ij what is
special about this pair. The starting model prefers the worse strategies. The reward is the 0/1 verifier.
Training is the chapter's cycle (p. 104): sample G = 8 answers to each of B = 16 prompts, step towards the
answers that were correct (advantage = reward - group mean, as in Dr. GRPO), and repeat on the same 256 prompts.
The step is Adam's, as in real trainers, so a batch with fewer informative groups gives a noisier step of the
same size. Pass rates are computed exactly from theta, so evaluation has no sampling noise.

Claims measured
  A. pp. 104-105: training on a fixed set of prompts, revisited many times, raises accuracy on prompts never seen.
  B. p. 110: offline difficulty filtering (keep prompts solved 20-80% of the time in 16 samples) and online
     filtering (drop groups whose rewards all agree) against no filtering, at the same number of rollouts, the
     filter's own samples included. Two prompt mixes: "spread" (two thirds of prompts start in the 20-80% band)
     and "easy" (difficulties chosen so the starting pass rates match the measured GSM8K / Qwen3-0.6B histogram:
     about 20% in the band, 15% always solved). 24 seeds; within a seed every arm sees the same prompts (paired).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
M, G, B = 8, 8, 16
N_TRAIN, N_TEST = 256, 512
BUDGET, LR = 24_000, 0.05
SEEDS = 4 if "--quick" in sys.argv else 24
EVAL_EVERY = 1_000
MIXES = {"spread": (0.0, 1.6), "easy": None}          # (mean, sd) of the difficulty d; "easy" is calibrated below


def softmax(z):
    z = np.exp(z - z.max())
    return z / z.sum()


def world(seed, mix):
    rng = np.random.default_rng(seed)
    q = np.sort(rng.normal(0.0, 1.0, M))[::-1]                 # strategy 0 is the best on average
    mu, sd = mix
    def prompts(n):
        d = rng.normal(mu, sd, n)
        e = rng.normal(0.0, 1.0, (n, M))
        return 1 / (1 + np.exp(-(q[None, :] - d[:, None] + e)))   # s: (n, M)
    theta0 = np.linspace(-1.5, 1.5, M)                         # the starting model prefers the worse strategies
    return prompts(N_TRAIN), prompts(N_TEST), theta0


def start_stats(mix, seeds=8):
    out = []
    for sd in range(seeds):
        s, _, th = world(5000 + sd, mix)
        p = s @ softmax(th)
        out.append([np.mean((p >= 0.2) & (p <= 0.8)), np.mean(p >= 0.995), np.mean(p)])
    return np.mean(out, axis=0)


def calibrate():
    """The (mean, sd) whose starting pass rates best match GSM8K / Qwen3-0.6B: 20.3% in band, 15.4% at 100%."""
    target = np.array([0.203, 0.154])
    best = None
    for mu in np.arange(-6.0, -1.9, 0.25):
        for sd in np.arange(0.5, 3.01, 0.25):
            st = start_stats((mu, sd), seeds=3)
            err = np.abs(st[:2] - target).sum()
            if best is None or err < best[0]:
                best = (err, float(mu), float(sd))
    return best[1], best[2]


def evaluate(theta, s, k=(1, 64)):
    p = s @ softmax(theta)                                     # exact pass rate of every prompt
    return {f"pass@{kk}": float(np.mean(1 - (1 - p) ** kk)) for kk in k}


def train(s_train, s_test, theta0, rng, mode):
    theta, used, curve = theta0.copy(), 0, []
    m, v, t = np.zeros(M), np.zeros(M), 0                     # Adam state
    pool = np.arange(N_TRAIN)
    if mode == "offline":                                      # the book's recipe: N = 16 samples per prompt first
        pi = softmax(theta)
        a = rng.choice(M, (N_TRAIN, 16), p=pi)
        rate = (rng.random((N_TRAIN, 16)) < np.take_along_axis(s_train, a, 1)).mean(1)
        pool = np.flatnonzero((rate >= 0.2) & (rate <= 0.8))
        used += 16 * N_TRAIN
    kept, next_eval, steps, wasted = len(pool), 0, 0, 0
    while used < BUDGET:
        while used >= next_eval:
            curve.append([next_eval, evaluate(theta, s_test)["pass@1"]])
            next_eval += EVAL_EVERY
        pi = softmax(theta)
        grad, groups, tries = np.zeros(M), 0, 0
        while used < BUDGET and (groups < B if mode == "online" else tries < B):
            i = rng.choice(pool)
            a = rng.choice(M, G, p=pi)
            r = (rng.random(G) < s_train[i, a]).astype(float)
            used += G; tries += 1
            adv = r - r.mean()                                 # zero for every rollout when all G agree
            if not adv.any():
                wasted += G
                if mode == "online":
                    continue                                   # DAPO's dynamic sampling: sample another group
            grad += adv @ (np.eye(M)[a] - pi)                  # sum over the group of A * d log pi(a) / d theta
            groups += 1
        g = -grad / (B * G)                                    # loss gradient: averaged over the batch's rollouts
        t += 1
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        theta -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        steps += 1
    while next_eval <= BUDGET:
        curve.append([next_eval, evaluate(theta, s_test)["pass@1"]])
        next_eval += EVAL_EVERY
    return theta, curve, {"kept": kept, "steps": steps, "wasted_frac": wasted / used}


def main():
    MIXES["easy"] = calibrate()
    arms = ["none", "offline", "online"]
    se = lambda x: float(np.std(x, ddof=1) / math.sqrt(len(x)))
    res = {"setup": {"M": M, "G": G, "B": B, "train_prompts": N_TRAIN, "test_prompts": N_TEST, "budget": BUDGET, "lr": LR,
                     "optimizer": "Adam", "seeds": SEEDS, "mixes": {k: list(v) for k, v in MIXES.items()}}}
    print(f"toy RLVR: {SEEDS} seeds, budget {BUDGET:,} rollouts, G={G}, B={B}, Adam lr={LR}")
    for name, mix in MIXES.items():
        st = start_stats(mix)
        final, curves, extras, gen = {a: [] for a in arms}, {a: [] for a in arms}, {a: [] for a in arms}, []
        for seed in range(SEEDS):
            s_tr, s_te, th0 = world(1000 + seed, mix)
            for arm in arms:
                rng = np.random.default_rng(seed * 101 + 7)   # same stream start for every arm
                th, curve, ex = train(s_tr, s_te, th0, rng, arm)
                final[arm].append(curve[-1][1]); curves[arm].append([c[1] for c in curve]); extras[arm].append(ex)
                if arm == "none":
                    gen.append([evaluate(th0, s_tr)["pass@1"], evaluate(th, s_tr)["pass@1"], evaluate(th0, s_te)["pass@1"], evaluate(th, s_te)["pass@1"],
                                evaluate(th0, s_te)["pass@64"], evaluate(th, s_te)["pass@64"]])
        gen = np.array(gen)
        R = {"start": {"frac_band": float(st[0]), "frac_all": float(st[1]), "mean_pass": float(st[2])},
             "x": [c[0] for c in curve], "curves": {a: np.mean(curves[a], axis=0).round(5).tolist() for a in arms},
             "final": {}, "extras": {}}
        for a in arms:
            R["final"][a] = {"mean": float(np.mean(final[a])), "se": se(final[a])}
            if a != "none":
                d = np.array(final[a]) - np.array(final["none"])
                R["final"][a].update({"diff": float(d.mean()), "diff_se": se(d), "wins": int(np.sum(d > 0))})
            R["extras"][a] = {k: float(np.mean([e[k] for e in extras[a]])) for k in ("kept", "steps", "wasted_frac")}
        names = ["train_before", "train_after", "test_before", "test_after", "test64_before", "test64_after"]
        R["generalization"] = {n: float(gen[:, i].mean()) for i, n in enumerate(names)}
        d1, d64 = gen[:, 3] - gen[:, 2], gen[:, 5] - gen[:, 4]
        R["generalization"].update({"d_test": float(d1.mean()), "d_test_se": se(d1), "d64": float(d64.mean()), "d64_se": se(d64)})
        res[name] = R
        g = R["generalization"]
        print(f"\nmix '{name}' (difficulty mean {mix[0]:.2f}, sd {mix[1]:.2f}): at the start {100 * st[0]:.1f}% of prompts in the 20-80% band, "
              f"{100 * st[1]:.1f}% always solved, mean pass rate {st[2]:.3f}")
        print(f"  no filter: train pass@1 {g['train_before']:.3f} -> {g['train_after']:.3f}; held-out pass@1 {g['test_before']:.3f} -> {g['test_after']:.3f} "
              f"(+{g['d_test']:.3f} ± {g['d_test_se']:.3f}); held-out pass@64 {g['test64_before']:.3f} -> {g['test64_after']:.3f}")
        for a in arms:
            f, e = R["final"][a], R["extras"][a]
            extra = f"   vs none {f['diff']:+.4f} ± {f['diff_se']:.4f} (paired; better in {f['wins']} of {SEEDS} seeds)" if a != "none" else ""
            print(f"  {a:8}: held-out pass@1 {f['mean']:.4f} ± {f['se']:.4f}; pool {e['kept']:.0f} prompts; {e['steps']:.0f} steps; "
                  f"{100 * e['wasted_frac']:.1f}% of rollouts in zero-signal groups{extra}")
    out = HERE / "data" / "ch07-toy.json"
    json.dump(res, open(out, "w"), indent=1)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
