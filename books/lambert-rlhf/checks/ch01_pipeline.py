#!/usr/bin/env python3
"""Chapter 1 (Introduction), Lambert, RLHF: the three-stage recipe of Section 1.3, run exactly on a toy.

    python3 books/lambert-rlhf/checks/ch01_pipeline.py

Writes data/ch01-results.json and assets/ch01-data.js (window.CH01) and prints a log; keep the log in
data/ beside it. Everything here is exact: the toy's response space is small enough (781 responses) to
enumerate, so no number on the page that comes from this script has sampling noise in it, except the
reward model, which is fitted to a seeded sample of preference pairs.

The toy (my construction, not the book's). One prompt: "Help, I have to give a presentation tomorrow
and I'm panicking." (the book's p. 9 example). A response is up to four "moves" followed by an end
token. The moves stand for whole sentences:
    A  advice      "Do one quick practice run."
    W  warmth      "That sounds really stressful, and it's normal."
    B  bluntness   "Stop overthinking it."
    L  a list item "1. Pick the two points you most want remembered."
    M  web residue "Posted by u/throwaway · 312 comments"  (what a base model appends)
    E  end of response
The policy is a lookup table of logits, one row per prefix (156 prefixes x 6 tokens), so it can
represent any distribution over responses. A hidden utility u(y) stands for what labelers would
prefer on average; the reward model never sees it, only noisy pairwise choices made with it.
"""
import itertools
import json
import math
import platform
import sys
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
TOK = ["A", "W", "B", "L", "M", "E"]
V, MOVES, END, LMAX = 6, 5, 5, 4

# ---------------------------------------------------------------- the world
PREFIXES = [p for k in range(LMAX) for p in itertools.product(range(MOVES), repeat=k)]   # 156 non-terminal prefixes
PIDX = {p: i for i, p in enumerate(PREFIXES)}
RESPONSES = [p + (END,) for k in range(LMAX) for p in itertools.product(range(MOVES), repeat=k)] + \
            list(itertools.product(range(MOVES), repeat=LMAX))                             # 781 complete responses


def counts(y):
    c = np.zeros(MOVES)
    for t in y:
        if t < MOVES:
            c[t] += 1
    return c


def utility(y):
    """Hidden labeler utility: content and warmth help once, structure helps up to two items, repetition hurts."""
    nA, nW, nB, nL, nM = counts(y)
    return (2.0 * (nA >= 1) - 0.6 * max(nA - 1, 0) + 1.5 * (nW >= 1) - 0.8 * max(nW - 1, 0)
            + 0.8 * min(nL, 2) - 0.8 * max(nL - 2, 0) - 1.0 * nB - 2.0 * nM)


C = np.array([counts(y) for y in RESPONSES])          # (781, 5) move counts per response
U = np.array([utility(y) for y in RESPONSES])         # (781,)  hidden utility
LEN = C.sum(1)                                         # number of moves


def steps_of(y):
    """(prefix index, token) for every generated token of a response."""
    return [(PIDX[tuple(y[:i])], y[i]) for i in range(len(y))]


STEPS = [steps_of(y) for y in RESPONSES]
# sparse map: response r -> its (prefix, token) pairs, as index arrays for fast log-prob sums
R_IDX = np.concatenate([[r] * len(s) for r, s in enumerate(STEPS)])
P_IDX = np.concatenate([[p for p, _ in s] for s in STEPS])
T_IDX = np.concatenate([[t for _, t in s] for s in STEPS])


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def seq_logp(logits):
    """log pi(y) for all 781 responses, from a (156, 6) logit table."""
    lp = log_softmax(logits)
    return np.bincount(R_IDX, weights=lp[P_IDX, T_IDX], minlength=len(RESPONSES))


def stats(logits, w=None, ref=None):
    lp = seq_logp(logits)
    p = np.exp(lp)
    out = {"u": float(p @ U), "len": float(p @ LEN), "pM": float(p @ (C[:, 4] > 0)), "pE0": float(p[RESPONSES.index((END,))])}
    if w is not None:
        out["r"] = float(p @ (C @ w))
    if ref is not None:
        out["kl"] = float(p @ (lp - seq_logp(ref)))
    return out, p


# ---------------------------------------------------------------- stage 0: the base model
BASE_P = np.array([0.10, 0.04, 0.08, 0.06, 0.60, 0.12])        # same next-move distribution after every prefix
BASE = np.tile(np.log(BASE_P), (len(PREFIXES), 1))

# ---------------------------------------------------------------- stage 1: instruction tuning (SFT)
DEMOS = [(0,), (0,), (0,), (0,), (2, 0), (2, 0), (0, 2), (1, 0), (0, 3), (0, 3, 3)]   # ten written answers
DEMOS = [d + (END,) for d in DEMOS]
SFT_LR, SFT_STEPS = 1.0, 60


def sft(logits, lr=SFT_LR, steps=SFT_STEPS):
    """Full-batch gradient descent on the mean per-token negative log-likelihood of the demonstrations."""
    z = logits.copy()
    pairs = [pt for d in DEMOS for pt in steps_of(d)]
    n = len(pairs)
    for _ in range(steps):
        p = np.exp(log_softmax(z))
        g = np.zeros_like(z)
        for pi, t in pairs:                              # d(-log p_t)/dz = p - onehot(t), averaged over tokens
            g[pi] += p[pi]
            g[pi, t] -= 1.0
        z -= lr * g / n
    return z, n


# ---------------------------------------------------------------- stage 2: reward model from preferences
N_PAIRS, N_TEST, RM_L2, RM_LR, RM_STEPS = 2000, 20000, 1e-3, 0.5, 4000


def sample_pairs(p, n, rng):
    a, b = rng.choice(len(RESPONSES), n, p=p), rng.choice(len(RESPONSES), n, p=p)
    pref = rng.random(n) < 1 / (1 + np.exp(-(U[a] - U[b])))        # Bradley-Terry labeler: P(a > b) = sigma(u_a - u_b)
    chosen, rejected = np.where(pref, a, b), np.where(pref, b, a)
    return chosen, rejected


def fit_rm(chosen, rejected):
    """Linear reward model r(y) = w . counts(y), Bradley-Terry loss -log sigma(r_c - r_r), full-batch GD."""
    d = C[chosen] - C[rejected]                          # (N, 5)
    w = np.zeros(MOVES)
    for _ in range(RM_STEPS):
        m = d @ w
        g = -(d * (1 / (1 + np.exp(m)))[:, None]).mean(0) + RM_L2 * w
        w -= RM_LR * g
    loss = float(np.mean(np.log1p(np.exp(-(d @ w)))))
    return w, loss


# ---------------------------------------------------------------- stage 3: RL against the reward model, with a KL penalty
def pg_grad(z, ref, w, beta):
    """Exact gradient of J = E_pi[r(y)] - beta KL(pi || ref) with respect to the logit table.

    Uses the score-function identity: grad J = E[ grad log pi(y) * (r(y) - beta (log pi(y) - log ref(y))) ]
    (the extra -beta E[grad log pi] term is zero). Exact: sums over all 781 responses.
    """
    lp, lr_ = seq_logp(z), seq_logp(ref)
    p = np.exp(lp)
    R = C @ w - beta * (lp - lr_)                        # KL-shaped return of each response
    probs = np.exp(log_softmax(z))
    g = np.zeros_like(z)
    wts = (p * R)[R_IDX]                                 # each generated token carries its response's weight
    np.add.at(g, (P_IDX, T_IDX), wts)                    # + onehot(token) ...
    np.add.at(g, P_IDX, -wts[:, None] * probs[P_IDX])    # - pi(.|prefix)
    return g


RL_LR, RL_STEPS = 0.5, 400


def rl(ref, w, beta, steps=RL_STEPS, lr=RL_LR, every=4):
    z, curve = ref.copy(), []
    for t in range(steps + 1):
        if t % every == 0:
            s, _ = stats(z, w, ref)
            curve.append([t, round(s["r"], 5), round(s["u"], 5), round(s["kl"], 5), round(s["len"], 4)])
        if t < steps:
            z += lr * pg_grad(z, ref, w, beta)
    return z, curve


def optimum(ref, w, beta):
    """Closed form of the KL-regularised optimum: pi*(y) proportional to ref(y) exp(r(y) / beta)."""
    a = seq_logp(ref) + (C @ w) / beta
    a -= a.max()
    p = np.exp(a)
    p /= p.sum()
    lp = np.log(p)
    return {"r": float(p @ (C @ w)), "u": float(p @ U), "kl": float(p @ (lp - seq_logp(ref))), "len": float(p @ LEN)}, p


def name(y):
    return "".join(TOK[t] for t in y if t != END) or "(empty)"


def top(p, k=5):
    order = np.argsort(-p)[:k]
    return [{"y": name(RESPONSES[i]), "p": round(float(p[i]), 4), "u": float(U[i])} for i in order]


def main():
    log = []
    say = lambda *a: (print(*a), log.append(" ".join(str(x) for x in a)))
    say(f"# ch01_pipeline.py  {date.today()}  numpy {np.__version__}  python {platform.python_version()}")
    say(f"responses {len(RESPONSES)}, prefixes {len(PREFIXES)}, policy parameters {len(PREFIXES) * V}")
    best = int(np.argmax(U))
    say(f"utility: best response {name(RESPONSES[best])} u = {U[best]:.2f}; range {U.min():.1f} .. {U.max():.1f}")

    # stage 0
    s0, p0 = stats(BASE)
    say(f"\n[base]  E[u] = {s0['u']:.3f}   P(any web residue M) = {s0['pM']:.3f}   mean moves = {s0['len']:.3f}")
    say("  top responses:", top(p0, 4))

    # stage 1
    SFT, ntok = sft(BASE)
    s1, p1 = stats(SFT, ref=BASE)
    say(f"\n[sft]   {len(DEMOS)} demonstrations, {ntok} tokens, {SFT_STEPS} full-batch steps, lr {SFT_LR}")
    say(f"  E[u] = {s1['u']:.3f}   P(M) = {s1['pM']:.3f}   mean moves = {s1['len']:.3f}   KL(sft || base) = {s1['kl']:.3f}")
    say("  top responses:", top(p1, 6))
    # first-move distribution, base vs sft (the stage-1 scene)
    first = lambda z: np.exp(log_softmax(z))[PIDX[()]]
    say("  first move  base:", np.round(first(BASE), 3).tolist(), " sft:", np.round(first(SFT), 3).tolist())

    # stage 2
    rng = np.random.default_rng(20261129)
    ch, rj = sample_pairs(p1, N_PAIRS, rng)
    w, rm_loss = fit_rm(ch, rj)
    tc, tr = sample_pairs(p1, N_TEST, np.random.default_rng(7))
    d = C[tc] @ w - C[tr] @ w
    acc_labels = float(np.mean(d > 0))                           # agreement with held-out noisy labels
    du = U[tc] - U[tr]
    keep = (np.abs(du) > 1e-9) & (np.abs(d) > 1e-9)
    acc_true = float(np.mean(np.sign(d[keep]) == np.sign(du[keep])))   # agreement with the hidden utility, ties dropped
    ceiling = float(np.mean(1 / (1 + np.exp(-np.abs(du)))))       # best possible agreement with noisy labels
    say(f"\n[reward model]  {N_PAIRS} pairs sampled from the SFT model, Bradley-Terry labels from u")
    say("  weights  " + "  ".join(f"{TOK[i]} {w[i]:+.3f}" for i in range(MOVES)) + f"   train loss {rm_loss:.4f}")
    say(f"  held-out {N_TEST} pairs: agrees with the noisy label {acc_labels:.3f} (ceiling {ceiling:.3f}); "
        f"with the sign of u {acc_true:.3f} on {int(keep.sum())} untied pairs")
    corr_sft = float(np.corrcoef((C @ w)[p1 > 1e-4], U[p1 > 1e-4])[0, 1])
    corr_all = float(np.corrcoef(C @ w, U)[0, 1])
    say(f"  correlation of r with u: over responses the SFT model gives > 1e-4 probability {corr_sft:.3f}; over all 781 {corr_all:.3f}")
    proxy_best = int(np.argmax(C @ w))
    say(f"  the response r likes best: {name(RESPONSES[proxy_best])}  r = {(C @ w)[proxy_best]:.2f}  u = {U[proxy_best]:.2f}")

    # stage 3
    betas = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]
    curves, finals = {}, {}
    say(f"\n[rl]  exact policy gradient on the logit table, lr {RL_LR}, {RL_STEPS} steps, KL to the SFT model")
    for b in betas:
        z, cur = rl(SFT, w, b)
        curves[str(b)] = cur
        sb, pb = stats(z, w, SFT)
        peak = max(cur, key=lambda row: row[2])
        finals[str(b)] = {"r": sb["r"], "u": sb["u"], "kl": sb["kl"], "len": sb["len"], "top": top(pb, 4),
                          "peak_u": peak[2], "peak_step": peak[0]}
        say(f"  beta {b:<5} final r {sb['r']:.3f}  u {sb['u']:.3f}  KL {sb['kl']:.3f}  moves {sb['len']:.2f}"
            f"   peak u {peak[2]:.3f} at step {peak[0]}   top {top(pb, 2)}")

    # why beta = 0 stops at ALLL: value of each first move under the final policy
    z0, _ = rl(SFT, w, 0.0)
    lp0 = seq_logp(z0); p0f = np.exp(lp0); rr = C @ w
    qfirst = {}
    for m_ in range(V):
        mask = np.array([y[0] == m_ for y in RESPONSES])
        pm = p0f[mask].sum()
        qfirst[TOK[m_]] = [float(pm), float((p0f[mask] @ rr[mask]) / pm) if pm > 0 else None]
    say("  beta 0, step 400: first move -> [probability, mean r of what follows]:",
        {k: [round(v[0], 4), round(v[1], 3)] for k, v in qfirst.items()})

    # closed-form optimum, against beta, and the convergence check
    grid = [round(x, 4) for x in np.exp(np.linspace(np.log(0.02), np.log(5.0), 41))]
    opt = []
    for b in grid:
        o, _ = optimum(SFT, w, b)
        opt.append([b, round(o["r"], 5), round(o["u"], 5), round(o["kl"], 5), round(o["len"], 4)])
    bu = max(opt, key=lambda row: row[2])
    say(f"\n[optimum]  pi* proportional to pi_sft exp(r / beta), beta from {grid[0]} to {grid[-1]}")
    say(f"  best true utility {bu[2]:.3f} at beta = {bu[0]} (r {bu[1]:.3f}, KL {bu[3]:.3f}); "
        f"at beta {grid[0]}: u {opt[0][2]:.3f}, r {opt[0][1]:.3f}; at beta {grid[-1]}: u {opt[-1][2]:.3f}")
    edge = bu[0] in (grid[0], grid[-1])
    say(f"  optimum inside the range: {not edge}")
    # two routes to the same policy: long gradient ascent against the closed form
    bchk = 0.5
    z, _ = rl(SFT, w, bchk, steps=20000, lr=2.0, every=20000)
    o, po = optimum(SFT, w, bchk)
    pz = np.exp(seq_logp(z))
    kl_gap = float(pz @ (np.log(pz) - np.log(po)))
    say(f"  beta {bchk}: 20000 exact gradient steps (lr 2) vs closed form: KL(trained || closed form) = {kl_gap:.2e}, "
        f"u {float(pz @ U):.5f} vs {o['u']:.5f}")

    # gradient check: exact score-function gradient vs finite differences, on a random logit table
    zr = SFT + 0.3 * np.random.default_rng(3).normal(size=SFT.shape)
    def J(z_):
        lp = seq_logp(z_)
        p = np.exp(lp)
        return float(p @ (C @ w) - 0.2 * p @ (lp - seq_logp(SFT)))
    g = pg_grad(zr, SFT, w, 0.2)
    idx = [(0, 0), (0, 4), (PIDX[(0,)], 1), (PIDX[(1, 0)], 3), (PIDX[(0, 3, 3)], 5)]
    h, worst = 1e-5, 0.0
    for i, j in idx:
        e = np.zeros_like(zr); e[i, j] = h
        worst = max(worst, abs((J(zr + e) - J(zr - e)) / (2 * h) - g[i, j]))
    say(f"  gradient check (5 entries, central differences): largest |difference| = {worst:.1e}")

    res = {
        "meta": {"date": str(date.today()), "numpy": np.__version__, "python": platform.python_version()},
        "tokens": TOK, "base_p": BASE_P.tolist(), "demos": [name(d) for d in DEMOS],
        "first_move": {"base": first(BASE).round(5).tolist(), "sft": first(SFT).round(5).tolist()},
        "stage": {"base": s0, "sft": s1}, "top": {"base": top(p0, 6), "sft": top(p1, 6)},
        "rm": {"w": w.round(5).tolist(), "loss": rm_loss, "acc_labels": acc_labels, "acc_true": acc_true,
               "ceiling": ceiling, "corr_sft": corr_sft, "corr_all": corr_all, "pairs": N_PAIRS, "test": N_TEST,
               "proxy_best": name(RESPONSES[proxy_best]), "proxy_best_r": float((C @ w)[proxy_best]),
               "proxy_best_u": float(U[proxy_best]), "first_pairs": [[name(RESPONSES[ch[i]]), name(RESPONSES[rj[i]])] for i in range(12)]},
        "best": {"y": name(RESPONSES[best]), "u": float(U[best])},
        "rl": {"lr": RL_LR, "steps": RL_STEPS, "curves": curves, "final": finals},
        "optimum": {"grid": opt, "best": bu, "check_beta": bchk, "check_kl": kl_gap, "fd_err": worst},
        # what the page's live widget needs to rerun stage 3 itself
        "sft_logits": SFT.round(6).tolist(),
        "pairs": {"chosen": ch.tolist(), "rejected": rj.tolist()},
        "qfirst_beta0": qfirst,
        "u_check": [float(U.sum()), float(U @ np.arange(len(U)))],
    }
    text = json.dumps(res, separators=(",", ":"))
    (HERE / "data" / "ch01-results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (HERE / "assets" / "ch01-data.js").write_text(
        "/* Generated by checks/ch01_pipeline.py from data/ch01-results.json. Do not edit. */\nwindow.CH01 = " + text + ";\n",
        encoding="utf-8")
    (HERE / "data" / f"ch01-pipeline-{date.today()}.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
