#!/usr/bin/env python3
"""Chapter 15 (Regularization), Lambert RLHF: every measured number on the companion page.

    python3 books/lambert-rlhf/checks/ch15_regularization.py            # everything, about half a minute
    python3 books/lambert-rlhf/checks/ch15_regularization.py --quick    # small sizes, to test the script

Writes data/ch15-results.json and assets/ch15-data.js (window.CH15) and prints a log; keep the log as
data/ch15-regularization-YYYY-MM-DD.txt. Seeded and deterministic. numpy only.

  A  the book's KL listing (p. 184-185) on two tiny bigram "language models": what kl_approx and kl_full
     estimate, their spread, the prompt-mask issue, and the k1/k2/k3 estimators on single tokens
  B  identities of 15.3.2: forward KL = SFT loss + constant (161); the tilted optimum (165) and
     KL(pi || pi*) = -J/beta + log Z, checked numerically on a six-completion example
  C  Figure 46 re-run: the two-mode Gaussian simulation of Chen et al. (2025), with their settings,
     plus two variants that remove one design choice each
  D  a small analogue of RL's Razor (Shenfeld et al., 2026): SFT, RL and oracle SFT on a softmax policy,
     forgetting of an old task against KL from the base policy on the new task
  E  numbers for the scenes: KL terms, the margin loss, DPO+NLL, the mode-covering fit
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
QUICK = "--quick" in sys.argv
LOG = []


def log(s=""):
    print(s)
    LOG.append(s)


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def log_softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=axis, keepdims=True))


def r4(v):
    return float(round(float(v), 4))


OUT = {"date": "2026-11-29", "numpy": np.__version__}

# =====================================================================================================
# A. The listing of 15.1.2 on bigram models
# =====================================================================================================
log("# Chapter 15 checks, " + OUT["date"] + ", numpy " + np.__version__)
log()
log("## A. The KL listing (pp. 184-185) on two bigram models")
V, L = 6, 12                      # vocabulary, generated tokens per sequence
rng = np.random.default_rng(15)
ref_logits_tab = rng.normal(0, 1.0, (V, V))                  # ref model: next-token logits given previous token
pol_logits_tab = ref_logits_tab + rng.normal(0, 0.6, (V, V))  # policy: the reference, moved by training
LP, LQ = log_softmax(pol_logits_tab), log_softmax(ref_logits_tab)   # (V, V) rows = previous token
P, Q = np.exp(LP), np.exp(LQ)
row_kl = (P * (LP - LQ)).sum(1)                              # KL(P(.|s) || Q(.|s)) for each previous token s

# exact sequence KL by dynamic programming over the distribution of the previous token
start = 0
d = np.zeros(V); d[start] = 1.0
exact = 0.0
for t in range(L):
    exact += d @ row_kl
    d = d @ P
log(f"exact KL(pi_RL || pi_ref) over {L} generated tokens: {exact:.5f}")

NSEQ = 20000 if QUICK else 200000


def sample_bigram(Pm, start_tok, n, length, g):
    toks = np.empty((n, length + 1), dtype=int); toks[:, 0] = start_tok
    for t in range(length):
        c = Pm[toks[:, t]].cumsum(1)
        toks[:, t + 1] = (g.random((n, 1)) > c).sum(1)
    return np.minimum(toks, Pm.shape[0] - 1)


g = np.random.default_rng(151)
toks = sample_bigram(P, start, NSEQ, L, g)
prev, nxt = toks[:, :-1], toks[:, 1:]
lr_tok = LP[prev, nxt] - LQ[prev, nxt]                       # per-token log-ratio, (N, L)
k1 = lr_tok.sum(1)                                           # the book's kl_approx
kfull = row_kl[prev].sum(1)                                  # the book's kl_full, one sequence at a time
ratio = np.exp(-lr_tok)                                      # Q/P per token
k3 = (ratio - 1 - np.log(ratio)).sum(1)
k2 = (0.5 * lr_tok ** 2).sum(1)
est = {}
for name, v in [("k1 = kl_approx", k1), ("kl_full", kfull), ("k3", k3), ("k2", k2)]:
    m, s = v.mean(), v.std(ddof=1)
    est[name] = {"mean": r4(m), "sd": r4(s), "se": float(f"{s / math.sqrt(len(v)):.2g}"), "neg": r4((v < 0).mean())}
    log(f"  {name:15s} mean {m:.5f}  (exact {exact:.5f}, diff {m - exact:+.5f}, se {s / math.sqrt(len(v)):.5f})  sd per sequence {s:.4f}  negative {100 * (v < 0).mean():.1f}%")
assert abs(k1.mean() - exact) < 4 * k1.std() / math.sqrt(NSEQ), "kl_approx is not unbiased?"
assert abs(kfull.mean() - exact) < 4 * kfull.std() / math.sqrt(NSEQ)
assert abs(k3.mean() - exact) < 4 * k3.std() / math.sqrt(NSEQ)
log(f"  k2 bias {k2.mean() - exact:+.5f}: biased, as expected (it estimates a different divergence)")
hist_edges = np.linspace(-4.0, 8.0, 61)
OUT["listing_seq"] = {"exact": r4(exact), "L": L, "V": V, "n": NSEQ, "est": est,
                     "edges": [r4(e) for e in hist_edges],
                     "clipped": {k: r4(((v < -4) | (v > 8)).mean()) for k, v in [("k1", k1), ("kfull", kfull), ("k3", k3)]},
                     "hist": {k: (np.histogram(np.clip(v, -3.999, 7.999), hist_edges)[0] / len(v)).round(5).tolist()
                              for k, v in [("k1", k1), ("kfull", kfull), ("k3", k3)]}}

# The prompt-mask issue: the listing gathers log-probs for every position after the first, prompt included.
PL = 6
data_tab = softmax(rng.normal(0, 1.0, (V, V)))              # the dataset's prompts follow their own statistics
g = np.random.default_rng(152)
prompts = sample_bigram(data_tab, start, NSEQ, PL - 1, g)  # (N, PL) prompt tokens
comp = np.empty((NSEQ, L + 1), dtype=int); comp[:, 0] = prompts[:, -1]
for t in range(L):
    c = P[comp[:, t]].cumsum(1)
    comp[:, t + 1] = np.minimum((g.random((NSEQ, 1)) > c).sum(1), V - 1)
full = np.concatenate([prompts, comp[:, 1:]], 1)           # (N, PL + L): what generate() returns
lr_all = LP[full[:, :-1], full[:, 1:]] - LQ[full[:, :-1], full[:, 1:]]
mask = np.zeros(PL + L - 1, bool); mask[PL - 1:] = True     # positions whose target is a generated token
unmasked, masked = lr_all.sum(1), lr_all[:, mask].sum(1)
# exact KL of the completion given the prompt, averaged over prompts: DP from the last prompt token
d = np.bincount(prompts[:, -1], minlength=V) / NSEQ
ex2 = 0.0
for t in range(L):
    ex2 += d @ row_kl
    d = d @ P
pm = lr_all[:, ~mask].sum(1)
log(f"prompt of {PL} tokens drawn from a third model, then {L} generated tokens:")
log(f"  masked (completion only) {masked.mean():.4f} +- {masked.std() / math.sqrt(NSEQ):.4f}; exact {ex2:.4f}")
log(f"  unmasked, as in the listing {unmasked.mean():.4f}: the prompt positions add {pm.mean():+.4f} +- {pm.std() / math.sqrt(NSEQ):.4f}")
OUT["prompt_mask"] = {"PL": PL, "masked": r4(masked.mean()), "unmasked": r4(unmasked.mean()), "exact": r4(ex2),
                      "prompt_part": r4(pm.mean()), "prompt_se": r4(pm.std() / math.sqrt(NSEQ))}

# Single-token estimators against distance (Schulman 2020's table, for categorical distributions)
log("single-token estimators, x ~ P over 50 outcomes, Q fixed, P = softmax(logits_Q + s * noise):")
base = np.random.default_rng(153).normal(0, 1, 50)
noise = np.random.default_rng(154).normal(0, 1, 50)
rows = []
for s in [0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0]:
    lq, lp = log_softmax(base), log_softmax(base + s * noise)
    p = np.exp(lp); kl = float((p * (lp - lq)).sum())
    lrat = lq - lp                                           # log(Q/P) for each outcome
    e1, e2, e3 = -lrat, 0.5 * lrat ** 2, np.exp(lrat) - 1 - lrat
    row = {"s": s, "kl": r4(kl)}
    for nm, e in [("k1", e1), ("k2", e2), ("k3", e3)]:
        mu = float((p * e).sum()); sd = float(math.sqrt((p * (e - mu) ** 2).sum()))
        row[nm] = {"bias": float(f"{(mu - kl) / kl:.4g}"), "sd": float(f"{sd / kl:.4g}")}
    rows.append(row)
    log(f"  s={s:<4} KL {kl:.4f} | relative bias k1 {row['k1']['bias']:+.3f} k2 {row['k2']['bias']:+.3f} k3 {row['k3']['bias']:+.3f}"
        f" | sd/KL k1 {row['k1']['sd']:.2f} k2 {row['k2']['sd']:.2f} k3 {row['k3']['sd']:.2f}")
OUT["estimators"] = rows

# The scene's worked example: 5-token vocabulary, one prompt token and three generated tokens.
log("worked example for Scene 3 (tables in the data file):")
names = ["the", "cat", "sat", "on", "mat"]
Wr = np.array([[-1.0, 1.2, -0.3, 0.1, 0.6], [0.2, -1.0, 1.4, 0.3, -0.5], [-0.4, -0.6, -1.2, 1.5, 0.2],
               [1.6, -0.2, -0.8, -1.0, 0.4], [0.0, 0.0, 0.0, 0.0, 0.0]])
Wp = Wr + np.array([[0.0, 0.8, 0.0, -0.3, 0.0], [0.0, 0.0, 0.6, 0.0, 0.2], [0.0, 0.0, 0.0, -0.9, 0.7],
                    [0.5, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
seq = [0, 1, 2, 4]                                           # "the" | "cat" "sat" "mat"
lp, lq = log_softmax(Wp[seq[:-1]]), log_softmax(Wr[seq[:-1]])   # (3, V) one row per position
tlp = lp[np.arange(3), seq[1:]]; tlq = lq[np.arange(3), seq[1:]]
klrows = (np.exp(lp) * (lp - lq)).sum(1)
OUT["listing"] = {"names": names, "seq": seq, "pol": Wp.tolist(), "ref": Wr.tolist(),
                  "logprobs": lp.round(4).tolist(), "ref_logprobs": lq.round(4).tolist(),
                  "tok": tlp.round(4).tolist(), "ref_tok": tlq.round(4).tolist(),
                  "seq_logprob": r4(tlp.sum()), "ref_seq_logprob": r4(tlq.sum()), "kl_approx": r4(tlp.sum() - tlq.sum()),
                  "kl_rows": klrows.round(4).tolist(), "kl_full": r4(klrows.sum())}
log(f"  token log-probs policy {tlp.round(4).tolist()} ref {tlq.round(4).tolist()}")
log(f"  kl_approx {tlp.sum() - tlq.sum():.4f}; kl_full (sum of per-position full KLs) {klrows.sum():.4f}")

# =====================================================================================================
# B. Identities of 15.3.2
# =====================================================================================================
log()
log("## B. Identities (161) and (162)-(165)")
pi_ref = np.array([0.40, 0.25, 0.15, 0.10, 0.06, 0.04])
r = np.array([0.20, 0.50, 0.90, 0.10, 1.00, -0.50])
beta = 0.5
w = pi_ref * np.exp(r / beta); Z = w.sum(); pistar = w / Z
Er = float(pistar @ r); KLs = float((pistar * np.log(pistar / pi_ref)).sum())
log(f"six completions, beta={beta}: Z = {Z:.4f}, pi* = {pistar.round(4).tolist()}")
log(f"  under pi*: E[r] = {Er:.4f}, KL(pi*||pi_ref) = {KLs:.4f}, J = {Er - beta * KLs:.4f}, beta log Z = {beta * math.log(Z):.4f}")
assert abs((Er - beta * KLs) - beta * math.log(Z)) < 1e-12          # the maximum of J is beta log Z
worst = 0.0
g = np.random.default_rng(155)
for _ in range(1000):
    pi = softmax(g.normal(0, 1.5, 6))
    J = pi @ r - beta * (pi * np.log(pi / pi_ref)).sum()
    lhs = (pi * np.log(pi / pistar)).sum()
    worst = max(worst, abs(lhs - (-J / beta + math.log(Z))))
    assert J <= beta * math.log(Z) + 1e-12
log(f"  KL(pi || pi*) = -J(pi)/beta + log Z for 1,000 random policies: largest residual {worst:.1e}; no policy beats pi*")
pi_ex = np.array([0.10, 0.20, 0.40, 0.05, 0.20, 0.05])
J_ex = float(pi_ex @ r - beta * (pi_ex * np.log(pi_ex / pi_ref)).sum())
OUT["tilt"] = {"pi_ref": pi_ref.tolist(), "r": r.tolist(), "beta": beta, "Z": r4(Z), "pistar": pistar.round(4).tolist(),
               "Er": r4(Er), "KL": r4(KLs), "J": r4(Er - beta * KLs), "betalogZ": r4(beta * math.log(Z)), "resid": float(f"{worst:.1e}"),
               "pi_ex": pi_ex.tolist(), "J_ex": r4(J_ex), "KL_ex_star": r4((pi_ex * np.log(pi_ex / pistar)).sum())}
log(f"  an example policy {pi_ex.tolist()}: J = {J_ex:.4f}, KL(pi||pi*) = {(pi_ex * np.log(pi_ex / pistar)).sum():.4f} = (beta log Z - J)/beta")
# (161): forward KL = -H(pi*) + NLL, on a sampled dataset
pstar = softmax(g.normal(0, 1, 8)); qth = softmax(g.normal(0, 1, 8))
H = -(pstar * np.log(pstar)).sum(); nll = -(pstar * np.log(qth)).sum()
fk = (pstar * np.log(pstar / qth)).sum()
log(f"  (161): KL(pi*||pi_theta) = {fk:.6f}; -H(pi*) + NLL = {-H + nll:.6f}")
assert abs(fk - (-H + nll)) < 1e-12

# =====================================================================================================
# C. Figure 46: the simulation of Chen et al. (2025), re-implemented
# =====================================================================================================
log()
log("## C. Figure 46: two-mode simulation (Chen, Razin, Narasimhan and Chen, 2025), their settings")
SQ2PI = math.sqrt(2 * math.pi)


def npdf(x, m, s):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * SQ2PI)


xs = np.linspace(-8, 8, 500)
TW1, TM1, TS1, TW2, TM2, TS2 = 0.75, -3.0, 1.0, 0.25, 3.5, 0.7
p1v, p2v = TW1 * npdf(xs, TM1, TS1), TW2 * npdf(xs, TM2, TS2)
A1, A2 = np.trapezoid(p1v, xs), np.trapezoid(p2v, xs)
INIT = (0.75, -3.5, 1.0, 0.5, 0.7)
ITERS, NS, SLOW, BETA_PG = 200, 1000, 0.005, 0.1


def overlaps(th):
    pi1, mu1, s1, mu2, s2 = th
    q1, q2 = pi1 * npdf(xs, mu1, s1), (1 - pi1) * npdf(xs, mu2, s2)
    return np.trapezoid(np.minimum(p1v, q1), xs) / A1, np.trapezoid(np.minimum(p2v, q2), xs) / A2


def sim(kind, lr, seed, slow=SLOW, replay=0.0):
    """kind 'fwd': SFT analogue, samples from the target's new mode (and, with replay > 0, that share from
    its old mode); 'pg': REINFORCE analogue of the paper, samples from the policy's new component with
    reward log(p_new / q_new / beta) and an importance weight. Both follow simulation/run.py of the paper."""
    g = np.random.default_rng(seed)
    pi1, mu1, s1, mu2, s2 = INIT
    o10, o20 = overlaps(INIT)
    hist = [INIT]; drop = []; gain = []
    for _ in range(ITERS):
        if kind == "fwd":
            X = g.normal(TM2, TS2, NS)
            if replay:
                old = g.random(NS) < replay
                X = np.where(old, g.normal(TM1, TS1, NS), X)
            N1, N2 = npdf(X, mu1, s1), npdf(X, mu2, s2)
            qx = pi1 * N1 + (1 - pi1) * N2 + 1e-12
            r1, r2 = pi1 * N1 / qx, (1 - pi1) * N2 / qx
            gp = -np.mean((N1 - N2) / qx)
            gm1, gm2 = -np.mean(r1 * (X - mu1) / s1 ** 2), -np.mean(r2 * (X - mu2) / s2 ** 2)
            gs1 = -np.mean(r1 * (-1 / s1 + (X - mu1) ** 2 / s1 ** 3)); gs2 = -np.mean(r2 * (-1 / s2 + (X - mu2) ** 2 / s2 ** 3))
            sgn = -1.0
        else:
            X = g.normal(mu2, s2, NS)
            q1, q2 = pi1 * npdf(X, mu1, s1), (1 - pi1) * npdf(X, mu2, s2)
            qx = q1 + q2 + 1e-12; r1 = q1 / qx
            rew = np.log(npdf(X, TM2, TS2) / q2 / BETA_PG + 1e-12)
            iw = qx / (q2 + 1e-12)
            gp = np.mean(rew * iw * (npdf(X, mu1, s1) - npdf(X, mu2, s2)) / qx)
            gm1 = np.mean(rew * iw * r1 * (X - mu1) / s1 ** 2); gm2 = np.mean(rew * iw * (1 - r1) * (X - mu2) / s2 ** 2)
            gs1 = np.mean(rew * iw * r1 * (-1 / s1 + (X - mu1) ** 2 / s1 ** 3)); gs2 = np.mean(rew * iw * (1 - r1) * (-1 / s2 + (X - mu2) ** 2 / s2 ** 3))
            sgn = 1.0
        pi1 += sgn * lr * gp * slow; mu1 += sgn * lr * gm1 * slow; s1 += sgn * lr * gs1 * slow
        mu2 += sgn * lr * gm2; s2 += sgn * lr * gs2
        pi1 = float(np.clip(pi1, 1e-3, 1 - 1e-3)); s1, s2 = max(s1, 1e-3), max(s2, 1e-3)
        hist.append((pi1, mu1, s1, mu2, s2))
        o1, o2 = overlaps(hist[-1]); drop.append(o1 - o10); gain.append(o2 - o20)
    return hist, np.array(drop), np.array(gain)


def at_gain(drop, gain, level=0.5):
    """Drop at the first iteration where the gain reaches `level` (None if it never does)."""
    k = np.flatnonzero(gain >= level)
    return (int(k[0]) + 1, float(drop[k[0]])) if len(k) else (None, None)


SEEDS = 3 if QUICK else 10
fig46 = {"x": xs[::4].round(3).tolist(), "target": (p1v + p2v)[::4].round(4).tolist(), "runs": {}}
variants = [("fwd_hi", "fwd", 0.15, {}), ("fwd_lo", "fwd", 0.01, {}), ("pg", "pg", 0.01, {}),
            ("fwd_hi_replay", "fwd", 0.15, {"replay": 0.75}), ("fwd_hi_noslow", "fwd", 0.15, {"slow": 1.0}),
            ("pg_noslow", "pg", 0.01, {"slow": 1.0})]
fig46["summary"] = {}
for key, kind, lr, kw in variants:
    finals_d, finals_g, mind, at9 = [], [], [], []
    for sd in range(SEEDS):
        hist, drop, gain = sim(kind, lr, 1000 + sd, **kw)
        finals_d.append(drop[-1]); finals_g.append(gain[-1]); mind.append(drop.min()); at9.append(at_gain(drop, gain, 0.9))
        if sd == 0 and key in ("fwd_hi", "fwd_lo", "pg"):
            snaps = {}
            for it in (0, 25, 50, 100, 200):
                pi1, mu1, s1, mu2, s2 = hist[it]
                snaps[str(it)] = {"old": (pi1 * npdf(xs, mu1, s1))[::4].round(4).tolist(),
                                  "new": ((1 - pi1) * npdf(xs, mu2, s2))[::4].round(4).tolist(),
                                  "params": [round(v, 4) for v in hist[it]], "drop": r4(drop[it - 1]) if it else 0.0,
                                  "gain": r4(gain[it - 1]) if it else 0.0}
            fig46["runs"][key] = {"lr": lr, "snaps": snaps, "drop": drop[::2].round(4).tolist(), "gain": gain[::2].round(4).tolist()}
    fd, fg = np.array(finals_d), np.array(finals_g)
    fig46["summary"][key] = {"lr": lr, "drop": r4(fd.mean()), "drop_se": r4(fd.std(ddof=1) / math.sqrt(SEEDS)),
                             "gain": r4(fg.mean()), "gain_se": r4(fg.std(ddof=1) / math.sqrt(SEEDS)), "worst": r4(np.mean(mind)),
                             "it90": None if at9[0][0] is None else int(np.mean([a[0] for a in at9])),
                             "drop90": None if any(a[0] is None for a in at9) else r4(np.mean([a[1] for a in at9])),
                             "drop90_med": None if any(a[0] is None for a in at9) else r4(np.median([a[1] for a in at9])),
                             "drop90_all": [None if a[1] is None else r4(a[1]) for a in at9],
                             "collapsed": int(sum(h < -0.5 for h in fd)), **kw}
    log(f"  {key:15s} lr {lr:<5} after {ITERS} iterations: old-mode overlap change {fd.mean():+.3f} +- {fd.std(ddof=1) / math.sqrt(SEEDS):.3f}"
        f", new-mode overlap gain {fg.mean():+.3f} +- {fg.std(ddof=1) / math.sqrt(SEEDS):.3f}   ({SEEDS} seeds) {kw if kw else ''}")
    s90 = fig46["summary"][key]
    log(f"  {'':15s} gain 0.9 first reached at iteration {s90['it90']}, old-mode change there: mean {s90['drop90']}, median {s90['drop90_med']}; runs whose old mode collapsed (change < -0.5): {s90['collapsed']} of {SEEDS}" if s90["it90"] else f"  {'':15s} gain never reaches 0.9")
OUT["fig46"] = fig46

# =====================================================================================================
# D. RL's Razor, small analogue
# =====================================================================================================
log()
log("## D. RL's Razor analogue: linear softmax policy, old task and new task share the weights")
dX, K = 12, 10
STEPS = 200 if QUICK else 600
NSEED = 2 if QUICK else 6


def razor(seed):
    g = np.random.default_rng(seed)
    mA, mB = g.normal(0, 1, dX), g.normal(0, 1, dX)
    U, Vt = g.normal(0, 1, (K, dX)), g.normal(0, 1, (K, dX))
    XA = mA + g.normal(0, 1, (3000, dX)); yA = (XA @ U.T).argmax(1)
    XB = mB + g.normal(0, 1, (2000, dX))
    S = np.argsort(-(XB @ Vt.T), 1)[:, :3]                      # three correct answers per new-task input
    Sm = np.zeros((len(XB), K), bool); Sm[np.arange(len(XB))[:, None], S] = True
    W, b = np.zeros((K, dX)), np.zeros(K)
    for _ in range(400):                                        # "pretraining": learn the old task
        p = softmax(XA @ W.T + b); p[np.arange(len(yA)), yA] -= 1
        W -= 0.5 * p.T @ XA / len(yA); b -= 0.5 * p.mean(0)
    W0, b0 = W.copy(), b.copy()
    p0B = softmax(XB @ W0.T + b0)
    lab = S[np.arange(len(XB)), g.integers(0, 3, len(XB))]     # SFT: one correct answer per input, chosen by an annotator
    oracle = p0B * Sm; oracle /= oracle.sum(1, keepdims=True)  # the KL-minimal correct policy: base restricted to S

    def metrics(W, b):
        pB, pA = softmax(XB @ W.T + b), softmax(XA @ W.T + b)
        return ((pB * Sm).sum(1).mean(), (p0B * np.log(p0B / pB)).sum(1).mean(),
                (pB * np.log(pB / p0B)).sum(1).mean(), pA[np.arange(len(yA)), yA].mean())

    out = {}
    for kind, lr in [("sft", 0.1), ("rl", 0.5), ("oracle", 0.1)]:
        W, b = W0.copy(), b0.copy(); gg = np.random.default_rng(seed + 99); tr = []
        for it in range(STEPS + 1):
            if it % 5 == 0:
                tr.append(metrics(W, b))
            pB = softmax(XB @ W.T + b)
            if kind == "sft":
                G = pB.copy(); G[np.arange(len(XB)), lab] -= 1
            elif kind == "oracle":
                G = pB - oracle
            else:                                               # REINFORCE, 8 samples per input, group-mean baseline
                c = pB.cumsum(1); a = np.minimum((gg.random((len(XB), 8, 1)) > c[:, None, :]).sum(2), K - 1)
                rew = Sm[np.arange(len(XB))[:, None], a].astype(float); A = rew - rew.mean(1, keepdims=True)
                G = np.zeros_like(pB)
                for j in range(8):
                    oh = np.zeros_like(pB); oh[np.arange(len(XB)), a[:, j]] = 1
                    G -= A[:, j:j + 1] * (oh - pB) / 8
            W -= lr * G.T @ XB / len(XB); b -= lr * G.mean(0)
        out[kind] = np.array(tr)
    return out


def interp_at(tr, level, col):
    s = tr[:, 0]
    k = np.flatnonzero(s >= level)
    if not len(k):
        return None
    k = k[0]
    if k == 0:
        return tr[0, col]
    f = (level - s[k - 1]) / (s[k] - s[k - 1])
    return tr[k - 1, col] + f * (tr[k, col] - tr[k - 1, col])


def r2_quad(x, y):
    c = np.polyfit(x, y, 2); res = y - np.polyval(c, x)
    return 1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()


runs = [razor(100 + s) for s in range(NSEED)]
level = math.floor(20 * min(min(r[k][:, 0].max() for k in r) for r in runs)) / 20
log(f"  {NSEED} random task pairs; base success on the new task {np.mean([r['sft'][0, 0] for r in runs]):.3f}; "
    f"base old-task accuracy {np.mean([r['sft'][0, 3] for r in runs]):.3f}; matched level = {level}")
match = {k: [] for k in ("sft", "rl", "oracle")}
for r in runs:
    for k in match:
        match[k].append([interp_at(r[k], level, c) for c in (3, 1, 2)])
summ = {}
for k in match:
    a = np.array(match[k], float)
    summ[k] = {"old": r4(a[:, 0].mean()), "old_se": r4(a[:, 0].std(ddof=1) / math.sqrt(NSEED)),
               "fkl": r4(a[:, 1].mean()), "rkl": r4(a[:, 2].mean())}
    log(f"  at new-task success {level}: {k:6s} old-task accuracy {a[:, 0].mean():.3f} +- {a[:, 0].std(ddof=1) / math.sqrt(NSEED):.3f}"
        f"   KL(pi0||pi) {a[:, 1].mean():.3f}   KL(pi||pi0) {a[:, 2].mean():.3f}")
dif = np.array(match["rl"], float)[:, 0] - np.array(match["sft"], float)[:, 0]
dif2 = np.array(match["oracle"], float)[:, 0] - np.array(match["rl"], float)[:, 0]
log(f"  paired: RL - SFT old-task accuracy {dif.mean():+.3f} +- {dif.std(ddof=1) / math.sqrt(NSEED):.3f}; "
    f"oracle SFT - RL {dif2.mean():+.3f} +- {dif2.std(ddof=1) / math.sqrt(NSEED):.3f}")
r2f, r2r = [], []
for r in runs:
    T = np.concatenate([r[k] for k in r]); f = T[0, 3] - T[:, 3]
    r2f.append(r2_quad(T[:, 1], f)); r2r.append(r2_quad(T[:, 2], f))
log(f"  forgetting against KL, all checkpoints of all three methods, quadratic fit per task pair:")
log(f"    R^2 with KL(pi0||pi) (the paper's measure): {np.mean(r2f):.2f} (range {min(r2f):.2f}-{max(r2f):.2f})")
log(f"    R^2 with KL(pi||pi0):                       {np.mean(r2r):.2f} (range {min(r2r):.2f}-{max(r2r):.2f})")
R0 = runs[0]
OUT["razor"] = {"level": level, "n": NSEED, "steps": STEPS, "summary": summ,
                "rl_minus_sft": r4(dif.mean()), "rl_minus_sft_se": r4(dif.std(ddof=1) / math.sqrt(NSEED)),
                "oracle_minus_rl": r4(dif2.mean()), "oracle_minus_rl_se": r4(dif2.std(ddof=1) / math.sqrt(NSEED)),
                "r2_fwd": r4(np.mean(r2f)), "r2_rev": r4(np.mean(r2r)), "r2_fwd_range": [r4(min(r2f)), r4(max(r2f))],
                "r2_rev_range": [r4(min(r2r)), r4(max(r2r))],
                "traj": {k: R0[k][::2].round(4).tolist() for k in R0}}

# =====================================================================================================
# E. Numbers for the scenes
# =====================================================================================================
log()
log("## E. Scene numbers")
Pd = np.array([0.05, 0.15, 0.70, 0.10]); Qd = np.array([0.30, 0.40, 0.05, 0.25])
tf, tr_ = Pd * np.log(Pd / Qd), Qd * np.log(Qd / Pd)
log(f"  KL terms P log P/Q {tf.round(4).tolist()} sum {tf.sum():.4f}; Q log Q/P {tr_.round(4).tolist()} sum {tr_.sum():.4f}")
OUT["klterms"] = {"P": Pd.tolist(), "Q": Qd.tolist(), "fw": tf.round(4).tolist(), "rv": tr_.round(4).tolist(),
                  "KLPQ": r4(tf.sum()), "KLQP": r4(tr_.sum())}
margins = {"small": [1, 2 / 3, 1 / 3, 0], "large": [3, 2, 1, 0]}
dl = 1.5
ml = {k: [r4(-math.log(1 / (1 + math.exp(-(dl - m))))) for m in v] for k, v in margins.items()}
log(f"  margin loss at score gap {dl}: small {ml['small']} large {ml['large']}")
OUT["margin"] = {"gap": dl, "small": ml["small"], "large": ml["large"]}
# DPO+NLL worked example: both log-probs fall, margin grows
b_, a_, n_ = 0.1, 1.0, 60
cases = [(-60.0, -62.0, -61.0, -61.0), (-66.0, -75.0, -61.0, -61.0)]   # logp_w, logp_l, ref_w, ref_l
dn = []
for lw, ll, rw, rl in cases:
    h = b_ * ((lw - rw) - (ll - rl)); dpo = math.log(1 + math.exp(-h)); nll = -lw / n_
    dn.append({"lw": lw, "ll": ll, "rw": rw, "rl": rl, "margin": r4(h), "dpo": r4(dpo), "nll": r4(nll), "total": r4(dpo + a_ * nll)})
    log(f"  DPO+NLL: log p_w {lw} log p_l {ll}: beta*margin {h:.3f}, DPO {dpo:.4f}, NLL/token {nll:.4f}, total {dpo + a_ * nll:.4f}")
OUT["dponll"] = {"beta": b_, "alpha": a_, "len": n_, "cases": dn}
# Mode covering: best single Gaussian under each KL direction for the widget's default target
xg = np.linspace(-8, 8, 801); dxg = xg[1] - xg[0]
tgt = 0.5 * npdf(xg, -2.0, 0.7) + 0.5 * npdf(xg, 2.0, 0.7); tgt /= tgt.sum() * dxg
best = {"fwd": (1e9, 0, 0), "rev": (1e9, 0, 0)}
for m in np.arange(-4, 4.001, 0.05):
    for s in np.exp(np.linspace(np.log(0.2), np.log(4), 120)):
        q = npdf(xg, m, s); q = q / (q.sum() * dxg)
        f = (tgt * np.log((tgt + 1e-300) / (q + 1e-300))).sum() * dxg
        rv = (q * np.log((q + 1e-300) / (tgt + 1e-300))).sum() * dxg
        if f < best["fwd"][0]: best["fwd"] = (f, m, s)
        if rv < best["rev"][0]: best["rev"] = (rv, m, s)
log(f"  mode covering, target 0.5 N(-2,0.7^2) + 0.5 N(2,0.7^2): forward fit mean {best['fwd'][1]:+.2f} sd {best['fwd'][2]:.2f} (KL {best['fwd'][0]:.3f});"
    f" reverse fit mean {best['rev'][1]:+.2f} sd {best['rev'][2]:.2f} (KL {best['rev'][0]:.3f})")
OUT["cover"] = {k: {"kl": r4(v[0]), "m": r4(v[1]), "s": r4(v[2])} for k, v in best.items()}
mm = (tgt * xg).sum() * dxg; ss = math.sqrt((tgt * (xg - mm) ** 2).sum() * dxg)
log(f"  forward KL to a Gaussian is moment matching: mean {mm:+.3f}, sd {ss:.4f} (analytic sqrt(0.49 + 4) = {math.sqrt(4.49):.4f}); the grid above is within its step")
OUT["cover"]["fwd_exact"] = {"m": r4(mm), "s": r4(ss)}

if not QUICK:
    text = json.dumps(OUT, separators=(",", ":"))
    (HERE / "data" / "ch15-results.json").write_text(text + "\n", encoding="utf-8")
    (HERE / "assets" / "ch15-data.js").write_text(
        "/* Generated by checks/ch15_regularization.py from data/ch15-results.json. Do not edit. */\nwindow.CH15 = " + text + ";\n",
        encoding="utf-8")
    log()
    log("wrote data/ch15-results.json and assets/ch15-data.js")
