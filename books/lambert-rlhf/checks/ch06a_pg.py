#!/usr/bin/env python3
"""Lambert, RLHF, Chapter 6 sections 6.1-6.2 (policy-gradient algorithms): every number on the companion page.

    python3 books/lambert-rlhf/checks/ch06a_pg.py            # a few seconds on a laptop
    python3 books/lambert-rlhf/checks/ch06a_pg.py --quick    # fewer Monte Carlo draws, to test the script

Writes data/ch06a-results.json and assets/ch06a-data.js (window.CH06A) and prints a log; the log is kept as
data/ch06a-pg-YYYY-MM-DD.txt. Everything is seeded. Parts:

  A  the policy-gradient theorem (eq. 33-42) on a two-token toy language model, by exact enumeration and by
     central finite differences, and the variance of the estimator for the choices of Psi listed on p. 61
  B  a baseline has zero expected effect (p. 62)
  C  RLOO (eq. 49-51): unbiased; a batch-mean baseline that includes the sample itself is not
  D  eq. 62 (Dr. GRPO times G/(G-1) equals RLOO) and the GRPO numbers of Scene 8
  E  the importance-sampling identity (eq. 63) and the GSPO ratio (eq. 65)
  F  PPO with several gradient steps on one batch (Scene 6), and the six clipping regions of Fig. 23
  G  the value-function listing of pp. 71-72 on the example of Scene 7
  H  measured: how well one batch's update points along the true gradient, for each advantage estimator
  I  exact per-prompt weight of GRPO / Dr. GRPO / RLOO as a function of the prompt's success rate
"""
import itertools
import json
import math
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
QUICK = "--quick" in sys.argv
OUT = {}


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def head(s):
    print("\n## " + s)


# ----------------------------------------------------------------------------------------------- A
head("A. Policy-gradient theorem on a two-token toy LM (vocab 3, length 2): exact enumeration")
rng = np.random.default_rng(6)
V = 3
th1 = rng.normal(0, 1, V)              # logits of token 1 (state s0 = the prompt)
th2 = rng.normal(0, 1, (V, V))         # logits of token 2 given token 1 (state s1 = prompt + token 1)
r1 = rng.normal(0, 1, V)               # per-token reward after token 1
r2 = rng.normal(0, 1, (V, V))          # per-token reward after token 2 (the end of the episode)


def flat(t1, t2):
    return np.concatenate([t1, t2.ravel()])


def unflat(w):
    return w[:V], w[V:].reshape(V, V)


def J_of(w):
    t1, t2 = unflat(w)
    p1, p2 = softmax(t1), softmax(t2)
    return sum(p1[a] * p2[a, b] * (r1[a] + r2[a, b]) for a in range(V) for b in range(V))


w0 = flat(th1, th2)
P = w0.size
fd = np.array([(J_of(w0 + 1e-6 * e) - J_of(w0 - 1e-6 * e)) / 2e-6 for e in np.eye(P)])
p1, p2 = softmax(th1), softmax(th2)


def grad_logpi(a, b):
    """(grad log pi(a|s0), grad log pi(b|s1)) as flat vectors."""
    g1 = np.zeros(P)
    g1[:V] = np.eye(V)[a] - p1
    g2 = np.zeros(P)
    blk = np.zeros((V, V))
    blk[a] = np.eye(V)[b] - p2[a]
    g2[V:] = blk.ravel()
    return g1, g2


Vs1 = np.array([(p2[a] * r2[a]).sum() for a in range(V)])     # V(s1) = E[r2 | a]
Q0 = r1 + Vs1                                                  # Q(s0, a)
V0 = (p1 * Q0).sum()                                           # V(s0) = J
psi_names = {
    "R": "R(τ), the total reward (eq. 41)",
    "G": "G_t, reward from t on",
    "G-V": "G_t − V(s_t), with a baseline",
    "A": "A(s_t, a_t) = Q − V, the true advantage",
}
stats = {k: [np.zeros(P), 0.0] for k in psi_names}
for a, b in itertools.product(range(V), range(V)):
    pr = p1[a] * p2[a, b]
    g1, g2 = grad_logpi(a, b)
    R = r1[a] + r2[a, b]
    est = {
        "R": R * (g1 + g2),
        "G": R * g1 + r2[a, b] * g2,
        "G-V": (R - V0) * g1 + (r2[a, b] - Vs1[a]) * g2,
        "A": (Q0[a] - V0) * g1 + (r2[a, b] - Vs1[a]) * g2,
    }
    for k, e in est.items():
        stats[k][0] += pr * e
        stats[k][1] += pr * float(e @ e)
gnorm2 = float(fd @ fd)
psi_rows = []
print(f"|grad J| = {math.sqrt(gnorm2):.4f}   (central differences, h = 1e-6)")
print(f"{'Psi':42s} {'max |E[g_hat] - grad J|':>24s} {'total variance':>15s} {'variance / |grad J|^2':>22s}")
for k, name in psi_names.items():
    mean, m2 = stats[k]
    var = m2 - float(mean @ mean)
    err = float(np.abs(mean - fd).max())
    psi_rows.append({"key": k, "name": name, "err": err, "var": var, "rel": var / gnorm2})
    print(f"{name:42s} {err:24.1e} {var:15.4f} {var / gnorm2:22.2f}")
# Reward-to-go drops the term r1 * grad log pi(token 2), which has mean zero. Dropping it lowers the variance
# only if it is not negatively correlated with what remains: Var(X + Y) - Var(X) = Var(Y) + 2 Cov(X, Y).
varY = covXY = 0.0
for a, b_ in itertools.product(range(V), range(V)):
    pr = p1[a] * p2[a, b_]
    g1, g2 = grad_logpi(a, b_)
    X = (r1[a] + r2[a, b_]) * g1 + r2[a, b_] * g2
    Y = r1[a] * g2
    varY += pr * float(Y @ Y)
    covXY += pr * float(X @ Y)
print(f"dropped term Y = r1 * grad log pi(token 2): Var(Y) = {varY:.4f}, Cov(rest, Y) = {covXY:.4f}; "
      f"Var(R-estimator) - Var(G-estimator) = Var(Y) + 2 Cov = {varY + 2 * covXY:.4f}")
OUT["psi"] = {"rows": psi_rows, "gnorm": math.sqrt(gnorm2), "varY": varY, "covXY": covXY}

# Monte Carlo: average of N single-trajectory estimates with Psi = R(tau)
mc = []
rng_mc = np.random.default_rng(61)
seqs = list(itertools.product(range(V), range(V)))
probs = np.array([p1[a] * p2[a, b] for a, b in seqs])
est_R = np.array([(r1[a] + r2[a, b]) * sum(grad_logpi(a, b)) for a, b in seqs])
for N in (10, 100, 1000, 10000):
    reps = 200
    idx = rng_mc.choice(len(seqs), size=(reps, N), p=probs)
    means = est_R[idx].mean(axis=1)
    rms = float(np.sqrt(((means - fd) ** 2).sum(axis=1).mean()))
    mc.append({"N": N, "rms": rms})
    print(f"Monte Carlo, Psi = R(tau), N = {N:6d}: rms error of the averaged estimate {rms:.4f}  (x sqrt(N) = {rms * math.sqrt(N):.3f})")
OUT["mc"] = mc

# ----------------------------------------------------------------------------------------------- B
head("B. A baseline has zero expected effect: E_a[b * grad log pi(a|s)] = 0")
b = 3.7
zero = sum(p1[a] * b * (np.eye(V)[a] - p1) for a in range(V))
print(f"b = {b}: |E[b grad log pi]|_max = {np.abs(zero).max():.1e}")
OUT["baseline_zero"] = float(np.abs(zero).max())

# ----------------------------------------------------------------------------------------------- C
head("C. RLOO (eq. 49-51): exact expectation over all K-tuples of completions")
logits = np.array([0.6, 0.1, -0.2, -0.9])
Rk = np.array([1.0, 0.3, 0.0, 0.5])
pi = softmax(logits)
g_true = sum(pi[k] * Rk[k] * (np.eye(4)[k] - pi) for k in range(4))
K = 3
res = {"none": np.zeros(4), "mean_incl_self": np.zeros(4), "rloo": np.zeros(4)}
eq51 = 0.0
for tup in itertools.product(range(4), repeat=K):
    pr = np.prod(pi[list(tup)])
    r = Rk[list(tup)]
    gl = np.array([np.eye(4)[k] - pi for k in tup])
    loo = (r.sum() - r) / (K - 1)
    eq51 = max(eq51, float(np.abs((r - loo) - K / (K - 1) * (r - r.mean())).max()))
    for name, adv in (("none", r), ("mean_incl_self", r - r.mean()), ("rloo", r - loo)):
        res[name] += pr * (adv[:, None] * gl).mean(axis=0)
rloo_rows = {}
for name, e in res.items():
    ratio = float(e @ g_true / (g_true @ g_true))
    err = float(np.abs(e - g_true).max())
    rloo_rows[name] = {"ratio": ratio, "err": err}
    print(f"{name:16s} E[estimate] = {ratio:.6f} x grad J, max |E - grad J| = {err:.1e}")
print(f"predicted ratio for the batch mean that includes the sample: (K-1)/K = {(K - 1) / K:.6f}")
print(f"eq. 51 (K/(K-1) (R - mean) equals R - leave-one-out mean): largest difference {eq51:.1e}")
OUT["rloo"] = {"K": K, "rows": rloo_rows, "eq51": eq51}

ex = np.array([0.8, 0.2, 0.5, 0.9])
loo = (ex.sum() - ex) / 3
OUT["rloo_scene"] = {"R": ex.tolist(), "loo": loo.tolist(), "adv": (ex - loo).tolist(), "mean": float(ex.mean())}
print("Scene 5 example: R =", ex, " leave-one-out baselines =", np.round(loo, 4), " advantages =", np.round(ex - loo, 4))

# ----------------------------------------------------------------------------------------------- D
head("D. eq. 62: G/(G-1) x (r_i - mean) = r_i - mean of the others; GRPO numbers")
worst = 0.0
for G in (2, 3, 4, 8, 16, 64):
    r = np.random.default_rng(G).random(G)
    dr = r - r.mean()
    rl = r - (r.sum() - r) / (G - 1)
    worst = max(worst, float(np.abs(G / (G - 1) * dr - rl).max()))
print(f"largest difference over G in (2, 3, 4, 8, 16, 64): {worst:.1e}")
OUT["eq62"] = worst


def grpo_adv(r, eps=1e-4):
    return (r - r.mean()) / (r.std(ddof=1) + eps)


scene8 = {}
for name, r in (("two of six", np.array([1, 0, 0, 1, 0, 0.0])), ("one of six", np.array([0, 0, 1, 0, 0, 0.0]))):
    g, d, l = grpo_adv(r, 0), r - r.mean(), r - (r.sum() - r) / (len(r) - 1)
    scene8[name] = {"r": r.tolist(), "mean": float(r.mean()), "std": float(r.std(ddof=1)), "grpo": g.tolist(), "dr": d.tolist(), "rloo": l.tolist()}
    print(f"{name}: mean {r.mean():.4f} std(ddof=1) {r.std(ddof=1):.4f}  GRPO {np.round(g, 4)}  Dr.GRPO {np.round(d, 4)}  RLOO {np.round(l, 4)}")
OUT["grpo_scene"] = scene8

# ----------------------------------------------------------------------------------------------- E
head("E. Importance sampling (eq. 63) and the GSPO ratio (eq. 65)")
p = softmax(np.array([0.3, 1.1, -0.4, 0.0, 0.7]))
q = softmax(np.array([0.5, 0.6, 0.1, -0.3, 0.9]))
f = np.array([2.0, -1.0, 0.5, 3.0, 1.5])
ex_p, ex_q = float((p * f).sum()), float((q * f * p / q).sum())
rs = np.random.default_rng(63)
xs = rs.choice(5, size=200000, p=q)
mc_is = float((f[xs] * p[xs] / q[xs]).mean())
print(f"E_p[f] = {ex_p:.6f}; E_q[f p/q] = {ex_q:.6f} (exact), {mc_is:.4f} (200,000 samples from q)")
tok = np.array([1.05, 0.97, 1.31, 0.92, 1.02, 0.74])
geo = float(np.exp(np.log(tok).mean()))
print(f"Scene 9 token ratios {tok.tolist()}: product {tok.prod():.4f}, product^(1/6) {tok.prod() ** (1 / 6):.4f}, exp(mean log) {geo:.4f}")
OUT["is"] = {"exact_p": ex_p, "exact_q": ex_q, "mc": mc_is}
OUT["gspo_scene"] = {"ratios": tok.tolist(), "product": float(tok.prod()), "geo": geo}

# ----------------------------------------------------------------------------------------------- F
head("F. PPO: several gradient steps on one batch (Scene 6)")
pi_old_logits = np.log(np.array([0.4, 0.3, 0.2, 0.1]))
batch = [(2, +1.0), (0, -1.0)]          # (completion, advantage)
eps, lr, steps = 0.2, 0.2, 4
th = pi_old_logits.copy()
pold = softmax(pi_old_logits)
trace = []
for it in range(steps + 1):
    pnow = softmax(th)
    rho = [float(pnow[a] / pold[a]) for a, _ in batch]
    active = []
    grad = np.zeros(4)
    for (a, A), rr in zip(batch, rho):
        clipped = (A > 0 and rr > 1 + eps) or (A < 0 and rr < 1 - eps)
        active.append(not clipped)
        if not clipped:                  # d/dtheta (rho A) = rho A grad log pi(a)
            grad += rr * A * (np.eye(4)[a] - pnow) / len(batch)
    obj = sum(min(rr * A, float(np.clip(rr, 1 - eps, 1 + eps)) * A) for (a, A), rr in zip(batch, rho)) / len(batch)
    trace.append({"pi": pnow.tolist(), "rho": rho, "active": active, "obj": obj})
    print(f"step {it}: pi = {np.round(pnow, 4)}  rho = {np.round(rho, 4)}  gradient flows: {active}  objective {obj:.4f}")
    th = th + lr * grad
OUT["ppo_scene"] = {"pi_old": pold.tolist(), "batch": batch, "eps": eps, "lr": lr, "trace": trace}

# The six regions of Fig. 23, by central differences of the clipped objective in rho
regions = []
for A in (1.0, -1.0):
    for rho in (0.6, 1.0, 1.4):
        obj = lambda x: min(x * A, float(np.clip(x, 1 - eps, 1 + eps)) * A)
        d = (obj(rho + 1e-6) - obj(rho - 1e-6)) / 2e-6
        regions.append({"A": A, "rho": rho, "obj": obj(rho), "dobj": d})
        print(f"A = {A:+.0f}, rho = {rho}: objective {obj(rho):+.3f}, d objective / d rho = {d:+.3f}")
OUT["regions"] = regions

# ----------------------------------------------------------------------------------------------- G
head("G. The value-function listing (pp. 71-72) on Scene 7's example")
L = 8
mask = np.array([0, 0, 1, 1, 1, 1, 1, 1.0])
done = np.array([0, 0, 0, 0, 0, 0, 0, 1.0])
kl = np.array([0, 0, 0.02, 0.01, 0.03, 0.0, 0.01, 0.02])
Rfinal, beta = 0.73, 1.0
rew = -beta * kl * mask
rew[-1] += Rfinal
ret = np.zeros(L)
run = 0.0
for t in reversed(range(L)):
    run = rew[t] + 1.0 * (1 - done[t]) * run
    ret[t] = run
values = np.array([0.30, 0.38, 0.45, 0.55, 0.62, 0.68, 0.71, 0.73])
old_values = np.array([0.30, 0.36, 0.60, 0.42, 0.63, 0.66, 0.70, 0.70])
eps_v = 0.1
v_clip = np.clip(values, old_values - eps_v, old_values + eps_v)
vf_u, vf_c = 0.5 * (values - ret) ** 2, 0.5 * (v_clip - ret) ** 2
vf_tok = np.maximum(vf_u, vf_c)
value_loss = float((vf_tok * mask).sum() / mask.sum())
adv = ret - values
for name, arr in (("rewards", rew), ("returns", ret), ("values", values), ("old_values", old_values), ("v_clip", v_clip),
                  ("vf_unclipped", vf_u), ("vf_clipped", vf_c), ("vf_loss_tok", vf_tok), ("advantages", adv)):
    print(f"{name:13s} {np.round(arr, 4).tolist()}")
print(f"value_loss = {value_loss:.6f}")
OUT["value_scene"] = {"mask": mask.tolist(), "done": done.tolist(), "kl": kl.tolist(), "R": Rfinal, "rewards": rew.tolist(),
                      "returns": ret.tolist(), "values": values.tolist(), "old_values": old_values.tolist(), "eps_v": eps_v,
                      "v_clip": v_clip.tolist(), "vf_unclipped": vf_u.tolist(), "vf_clipped": vf_c.tolist(),
                      "vf_loss_tok": vf_tok.tolist(), "value_loss": value_loss, "advantages": adv.tolist()}

# ----------------------------------------------------------------------------------------------- H
head("H. Measured: cosine between one batch's update and the true gradient, 16 prompts x 8 answers")
NP, NV = 16, 8
DRAWS = 600 if QUICK else 4000
Gs = [2, 4, 8, 16, 32, 64]
schemes = ["none", "rloo", "dr_grpo", "grpo"]
rb = np.random.default_rng(16)
# batch 1, reward-model scores: every answer has a fixed score in [0, 1]; random logits
R_rm = rb.random((NP, NV))
L_rm = rb.normal(0, 1, (NP, NV))
# batch 2, a verifier: 3 of the 8 answers are correct (reward 1); prompts range from hard to easy
pc = np.linspace(0.03, 0.97, NP)
R_vf = np.zeros((NP, NV))
R_vf[:, :3] = 1.0
L_vf = np.zeros((NP, NV))
L_vf[:, :3] = np.log(pc * (NV - 3) / (3 * (1 - pc)))[:, None]     # gives P(correct) = pc exactly
COS = {}
for bname, R, LG in (("scores", R_rm, L_rm), ("verifier", R_vf, L_vf)):
    PI = softmax(LG)
    gt = (PI * (R - (PI * R).sum(1, keepdims=True)) / NP).ravel()   # exact gradient of mean expected reward wrt logits
    cos = {s: [] for s in schemes}
    cos_se = {s: [] for s in schemes}
    rel_mse = {"none": [], "rloo": []}
    zero_frac, paired = [], []
    rs = np.random.default_rng(2026)
    for G in Gs:
        Cc = {s: [] for s in schemes}
        E2 = {s: [] for s in rel_mse}
        zf = []
        for _ in range(DRAWS // 200):                                  # chunks of 200 draws keep memory small
            a = (rs.random((200, NP, G, 1)) > PI.cumsum(axis=1)[None, :, None, :]).sum(-1)
            a = np.minimum(a, NV - 1)                                  # sampled answers (D, NP, G)
            r = R[np.arange(NP)[None, :, None], a]                     # their rewards (D, NP, G)
            m = r.mean(-1, keepdims=True)
            sd = r.std(-1, ddof=1, keepdims=True)
            adv = {"none": r, "rloo": r - (r.sum(-1, keepdims=True) - r) / (G - 1), "dr_grpo": r - m,
                   "grpo": (r - m) / (sd + 1e-4)}
            oh = np.eye(NV)[a]                                         # (D, NP, G, NV)
            zf.append(float((sd[..., 0] == 0).mean()))
            for s in schemes:
                gh = ((adv[s][..., None] * (oh - PI[None, :, None, :])).sum(2) / (NP * G)).reshape(200, -1)
                nrm = np.linalg.norm(gh, axis=1)
                Cc[s].append(np.where(nrm > 0, gh @ gt / np.where(nrm > 0, nrm, 1) / np.linalg.norm(gt), 0.0))
                if s in E2:
                    E2[s].append(((gh - gt) ** 2).sum(1) / (gt @ gt))
        zero_frac.append(float(np.mean(zf)))
        for s in schemes:
            c = np.concatenate(Cc[s])
            cos[s].append(float(c.mean()))
            cos_se[s].append(float(c.std(ddof=1) / math.sqrt(c.size)))
        for s in E2:
            rel_mse[s].append(float(np.concatenate(E2[s]).mean()))
        d = np.concatenate(Cc["grpo"]) - np.concatenate(Cc["rloo"])     # paired: the same draws
        d2 = np.concatenate(Cc["rloo"]) - np.concatenate(Cc["none"])
        paired.append({"G": G, "grpo_minus_rloo": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(d.size)),
                       "rloo_minus_none": float(d2.mean()), "se2": float(d2.std(ddof=1) / math.sqrt(d2.size))})
        print(f"[{bname}] G = {G:2d}: cosine none {cos['none'][-1]:.3f}  RLOO {cos['rloo'][-1]:.3f}  Dr.GRPO {cos['dr_grpo'][-1]:.3f}  "
              f"GRPO {cos['grpo'][-1]:.3f} (s.e. <= {max(cos_se[s][-1] for s in schemes):.3f}); all-equal groups {100 * zero_frac[-1]:.1f}%; "
              f"rel. MSE none {rel_mse['none'][-1]:.2f} RLOO {rel_mse['rloo'][-1]:.2f}; paired GRPO-RLOO {paired[-1]['grpo_minus_rloo']:+.4f} "
              f"+- {paired[-1]['se']:.4f}, RLOO-none {paired[-1]['rloo_minus_none']:+.4f} +- {paired[-1]['se2']:.4f}")
    COS[bname] = {"cos": cos, "se": cos_se, "zero_frac": zero_frac, "rel_mse": rel_mse, "paired": paired,
                  "mean_reward": float((PI * R).sum(1).mean())}
    print(f"[{bname}] mean expected reward over the batch: {COS[bname]['mean_reward']:.3f}")
OUT["cosine"] = {"G": Gs, "draws": DRAWS, "pc": pc.tolist(), "batches": COS}

# ----------------------------------------------------------------------------------------------- I
head("I. Exact per-prompt weight: E[update for one prompt] / (true gradient for that prompt)")


def weight(p, G, scheme):
    """Expected update along (e_c - pi) divided by G p, the same quantity for the exact gradient times G."""
    tot = 0.0
    for k in range(G + 1):
        pk = math.comb(G, k) * p ** k * (1 - p) ** (G - k)
        if scheme == "rloo":
            al, be = 1 - (k - 1) / (G - 1) if k else 0.0, -k / (G - 1)
        else:
            mean = k / G
            al, be = 1 - mean, -mean
            if scheme == "grpo":
                sd = math.sqrt(k * (G - k) / (G * (G - 1))) if 0 < k < G else 0.0
                al, be = (al / sd, be / sd) if sd > 0 else (0.0, 0.0)
        tot += pk * (al * k - (G - k) * be * p / (1 - p))
    return tot / (G * p)


ps = np.round(np.linspace(0.01, 0.99, 99), 2)
wt = {G: {s: [weight(float(p_), G, s) for p_ in ps] for s in ("rloo", "dr_grpo", "grpo")} for G in (4, 8, 16)}
for G in (4, 8, 16):
    sel = [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]
    print(f"G = {G}: " + "  ".join(f"p={p_}: RLOO {weight(p_, G, 'rloo'):.3f} Dr {weight(p_, G, 'dr_grpo'):.3f} GRPO {weight(p_, G, 'grpo'):.3f}" for p_ in sel))
# Monte Carlo confirmation of the exact formula for GRPO at G = 8, p = 0.1
G, p_ = 8, 0.1
rs = np.random.default_rng(7)
pi8 = np.array([p_] + [(1 - p_) / 7] * 7)
a = rs.choice(8, size=(200000, G), p=pi8)
r = (a == 0).astype(float)
advg = (r - r.mean(1, keepdims=True)) / np.where(r.std(1, ddof=1, keepdims=True) > 0, r.std(1, ddof=1, keepdims=True), np.inf)
upd = (advg[..., None] * (np.eye(8)[a] - pi8)).sum(1).mean(0)
u = np.eye(8)[0] - pi8
mc_w = float(upd @ u / (u @ u)) / (G * p_)
print(f"Monte Carlo check, GRPO, G = 8, p = 0.1: weight {mc_w:.3f} against exact {weight(0.1, 8, 'grpo'):.3f}")
OUT["weights"] = {"p": ps.tolist(), "w": {str(k): v for k, v in wt.items()}, "mc_check": [mc_w, weight(0.1, 8, "grpo")]}

# ----------------------------------------------------------------------------------------------- write
stamp = date.today().isoformat()
(HERE / "data").mkdir(exist_ok=True)
(HERE / "data/ch06a-results.json").write_text(json.dumps(OUT, indent=1))
(HERE / "assets/ch06a-data.js").write_text(
    f"/* Generated by checks/ch06a_pg.py on {stamp}. Do not edit by hand. */\nwindow.CH06A = {json.dumps(OUT, separators=(',', ':'))};\n")
print(f"\nwrote data/ch06a-results.json and assets/ch06a-data.js ({stamp}, numpy {np.__version__}, {'quick' if QUICK else 'full'} run)")
