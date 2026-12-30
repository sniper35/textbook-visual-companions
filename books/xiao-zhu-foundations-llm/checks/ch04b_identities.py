#!/usr/bin/env python3
"""Xiao & Zhu, Sections 4.4-4.5 (improved preference alignment): every derived number on the ch04b page.

    uv run --no-project --with numpy --with torch python books/xiao-zhu-foundations-llm/checks/ch04b_identities.py \
        | tee books/xiao-zhu-foundations-llm/data/ch04b-identities-2026-11-29.txt

Writes data/ch04b-identities.json; checks/ch04b_data.py merges it with the box run into assets/ch04b-data.js.
Deterministic (fixed seeds), float64, about a minute on a laptop CPU.

  A  (4.57)-(4.61): pairwise-accumulated listwise loss, as printed and as intended; Plackett-Luce.
  B  4.4.1.1: pointwise against pairwise supervision when annotators use different offsets (synthetic, paired).
  C  (4.62)-(4.63): the sign of the regulariser; the Bradley-Terry loss is blind to a common shift.
  D  (4.64)-(4.66): potential-based shaping keeps the optimal policy; with Phi = V the shaped reward is the TD error.
  E  (4.73)-(4.82): DPO. The KL-regularised optimum, the implied reward, Z cancelling, DPO's population optimum,
     the DPO gradient, and DPO from finite samples.
  F  (4.85)-(4.86): best-of-N, its expected reward and its KL from the policy.
  G  4.4.1.4: Goodhart in a toy. Best-of-N against a proxy reward with Gaussian or heavy-tailed error, one proxy or an
     average of K (4.72), with and without an error shared by all K.
"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
HERE = Path(__file__).resolve().parent.parent
R = {}
log = lambda *a: print(*a, flush=True)
sig = lambda z: 1 / (1 + np.exp(-z))


def section(t):
    log("\n## " + t)


# ======================================================================================== A  listwise ranking
section("A  (4.57)-(4.61) listwise losses on the book's ranking y2 > y3 > y1 > y4")
r = np.array([0.5, 2.0, 1.0, -0.5])          # r(x, y1..y4): chosen so the reward order matches the human order
order = [1, 2, 0, 3]                          # y2 > y3 > y1 > y4 (0-based)
N = len(r)
pairs = [(order[i], order[j]) for i in range(N) for j in range(i + 1, N)]
terms = {f"y{a + 1}>y{b + 1}": float(np.log(sig(r[a] - r[b]))) for a, b in pairs}
L_intended = -sum(terms.values()) / len(pairs)
log("pairs in the human order and log Sigmoid(r_a - r_b):")
for k, v in terms.items():
    log(f"  {k}: {v:.4f}")
log(f"mean over the {len(pairs)} ordered pairs: L = {L_intended:.4f}")


def printed_457(rr):
    """(4.57) as printed: sum over every ordered pair ya != yb of log Sigmoid(r_a - r_b), divided by N(N-1)."""
    return -sum(np.log(sig(rr[a] - rr[b])) for a in range(N) for b in range(N) if a != b) / (N * (N - 1))


def intended_457(rr, ordr):
    return -sum(np.log(sig(rr[ordr[i]] - rr[ordr[j]])) for i in range(N) for j in range(i + 1, N)) / (N * (N - 1))


perms = list(itertools.permutations(range(N)))
printed_vals = {printed_457(r) for _ in perms}            # the printed loss never looks at the ranking
intended_vals = [intended_457(r, p) for p in perms]
log(f"(4.57) as printed: {printed_457(r):.4f} for every one of the 24 rankings (it does not read the ranking)")
log(f"(4.57) restricted to pairs ranked a above b, normalised by N(N-1) as printed: {intended_457(r, order):.4f} for the book's ranking; "
    f"range over the 24 rankings {min(intended_vals):.4f} .. {max(intended_vals):.4f}")
# Where does the printed loss go when minimised? Gradient descent on free rewards.
rr = r.copy()
for _ in range(2000):
    g = np.zeros(N)
    for a in range(N):
        for b in range(N):
            if a != b:
                s = sig(rr[a] - rr[b])
                g[a] -= (1 - s); g[b] += (1 - s)
    rr -= 0.05 * g / (N * (N - 1))
log(f"minimising the printed (4.57) from r = {r.tolist()}: rewards go to {np.round(rr, 4).tolist()} (all equal), loss {printed_457(rr):.4f} = log 2")


def pl_logprob(rr, ordr):
    """(4.60): sum over stages of log softmax of the remaining items' rewards at the chosen one."""
    lp, stages = 0.0, []
    rem = list(ordr)
    for k in range(len(ordr)):
        z = np.array([rr[j] for j in rem])
        p = np.exp(z - z.max()); p /= p.sum()
        stages.append({"chosen": int(ordr[k]) + 1, "pool": [int(j) + 1 for j in rem], "probs": [round(float(v), 6) for v in p]})
        lp += math.log(p[0]); rem = rem[1:]
    return lp, stages


lp, stages = pl_logprob(r, order)
total = sum(math.exp(pl_logprob(r, p)[0]) for p in perms)
bt2 = abs(math.exp(pl_logprob(r[:2], [1, 0])[0]) - sig(r[1] - r[0]))
log("Plackett-Luce stages (4.59)-(4.60):")
for s in stages:
    log(f"  pick y{s['chosen']} from {['y%d' % j for j in s['pool']]}: probs {s['probs']}")
log(f"log Pr(ranking) = {lp:.4f}, Pr = {math.exp(lp):.4f}; L_pl = {-lp:.4f}")
log(f"sum of Pr over all 24 rankings = {total:.15f}  (residual {abs(total - 1):.1e})")
log(f"N = 2: Plackett-Luce equals Bradley-Terry, residual {bt2:.1e}")
best_perm = max(perms, key=lambda p: pl_logprob(r, p)[0])
log(f"most probable ranking under these rewards: {['y%d' % (j + 1) for j in best_perm]} (the reward order)")
# Gradient of L_pl by autograd against central differences.
rt = torch.tensor(r, requires_grad=True)


def pl_torch(rv, ordr):
    idx = torch.tensor(ordr)
    z = rv[idx]
    return -sum(z[k] - torch.logsumexp(z[k:], 0) for k in range(len(ordr)))


pl_torch(rt, order).backward()
fd = np.array([(pl_torch(torch.tensor(r + 1e-6 * np.eye(N)[i]), order).item() - pl_torch(torch.tensor(r - 1e-6 * np.eye(N)[i]), order).item()) / 2e-6 for i in range(N)])
log(f"dL_pl/dr autograd {np.round(rt.grad.numpy(), 6).tolist()}, central differences residual {np.abs(rt.grad.numpy() - fd).max():.1e}")
assert abs(total - 1) < 1e-12 and bt2 < 1e-12 and len(printed_vals) == 1 and np.abs(rt.grad.numpy() - fd).max() < 1e-7
R["A"] = {"r": r.tolist(), "order": [o + 1 for o in order], "terms": terms, "L_intended": L_intended,
          "L_intended_bookscale": intended_457(r, order), "printed": printed_457(r), "printed_min": printed_457(rr),
          "pl_stages": stages, "pl_logprob": lp, "pl_sum": total, "pl_grad": rt.grad.tolist()}

# ======================================================================================== B  pointwise vs pairwise
section("B  pointwise ratings against pairwise comparisons when annotators differ in offset (synthetic)")
D, LABELS, SEEDS, TEST = 8, 300, 200, 4000
spreads = [0.0, 0.5, 1.0, 2.0, 4.0]


def fit_ls(X, y):
    A = np.hstack([X, np.ones((len(X), 1))])
    return np.linalg.lstsq(A, y, rcond=None)[0][:-1]


def fit_bt(Xd, y, iters=25, l2=1e-3):
    """Logistic regression without intercept on differences (the Bradley-Terry model), Newton's method."""
    w = np.zeros(Xd.shape[1])
    for _ in range(iters):
        p = sig(Xd @ w)
        g = Xd.T @ (p - y) + l2 * w
        H = (Xd * (p * (1 - p))[:, None]).T @ Xd + l2 * np.eye(len(w))
        w -= np.linalg.solve(H, g)
    return w


def rank_acc(w, w_true, rng):
    a, b = rng.normal(size=(TEST, D)), rng.normal(size=(TEST, D))
    return float(((a - b) @ w > 0).astype(int).__eq__(((a - b) @ w_true > 0).astype(int)).mean())


res_b = {}
for sb in spreads:
    accp, accq = [], []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        w_true = rng.normal(size=D)
        w_true /= np.linalg.norm(w_true)
        J = 15
        off = rng.normal(0, sb, J)                        # each annotator's personal offset
        scale = np.exp(rng.normal(0, 0.3, J))             # and personal scale
        # pointwise: LABELS ratings, each of one output by a random annotator
        X = rng.normal(size=(LABELS, D)); ann = rng.integers(0, J, LABELS)
        y = scale[ann] * (X @ w_true) + off[ann] + 0.5 * rng.normal(size=LABELS)
        # pairwise: LABELS comparisons; the annotator rates both outputs with the same offset and keeps the higher
        Xa, Xb = rng.normal(size=(LABELS, D)), rng.normal(size=(LABELS, D)); ann2 = rng.integers(0, J, LABELS)
        ya = scale[ann2] * (Xa @ w_true) + off[ann2] + 0.5 * rng.normal(size=LABELS)
        yb = scale[ann2] * (Xb @ w_true) + off[ann2] + 0.5 * rng.normal(size=LABELS)
        trng = np.random.default_rng(10_000 + seed)
        accp.append(rank_acc(fit_ls(X, y), w_true, trng))
        trng = np.random.default_rng(10_000 + seed)       # the same test pairs for both methods
        accq.append(rank_acc(fit_bt(Xa - Xb, (ya > yb).astype(float)), w_true, trng))
    accp, accq = np.array(accp), np.array(accq)
    d = accq - accp
    res_b[str(sb)] = {"pointwise": float(accp.mean()), "pairwise": float(accq.mean()), "diff": float(d.mean()),
                      "diff_se": float(d.std(ddof=1) / math.sqrt(SEEDS)), "se_point": float(accp.std(ddof=1) / math.sqrt(SEEDS)),
                      "se_pair": float(accq.std(ddof=1) / math.sqrt(SEEDS))}
    log(f"offset sd {sb:3.1f}: held-out ranking accuracy pointwise {100 * accp.mean():.1f}%, pairwise {100 * accq.mean():.1f}%, "
        f"pairwise - pointwise {100 * d.mean():+.1f} +- {100 * d.std(ddof=1) / math.sqrt(SEEDS):.1f} points (paired, {SEEDS} problems)")
R["B"] = {"spreads": spreads, "labels": LABELS, "seeds": SEEDS, "dim": D, "annotators": 15, "res": res_b}

# ======================================================================================== C  regulariser sign
section("C  (4.63): Bradley-Terry is blind to a common shift; the sign of the squared-sum term")
ra, rb = 1.3, 0.4
cs = np.linspace(-4, 4, 81)
Lpair = [-math.log(sig((ra + c) - (rb + c))) for c in cs]
Lplus = [lp_ + 0.1 * ((ra + c) + (rb + c)) ** 2 for lp_, c in zip(Lpair, cs)]
Lminus = [lp_ - 0.1 * ((ra + c) + (rb + c)) ** 2 for lp_, c in zip(Lpair, cs)]
log(f"one pair, r_a = {ra}, r_b = {rb}, both shifted by c: L_pair ranges {min(Lpair):.6f} .. {max(Lpair):.6f} (flat)")
cmin = cs[int(np.argmin(Lplus))]
log(f"with + 0.1 (r_a + r_b)^2: minimum at c = {cmin:.2f}, i.e. r_a + r_b = {ra + rb + 2 * cmin:.2f}")
log(f"with - 0.1 (r_a + r_b)^2 as printed: {Lminus[0]:.2f} at c = -4, {Lminus[40]:.2f} at c = 0, {Lminus[-1]:.2f} at c = 4: unbounded below")
R["C"] = {"ra": ra, "rb": rb, "c": cs.round(3).tolist(), "pair": Lpair, "plus": Lplus, "minus": Lminus, "eta": 0.1}

# ======================================================================================== D  shaping
section("D  (4.64)-(4.66) potential-based reward shaping")
rng = np.random.default_rng(3)
S, Aa, gamma = 6, 3, 0.9
P = rng.dirichlet(np.ones(S), size=(S, Aa))          # P[s, a, s']
Rw = rng.normal(size=(S, Aa, S))                      # r(s, a, s')


def q_opt(Rm):
    Q = np.zeros((S, Aa))
    for _ in range(3000):
        Q = (P * (Rm + gamma * Q.max(1)[None, None, :])).sum(2)
    return Q


Q0 = q_opt(Rw)
worst, same = 0.0, True
for k in range(5):
    Phi = rng.normal(0, 3, S)
    Rs = Rw + gamma * Phi[None, None, :] - Phi[:, None, None]
    Q1 = q_opt(Rs)
    worst = max(worst, float(np.abs(Q1 - (Q0 - Phi[:, None])).max()))
    same &= bool((Q1.argmax(1) == Q0.argmax(1)).all())
log(f"random 6-state, 3-action MDP, gamma = 0.9, five random potentials: optimal actions unchanged = {same}; "
    f"Q'(s,a) = Q(s,a) - Phi(s) to {worst:.1e}")
# With Phi = V^pi for a fixed policy pi: E_pi[r'] = advantage.
pi = rng.dirichlet(np.ones(Aa), size=S)
Ppi = (pi[:, :, None] * P).sum(1)
rpi = (pi[:, :, None] * P * Rw).sum((1, 2))
V = np.linalg.solve(np.eye(S) - gamma * Ppi, rpi)
Qpi = (P * (Rw + gamma * V[None, None, :])).sum(2)
Adv = Qpi - V[:, None]
shaped_mean = (P * (Rw + gamma * V[None, None, :] - V[:, None, None])).sum(2)
log(f"Phi = V^pi: the expected shaped reward E[r + gamma V(s') - V(s) | s, a] equals A^pi(s, a) to {np.abs(shaped_mean - Adv).max():.1e}")
# The scene's sequence: five tokens, reward 1 at the end only, gamma = 1, a value estimate per prefix.
Vseq = [0.40, 0.55, 0.50, 0.80, 0.90, 0.0]           # V(s_1..s_5), V(terminal) = 0
rseq = [0, 0, 0, 0, 1.0]
shaped = [rseq[t] + Vseq[t + 1] - Vseq[t] for t in range(5)]
log(f"sequence example (gamma = 1): V = {Vseq[:5]}, terminal reward 1 -> shaped rewards {[round(x, 2) for x in shaped]}, "
    f"sum {sum(shaped):.2f} = 1 - V(s_1)")
assert same and worst < 1e-9
R["D"] = {"same_policy": same, "q_residual": worst, "adv_residual": float(np.abs(shaped_mean - Adv).max()),
          "seq": {"V": Vseq[:5], "r": rseq, "shaped": shaped}}

# ======================================================================================== E  DPO
section("E  (4.73)-(4.82) DPO on a single prompt with six possible outputs")
g = torch.Generator().manual_seed(7)
K, beta = 6, 0.5
ref_logits = torch.randn(K, generator=g)
pi_ref = torch.softmax(ref_logits, 0)
r_true = torch.tensor([1.2, -0.3, 0.6, 2.0, -1.0, 0.1])
Z = (pi_ref * torch.exp(r_true / beta)).sum()
pi_star = pi_ref * torch.exp(r_true / beta) / Z
log(f"pi_ref = {np.round(pi_ref.numpy(), 4).tolist()}\nr      = {r_true.tolist()}   beta = {beta}")
log(f"Z(x) = {Z.item():.4f};  pi*  = {np.round(pi_star.numpy(), 4).tolist()}")


def J(logits):                                         # (4.73) for one x: E_pi[-r] + beta KL(pi || pi_ref)
    p = torch.softmax(logits, 0)
    return (p * (-r_true + beta * (torch.log(p) - torch.log(pi_ref)))).sum()


th = torch.zeros(K, requires_grad=True)
opt = torch.optim.LBFGS([th], max_iter=500, tolerance_grad=1e-14, tolerance_change=1e-16, line_search_fn="strong_wolfe")
def closure():
    opt.zero_grad(); l = J(th); l.backward(); return l
opt.step(closure)
pi_num = torch.softmax(th.detach(), 0)
res1 = (pi_num - pi_star).abs().max().item()
res1b = abs(J(th.detach()).item() - (-beta * math.log(Z.item())))
log(f"(4.79): minimising (4.73) numerically gives pi*, residual {res1:.1e}; minimum value -beta log Z, residual {res1b:.1e}")
implied = beta * torch.log(pi_star / pi_ref) + beta * torch.log(Z)
res2 = (implied - r_true).abs().max().item()
log(f"(4.80): beta log(pi*/pi_ref) + beta log Z recovers r, residual {res2:.1e}")
log(f"        beta log(pi*/pi_ref) alone = {np.round((beta * torch.log(pi_star / pi_ref)).numpy(), 4).tolist()} (r shifted by -beta log Z = {-beta * math.log(Z.item()):.4f})")
h = beta * torch.log(pi_star / pi_ref)
res3 = max(abs(torch.sigmoid(r_true[a] - r_true[b]).item() - torch.sigmoid(h[a] - h[b]).item()) for a in range(K) for b in range(K))
log(f"(4.81): Sigmoid(r_a - r_b) = Sigmoid(beta log ratio_a - beta log ratio_b) for all 36 pairs, residual {res3:.1e}")
# DPO population optimum: every ordered pair equally often, label drawn from Bradley-Terry on r_true.
P_ab = torch.sigmoid(r_true[:, None] - r_true[None, :])


def dpo_pop(logits):
    lr = torch.log_softmax(logits, 0) - torch.log(pi_ref)
    m = beta * (lr[:, None] - lr[None, :])
    off = ~torch.eye(K, dtype=torch.bool)
    return -(P_ab * torch.nn.functional.logsigmoid(m))[off].mean()


th = torch.zeros(K, requires_grad=True)
opt = torch.optim.LBFGS([th], max_iter=1000, tolerance_grad=1e-14, tolerance_change=1e-16, line_search_fn="strong_wolfe")
def closure2():
    opt.zero_grad(); l = dpo_pop(th); l.backward(); return l
opt.step(closure2)
pi_dpo = torch.softmax(th.detach(), 0)
res4 = (pi_dpo - pi_star).abs().max().item()
log(f"DPO population optimum (every pair, Bradley-Terry labels from r): equals pi*, residual {res4:.1e}")
# The DPO gradient on one pair: -beta * Sigmoid(-margin) * (grad log pi(y_a) - grad log pi(y_b)).
th = torch.zeros(K, requires_grad=True)
a_, b_ = 3, 2
lr = torch.log_softmax(th, 0) - torch.log(pi_ref)
margin = beta * (lr[a_] - lr[b_])
loss = -torch.nn.functional.logsigmoid(margin)
loss.backward()
p0 = torch.softmax(th.detach(), 0)
onehot = lambda i: torch.nn.functional.one_hot(torch.tensor(i), K).double()
by_hand = -beta * torch.sigmoid(-margin.detach()) * ((onehot(a_) - p0) - (onehot(b_) - p0))
res5 = (th.grad - by_hand).abs().max().item()
log(f"DPO gradient on the pair (y{a_ + 1}, y{b_ + 1}) at pi = uniform: weight Sigmoid(-margin) = {torch.sigmoid(-margin).item():.4f}, "
    f"loss {loss.item():.4f}; autograd vs formula residual {res5:.1e}")
assert max(res1, res2, res3, res4, res5) < 1e-6
# Finite samples: M preference pairs, pairs drawn uniformly among unordered pairs, labels from Bradley-Terry.
Ms, seeds = [25, 100, 400, 1600, 6400], 40
fin = {}


def kl(p, q):
    return float((p * (torch.log(p) - torch.log(q))).sum())


for M in Ms:
    kls, implied_err = [], []
    for sd in range(seeds):
        gg = np.random.default_rng(100 + sd)
        ia = gg.integers(0, K, M); ib = (ia + gg.integers(1, K, M)) % K
        win = gg.random(M) < sig((r_true[ia] - r_true[ib]).numpy())
        ya = torch.tensor(np.where(win, ia, ib)); yb = torch.tensor(np.where(win, ib, ia))
        th = torch.zeros(K, requires_grad=True)
        opt = torch.optim.LBFGS([th], max_iter=500, tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe")
        def cl():
            opt.zero_grad()
            lr = torch.log_softmax(th, 0) - torch.log(pi_ref)
            l = -torch.nn.functional.logsigmoid(beta * (lr[ya] - lr[yb])).mean()
            l.backward(); return l
        opt.step(cl)
        p = torch.softmax(th.detach(), 0)
        kls.append(kl(pi_star, p))
    kls = np.array(kls)
    fin[str(M)] = {"kl_mean": float(kls.mean()), "kl_se": float(kls.std(ddof=1) / math.sqrt(seeds)), "kl_median": float(np.median(kls))}
    log(f"M = {M:5d} pairs: KL(pi* || pi_DPO) mean {kls.mean():.4f} +- {kls.std(ddof=1) / math.sqrt(seeds):.4f} (se, {seeds} seeds), median {np.median(kls):.4f}")
# One concrete small-sample fit for the figure (M = 100, seed 0): where the probability went.
gg = np.random.default_rng(100)
M = 100
ia = gg.integers(0, K, M); ib = (ia + gg.integers(1, K, M)) % K
win = gg.random(M) < sig((r_true[ia] - r_true[ib]).numpy())
ya = torch.tensor(np.where(win, ia, ib)); yb = torch.tensor(np.where(win, ib, ia))
th = torch.zeros(K, requires_grad=True)
opt = torch.optim.LBFGS([th], max_iter=500, tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe")
def cl3():
    opt.zero_grad()
    lr = torch.log_softmax(th, 0) - torch.log(pi_ref)
    l = -torch.nn.functional.logsigmoid(beta * (lr[ya] - lr[yb])).mean()
    l.backward(); return l
opt.step(cl3)
pi_100 = torch.softmax(th.detach(), 0)
log(f"one fit from 100 pairs: pi_DPO = {np.round(pi_100.numpy(), 4).tolist()}")
# pi* for several beta, for the explorable figure.
betas = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
pstars = {str(b): (pi_ref * torch.exp(r_true / b) / (pi_ref * torch.exp(r_true / b)).sum()).tolist() for b in betas}
R["E"] = {"K": K, "beta": beta, "pi_ref": pi_ref.tolist(), "r": r_true.tolist(), "Z": Z.item(), "pi_star": pi_star.tolist(),
          "implied_noZ": (beta * torch.log(pi_star / pi_ref)).tolist(), "res": {"opt": res1, "Jmin": res1b, "reward": res2, "pairs": res3, "pop": res4, "grad": res5},
          "pi_dpo_pop": pi_dpo.tolist(), "finite": fin, "Ms": Ms, "seeds": seeds, "pi_dpo_100": pi_100.tolist(), "pstars": pstars}

# ======================================================================================== F  best-of-N
section("F  (4.85)-(4.86) best-of-N: expected reward and KL from the policy")
x = np.linspace(-9, 9, 360001); dx = x[1] - x[0]
phi = np.exp(-x * x / 2) / math.sqrt(2 * math.pi); Phi = np.cumsum(phi) * dx
ns = [1, 2, 4, 8, 16, 32, 64, 128, 256, 1024]
emax = {n: float((n * x * phi * Phi ** (n - 1)).sum() * dx) for n in ns}
# KL(BoN || pi) for a distribution with many distinct reward values (uniform over K atoms), exact.
def kl_bon(Katoms, n):
    F = np.arange(1, Katoms + 1) / Katoms                 # CDF at each atom, atoms sorted by reward
    pb = F ** n - np.concatenate([[0], F[:-1]]) ** n      # BoN probability of each atom
    p0 = np.full(Katoms, 1 / Katoms)
    m = pb > 0                                            # 0 log 0 = 0
    return float((pb[m] * np.log(pb[m] / p0[m])).sum())


klr = {}
for n in ns:
    f = math.log(n) - (n - 1) / n
    klr[str(n)] = {"formula": f, "atoms_100000": kl_bon(100000, n), "atoms_10": kl_bon(10, n)}
    log(f"n = {n:5d}: E[max of n standard normals] = {emax[n]:.4f}; KL formula log n - (n-1)/n = {f:.4f}; "
        f"exact with 100,000 distinct outputs {klr[str(n)]['atoms_100000']:.4f}; with 10 outputs {klr[str(n)]['atoms_10']:.4f}")
R["F"] = {"ns": ns, "emax": {str(k): v for k, v in emax.items()}, "kl": klr}

# ======================================================================================== G  Goodhart toy
section("G  best-of-N against a proxy reward: Gaussian or heavy-tailed error, one proxy or an ensemble of K")
TRIALS = 4000
Ngrid = [2 ** k for k in range(0, 13)]
# Each member's error is sqrt(shared) * shared_err + sqrt(1 - shared) * own_err (weights' squares sum to 1, preserving
# variance and the Student-t(2) asymptotic tail scale; the ensemble averages K members' own errors).
cases = {"gauss_k1": ("gauss", 1, 0.0), "gauss_k4": ("gauss", 4, 0.0), "t_k1": ("t", 1, 0.0), "t_k4": ("t", 4, 0.0),
         "t_k1_shared": ("t", 1, 0.5), "t_k4_shared": ("t", 4, 0.5)}
G = {}


def err(rng, kind, shape):
    if kind == "gauss":
        return rng.normal(size=shape)
    return rng.standard_t(2, size=shape) / math.sqrt(2)   # Student t, 2 degrees of freedom: heavy tails, same scale


nmax = Ngrid[-1]
for name, (kind, Kens, shared) in cases.items():
    rng = np.random.default_rng(11)                       # every case sees the same true rewards
    t = rng.normal(size=(TRIALS, nmax))
    erng = np.random.default_rng(12 + Kens)
    e = err(erng, kind, (Kens, TRIALS, nmax)).mean(0)
    if shared:
        e = math.sqrt(1 - shared) * e + math.sqrt(shared) * err(np.random.default_rng(99), kind, (TRIALS, nmax))
    proxy = t + e
    true_sel, proxy_sel, se_sel = [], [], []
    for n in Ngrid:
        blocks = nmax // n                               # disjoint groups of n candidates: nmax / n draws per trial
        pr = proxy.reshape(TRIALS, blocks, n); tr = t.reshape(TRIALS, blocks, n)
        idx = pr.argmax(2)
        ts = np.take_along_axis(tr, idx[..., None], 2)[..., 0].mean(1)
        ps = np.take_along_axis(pr, idx[..., None], 2)[..., 0].mean(1)
        true_sel.append(float(ts.mean())); proxy_sel.append(float(ps.mean())); se_sel.append(float(ts.std(ddof=1) / math.sqrt(TRIALS)))
    G[name] = {"true": true_sel, "proxy": proxy_sel, "se": se_sel}
    peak = int(np.argmax(true_sel))
    log(f"{name:12s} true reward of the pick: " + " ".join(f"{v:.2f}" for v in true_sel) + f"   peak at n = {Ngrid[peak]}"
        + ("  [peak at the edge of the range]" if peak in (0, len(Ngrid) - 1) else ""))
    log(f"{'':12s} proxy reward of the pick: " + " ".join(f"{v:.2f}" for v in proxy_sel))
R["G"] = {"N": Ngrid, "trials": TRIALS, "cases": G, "oracle": [float((n * x * phi * Phi ** (n - 1)).sum() * dx) for n in Ngrid]}
log("oracle (pick by the true reward): " + " ".join(f"{v:.2f}" for v in R["G"]["oracle"]))

out = HERE / "data" / "ch04b-identities.json"
out.write_text(json.dumps(R, separators=(",", ":")), encoding="utf-8")
log(f"\nwrote {out.relative_to(HERE.parent.parent)}")
