#!/usr/bin/env python3
"""Chapter 10 (The nature of preferences), Lambert 2026: every measured number on the companion page.

    python3 books/lambert-rlhf/checks/ch10_preferences.py            # about a minute on a laptop
    python3 books/lambert-rlhf/checks/ch10_preferences.py --quick    # small run counts, to test the script

The chapter has no equations, no measured figures and no experiments. Each part below makes one of its
claims measurable with a small, seeded analogue, and the page says so.

A. Aggregation (section 10.5, social choice). Raters with transitive rankings of three or four answers.
   Pooled pairwise data are fitted with the Bradley-Terry model (the reward-model loss of Chapter 5).
   Claim checked two ways: with every pair compared equally often, the BT scores order the answers
   exactly as the Borda count does (a proof is on the page; here: random profiles and a direct fit).
   Consequences: the Condorcet cycle gives three equal scores, and in the 3:2 profile the BT reward
   ranks B above A although 60% of raters prefer A to B.
B. One scalar for many raters (section 10.5, last bullet; "pluralistic alignment" in 10.1).
   Answers have two features (helpfulness h, concision c), both N(0, 1). Group 1 has utility
   kappa * (h + c), group 2 kappa * (h - c). A rater picks a over b with probability
   sigma(u(a) - u(b)). A pooled linear reward model ignores who labelled; a group-aware one gets the
   group id. Exact accuracies from a large sample of pairs; finite-sample fits with paired SEs.
C. Reward from behaviour or from comparisons (section 10.4: inverse RL is "highly related to learning
   a reward model"). One prompt, eight completions with true rewards r*. A Boltzmann-rational person
   either demonstrates (samples y with probability softmax(r*)) or compares (picks a over b with
   probability sigma(r*_a - r*_b)). Two estimators of r* up to a constant: log of smoothed counts
   (maximum-entropy IRL in a one-step problem) and the BT maximum-likelihood fit.
D. Small exact numbers used by the scenes: discounted returns, a value-iteration chain, Q-learning
   updates, the Ramsey bet, the money pump, utilitarian sums.

Writes data/ch10-results.json and assets/ch10-data.js; print the log to data/ch10-preferences-YYYY-MM-DD.txt.
"""
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
QUICK = "--quick" in sys.argv
OUT = {}


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


# ----------------------------------------------------------------------------------------------- A
def pairwise_from_profile(rankings, shares, k):
    """rankings: list of tuples, best first. Returns P[i, j] = share of raters preferring i to j."""
    P = np.zeros((k, k))
    for rk, w in zip(rankings, shares):
        pos = {a: n for n, a in enumerate(rk)}
        for i in range(k):
            for j in range(k):
                if i != j and pos[i] < pos[j]:
                    P[i, j] += w
    return P


def bt_fit(P, iters=5000, tol=1e-13):
    """Bradley-Terry MLE with every pair compared equally often: maximise
    sum_{i != j} P[i, j] log sigma(r_i - r_j). Newton's method on the centred scores."""
    k = len(P)
    r = np.zeros(k)
    for _ in range(iters):
        S = sig(r[:, None] - r[None, :])
        np.fill_diagonal(S, 0)
        g = (P - S).sum(1)                        # d/dr_i: observed wins - expected wins
        Wm = S * S.T                               # sigma(d) sigma(-d)
        H = -np.diag(Wm.sum(1)) + Wm               # Hessian (negative semi-definite, null space = constants)
        H -= 1.0 / k                               # pin the constant
        step = np.linalg.solve(H, g)
        r -= step
        r -= r.mean()
        if np.abs(g).max() < tol:
            break
    return r


def strongly_connected(A):
    """A[i, j] True when i beats j with positive share. A finite BT fit needs every answer to reach every other."""
    k = len(A)
    R = A | np.eye(k, dtype=bool)
    for _ in range(k):
        R = R | ((R.astype(int) @ R.astype(int)) > 0)
    return bool(R.all())


def bt_fit_gd(P, iters=20000, lr=0.5, seed=0):
    """Second route: plain gradient ascent from a random start."""
    r = np.random.default_rng(seed).normal(0, 1, len(P))
    for _ in range(iters):
        S = sig(r[:, None] - r[None, :])
        np.fill_diagonal(S, 0)
        r += lr * (P - S).sum(1) / len(P)
    return r - r.mean()


def part_a():
    print("\n## A. Aggregating transitive raters with Bradley-Terry")
    res = {}
    # A1. Condorcet cycle: equal thirds ABC, BCA, CAB.
    P = pairwise_from_profile([(0, 1, 2), (1, 2, 0), (2, 0, 1)], [1 / 3] * 3, 3)
    r1, r2 = bt_fit(P), bt_fit_gd(P)
    ce = -sum(P[i, j] * math.log(sig(r1[i] - r1[j])) for i in range(3) for j in range(3) if i != j) / 3
    h = -(2 / 3 * math.log(2 / 3) + 1 / 3 * math.log(1 / 3))
    print(f"cycle: P(A>B)={P[0,1]:.4f} P(B>C)={P[1,2]:.4f} P(C>A)={P[2,0]:.4f}")
    print(f"  BT scores (Newton) {np.round(r1, 6)}  (gradient ascent from random start) {np.round(r2, 6)}")
    print(f"  BT predicts 0.5 for every pair; loss per pair {ce:.4f} = ln 2 = {math.log(2):.4f}; data entropy {h:.4f}")
    res["cycle"] = {"P": P.round(6).tolist(), "r": r1.round(9).tolist(), "loss": ce, "entropy": h}
    assert np.abs(r1).max() < 1e-9 and np.abs(r2).max() < 1e-6

    # A2. 3:2 profile: Condorcet winner A, Borda winner B.
    P = pairwise_from_profile([(0, 1, 2), (1, 2, 0)], [0.6, 0.4], 3)
    r1, r2 = bt_fit(P), bt_fit_gd(P)
    borda = P.sum(1)
    pred = sig(r1[:, None] - r1[None, :])
    print(f"3:2 profile (60% A>B>C, 40% B>C>A): P(A>B)={P[0,1]:.2f} P(A>C)={P[0,2]:.2f} P(B>C)={P[1,2]:.2f}")
    print(f"  Borda (expected wins) {np.round(borda, 4)}; BT scores {np.round(r1, 4)}; gradient route {np.round(r2, 4)}")
    print(f"  BT predicts P(A>B) = {pred[0,1]:.4f} although {P[0,1]:.0%} of raters prefer A to B")
    assert r1[1] > r1[0] > r1[2] and np.abs(r1 - r2).max() < 1e-5
    res["threetwo"] = {"P": P.round(6).tolist(), "r": r1.round(6).tolist(), "borda": borda.round(6).tolist(),
                       "pred": pred.round(6).tolist()}

    # A3. Random profiles: BT order == Borda order, and how often BT top differs from a Condorcet winner.
    rng = np.random.default_rng(10)
    n_prof = 2000 if QUICK else 20000
    same = 0
    cw_exists = cw_top = 0
    maxdev = 0.0
    skipped = done = 0
    while done < n_prof:
        k = int(rng.integers(3, 6))
        perms = list(itertools.permutations(range(k)))
        m = int(rng.integers(2, 6))
        idx = rng.choice(len(perms), m, replace=False)
        w = rng.dirichlet(np.ones(m))
        P = pairwise_from_profile([perms[i] for i in idx], w, k)
        if not strongly_connected(P > 1e-12):    # some answers beaten by all the rest, together:
            skipped += 1                          # the BT maximum-likelihood scores are then infinite
            continue
        done += 1
        r = bt_fit(P)
        b = P.sum(1)
        # orders agree on every pair (ties count as agreement when both are within 1e-9)
        ok = True
        for i in range(k):
            for j in range(i + 1, k):
                db, dr = b[i] - b[j], r[i] - r[j]
                if abs(db) < 1e-9 and abs(dr) < 1e-6:
                    continue
                if np.sign(db) != np.sign(dr):
                    ok = False
        same += ok
        maxdev = max(maxdev, float(np.abs(((P - sig(r[:, None] - r[None, :])) * (1 - np.eye(k))).sum(1)).max()))
        cw = [i for i in range(k) if all(P[i, j] > 0.5 for j in range(k) if j != i)]
        if cw:
            cw_exists += 1
            cw_top += int(np.argmax(r) == cw[0])
    print(f"random profiles: {n_prof:,} (3-5 answers, 2-5 rater types with random shares; "
          f"{skipped:,} more were drawn and skipped because no finite BT fit exists for them)")
    print(f"  BT order equals Borda order in {same:,} of {n_prof:,}")
    print(f"  a Condorcet winner exists in {cw_exists:,}; BT ranks it first in {cw_top:,} ({cw_top / cw_exists:.1%})")
    print(f"  largest score-equation residual |observed wins - expected wins| = {maxdev:.1e}")
    assert maxdev < 1e-9
    res["random"] = {"n": n_prof, "skipped": skipped, "same_order": same, "cw_exists": cw_exists, "cw_top": cw_top, "residual": maxdev}
    assert same == n_prof
    OUT["A"] = res


# ----------------------------------------------------------------------------------------------- B
KAPPA = 2.0
W = {1: np.array([1.0, 1.0]), 2: np.array([1.0, -1.0])}


def logistic_fit(X, y, iters=60, l2=1e-6, wts=None):
    """Logistic regression without intercept (labels y in {0,1}, features X = phi_a - phi_b), Newton."""
    th = np.zeros(X.shape[1])
    wts = np.ones(len(y)) if wts is None else wts
    for _ in range(iters):
        p = sig(X @ th)
        g = X.T @ (wts * (y - p)) - l2 * th
        Hm = -(X * (wts * p * (1 - p))[:, None]).T @ X - l2 * np.eye(X.shape[1])
        step = np.linalg.solve(Hm, g)
        th -= step
        if np.abs(step).max() < 1e-12:
            break
    return th


def make_pairs(rng, n, rho):
    """n labelled pairs. Returns D = phi_a - phi_b, group, label, and the label probability."""
    D = rng.normal(0, 1, (n, 2)) - rng.normal(0, 1, (n, 2))
    g = np.where(rng.random(n) < rho, 2, 1)
    u = np.where(g == 1, D @ W[1], D @ W[2]) * KAPPA
    p = sig(u)
    y = (rng.random(n) < p).astype(float)
    return D, g, y, p


def exp_acc(th, D, p):
    """Expected agreement of sign(th . D) with a fresh label drawn with probability p."""
    s = D @ th
    return np.where(s > 0, p, 1 - p)


def part_b():
    print("\n## B. One scalar reward for two groups of raters")
    print(f"answers: phi = (helpfulness, concision) ~ N(0, I); group 1 utility {KAPPA:g}(h + c), group 2 {KAPPA:g}(h - c)")
    rng = np.random.default_rng(20261129)
    rhos = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    n_big = 200_000 if QUICK else 1_000_000
    Dt, _, _, _ = make_pairs(rng, n_big, 0.0)                 # test pairs; group-specific probabilities below
    p1 = sig(KAPPA * Dt @ W[1])
    p2 = sig(KAPPA * Dt @ W[2])
    rows = []
    for rho in rhos:
        # Infinite-data pooled fit: logistic regression with soft targets = mixture probability.
        Df = rng.normal(0, 1, (n_big, 2)) - rng.normal(0, 1, (n_big, 2))
        pm = (1 - rho) * sig(KAPPA * Df @ W[1]) + rho * sig(KAPPA * Df @ W[2])
        th = logistic_fit(Df, pm)
        a_pool_1 = exp_acc(th, Dt, p1).mean()
        a_pool_2 = exp_acc(th, Dt, p2).mean()
        a_aw_1 = exp_acc(W[1], Dt, p1).mean()
        a_aw_2 = exp_acc(W[2], Dt, p2).mean()
        a_pool = (1 - rho) * a_pool_1 + rho * a_pool_2
        a_aw = (1 - rho) * a_aw_1 + rho * a_aw_2
        # agreement between two random raters on a random pair (labels drawn independently)
        pr = (1 - rho) * p1 + rho * p2
        agree = (pr * pr + (1 - pr) * (1 - pr)).mean()
        rows.append({"rho": rho, "theta": th.round(5).tolist(), "pool": a_pool, "pool_maj": a_pool_1, "pool_min": a_pool_2,
                     "aware": a_aw, "aware_grp": a_aw_1, "agree": agree})
        print(f"rho {rho:.1f}: pooled weights (h, c) = ({th[0]:.3f}, {th[1]:+.3f}); expected accuracy pooled {a_pool:.4f} "
              f"[majority {a_pool_1:.4f}, minority {a_pool_2:.4f}]; group-aware {a_aw:.4f}; two raters agree {agree:.4f}")
    # Second route for the ceiling: group-aware accuracy = E[max(p, 1-p)] by 1-D integration.
    # Under group 1, u = kappa (h_a - h_b + c_a - c_b) ~ N(0, 4 kappa^2) (the sum of four unit normals).
    z = np.linspace(-12, 12, 200001)
    dens = np.exp(-z ** 2 / 2) / math.sqrt(2 * math.pi)
    ceil = float(np.trapezoid(np.maximum(sig(2 * KAPPA * z), 1 - sig(2 * KAPPA * z)) * dens, z))
    print(f"group-aware ceiling by integration: {ceil:.5f} (Monte Carlo above {rows[0]['aware']:.5f})")
    assert abs(ceil - rows[0]["aware"]) < 2e-3
    # At rho = 0.5 the pooled model keeps only h; its accuracy by integration (two routes):
    # each group's label is sigma(kappa (dh + dc)) with dh, dc ~ N(0, 2) independent.
    g = np.linspace(-9, 9, 1201)
    G = np.exp(-g ** 2 / 2) / math.sqrt(2 * math.pi)
    gh, gc = np.meshgrid(g, g, indexing="ij")
    pp = sig(KAPPA * math.sqrt(2) * (gh + gc))
    acc_h = float((np.where(gh > 0, pp, 1 - pp) * G[:, None] * G[None, :]).sum() * (g[1] - g[0]) ** 2)
    print(f"rho 0.5, helpfulness-only reward, accuracy by 2-D integration: {acc_h:.5f} (Monte Carlo {rows[-1]['pool']:.5f})")
    assert abs(acc_h - rows[-1]["pool"]) < 2e-3

    # Finite samples: 2,000 labels, pooled vs group-aware fits, paired over seeds.
    n_lab, seeds = 2000, (30 if QUICK else 200)
    fin = []
    for rho in rhos:
        diffs, pools, aws, mins = [], [], [], []
        for s in range(seeds):
            r = np.random.default_rng(1000 + s)
            D, gg, y, _ = make_pairs(r, n_lab, rho)
            th = logistic_fit(D, y)
            th1 = logistic_fit(D[gg == 1], y[gg == 1]) if (gg == 1).sum() > 5 else th
            th2 = logistic_fit(D[gg == 2], y[gg == 2]) if (gg == 2).sum() > 5 else th
            ap = (1 - rho) * exp_acc(th, Dt[:50000], p1[:50000]).mean() + rho * exp_acc(th, Dt[:50000], p2[:50000]).mean()
            aa = (1 - rho) * exp_acc(th1, Dt[:50000], p1[:50000]).mean() + rho * exp_acc(th2, Dt[:50000], p2[:50000]).mean()
            pools.append(ap); aws.append(aa); diffs.append(aa - ap)
            mins.append(exp_acc(th, Dt[:50000], p2[:50000]).mean())
        d = np.array(diffs)
        fin.append({"rho": rho, "pool": float(np.mean(pools)), "aware": float(np.mean(aws)), "diff": float(d.mean()),
                    "diff_se": float(d.std(ddof=1) / math.sqrt(seeds)), "pool_min": float(np.mean(mins))})
        print(f"  finite, {n_lab} labels x {seeds} seeds, rho {rho:.1f}: pooled {np.mean(pools):.4f}, group-aware {np.mean(aws):.4f}, "
              f"aware - pooled {d.mean():+.4f} +- {d.std(ddof=1) / math.sqrt(seeds):.4f}; pooled on minority {np.mean(mins):.4f}")
    OUT["B"] = {"kappa": KAPPA, "rows": rows, "ceiling": ceil, "acc_h_only": acc_h, "finite": fin, "n_labels": n_lab, "seeds": seeds}


# ----------------------------------------------------------------------------------------------- C
R_STAR = np.array([2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5])


def est_demos(counts, smooth=0.5):
    r = np.log(counts + smooth)
    return r - r.mean()


def est_pairs(i, j, y, k, iters=200, lam=0.5):
    """BT maximum a posteriori from individual comparisons (i beat j when y = 1), with a weak N(0, 1/lam)
    prior on each score: the counterpart of the add-1/2 counts used for demonstrations."""
    wins = np.zeros((k, k))
    np.add.at(wins, (i, j), y)
    np.add.at(wins, (j, i), 1 - y)
    n = wins + wins.T
    r = np.zeros(k)
    for _ in range(iters):
        S = sig(r[:, None] - r[None, :])
        g = (wins - n * S).sum(1) - lam * r
        Wm = n * S * S.T
        Hm = -np.diag(Wm.sum(1)) + Wm - lam * np.eye(k) - 1.0 / k
        step = np.linalg.solve(Hm, g)
        r -= step
        r -= r.mean()
        if np.abs(step).max() < 1e-10:
            break
    return r


def part_c():
    print("\n## C. A reward from demonstrations (one-step inverse RL) or from comparisons (Bradley-Terry)")
    k = len(R_STAR)
    pi = np.exp(R_STAR) / np.exp(R_STAR).sum()
    rc = R_STAR - R_STAR.mean()
    print(f"true rewards {R_STAR.tolist()}; demonstrator's probabilities softmax(r*) = {np.round(pi, 4).tolist()}")
    ns = [25, 50, 100, 200, 400, 800, 1600, 3200]
    seeds = 100 if QUICK else 1000
    rows = []
    for n in ns:
        ed, ep, td, tp, wd, wp, d = [], [], [], [], [], [], []
        sq_d, sq_p = np.zeros(k), np.zeros(k)
        for s in range(seeds):
            rng = np.random.default_rng(7 * n + s)
            counts = np.bincount(rng.choice(k, n, p=pi), minlength=k).astype(float)
            r_d = est_demos(counts)
            i = rng.integers(0, k, n)
            j = (i + rng.integers(1, k, n)) % k                  # a different completion, uniformly
            y = (rng.random(n) < sig(R_STAR[i] - R_STAR[j])).astype(float)
            r_p = est_pairs(i, j, y, k)
            e_d = math.sqrt(((r_d - rc) ** 2).mean())
            e_p = math.sqrt(((r_p - rc) ** 2).mean())
            ed.append(e_d); ep.append(e_p); d.append(e_d - e_p)
            td.append(int(np.argmax(r_d) == 0)); tp.append(int(np.argmax(r_p) == 0))
            wd.append(abs(r_d[-1] - rc[-1])); wp.append(abs(r_p[-1] - rc[-1]))
            sq_d += (r_d - rc) ** 2; sq_p += (r_p - rc) ** 2
        dd = np.array(d)
        row = {"n": n, "rmse_demo": float(np.mean(ed)), "rmse_pair": float(np.mean(ep)), "diff": float(dd.mean()),
               "diff_se": float(dd.std(ddof=1) / math.sqrt(seeds)), "top_demo": float(np.mean(td)), "top_pair": float(np.mean(tp)),
               "worst_demo": float(np.mean(wd)), "worst_pair": float(np.mean(wp)),
               "se_demo": float(np.std(ed, ddof=1) / math.sqrt(seeds)), "se_pair": float(np.std(ep, ddof=1) / math.sqrt(seeds)),
               "rms_demo": float(math.sqrt(np.mean(np.square(ed)))), "rms_pair": float(math.sqrt(np.mean(np.square(ep)))),
               "item_demo": np.sqrt(sq_d / seeds).round(4).tolist(), "item_pair": np.sqrt(sq_p / seeds).round(4).tolist()}
        rows.append(row)
        print(f"n {n:5d}: RMSE demos {row['rmse_demo']:.3f}, comparisons {row['rmse_pair']:.3f} "
              f"(demos - comparisons {row['diff']:+.3f} +- {row['diff_se']:.3f}); best completion found {row['top_demo']:.1%} / {row['top_pair']:.1%}; "
              f"error on the worst completion {row['worst_demo']:.3f} / {row['worst_pair']:.3f}")
    # Prediction for large n (delta method): Var(log count) ~ 1/(n pi_y); Var of BT score ~ inverse Fisher.
    # Exact delta-method covariance of centred log counts: Cov = C diag(1/pi) C / n - C 11^T C / n, with C the centring matrix.
    Cm = np.eye(k) - 1.0 / k
    cov_d = Cm @ (np.diag(1 / pi) - np.ones((k, k))) @ Cm
    pred_d = math.sqrt(np.trace(cov_d) / k)
    # BT Fisher information per comparison (pair drawn uniformly among ordered pairs i != j).
    S = sig(R_STAR[:, None] - R_STAR[None, :])
    Wm = S * S.T
    np.fill_diagonal(Wm, 0)
    F = (np.diag(Wm.sum(1)) - Wm) * 2 / (k * (k - 1))            # each unordered pair has probability 2/(k(k-1))
    cov_p = Cm @ np.linalg.pinv(F) @ Cm
    pred_p = math.sqrt(np.trace(cov_p) / k)
    print(f"delta-method prediction, RMSE x sqrt(n): demos {pred_d:.2f}, comparisons {pred_p:.2f}")
    big = rows[-1]
    print(f"  measured at n = {big['n']} (root of the mean squared error over seeds, x sqrt(n)): "
          f"demos {big['rms_demo'] * math.sqrt(big['n']):.2f}, comparisons {big['rms_pair'] * math.sqrt(big['n']):.2f}")
    for row in rows:
        if row["n"] in (100, 400):
            print(f"  per-completion RMS error at n = {row['n']}: demos {row['item_demo']}, comparisons {row['item_pair']}")
    OUT["C"] = {"r_star": R_STAR.tolist(), "pi": pi.round(6).tolist(), "rows": rows, "seeds": seeds,
                "pred_demo": pred_d, "pred_pair": pred_p}


# ----------------------------------------------------------------------------------------------- D
def part_d():
    print("\n## D. Small exact numbers used by the scenes")
    res = {}
    # Discounted return of the scene's reward sequence.
    rew = [0.0, 1.0, 0.0, 2.0]
    for gam in (0.9, 1.0):
        G = 0.0
        out = []
        for r in reversed(rew):
            G = r + gam * G
            out.append(G)
        out = out[::-1]
        print(f"rewards {rew}, gamma {gam}: reward-to-go {np.round(out, 4).tolist()}")
        res[f"rtg_{gam}"] = out
    # Reward only at the last of L tokens: return seen from the first token = gamma^(L-1) r.
    for L in (10, 100, 500):
        print(f"  reward 1 at token {L}, gamma 0.99: return at token 1 = {0.99 ** (L - 1):.4f}")
    # Value iteration on the chain: states 0..3, goal after state 3 pays 1, gamma 0.9, actions left/right.
    gam, n = 0.9, 4
    V = np.zeros(n)
    sweeps = []
    for it in range(6):
        Vn = V.copy()
        for s in range(n):
            right = 1.0 if s == n - 1 else gam * V[s + 1]
            left = gam * V[max(s - 1, 0)]
            Vn[s] = max(right, left)
        V = Vn
        sweeps.append(V.round(6).tolist())
    print(f"value iteration on the 4-state chain, gamma 0.9: {sweeps}")
    assert np.allclose(V, [0.729, 0.81, 0.9, 1.0])
    res["vi"] = sweeps
    # Q-learning episodes on the same chain, alpha 0.5, always moving right (the scene's episodes).
    Q = np.zeros((n, 2))
    log = []
    for ep in range(3):
        for s in range(n):
            r = 1.0 if s == n - 1 else 0.0
            target = r if s == n - 1 else r + gam * Q[s + 1].max()
            delta = target - Q[s, 1]
            Q[s, 1] += 0.5 * delta
            log.append([ep, s, r, round(float(target), 6), round(float(delta), 6), round(float(Q[s, 1]), 6)])
    print("Q-learning, alpha 0.5, three episodes moving right: (episode, state, r, target, delta, new Q):")
    for row in log:
        print("   ", row)
    res["q"] = log
    # Money pump, Ramsey bet, utilitarian sums.
    print("Ramsey: indifferent between 0.30 for sure and 1 if E (utility linear in money) -> P(E) = 0.30")
    U = {"rater 1": [1.0, 0.9, 0.0], "rater 2": [0.0, 1.0, 0.2], "rater 3": [0.6, 0.0, 1.0]}
    tot = np.sum(list(U.values()), axis=0)
    print(f"utilitarian sum with intensities {U}: A {tot[0]:.1f}, B {tot[1]:.1f}, C {tot[2]:.1f}")
    res["util"] = {"U": U, "sum": tot.tolist()}
    # Rater 'first-position' bias: if unsure (p = 0.5) picks the first shown 60% of the time.
    OUT["D"] = res


def main():
    t0 = time.time()
    print(f"# ch10_preferences.py  {time.strftime('%Y-%m-%d %H:%M')}  numpy {np.__version__}{'  QUICK' if QUICK else ''}")
    part_a()
    part_b()
    part_c()
    part_d()
    print(f"\ndone in {time.time() - t0:.0f} s")
    if not QUICK:
        text = json.dumps(OUT, separators=(",", ":"))
        (HERE / "data" / "ch10-results.json").write_text(text + "\n", encoding="utf-8")
        (HERE / "assets" / "ch10-data.js").write_text(
            "/* Generated by checks/ch10_preferences.py from data/ch10-results.json. Do not edit. */\nwindow.CH10 = " + text + ";\n",
            encoding="utf-8")


if __name__ == "__main__":
    main()
