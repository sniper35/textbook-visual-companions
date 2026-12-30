#!/usr/bin/env python3
"""Every number on the Chapter 4 page (ch04.html, matrix estimation) of the Rigollet HDS companion.

    .venv/bin/python books/rigollet-hds/checks/ch04_matrix.py

The notes have no code. Each block below sets up the chapter's model, predicts a number by hand (an
identity, a deterministic inequality, or a known limit) and asserts the measurement against it with a
tolerance sized to the error (rounding: a few hundred eps times the norms; Monte Carlo: standard errors).
Figure 4.1 of the notes (a PCA map of 1,387 Europeans) has no public copy; block 10 uses ESL's NCI60
microarray (64 cell lines x 6,830 genes) through books/hastie-esl/checks/esl_data.py as a disclosed
stand-in. Writes data/ch04-matrix.json, a dated log and assets/ch04-data.js (window.CH04).
"""
import itertools
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE.parent / "hastie-esl" / "checks"))
from esl_data import load  # noqa: E402  (pinned loader: fetches, caches, checks SHA-256)

SEED = 20261210
EPS = np.finfo(float).eps
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    LOG.append(s)
    print(s)


def r4(a, k=4):
    return np.round(np.asarray(a, dtype=float), k).tolist()


def orth(rng, m, k):
    q, _ = np.linalg.qr(rng.standard_normal((m, k)))
    return q


def svt_hard(y, thr):
    u, s, vt = np.linalg.svd(y, full_matrices=False)
    keep = s > thr
    return (u[:, keep] * s[keep]) @ vt[keep], int(keep.sum())


def svt_soft(y, thr):
    u, s, vt = np.linalg.svd(y, full_matrices=False)
    return (u * np.maximum(s - thr, 0)) @ vt


def lemma42(sig, d, T, delta):
    """Lemma 4.2: ||A||_op <= 4 sig sqrt(log(12)(d v T)) + 2 sig sqrt(2 log(1/delta)) w.p. 1 - delta."""
    return 4 * sig * math.sqrt(math.log(12) * max(d, T)) + 2 * sig * math.sqrt(2 * math.log(1 / delta))


def sin_angle(u, v):
    c = min(1.0, abs(float(u @ v)) / (np.linalg.norm(u) * np.linalg.norm(v)))
    return math.sqrt(max(0.0, 1 - c * c))


def main():
    out = {"seed": SEED}

    # ------------------------------------------------------------- 1. SVD and the variational formula
    A = np.array([[1.8, 0.9], [0.4, 1.1]])
    U, lam, Vt = np.linalg.svd(A)
    ang = np.linspace(0, 2 * np.pi, 7200, endpoint=False)
    xs = np.stack([np.cos(ang), np.sin(ang)])
    stretch = np.linalg.norm(A @ xs, axis=0)
    i = int(np.argmax(stretch))
    # grid step h = 2pi/7200: the max of a smooth periodic function is found to O(h^2) relative
    h = 2 * np.pi / 7200
    assert abs(stretch[i] - lam[0]) <= lam[0] * h * h, (stretch[i], lam[0])
    assert abs(stretch.min() - lam[1]) <= lam[0] * h * h
    # A A^T u_j = lam_j^2 u_j
    res = max(np.linalg.norm(A @ A.T @ U[:, j] - lam[j] ** 2 * U[:, j]) for j in range(2))
    assert res < 100 * EPS * lam[0] ** 2
    say(f"[1] A = {A.tolist()}: singular values {lam.round(6).tolist()}, max |Ax|/|x| on a 7200-point circle "
        f"{stretch[i]:.6f} at {math.degrees(ang[i]):.2f} deg; residual of AA^T u = lam^2 u {res:.1e}")
    v1 = Vt[0] * np.sign(Vt[0, 0])
    out["svd"] = {"A": A.tolist(), "lam": lam.tolist(), "U": (U * np.sign(U[0])).tolist(),
                  "V": (Vt.T * np.sign(Vt[:, 0])).tolist(), "argmax_deg": math.degrees(math.atan2(v1[1], v1[0])),
                  "grid_max": float(stretch[i]), "grid_min": float(stretch.min()), "resid": float(res)}

    # ------------------------------------------------------------- 2. entrywise and Schatten norms
    rng = np.random.default_rng(SEED + 2)
    lamB = np.array([5.0, 3.0, 1.5, 0.0, 0.0])
    B = orth(rng, 6, 5) @ np.diag(lamB) @ orth(rng, 5, 5).T
    sB = np.linalg.svd(B, compute_uv=False)
    ent = {"l1": float(np.abs(B).sum()), "l2": float(np.sqrt((B ** 2).sum())), "linf": float(np.abs(B).max()),
           "l0": int((np.abs(B) > 1e-12).sum())}
    sch = {"S1": float(sB.sum()), "S2": float(np.sqrt((sB ** 2).sum())), "Sinf": float(sB[0]),
           "rank": int((sB > 1e-10 * sB[0]).sum())}
    tol = 200 * EPS * sch["S1"]
    assert abs(ent["l2"] - sch["S2"]) < tol, "Frobenius = Schatten-2"
    assert sch["Sinf"] <= sch["S2"] + tol and sch["S2"] <= sch["S1"] + tol
    assert sch["S1"] <= math.sqrt(sch["rank"]) * sch["S2"] + tol
    assert sch["rank"] == 3
    say(f"[2] 6x5 matrix with singular values {lamB.tolist()}: |B|_1 {ent['l1']:.4f}, |B|_2 {ent['l2']:.6f}, "
        f"|B|_inf {ent['linf']:.4f}, |B|_0 {ent['l0']}; ||B||_1 {sch['S1']:.4f}, ||B||_2 {sch['S2']:.6f}, "
        f"||B||_inf {sch['Sinf']:.4f}, rank {sch['rank']}")
    out["norms"] = {"B": r4(B, 6), "lam": r4(sB, 6), "ent": ent, "sch": sch}

    # ------------------------------------------------------------- 3. Weyl, Hoffman-Wielandt, Hoelder
    rng = np.random.default_rng(SEED + 3)
    A3 = rng.standard_normal((8, 6))
    B3 = A3 + 0.45 * rng.standard_normal((8, 6))
    sa, sb = np.linalg.svd(A3, compute_uv=False), np.linalg.svd(B3, compute_uv=False)
    ex = {"sa": sa.tolist(), "sb": sb.tolist(), "weyl_lhs": float(np.abs(sa - sb).max()),
          "op": float(np.linalg.norm(A3 - B3, 2)), "hw_lhs": float(((sa - sb) ** 2).sum()),
          "fro2": float(np.linalg.norm(A3 - B3) ** 2), "inner": float(np.sum(A3 * B3)),
          "holder": float(sa.sum() * sb[0])}
    ratios = {"weyl": [], "hw": [], "holder": []}
    for t in range(4000):
        m, k = rng.integers(2, 12, size=2)
        Aa = rng.standard_normal((m, k)) * rng.uniform(0.2, 3)
        Bb = Aa + rng.uniform(0.01, 3) * rng.standard_normal((m, k)) if t % 2 else rng.standard_normal((m, k))
        a, b = np.linalg.svd(Aa, compute_uv=False), np.linalg.svd(Bb, compute_uv=False)
        ratios["weyl"].append(np.abs(a - b).max() / np.linalg.norm(Aa - Bb, 2))
        ratios["hw"].append(((a - b) ** 2).sum() / np.linalg.norm(Aa - Bb) ** 2)
        q = [1, 2, np.inf][t % 3]
        p = {1: np.inf, 2: 2, np.inf: 1}[q]
        sch_q = lambda s, qq: s.max() if qq == np.inf else (s ** qq).sum() ** (1 / qq)
        ratios["holder"].append(abs(np.sum(Aa * Bb)) / (sch_q(a, q) * sch_q(b, p)))
    mx = {k: float(max(v)) for k, v in ratios.items()}
    for k, v in mx.items():
        assert v <= 1 + 1e-12, (k, v)       # each ratio is at most 1 up to rounding in an SVD of size <= 11
    say(f"[3] example: max gap {ex['weyl_lhs']:.4f} <= ||A-B||_op {ex['op']:.4f}; sum of squared gaps "
        f"{ex['hw_lhs']:.4f} <= ||A-B||_F^2 {ex['fro2']:.4f}; <A,B> {ex['inner']:.3f} <= ||A||_1||B||_op {ex['holder']:.3f}. "
        f"Over 4000 random pairs the largest ratios are Weyl {mx['weyl']:.4f}, HW {mx['hw']:.4f}, Hoelder {mx['holder']:.4f}")
    out["ineq"] = {"ex": ex, "max": mx, "trials": 4000,
                   "hist_weyl": np.histogram(ratios["weyl"], bins=20, range=(0, 1))[0].tolist(),
                   "hist_hw": np.histogram(ratios["hw"], bins=20, range=(0, 1))[0].tolist()}

    # ------------------------------------------------------------- 4. the multivariate model, row-sparse and low rank
    rng = np.random.default_rng(SEED + 4)
    n4, d4, T4 = 20, 12, 8
    X4 = rng.standard_normal((n4, d4))
    Th = np.zeros((d4, T4))
    rows = [1, 4, 9]
    Th[rows] = rng.choice([-1, 1], size=(3, T4)) * rng.uniform(0.6, 1.4, size=(3, T4))
    E4 = 0.5 * rng.standard_normal((n4, T4))
    Y4 = X4 @ Th + E4
    svTh = np.linalg.svd(Th, compute_uv=False)
    Lr = orth(rng, d4, 2) @ np.diag([4.0, 2.0]) @ orth(rng, T4, 2).T
    svL = np.linalg.svd(Lr, compute_uv=False)
    assert (svTh > 1e-10).sum() == 3 and (svL > 1e-10).sum() == 2
    YL = X4 @ Lr + E4                                       # the responses that go with the dense rank-2 Theta*
    assert (np.abs(Lr) > 1e-12).all()
    say(f"[4] row-sparse Theta* (rows {rows}) has singular values {svTh.round(3).tolist()}: rank 3; "
        f"the dense low-rank one has rank 2, |Theta|_0 = {(np.abs(Lr) > 1e-12).sum()} of {d4 * T4}")
    out["model"] = {"n": n4, "d": d4, "T": T4, "rows": rows, "X": r4(X4, 2), "Th": r4(Th, 3), "E": r4(E4, 3),
                    "Y": r4(Y4, 3), "YL": r4(YL, 3), "svTh": r4(svTh), "L": r4(Lr, 3), "svL": r4(svL)}

    # ------------------------------------------------------------- 5. sGMM and Lemma 4.2
    rng = np.random.default_rng(SEED + 5)
    n, d, T, sig, delta = 200, 40, 30, 1.0, 0.05
    Q = orth(rng, n, d)
    X = math.sqrt(n) * Q                                   # ORT: X^T X = n I_d
    assert np.abs(X.T @ X - n * np.eye(d)).max() < 200 * EPS * n
    reps = 4000
    ops = np.empty(reps)
    for r in range(reps):
        E = sig * rng.standard_normal((n, T))
        F = X.T @ E / n
        ops[r] = np.linalg.norm(F, 2)
    gord = sig * (math.sqrt(d) + math.sqrt(T)) / math.sqrt(n)  # Gordon: E||G||_op <= sqrt(d) + sqrt(T) for N(0,1) entries
    lem = lemma42(sig / math.sqrt(n), d, T, delta)
    q95, mean, se = float(np.quantile(ops, 0.95)), float(ops.mean()), float(ops.std() / math.sqrt(reps))
    assert mean <= gord + 3 * se, (mean, gord)
    assert q95 <= lem and float((ops > lem).mean()) <= delta
    say(f"[5] n={n}, d={d}, T={T}, sigma=1, ORT: ||F||_op mean {mean:.4f} +- {se:.4f} (Gordon's bound "
        f"(sqrt d + sqrt T)/sqrt n = {gord:.4f}), 95% quantile {q95:.4f}, max {ops.max():.4f}; "
        f"Lemma 4.2 at delta = 0.05 gives {lem:.4f} ({lem / q95:.1f} times the quantile)")
    hist = np.histogram(ops, bins=30, range=(0.7, 1.0))
    out["lemma"] = {"n": n, "d": d, "T": T, "delta": delta, "mean": mean, "se": se, "q95": q95, "max": float(ops.max()),
                    "gordon": gord, "lemma": lem, "edges": r4(hist[1]), "counts": hist[0].tolist(), "reps": reps}

    # ------------------------------------------------------------- 6. singular value thresholding (Definition 4.1, Theorem 4.3)
    tau_book = lemma42(sig / math.sqrt(n), d, T, delta)    # (4.3): 2 tau = 8 sig sqrt(...) + 4 sig sqrt(...), so tau = this
    tau_p = gord * 1.1                                     # a working threshold at the noise level, ~ 1.1 E||F||_op
    rng = np.random.default_rng(SEED + 6)
    lam_ex = np.array([3.0, 2.0, 1.4, 0.5])
    U6, V6 = orth(rng, d, 4), orth(rng, T, 4)
    Th6 = U6 @ np.diag(lam_ex) @ V6.T
    y6 = Th6 + X.T @ (sig * rng.standard_normal((n, T))) / n
    sy = np.linalg.svd(y6, compute_uv=False)
    est_b, kb = svt_hard(y6, 2 * tau_book)
    est_p, kp = svt_hard(y6, 2 * tau_p)
    ex6 = {"lam": lam_ex.tolist(), "sy": r4(sy[:20]), "tau_book": tau_book, "tau_p": tau_p, "kept_book": kb, "kept_p": kp,
           "err_book": float(np.linalg.norm(est_b - Th6) ** 2), "err_p": float(np.linalg.norm(est_p - Th6) ** 2),
           "err_y": float(np.linalg.norm(y6 - Th6) ** 2), "Fop": float(np.linalg.norm(y6 - Th6, 2))}
    # the proof of Theorem 4.3 thresholds at 2 tau, twice the noise level; what does one noise level (tau_p itself) do?
    est_1, k1 = svt_hard(y6, tau_p)
    ex6["kept_1"], ex6["err_1"] = k1, float(np.linalg.norm(est_1 - Th6) ** 2)
    rng6 = np.random.default_rng(SEED + 106)
    many = {"book": [], "two": [], "one": [], "y": []}
    for _ in range(400):
        Tm = orth(rng6, d, 4) @ np.diag(lam_ex) @ orth(rng6, T, 4).T
        ym = Tm + sig / math.sqrt(n) * rng6.standard_normal((d, T))       # F has N(0, sigma^2/n) entries under ORT
        for key, thr in (("book", 2 * tau_book), ("two", 2 * tau_p), ("one", tau_p), ("y", 0.0)):
            many[key].append(float(np.linalg.norm(svt_hard(ym, thr)[0] - Tm) ** 2))
    ex6["many"] = {key: [float(np.mean(v)), float(np.std(v) / math.sqrt(400))] for key, v in many.items()}
    assert abs(ex6["many"]["y"][0] - d * T / n) < 4 * ex6["many"]["y"][1]          # E||F||_F^2 = dT/n = 6
    say(f"[6] the next line's example with the threshold at one noise level {tau_p:.3f}: keeps {k1}, error {ex6['err_1']:.3f}. Means over 400 "
        "draws (+- standard error): " + ", ".join(f"{key} {v[0]:.3f} +- {v[1]:.3f}" for key, v in ex6["many"].items()))
    # Weyl on this example: |lam_hat_j - lam_j| <= ||F||_op
    full = np.concatenate([lam_ex, np.zeros(len(sy) - 4)])
    assert np.abs(sy - full).max() <= ex6["Fop"] * (1 + 1e-12)
    say(f"[6] example: tau from (4.3) is {tau_book:.3f} (threshold 2tau = {2 * tau_book:.3f}) and keeps {kb} of "
        f"y's singular values {sy[:5].round(3).tolist()}...; a threshold at 2 x {tau_p:.3f} keeps {kp}; "
        f"errors ||.-Theta*||_F^2: book tau {ex6['err_book']:.3f}, working tau {ex6['err_p']:.3f}, y itself {ex6['err_y']:.3f}")
    # rate sweep: strong signal of rank r, error ~ sig^2 r (d + T - r) / n (the dimension of rank-r matrices)
    sweep = []
    for rk in (1, 2, 4, 8, 12, 16):
        errs, held = [], 0
        for _ in range(150):
            Thr = orth(rng, d, rk) @ (5.0 * np.eye(rk)) @ orth(rng, T, rk).T
            F = X.T @ (sig * rng.standard_normal((n, T))) / n
            est, k = svt_hard(Thr + F, 2 * tau_p)
            e = float(np.linalg.norm(est - Thr) ** 2)
            errs.append(e)
            if np.linalg.norm(F, 2) <= tau_p:              # Theorem 4.3's event: then the bound is deterministic
                held += 1
                assert e <= 144 * rk * tau_p ** 2
        errs = np.array(errs)
        pred = sig ** 2 * rk * (d + T - rk) / n
        sweep.append({"r": rk, "mean": float(errs.mean()), "se": float(errs.std() / math.sqrt(len(errs))),
                      "pred": pred, "bound": 144 * rk * tau_p ** 2, "bound_book": 144 * rk * tau_book ** 2,
                      "ls": sig ** 2 * d * T / n, "held": held})
        assert abs(errs.mean() - pred) < 0.12 * pred + 3 * errs.std() / math.sqrt(len(errs)), (rk, errs.mean(), pred)
    say("[6] sweep, lam_j = 5: r, mean error, prediction sig^2 r(d+T-r)/n, 144 r tau^2: " +
        "; ".join(f"{s['r']}: {s['mean']:.3f} vs {s['pred']:.3f} (<= {s['bound']:.0f}, event held {s['held']}/150)" for s in sweep))
    out["svt"] = {"ex": ex6, "sweep": sweep, "ls": sig ** 2 * d * T / n}

    # ------------------------------------------------------------- 7. penalisation by rank (Theorem 4.4) and nuclear norm (Remark 4.5)
    rng = np.random.default_rng(SEED + 7)
    n7, d7, T7 = 100, 30, 20
    X7 = rng.standard_normal((n7, d7))
    Th7 = orth(rng, d7, 3) @ np.diag([3.0, 2.2, 1.8]) @ orth(rng, T7, 3).T
    tau7 = (math.sqrt(d7) + math.sqrt(T7)) * sig / math.sqrt(n7) * 1.1
    tau7_book = lemma42(sig / math.sqrt(n7), d7, T7, delta)
    Phi, sX, _ = np.linalg.svd(X7, full_matrices=False)

    def rank_pen(Y, tau):
        Yb = Phi @ (Phi.T @ Y)                              # projection onto the column span of X
        u, s, vt = np.linalg.svd(Yb, full_matrices=False)
        crit = [(np.linalg.norm(Y - Yb) ** 2 + (s[k:] ** 2).sum()) / n7 + 2 * tau ** 2 * k for k in range(len(s) + 1)]
        k = int(np.argmin(crit))
        return (u[:, :k] * s[:k]) @ vt[:k], k, crit, s

    E7 = sig * rng.standard_normal((n7, T7))
    Y7 = X7 @ Th7 + E7
    fit, k7, crit7, s7 = rank_pen(Y7, tau7)
    # the minimiser over rank-k matrices is the truncated SVD of Ybar (Hoffman-Wielandt); compare 300 random rank-k fits
    Yb7 = Phi @ (Phi.T @ Y7)
    best = np.linalg.norm(Yb7 - fit) ** 2
    for _ in range(300):
        Z = Phi @ rng.standard_normal((d7, k7)) @ rng.standard_normal((k7, T7))
        c = np.linalg.lstsq(Z.reshape(-1, 1), Yb7.reshape(-1), rcond=None)[0][0]
        assert np.linalg.norm(Yb7 - c * Z) ** 2 >= best
    kcount = int((s7 ** 2 / n7 > 2 * tau7 ** 2).sum())
    assert kcount == k7, "rank penalisation = hard SVT of Ybar at sqrt(2n) tau"
    err7 = float(np.linalg.norm(fit - X7 @ Th7) ** 2 / n7)
    sv_sig = np.linalg.svd(X7 @ Th7, compute_uv=False)[:3]
    say(f"[7] n={n7}, d={d7}, T={T7}, Gaussian design: criterion minimised at k = {k7} (rank 3); "
        f"lam_j(Ybar)^2/n = {(s7[:6] ** 2 / n7).round(3).tolist()} against 2tau^2 = {2 * tau7 ** 2:.3f}; "
        f"(1/n)||X Theta_rk - X Theta*||^2 = {err7:.4f}, bound 8 r tau^2 = {8 * 3 * tau7 ** 2:.3f}")
    # repetitions: error of rank penalisation, and of nuclear norm penalisation (Remark 4.5) by cvxpy
    import cvxpy as cp
    errs_rk, errs_nuc, ks = [], [], []
    S7, step = X7 @ Th7, n7 / (2 * np.linalg.norm(X7, 2) ** 2)
    taus7 = [round(0.1 * i, 1) for i in range(1, 23)]
    grid_nuc, deshrunk, solver_gap = [], [], 0.0

    def nuc_fista(Y, tau, Z):                                  # accelerated proximal gradient for Remark 4.5's program
        A, b, V, t = 2 / n7 * X7.T @ X7, 2 / n7 * X7.T @ Y, Z, 1.0
        for _ in range(5000):
            Zn = svt_soft(V - step * (A @ V - b), step * tau)
            tn = (1 + math.sqrt(1 + 4 * t * t)) / 2
            V, done = Zn + (t - 1) / tn * (Zn - Z), np.abs(Zn - Z).max() < 1e-10
            Z, t = Zn, tn
            if done:
                break
        return Z
    tau_nuc = 2 * (math.sqrt(d7) + math.sqrt(T7)) * sig / math.sqrt(n7) * 1.1   # tau >= (2/n)||X^T E||_op
    for rep in range(30):
        E = sig * rng.standard_normal((n7, T7))
        Y = X7 @ Th7 + E
        f, k, _, _ = rank_pen(Y, tau7)
        ks.append(k)
        e_rk = float(np.linalg.norm(f - X7 @ Th7) ** 2 / n7)
        if np.linalg.norm(Phi.T @ E, 2) <= math.sqrt(n7) * tau7:
            assert e_rk <= 8 * 3 * tau7 ** 2
        errs_rk.append(e_rk)
        if rep < 12:
            Tv = cp.Variable((d7, T7))
            cp.Problem(cp.Minimize(cp.sum_squares(Y - X7 @ Tv) / n7 + tau_nuc * cp.normNuc(Tv))).solve(solver=cp.SCS, eps=1e-7, max_iters=20000)
            errs_nuc.append(float(np.linalg.norm(X7 @ Tv.value - X7 @ Th7) ** 2 / n7))
            row, Zw = [], np.zeros((d7, T7))
            Zf = nuc_fista(Y, tau_nuc, Zw)
            solver_gap = max(solver_gap, float(np.abs(Zf - Tv.value).max()))
            # undo the shrinkage: keep the row and column spaces of the fit, refit inside them by least squares
            uu, su, vv = np.linalg.svd(X7 @ Zf, full_matrices=False)
            ku = int((su > 1e-6 * su[0]).sum())
            Yb_ = Phi @ (Phi.T @ Y)
            deshrunk.append((ku, float(np.linalg.norm(uu[:, :ku] @ (uu[:, :ku].T @ Yb_ @ vv[:ku].T) @ vv[:ku] - S7) ** 2 / n7)))
            for tv in reversed(taus7):
                Zw = nuc_fista(Y, tv, Zw)
                row.append(float(np.linalg.norm(X7 @ Zw - S7) ** 2 / n7))
            grid_nuc.append(row[::-1])
    say(f"[7] 30 repetitions: rank penalisation picks k = 3 in {ks.count(3)}/30, mean error {np.mean(errs_rk):.4f} "
        f"+- {np.std(errs_rk) / math.sqrt(30):.4f}; nuclear norm (cvxpy, SCS, tau = {tau_nuc:.3f}) on 12 of them "
        f"{np.mean(errs_nuc):.4f} +- {np.std(errs_nuc) / math.sqrt(12):.4f}; rank-penalised on the same 12 {np.mean(errs_rk[:12]):.4f}")
    assert solver_gap < 1e-4, solver_gap                       # two solvers, one answer
    gm = np.mean(grid_nuc, axis=0)
    ib = int(np.argmin(gm))
    assert 0 < ib < len(taus7) - 1, "best tau inside the grid"
    rng7 = np.random.default_rng(SEED + 107)
    lvl = np.array([2 / n7 * np.linalg.norm(X7.T @ rng7.standard_normal((n7, T7)), 2) for _ in range(2000)])
    gd = np.array(errs_nuc) - np.array(errs_rk[:12])
    gb = np.array(grid_nuc)[:, ib] - np.array(errs_rk[:12])
    assert gb.mean() > 4 * gb.std() / math.sqrt(12)
    say(f"[7] nuclear norm over tau = 0.1..2.2 (proximal gradient, agrees with cvxpy to {solver_gap:.0e}): best mean error "
        f"{gm[ib]:.4f} +- {np.std(np.array(grid_nuc)[:, ib]) / math.sqrt(12):.4f} at tau = {taus7[ib]}; minus rank penalisation on the same 12 draws "
        f"{gb.mean():.4f} +- {gb.std() / math.sqrt(12):.4f} (at tau = {tau_nuc:.3f}: {gd.mean():.4f}). At tau = {tau_nuc:.3f} the fit has rank "
        f"{sorted(set(k for k, _ in deshrunk))}, and refitting inside its row and column spaces gives {np.mean([e for _, e in deshrunk]):.4f}. "
        f"(2/n)||X^T E||_op: mean {lvl.mean():.3f}, below {tau_nuc:.3f} in {100 * (lvl <= tau_nuc).mean():.0f}% of 2000 draws")
    out["rank"] = {"nuc_best": float(gm[ib]), "nuc_best_tau": taus7[ib], "nuc_deshrunk": float(np.mean([e for _, e in deshrunk])),
                   "lvl_mean": float(lvl.mean()), "lvl_share": float((lvl <= tau_nuc).mean()), "n": n7, "d": d7, "T": T7, "tau": tau7, "tau_book": tau7_book, "k": k7,
                   "crit": r4(crit7[:T7 + 1]), "sv2n": r4(s7 ** 2 / n7), "err": err7, "bound": 8 * 3 * tau7 ** 2,
                   "sv_signal": r4(sv_sig), "k_count3": ks.count(3), "mean_rk": float(np.mean(errs_rk)),
                   "se_rk": float(np.std(errs_rk) / math.sqrt(30)), "mean_nuc": float(np.mean(errs_nuc)),
                   "se_nuc": float(np.std(errs_nuc) / math.sqrt(12)), "mean_rk12": float(np.mean(errs_rk[:12])),
                   "tau_nuc": tau_nuc, "fit_resid": float(np.linalg.norm(Y7 - Yb7) ** 2 / n7)}

    # ------------------------------------------------------------- 8. covariance estimation (Theorem 4.6)
    rng = np.random.default_rng(SEED + 8)
    cov = []
    for dd in (10, 40, 160):
        for nn in (20, 40, 80, 160, 320, 640, 1280, 2560, 5120):
            vals = []
            for _ in range(60):
                Z = rng.standard_normal((nn, dd))
                S = Z.T @ Z / nn
                ev = np.linalg.eigvalsh(S - np.eye(dd))
                vals.append(max(abs(ev[0]), abs(ev[-1])))
            g = dd / nn
            pred = 2 * math.sqrt(g) + g                  # the Marchenko-Pastur edge (1 + sqrt g)^2 - 1
            m, s = float(np.mean(vals)), float(np.std(vals) / math.sqrt(60))
            cov.append({"d": dd, "n": nn, "mean": m, "se": s, "pred": pred, "rate": max(math.sqrt(g), g)})
    for c in cov:
        if c["n"] >= 4 * c["d"] and c["d"] >= 40:            # d = 10 is too small for the limiting edge
            assert abs(c["mean"] - c["pred"]) < 0.09 * c["pred"], c
    off = lambda sel: max(abs(c["mean"] / c["pred"] - 1) for c in cov if sel(c))
    dev = {"far": off(lambda c: c["n"] >= 4 * c["d"] and c["d"] >= 40), "d40": off(lambda c: c["d"] >= 40), "d10": off(lambda c: c["d"] == 10)}
    # whitening (book p. 92) needs more than X ~ subG(||Sigma||_op): X_2 in {-1, 0, 1} with P(X_2 = +-1) = e/2 is subG(1)
    # with variance e, but X_2/sqrt(e) has E exp(s X_2/sqrt(e)) = 1 + e(cosh(s/sqrt e) - 1), far above exp(s^2/2)
    e_, sg_ = 0.01, np.linspace(-30, 30, 6001)
    assert (np.log1p(e_ * (np.cosh(sg_) - 1)) <= sg_ ** 2 / 2 + 1e-12).all()
    white = 1 + e_ * (math.cosh(1 / math.sqrt(e_)) - 1)
    assert white > math.exp(0.5)
    say(f"[8] whitening: X_2 = +-1 with probability {e_ / 2} each is subG(1); X_2/sd has E exp(X_2/sd) = {white:.1f} > exp(1/2) = {math.exp(0.5):.2f}")
    cst = [c["mean"] / c["rate"] for c in cov]
    say(f"[8] Sigma = I: ||Sigma_hat - I||_op / (sqrt(d/n) v d/n) ranges over {min(cst):.2f}..{max(cst):.2f} "
        f"across d in (10, 40, 160), n in 20..5120; the edge 2 sqrt(g) + g is off by at most "
        f"{100 * dev['far']:.1f}% for n >= 4d and d >= 40, {100 * dev['d40']:.1f}% for d >= 40, {100 * dev['d10']:.1f}% for d = 10")
    say("[8] " + "; ".join(f"d={c['d']} n={c['n']}: {c['mean']:.4f} (edge {c['pred']:.4f})" for c in cov if c["d"] == 40))
    out["cov"] = {"rows": cov, "cmin": min(cst), "cmax": max(cst), "dev": dev}

    # ------------------------------------------------------------- 9. Figure 4.2 and the spiked model in two dimensions
    rng = np.random.default_rng(SEED + 9)
    v = np.array([math.cos(math.radians(14)), math.sin(math.radians(14))])
    a = rng.standard_normal(20)
    z0 = rng.standard_normal((20, 2))
    fig = {"v": v.tolist(), "a": r4(a), "z": r4(z0), "rows": []}
    for s_ in (0.05, 0.15, 0.3, 0.6, 1.0):
        Xs = a[:, None] * v + s_ * z0
        S = Xs.T @ Xs / 20
        w, V = np.linalg.eigh(S)
        vh = V[:, -1] * np.sign(V[:, -1] @ v)
        reps_ang = []
        for _ in range(4000):
            Xr = rng.standard_normal(20)[:, None] * v + s_ * rng.standard_normal((20, 2))
            wr, Vr = np.linalg.eigh(Xr.T @ Xr / 20)
            reps_ang.append(math.degrees(math.asin(sin_angle(Vr[:, -1], v))))
        fig["rows"].append({"sigma": s_, "theta": 1 / s_ ** 2, "vhat": vh.tolist(),
                            "deg": math.degrees(math.asin(sin_angle(vh, v))), "eig": w[::-1].tolist(),
                            "mean_deg": float(np.mean(reps_ang)), "q90_deg": float(np.quantile(reps_ang, 0.9))})
    # population check: Sigma = v v^T + sig^2 I has top eigenvector v, eigenvalue 1 + sig^2
    S_pop = np.outer(v, v) + 0.09 * np.eye(2)
    w, V = np.linalg.eigh(S_pop)
    assert abs(w[-1] - 1.09) < 100 * EPS and sin_angle(V[:, -1], v) < 1e-7
    say("[9] Figure 4.2, n = 20 in the plane: angle of v_hat to v for sigma " +
        ", ".join(f"{r['sigma']}: {r['deg']:.2f} deg (mean over 4000 samples {r['mean_deg']:.2f})" for r in fig["rows"]))
    out["fig42"] = fig

    # ------------------------------------------------------------- 10. Figure 4.1 stand-in: PCA of the NCI60 microarray
    nci = load("nci")                                         # 6830 genes x 64 cell lines, ESL / ElemStatLearn
    G = np.asarray(nci.values, dtype=float).T                 # 64 x 6830
    labels = [str(s) for s in nci.coords["dim_1"].values]
    assert G.shape == (64, 6830)
    Gc = G - G.mean(axis=0)
    Uu, ss, Vt10 = np.linalg.svd(Gc, full_matrices=False)
    ev = ss ** 2 / 63                                         # eigenvalues of the sample covariance (divisor n - 1)
    scores = Uu[:, :2] * ss[:2]
    # recompute PC1's eigenvalue from the covariance for a residual check
    pc1 = Vt10[0]
    lam1 = float(pc1 @ (Gc.T @ (Gc @ pc1)) / 63)
    assert abs(lam1 - ev[0]) < 1e3 * EPS * ev[0]
    frac = ev / ev.sum()
    trunc = []
    order = np.argsort(-np.abs(pc1))
    for k in (10, 30, 100, 300, 1000, 3000, 6830):
        u = np.zeros_like(pc1)
        u[order[:k]] = pc1[order[:k]]
        u /= np.linalg.norm(u)
        q = float(u @ (Gc.T @ (Gc @ u)) / 63)
        trunc.append({"k": k, "ratio": q / ev[0]})
    # sign convention: PC1 positive on the leukemia lines' mean, so the picture does not flip between runs
    leuk = [i for i, l in enumerate(labels) if l.startswith("LEUK")]
    if scores[leuk, 0].mean() < 0:
        scores[:, 0] *= -1
    mel = [i for i, l in enumerate(labels) if l == "MELANOMA"]
    if scores[mel, 1].mean() < 0:
        scores[:, 1] *= -1
    say(f"[10] NCI60 (64 x 6830): top eigenvalues {ev[:5].round(2).tolist()}, PC1 and PC2 explain "
        f"{100 * frac[0]:.1f}% and {100 * frac[1]:.1f}% of the variance; d / n = {6830 / 64:.1f}. "
        f"PC1 truncated to its k largest loadings keeps this share of lambda_1: " +
        ", ".join(f"k={t['k']}: {t['ratio']:.3f}" for t in trunc))
    from collections import Counter
    tissue = ["LEUKEMIA" if l.startswith("K562") else "BREAST" if l.startswith("MCF7") else l for l in labels]
    grp = {"upper": Counter(t for t, (a_, b_) in zip(tissue, scores) if b_ > 30),
           "right": Counter(t for t, (a_, b_) in zip(tissue, scores) if a_ > 20 and b_ > 3),
           "lower_right": Counter(t for t, (a_, b_) in zip(tissue, scores) if a_ > 11 and b_ < -6)}
    tot = Counter(tissue)
    assert grp["right"] == {"LEUKEMIA": 8} and tot["LEUKEMIA"] == 8
    assert grp["upper"] == {"MELANOMA": 7, "BREAST": 2} and tot["MELANOMA"] == 8
    assert grp["lower_right"] == {"COLON": 7, "BREAST": 4} and tot["COLON"] == 7
    say(f"[10] groups in the PC plane: PC2 > 30 {dict(grp['upper'])}; PC1 > 20 and PC2 > 3 {dict(grp['right'])}; "
        f"PC1 > 11 and PC2 < -6 {dict(grp['lower_right'])}; totals {dict(tot)}")
    out["nci"] = {"labels": labels, "pc": r4(scores, 2), "ev": r4(ev[:20], 3), "frac": r4(frac[:20], 4),
                  "trunc": trunc, "n": 64, "d": 6830}

    # ------------------------------------------------------------- 11. Davis-Kahan (Theorem 4.8) and Corollary 4.9
    rng = np.random.default_rng(SEED + 11)
    d11, th = 100, 2.0
    v = rng.standard_normal(d11)
    v /= np.linalg.norm(v)
    Sig = th * np.outer(v, v) + np.eye(d11)
    L11 = np.linalg.cholesky(Sig)
    dk = []
    for nn in (25, 50, 100, 200, 400, 800, 1600, 3200):
        sins, bnds, viol = [], [], 0
        for _ in range(80):
            Xn = rng.standard_normal((nn, d11)) @ L11.T
            S = Xn.T @ Xn / nn
            w, V = np.linalg.eigh(S)
            sn = sin_angle(V[:, -1], v)
            b = 2 / th * np.linalg.norm(S - Sig, 2)
            assert sn <= b * (1 + 1e-9), (nn, sn, b)          # Theorem 4.8 holds sample by sample
            sins.append(sn)
            bnds.append(b)
        g = d11 / nn
        bbp = 1 - (1 - g / th ** 2) / (1 + g / th) if g < th ** 2 else 1.0
        dk.append({"n": nn, "sin2": float(np.mean(np.square(sins))), "sin2_se": float(np.std(np.square(sins)) / math.sqrt(80)),
                   "sin": float(np.mean(sins)), "bound": float(np.mean(bnds)), "bbp": bbp,
                   "cor": (1 + th) / th * math.sqrt(g)})
    for r in dk:
        if r["n"] >= 400:
            assert abs(r["sin2"] - r["bbp"]) < 0.1 * r["bbp"] + 4 * r["sin2_se"], r
    say(f"[11] spiked model d={d11}, theta={th}: mean sin(angle) and the mean of (2/theta)||Sigma_hat - Sigma||_op: " +
        "; ".join(f"n={r['n']}: {r['sin']:.3f} <= {r['bound']:.3f}, sin^2 {r['sin2']:.3f} (BBP limit {r['bbp']:.3f})" for r in dk))
    out["dk"] = {"d": d11, "theta": th, "rows": dk}

    # ------------------------------------------------------------- 12. sparse PCA (Theorem 4.10)
    rng = np.random.default_rng(SEED + 12)
    d12, k12, th12 = 100, 3, 2.0
    supp = np.sort(rng.choice(d12, k12, replace=False))
    v = np.zeros(d12)
    v[supp] = 1 / math.sqrt(k12)
    Sig = th12 * np.outer(v, v) + np.eye(d12)
    L12 = np.linalg.cholesky(Sig)
    trip = np.array(list(itertools.combinations(range(d12), k12)))

    def ksparse(S):
        sub = S[trip[:, :, None], trip[:, None, :]]          # (m, k, k) principal submatrices
        w = np.linalg.eigvalsh(sub)[:, -1]
        j = int(np.argmax(w))
        ww, VV = np.linalg.eigh(sub[j])
        u = np.zeros(d12)
        u[trip[j]] = VV[:, -1]
        return u, float(w[j])

    def dist2(u, v):
        return float(min(np.sum((u - v) ** 2), np.sum((u + v) ** 2)))

    sp = []
    example = None
    for nn in (10, 20, 40, 80, 160, 320):
        e_pca, e_sp, hit = [], [], 0
        for rep in range(40):
            Xn = rng.standard_normal((nn, d12)) @ L12.T
            S = Xn.T @ Xn / nn
            w, V = np.linalg.eigh(S)
            u_pca = V[:, -1]
            u_sp, lk = ksparse(S)
            # lam^k_max is the largest top eigenvalue over k x k principal submatrices, attained by u_sp
            assert abs(u_sp @ S @ u_sp - lk) < 1e3 * EPS * lk
            e_pca.append(dist2(u_pca, v))
            e_sp.append(dist2(u_sp, v))
            hit += int(set(np.nonzero(u_sp)[0]) == set(supp))
            if nn == 40 and rep == 0:
                example = {"n": nn, "pca": r4(u_pca * np.sign(u_pca @ v)), "sp": r4(u_sp * np.sign(u_sp @ v)),
                           "e_pca": e_pca[-1], "e_sp": e_sp[-1]}
        df = np.array(e_pca) - np.array(e_sp)
        sp.append({"hit": hit, "diff_se": float(df.std() / math.sqrt(40)), "n": nn, "pca": float(np.mean(e_pca)), "sp": float(np.mean(e_sp)),
                   "pca_se": float(np.std(e_pca) / math.sqrt(40)), "sp_se": float(np.std(e_sp) / math.sqrt(40)),
                   "rate_d": d12 / nn, "rate_k": k12 * math.log(math.e * d12 / k12) / nn})
    big = [r for r in sp if r["n"] >= 40]
    assert all(r["sp"] < r["pca"] for r in big)
    say(f"[12] sparse PCA d={d12}, k={k12}, theta={th12}, support {supp.tolist()} ({len(trip)} supports searched): "
        "mean min_eps |eps v_hat - v|^2, PCA vs k-sparse: " +
        "; ".join(f"n={r['n']}: {r['pca']:.3f} vs {r['sp']:.3f} (difference +- {r['diff_se']:.3f}, support found in {r['hit']}/40)" for r in sp)
        + f"; the example at n = 40 has {example['e_pca']:.3f} vs {example['e_sp']:.4f}")
    out["spca"] = {"d": d12, "k": k12, "theta": th12, "supp": supp.tolist(), "v": r4(v), "rows": sp, "ex": example,
                   "nsupp": len(trip)}

    # ------------------------------------------------------------- P1. Problem 4.1
    rng = np.random.default_rng(SEED + 21)
    n1, d1, T1, r1 = 50, 15, 20, 8
    X1 = rng.standard_normal((n1, r1)) @ rng.standard_normal((r1, d1))   # rank 8
    P1 = X1 @ np.linalg.pinv(X1)
    Th1 = rng.standard_normal((d1, T1))
    vals = []
    for _ in range(4000):
        E = rng.standard_normal((n1, T1))
        Th_hat = np.linalg.lstsq(X1, X1 @ Th1 + E, rcond=None)[0]       # least squares, column by column
        vals.append(np.linalg.norm(X1 @ Th_hat - X1 @ Th1) ** 2 / n1)
    vals = np.array(vals)
    pred1 = r1 * T1 / n1
    assert abs(vals.mean() - pred1) < 4 * vals.std() / math.sqrt(len(vals))
    q99 = float(np.quantile(vals, 0.99))
    # (b) ORT design, hard thresholding per column (BIC under ORT), every column of Theta* nonzero
    n2, d2, T2 = 64, 16, 20
    X2 = math.sqrt(n2) * orth(rng, n2, d2)
    Th2 = np.zeros((d2, T2))
    for j in range(T2):
        Th2[rng.choice(d2, 2, replace=False), j] = rng.choice([-1, 1], 2) * 2.0
    s0 = int((Th2 != 0).sum())
    thr = 2 * math.sqrt(2 * math.log(2 * d2 / 0.01) / n2)        # Theorem 2.11's 2 tau, delta = 0.01 per column
    vb = []
    for _ in range(4000):
        y = X2.T @ (X2 @ Th2 + rng.standard_normal((n2, T2))) / n2
        est = y * (np.abs(y) > thr)
        vb.append(np.linalg.norm(X2 @ est - X2 @ Th2) ** 2 / n2)
    vb = np.array(vb)
    rate_b = s0 * math.log(math.e * d2) / n2
    say(f"[P1] (a) rank(X) = {r1}, T = {T1}, n = {n1}: column-wise least squares error mean {vals.mean():.4f} "
        f"(sigma^2 rT/n = {pred1:.4f}), 99% quantile {q99:.4f} = {q99 / pred1:.2f} x rT/n (Markov allows 100 x). "
        f"(b) ORT, |Theta*|_0 = {s0}, hard threshold {thr:.3f}: mean {vb.mean():.4f}, 99% quantile "
        f"{np.quantile(vb, 0.99):.4f} = {np.quantile(vb, 0.99) / rate_b:.2f} x |Theta*|_0 log(ed)/n")
    out["p41"] = {"a": {"n": n1, "d": d1, "T": T1, "r": r1, "mean": float(vals.mean()), "pred": pred1, "q99": q99},
                  "b": {"n": n2, "d": d2, "T": T2, "s0": s0, "thr": thr, "mean": float(vb.mean()),
                        "q99": float(np.quantile(vb, 0.99)), "rate": rate_b}}

    # ------------------------------------------------------------- P2. Problem 4.2: threshold Y, or project first
    rng = np.random.default_rng(SEED + 22)
    n3, d3, T3 = 400, 10, 10
    X3 = rng.standard_normal((n3, d3))
    Phi3 = np.linalg.svd(X3, full_matrices=False)[0]
    P3 = Phi3 @ Phi3.T
    U3, V3 = np.linalg.qr(X3)[0][:, :2], orth(rng, T3, 2)   # left factor inside col(X)
    tau_n = math.sqrt(n3) + math.sqrt(T3)                     # E||E||_op <= sqrt n + sqrt T
    tau_d = math.sqrt(d3) + math.sqrt(T3)                     # E||P E||_op <= sqrt d + sqrt T
    strengths = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 80, 100]
    mults = [0.3, 2.2]                                         # thresholds 2 tau as multiples of tau_n
    p42 = {"s": strengths, "M": [], "PM": [], "Pbar": [], "mults": mults, "Mgrid": []}
    Es = [rng.standard_normal((n3, T3)) for _ in range(40)]
    for st in strengths:
        S_ = U3 @ (st * np.eye(2)) @ V3.T
        eM, ePM, eB = [], [], []
        for E in Es:
            Y = S_ + E
            M, _ = svt_hard(Y, 2 * 1.1 * tau_n)                   # Definition 4.1 on Y: 2 tau with tau = 1.1 x the noise level
            eM.append(np.linalg.norm(M - S_) ** 2 / n3)
            ePM.append(np.linalg.norm(P3 @ M - S_) ** 2 / n3)
            Mb, _ = svt_hard(P3 @ Y, 2 * 1.1 * tau_d)             # the same rule on P Y, whose noise is P E
            eB.append(np.linalg.norm(Mb - S_) ** 2 / n3)
        p42["M"].append(float(np.mean(eM)))
        p42["PM"].append(float(np.mean(ePM)))
        p42["Pbar"].append(float(np.mean(eB)))
        p42["Mgrid"].append([float(np.mean([np.linalg.norm(P3 @ svt_hard(S_ + E, m * tau_n)[0] - S_) ** 2 / n3
                                             for E in Es[:20]])) for m in mults])
    worst_by_mult = [max(p42["Mgrid"][i][j] for i in range(len(strengths))) for j in range(len(mults))]
    p42["worst_PM_by_mult"] = worst_by_mult
    p42["worst_Pbar"] = max(p42["Pbar"])
    p42["tau_n"], p42["tau_d"] = tau_n, tau_d
    p42["opE"] = float(np.mean([np.linalg.norm(E, 2) for E in Es]))
    p42["opPE"] = float(np.mean([np.linalg.norm(P3 @ E, 2) for E in Es]))
    E0, S40 = Es[0], U3 @ (40 * np.eye(2)) @ V3.T
    p42["sv_Y"] = r4(np.linalg.svd(S40 + E0, compute_uv=False))
    p42["sv_PY"] = r4(np.linalg.svd(P3 @ (S40 + E0), compute_uv=False))
    p42["op_E0"], p42["op_PE0"] = float(np.linalg.norm(E0, 2)), float(np.linalg.norm(P3 @ E0, 2))
    p42["pred_n"] = 2 * (n3 + T3 - 2) / n3                    # dimension of rank-2 n x T matrices, times sigma^2 / n
    p42["pred_d"] = 2 * (d3 + T3 - 2) / n3                    # ... of rank-2 matrices inside col(X)
    p42["ls"] = d3 * T3 / n3
    i100, i40 = strengths.index(100), strengths.index(40)
    # strong signal: thresholding Y pays for n directions, projecting (before or after) pays for d
    assert abs(p42["M"][i100] - p42["pred_n"]) < 0.05 * p42["pred_n"]
    assert abs(p42["PM"][i100] - p42["pred_d"]) < 0.2 * p42["pred_d"]
    assert abs(p42["Pbar"][i100] - p42["pred_d"]) < 0.2 * p42["pred_d"]
    # signal of strength 40 lies below Y's threshold and above P Y's: lost by M_hat, kept by SVT of P Y
    lost = 2 * 40 ** 2 / n3
    assert p42["PM"][i40] > 0.95 * lost and p42["Pbar"][i40] < 0.15
    # a low threshold turns P M_hat into least squares, error near d T / n whatever the rank
    assert abs(worst_by_mult[0] - p42["ls"]) < 0.2 * p42["ls"]
    say(f"[P2] n={n3}, d={d3}, T={T3}, rank 2: mean ||E||_op {p42['opE']:.2f}, mean ||PE||_op {p42['opPE']:.2f}. "
        f"Strength 100: M_hat {p42['M'][i100]:.4f} (2(n+T-2)/n = {p42['pred_n']:.4f}), P M_hat {p42['PM'][i100]:.4f}, "
        f"SVT of PY {p42['Pbar'][i100]:.4f} (2(d+T-2)/n = {p42['pred_d']:.4f}). Strength 40: P M_hat {p42['PM'][i40]:.4f} "
        f"(signal lost: {lost:.3f}), SVT of PY {p42['Pbar'][i40]:.4f}. Worst over strengths: P M_hat at threshold 0.3 tau_n "
        f"{worst_by_mult[0]:.4f} (dT/n = {p42['ls']:.3f}), at 2.2 tau_n {worst_by_mult[1]:.4f}; SVT of PY {p42['worst_Pbar']:.4f}")
    # is it the choice of the threshold? (a) at strength 40 a threshold between the noise and the signal works
    est40 = [np.linalg.norm(P3 @ svt_hard(S40 + E, 1.5 * tau_n)[0] - S40) ** 2 / n3 for E in Es]
    p42["PM40_mid"] = float(np.mean(est40))
    # (b) larger n: give P M_hat the best truncation level in hindsight, draw by draw, and take the worst strength
    rng = np.random.default_rng(SEED + 122)
    dd, rr, orc = 30, 1, []
    dim = rr * (2 * dd - rr)
    for nn in (900, 3600, 14400, 230400):
        rows_ = []
        for st in np.geomspace(10, 4 * (nn * dd) ** 0.25, 14):
            bp, bq = [], []
            for _ in range(40):
                # coordinates in which col(X) is the first d axes; the other n - d rows of Y enter only through W = E'^T E' (Wishart)
                PY = st * orth(rng, dd, rr) @ orth(rng, dd, rr).T
                Ssmall = PY.copy()
                PY = PY + rng.standard_normal((dd, dd))
                Lw = np.tril(rng.standard_normal((dd, dd)), -1) + np.diag(np.sqrt(rng.chisquare(nn - dd - np.arange(dd))))
                Q_ = np.linalg.eigh(PY.T @ PY + Lw @ Lw.T)[1][:, ::-1]       # right singular vectors of Y
                bp.append(min(np.linalg.norm(PY @ Q_[:, :k] @ Q_[:, :k].T - Ssmall) ** 2 for k in range(dd + 1)))
                u_, s_, v_ = np.linalg.svd(PY)
                bq.append(min(np.linalg.norm((u_[:, :k] * s_[:k]) @ v_[:k] - Ssmall) ** 2 for k in range(dd + 1)))
            rows_.append((st, np.mean(bp) / dim, np.std(bp) / math.sqrt(40) / dim, np.mean(bq) / dim))
        w = max(rows_, key=lambda r: r[1])
        orc.append({"n": nn, "s": float(w[0]), "PM": float(w[1]), "PM_se": float(w[2]), "PY": float(max(r[3] for r in rows_))})
    assert orc[0]["PM"] < orc[1]["PM"] < orc[2]["PM"] < orc[3]["PM"] and max(o["PY"] for o in orc) < 2
    p42["oracle"] = {"d": dd, "T": dd, "r": rr, "ls": dd * dd / dim, "rows": orc}
    say(f"[P2] strength 40, threshold 1.5 (sqrt n + sqrt T) = {1.5 * tau_n:.1f}: P M_hat {p42['PM40_mid']:.4f}. Best level in hindsight, d = T = 30, "
        f"rank 1, worst error over 14 strengths divided by r(d+T-r)/n: " + "; ".join(f"n={o['n']}: P M_hat {o['PM']:.2f} +- {o['PM_se']:.2f} "
        f"(strength {o['s']:.0f}), truncated P Y {o['PY']:.2f}" for o in orc) + f"; least squares {dd * dd / dim:.2f}")
    out["p42"] = p42

    # ------------------------------------------------------------- P3. Problem 4.3: nuclear norm on X Theta, closed form
    rng = np.random.default_rng(SEED + 23)
    n5, d5, T5 = 30, 8, 6
    X5 = rng.standard_normal((n5, d5))
    Th5 = orth(rng, d5, 2) @ np.diag([1.5, 1.0]) @ orth(rng, T5, 2).T
    Y5 = X5 @ Th5 + 0.5 * rng.standard_normal((n5, T5))
    tau5 = 0.2
    Tv = cp.Variable((d5, T5))
    prob = cp.Problem(cp.Minimize(cp.sum_squares(Y5 - X5 @ Tv) / n5 + tau5 * cp.normNuc(X5 @ Tv)))
    prob.solve(solver=cp.SCS, eps=1e-9, max_iters=200000)
    Phi5 = np.linalg.svd(X5, full_matrices=False)[0]
    Yb5 = Phi5 @ (Phi5.T @ Y5)
    closed = svt_soft(Yb5, n5 * tau5 / 2)
    diff = float(np.abs(X5 @ Tv.value - closed).max() / np.abs(closed).max())
    obj = lambda Z: float(np.linalg.norm(Y5 - Z) ** 2 / n5 + tau5 * np.linalg.svd(Z, compute_uv=False).sum())
    gap = obj(X5 @ Tv.value) - obj(closed)
    assert diff < 1e-6 and gap > -1e-9, (diff, gap)          # SCS run to eps = 1e-9 on a 48-variable problem
    # the rate: when n tau >= 4 ||P E||_op, (1/n)||X Theta_hat - X Theta*||^2 <= (9/2) r n tau^2
    held, worst = 0, 0.0
    n6, d6, T6 = 200, 20, 15
    X6 = rng.standard_normal((n6, d6))
    Phi6 = np.linalg.svd(X6, full_matrices=False)[0]
    Th6b = orth(rng, d6, 3) @ np.diag([3.0, 2.5, 2.0]) @ orth(rng, T6, 3).T
    errs43 = []
    tau6 = 4 * (math.sqrt(d6) + math.sqrt(T6)) * 1.15 / n6
    for _ in range(300):
        E = rng.standard_normal((n6, T6))
        Z = svt_soft(Phi6 @ (Phi6.T @ (X6 @ Th6b + E)), n6 * tau6 / 2)
        e = float(np.linalg.norm(Z - X6 @ Th6b) ** 2 / n6)
        errs43.append(e)
        if n6 * tau6 >= 4 * np.linalg.norm(Phi6.T @ E, 2):
            held += 1
            worst = max(worst, e / (4.5 * 3 * n6 * tau6 ** 2))
            assert e <= 4.5 * 3 * n6 * tau6 ** 2
    say(f"[P3] closed form (soft thresholding of P_X Y at n tau / 2) vs cvxpy: max relative difference {diff:.1e}, "
        f"objective gap {gap:.1e}. Rate check n={n6}, d={d6}, T={T6}, rank 3: event held {held}/300, "
        f"mean error {np.mean(errs43):.4f}, worst error / (9/2) r n tau^2 = {worst:.3f}; sigma^2 r(d+T)/n = {3 * (d6 + T6) / n6:.3f}")
    out["p43"] = {"diff": diff, "gap": gap, "held": held, "worst": worst, "mean": float(np.mean(errs43)),
                  "bound": 4.5 * 3 * n6 * tau6 ** 2, "shrink": 3 * (n6 * tau6 / 2) ** 2 / n6, "rate": 3 * (d6 + T6) / n6, "n": n6, "d": d6, "T": T6, "tau": tau6,
                  "small": {"n": n5, "d": d5, "T": T5, "tau": tau5}}

    # ------------------------------------------------------------- write
    import scs
    out["env"] = {"python": sys.version.split()[0], "numpy": np.__version__, "cvxpy": cp.__version__, "scs": scs.__version__,
                  "machine": "MacBook (Apple silicon, macOS), run " + str(date.today())}
    D = HERE / "data"
    D.mkdir(exist_ok=True)
    (D / "ch04-matrix.json").write_text(json.dumps(out, indent=1))
    (D / f"ch04-matrix-{date.today()}.txt").write_text("\n".join(LOG) + "\n")
    js = "/* Generated by checks/ch04_matrix.py. Do not edit. */\nwindow.CH04 = " + json.dumps(out, separators=(",", ":")) + ";\n"
    (HERE / "assets" / "ch04-data.js").write_text(js)
    say(f"ok: wrote data/ch04-matrix.json and assets/ch04-data.js ({len(js):,} bytes)")


if __name__ == "__main__":
    main()
