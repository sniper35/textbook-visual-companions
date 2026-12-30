#!/usr/bin/env python3
"""Every number on the Chapter 2 page (ch02.html, Linear regression model) of the Rigollet HDS companion.

    .venv/bin/python books/rigollet-hds/checks/ch02_linreg.py
    ... ch02_linreg.py --only fig21,thm22     # run some blocks, print, write nothing

Each block states a hand prediction (an identity, a rate or a bound with the book's constants), measures
it with seeded Monte Carlo, and asserts the agreement with a tolerance sized to the Monte Carlo error or
to the floating-point error of the computation. Figure 2.1 uses the real USPS digits that ESL ships
(zip.train), through the pinned loader books/hastie-esl/checks/esl_data.py. Writes data/ch02-linreg.json,
a dated log data/ch02-linreg-<date>.txt and assets/ch02-data.js (window.CH02).

Conventions follow the notes: MSE(X theta) = |X theta - X theta*|_2^2 / n; the Lasso minimises
(1/n)|Y - X theta|_2^2 + 2 tau |theta|_1, which is scikit-learn's Lasso with alpha = tau (block lasso).
"""
import itertools
import json
import math
import sys
import time
import warnings
from datetime import date
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import gammaln

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE.parent / "hastie-esl" / "checks"))
SEED = 20261210
LOG = []
EPS = np.finfo(float).eps


def say(*a):
    s = " ".join(str(x) for x in a)
    LOG.append(s)
    print(s, flush=True)


def r4(v, k=4):
    return [round(float(x), k) for x in np.asarray(v).ravel()]


def gauss_design(rng, n, d):
    """Gaussian design with every column rescaled to |X_j|_2 = sqrt(n) (the normalisation of Thms 2.4, 2.15)."""
    X = rng.standard_normal((n, d))
    return X * (math.sqrt(n) / np.linalg.norm(X, axis=0))


def lasso(X, Y, tau, w0=None):
    """argmin (1/n)|Y - X theta|^2 + 2 tau |theta|_1, by scikit-learn with alpha = tau."""
    from sklearn.linear_model import Lasso
    m = Lasso(alpha=tau, fit_intercept=False, tol=1e-10, max_iter=200000, warm_start=w0 is not None)
    if w0 is not None:
        m.coef_ = w0.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X, Y)
    return m.coef_.copy()


def lasso_cd(X, Y, tau, iters=5000, tol=1e-13):
    """The same Lasso by plain cyclic coordinate descent (the glmnet method of Remark 2.13), from scratch."""
    n, d = X.shape
    th = np.zeros(d)
    r = Y.copy()
    cn = (X ** 2).sum(0) / n
    for _ in range(iters):
        mx = 0.0
        for j in range(d):
            zj = X[:, j] @ r / n + cn[j] * th[j]
            new = np.sign(zj) * max(abs(zj) - tau, 0.0) / cn[j]
            if new != th[j]:
                r -= X[:, j] * (new - th[j])
                mx = max(mx, abs(new - th[j]))
                th[j] = new
        if mx < tol:
            break
    return th


def proj_l1(v, R=1.0):
    """Euclidean projection onto the l1 ball of radius R (sort-based, Duchi et al. 2008)."""
    if np.abs(v).sum() <= R:
        return v
    u = np.sort(np.abs(v))[::-1]
    c = np.cumsum(u)
    j = np.arange(1, v.size + 1)
    rho = np.nonzero(u * j > c - R)[0][-1]
    th = (c[rho] - R) / (rho + 1)
    return np.sign(v) * np.maximum(np.abs(v) - th, 0)


def ls_l1(X, Y, R=1.0, iters=4000, tol=1e-12):
    """argmin |Y - X theta|^2 over |theta|_1 <= R, by accelerated projected gradient (FISTA)."""
    L = np.linalg.norm(X, 2) ** 2
    th = np.zeros(X.shape[1]); z = th.copy(); t = 1.0
    for _ in range(iters):
        g = X.T @ (X @ z - Y)
        new = proj_l1(z - g / L, R)
        t2 = (1 + math.sqrt(1 + 4 * t * t)) / 2
        z = new + (t - 1) / t2 * (new - th)
        if np.abs(new - th).max() < tol:
            th = new
            break
        th, t = new, t2
    return th


def hard(y, thr):
    return y * (np.abs(y) > thr)


def soft(y, thr):
    return np.sign(y) * np.maximum(np.abs(y) - thr, 0)


def best_subset_rss(X, Y, k):
    """min RSS over all supports of size k (exhaustive, batched normal equations). Returns (rss, support)."""
    n, d = X.shape
    G = X.T @ X
    b = X.T @ Y
    best, arg = np.inf, None
    combos = np.array(list(itertools.combinations(range(d), k)))
    for s in range(0, len(combos), 20000):
        C = combos[s:s + 20000]
        Gs = G[C[:, :, None], C[:, None, :]]
        bs = b[C]
        sol = np.linalg.solve(Gs, bs[..., None])[..., 0]
        rss = Y @ Y - np.einsum("ij,ij->i", bs, sol)
        i = int(np.argmin(rss))
        if rss[i] < best:
            best, arg = float(rss[i]), C[i]
    return best, arg


def ls_on(X, Y, S):
    th = np.zeros(X.shape[1])
    if len(S):
        th[list(S)] = np.linalg.lstsq(X[:, list(S)], Y, rcond=None)[0]
    return th


# ====================================================================== 1. Figure 2.1: USPS digit denoising
def blk_fig21():
    from esl_data import load
    Z = np.asarray(load("zip.train"), dtype=float)
    lab, P = Z[:, 0].astype(int), Z[:, 1:]
    assert lab[0] == 6 and P.shape[1] == 256
    mu = P[0]                                 # the first "6" of the training file is the truth mu*
    L = P[1:]                                 # the library: every other training image, in file order
    n = 256
    sig = 0.6
    rng = np.random.default_rng(SEED + 1)
    Y = mu + sig * rng.standard_normal(n)     # the noisy image shown
    # exact E MSE = |(I - P_d) mu*|^2/n + sigma^2 d/n for every library size d = 1..256 (the columns are independent)
    cumq = np.cumsum((np.linalg.qr(L[:n].T)[0].T @ mu) ** 2)
    approx_all = (float(mu @ mu) - cumq) / n
    risk_all = approx_all + sig ** 2 * np.arange(1, n + 1) / n
    dstar = int(np.argmin(risk_all)) + 1
    ds = sorted({5, 10, 20, 40, 60, 80, 120, 160, 200, 240, 256} | {dstar})
    reps = 400
    E = sig * rng.standard_normal((reps, n))
    rows = []
    for d in ds:
        Xd = L[:d].T                          # n x d design: column j is library image j
        Q, Rr = np.linalg.qr(Xd)
        rank = int(np.linalg.matrix_rank(Xd))
        Q = Q[:, :rank] if rank == d else np.linalg.svd(Xd, full_matrices=False)[0][:, :rank]
        approx = float(np.sum((mu - Q @ (Q.T @ mu)) ** 2) / n)
        pred = approx + sig ** 2 * rank / n
        fit = (mu + E) @ Q @ Q.T              # mu_hat = projection of Y onto the column span (Prop 2.1)
        mse = np.mean((fit - mu) ** 2, axis=1)
        m, se = float(mse.mean()), float(mse.std() / math.sqrt(reps))
        assert abs(m - pred) < 4 * se + 1e-12, (d, m, pred, se)
        assert rank == d and abs(pred - risk_all[d - 1]) < 1e-9
        rows.append({"d": d, "rank": rank, "approx": approx, "var": sig ** 2 * rank / n, "pred": pred, "mse": m, "se": se})
    best = next(r for r in rows if r["d"] == dstar)      # the exact minimiser over d = 1..256
    say(f"[fig21] exact E MSE over all d = 1..256: smallest at d = {dstar}: {risk_all[dstar-1]:.4f}; within 10% of it for "
        f"{int(np.sum(risk_all <= 1.1 * risk_all[dstar-1]))} sizes between {int(np.nonzero(risk_all <= 1.1 * risk_all[dstar-1])[0][0]) + 1} and "
        f"{int(np.nonzero(risk_all <= 1.1 * risk_all[dstar-1])[0][-1]) + 1}")
    say(f"[fig21] USPS '6', sigma = {sig}: LS on the first d library images, MSE = approx + sigma^2 r/n:")
    for r in rows:
        say(f"   d={r['d']:3d} rank {r['rank']:3d}: approx {r['approx']:.4f} + var {r['var']:.4f} = {r['pred']:.4f}; measured {r['mse']:.4f} +- {r['se']:.4f}")
    dbest = best["d"]
    Q = np.linalg.qr(L[:dbest].T)[0]
    ls_img = Q @ (Q.T @ Y)
    # Lasso on the whole library (d = 7290 > n = 256), columns rescaled to |x_j|_2 = sqrt(n), tau from (2.16), delta = 0.05.
    Xf = L.T * (math.sqrt(n) / np.linalg.norm(L, axis=1))
    dF = Xf.shape[1]
    delta = 0.05
    tau = sig * math.sqrt(2 * math.log(2 * dF) / n) + sig * math.sqrt(2 * math.log(1 / delta) / n)
    thL = lasso(Xf, Y, tau)
    las_img = Xf @ thL
    nz = np.nonzero(thL)[0]
    ref_img = Xf @ ls_on(Xf, Y, nz)           # least squares refitted on the Lasso's support
    mse_las = float(np.mean((las_img - mu) ** 2))
    mse_ref = float(np.mean((ref_img - mu) ** 2))
    mse_noisy = float(np.mean((Y - mu) ** 2))
    mse_ls = float(np.mean((ls_img - mu) ** 2))
    top = nz[np.argsort(-np.abs(thL[nz]))][:8]
    # the same Lasso over 30 noise draws, for a mean and a standard error
    lm, lr, ln = [], [], []
    for r in range(30):
        Yr = mu + E[r]
        t = lasso(Xf, Yr, tau)
        S = np.nonzero(t)[0]
        lm.append(np.mean((Xf @ t - mu) ** 2)); lr.append(np.mean((Xf @ ls_on(Xf, Yr, S) - mu) ** 2)); ln.append(S.size)
    lm, lr = np.array(lm), np.array(lr)
    say(f"[fig21] one draw: noisy MSE {mse_noisy:.4f} (sigma^2 = {sig**2:.2f}); LS with d = {dbest}: {mse_ls:.4f}; "
        f"Lasso on all {dF} images, tau = {tau:.4f}: {mse_las:.4f} with {nz.size} images used, refitted {mse_ref:.4f}; "
        f"over 30 draws Lasso {lm.mean():.4f} +- {lm.std()/math.sqrt(30):.4f}, refitted {lr.mean():.4f} +- {lr.std()/math.sqrt(30):.4f}, "
        f"mean support size {np.mean(ln):.1f}")
    say(f"[fig21] Lasso's largest weights: labels {lab[1:][top].tolist()}, weights {np.round(thL[top], 4).tolist()}")
    assert lm.mean() < best["mse"] and lr.mean() < lm.mean() - 3 * lr.std() / math.sqrt(30)
    sixes = int(np.sum(lab[1:][nz] == 6))
    return {"sigma": sig, "n": n, "rows": rows, "dbest": dbest, "reps": reps,
            "mu": r4(mu, 3), "Y": r4(Y, 3), "ls": r4(ls_img, 3), "lasso": r4(las_img, 3),
            "ref": r4(ref_img, 3), "mse_noisy": mse_noisy, "mse_ls": mse_ls, "mse_lasso": mse_las, "mse_ref": mse_ref,
            "lasso_mean": float(lm.mean()), "lasso_se": float(lm.std() / math.sqrt(30)),
            "ref_mean": float(lr.mean()), "ref_se": float(lr.std() / math.sqrt(30)), "supp_mean": float(np.mean(ln)),
            "tau": tau, "dfull": dF, "nnz": int(nz.size), "nnz6": sixes,
            "lib": [r4(L[j], 2) for j in range(12)], "lib_lab": lab[1:13].tolist(),
            "top": [r4(L[j], 2) for j in top], "top_lab": lab[1:][top].tolist(), "top_w": r4(thL[top], 7), "approx_all": r4(approx_all, 4),
            "count6": int(np.sum(lab == 6)), "ntrain": int(len(lab))}


# ====================================================================== 1b. the prostate example of Section 2.1 (random design)
def blk_prostate():
    from esl_data import load
    P = load("prostate")
    cols = list(P.columns)
    assert P.shape == (97, 10) and cols[-2:] == ["lpsa", "train"]
    preds = cols[:-2]
    say(f"[prostate] ESL prostate data: {P.shape[0]} men; columns {cols}; {len(preds)} predictors besides the response lpsa and the train flag")
    return {"n": int(P.shape[0]), "cols": cols, "npred": len(preds), "ntrain": int(P["train"].astype(bool).sum())}


# ====================================================================== 2. Proposition 2.1: the geometry of least squares
def blk_geom():
    X = np.array([[1.0, 0.25], [0.15, 1.0], [0.0, 0.0]])
    th = np.array([1.1, 0.8])
    eps = np.array([0.35, -0.3, 0.95])
    mu = X @ th
    Y = mu + eps
    thh = np.linalg.pinv(X.T @ X) @ X.T @ Y
    muh = X @ thh
    ne = float(np.abs(X.T @ (Y - muh)).max())
    assert ne < 100 * EPS * np.abs(X).sum() * np.abs(Y).sum()
    # rank-deficient design: column 3 = column 1 + column 2; pinv picks the minimum-norm solution
    rng = np.random.default_rng(SEED + 2)
    A = rng.standard_normal((6, 2))
    Xr = np.c_[A, A[:, 0] + A[:, 1]]
    Yr = rng.standard_normal(6)
    t0 = np.linalg.pinv(Xr.T @ Xr) @ Xr.T @ Yr
    t1 = t0 + 0.7 * np.array([1, 1, -1])
    fitdiff = float(np.abs(Xr @ t0 - Xr @ t1).max())
    assert fitdiff < 1e3 * EPS * np.abs(Xr).sum()
    assert np.linalg.norm(t0) < np.linalg.norm(t1)
    assert abs(t0 @ np.array([1, 1, -1])) < 1e3 * EPS * np.abs(t0).sum()   # orthogonal to the null space
    say(f"[geom] n=3, d=2: |X^T(Y - mu_hat)|_inf = {ne:.1e}; |mu_hat - mu*|^2 = {np.sum((muh-mu)**2):.4f} = |P eps|^2; "
        f"rank-deficient: same fit (max diff {fitdiff:.1e}), |pinv sol| {np.linalg.norm(t0):.4f} < {np.linalg.norm(t1):.4f}")
    return {"X": X.tolist(), "theta": th.tolist(), "eps": eps.tolist(), "mu": r4(mu), "Y": r4(Y), "muh": r4(muh), "thh": r4(thh),
            "ne": ne, "err": float(np.sum((muh - mu) ** 2)), "eps2": float(eps @ eps),
            "rd": {"t0": r4(t0), "t1": r4(t1), "n0": float(np.linalg.norm(t0)), "n1": float(np.linalg.norm(t1)), "fitdiff": fitdiff}}


# ====================================================================== 3. Theorem 2.2: E MSE = sigma^2 r / n
def blk_thm22():
    rng = np.random.default_rng(SEED + 3)
    n, d, sig, reps, delta = 100, 60, 1.0, 4000, 0.05
    rows = []
    hist = None
    for r in (1, 2, 5, 10, 20, 30, 40, 60):
        X = rng.standard_normal((n, r)) @ rng.standard_normal((r, d))     # d = 60 columns of rank r
        rank = int(np.linalg.matrix_rank(X))
        assert rank == r
        th = rng.standard_normal(d)
        Eg = sig * rng.standard_normal((reps, n))
        Er = sig * rng.choice([-1.0, 1.0], size=(reps, n))                # Rademacher: subG(1), variance 1
        out = {}
        for name, E in (("gauss", Eg), ("rad", Er)):
            Yall = X @ th + E
            # least squares via lstsq on the first 50 draws (check), via the projection for all draws
            U = np.linalg.svd(X, full_matrices=False)[0][:, :r]
            fit = Yall @ U @ U.T
            for i in range(50):
                tl = np.linalg.lstsq(X, Yall[i], rcond=None)[0]
                assert np.abs(X @ tl - fit[i]).max() < 1e-9 * np.abs(Yall[i]).max() * n
            nm = np.sum((fit - X @ th) ** 2, axis=1) / sig ** 2              # n MSE / sigma^2
            out[name] = nm
        g, ra = out["gauss"], out["rad"]
        sg, sr = g.std() / math.sqrt(reps), ra.std() / math.sqrt(reps)
        assert abs(g.mean() - r) < 4 * sg and abs(ra.mean() - r) < 4 * sr
        q = float(np.quantile(g, 1 - delta))
        chi = float(stats.chi2.ppf(1 - delta, r))
        hp_book = 32 * math.log(6) * r + 32 * math.log(1 / delta)          # 4 x (8 log6 sigma^2 r + 8 sigma^2 log(1/delta))
        assert q <= hp_book
        rows.append({"r": r, "gauss": float(g.mean()), "gse": float(sg), "rad": float(ra.mean()), "rse": float(sr),
                     "q95": q, "chi95": chi, "exp_book": 16 * r, "hp_book": hp_book,
                     "qrad": float(np.quantile(ra, 1 - delta))})
        if r == 10:
            h, e = np.histogram(g, bins=36, range=(0, 36))
            hist = {"counts": h.tolist(), "edges": e.tolist()}
    say(f"[thm22] n = {n}, d = {d}, sigma = 1, {reps} draws: n MSE / sigma^2 against r (Gaussian | Rademacher noise), "
        "95% quantile against chi^2 and the book's 32 log6 r + 32 log 20:")
    for w in rows:
        say(f"   r={w['r']:2d}: {w['gauss']:.3f} +- {w['gse']:.3f} | {w['rad']:.3f} +- {w['rse']:.3f}; q95 {w['q95']:.2f} "
            f"(chi2 {w['chi95']:.2f}), book: E <= {w['exp_book']}, q95 <= {w['hp_book']:.1f}")
    return {"n": n, "d": d, "reps": reps, "delta": delta, "rows": rows, "hist10": hist}


# ====================================================================== 4. Remark 2.3: |theta_hat - theta*|^2 <= MSE / lambda_min(B)
def blk_rem23():
    rng = np.random.default_rng(SEED + 4)
    n, d, sig, reps = 100, 5, 1.0, 4000
    rows = []
    for rho in (0.0, 0.5, 0.9, 0.99):
        S = (1 - rho) * np.eye(d) + rho * np.ones((d, d))
        X = rng.standard_normal((n, d)) @ np.linalg.cholesky(S).T
        B = X.T @ X / n
        lmin = float(np.linalg.eigvalsh(B)[0])
        th = rng.standard_normal(d)
        E = sig * rng.standard_normal((reps, n))
        T = np.linalg.solve(X.T @ X, X.T @ (X @ th + E).T).T
        est = np.sum((T - th) ** 2, axis=1)
        mse = np.sum(((T - th) @ X.T) ** 2, axis=1) / n
        assert np.all(est <= mse / lmin * (1 + 1e-9))                       # Remark 2.3, draw by draw
        exact = sig ** 2 * float(np.trace(np.linalg.inv(B))) / n
        se = est.std() / math.sqrt(reps)
        assert abs(est.mean() - exact) < 4 * se
        rows.append({"rho": rho, "lmin": lmin, "est": float(est.mean()), "se": float(se), "exact": exact,
                     "mse": float(mse.mean()), "bound": float(mse.mean() / lmin), "ratio_max": float(np.max(est * lmin / mse))})
    say("[rem23] n = 100, d = 5, equicorrelated columns: E|theta_hat - theta*|^2 vs E MSE / lambda_min(B):")
    for w in rows:
        say(f"   rho={w['rho']:.2f}: lambda_min {w['lmin']:.4f}, E MSE {w['mse']:.4f}, E|err|^2 {w['est']:.4f} (exact {w['exact']:.4f}), "
            f"bound {w['bound']:.4f}")
    return {"n": n, "d": d, "rows": rows}


# ====================================================================== 5. Theorem 2.4: l1-constrained least squares and the elbow
def blk_l1():
    rng = np.random.default_rng(SEED + 5)
    n, sig, reps = 100, 1.0, 60
    th0 = np.array([0.5, -0.3, 0.2])                     # |theta*|_1 = 1, inside B_1
    rows = []
    for d in (3, 5, 10, 20, 40, 80, 160, 320, 640, 1280):
        X = gauss_design(rng, n, d)
        th = np.zeros(d); th[:3] = th0
        m1, mu = [], []
        for _ in range(reps):
            Y = X @ th + sig * rng.standard_normal(n)
            t1 = ls_l1(X, Y, 1.0)
            m1.append(np.sum((X @ (t1 - th)) ** 2) / n)
            tu = np.linalg.lstsq(X, Y, rcond=None)[0]
            mu.append(np.sum((X @ (tu - th)) ** 2) / n)
        m1, mu = np.array(m1), np.array(mu)
        r = min(n, d)
        rows.append({"d": d, "r": r, "l1": float(m1.mean()), "l1se": float(m1.std() / math.sqrt(reps)),
                     "ls": float(mu.mean()), "lsse": float(mu.std() / math.sqrt(reps)),
                     "rate_r": sig ** 2 * r / n, "rate_l1": sig * math.sqrt(math.log(d) / n),
                     "book_hp": sig * math.sqrt(32 * (math.log(2 * d) + math.log(20)) / n)})
        assert abs(mu.mean() - sig ** 2 * r / n) < 4 * mu.std() / math.sqrt(reps) + 1e-9
        assert m1.mean() <= mu.mean() + 1e-9
    # one cross-check of the solver against cvxpy
    import cvxpy as cp
    X = gauss_design(rng, n, 40)
    th = np.zeros(40); th[:3] = th0
    Y = X @ th + sig * rng.standard_normal(n)
    v = cp.Variable(40)
    cp.Problem(cp.Minimize(cp.sum_squares(Y - X @ v)), [cp.norm1(v) <= 1]).solve()
    mine = ls_l1(X, Y, 1.0)
    obj = lambda t: float(np.sum((Y - X @ t) ** 2))
    gap = abs(obj(mine) - obj(v.value)) / obj(mine)
    assert gap < 1e-5, gap
    say(f"[l1] n = {n}, theta* = (0.5, -0.3, 0.2, 0, ...), {reps} draws: E MSE of LS on B_1 vs unconstrained LS (= sigma^2 r/n):")
    for w in rows:
        say(f"   d={w['d']:5d}: B1 {w['l1']:.4f} +- {w['l1se']:.4f}; LS {w['ls']:.4f} (r/n {w['rate_r']:.2f}); sqrt(log d/n) {w['rate_l1']:.4f}; "
            f"book hp bound {w['book_hp']:.3f}")
    say(f"[l1] FISTA vs cvxpy objective, d = 40: relative gap {gap:.1e}")
    # the polytope X B_1 in R^2 (n = 2, d = 5): seed search for a column that is not a vertex
    from scipy.spatial import ConvexHull
    for s in range(1000):
        g = np.random.default_rng(SEED + 500 + s)
        C = g.standard_normal((2, 5))
        C *= math.sqrt(2) / np.linalg.norm(C, axis=0)
        C[:, 4] *= 0.45                                  # one short column
        pts = np.c_[C, -C].T
        hv = ConvexHull(pts).vertices
        inside = [j for j in range(5) if j not in hv and j + 5 not in hv]
        if len(inside) == 1 and len(hv) == 8:
            break
    poly = {"cols": C.T.round(4).tolist(), "hull": [int(v) for v in hv], "inside": inside, "seed": SEED + 500 + s}
    say(f"[l1] polytope X B_1 in R^2 from 5 columns: {len(hv)} vertices, column {inside[0]+1} inside (seed {SEED+500+s})")
    return {"n": n, "reps": reps, "rows": rows, "cvx_gap": gap, "poly": poly}


# ====================================================================== 6. Theorems 2.6-2.9: l0-constrained least squares
def blk_l0():
    rng = np.random.default_rng(SEED + 6)
    n, sig, k, reps = 50, 1.0, 2, 300
    rows = []
    for d in (4, 8, 16, 32, 64, 128):
        X = gauss_design(rng, n, d)
        th = np.zeros(d); th[0], th[1] = 0.3, -0.3
        mb, mo, hit = [], [], 0
        for _ in range(reps):
            Y = X @ th + sig * rng.standard_normal(n)
            _, S = best_subset_rss(X, Y, k)
            tb = ls_on(X, Y, S)
            mb.append(np.sum((X @ (tb - th)) ** 2) / n)
            to = ls_on(X, Y, [0, 1])
            mo.append(np.sum((X @ (to - th)) ** 2) / n)
            hit += set(S.tolist()) == {0, 1}
        mb, mo = np.array(mb), np.array(mo)
        H = 32 * sig ** 2 / n * math.log(sum(math.comb(d, j) for j in range(1, 2 * k + 1)) * 6 ** (2 * k))
        rows.append({"d": d, "best": float(mb.mean()), "bse": float(mb.std() / math.sqrt(reps)),
                     "oracle": float(mo.mean()), "ose": float(mo.std() / math.sqrt(reps)), "hit": hit / reps,
                     "shape": sig ** 2 * k * math.log(math.e * d / k) / n, "book": H + 32 * sig ** 2 / n, "H": H})
        assert abs(mo.mean() - sig ** 2 * k / n) < 4 * mo.std() / math.sqrt(reps)
    c = np.array([w["best"] / w["shape"] for w in rows])
    say(f"[l0] n = {n}, k = 2, theta* = (0.3, -0.3, 0, ...), {reps} draws: E MSE of best subset vs oracle (sigma^2 k/n = {sig**2*k/n:.3f}), "
        "k log(ed/k)/n and the bound from Corollary 2.9's proof (H + 32 sigma^2/n):")
    for w in rows:
        say(f"   d={w['d']:3d}: best {w['best']:.4f} +- {w['bse']:.4f} (support found {w['hit']:.2f}); oracle {w['oracle']:.4f}; "
            f"k log(ed/k)/n {w['shape']:.4f}; book bound {w['book']:.3f}")
    say(f"[l0] ratio best / (sigma^2 k log(ed/k)/n): {np.round(c, 3).tolist()}")
    assert all(w["best"] <= w["book"] for w in rows)
    # Lemma 2.7
    lem = []
    for (N, kk) in ((10, 2), (20, 4), (50, 5), (100, 10), (1000, 10), (1000, 100)):
        lc = math.log(math.comb(N, kk))
        ub = kk * math.log(math.e * N / kk)
        assert lc <= ub
        lem.append({"n": N, "k": kk, "logC": lc, "bound": ub})
    say("[l0] Lemma 2.7, log C(n, k) <= k log(en/k): " + ", ".join(f"({w['n']},{w['k']}): {w['logC']:.2f} <= {w['bound']:.2f}" for w in lem))
    return {"n": n, "k": k, "reps": reps, "rows": rows, "lemma": lem, "ratio": c.tolist()}


# ====================================================================== 7. Theorem 2.11: hard thresholding in the sequence model
def blk_seq():
    rng = np.random.default_rng(SEED + 7)
    d, n, sig, delta, k = 100, 100, 1.0, 0.05, 8
    s = sig / math.sqrt(n)                                   # xi_j ~ N(0, sigma^2/n)
    tau = sig * math.sqrt(2 * math.log(2 * d / delta) / n)   # (2.11): threshold 2 tau
    th = np.zeros(d)
    idx = np.sort(rng.choice(d, k, replace=False))
    th[idx] = rng.choice([-1.0, 1.0], k) * rng.uniform(3.2 * tau, 6 * tau, k)
    assert np.abs(th[idx]).min() > 3 * tau
    xi = s * rng.standard_normal(d)
    y = th + xi
    h, so = hard(y, 2 * tau), soft(y, 2 * tau)
    one = {"theta": r4(th), "y": r4(y), "hard": r4(h), "soft": r4(so), "maxxi": float(np.abs(xi).max()),
           "err_h": float(np.sum((h - th) ** 2)), "err_s": float(np.sum((so - th) ** 2)), "err_ls": float(np.sum(xi ** 2)),
           "supp_ok": bool(set(np.nonzero(h)[0]) == set(idx))}
    reps = 20000
    XI = s * rng.standard_normal((reps, d))
    Yr = th + XI
    A = np.abs(XI).max(1) <= tau
    H = hard(Yr, 2 * tau)
    eh = np.sum((H - th) ** 2, 1)
    es = np.sum((soft(Yr, 2 * tau) - th) ** 2, 1)
    el = np.sum(XI ** 2, 1)
    sup = np.all((H != 0) == (th != 0), axis=1)
    pA = float(A.mean())
    assert pA >= 1 - delta
    assert np.all(sup[A])                                    # Theorem 2.11 (ii) on the event A
    assert np.all(eh[A] <= 16 * k * tau ** 2) and np.all(eh[A] <= 9 * k * tau ** 2)
    say(f"[seq] d = {d}, sigma^2/n = {s**2:.3f}, k = {k}, tau = {tau:.4f} (2 tau = {2*tau:.4f}): one draw max|xi| = {one['maxxi']:.4f}, "
        f"|hrd - theta*|^2 = {one['err_h']:.4f}, |sft - theta*|^2 = {one['err_s']:.4f}, |y - theta*|^2 = {one['err_ls']:.4f}, support ok {one['supp_ok']}")
    say(f"[seq] {reps} draws: P(A) = {pA:.4f} (>= {1-delta}), support recovered {sup.mean():.4f}, E hrd {eh.mean():.4f}, "
        f"E sft {es.mean():.4f}, E LS {el.mean():.4f} (sigma^2 d/n = {sig**2*d/n:.2f}); bounds 16 k tau^2 = {16*k*tau**2:.3f}, "
        f"9 k tau^2 = {9*k*tau**2:.3f}, sigma^2 k/n = {sig**2*k/n:.3f}; max on A {eh[A].max():.4f}")
    return {"d": d, "n": n, "sigma": sig, "delta": delta, "k": k, "tau": tau, "idx": idx.tolist(), "one": one, "reps": reps,
            "pA": pA, "supp": float(sup.mean()), "Eh": float(eh.mean()), "Es": float(es.mean()), "Els": float(el.mean()),
            "maxA": float(eh[A].max()), "b16": 16 * k * tau ** 2, "b9": 9 * k * tau ** 2}


# ====================================================================== 8. risk of thresholding against amplitude and sparsity
def blk_thrrisk():
    rng = np.random.default_rng(SEED + 8)
    d, n, sig, delta = 1000, 100, 1.0, 0.05
    s = sig / math.sqrt(n)
    tau = sig * math.sqrt(2 * math.log(2 * d / delta) / n)
    reps = 400
    amp = []
    k = 20
    for a in np.round(np.arange(0, 3.01, 0.1) * tau * 2, 6):
        th = np.zeros(d); th[:k] = a
        Y = th + s * rng.standard_normal((reps, d))
        eh = np.sum((hard(Y, 2 * tau) - th) ** 2, 1); es = np.sum((soft(Y, 2 * tau) - th) ** 2, 1)
        amp.append({"a": float(a), "hard": float(eh.mean()), "hse": float(eh.std() / math.sqrt(reps)),
                    "soft": float(es.mean()), "sse": float(es.std() / math.sqrt(reps)),
                    "bound": 16 * k * min(a * a, tau * tau)})
    spars = []
    a = 6 * tau
    for k2 in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000):
        th = np.zeros(d); th[:k2] = a
        Y = th + s * rng.standard_normal((reps, d))
        eh = np.sum((hard(Y, 2 * tau) - th) ** 2, 1); es = np.sum((soft(Y, 2 * tau) - th) ** 2, 1)
        spars.append({"k": k2, "hard": float(eh.mean()), "soft": float(es.mean()), "ls": sig ** 2 * d / n,
                      "rate": sig ** 2 * k2 * math.log(2 * d / delta) / n, "bound": 16 * k2 * tau ** 2})
        assert abs(eh.mean() - k2 * s ** 2) < 0.05 * k2 * s ** 2 + 4 * eh.std() / math.sqrt(reps) + 0.02
    pk = max(amp, key=lambda w: w["hard"])
    say(f"[thr] d = {d}, sigma^2/n = {s**2}, 2 tau = {2*tau:.4f}: k = {k}, risk against amplitude a: hard peaks at a = {pk['a']:.3f} "
        f"({pk['a']/tau:.2f} tau) with {pk['hard']:.3f}; at a = 0: hard {amp[0]['hard']:.4f}, soft {amp[0]['soft']:.4f}; "
        f"at a = 6 tau: hard {amp[-1]['hard']:.4f}, soft {amp[-1]['soft']:.4f}; LS {sig**2*d/n:.1f}")
    say("[thr] amplitude 6 tau, risk against k: " + ", ".join(f"k={w['k']}: hard {w['hard']:.3f} soft {w['soft']:.3f}" for w in spars))
    return {"d": d, "n": n, "tau": tau, "k": k, "reps": reps, "amp": amp, "spars": spars, "ls": sig ** 2 * d / n, "peak": pk}


# ====================================================================== 9. Remark 2.13 and Theorem 2.14: the BIC estimator
def blk_bic():
    # Remark 2.13's count: sum_k C(d,k) k^3 = 2^(d-3) d^2 (d+3) <= d^3 2^d
    cnt = []
    for d in (4, 8, 16, 24, 32, 40):
        ex = sum(math.comb(d, kk) * kk ** 3 for kk in range(d + 1))
        assert ex == 2 ** (d - 3) * d * d * (d + 3) and ex <= d ** 3 * 2 ** d
        cnt.append({"d": d, "subsets": 2 ** d, "work": ex, "bound": d ** 3 * 2 ** d})
    rng = np.random.default_rng(SEED + 9)
    n, d, sig, k, reps, delta = 40, 12, 1.0, 3, 100, 0.05
    X = gauss_design(rng, n, d)
    th = np.zeros(d); th[:k] = [2.5, -2.5, 2.5]
    tau2 = 16 * math.log(6) * sig ** 2 / n + 32 * sig ** 2 * math.log(math.e * d) / n   # (2.14)
    t0 = time.perf_counter()
    res = {"book": [], "small": [], "lasso": []}
    sizes = {"book": [], "small": []}
    tau2s = 2 * sig ** 2 * math.log(math.e * d) / n
    tgrid = np.exp(np.linspace(math.log(0.005), math.log(3), 80))      # the Lasso's tau, tuned on the average MSE of the same draws
    tuned = np.empty((reps, tgrid.size))
    for i_ in range(reps):
        Y = X @ th + sig * rng.standard_normal(n)
        best = [(float(Y @ Y), np.array([], int))] + [best_subset_rss(X, Y, kk) for kk in range(1, d + 1)]
        for name, t2 in (("book", tau2), ("small", tau2s)):
            kk = int(np.argmin([b[0] / n + t2 * j for j, b in enumerate(best)]))
            tb = ls_on(X, Y, best[kk][1])
            res[name].append(np.sum((X @ (tb - th)) ** 2) / n)
            sizes[name].append(kk)
        tl = lasso(X, Y, sig * math.sqrt(2 * math.log(2 * d) / n) + sig * math.sqrt(2 * math.log(1 / delta) / n))
        res["lasso"].append(np.sum((X @ (tl - th)) ** 2) / n)
        tuned[i_] = [np.sum((X @ (lasso(X, Y, t) - th)) ** 2) / n for t in tgrid]
    jt = int(np.argmin(tuned.mean(0)))
    assert 0 < jt < tgrid.size - 1
    res["lassobest"] = tuned[:, jt]
    dlb = tuned[:, jt] - np.array(res["book"])
    secs = time.perf_counter() - t0
    out = {nm: {"mse": float(np.mean(v)), "se": float(np.std(v) / math.sqrt(reps))} for nm, v in res.items()}
    for nm in sizes:
        out[nm]["size"] = float(np.mean(sizes[nm]))
        out[nm]["exact"] = float(np.mean(np.array(sizes[nm]) == k))
    bound = 224 * k * sig ** 2 * math.log(math.e * d) / n + 32 * sig ** 2 * math.log(1 / delta) / n
    assert out["book"]["mse"] < bound
    say(f"[bic] Remark 2.13: sum C(d,k) k^3 = 2^(d-3) d^2 (d+3), e.g. d = 32: {cnt[4]['work']:.3e} vs d^3 2^d = {cnt[4]['bound']:.3e}")
    say(f"[bic] n = {n}, d = {d} (all {2**d} supports), k = {k}, amplitude 2.5, {reps} draws ({secs:.1f} s): tau^2 (2.14) = {tau2:.3f}: "
        f"MSE {out['book']['mse']:.4f} +- {out['book']['se']:.4f}, |support| {out['book']['size']:.2f} (exact {out['book']['exact']:.2f}); "
        f"tau^2 = 2 log(ed)/n = {tau2s:.3f}: MSE {out['small']['mse']:.4f}, |support| {out['small']['size']:.2f}; "
        f"Lasso (2.16): {out['lasso']['mse']:.4f}; book's bound 224 k log(ed)/n + 32 log(1/delta)/n = {bound:.2f}; oracle sigma^2 k/n = {k/n:.3f}")
    say(f"[bic] the Lasso with tau tuned on these draws: tau = {tgrid[jt]:.4f}, MSE {out['lassobest']['mse']:.4f} +- {out['lassobest']['se']:.4f}; "
        f"minus BIC (2.14), paired: {dlb.mean():.4f} +- {dlb.std()/math.sqrt(reps):.4f}")
    return {"count": cnt, "taubest": float(tgrid[jt]), "lbdse": float(dlb.std() / math.sqrt(reps)), "n": n, "d": d, "k": k, "reps": reps, "tau2": tau2, "tau2s": tau2s, "res": out, "bound": bound,
            "oracle": sig ** 2 * k / n}


# ====================================================================== 10. the Lasso: alpha = tau, ORT = soft thresholding, the path
def blk_lasso():
    from sklearn.linear_model import lars_path
    rng = np.random.default_rng(SEED + 10)
    n, d = 50, 10
    X = gauss_design(rng, n, d)
    th = np.zeros(d); th[:3] = [1.5, -1.0, 0.7]
    Y = X @ th + rng.standard_normal(n)
    tau = 0.12
    a = lasso(X, Y, tau)
    b = lasso_cd(X, Y, tau)
    diff = float(np.abs(a - b).max())
    obj = lambda t: float(np.sum((Y - X @ t) ** 2) / n + 2 * tau * np.abs(t).sum())
    kkt = X.T @ (Y - X @ a) / n                      # KKT: |X_j^T r / n| <= tau, = tau sign(theta_j) on the support
    on = a != 0
    kerr = float(max(np.abs(kkt[on] - tau * np.sign(a[on])).max(), np.abs(kkt[~on]).max() - tau if (~on).any() else -1))
    assert diff < 1e-6 and kerr < 1e-6
    # ORT: X^T X / n = I_d; the Lasso is soft thresholding of y = X^T Y / n at tau (penalty 2 tau)
    Q = np.linalg.qr(rng.standard_normal((n, d)))[0] * math.sqrt(n)
    Yo = Q @ th + rng.standard_normal(n)
    yo = Q.T @ Yo / n
    ort = float(np.abs(lasso(Q, Yo, tau) - soft(yo, tau)).max())
    assert ort < 1e-6
    # the path by LARS: alphas are on scikit-learn's scale, so they are tau directly
    alphas, _, coefs = lars_path(X, Y, method="lasso")
    knot = len(alphas) // 2
    pk = float(np.abs(lasso(X, Y, float(alphas[knot])) - coefs[:, knot]).max())
    assert pk < 1e-6
    tmax = float(np.abs(X.T @ Y).max() / n)
    assert abs(alphas[0] - tmax) < 1e-9 * tmax
    say(f"[lasso] n = {n}, d = {d}, tau = {tau}: scikit-learn (alpha = tau) vs coordinate descent max diff {diff:.1e}, KKT residual {kerr:.1e}, "
        f"objective {obj(a):.6f}; ORT design: Lasso vs soft thresholding at tau {ort:.1e}; path has {len(alphas)} knots, "
        f"starts at tau_max = |X^T Y|_inf / n = {tmax:.4f}; at knot {knot} path vs Lasso {pk:.1e}")
    return {"n": n, "d": d, "tau": tau, "diff": diff, "kkt": kerr, "ort": ort, "pathchk": pk, "tmax": tmax,
            "alphas": r4(alphas, 5), "coefs": [r4(c, 5) for c in coefs], "theta": th.tolist(), "ls": r4(np.linalg.lstsq(X, Y, rcond=None)[0])}


# ====================================================================== 11. Theorem 2.15: the slow rate
def blk_slow():
    rng = np.random.default_rng(SEED + 11)
    d, sig, delta, reps = 200, 1.0, 0.05, 100
    th = np.zeros(d); th[:4] = [0.4, -0.3, 0.2, 0.1]                 # |theta*|_1 = 1
    rows = []
    for n in (25, 50, 100, 200, 400, 800, 1600):
        X = gauss_design(rng, n, d)
        tau = sig * math.sqrt(2 * math.log(2 * d) / n) + sig * math.sqrt(2 * math.log(1 / delta) / n)
        m, ev = [], 0
        for _ in range(reps):
            e = sig * rng.standard_normal(n)
            Y = X @ th + e
            t = lasso(X, Y, tau)
            m.append(np.sum((X @ (t - th)) ** 2) / n)
            ev += np.abs(X.T @ e).max() <= n * tau
        m = np.array(m)
        b = 4 * np.abs(th).sum() * tau                               # 4 |theta*|_1 (sigma sqrt(2 log 2d / n) + sigma sqrt(2 log(1/delta)/n))
        rows.append({"n": n, "tau": tau, "mse": float(m.mean()), "se": float(m.std() / math.sqrt(reps)), "q95": float(np.quantile(m, 0.95)),
                     "bound": b, "event": ev / reps, "null": float(np.sum((X @ th) ** 2) / n)})
        assert np.quantile(m, 1 - delta) <= b and ev / reps >= 1 - delta - 3 * math.sqrt(delta * (1 - delta) / reps)
    lx = np.log([w["n"] for w in rows[2:]]); ly = np.log([w["mse"] for w in rows[2:]])
    slope = float(np.polyfit(lx, ly, 1)[0])
    say(f"[slow] d = {d}, |theta*|_1 = 1, tau from (2.16), delta = {delta}, {reps} draws:")
    for w in rows:
        say(f"   n={w['n']:5d}: tau {w['tau']:.4f}, E MSE {w['mse']:.4f} +- {w['se']:.4f}, 95% quantile {w['q95']:.4f}, bound {w['bound']:.4f}, "
            f"P(|X^T eps|_inf <= n tau) {w['event']:.2f}")
    say(f"[slow] fitted slope of log E MSE on log n for n >= 100: {slope:.3f} (slow-rate bound: -0.5)")
    return {"d": d, "reps": reps, "rows": rows, "slope": slope, "l1": float(np.abs(th).sum())}


# ====================================================================== 12. Proposition 2.16 and Lemma 2.17: incoherence
def blk_inc():
    rng = np.random.default_rng(SEED + 12)
    d, delta, reps = 100, 0.05, 200
    rows = []
    for n in (250, 500, 1000, 2000, 4000, 8000, 16000, 32000, 64000):
        mx = np.empty(reps)
        for r in range(reps):
            X = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(n, d))
            G = (X.T @ X).astype(np.float64) / n          # entries are integers below 2^24: exact in float32
            np.fill_diagonal(G, 0)
            mx[r] = np.abs(G).max()
        rows.append({"n": n, "q95": float(np.quantile(mx, 1 - delta)), "med": float(np.median(mx)),
                     "hoef": math.sqrt(2 * math.log(d * d / delta) / n)})
    need = {}
    ln = np.log([w["n"] for w in rows]); lq = np.log([w["q95"] for w in rows])
    for k in (1, 2, 3):
        target = 1 / (14 * k)
        need[k] = {"emp": float(math.exp(np.interp(-math.log(target), -lq, ln))),
                   "book": 392 * k * k * math.log(1 / delta) + 784 * k * k * math.log(d),
                   "hoef": 2 * math.log(d * d / delta) * (14 * k) ** 2}
        assert need[k]["emp"] <= need[k]["book"]
    say(f"[inc] Rademacher design, d = {d}, {reps} draws per n: 95% quantile of max_(i != j) |X_i^T X_j| / n:")
    for w in rows:
        say(f"   n={w['n']:6d}: q95 {w['q95']:.4f}, median {w['med']:.4f}, union + Hoeffding sqrt(2 log(d^2/delta)/n) {w['hoef']:.4f}")
    for k, v in need.items():
        say(f"[inc] INC({k}) (1/(14k) = {1/(14*k):.4f}) with prob 0.95 needs n = {v['emp']:.0f} measured; Proposition 2.16 asks n >= {v['book']:.0f}")
    Xh = rng.choice([-1.0, 1.0], size=(400, 24))
    Gh = Xh.T @ Xh / 400 - np.eye(24)

    # Lemma 2.17 with k = 1, |S| = 1: the smallest |X theta|^2 / (n |theta_S|^2) over the cone |theta_(S^c)|_1 <= 3 |theta_S|_1.
    # By homogeneity theta_S = 1, and the inner minimum over theta_(S^c) is a convex problem, solved by projected gradient.
    def cone_min(X, i):
        n = X.shape[0]
        Sc = np.setdiff1d(np.arange(X.shape[1]), [i])
        v = ls_l1(X[:, Sc], -X[:, i], 3.0, iters=3000, tol=1e-10)
        return float(np.sum((X[:, i] + X[:, Sc] @ v) ** 2) / n)
    re = {}
    for n in (5000, 200):
        while True:
            X = rng.choice([-1.0, 1.0], size=(n, d))
            inc = float(np.abs(X.T @ X / n - np.eye(d)).max())
            if n < 1000 or inc <= 1 / 14:
                break
        vals = np.array([cone_min(X, i) for i in range(d)])
        re[n] = {"inc": inc, "holds1": bool(inc <= 1 / 14), "min": float(vals.min()), "med": float(np.median(vals))}
    assert re[5000]["holds1"] and re[5000]["min"] >= 0.5
    say(f"[inc] Lemma 2.17 with k = 1, all 100 supports S = {{i}}, inner minimum over the cone by projected gradient: "
        f"n = 5000 (|G - I|_inf = {re[5000]['inc']:.4f} <= 1/14): min ratio {re[5000]['min']:.3f} >= 1/2; "
        f"n = 200 (|G - I|_inf = {re[200]['inc']:.3f}, INC(1) fails): min ratio {re[200]['min']:.3f}")
    return {"d": d, "reps": reps, "delta": delta, "rows": rows, "need": {str(k): v for k, v in need.items()},
            "heat": [r4(row, 3) for row in Gh], "heat_n": 400, "re": {str(k): v for k, v in re.items()}}


# ====================================================================== 13. Theorem 2.18: the fast rate
def blk_fast():
    rng = np.random.default_rng(SEED + 13)
    sig, delta = 1.0, 0.05
    # (a) the theorem's hypotheses hold: Rademacher design with INC(2) verified, k = 2
    d, k, n = 100, 2, 16000
    while True:
        X = rng.choice([-1.0, 1.0], size=(n, d))
        if np.abs(X.T @ X / n - np.eye(d)).max() <= 1 / (14 * k):
            break
    tau = 4 * sig * math.sqrt(math.log(2 * d) / n) + 4 * sig * math.sqrt(math.log(1 / delta) / n)
    th = np.zeros(d); th[:k] = [1.0, -1.0]
    m, l1 = [], []
    for _ in range(100):
        Y = X @ th + sig * rng.standard_normal(n)
        t = lasso(X, Y, tau)
        m.append(np.sum((X @ (t - th)) ** 2) / n); l1.append(np.abs(t - th).sum())
    m, l1 = np.array(m), np.array(l1)
    A = {"n": n, "d": d, "k": k, "tau": tau, "mse": float(m.mean()), "se": float(m.std() / 10), "q95": float(np.quantile(m, 0.95)),
         "l1": float(l1.mean()), "l1q95": float(np.quantile(l1, 0.95)), "b_mse": 32 * k * tau ** 2, "b_l1": 32 * k * tau,
         "rate": k * sig ** 2 * math.log(2 * d / delta) / n, "inc": float(np.abs(X.T @ X / n - np.eye(d)).max())}
    assert A["q95"] <= A["b_mse"] and A["l1q95"] <= A["b_l1"]
    say(f"[fast] (a) Rademacher n = {n}, d = {d}, INC(2) holds (|G - I|_inf = {A['inc']:.4f}), tau = {tau:.4f}: E MSE {A['mse']:.2e}, "
        f"95% q {A['q95']:.2e} <= 32 k tau^2 = {A['b_mse']:.2e}; E|err|_1 {A['l1']:.4f} <= 32 k tau = {A['b_l1']:.3f}; "
        f"k sigma^2 log(2d/delta)/n = {A['rate']:.2e}")
    # (b) Gaussian design below the incoherence regime: MSE against n and k, theory tau and the slow-rate tau
    d = 500
    rows = []
    for k in (2, 5, 10):
        for n in (100, 200, 400, 800, 1600):
            X = gauss_design(rng, n, d)
            th = np.zeros(d); th[:k] = rng.choice([-1.0, 1.0], k)
            tF = 4 * sig * math.sqrt(math.log(2 * d) / n) + 4 * sig * math.sqrt(math.log(1 / delta) / n)
            tS = sig * math.sqrt(2 * math.log(2 * d) / n) + sig * math.sqrt(2 * math.log(1 / delta) / n)
            mf, ms = [], []
            for _ in range(40):
                Y = X @ th + sig * rng.standard_normal(n)
                mf.append(np.sum((X @ (lasso(X, Y, tF) - th)) ** 2) / n)
                ms.append(np.sum((X @ (lasso(X, Y, tS) - th)) ** 2) / n)
            rows.append({"k": k, "n": n, "fast": float(np.mean(mf)), "fse": float(np.std(mf) / math.sqrt(40)),
                         "slowtau": float(np.mean(ms)), "sse": float(np.std(ms) / math.sqrt(40)),
                         "rate": k * sig ** 2 * math.log(2 * d / delta) / n, "tauF": tF, "tauS": tS})
    say(f"[fast] (b) Gaussian design, d = {d}, 40 draws: E MSE at tau of Thm 2.18 | at tau of (2.16), against k sigma^2 log(2d/delta)/n:")
    for w in rows:
        say(f"   k={w['k']:2d} n={w['n']:5d}: {w['fast']:.4f} | {w['slowtau']:.4f}; rate {w['rate']:.4f}; ratio {w['fast']/w['rate']:.2f}")
    sl = {}
    for k in (2, 5, 10):
        rr = [w for w in rows if w["k"] == k and w["n"] >= 400]
        sl[k] = float(np.polyfit(np.log([w["n"] for w in rr]), np.log([w["fast"] for w in rr]), 1)[0])
    say(f"[fast] slopes of log MSE on log n for n >= 400: {sl}")
    # (c) MSE against the tuning tau at one setting
    k, n = 5, 400
    X = gauss_design(rng, n, d)
    th = np.zeros(d); th[:k] = rng.choice([-1.0, 1.0], k)
    mults = np.exp(np.linspace(math.log(0.01), math.log(3), 24))
    tF = 4 * sig * math.sqrt(math.log(2 * d) / n) + 4 * sig * math.sqrt(math.log(1 / delta) / n)
    E = sig * rng.standard_normal((30, n))
    curve = []
    for mlt in mults:
        mm = [np.sum((X @ (lasso(X, X @ th + E[r], mlt * tF) - th)) ** 2) / n for r in range(30)]
        curve.append({"tau": float(mlt * tF), "mse": float(np.mean(mm)), "se": float(np.std(mm) / math.sqrt(30))})
    bi = int(np.argmin([c["mse"] for c in curve]))
    assert 0 < bi < len(curve) - 1                      # the sweep brackets its optimum
    say(f"[fast] (c) k = {k}, n = {n}: MSE against tau, best tau {curve[bi]['tau']:.4f} ({curve[bi]['tau']/tF:.2f} x Thm 2.18's {tF:.4f}) "
        f"with MSE {curve[bi]['mse']:.4f}; at Thm 2.18's tau {np.interp(tF, [c['tau'] for c in curve], [c['mse'] for c in curve]):.4f}")
    return {"A": A, "rows": rows, "slopes": {str(k): v for k, v in sl.items()}, "d": d,
            "curve": curve, "curve_k": k, "curve_n": n, "tauF": tF, "best": curve[bi]}


# ====================================================================== Problems 2.1-2.7
def blk_p21():
    """Ridge: theta = (X^T X + n tau I)^-1 X^T Y; bias = -n tau (X^T X + n tau I)^-1 theta*, |bias|_2 <= |theta*|_2."""
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(SEED + 21)
    n, d, sig = 30, 6, 1.0
    A = rng.standard_normal((n, 4))
    X = np.c_[A, A[:, 0] + A[:, 1], A[:, 2] - A[:, 3]]            # rank 4 < d = 6
    assert np.linalg.matrix_rank(X) == 4
    th = np.array([1.0, -0.5, 0.8, 0.3, -0.6, 0.4])
    G = X.T @ X
    Y = X @ th + sig * rng.standard_normal(n)
    rows = []
    for tau in np.exp(np.linspace(math.log(1e-4), math.log(1e2), 41)):
        M = np.linalg.inv(G + n * tau * np.eye(d))
        t = M @ X.T @ Y
        sk = Ridge(alpha=n * tau, fit_intercept=False, solver="cholesky").fit(X, Y).coef_
        assert np.abs(t - sk).max() < 1e-8 * (1 + np.abs(t).max())
        b = -n * tau * M @ th
        assert np.linalg.norm(b) <= np.linalg.norm(th) * (1 + 1e-12)
        var = sig ** 2 * float(np.trace(M @ G @ M))
        rows.append({"tau": float(tau), "bias": float(np.linalg.norm(b)), "var": var})
    P0 = np.eye(d) - np.linalg.pinv(G) @ G                           # projection on the null space of X^T X
    lim0 = float(np.linalg.norm(P0 @ th))
    assert abs(rows[0]["bias"] - lim0) < 1e-2 * lim0
    # Monte Carlo check of the bias formula at tau = 0.1
    tau = 0.1
    M = np.linalg.inv(G + n * tau * np.eye(d))
    E = sig * rng.standard_normal((20000, n))
    T = (M @ X.T @ (X @ th + E).T).T
    emp = T.mean(0) - th
    se = T.std(0) / math.sqrt(20000)
    form = -n * tau * M @ th
    z = float(np.abs((emp - form) / se).max())
    assert z < 4.5
    say(f"[p21] n = {n}, d = {d}, rank 4: closed form = scikit-learn Ridge(alpha = n tau) on 41 values of tau; |bias| rises from "
        f"{rows[0]['bias']:.4f} (= |P_null theta*| = {lim0:.4f}) to {rows[-1]['bias']:.4f} < |theta*| = {np.linalg.norm(th):.4f}; "
        f"MC bias at tau = 0.1 matches the formula, max |z| = {z:.2f}")
    return {"n": n, "d": d, "rows": rows, "norm": float(np.linalg.norm(th)), "lim0": lim0, "z": z}


def blk_p22():
    """lambda_min of E[X X^T], X = (1, Z, ..., Z^(d-1)): Hankel matrix of moments, in 80-digit arithmetic."""
    import mpmath as mp
    mp.mp.dps = 80
    def lmin(mom, d):
        M = mp.matrix(d, d)
        for i in range(d):
            for j in range(d):
                M[i, j] = mom(i + j)
        return float(min(mp.eigsy(M, eigvals_only=True)))
    uni = lambda m: mp.mpf(1) / (m + 1)
    gau = lambda m: mp.mpf(0) if m % 2 else mp.fac2(m - 1) if m > 0 else mp.mpf(1)
    dis = lambda m: (mp.mpf(0) ** m + 1 + mp.mpf(2) ** m) / 3     # Z uniform on {0, 1, 2}: no density
    rows = []
    for d in range(1, 11):
        u, g, s = lmin(uni, d), lmin(gau, d), lmin(dis, d)
        rows.append({"d": d, "unif": u, "gauss": g, "disc": s})
        assert u > 0 and g > 0
        assert (s > 1e-30) == (d <= 3)
    say("[p22] lambda_min E[XX^T], d = 1..10: uniform " + ", ".join(f"{w['unif']:.2e}" for w in rows) +
        "; Gaussian " + ", ".join(f"{w['gauss']:.2e}" for w in rows) + "; Z on {0,1,2}: " + ", ".join(f"{w['disc']:.1e}" for w in rows))
    return {"rows": rows}


def blk_p23():
    rng = np.random.default_rng(SEED + 23)
    d, n, sig, delta, reps = 100, 100, 1.0, 0.05, 20000
    tau = sig * math.sqrt(2 * math.log(2 * d / delta) / n)
    th = np.linspace(-5, 5, d) * tau
    th[np.abs(th) < 1e-12] = 0.05 * tau
    XI = sig / math.sqrt(n) * rng.standard_normal((reps, d))
    A = np.abs(XI).max(1) <= tau
    H = hard(th + XI[A], 2 * tau)
    ratio = np.abs(H - th) / np.minimum(np.abs(th), tau)
    mx = float(ratio.max())
    assert mx <= 3 + 1e-9
    j, = np.unravel_index(np.argmax(ratio), ratio.shape)[1:]
    # the extreme case: theta*_j just under 3 tau and xi_j = -tau gives y_j = 2 tau - (tiny), error 3 tau
    t3 = 3 * tau * (1 - 1e-9)
    ex = abs(hard(np.array([t3 - tau]), 2 * tau)[0] - t3) / min(t3, tau)
    hist, edges = np.histogram(ratio.ravel(), bins=30, range=(0, 3))
    say(f"[p23] {int(A.sum())} draws on the event A, {d} coordinates from -5 tau to 5 tau: max |hrd - theta*| / min(|theta*|, tau) = {mx:.4f} "
        f"(at theta*_j = {th[j]/tau:.2f} tau); worst case theta* = 3 tau, xi = -tau gives {ex:.6f}")
    return {"tau": tau, "onA": int(A.sum()), "max": mx, "at": float(th[j] / tau), "extreme": ex,
            "hist": {"counts": hist.tolist(), "edges": edges.tolist()}}


def blk_p24():
    wl = lambda t, q: float(np.max(np.arange(1, t.size + 1) ** (1 / q) * np.sort(np.abs(t))[::-1]))
    a, b = np.array([1.0, 0.5]), np.array([0.5, 1.0])
    ex = (wl(a, 1), wl(b, 1), wl(a + b, 1))
    assert ex[2] > ex[0] + ex[1]
    rng = np.random.default_rng(SEED + 24)
    for q in (0.5, 1.0, 1.5):
        for _ in range(2000):
            t = rng.standard_cauchy(rng.integers(1, 50))
            assert wl(t, q) <= np.sum(np.abs(t) ** q) ** (1 / q) * (1 + 1e-12)
    d, sig, reps, delta = 2000, 1.0, 200, 0.01
    out = {}
    for q in (0.5, 1.0):
        th = np.arange(1, d + 1) ** (-1 / q)                          # weak lq norm exactly 1
        rows = []
        for n in (1e2, 1e3, 1e4, 1e5, 1e6):
            tau = sig * math.sqrt(2 * math.log(2 * d / delta) / n)
            Y = th + sig / math.sqrt(n) * rng.standard_normal((reps, d))
            e = np.sum((hard(Y, 2 * tau) - th) ** 2, 1)
            x = sig ** 2 * math.log(2 * d) / n
            rows.append({"n": n, "mse": float(e.mean()), "q99": float(np.quantile(e, 0.99)), "x": x, "rate": x ** (1 - q / 2)})
        sl = float(np.polyfit(np.log([w["x"] for w in rows]), np.log([w["mse"] for w in rows]), 1)[0])
        assert abs(sl - (1 - q / 2)) < 0.1
        out[str(q)] = {"rows": rows, "slope": sl, "cq": float(max(w["q99"] / w["rate"] for w in rows))}
    say(f"[p24] (a) |(1, 1/2)|_wl1 = {ex[0]}, |(1/2, 1)|_wl1 = {ex[1]}, |(3/2, 3/2)|_wl1 = {ex[2]} > {ex[0]+ex[1]}; (b) holds on 6000 random vectors; "
        f"(d) theta*_j = j^(-1/q), d = {d}: fitted slopes of log MSE on log(sigma^2 log 2d / n): q = 0.5: {out['0.5']['slope']:.3f} (1 - q/2 = 0.75), "
        f"q = 1: {out['1.0']['slope']:.3f} (0.5); largest 99% quantile / rate: {out['0.5']['cq']:.2f}, {out['1.0']['cq']:.2f}")
    return {"ex": ex, "d": d, "q": out}


def blk_p25():
    rng = np.random.default_rng(SEED + 25)
    tau = 0.4
    grid = np.linspace(-4, 4, 80001)
    ys = rng.uniform(-3, 3, 2000)
    eh = es = 0.0
    for y in ys:
        fh = (y - grid) ** 2 + 4 * tau ** 2 * (grid != 0)
        fs = (y - grid) ** 2 + 4 * tau * np.abs(grid)
        eh = max(eh, abs(grid[np.argmin(fh)] - hard(np.array([y]), 2 * tau)[0]))
        es = max(es, abs(grid[np.argmin(fs)] - soft(np.array([y]), 2 * tau)[0]))
    h = grid[1] - grid[0]
    assert eh <= h and es <= h
    say(f"[p25] 2000 values of y, tau = {tau}: grid argmin (spacing {h:.0e}) vs thresholding at 2 tau: max diff hard {eh:.1e}, soft {es:.1e}")
    return {"tau": tau, "eh": eh, "es": es, "h": h}


def blk_p26():
    rng = np.random.default_rng(SEED + 26)
    n, d, sig, reps = 40, 12, 1.0, 100
    X = gauss_design(rng, n, d)
    cs = (2.0, 8.0)
    pens = {}
    for c in cs:
        pens[(c, "bic")] = lambda j, c=c: c * sig ** 2 * math.log(math.e * d) / n * j
        pens[(c, "mod")] = lambda j, c=c: c * sig ** 2 / n * j * math.log(math.e * d / j) if j else 0.0
    rows = []
    for k in (1, 2, 4, 6, 8, 10):
        th = np.zeros(d); th[:k] = rng.choice([-1.0, 1.0], k)
        acc = {key: [] for key in pens}
        for _ in range(reps):
            Y = X @ th + sig * rng.standard_normal(n)
            best = [(float(Y @ Y), np.array([], int))] + [best_subset_rss(X, Y, j) for j in range(1, d + 1)]
            for key, pen in pens.items():
                j = int(np.argmin([b[0] / n + pen(i) for i, b in enumerate(best)]))
                acc[key].append(np.sum((X @ (ls_on(X, Y, best[j][1]) - th)) ** 2) / n)
        w = {"k": k, "rate": k * sig ** 2 * math.log(math.e * d / k) / n, "rate_bic": k * sig ** 2 * math.log(math.e * d) / n}
        for c in cs:
            b_, m_ = np.array(acc[(c, "bic")]), np.array(acc[(c, "mod")])
            w[f"bic{c:g}"] = float(b_.mean()); w[f"mod{c:g}"] = float(m_.mean())
            w[f"diff{c:g}"] = float((b_ - m_).mean()); w[f"dse{c:g}"] = float((b_ - m_).std() / math.sqrt(reps))
        rows.append(w)
    say(f"[p26] n = {n}, d = {d}, amplitudes +-1, {reps} paired draws: BIC (penalty c sigma^2 log(ed)/n per coefficient) vs "
        "modified BIC (c sigma^2 log(ed/j)/n per coefficient at size j):")
    for w in rows:
        say(f"   k={w['k']:2d}: c = 2: BIC {w['bic2']:.4f}, modified {w['mod2']:.4f}, difference {w['diff2']:+.4f} +- {w['dse2']:.4f}; "
            f"c = 8: BIC {w['bic8']:.4f}, modified {w['mod8']:.4f}, difference {w['diff8']:+.4f} +- {w['dse8']:.4f}; "
            f"k log(ed/k)/n {w['rate']:.3f}, k log(ed)/n {w['rate_bic']:.3f}")
    return {"n": n, "d": d, "cs": list(cs), "reps": reps, "rows": rows}


def blk_p27():
    rng = np.random.default_rng(SEED + 27)
    n, d, sig, reps = 100, 200, 1.0, 2000
    X = gauss_design(rng, n, d)
    tau = 4 * sig * math.sqrt(2 * math.log(2 * d) / n)
    C = (2 * math.sqrt(2) + 1) / (2 * math.sqrt(2) - 1)
    out = {}
    for name, th0 in (("weak", [0.4, -0.3, 0.2, 0.1]), ("strong", [3.0, -2.0, 1.0])):
        th = np.zeros(d); th[:len(th0)] = th0
        ev = 0; rmax = 0.0; det = 0.0
        for r in range(reps):
            e = sig * rng.standard_normal(n)
            t = lasso(X, X @ th + e, tau)
            m = float(np.abs(X.T @ e).max())
            ratio = np.abs(t).sum() / np.abs(th).sum()
            ev += m <= 2 * sig * math.sqrt(n * math.log(2 * d))
            rmax = max(rmax, ratio)
            det = max(det, ratio / ((n * tau + m) / (n * tau - m)))   # the per-draw inequality, valid whenever m < n tau
        assert det <= 1 + 1e-6 and rmax <= C
        out[name] = {"event": ev / reps, "rmax": rmax, "det": det, "l1": float(np.abs(th).sum())}
    assert out["weak"]["event"] >= 1 - 1 / (2 * d) - 3 * math.sqrt(1 / (2 * d) / reps)
    say(f"[p27] n = {n}, d = {d}, 2 tau = 8 sigma sqrt(2 log(2d)/n) = {2*tau:.4f}, {reps} draws: event |X^T eps|_inf <= 2 sigma sqrt(n log 2d) "
        f"in {out['weak']['event']:.4f} and {out['strong']['event']:.4f} of draws (>= 1 - 1/(2d) = {1-1/(2*d):.4f}); max |theta_L|_1/|theta*|_1 = "
        f"{out['weak']['rmax']:.3f} (weak), {out['strong']['rmax']:.3f} (strong), C = {C:.4f}; per-draw bound used at most {max(out['weak']['det'], out['strong']['det']):.3f} of itself")
    return {"n": n, "d": d, "tau": tau, "C": C, "reps": reps, "res": out}


# ====================================================================== added by the audit of 2026-12-25: rankings with tuned constants, more seeds
def blk_fig21b():
    """20 target images drawn at random: least squares at its best d (exact, needs mu*) against the Lasso with tau of (2.16) and its refit."""
    from esl_data import load
    Z = np.asarray(load("zip.train"), dtype=float)
    lab, P = Z[:, 0].astype(int), Z[:, 1:]
    n, sig, delta, draws = 256, 0.6, 0.05, 2
    rng = np.random.default_rng(SEED + 31)
    rows = []
    for i in rng.choice(len(P), 20, replace=False):
        mu, L = P[i], np.delete(P, i, axis=0)
        Q = np.linalg.qr(L[:n].T)[0]
        risk = (float(mu @ mu) - np.cumsum((Q.T @ mu) ** 2)) / n + sig ** 2 * np.arange(1, n + 1) / n
        Xf = L.T * (math.sqrt(n) / np.linalg.norm(L, axis=1))
        tau = sig * math.sqrt(2 * math.log(2 * Xf.shape[1]) / n) + sig * math.sqrt(2 * math.log(1 / delta) / n)
        a, b = [], []
        for _ in range(draws):
            Y = mu + sig * rng.standard_normal(n)
            t = lasso(Xf, Y, tau)
            a.append(np.mean((Xf @ t - mu) ** 2)); b.append(np.mean((Xf @ ls_on(Xf, Y, np.nonzero(t)[0]) - mu) ** 2))
        rows.append({"lab": int(lab[i]), "ls": float(risk.min()), "d": int(risk.argmin()) + 1, "lasso": float(np.mean(a)), "refit": float(np.mean(b))})
    g = lambda k: np.array([r[k] for r in rows])
    out = {"rows": rows, "ls": float(g("ls").mean()), "lasso": float(g("lasso").mean()), "refit": float(g("refit").mean()),
           "lasso_wins": int(np.sum(g("lasso") < g("ls"))), "refit_beats_ls": int(np.sum(g("refit") < g("ls"))),
           "refit_beats_lasso": int(np.sum(g("refit") < g("lasso")))}
    say(f"[fig21b] 20 random target digits, {draws} noise draws each: mean MSE LS at its best d {out['ls']:.4f} (best d from {g('d').min()} to {g('d').max()}), "
        f"Lasso (2.16) {out['lasso']:.4f}, refit {out['refit']:.4f}; Lasso below LS for {out['lasso_wins']} of 20, refit below LS for "
        f"{out['refit_beats_ls']}, refit below Lasso for {out['refit_beats_lasso']}")
    return out


def blk_l0s():
    """Best subset with strong coefficients (+-1), a fresh design in every draw: the logarithm is a price for weak ones."""
    rng = np.random.default_rng(SEED + 32)
    n, k, reps = 50, 2, 300
    rows = []
    for d in (4, 8, 16, 32, 64, 128):
        w = {"d": d}
        for nm, amp in (("weak", 0.3), ("strong", 1.0)):
            e = []
            hit = 0
            for _ in range(reps):
                X = gauss_design(rng, n, d)
                th = np.zeros(d); th[0], th[1] = amp, -amp
                Y = X @ th + rng.standard_normal(n)
                _, S = best_subset_rss(X, Y, k)
                e.append(np.sum((X @ (ls_on(X, Y, S) - th)) ** 2) / n)
                hit += set(S.tolist()) == {0, 1}
            w[nm] = float(np.mean(e)); w[nm + "se"] = float(np.std(e) / math.sqrt(reps)); w[nm + "hit"] = hit / reps
        rows.append(w)
    say(f"[l0s] n = {n}, k = {k}, {reps} draws, fresh design each: best subset's MSE for amplitude 0.3 | 1 (oracle {k/n}):")
    for w in rows:
        say(f"   d={w['d']:3d}: {w['weak']:.4f} +- {w['weakse']:.4f} | {w['strong']:.4f} +- {w['strongse']:.4f} (support found {w['stronghit']:.3f})")
    return {"rows": rows, "reps": reps}


def blk_thr2():
    """Exact risk of both thresholding rules by Gaussian integrals; the best threshold for each at every amplitude."""
    from scipy.stats import norm
    d, n, delta, k = 1000, 100, 0.05, 20
    s = 1 / math.sqrt(n)
    tau = math.sqrt(2 * math.log(2 * d / delta) / n)
    g = lambda z: norm.cdf(z) - z * norm.pdf(z)                      # the integral of z^2 phi(z) up to z
    def rh(a, t):
        lo, hi = (-t - a) / s, (t - a) / s
        return s * s * (1 - g(hi) + g(lo)) + a * a * (norm.cdf(hi) - norm.cdf(lo))
    def rs(a, t):
        lo, hi = (-t - a) / s, (t - a) / s
        return (s * s * (1 - g(hi)) - 2 * t * s * norm.pdf(hi) + t * t * norm.sf(hi)
                + s * s * g(lo) - 2 * t * s * norm.pdf(lo) + t * t * norm.cdf(lo) + a * a * (norm.cdf(hi) - norm.cdf(lo)))
    # the closed forms against a simulation of one coordinate
    rng = np.random.default_rng(SEED + 33)
    for a, t in ((0.0, 0.2), (0.3, 0.2), (0.5, 0.5), (0.8, 0.9), (2.0, 0.9)):
        y = a + s * rng.standard_normal(400000)
        for f, r in ((hard, rh), (soft, rs)):
            e = (f(y, t) - a) ** 2
            assert abs(e.mean() - r(a, t)) < 4.5 * e.std() / math.sqrt(y.size) + 1e-12
    ts = np.linspace(0, 2, 4001)
    rows = []
    for m in np.round(np.arange(0, 6.01, 0.1), 1):
        a = m * tau
        H, S = k * rh(a, ts) + (d - k) * rh(0.0, ts), k * rs(a, ts) + (d - k) * rs(0.0, ts)
        i, j = int(np.argmin(H)), int(np.argmin(S))
        rows.append({"m": float(m), "h": float(H[i]), "th": float(ts[i] / tau), "s": float(S[j]), "ts": float(ts[j] / tau),
                     "h2": float(k * rh(a, 2 * tau) + (d - k) * rh(0.0, 2 * tau)), "s2": float(k * rs(a, 2 * tau) + (d - k) * rs(0.0, 2 * tau))})
    lead = max(w["h2"] - w["s2"] for w in rows)                     # soft's largest advantage at the common threshold 2 tau
    cross = [w["m"] for w in rows if w["m"] > 0 and w["s"] < w["h"]]
    say(f"[thr2] exact risk, d = {d}, k = {k}: at the common threshold 2 tau soft is below hard by at most {lead:.1e} on 61 amplitudes from 0 to 6 tau; with the best threshold for each amplitude "
        f"soft is below hard for a from {min(cross)} tau to {max(cross)} tau, hard above that; " + "; ".join(
        f"a = {w['m']} tau: hard {w['h']:.3f} at {w['th']:.2f} tau, soft {w['s']:.3f} at {w['ts']:.2f} tau" for w in rows if w["m"] in (0.5, 0.8, 1.0, 2.0, 6.0)))
    return {"rows": rows, "tau": tau, "last_soft": max(cross), "lead2": float(lead)}


def blk_slow2():
    """The slow rate as a worst case: |theta*|_1 = 1 spread over round(1/tau) equal coordinates, a new theta* at every n."""
    rng = np.random.default_rng(SEED + 34)
    d, delta, reps = 200, 0.05, 40
    rows = []
    for n in (100, 200, 400, 800, 1600, 3200, 6400):
        tau = math.sqrt(2 * math.log(2 * d) / n) + math.sqrt(2 * math.log(1 / delta) / n)
        m = max(1, round(1 / tau))
        th = np.zeros(d); th[:m] = 1 / m
        e = []
        for _ in range(reps):
            X = gauss_design(rng, n, d)
            t = lasso(X, X @ th + rng.standard_normal(n), tau)
            e.append(np.sum((X @ (t - th)) ** 2) / n)
        rows.append({"n": n, "m": m, "tau": tau, "mse": float(np.mean(e)), "se": float(np.std(e) / math.sqrt(reps)), "ratio": float(np.mean(e) / tau)})
        assert np.mean(e) <= 4 * tau
    slope = float(np.polyfit(np.log([w["n"] for w in rows]), np.log([w["mse"] for w in rows]), 1)[0])
    assert abs(slope + 0.5) < 0.05
    say(f"[slow2] d = {d}, theta* = 1/m on m = round(1/tau) coordinates, {reps} draws, fresh designs: slope {slope:.3f}; " + "; ".join(
        f"n = {w['n']}: m = {w['m']}, MSE {w['mse']:.4f} +- {w['se']:.4f} = {w['ratio']:.3f} tau" for w in rows))
    return {"rows": rows, "slope": slope, "reps": reps}


def blk_cone2():
    """Lemma 2.17's ratio for k = 1 on eight fresh +-1 designs per n: below which n does it drop under 1/2?"""
    rng = np.random.default_rng(SEED + 35)
    d = 100
    rows = []
    for n in (100, 150, 200, 300):
        v, inc = [], []
        for _ in range(8):
            X = rng.choice([-1.0, 1.0], size=(n, d))
            inc.append(np.abs(X.T @ X / n - np.eye(d)).max())
            m = np.inf
            for i in range(d):
                Sc = np.delete(np.arange(d), i)
                w = ls_l1(X[:, Sc], -X[:, i], 3.0, iters=3000, tol=1e-9)
                m = min(m, float(np.sum((X[:, i] + X[:, Sc] @ w) ** 2) / n))
            v.append(m)
        rows.append({"n": n, "min": float(min(v)), "max": float(max(v)), "med": float(np.median(v)), "incmin": float(min(inc))})
    say("[cone2] smallest |X theta|^2/(n |theta_S|^2) over the cone, |S| = 1, d = 100, 8 designs per n: " + "; ".join(
        f"n = {w['n']}: {w['min']:.3f} to {w['max']:.3f} (|G - I|_inf at least {w['incmin']:.3f})" for w in rows))
    return {"rows": rows}


def _all_sizes(X, Y, th):
    """RSS/n of the best support of every size 0..d, and the MSE of each of those fits."""
    n, d = X.shape
    best = [(float(Y @ Y), np.array([], int))] + [best_subset_rss(X, Y, j) for j in range(1, d + 1)]
    return np.array([b[0] for b in best]) / n, np.array([np.sum((X @ (ls_on(X, Y, b[1]) - th)) ** 2) / n for b in best])


def blk_p26t():
    """BIC against modified BIC with the penalty constant c tuned for each (average MSE over 200 draws, fresh designs)."""
    rng = np.random.default_rng(SEED + 36)
    n, d, reps = 40, 12, 200
    cs = np.exp(np.linspace(math.log(0.125), math.log(64), 73))
    J = np.arange(d + 1)
    pb = math.log(math.e * d) / n * J
    pm = np.array([0.0] + [j * math.log(math.e * d / j) / n for j in range(1, d + 1)])
    out = {}
    for amp in (1.0, 0.5):
        rows = []
        for k in (1, 2, 4, 6, 8, 10):
            B, M_, T = np.empty((reps, cs.size)), np.empty((reps, cs.size)), np.empty(reps)
            for r in range(reps):
                X = gauss_design(rng, n, d)
                th = np.zeros(d); th[:k] = amp * rng.choice([-1.0, 1.0], k)
                rss, e = _all_sizes(X, X @ th + rng.standard_normal(n), th)
                B[r] = e[[int(np.argmin(rss + c * pb)) for c in cs]]
                M_[r] = e[[int(np.argmin(rss + c * pm)) for c in cs]]
                T[r] = e[int(np.argmin(rss + (16 * math.log(6) + 32 * math.log(math.e * d)) / n * J))]
            i, j = int(np.argmin(B.mean(0))), int(np.argmin(M_.mean(0)))
            df = B[:, i] - M_[:, j]
            rows.append({"k": k, "bic": float(B[:, i].mean()), "cb": float(cs[i]), "mod": float(M_[:, j].mean()), "cm": float(cs[j]),
                         "diff": float(df.mean()), "dse": float(df.std() / math.sqrt(reps)), "thm214": float(T.mean())})
        out[f"{amp:g}"] = rows
        say(f"[p26t] amplitude {amp:g}, {reps} draws, c tuned for each estimator and k on 73 values from 1/8 to 64:")
        for w in rows:
            say(f"   k={w['k']:2d}: BIC {w['bic']:.4f} (c = {w['cb']:.2f}), modified {w['mod']:.4f} (c = {w['cm']:.2f}), BIC - modified {w['diff']:+.4f} +- {w['dse']:.4f}; "
                f"BIC at tau^2 of (2.14): {w['thm214']:.4f}")
    return {"n": n, "d": d, "reps": reps, "amp": out}


def blk_p24s():
    """Problem 2.4 (d): exact risk of hard thresholding on theta*_j = j^(-1/q), local slopes in n."""
    from scipy.stats import norm
    g = lambda z: norm.cdf(z) - z * norm.pdf(z)
    d, delta = 2000, 0.01
    out = {}
    for q in (0.5, 1.0):
        th = np.arange(1, d + 1) ** (-1 / q)
        r = []
        for e in range(2, 9):
            s = 10.0 ** (-e / 2); t = 2 * math.sqrt(2 * math.log(2 * d / delta)) * s
            lo, hi = (-t - th) / s, (t - th) / s
            r.append(float(np.sum(s * s * (1 - g(hi) + g(lo)) + th * th * (norm.cdf(hi) - norm.cdf(lo)))))
        out[f"{q}"] = [float(v) for v in -np.diff(np.log10(r))]
        # the bound of the answer: 9 * 2/(2-q) * L^q * tau^(2-q) bounds 9 sum min(theta^2, tau^2), L = 1
        for e in range(-2, 9):
            tau = math.sqrt(2 * math.log(2 * d / delta) / 10.0 ** e)
            assert np.sum(np.minimum(th ** 2, tau ** 2)) <= 2 / (2 - q) * tau ** (2 - q) * (1 + 1e-12)
    say("[p24s] exact risk of hard thresholding, local slopes between n = 10^2, 10^3, ..., 10^8: " + "; ".join(
        f"q = {q}: " + ", ".join(f"{v:.3f}" for v in w) for q, w in out.items()))
    return out


BLOCKS = {"fig21": blk_fig21, "prostate": blk_prostate, "geom": blk_geom, "thm22": blk_thm22, "rem23": blk_rem23, "l1": blk_l1, "l0": blk_l0,
          "seq": blk_seq, "thr": blk_thrrisk, "bic": blk_bic, "lasso": blk_lasso, "slow": blk_slow, "inc": blk_inc,
          "fast": blk_fast, "p21": blk_p21, "p22": blk_p22, "p23": blk_p23, "p24": blk_p24, "p25": blk_p25,
          "p26": blk_p26, "p27": blk_p27, "fig21b": blk_fig21b, "l0s": blk_l0s, "thr2": blk_thr2, "slow2": blk_slow2, "cone2": blk_cone2,
          "p26t": blk_p26t, "p24s": blk_p24s}


def main():
    only = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1].split(",")
    t0 = time.perf_counter()
    out = {"seed": SEED}
    for name, fn in BLOCKS.items():
        if only and name not in only:
            continue
        t = time.perf_counter()
        out[name] = fn()
        say(f"   ({name}: {time.perf_counter() - t:.1f} s)")
    if only:
        return
    import scipy, sklearn, cvxpy
    out["env"] = {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                  "sklearn": sklearn.__version__, "cvxpy": cvxpy.__version__,
                  "machine": "MacBook (Apple silicon, macOS)", "date": str(date.today())}
    say(f"total {time.perf_counter() - t0:.0f} s; numpy {np.__version__}, scipy {scipy.__version__}, scikit-learn {sklearn.__version__}, "
        f"cvxpy {cvxpy.__version__}")
    D = HERE / "data"
    D.mkdir(exist_ok=True)
    (D / "ch02-linreg.json").write_text(json.dumps(out, indent=1))
    (D / f"ch02-linreg-{date.today()}.txt").write_text("\n".join(LOG) + "\n")
    js = "/* Generated by checks/ch02_linreg.py. Do not edit. */\nwindow.CH02 = " + json.dumps(out, separators=(",", ":")) + ";\n"
    (HERE / "assets" / "ch02-data.js").write_text(js)
    say(f"ok: wrote data/ch02-linreg.json and assets/ch02-data.js ({len(js):,} bytes)")


if __name__ == "__main__":
    main()
