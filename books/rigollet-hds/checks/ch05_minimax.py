#!/usr/bin/env python3
"""Every number on the Chapter 5 page (ch05.html, minimax lower bounds) of the Rigollet HDS companion.

    .venv/bin/python books/rigollet-hds/checks/ch05_minimax.py

The notes have no data and no code, and Chapter 5 is all inequalities. Each block below predicts a number
by hand (an exact formula, or the inequality the notes prove) and measures it, exactly where the law is
known (normal, binomial and hypergeometric tails, quadrature) and by seeded Monte Carlo otherwise, with
tolerances sized to the Monte Carlo error (5 standard errors) or to floating point (a few hundred eps times
the sizes involved). It writes data/ch05-minimax.json, a dated log data/ch05-minimax-<date>.txt and
assets/ch05-data.js (window.CH05).

Units: the Gaussian sequence model (5.1) observes Y = theta* + eps with eps ~ N_d(0, sigma^2/n I_d).
Every block states its sigma, n and d.
"""
import itertools
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
from scipy import integrate, optimize, stats
from scipy.special import xlogy

HERE = Path(__file__).resolve().parent.parent
SEED = 20261210
LOG = []
out = {}
norm, binom, hypergeom, chi2 = stats.norm, stats.binom, stats.hypergeom, stats.chi2
EPS = np.finfo(float).eps


def say(*a):
    s = " ".join(str(x) for x in a)
    LOG.append(s)
    print(s)


def r(x, d=6):
    return float(round(float(x), d))


def se_p(p, n):
    return math.sqrt(max(p * (1 - p), 1e-12) / n)


def kl_ber(a, b):
    """KL(Ber(a), Ber(b)) with 0 log 0 = 0."""
    return xlogy(a, a) - xlogy(a, b) + xlogy(1 - a, 1 - a) - xlogy(1 - a, 1 - b)


def proj_l1(Y, R):
    """Euclidean projection of each row of Y onto the l1 ball of radius R (sort-based, exact)."""
    A = np.abs(Y)
    inside = A.sum(axis=1) <= R
    U = -np.sort(-A, axis=1)
    css = np.cumsum(U, axis=1) - R
    j = np.arange(1, Y.shape[1] + 1)
    cond = U > css / j
    rho = Y.shape[1] - np.argmax(cond[:, ::-1], axis=1)          # last index where cond holds (1-based)
    tau = css[np.arange(len(Y)), rho - 1] / rho
    P = np.sign(Y) * np.maximum(A - tau[:, None], 0)
    P[inside] = Y[inside]
    return P


def main():
    rng = np.random.default_rng(SEED)

    # ---------------------------------------------------------------- 1. risk functions and the worst case (Def. 5.1)
    sig, n = 1.0, 25
    s2n = sig ** 2 / n                                   # variance of Y in the 1-D GSM
    reps = 200_000
    risk_rows = []
    for th in (0.0, 0.2, 0.4):
        Y = th + math.sqrt(s2n) * rng.standard_normal(reps)
        for name, est, pred in (("Y", Y, s2n), ("half", 0.5 * Y, 0.25 * s2n + 0.25 * th ** 2), ("zero", 0 * Y, th ** 2)):
            L = (est - th) ** 2
            m, se = float(L.mean()), float(L.std() / math.sqrt(reps)) + 1e-15
            assert abs(m - pred) < 5 * se + 1e-14, (name, th, m, pred)
            risk_rows.append({"theta": th, "est": name, "mc": r(m), "pred": r(pred)})
    rad = 0.1
    cstar = rad ** 2 / (rad ** 2 + s2n)
    sup_lin = rad ** 2 * s2n / (rad ** 2 + s2n)
    sups = {"Y": s2n, "half": 0.25 * s2n + 0.25 * rad ** 2, "zero": rad ** 2, "cstar": sup_lin}
    # the worst case of c*Y over [-r, r] is attained at |theta| = r: risk c^2 s2n + (1-c)^2 r^2
    assert abs(cstar ** 2 * s2n + (1 - cstar) ** 2 * rad ** 2 - sup_lin) < 100 * EPS
    say(f"[1] 1-D GSM, sigma^2/n = {s2n}: risks match c^2 s2n + (1-c)^2 theta^2 within 5 se; on [-{rad}, {rad}] "
        f"sup risks Y {sups['Y']:.4f}, Y/2 {sups['half']:.4f}, 0 {sups['zero']:.4f}, c*Y (c* = {cstar:.2f}) {sup_lin:.4f}")
    out["risk"] = {"s2n": s2n, "n": n, "rad": rad, "cstar": cstar, "sups": sups, "rows": risk_rows}

    # ---------------------------------------------------------------- 2. Markov (5.5): expectation from probability
    d2, n2 = 10, 25
    phi2 = d2 / n2
    W = rng.chisquare(d2, 200_000) / d2                  # |Y - theta|^2 / phi for the LS estimator
    mW, seW = float(W.mean()), float(W.std() / math.sqrt(len(W)))
    assert abs(mW - 1) < 5 * seW
    As = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    tails = [float(chi2.sf(A * d2, d2)) for A in As]
    for A, tl in zip(As, tails):
        emp = float(np.mean(W > A))
        assert abs(emp - tl) < 5 * se_p(tl, len(W)) + 1e-12
        assert A * tl <= 1.0                             # Markov: E W >= A P(W > A)
    Ag = np.linspace(0.01, 3, 300)
    prod = Ag * chi2.sf(Ag * d2, d2)
    Abest = float(Ag[np.argmax(prod)])
    edges = np.linspace(0, 3, 31)
    cnt, _ = np.histogram(W, bins=edges)
    say(f"[2] chi2_{d2}/{d2}: MC mean {mW:.4f} +- {seW:.4f}; P(W > 1/2) = {tails[1]:.4f}, so E >= {0.5 * tails[1]:.4f}; "
        f"best A = {Abest:.2f} gives A P(W > A) = {prod.max():.4f}")
    out["markov"] = {"d": d2, "n": n2, "phi": phi2, "mean": mW, "se": seW, "A": As, "tail": tails,
                     "Abest": Abest, "best": float(prod.max()), "edges": edges.tolist(),
                     "dens": (cnt / len(W) / np.diff(edges)).round(4).tolist()}

    # ---------------------------------------------------------------- 3. reduction to testing (Section 5.2)
    rphi = 1.2                                          # sqrt(phi); hypotheses 2 sqrt(phi) apart, noise sd 1
    sp = 2 * rphi
    H = np.array([[0.0, 0.0]] + [[sp * math.cos(a), sp * math.sin(a)] for a in np.arange(6) * math.pi / 3])
    reps3 = 40_000
    rows3 = []
    for j in range(len(H)):
        Y = H[j] + rng.standard_normal((reps3, 2))
        dist = ((Y[:, None, :] - H[None, :, :]) ** 2).sum(-1)
        psi = dist.argmin(1)
        far = dist[:, j] >= rphi ** 2
        wrong = psi != j
        assert not np.any(wrong & ~far)                  # {psi != j} is inside {|theta_hat - theta_j|^2 >= phi}
        rows3.append({"j": j, "wrong": float(wrong.mean()), "far": float(far.mean())})
    pfar = float(math.exp(-rphi ** 2 / 2))               # P(chi2_2 >= phi) with unit noise
    for rw in rows3:
        assert abs(rw["far"] - pfar) < 5 * se_p(pfar, reps3)
    Y0 = H[0] + np.random.default_rng(SEED + 3).standard_normal((300, 2))
    d0 = ((Y0[:, None, :] - H[None, :, :]) ** 2).sum(-1)
    psi0 = d0.argmin(1)
    ex = int(np.argmax(psi0 != 0))
    say(f"[3] 7 hypotheses 2 sqrt(phi) = {sp} apart, sqrt(phi) = {rphi}: P(psi != j) "
        f"{min(x['wrong'] for x in rows3):.4f}..{max(x['wrong'] for x in rows3):.4f} <= P(|Y - theta_j|^2 >= phi) = {pfar:.4f}; "
        f"inclusion holds in every one of {7 * reps3} draws")
    out["reduce"] = {"rphi": rphi, "H": H.round(4).tolist(), "rows": rows3, "pfar": pfar,
                     "pts": Y0.round(3).tolist(), "psi": psi0.tolist(), "ex": ex,
                     "exk": int(psi0[ex]), "exd": [float(math.sqrt(d0[ex, 0])), float(math.sqrt(d0[ex, psi0[ex]]))]}

    # ---------------------------------------------------------------- 4. Neyman-Pearson (Lemma 5.3)
    mu = 1.5
    err_lr = float(2 * norm.cdf(-mu / 2))
    tv = 1 - err_lr
    reps4 = 400_000
    z0 = rng.standard_normal(reps4)
    z1 = mu + rng.standard_normal(reps4)
    errs = {}
    for t in (mu / 2, 1.4, 0.2):
        pred = float(norm.sf(t) + norm.cdf(t - mu))
        mc = float(np.mean(z0 >= t) + np.mean(z1 < t))
        assert abs(mc - pred) < 5 * math.sqrt(2 * 0.25 / reps4)
        assert pred >= err_lr - 1e-15
        errs[f"{t:.2f}"] = {"t": t, "pred": pred, "mc": mc}
    # integral of min(p0, p1) by quadrature equals 2 Phi(-mu/2)
    q, qe = integrate.quad(lambda x: min(norm.pdf(x), norm.pdf(x - mu)), -12, 12, points=[mu / 2], epsabs=1e-13)
    assert abs(q - err_lr) < 1e-10
    say(f"[4] N(0,1) vs N({mu},1): likelihood ratio test errors {err_lr:.4f} = integral of min {q:.4f}; "
        f"threshold 1.4 gives {errs['1.40']['pred']:.4f}, threshold 0.2 gives {errs['0.20']['pred']:.4f}; TV = {tv:.4f}")
    out["np"] = {"mu": mu, "errLR": err_lr, "tv": tv, "tests": errs}

    # ---------------------------------------------------------------- 5. Definition-Proposition 5.4 on 8 points
    r5 = np.random.default_rng(SEED + 5)
    p0 = r5.dirichlet(np.full(8, 1.5))
    p1 = r5.dirichlet(np.full(8, 1.5))
    vals = []
    for mask in range(256):
        S = np.array([(mask >> i) & 1 for i in range(8)], bool)
        vals.append(float(p0[S].sum() - p1[S].sum()))
    vals = np.array(vals)
    e1 = float(np.abs(vals).max())                       # (i) = (ii)
    e3 = float(0.5 * np.abs(p0 - p1).sum())              # (iii)
    e4 = float(1 - np.minimum(p0, p1).sum())             # (iv)
    e5 = float(1 - min(p0[np.array([(m >> i) & 1 for i in range(8)], bool)].sum()
                       + 1 - p1[np.array([(m >> i) & 1 for i in range(8)], bool)].sum() for m in range(256)))  # (v)
    tol5 = 64 * EPS
    assert max(abs(e1 - e3), abs(e3 - e4), abs(e4 - e5)) < tol5, (e1, e3, e4, e5)
    best = int(np.argmax(np.abs(vals)))
    say(f"[5] two laws on 8 points: (i) max over 256 sets {e1:.6f}, (iii) {e3:.6f}, (iv) {e4:.6f}, (v) {e5:.6f}; "
        f"spread {max(e1, e3, e4, e5) - min(e1, e3, e4, e5):.1e}")
    out["tv"] = {"p0": p0.round(5).tolist(), "p1": p1.round(5).tolist(), "vals": vals.round(5).tolist(),
                 "tv": e3, "e": [e1, e3, e4, e5], "best": best}

    # ---------------------------------------------------------------- 6. KL: Example 5.7, Prop. 5.6, Pinsker (Lemma 5.8)
    gaps = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    reps6 = 200_000
    klrows = []
    for g in gaps:
        y = rng.standard_normal(reps6)                   # Y ~ N(0, 1) = P_theta with theta = 0, theta' = g
        llr = ((y - g) ** 2 - y ** 2) / 2                # log dP_theta / dP_theta'
        m, se = float(llr.mean()), float(llr.std() / math.sqrt(reps6))
        assert abs(m - g * g / 2) < 5 * se
        klrows.append({"g": g, "mc": m, "se": se, "exact": g * g / 2, "tv": float(2 * norm.cdf(g / 2) - 1)})
    # d = 5, sigma = 0.7: Example 5.7 as a sum over coordinates (Prop. 5.6, product rule)
    sd5 = 0.7
    th, thp = np.array([0.3, -0.2, 0.5, 0.0, 0.1]), np.array([0.0, 0.4, 0.1, -0.3, 0.2])
    Y5 = th + sd5 * rng.standard_normal((reps6, 5))
    llr5 = (((Y5 - thp) ** 2).sum(1) - ((Y5 - th) ** 2).sum(1)) / (2 * sd5 ** 2)
    kl5 = float(((th - thp) ** 2).sum() / (2 * sd5 ** 2))
    m5, se5 = float(llr5.mean()), float(llr5.std() / math.sqrt(reps6))
    assert abs(m5 - kl5) < 5 * se5
    gg = np.linspace(0, 6, 601)
    tvg, klg = 2 * norm.cdf(gg / 2) - 1, gg ** 2 / 2
    assert np.all(tvg <= np.sqrt(klg / 2) + 1e-15) and np.all(tvg <= np.sqrt(klg) + 1e-15)
    say(f"[6] Gaussian KL: MC log-likelihood ratio matches g^2/2 at g = {gaps} within 5 se; d = 5, sigma = {sd5}: "
        f"MC {m5:.4f} +- {se5:.4f} vs |theta - theta'|^2/(2 sigma^2) = {kl5:.4f}; TV <= sqrt(KL/2) <= sqrt(KL) on 601 gaps")
    # Bernoulli (Problem 5.1 b): KL(Ber a, Ber b) >= 2 (a - b)^2 on a grid of both arguments
    a = np.linspace(0.005, 0.995, 199)
    A_, B_ = np.meshgrid(a, a, indexing="ij")
    K = kl_ber(A_, B_)
    off = np.abs(A_ - B_) > 1e-9
    ratio = K[off] / (A_[off] - B_[off]) ** 2
    assert np.all(K >= 2 * (A_ - B_) ** 2 - 1e-13)
    t03 = 0.3
    bq = np.linspace(0.01, 0.99, 99)
    out["kl"] = {"rows": klrows, "d5": {"sd": sd5, "th": th.tolist(), "thp": thp.tolist(), "mc": m5, "se": se5, "exact": kl5},
                 "ber": {"a": t03, "b": bq.round(3).tolist(), "fwd": kl_ber(t03, bq).round(5).tolist(),
                         "rev": kl_ber(bq, t03).round(5).tolist()},
                 "berMinRatio": float(ratio.min())}
    say(f"[6b] Bernoulli: min over the grid of KL(Ber a, Ber b)/(a - b)^2 = {ratio.min():.4f} (>= 2); "
        f"KL(Ber 0.3, Ber 0.7) = {kl_ber(0.3, 0.7):.4f}, KL(Ber 0.3, Ber 0.05) = {kl_ber(0.3, 0.05):.4f}, "
        f"KL(Ber 0.05, Ber 0.3) = {kl_ber(0.05, 0.3):.4f}")
    out["kl"]["berEx"] = {"a3b7": float(kl_ber(0.3, 0.7)), "a3b05": float(kl_ber(0.3, 0.05)), "a05b3": float(kl_ber(0.05, 0.3))}

    # ---------------------------------------------------------------- 7. Theorem 5.9 (two hypotheses) and its slip
    alphas = np.round(np.arange(0.025, 0.5, 0.025), 3)
    rows7 = []
    reps7 = 200_000
    for al in alphas:
        best_test = float(norm.cdf(-math.sqrt(2) * al))   # max error of the midpoint test, distance sqrt(8) alpha in sd units
        lecam = 0.5 - al
        assert best_test >= lecam                          # no test beats Le Cam's bound
        pY = float(2 * norm.cdf(-math.sqrt(2) * al))       # P(|Y - theta|^2 >= 2 alpha^2 sigma^2 / n) for theta_hat = Y
        pY_printed = float(2 * norm.cdf(-math.sqrt(2 * al)))  # same at the printed threshold 2 alpha sigma^2 / n
        mid_printed = 0.0                                  # midpoint estimator: |theta_hat - theta|^2 = 2 alpha^2 sigma^2/n < 2 alpha sigma^2/n
        rows7.append({"alpha": float(al), "best": best_test, "lecam": lecam, "pY": pY, "pYprinted": pY_printed,
                      "midPrinted": mid_printed})
    # Monte Carlo at alpha = 0.2, sigma = 1, n = 50
    al, s, nn = 0.2, 1.0, 50
    dl = math.sqrt(8 * al ** 2 * s ** 2 / nn)
    Z = rng.standard_normal(reps7) * s / math.sqrt(nn)
    errY_c = float(np.mean(Z ** 2 >= 2 * al ** 2 * s ** 2 / nn))
    errY_p = float(np.mean(Z ** 2 >= 2 * al * s ** 2 / nn))
    mid = np.full(reps7, dl / 2)                          # theta_hat = midpoint, error dl/2 at either hypothesis
    errM_c = float(np.mean(mid ** 2 >= 2 * al ** 2 * s ** 2 / nn * (1 - 1e-12)))
    errM_p = float(np.mean(mid ** 2 >= 2 * al * s ** 2 / nn))
    assert abs(errY_c - 2 * norm.cdf(-math.sqrt(2) * al)) < 5 * se_p(0.78, reps7)
    assert errM_p == 0.0 and errM_c == 1.0 and errM_p < 0.5 - al
    say(f"[7] Le Cam at alpha = {al}: P(|Y - theta|^2 >= 2 alpha^2 sigma^2/n) = {errY_c:.4f} >= 1/2 - alpha = {0.5 - al}; "
        f"midpoint estimator: probability {errM_p} at the printed threshold 2 alpha sigma^2/n (< {0.5 - al}), so the printed "
        f"statement fails; at 2 alpha^2 sigma^2/n it is {errM_c}")
    out["lecam"] = {"rows": rows7, "mc": {"alpha": al, "n": nn, "Yc": errY_c, "Yp": errY_p, "Mc": errM_c, "Mp": errM_p}}

    # ---------------------------------------------------------------- 8. Fano (Theorem 5.10) and Theorem 5.11
    def p_err(M, dl):
        """Error of the argmax test for M orthogonal hypotheses theta_j = dl e_j, unit noise (exact by quadrature)."""
        f = lambda z: math.exp(norm.logpdf(z - dl) + (M - 1) * norm.logcdf(z))
        v, _ = integrate.quad(f, dl - 14, dl + 14, limit=400, epsabs=1e-12)
        return 1 - v

    Ms = [3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
    dfix = 2.0
    rows8 = []
    for M in Ms:
        pe = p_err(M, dfix)
        avgkl = (1 - 1 / M) * dfix ** 2                 # KL(P_j, P_k) = |theta_j - theta_k|^2 / 2 = dl^2 for j != k
        fano = 1 - (avgkl + math.log(2)) / math.log(M - 1)
        assert pe >= fano - 1e-9
        al = 0.1
        dl = math.sqrt(al * math.log(M))                 # (ii): |theta_j - theta_k|^2 = 2 dl^2 = 2 alpha log M
        pe2 = p_err(M, dl)
        fano2 = 1 - ((1 - 1 / M) * dl ** 2 + math.log(2)) / math.log(M - 1)
        assert pe2 >= fano2 - 1e-9
        if M >= 5:
            assert fano2 >= 0.5 - 2 * al - 1e-12
        rows8.append({"M": M, "pe": pe, "fano": fano, "pe2": pe2, "fano2": fano2, "dl2": dl})
    # Monte Carlo check of the quadrature at a few M
    mcs = []
    for M in (5, 50, 1000):
        reps8 = 20_000
        Yf = rng.standard_normal((reps8, M))
        Yf[:, 0] += dfix
        mc = float(np.mean(Yf.argmax(1) != 0))
        ex = next(x["pe"] for x in rows8 if x["M"] == M)
        assert abs(mc - ex) < 5 * se_p(ex, reps8)
        mcs.append({"M": M, "mc": mc, "exact": ex})
    # the M >= 5 step: (alpha log M + log 2) / log(M - 1) <= 2 alpha + 1/2
    ok5 = all((a_ * math.log(M) + math.log(2)) / math.log(M - 1) <= 2 * a_ + 0.5 + 1e-12
              for M in range(5, 3000) for a_ in np.linspace(0.001, 0.249, 50))
    fail4 = (0.01 * math.log(4) + math.log(2)) / math.log(3)
    assert ok5 and fail4 > 2 * 0.01 + 0.5
    say(f"[8] M orthogonal hypotheses, dl = {dfix}: argmax-test error {rows8[0]['pe']:.4f} (M=3) .. {rows8[-1]['pe']:.4f} "
        f"(M=1e4) always above Fano's bound ({rows8[-1]['fano']:.4f} at 1e4); MC agrees at M = 5, 50, 1000; "
        f"alpha = 0.1 regime: error >= {min(x['pe2'] for x in rows8 if x['M'] >= 5):.4f}, Fano >= 0.3; "
        f"M = 4 breaks the step: {fail4:.3f} > 0.52")
    out["fano"] = {"dfix": dfix, "alpha": 0.1, "rows": rows8, "mc": mcs, "fail4": fail4}

    # ---------------------------------------------------------------- 9. Varshamov-Gilbert (Lemma 5.12), gamma = 1/4
    gam = 0.25
    ds = [16, 32, 48, 64, 80, 96, 112, 128, 144]
    rows9 = []
    for dd in ds:
        M = math.floor(math.exp(gam ** 2 * dd))
        need = (0.5 - gam) * dd                           # rho >= d/4
        S = 2000 if dd <= 96 else (300 if dd <= 112 else (100 if dd <= 128 else 30))
        rs = np.random.default_rng(SEED + 900 + dd)
        mins = np.empty(S)
        for k in range(S):
            Wb = rs.integers(0, 2, (M, dd)).astype(np.float32) * 2 - 1
            G = Wb @ Wb.T
            np.fill_diagonal(G, -dd)
            mins[k] = (dd - G.max()) / 2
        fail = float(np.mean(mins < need))
        single = float(binom.cdf(math.ceil(need) - 1, dd, 0.5))   # P(rho < d/4) for one pair, exact
        ub = M * (M - 1) / 2 * single
        hoef = M * (M - 1) / 2 * math.exp(-2 * gam ** 2 * dd)
        assert ub <= hoef + 1e-15 and hoef < 0.5 + 1e-12
        assert fail <= min(1.0, ub) + 5 * se_p(max(ub, 1 / S), S) + 1e-12, (dd, fail, ub)
        rows9.append({"d": dd, "M": M, "seeds": S, "fail": fail, "ub": ub, "hoef": hoef, "single": single,
                      "minMean": float(mins.mean() / dd), "minMin": float(mins.min() / dd)})
    # the picture: d = 64, M = 54, one seed
    dd = 64
    M = math.floor(math.exp(gam ** 2 * dd))
    Wp = np.random.default_rng(SEED + 9).integers(0, 2, (M, dd))
    Dm = (Wp[:, None, :] != Wp[None, :, :]).sum(-1)
    iu = np.triu_indices(M, 1)
    pd = Dm[iu]
    hist = np.bincount(pd, minlength=dd + 1)
    assert pd.min() >= dd / 4
    # (ii) floor(e^{g^2 d}) >= e^{g^2 d / 2} fails when 0 < g^2 d < log 2
    g2d = 0.5
    assert math.floor(math.exp(g2d)) < math.exp(g2d / 2)
    # the limit of min rho / d: about e^{2 gamma^2 d}/2 pairs, each below delta d with chance e^{-d D(delta || 1/2)} up to
    # a power of d, so the limit solves log 2 + delta log delta + (1 - delta) log(1 - delta) = 2 gamma^2 (first and second moments)
    limit9 = float(optimize.brentq(lambda t: math.log(2) + t * math.log(t) + (1 - t) * math.log(1 - t) - 2 * gam ** 2, 1e-6, 0.4999))
    assert all(u["minMean"] > w["minMean"] > limit9 for u, w in zip(rows9, rows9[1:]))
    say(f"[9a] limit of min rho/d as d grows, gamma = 1/4: {limit9:.4f}; mean over seeds {rows9[0]['minMean']:.4f} at d = {ds[0]} "
        f"down to {rows9[-1]['minMean']:.4f} at d = {ds[-1]}; exact-tail union bounds " + ", ".join(f"{x['ub']:.4f}" for x in rows9))
    say(f"[9] VG with gamma = 1/4: " + "; ".join(f"d={x['d']} M={x['M']} fail {x['fail']:.4f} (bound {x['ub']:.2e}, "
        f"Hoeffding {x['hoef']:.3f}) min rho/d {x['minMin']:.3f}" for x in rows9))
    say(f"[9b] picture d = 64, M = {M}: {len(pd)} pairs, min distance {pd.min()} >= 16, mean {pd.mean():.2f}; "
        f"(ii) fails at gamma^2 d = 0.5: floor(e^0.5) = 1 < e^0.25 = {math.exp(0.25):.3f}")
    out["vg"] = {"gamma": gam, "limit": limit9, "rows": rows9, "pic": {"d": dd, "M": M, "rows": ["".join(map(str, w)) for w in Wp],
                                                       "hist": hist.tolist(), "min": int(pd.min()), "mean": float(pd.mean()),
                                                       "pairs": int(len(pd))}}

    # ---------------------------------------------------------------- 10. the rate sigma^2 d / n: upper and lower (Cor. 5.13)
    s10, n10 = 1.0, 100
    rows10 = []
    for dd in (2, 4, 8, 16, 32, 64, 128, 256):
        reps10 = 20_000
        E = rng.standard_normal((reps10, dd)) * s10 / math.sqrt(n10)
        L = (E ** 2).sum(1)
        m, se = float(L.mean()), float(L.std() / math.sqrt(reps10))
        assert abs(m - s10 ** 2 * dd / n10) < 5 * se
        rows10.append({"d": dd, "mc": m, "se": se, "rate": s10 ** 2 * dd / n10})
    lb_fano = s10 ** 2 / (8192 * n10)                    # per unit d: max over alpha of alpha/256 (1/2 - 2 alpha) at alpha = 1/8
    lb_lecam = s10 ** 2 / (27 * n10)                     # max over alpha of 2 alpha^2 (1/2 - alpha) = 1/27 at alpha = 1/3
    al_grid = np.linspace(0.001, 0.249, 2000)
    assert abs((al_grid / 256 * (0.5 - 2 * al_grid)).max() - 1 / 8192) < 1e-9
    al_grid2 = np.linspace(0.001, 0.499, 2000)
    assert abs((2 * al_grid2 ** 2 * (0.5 - al_grid2)).max() - 1 / 27) < 1e-6
    dmin = next(dd for dd in range(1, 100) if math.floor(math.exp(dd / 16)) >= 5)
    assert lb_fano * 303 < lb_lecam < lb_fano * 304      # with these constants Fano passes Le Cam only at d = 8192/27 = 303.4
    # positive-part James-Stein at d = 64: below sigma^2 d / n at the six theta tried, close to it at the farthest
    dj = 64
    jrows = []
    for tt in (0.0, 0.25, 1.0, 4.0, 16.0, 64.0):
        reps10 = 20_000
        thv = np.zeros(dj)
        thv[0] = math.sqrt(tt * s10 ** 2 * dj / n10)
        Y = thv + rng.standard_normal((reps10, dj)) * s10 / math.sqrt(n10)
        sh = np.maximum(0, 1 - (dj - 2) * s10 ** 2 / n10 / (Y ** 2).sum(1))
        L = ((sh[:, None] * Y - thv) ** 2).sum(1)
        jrows.append({"t": tt, "mc": float(L.mean()), "se": float(L.std() / math.sqrt(reps10))})
    assert jrows[0]["mc"] < 0.1 * s10 ** 2 * dj / n10 and jrows[-1]["mc"] < s10 ** 2 * dj / n10
    say(f"[10] n = {n10}: E|Y - theta|^2 = sigma^2 d/n within 5 se for d = 2..256; Fano+VG gives E >= sigma^2 d/(8192 n) "
        f"for d >= {dmin}, Le Cam gives sigma^2/(27 n) for every d; James-Stein at d = 64: risk/(sigma^2 d/n) = "
        + ", ".join(f"{x['mc'] / (dj / n10):.3f}" for x in jrows))
    out["rate"] = {"n": n10, "rows": rows10, "lbFano": lb_fano, "lbLecam": lb_lecam, "dmin": dmin,
                   "js": {"d": dj, "rows": jrows}}

    # ---------------------------------------------------------------- 11. sparse VG (Lemma 5.14) and Cor. 5.15
    d11, k11 = 200, 16
    L11 = math.log(1 + d11 / (2 * k11))
    M11 = math.ceil(math.exp(k11 / 8 * L11))
    r11 = np.random.default_rng(SEED + 11)
    sup = [np.sort(r11.choice(d11, k11, replace=False)) for _ in range(M11)]
    Om = np.zeros((M11, d11), int)
    for i, s_ in enumerate(sup):
        Om[i, s_] = 1
    ov = Om @ Om.T
    iu = np.triu_indices(M11, 1)
    rho = 2 * (k11 - ov[iu])
    assert rho.min() >= k11 / 2
    p_exact = float(hypergeom.sf(math.floor(3 * k11 / 4), d11, k11, k11))     # P(rho < k/2) = P(overlap > 3k/4)
    p_book_event = float(hypergeom.sf(k11 // 2, d11, k11, k11))              # P(sum Z > k/2), the event the proof bounds
    chern = 2 ** k11 * (1 + d11 / (2 * k11)) ** (-k11 / 2)
    assert p_exact <= p_book_event <= chern
    # the "for d >= 8k" step: k log 2 <= (k/4) log(1 + d/2k) needs d/k >= 30
    cross = 2 * (16 - 1)
    assert abs(0.25 * math.log(1 + cross / 2) - math.log(2)) < 1e-12
    gap8 = 0.25 * math.log(1 + 8 / 2) - math.log(2)
    # The proof uses rho >= k - sum Z. In fact rho = 2 (k - sum Z), so rho < k/2 means sum Z > 3k/4, and the same MGF bound
    # at s = log(1 + d/2k) gives 2^k (1 + d/2k)^{-3k/4} for one pair. With the pair count M(M-1)/2 and M = ceil(exp((k/8) L))
    # this is below 1 for every d >= 8k: Lemma 5.14 is right as stated. The notes' event needs d >= 30k with that pair count.
    gap8s = 0.5 * math.log(1 + 8 / 2) - math.log(2)
    fails_sharp, fails_notes = [], []
    for k_ in range(1, 301):
        for q_ in list(np.arange(8, 40, 0.5)) + [50, 100, 1000, 1e5]:
            d_ = math.ceil(q_ * k_)
            L_ = math.log(1 + d_ / (2 * k_))
            lm = k_ / 8 * L_
            if lm < 30:
                M_ = math.ceil(math.exp(lm))
                lpairs = math.log(M_ * (M_ - 1) / 2) if M_ > 1 else -math.inf
            else:
                lpairs = 2 * lm - math.log(2) + 1e-9
            if lpairs + k_ * math.log(2) - 0.75 * k_ * L_ >= 0:
                fails_sharp.append((k_, d_))
            if lpairs + k_ * math.log(2) - 0.5 * k_ * L_ >= 0:
                fails_notes.append(d_ / k_)
    assert not fails_sharp and max(fails_notes) < 30
    p34, chern34 = p_exact, 2 ** k11 * (1 + d11 / (2 * k11)) ** (-0.75 * k11)
    assert p34 <= chern34
    pairs11 = M11 * (M11 - 1) // 2
    say(f"[11a] Lemma 5.14 with rho = 2(k - sum Z): union over pairs below 1 for all k = 1..300, d/k = 8..1e5; with the notes' event "
        f"rho >= k - sum Z it fails for d/k up to {max(fails_notes):.1f}. At d = {d11}, k = {k11}: {pairs11} pairs x {chern:.2e} = "
        f"{pairs11 * chern:.2f}, M x {chern:.2e} = {M11 * chern:.2f}, sharper {pairs11} x {chern34:.2e} = {pairs11 * chern34:.4f}")
    # constants in the bound: alpha sigma^2 k log(1 + d/2k)/(64 n) from beta^2 = alpha/8 (the notes print alpha^2)
    n11 = 100
    phi_lb = lambda al: al * k11 * L11 / (64 * n11)
    rate11 = k11 * math.log(math.e * d11 / k11) / n11
    # risk of the k-sparse least squares (keep the k largest |Y_i|) over a family of k-sparse theta
    fam = []
    for c in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
        reps11 = 20_000
        lev = c * math.sqrt(2 * math.log(d11 / k11) / n11)
        thv = np.zeros(d11)
        thv[:k11] = lev
        Y = thv + rng.standard_normal((reps11, d11)) / math.sqrt(n11)
        idx = np.argpartition(-np.abs(Y), k11 - 1, axis=1)[:, :k11]
        est = np.zeros_like(Y)
        np.put_along_axis(est, idx, np.take_along_axis(Y, idx, 1), 1)
        L = ((est - thv) ** 2).sum(1)
        fam.append({"c": c, "level": lev, "mc": float(L.mean()), "se": float(L.std() / math.sqrt(reps11))})
    worst = max(x["mc"] for x in fam)
    assert worst <= 10 * rate11
    say(f"[11] sparse VG d = {d11}, k = {k11}: M = {M11}, min rho {rho.min()} >= k/2 = {k11 // 2}; one pair P(rho < k/2) = "
        f"{p_exact:.2e} <= P(sum Z > k/2) = {p_book_event:.2e} <= Chernoff {chern:.2e}; d >= 8k step needs d/k >= {cross} "
        f"(at d = 8k: {gap8:.3f} < 0); top-k LS worst risk {worst:.4f} vs sigma^2 k log(ed/k)/n = {rate11:.4f}")
    out["sparse"] = {"d": d11, "k": k11, "M": M11, "L": L11, "sup": [s_.tolist() for s_ in sup], "rhoMin": int(rho.min()),
                     "rhoHist": np.bincount(rho, minlength=2 * k11 + 1).tolist(), "pExact": p_exact,
                     "pEvent": p_book_event, "chern": chern, "chern34": chern34, "cross": cross, "gap8": gap8, "gap8s": gap8s, "n": n11,
                     "lb": phi_lb(1 / 8) * (0.5 - 2 / 8), "rate": rate11, "fam": fam, "worst": worst}

    # ---------------------------------------------------------------- 12. l1 balls (Cor. 5.16, Remark 5.17)
    d12, n12 = 500, 100
    sq = math.sqrt(math.log(d12) / n12)
    Rs = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0]
    ks = [1, 2, 4, 8, 16, 32, 64, 128, 256, 500]
    rows12 = []
    r12 = np.random.default_rng(SEED + 12)
    for R in Rs:
        best = (0, None)
        for k in ks:
            thv = np.zeros(d12)
            thv[:k] = R / k
            reps12 = 1000
            Y = thv + r12.standard_normal((reps12, d12)) / math.sqrt(n12)
            P = proj_l1(Y, R)
            assert np.all(np.abs(P).sum(1) <= R * (1 + 1e-9))
            L = ((P - thv) ** 2).sum(1)
            if L.mean() > best[0]:
                best = (float(L.mean()), k, float(L.std() / math.sqrt(reps12)))
        rate = min(R ** 2, R * sq)
        rows12.append({"R": R, "sup": best[0], "k": best[1], "se": best[2], "rate": rate, "zero": R ** 2,
                       "ratio": best[0] / rate})
    ratios = [x["ratio"] for x in rows12]
    assert max(ratios) / min(ratios) < 20
    # the rate formula exceeds sigma^2 d / n, the risk of Y, beyond this R, so it cannot be the minimax rate there
    Rcap = d12 / n12 / sq
    assert max(Rs) < Rcap
    say(f"[12a] R sigma sqrt(log d/n) passes sigma^2 d/n = {d12 / n12} at R = {Rcap:.2f}")
    # projection check on one vector against a direct bisection on the threshold
    y = r12.standard_normal(d12)
    p = proj_l1(y[None, :], 3.0)[0]
    lo, hi = 0.0, np.abs(y).max()
    for _ in range(200):
        mid = (lo + hi) / 2
        if np.maximum(np.abs(y) - mid, 0).sum() > 3.0:
            lo = mid
        else:
            hi = mid
    p2 = np.sign(y) * np.maximum(np.abs(y) - hi, 0)
    assert np.abs(p - p2).max() < 1e-9
    say(f"[12] l1 ball, d = {d12}, n = {n12}: sigma sqrt(log d/n) = {sq:.4f}; worst-case risk of the l1 projection over "
        f"{len(ks)} spread vectors / min(R^2, R sigma sqrt(log d/n)) in [{min(ratios):.3f}, {max(ratios):.3f}] for R = {Rs[0]}..{Rs[-1]}")
    out["l1"] = {"d": d12, "n": n12, "sq": sq, "rows": rows12}

    # ---------------------------------------------------------------- 13. packing the unit disk (Problem 5.3)
    rows13 = []
    pic13 = None
    for eps in (0.4, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05):
        h = eps / 8
        g = np.arange(-1, 1 + h / 2, h)
        X, Yg = np.meshgrid(g, g)
        pts = np.c_[X.ravel(), Yg.ravel()]
        pts = pts[(pts ** 2).sum(1) <= 1 + 1e-12]
        pts = pts[np.random.default_rng(SEED + 13).permutation(len(pts))]
        cell = 2 * eps
        buckets = {}
        acc = []
        for x, y_ in pts:
            ci, cj = int(math.floor(x / cell)), int(math.floor(y_ / cell))
            ok = True
            for di in (-1, 0, 1):
                for dj_ in (-1, 0, 1):
                    for (u, v) in buckets.get((ci + di, cj + dj_), ()):
                        if (u - x) ** 2 + (v - y_) ** 2 < cell ** 2:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if ok:
                acc.append((x, y_))
                buckets.setdefault((ci, cj), []).append((x, y_))
        N = len(acc)
        A = np.array(acc)
        dm = np.sqrt(((A[:, None] - A[None]) ** 2).sum(-1)) + np.eye(N) * 9
        assert dm.min() >= 2 * eps - 1e-12
        upper = ((1 + eps) / eps) ** 2
        lower = 1 / (2 * eps + h) ** 2                    # 2 eps balls cover the grid; the grid is h-dense
        assert lower <= N <= upper, (eps, N, lower, upper)
        rows13.append({"eps": eps, "N": N, "upper": upper, "lower": lower, "lowerExact": 1 / (2 * eps) ** 2})
        if eps == 0.15:
            pic13 = A.round(4).tolist()
    sl = np.polyfit(np.log([x["eps"] for x in rows13[2:]]), np.log([x["N"] for x in rows13[2:]]), 1)[0]
    say(f"[13] greedy packings of the unit disk: " + ", ".join(f"eps={x['eps']}: N={x['N']} in [{x['lower']:.1f}, {x['upper']:.1f}]"
                                                          for x in rows13) + f"; log-log slope {sl:.3f} (d = 2)")
    out["pack"] = {"rows": rows13, "pic": pic13, "picEps": 0.15, "slope": float(sl)}

    # ---------------------------------------------------------------- 14. Sobolev ellipsoid (Problem 5.5), beta = 2
    beta, Q, s14, al14 = 2, 1.0, 1.0, 1 / 8
    C2 = al14 * s14 ** 2 / 16
    aj = lambda j: float(j ** beta if j % 2 == 0 else (j - 1) ** beta)
    rows14 = []
    for e in range(3, 10):
        n_ = 10 ** e
        N, acc_ = 0, 0.0
        while acc_ + aj(N + 1) ** 2 * C2 / n_ <= Q:
            N += 1
            acc_ += aj(N) ** 2 * C2 / n_
        M_ok = math.floor(math.exp(N / 16)) >= 5
        phi = C2 * N / (16 * n_)
        lb = phi * (0.5 - 2 * al14) if M_ok else None
        ub = min(Q / aj(m + 1) ** 2 + s14 ** 2 * m / n_ for m in range(1, 5000))
        rows14.append({"n": n_, "N": N, "sob": acc_, "Mok": M_ok, "phi": phi, "lb": lb, "ub": ub,
                       "rate": n_ ** (-2 * beta / (2 * beta + 1))})
    big = [x for x in rows14 if x["n"] >= 10 ** 5]
    s_lb = np.polyfit(np.log([x["n"] for x in big]), np.log([x["phi"] for x in big]), 1)[0]
    s_ub = np.polyfit(np.log([x["n"] for x in big]), np.log([x["ub"] for x in big]), 1)[0]
    assert abs(s_ub + 0.8) < 0.05 and abs(s_lb + 0.8) < 0.08
    assert all(x["lb"] is None or x["lb"] <= x["ub"] for x in rows14)
    # picture: three hint functions for n = 10^6
    pic = next(x for x in rows14 if x["n"] == 10 ** 6)
    Np = pic["N"]
    om = np.random.default_rng(SEED + 14).integers(0, 2, (3, Np))
    xs = np.linspace(0, 1, 401)

    def trig(i, x):
        if i == 1:
            return np.ones_like(x)
        k = i // 2
        return math.sqrt(2) * (np.cos(2 * math.pi * k * x) if i % 2 == 0 else np.sin(2 * math.pi * k * x))
    Bm = np.array([trig(i, xs) for i in range(1, Np + 1)])
    fs = (math.sqrt(C2) / math.sqrt(10 ** 6)) * om @ Bm
    dist2 = [[float(np.trapezoid((fs[a_] - fs[b_]) ** 2, xs)) for b_ in range(3)] for a_ in range(3)]
    for a_ in range(3):
        for b_ in range(3):
            pred = C2 / 10 ** 6 * int((om[a_] != om[b_]).sum())
            assert abs(dist2[a_][b_] - pred) < 1e-6 * C2 / 10 ** 6 * Np + 1e-18
    say(f"[14] Sobolev beta = 2, Q = 1, C^2 = {C2}: N(n) = " + ", ".join(f"{x['N']}" for x in rows14)
        + f" for n = 1e3..1e9; packing usable (M >= 5) from n = {next(x['n'] for x in rows14 if x['Mok']):.0e}; "
        f"slopes: lower {s_lb:.3f}, upper {s_ub:.3f} (rate -0.8)")
    out["sob"] = {"beta": beta, "Q": Q, "C2": C2, "alpha": al14, "rows": rows14, "slopeLb": float(s_lb), "slopeUb": float(s_ub),
                  "pic": {"n": 10 ** 6, "N": Np, "om": om.tolist(), "f": (fs * 1e3).round(5).tolist(),
                          "rho": [[int((om[a_] != om[b_]).sum()) for b_ in range(3)] for a_ in range(3)]}}

    # ---------------------------------------------------------------- 15. Problem 5.2 (max error >= e^{-KL}/4)
    gg = np.linspace(0.01, 8, 800)
    best = norm.cdf(-gg / 2)                              # minimax test between N(0,1) and N(g,1): the midpoint
    bh = 0.25 * np.exp(-gg ** 2 / 2)
    lc = 0.5 * (1 - np.sqrt(gg ** 2 / 2))                 # Le Cam with the notes' Pinsker
    assert np.all(best >= bh) and np.all(best >= lc - 1e-15)
    cross = float(gg[np.argmax(bh > lc)])                 # where e^{-KL}/4 overtakes 1/2 (1 - sqrt KL)
    r15 = np.random.default_rng(SEED + 15)
    worst_ratio = np.inf
    for _ in range(20_000):
        m = int(r15.integers(2, 12))
        a_ = r15.dirichlet(np.full(m, 0.7))
        b_ = r15.dirichlet(np.full(m, 0.7))
        a_, b_ = np.maximum(a_, 1e-300), np.maximum(b_, 1e-300)
        a_, b_ = a_ / a_.sum(), b_ / b_.sum()
        kl = float(np.sum(a_ * np.log(a_ / b_)))
        half_min = 0.5 * float(np.minimum(a_, b_).sum())  # a lower bound on the best max error
        worst_ratio = min(worst_ratio, half_min / (0.25 * math.exp(-kl)))
    assert worst_ratio >= 1 - 1e-9
    g1, g3 = 1.0, 3.0
    say(f"[15] Problem 5.2: Gaussians, max error Phi(-g/2) vs e^(-g^2/2)/4: g = 1: {norm.cdf(-0.5):.4f} vs "
        f"{0.25 * math.exp(-0.5):.4f}; g = 3: {norm.cdf(-1.5):.4f} vs {0.25 * math.exp(-4.5):.5f}; overtakes Le Cam's "
        f"1/2 (1 - sqrt KL) at g = {cross:.2f}; 20,000 random discrete pairs: min of (1/2 sum min)/(e^-KL/4) = {worst_ratio:.4f}")
    out["bh"] = {"g1": [float(norm.cdf(-0.5)), 0.25 * math.exp(-0.5), float(0.5 * (1 - math.sqrt(0.5)))],
                 "g3": [float(norm.cdf(-1.5)), 0.25 * math.exp(-4.5)], "cross": cross, "worst": float(worst_ratio)}

    # ---------------------------------------------------------------- 16. Problem 5.4: the sets of (a)-(d)
    al16 = 1 / 8
    b16 = math.sqrt(al16) / 4
    # (a) the printed radius sigma^2 d / n: the zero estimator's worst risk is radius^2
    d16, n16 = 32, 10_000
    rad_a = d16 / n16
    ratio_a = rad_a ** 2 / (d16 / n16)
    vg_norm2 = b16 ** 2 * d16 / n16                       # largest |theta_j|^2 of the gamma = 1/4 packing
    # (d) cube sigma/(16 sqrt n) {0,1}^d: beta = 1/16 means alpha = 16 beta^2 = 1/16
    al_d = 16 * (1 / 16) ** 2
    const_risk = 1 / 1024                                 # theta_hat = centre: |theta_hat - theta|^2 = d sigma^2/(1024 n)
    # an independent check of (d): under the uniform prior on the vertices the coordinates separate, and the Bayes risk of one
    # coordinate (values +-a after centring, a = 1/32 noise sd) is a^2 (1 - E tanh(a Y)), Y ~ N(a, 1). It bounds the minimax risk.
    a_d = 1 / 32
    bayes = 1 - integrate.quad(lambda y: norm.pdf(y - a_d) * math.tanh(a_d * y), -12, 12, epsabs=1e-13)[0]
    assert 0.999 < bayes < 1 and 1 / 8192 < bayes / 1024 < 1 / 1024
    assert ratio_a < 0.01 and al_d < 0.25 and abs(al_d / 256 - 1 / 4096) < 1e-15
    say(f"[16] Problem 5.4: (a) printed radius sigma^2 d/n with d = {d16}, n = {n16}: zero estimator risk = radius^2 = "
        f"{ratio_a:.4f} x sigma^2 d/n; the packing needs radius^2 >= {vg_norm2:.2e} (alpha = 1/8). (d) alpha = {al_d}, "
        f"phi = sigma^2 d/(4096 n), probability >= {0.5 - 2 * al_d}; centre of the cube has risk sigma^2 d/(1024 n), "
        f"Bayes risk under the uniform prior on the vertices {bayes:.5f} of that")
    out["p54"] = {"d": d16, "n": n16, "ratioA": ratio_a, "vgNorm2": vg_norm2, "alphaD": al_d, "bayesD": bayes}

    # ---------------------------------------------------------------- write
    import numpy, scipy
    out["env"] = {"python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__,
                  "machine": "MacBook (Apple silicon, macOS), run " + str(date.today())}
    D = HERE / "data"
    D.mkdir(exist_ok=True)
    (D / "ch05-minimax.json").write_text(json.dumps(out, indent=1))
    (D / f"ch05-minimax-{date.today()}.txt").write_text("\n".join(LOG) + "\n")
    js = "/* Generated by checks/ch05_minimax.py. Do not edit. */\nwindow.CH05 = " + json.dumps(out, separators=(",", ":")) + ";\n"
    (HERE / "assets" / "ch05-data.js").write_text(js)
    say(f"ok: wrote data/ch05-minimax.json and assets/ch05-data.js ({len(js):,} bytes)")


if __name__ == "__main__":
    main()
