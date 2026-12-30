#!/usr/bin/env python3
"""Every number on the Chapter 3 page (ch03.html, misspecified linear models) of the Rigollet HDS companion.

    .venv/bin/python books/rigollet-hds/checks/ch03_misspec.py

The notes use no data set in Chapter 3 and give no code; their only figure (3.1, the Haar wavelet) is a
diagram. Each block below is a seeded model stated on the page. Every block predicts its number by hand
(an identity, an exact expectation, or the inequality of a theorem) and asserts the measurement against
it with a tolerance sized to the Monte Carlo or floating point error. Output: data/ch03-misspec.json,
a dated log data/ch03-misspec-YYYY-MM-DD.txt, and assets/ch03-data.js (window.CH03).
"""
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
from numpy.polynomial import legendre
from scipy.optimize import brentq
from scipy.stats import chi2, norm
from sklearn.linear_model import Lasso, OrthogonalMatchingPursuit

HERE = Path(__file__).resolve().parent.parent
SEED = 20261210
EPS = np.finfo(float).eps
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    LOG.append(s)
    print(s)


def r4(v, d=4):
    return [round(float(x), d) for x in v]


# ---------------------------------------------------------------- dictionaries
def legendre_dict(x, M):
    """phi_j(x) = sqrt(2j - 1) P_{j-1}(2x - 1), j = 1..M: orthonormal in L2([0, 1]), not in the design."""
    cols = []
    for j in range(1, M + 1):
        c = np.zeros(j)
        c[-1] = 1.0
        cols.append(math.sqrt(2 * j - 1) * legendre.legval(2 * x - 1, c))
    return np.column_stack(cols)


def trig(x, M):
    """Trigonometric basis of Example 3.8: phi_1 = 1, phi_2k = sqrt2 cos(2 pi k x), phi_2k+1 = sqrt2 sin(2 pi k x)."""
    x = np.asarray(x, dtype=float)
    B = np.empty((x.size, M))
    B[:, 0] = 1.0
    for j in range(2, M + 1):
        k = j // 2
        B[:, j - 1] = math.sqrt(2) * (np.cos(2 * np.pi * k * x) if j % 2 == 0 else np.sin(2 * np.pi * k * x))
    return B


def trig_coef_fft(Y):
    """(1/n) Phi^T Y for the regular design X_i = (i - 1)/n and phi_1..phi_{n-1}, by one real FFT."""
    n = Y.shape[-1]
    F = np.fft.rfft(Y, axis=-1)
    out = np.empty(Y.shape[:-1] + (n - 1,))
    out[..., 0] = F[..., 0].real / n
    ne, no = len(range(1, n - 1, 2)), len(range(2, n - 1, 2))      # j even (index 1, 3, ..), j odd >= 3 (index 2, 4, ..)
    out[..., 1::2] = math.sqrt(2) * F[..., 1:1 + ne].real / n       # phi_2k, k = 1..ne
    out[..., 2::2] = -math.sqrt(2) * F[..., 1:1 + no].imag / n      # phi_2k+1, k = 1..no
    return out


def cutoff(n, beta):
    """M = ceil(n^(1/(2 beta + 1))) of Theorem 3.15. The small shift keeps exact powers exact: in floating point
    (2^20)^(1/5) is 16.000000000000004, and a bare ceil would return 17."""
    return math.ceil(n ** (1 / (2 * beta + 1)) - 1e-9)


def a_weights(J, beta):
    """(3.9): a_j = j^beta for even j, (j - 1)^beta for odd j (so a_1 = 0)."""
    j = np.arange(1, J + 1)
    return np.where(j % 2 == 0, j, j - 1).astype(float) ** beta


def haar(x, j, k):
    """psi_jk(x) = 2^{j/2} psi(2^j x - k), psi = 1 on [0, 1/2), -1 on [1/2, 1), 0 elsewhere."""
    u = 2.0 ** j * x - k
    return 2.0 ** (j / 2) * (np.where((u >= 0) & (u < 0.5), 1.0, 0.0) - np.where((u >= 0.5) & (u < 1), 1.0, 0.0))


def hard(y, t):
    return y * (np.abs(y) > t)


def soft(y, t):
    return np.sign(y) * np.maximum(np.abs(y) - t, 0.0)


def main():
    out = {"seed": SEED}

    # ================================================================ A. least squares in a misspecified model
    # Theorem 3.3 and Problem 3.1. Fixed design X_i ~ U[0, 1] (drawn once), f(x) = 1.2 tanh(10 (x - 0.45)),
    # Legendre dictionary of size M, Gaussian noise sigma = 0.5, n = 60. For Gaussian noise the excess
    # MSE(phi_ls) - min MSE(phi_theta) = |P eps|^2 / n is sigma^2 chi^2_M / n exactly: mean sigma^2 M / n.
    rng = np.random.default_rng(SEED)
    nA, sA = 60, 0.5
    xA = np.sort(rng.uniform(0, 1, nA))
    fA_fn = lambda t: 1.2 * np.tanh(10 * (np.asarray(t) - 0.45))
    fA = fA_fn(xA)
    grid = np.linspace(0, 1, 201)
    reps = 20000
    rowsA = []
    for M in range(1, 17):
        Phi = legendre_dict(xA, M)
        assert np.linalg.matrix_rank(Phi) == M
        Q, _ = np.linalg.qr(Phi)
        Pf = Q @ (Q.T @ fA)
        oracle = float(np.sum((fA - Pf) ** 2) / nA)
        Y = fA + sA * rng.standard_normal((reps, nA))
        fit = (Y @ Q) @ Q.T
        mse = np.sum((fit - fA) ** 2, axis=1) / nA
        excess = mse - oracle
        mean, se = float(mse.mean()), float(mse.std() / math.sqrt(reps))
        pred = oracle + sA ** 2 * M / nA
        assert abs(mean - pred) < 4.5 * se, (M, mean, pred, se)
        # the 1 - delta quantile, delta = 0.05: exact sigma^2 chi2_{M, .95} / n; check the empirical CDF there
        qx = float(sA ** 2 * chi2.ppf(0.95, M) / nA)
        cdf = float(np.mean(excess <= qx))
        assert abs(cdf - 0.95) < 4.5 * math.sqrt(0.95 * 0.05 / reps), (M, cdf)
        # Laurent-Massart: chi2_M <= M + 2 sqrt(M log(1/delta)) + 2 log(1/delta) with prob >= 1 - delta
        L = math.log(1 / 0.05)
        lm = sA ** 2 * (M + 2 * math.sqrt(M * L) + 2 * L) / nA
        assert qx <= lm
        rowsA.append({"M": M, "oracle": oracle, "pred": pred, "mean": mean, "se": se,
                      "q95": float(np.quantile(excess, 0.95)), "q95x": qx, "lm": lm,
                      "ratio": float(np.quantile(excess, 0.95) / (sA ** 2 * (M + L) / nA))})
    best = min(rowsA, key=lambda r: r["mean"])
    say(f"[A] n={nA}, sigma={sA}: E MSE(ls) vs oracle + sigma^2 M/n within 4.5 s.e. for M = 1..16; best M = {best['M']} "
        f"(E MSE {best['mean']:.4f}); M=6: oracle {rowsA[5]['oracle']:.4f}, measured {rowsA[5]['mean']:.4f} +- {rowsA[5]['se']:.4f}, "
        f"predicted {rowsA[5]['pred']:.4f}")
    say("[A] 95% quantile of the excess / (sigma^2 (M + log 20)/n): " + ", ".join(f"M={r['M']}: {r['ratio']:.2f}" for r in rowsA[::3]))
    # one sample for the picture, M = 4
    M1 = 4
    Phi = legendre_dict(xA, M1)
    y1 = fA + sA * rng.standard_normal(nA)
    th_hat = np.linalg.lstsq(Phi, y1, rcond=None)[0]
    th_bar = np.linalg.lstsq(Phi, fA, rcond=None)[0]
    Pg = legendre_dict(grid, M1)
    tot = float(np.sum((fA - Phi @ th_hat) ** 2) / nA)
    app = float(np.sum((fA - Phi @ th_bar) ** 2) / nA)
    sto = float(np.sum((Phi @ th_hat - Phi @ th_bar) ** 2) / nA)
    resid = abs(tot - app - sto)
    assert resid < 200 * EPS * (np.sum(fA ** 2) + np.sum(y1 ** 2)) / nA
    # the inner product of the two legs, the cross term that Pythagoras says is zero
    cross = float((fA - Phi @ th_bar) @ (Phi @ th_hat - Phi @ th_bar) / nA)
    say(f"[A] one sample, M={M1}: MSE(ls) {tot:.5f} = oracle {app:.5f} + |ls - oracle|^2/n {sto:.5f} (residual {resid:.1e}, cross term {cross:.1e})")
    # the same span with monomials 1, x, .., x^15: far worse conditioned, same fitted vector up to rounding
    M15 = 16
    PhiL, PhiX = legendre_dict(xA, M15), np.vander(xA, M15, increasing=True)
    cond_leg, cond_mon = float(np.linalg.cond(PhiL)), float(np.linalg.cond(PhiX))
    cL, cX = (np.linalg.lstsq(P_, y1, rcond=None)[0] for P_ in (PhiL, PhiX))
    fit_gap = float(np.abs(PhiL @ cL - PhiX @ cX).max())
    assert fit_gap < 1e-4 and np.abs(cX).max() > 1e4 * np.abs(cL).max(), (fit_gap, np.abs(cX).max(), np.abs(cL).max())
    say(f"[A] M=16 on the same 60 points: condition number {cond_leg:.1f} (Legendre), {cond_mon:.1e} (monomials); largest coefficient "
        f"{np.abs(cL).max():.2f} and {np.abs(cX).max():.1e}; fitted vectors differ by at most {fit_gap:.1e}")
    out["A"] = {"n": nA, "sigma": sA, "reps": reps, "x": r4(xA), "y": r4(y1), "f": r4(fA_fn(grid)),
                "grid": r4(grid, 3), "fhat": r4(Pg @ th_hat), "fbar": r4(Pg @ th_bar), "M1": M1,
                "tot": tot, "app": app, "sto": sto, "resid": resid, "cross": cross, "rows": rowsA, "best": best["M"],
                "dict": [r4(legendre_dict(grid, 5)[:, j]) for j in range(5)]}

    # ================================================================ B. BIC and Lasso as thresholding (ORT design)
    # Regular design X_i = (i - 1)/n, n = 1024, trigonometric dictionary phi_1..phi_{n-1}: Lemma 3.13 gives
    # Phi^T Phi = n I, so (1/n) Phi^T Y = theta* + xi with xi ~ N(0, sigma^2/n I), BIC = hard thresholding at
    # tau and Lasso = soft thresholding at tau, and MSE(phi_theta) = |theta - theta*|^2.
    rngB = np.random.default_rng(SEED + 1)
    nB, sB = 1024, 0.5
    MB = nB - 1
    thB = np.zeros(MB)
    # a few strong harmonics plus a sawtooth x - 1/2 = -sum sin(2 pi k x)/(pi k) scaled by 0.6: approximately sparse
    for j, v in ((4, 0.55), (7, -0.45), (12, 0.4), (21, 0.35), (34, -0.3), (55, 0.25)):
        thB[j - 1] = v
    for k in range(1, (MB - 1) // 2 + 1):
        j = 2 * k + 1
        if j <= MB:
            thB[j - 1] += -0.6 / (math.sqrt(2) * math.pi * k)
    xB = np.arange(nB) / nB
    PhiB = trig(xB, MB)
    G = PhiB.T @ PhiB / nB
    ort_err = float(np.abs(G - np.eye(MB)).max())
    assert ort_err < 200 * EPS * nB, ort_err                       # Lemma 3.13 at n = 1024, M = n - 1
    fB = PhiB @ thB
    yB_once = fB + sB * rngB.standard_normal(nB)
    c_fft = trig_coef_fft(yB_once)
    c_dir = PhiB.T @ yB_once / nB
    fft_err = float(np.abs(c_fft - c_dir).max())
    assert fft_err < 200 * EPS * np.abs(yB_once).max() * math.log2(nB), fft_err
    tau_u = sB * math.sqrt(2 * math.log(MB) / nB)
    tau_bic = math.sqrt(16 * sB ** 2 * math.log(6 * math.e * MB) / ((1 / 3) * nB))          # (3.5), alpha = 1/3
    delta = 0.05
    tau_las = (8 * sB * math.sqrt(2 * math.log(2 * MB) / nB) + 8 * sB * math.sqrt(2 * math.log(1 / delta) / nB)) / 2  # (3.6)
    taus = np.exp(np.linspace(math.log(0.02), math.log(0.8), 41))
    repsB = 2000
    Yb = fB + sB * rngB.standard_normal((repsB, nB))
    C = trig_coef_fft(Yb)                                               # (reps, M)
    noise_sd = float((C - thB).std())
    assert abs(noise_sd - sB / math.sqrt(nB)) < 5 * (sB / math.sqrt(nB)) / math.sqrt(2 * C.size)
    mh, ms, mh_se, ms_se = [], [], [], []
    for t in taus:
        eh = np.sum((hard(C, t) - thB) ** 2, axis=1)
        es = np.sum((soft(C, t) - thB) ** 2, axis=1)
        mh.append(float(eh.mean())); ms.append(float(es.mean()))
        mh_se.append(float(eh.std() / math.sqrt(repsB))); ms_se.append(float(es.std() / math.sqrt(repsB)))

    def risk_at(t, fnc):
        e = np.sum((fnc(C, t) - thB) ** 2, axis=1)
        return float(e.mean()), float(e.std() / math.sqrt(repsB)), float(np.mean(np.sum(fnc(C, t) != 0, axis=1)))
    at = {name: {"hard": risk_at(t, hard), "soft": risk_at(t, soft)} for name, t in
          (("univ", tau_u), ("bic", tau_bic), ("lasso", tau_las))}
    # the brackets of Theorems 3.4 (alpha = 1/3) and 3.5: inf over k of 2 tail_k + sigma^2 k log(eM)/n
    srt = np.sort(thB ** 2)[::-1]
    tails = np.concatenate([[srt.sum()], srt.sum() - np.cumsum(srt)])     # tail_k for k = 0..M
    ks = np.arange(MB + 1)
    cplx = sB ** 2 * ks * math.log(math.e * MB) / nB
    br = 2 * tails + cplx
    kbest = int(np.argmin(br))
    bracket = float(br[kbest])
    meas_c_bic = at["bic"]["hard"][0] / bracket
    meas_c_univ = at["univ"]["hard"][0] / bracket
    ih, is_ = int(np.argmin(mh)), int(np.argmin(ms))
    # sanity: every hard-threshold risk is at least the oracle risk of keeping the right set: sum min(theta^2, sigma^2/n)
    ideal = float(np.sum(np.minimum(thB ** 2, sB ** 2 / nB)))
    assert min(mh) >= ideal - 5 * mh_se[ih] and min(ms) >= ideal - 5 * ms_se[is_]
    # exact risk of hard thresholding for Gaussian noise, coordinate by coordinate: with y = theta + s Z,
    # a = (-t - theta)/s, b = (t - theta)/s, E(hard(y) - theta)^2 = theta^2 P(a<Z<b) + s^2 (1 - P(a<Z<b) + b phi(b) - a phi(a))
    def hard_exact(t, th, sd):
        a, b = (-t - th) / sd, (t - th) / sd
        pin = norm.cdf(b) - norm.cdf(a)
        return float(np.sum(th ** 2 * pin + sd ** 2 * (1 - pin + b * norm.pdf(b) - a * norm.pdf(a))))
    mh_exact = [hard_exact(t, thB, sB / math.sqrt(nB)) for t in taus]
    zs = [abs(m - e) / (s_ + 1e-9 * e) for m, e, s_ in zip(mh, mh_exact, mh_se)]
    assert max(zs) < 5, max(zs)
    pred_bic = hard_exact(tau_bic, thB, sB / math.sqrt(nB))

    def soft_exact(t, th, sd):
        """Exact risk of soft thresholding for Gaussian noise, coordinate by coordinate (unit noise after scaling by sd)."""
        l, u = t / sd, th / sd
        pin = norm.cdf(l - u) - norm.cdf(-l - u)
        return float(sd ** 2 * np.sum(1 + l ** 2 + (u ** 2 - l ** 2 - 1) * pin - (l - u) * norm.pdf(l + u) - (l + u) * norm.pdf(l - u)))
    sdB = sB / math.sqrt(nB)
    zsoft = max(abs(m_ - soft_exact(t, thB, sdB)) / (s_ + 1e-9) for t, m_, s_ in zip(taus, ms, ms_se))
    assert zsoft < 5, zsoft
    # below tau_cross soft thresholding has the smaller risk, above it hard thresholding, up to where both kill everything
    tau_cross = float(brentq(lambda t: hard_exact(t, thB, sdB) - soft_exact(t, thB, sdB), 0.03, 0.06))
    tg = np.exp(np.linspace(math.log(0.005), math.log(0.55), 400))
    sgn = np.array([hard_exact(t, thB, sdB) > soft_exact(t, thB, sdB) for t in tg])
    assert np.all(sgn == (tg < tau_cross)), "more than one crossing"
    logf = math.log(math.e * MB)
    say(f"[B] ORT check max|Phi^T Phi/n - I| = {ort_err:.1e}; FFT vs direct coefficients {fft_err:.1e}; noise sd of y_j {noise_sd:.5f} (sigma/sqrt n = {sB/math.sqrt(nB):.5f})")
    say(f"[B] taus: universal {tau_u:.4f}, BIC (3.5) alpha=1/3 {tau_bic:.4f}, Lasso (3.6) delta=0.05 {tau_las:.4f}")
    for name in ("univ", "bic", "lasso"):
        h, s_ = at[name]["hard"], at[name]["soft"]
        say(f"[B]   at tau_{name}: hard (BIC) MSE {h[0]:.5f} +- {h[1]:.5f}, kept {h[2]:.1f};  soft (Lasso) MSE {s_[0]:.5f} +- {s_[1]:.5f}, kept {s_[2]:.1f}")
    say(f"[B] hard thresholding: Monte Carlo against the exact Gaussian risk at all {len(taus)} taus, largest gap {max(zs):.2f} s.e.")
    say(f"[B] best tau on the grid: hard {taus[ih]:.4f} (MSE {mh[ih]:.5f}), soft {taus[is_]:.4f} (MSE {ms[is_]:.5f}); ideal risk {ideal:.5f}")
    say(f"[B] Theorem 3.4 bracket inf_k (2 tail_k + sigma^2 k log(eM)/n) = {bracket:.5f} at k = {kbest}; "
        f"measured C = E MSE / bracket: book tau {meas_c_bic:.2f}, universal tau {meas_c_univ:.2f}")
    say(f"[B] exact soft-threshold risk against Monte Carlo: largest gap {zsoft:.2f} s.e.; soft beats hard below tau = {tau_cross:.4f}, hard beats soft above; "
        f"best risks / ideal risk: hard {mh[ih] / ideal:.2f}, soft {ms[is_] / ideal:.2f}, log(eM) = {logf:.2f}")
    show = 72
    out["B"] = {"n": nB, "sigma": sB, "M": MB, "reps": repsB, "theta": r4(thB[:show], 5), "y": r4(c_fft[:show], 5),
                "f": r4(fB[::4], 4), "Y": r4(yB_once[::4], 3), "fhat_u": r4((PhiB @ hard(c_fft, tau_u))[::4], 4),
                "tau_cross": tau_cross, "logeM": logf, "tau_u": tau_u, "tau_bic": tau_bic, "tau_las": tau_las, "delta": delta,
                "taus": r4(taus, 5), "mh": mh, "ms": ms, "at": at, "ih": ih, "is": is_, "ideal": ideal,
                "tails": r4(tails[:61], 6), "cplx": r4(cplx[:61], 6), "kbest": kbest, "bracket": bracket,
                "cbic": meas_c_bic, "mh_exact": mh_exact, "zmax": max(zs), "cuniv": meas_c_univ, "pred_bic": pred_bic, "ort_err": ort_err, "fft_err": fft_err,
                "kept_u": int(np.sum(hard(c_fft, tau_u) != 0))}

    # ================================================================ C. Maurey's argument (Theorem 3.6) and Problem 3.3
    rngC = np.random.default_rng(SEED + 2)
    nC, MC = 100, 200
    PhiC = rngC.choice([-1.0, 1.0], size=(nC, MC))                 # |phi_j|_2 = sqrt(n): D = 1
    perm = rngC.permutation(MC)
    mags = np.arange(1, MC + 1) ** -1.25
    mags /= mags.sum()                                              # |theta|_1 = R = 1
    thC = np.zeros(MC)
    thC[perm] = mags * rngC.choice([-1.0, 1.0], size=MC)
    R = 1.0
    fC = PhiC @ thC                                                 # f = phi_thetabar: the l1-ball oracle has MSE 0

    def maurey_exact(theta, k, Rr):
        """E|phi_theta2 - Ubar|^2 / n for Maurey's sampler on the tail beyond the k largest coordinates."""
        o = np.argsort(-np.abs(theta))
        t2 = theta.copy(); t2[o[:k]] = 0
        l1 = np.abs(t2).sum()
        EU2 = Rr * np.sum(np.abs(t2) * np.sum(PhiC ** 2, axis=0)) / nC          # E|U|^2 / n
        mean2 = np.sum((PhiC @ t2) ** 2) / nC                                  # |E U|^2 / n
        return (EU2 - mean2) / k, t2, l1

    def maurey_draws(theta, k, Rr, ndraw, rg):
        o = np.argsort(-np.abs(theta))
        t1 = theta.copy(); t1[o[k:]] = 0
        t2 = theta - t1
        p = np.abs(t2) / Rr
        p0 = 1 - p.sum()
        probs = np.concatenate([p, [p0]])
        idx = rg.choice(MC + 1, size=(ndraw, k), p=probs)
        errs = np.empty(ndraw)
        sizes = np.empty(ndraw)
        for r in range(ndraw):
            tt = np.zeros(MC)
            for i in idx[r]:
                if i < MC:
                    tt[i] += Rr * np.sign(t2[i]) / k
            errs[r] = np.sum((fC - PhiC @ (t1 + tt)) ** 2) / nC
            sizes[r] = np.count_nonzero(t1 + tt)
        return errs, sizes, idx

    rowsC = []
    for k in (1, 2, 3, 5, 8, 12, 20, 30, 50, 80):
        ex, t2, l1 = maurey_exact(thC, k, R)
        errs, sizes, _ = maurey_draws(thC, k, R, 3000, rngC)
        mc, se = float(errs.mean()), float(errs.std() / math.sqrt(errs.size))
        assert abs(mc - ex) < 5 * se + 1e-12, (k, mc, ex, se)
        assert ex <= R ** 2 / k and sizes.max() <= 2 * k
        o = np.argsort(-np.abs(thC))
        tr = thC.copy(); tr[o[2 * k:]] = 0
        trunc = float(np.sum((fC - PhiC @ tr) ** 2) / nC)
        omp = OrthogonalMatchingPursuit(n_nonzero_coefs=min(2 * k, nC), fit_intercept=False).fit(PhiC, fC)
        ompe = float(np.sum((fC - PhiC @ omp.coef_) ** 2) / nC)
        bestdraw = float(errs.min())
        # min over 2k-sparse MSE is at most every candidate, and Maurey's expectation is at most R^2/k (D = 1)
        assert min(trunc, ompe, bestdraw) <= ex + 1e-12
        rowsC.append({"k": k, "exact": ex, "mc": mc, "se": se, "bound": R ** 2 / k, "trunc": trunc, "omp": ompe,
                      "best": bestdraw, "tail_l1": l1})
    say("[C] Maurey, n=100, M=200 Rademacher dictionary, |theta|_1 = 1: k: exact E err / bound R^2/k / top-2k / OMP(2k)")
    for r in rowsC:
        say(f"[C]   k={r['k']:3d}: {r['exact']:.5f} (MC {r['mc']:.5f} +- {r['se']:.5f}) / {r['bound']:.4f} / {r['trunc']:.5f} / {r['omp']:.2e}")
    # picture: k = 5 draws
    kP = 5
    errsP, sizesP, idxP = maurey_draws(thC, kP, R, 6, np.random.default_rng(SEED + 22))
    o = np.argsort(-np.abs(thC))
    order = np.argsort(perm)                                        # sorted position of each index
    out["C"] = {"n": nC, "M": MC, "R": R, "theta": r4(thC, 5), "rank": [int(v) for v in np.argsort(np.argsort(-np.abs(thC)))],
                "rows": rowsC, "kP": kP, "draws": [[int(i) for i in row] for row in idxP], "drawErr": r4(errsP, 5),
                "head": [int(i) for i in o[:kP]]}

    # Truncation has no such guarantee: M equal columns and theta_j = 1/M. Keeping 2k of them keeps the fraction 2k/M of f.
    PhiE, thE = np.ones((nC, MC)), np.full(MC, 1 / MC)
    kE = 5
    tE = thE.copy(); tE[2 * kE:] = 0
    eqcol = float(np.mean((PhiE @ thE - PhiE @ tE) ** 2))
    assert abs(eqcol - (1 - 2 * kE / MC) ** 2) < 1e-12 and eqcol > 4 * R ** 2 / kE
    say(f"[C] {MC} equal columns, theta_j = 1/M: keeping the {2 * kE} largest leaves MSE {eqcol:.4f}, above Maurey's bound 1/{kE} = {1 / kE:.2f}")
    out["C"]["eqcol"] = eqcol

    # Problem 3.3: weak l_q ball, |theta|_(j) <= j^{-1/q}. Maurey on the tail: E err <= |theta2|_1^2 / k
    # <= C_q (k^{1/qbar} - M^{1/qbar})^2 / k with 1/qbar = 1 - 1/q and C_q = (q/(1-q))^2 (D = 1).
    rows33 = []
    for q in (0.5, 0.8):
        th = np.zeros(MC)
        th[perm] = np.arange(1, MC + 1) ** (-1 / q) * rngC.choice([-1.0, 1.0], size=MC)
        for k in (2, 5, 10, 20, 50):
            o = np.argsort(-np.abs(th))
            t2 = th.copy(); t2[o[:k]] = 0
            l1 = float(np.abs(t2).sum())
            EU2 = l1 * np.sum(np.abs(t2) * np.sum(PhiC ** 2, axis=0)) / nC
            ex = float((EU2 - np.sum((PhiC @ t2) ** 2) / nC) / k)
            iq = 1 - 1 / q
            Cq = (q / (1 - q)) ** 2
            bnd = Cq * (k ** iq - MC ** iq) ** 2 / k
            assert ex <= l1 ** 2 / k + 1e-12 <= bnd + 1e-12, (q, k, ex, l1 ** 2 / k, bnd)
            rows33.append({"q": q, "k": k, "exact": ex, "l1sq": l1 ** 2 / k, "bound": bnd})
    say("[3.3] weak l_q tails: " + "; ".join(f"q={r['q']}, k={r['k']}: {r['exact']:.2e} <= {r['l1sq']:.2e} <= {r['bound']:.2e}" for r in rows33))
    out["P33"] = rows33

    # Corollary 3.7: min over k of |theta|_1^2 / k + sigma^2 k log(eM)/n against sigma |theta|_1 sqrt(log(eM)/n)
    s7, n7, M7 = 1.0, 400, 1000
    L7 = math.log(math.e * M7)
    rows37 = []
    for l1 in (0.05, 0.3, 1.0, 3.0, 30.0):
        kk = np.arange(1, M7 + 1)
        vals = l1 ** 2 / kk + s7 ** 2 * kk * L7 / n7
        kb = l1 / (s7 * math.sqrt(L7 / n7))
        rows37.append({"l1": l1, "kbar": kb, "min": float(vals.min()), "kmin": int(kk[np.argmin(vals)]),
                       "slow": s7 * l1 * math.sqrt(L7 / n7), "one": s7 ** 2 * L7 / n7, "full": l1 ** 2 / M7 + s7 ** 2 * M7 * L7 / n7})
        r = rows37[-1]
        # the three cases of the proof: 1 <= kbar <= M gives min <= 2 sigma |theta|_1 sqrt(log(eM)/n) (+ rounding),
        # kbar < 1 gives min <= 2 sigma^2 log(eM)/n
        if 1 <= kb <= M7:
            assert r["min"] <= 2 * r["slow"] * (1 + 1 / kb)
        elif kb < 1:
            assert r["min"] <= 2 * r["one"]
    kk = np.arange(1, 81)
    curve37 = {"k": kk.tolist(), "a": r4(1.0 ** 2 / kk, 5), "b": r4(s7 ** 2 * kk * L7 / n7, 5)}
    say("[3.7] sigma=1, n=400, M=1000: " + "; ".join(f"|theta|_1={r['l1']}: kbar {r['kbar']:.1f}, min {r['min']:.4f} at k={r['kmin']}, slow {r['slow']:.4f}" for r in rows37))
    # The case kbar < 1. The printed case analysis leaves sigma^2 log(eM)/n, which exceeds r |theta'|_1 with r = sigma sqrt(log(eM)/n).
    # One draw U = r sign(theta'_j) phi_j with probability |theta'_j| / r, else 0, has E MSE(U) <= MSE(theta') + r |theta'|_1 and expected
    # price r^2 P(U != 0) = r |theta'|_1. Exact expectation on the Rademacher dictionary, f = phi_theta' + g with g arbitrary.
    r7 = s7 * math.sqrt(math.log(math.e * MC) / n7)
    gC = 0.3 * np.sin(np.arange(nC))
    for frac in (0.02, 0.2, 0.7, 1.0):
        thp = thC * frac * r7                                           # |theta'|_1 = frac * r7, so kbar = frac
        ftot = PhiC @ thp + gC
        pj = np.abs(thp) / r7
        at_j = np.mean((ftot[:, None] - r7 * np.sign(thp) * PhiC) ** 2, axis=0)
        e_mse = float(np.sum(pj * at_j) + (1 - pj.sum()) * np.mean(ftot ** 2))
        assert e_mse <= np.mean(gC ** 2) + r7 * np.abs(thp).sum() + 1e-12 and abs(r7 ** 2 * pj.sum() - r7 * np.abs(thp).sum()) < 1e-12
    say("[3.7] kbar <= 1: one draw with R = sigma sqrt(log(eM)/n) keeps E MSE within MSE(theta') + sigma |theta'|_1 sqrt(log(eM)/n) for kbar = 0.02, 0.2, 0.7, 1")
    out["C37"] = {"sigma": s7, "n": n7, "M": M7, "rows": rows37, "curve": curve37}

    # ================================================================ Problem 3.2: Lasso slow rate, misspecified
    rng2 = np.random.default_rng(SEED + 3)
    n2, M2, s2 = 100, 200, 0.5
    Phi2 = rng2.choice([-1.0, 1.0], size=(n2, M2))
    th0 = np.zeros(M2)
    th0[rng2.choice(M2, 30, replace=False)] = rng2.standard_normal(30) * 0.15
    xx = np.linspace(0, 1, n2)
    f2 = Phi2 @ th0 + 0.4 * np.sin(6 * xx)                        # not in the span of any sparse combination
    c = 1.0
    d2 = M2 ** -c
    tau2 = s2 * math.sqrt(2 * math.log(2 * M2 / d2) / n2)
    reps2 = 400
    on_event, worst_margin, n_ev = 0, np.inf, 0
    cand_names = ("theta0", "zero", "lasso-0.5tau")
    margins = {k: [] for k in cand_names}
    for r in range(reps2):
        eps = s2 * rng2.standard_normal(n2)
        Y = f2 + eps
        ev = np.abs(Phi2.T @ eps).max() <= n2 * tau2
        las = Lasso(alpha=tau2, fit_intercept=False, tol=1e-12, max_iter=200000).fit(Phi2, Y)
        lhs = np.sum((f2 - Phi2 @ las.coef_) ** 2) / n2
        alt = Lasso(alpha=0.5 * tau2, fit_intercept=False, tol=1e-10, max_iter=200000).fit(Phi2, Y).coef_
        cands = {"theta0": th0, "zero": np.zeros(M2), "lasso-0.5tau": alt}
        if ev:
            n_ev += 1
            for nm, th in cands.items():
                rhs = np.sum((f2 - Phi2 @ th) ** 2) / n2 + 4 * tau2 * np.abs(th).sum()
                margins[nm].append(rhs - lhs)
                worst_margin = min(worst_margin, rhs - lhs)
    assert worst_margin > -1e-6, worst_margin
    assert n_ev / reps2 >= 1 - d2 - 4 * math.sqrt(d2 * (1 - d2) / reps2) - 1 / reps2
    say(f"[3.2] n={n2}, M={M2}, sigma={s2}, tau = sigma sqrt(2 log(2M/delta)/n) = {tau2:.4f} with delta = 1/M: event |Phi^T eps|_inf <= n tau held "
        f"in {n_ev}/{reps2} samples; on it MSE(lasso) <= MSE(phi_theta) + 4 tau |theta|_1 held for every candidate, smallest margin {worst_margin:.4f}")
    out["P32"] = {"n": n2, "M": M2, "sigma": s2, "tau": tau2, "delta": d2, "reps": reps2, "events": n_ev,
                  "worst": worst_margin, "med": {k: float(np.median(v)) for k, v in margins.items()}}

    # ================================================================ D. Fourier, Haar, Sobolev (Section 3.2)
    # D1: a smooth periodic f(x) = exp(sin 2 pi x) - its mean: Theorem 3.11's identity int (f^(beta))^2 = pi^{2 beta} sum a_j^2 theta_j^2
    # by two routes: closed-form derivatives integrated by a fine midpoint rule, and Fourier coefficients by FFT.
    Ng = 1 << 14
    xg = np.arange(Ng) / Ng
    g1 = 2 * np.pi * np.cos(2 * np.pi * xg)
    g2 = -4 * np.pi ** 2 * np.sin(2 * np.pi * xg)
    g3 = -8 * np.pi ** 3 * np.cos(2 * np.pi * xg)
    E = np.exp(np.sin(2 * np.pi * xg))
    ders = {1: g1 * E, 2: (g2 + g1 ** 2) * E, 3: (g3 + 3 * g1 * g2 + g1 ** 3) * E}
    coefs = trig_coef_fft(E)[:400]                                   # theta_j for j = 1..400 (exact to rounding: smooth periodic)
    ident = []
    for b in (1, 2, 3):
        lhs = float(np.mean(ders[b] ** 2))
        rhs = float(np.pi ** (2 * b) * np.sum(a_weights(400, b) ** 2 * coefs ** 2))
        rel = abs(lhs - rhs) / lhs
        assert rel < 1e-10, (b, lhs, rhs)
        ident.append({"beta": b, "lhs": lhs, "rhs": rhs, "rel": rel, "Q": rhs / np.pi ** (2 * b)})
    pars = abs(float(np.mean(E ** 2)) - float(np.sum(coefs ** 2)))
    assert pars < 1e-12 * float(np.mean(E ** 2))
    say("[D1] Theorem 3.11 for f = exp(sin 2 pi x): " + "; ".join(f"beta={r['beta']}: int (f^(b))^2 = {r['lhs']:.6f}, pi^2b sum a^2 theta^2 = {r['rhs']:.6f} (rel {r['rel']:.1e})" for r in ident) + f"; Parseval residual {pars:.1e}")
    xs = np.linspace(0, 1, 241)
    E_s = np.exp(np.sin(2 * np.pi * xs))
    partial = {}
    for Mp in (1, 3, 5, 9):
        partial[str(Mp)] = r4(trig(xs, Mp) @ coefs[:Mp])
    out["D1"] = {"x": r4(xs, 4), "f": r4(E_s), "coef": r4(coefs[:24], 6), "partial": partial, "ident": ident, "pars": pars,
                 "basis": [r4(trig(xs, 5)[:, j]) for j in range(5)],
                 "l2err": {str(Mp): float(np.sum(coefs[Mp:] ** 2)) for Mp in (1, 3, 5, 9)}}

    # D2: Haar system and Problem 3.4. Gram matrices by exact quadrature: Haar functions up to level J are constant on
    # dyadic intervals of length 2^-(J+1), so a midpoint rule on 2^(J+1) points is exact. The trigonometric Gram on an
    # N-point regular grid is exact for frequencies below N/2 by the argument of Lemma 3.13.
    J = 5
    xh = (np.arange(2 ** (J + 1)) + 0.5) / 2 ** (J + 1)
    cols = [np.ones_like(xh)] + [haar(xh, j, k) for j in range(J + 1) for k in range(2 ** j)]
    H = np.column_stack(cols)
    Gh = H.T @ H / xh.size
    haar_err = float(np.abs(Gh - np.eye(Gh.shape[0])).max())
    assert haar_err < 50 * EPS * Gh.shape[0]
    Nt = 4096
    T = trig(np.arange(Nt) / Nt, 201)
    Gt = T.T @ T / Nt
    trig_err = float(np.abs(Gt - np.eye(201)).max())
    assert trig_err < 200 * EPS * Nt
    # the step-like function of block A and its Haar approximations at levels 0..5 (mean on dyadic cells)
    xf = (np.arange(1 << 12) + 0.5) / (1 << 12)
    fh = fA_fn(xf)
    happrox, herr = {}, {}
    for lev in range(0, 7):
        cells = 2 ** lev
        means = fh.reshape(cells, -1).mean(axis=1)
        happrox[str(lev)] = r4(means)
        herr[str(lev)] = float(np.mean((np.repeat(means, fh.size // cells) - fh) ** 2))
    # largest wavelet coefficient by level
    hcoef = {}
    for j in range(0, 7):
        hcoef[str(j)] = [float(np.mean(fh * haar(xf, j, k))) for k in range(2 ** j)]
    # best k-term squared error in the two bases, for f and for a periodic function with the same slope at 0.45
    Nk = 1 << 14
    xk = (np.arange(Nk) + 0.5) / Nk

    def best_k(vals, ks_):
        ch = [vals.mean()]
        for jj in range(int(math.log2(Nk)) - 1):
            mm = vals.reshape(2 ** (jj + 1), -1).mean(axis=1)
            ch += list((mm[0::2] - mm[1::2]) / 2 * 2.0 ** (-jj / 2))
        Fk = np.fft.rfft(vals) / Nk * np.exp(-1j * np.pi * np.arange(Nk // 2 + 1) / Nk)
        cf_ = np.concatenate([[Fk[0].real], math.sqrt(2) * Fk[1:-1].real, -math.sqrt(2) * Fk[1:-1].imag])
        en = float(np.mean(vals ** 2))
        return {name: [float(en - np.sort(np.square(v))[::-1][:k].sum()) for k in ks_] for name, v in (("haar", ch), ("trig", cf_))}
    kst = [4, 8, 16, 32]
    kf = best_k(fA_fn(xk), kst)
    kg = best_k(1.2 * np.tanh(10 * np.sin(2 * np.pi * (xk - 0.45)) / (2 * np.pi)), kst)
    assert all(h < t for h, t in zip(kf["haar"], kf["trig"])) and all(h > t for h, t in zip(kg["haar"], kg["trig"]))
    say("[D2] best k-term squared error, k = 4, 8, 16, 32: f Haar " + ", ".join(f"{v:.5f}" for v in kf["haar"]) + "; f trigonometric " + ", ".join(f"{v:.5f}" for v in kf["trig"])
        + "; periodic near-step Haar " + ", ".join(f"{v:.5f}" for v in kg["haar"]) + "; trigonometric " + ", ".join(f"{v:.1e}" for v in kg["trig"]))
    say(f"[D2] Problem 3.4: Haar system (1 and psi_jk, j <= {J}, {Gh.shape[0]} functions) max|G - I| = {haar_err:.1e}; trigonometric phi_1..phi_201 on 4096 points max|G - I| = {trig_err:.1e}")
    say("[D2] Haar approximation of f_A (mean on 2^J cells), L2 error: " + ", ".join(f"J={k}: {v:.4f}" for k, v in herr.items()))
    out["D2"] = {"haar_err": haar_err, "trig_err": trig_err, "nH": int(Gh.shape[0]), "approx": happrox, "err": herr, "kterm": {"k": kst, "f": kf, "g": kg},
                 "coef": {k: r4(v, 5) for k, v in hcoef.items()}}

    # D3: Lemma 3.13, Gram matrices for n = 32: regular design with M = n - 1 (identity), with M = n (one column of
    # norm 2n), and a uniform random design (not orthogonal).
    n3 = 32
    Pr = trig(np.arange(n3) / n3, n3 - 1)
    Gr = Pr.T @ Pr / n3
    Pn = trig(np.arange(n3) / n3, n3)
    Gn = Pn.T @ Pn / n3
    xr = np.sort(np.random.default_rng(SEED + 4).uniform(0, 1, n3))
    Pu = trig(xr, n3 - 1)
    Gu = Pu.T @ Pu / n3
    lem_err = float(np.abs(Gr - np.eye(n3 - 1)).max())
    assert lem_err < 200 * EPS * n3
    say(f"[D3] Lemma 3.13 n=32: regular M=31 max|G-I| = {lem_err:.1e}; regular M=32 G_32,32 = {Gn[-1,-1]:.3f}; random design max|G-I| = {np.abs(Gu - np.eye(n3-1)).max():.3f}")
    out["D3"] = {"n": n3, "Greg": r4(Gr.ravel(), 3), "Gran": r4(Gu.ravel(), 3), "lem_err": lem_err, "gnn": float(Gn[-1, -1]),
                 "ran_max": float(np.abs(Gu - np.eye(n3 - 1)).max())}

    # D4: the Sobolev families theta_j = 2 s_j j^{-(beta + 1/2)} (1 + log j)^{-0.6}, j >= 2 (theta_1 = 0), truncated at
    # j = 4096. They sit near the edge of the class: a_j^2 theta_j^2 ~ 4 / (j log^1.2 j) is barely summable, and the
    # tail sum_{j>M} theta_j^2 ~ M^{-2 beta} / log^1.2 M decays at nearly the worst rate Lemma 3.14 allows.
    Jmax = 4096
    jj = np.arange(1, Jmax + 1)
    signs = np.random.default_rng(SEED + 5).choice([-1.0, 1.0], size=Jmax)
    fam = {}
    for b in (1, 2):
        th = np.where(jj >= 2, 2.0 * signs * jj.astype(float) ** -(b + 0.5) * (1 + np.log(jj)) ** -0.6, 0.0)
        Qb = float(np.sum(a_weights(Jmax, b) ** 2 * th ** 2))
        tail = np.concatenate([[np.sum(th ** 2)], np.sum(th ** 2) - np.cumsum(th ** 2)])  # tail[M] = sum_{j > M}
        Ms = np.arange(1, 201)
        lhs = tail[Ms]
        rhs = Qb * Ms.astype(float) ** (-2 * b)
        assert np.all(lhs <= rhs * (1 + 1e-12))                    # Lemma 3.14 (3.10)
        fam[b] = {"theta": th, "Q": Qb, "tail": tail}
    # two-dimensional slices of Theta(beta, Q) in the (theta_2, theta_4) plane: a_2 = 2^beta, a_4 = 4^beta
    out["D4"] = {"Q": {str(b): fam[b]["Q"] for b in (1, 2)},
                 "lemma": {str(b): {"M": list(range(1, 101)), "tail": r4(fam[b]["tail"][1:101], 8),
                                    "bound": r4(fam[b]["Q"] * np.arange(1, 101, dtype=float) ** (-2 * b), 8)} for b in (1, 2)},
                 "theta1": r4(fam[1]["theta"][:40], 5), "theta2": r4(fam[2]["theta"][:40], 5)}
    # Problem 3.5: for beta > 1/2, sup |f - S_N| <= sqrt2 sum_{j > N} |theta_j| <= sqrt2 sqrt(Q sum_{j>N} a_j^-2): measured on f_1
    th1 = fam[1]["theta"]
    xs5 = np.linspace(0, 1, 2001)
    B5 = trig(xs5, 400)
    f400 = B5 @ th1[:400]
    sup_rows = []
    for N in (5, 10, 20, 50, 100):
        supd = float(np.abs(B5[:, :N] @ th1[:N] - f400).max())
        l1t = float(np.sum(np.abs(th1[N:400])))
        aw = a_weights(400, 1)[N:]
        cs = float(math.sqrt(np.sum(aw ** 2 * th1[N:400] ** 2) * np.sum(1 / aw ** 2)))
        assert supd <= math.sqrt(2) * l1t + 1e-12 and l1t <= cs + 1e-12
        sup_rows.append({"N": N, "sup": supd, "l1": l1t, "cs": cs})
    say("[3.5] f_1, sup|S_400 - S_N| <= sqrt2 sum_{N<j<=400} |theta_j| <= Cauchy-Schwarz: " + "; ".join(f"N={r['N']}: {r['sup']:.4f} <= {math.sqrt(2)*r['l1']:.4f}" for r in sup_rows))
    out["P35"] = sup_rows

    def f_on(b, x):
        x = np.asarray(x, dtype=float)
        th = fam[b]["theta"]
        val = np.zeros_like(x)
        for s0 in range(0, Jmax, 512):
            val += trig_block(x, s0, min(Jmax, s0 + 512)) @ th[s0:min(Jmax, s0 + 512)]
        return val

    def trig_block(x, a, b):
        B = np.empty((x.size, b - a))
        for c_, j in enumerate(range(a + 1, b + 1)):
            k = j // 2
            if j == 1:
                B[:, c_] = 1.0
            else:
                B[:, c_] = math.sqrt(2) * (np.cos(2 * np.pi * k * x) if j % 2 == 0 else np.sin(2 * np.pi * k * x))
        return B

    def f_grid(b, n):
        """f_beta at the regular design s/n, s = 0..n-1, by one inverse real FFT on a grid of N = max(n, 2 Jmax) points."""
        th = fam[b]["theta"]
        N = max(n, 2 * Jmax)
        Gs = np.zeros(N // 2 + 1, dtype=complex)
        Gs[0] = th[0] * N
        for j in range(2, Jmax + 1):
            k = j // 2
            if j % 2 == 0:
                Gs[k] += th[j - 1] * N / math.sqrt(2)
            else:
                Gs[k] += -1j * th[j - 1] * N / math.sqrt(2)
        full = np.fft.irfft(Gs, N)
        return full[:: N // n]

    def th_pad(b, L):
        th = fam[b]["theta"]
        return th[:L] if L <= Jmax else np.concatenate([th, np.zeros(L - Jmax)])

    def tail_at(b, M):
        return float(fam[b]["tail"][min(M, Jmax)])

    assert [cutoff(2 ** e, 2) for e in (10, 15, 20)] == [4, 8, 16] and [cutoff(2 ** e, 1) for e in (6, 9, 18)] == [4, 8, 64]
    xchk = np.arange(256) / 256
    gchk = float(np.abs(f_grid(1, 256) - f_on(1, xchk)).max())
    assert gchk < 1e3 * EPS * float(np.abs(fam[1]["theta"]).sum()), gchk
    say(f"[D] f_beta on the design by inverse FFT against the direct sum: max gap {gchk:.1e}")

    s3 = 0.5

    def proj_exact(b, n, M):
        """Exact E ||phi_thetahat - f||^2 for the projection estimator on the regular design: bias + alias + variance."""
        th = fam[b]["theta"]
        fx_ = f_grid(b, n)
        cf = trig_coef_fft(fx_)[:M]
        alias = float(np.sum((cf - th_pad(b, M)) ** 2))
        return tail_at(b, M) + alias + s3 ** 2 * M / n, alias, fx_

    # D5: the U-curve in M at n = 512, beta = 1
    n5 = 512
    rng5 = np.random.default_rng(SEED + 6)
    fx5 = f_grid(1, n5)
    Ms5 = list(range(1, 61))
    ucurve = []
    for M in Ms5:
        e, al, _ = proj_exact(1, n5, M)
        ucurve.append({"M": M, "pred": e, "bias": float(fam[1]["tail"][M]), "var": s3 ** 2 * M / n5, "alias": al})
    reps5 = 600
    Y5 = fx5 + s3 * rng5.standard_normal((reps5, n5))
    C5 = trig_coef_fft(Y5)
    for row in ucurve:
        M = row["M"]
        if M in (2, 4, 8, 12, 20, 30, 45, 60):
            err = np.sum((C5[:, :M] - fam[1]["theta"][:M]) ** 2, axis=1) + fam[1]["tail"][M]
            row["mc"], row["se"] = float(err.mean()), float(err.std() / math.sqrt(reps5))
            assert abs(row["mc"] - row["pred"]) < 5 * row["se"], (M, row)
    bestM = min(ucurve, key=lambda r: r["pred"])
    Mth = cutoff(n5, 1)
    xs6 = np.linspace(0, 1, 301)
    y5 = Y5[0]
    fits = {}
    for M in (3, Mth, 40):
        fits[str(M)] = r4(trig(xs6, M) @ C5[0, :M])
    say(f"[D5] n={n5}, beta=1, sigma={s3}: best M = {bestM['M']} (E err {bestM['pred']:.5f}); theorem's M = ceil(n^(1/3)) = {Mth} (E err {ucurve[Mth-1]['pred']:.5f}); MC agrees within 5 s.e. at 8 values of M")
    out["D5"] = {"n": n5, "sigma": s3, "rows": ucurve, "bestM": bestM["M"], "Mth": Mth, "x": r4(xs6, 4),
                 "f": r4(f_on(1, xs6)), "X": r4(np.arange(n5) / n5, 4), "Y": r4(y5, 3), "fits": fits}

    # D6: the rate. M = ceil(n^{1/(2 beta + 1)}), n = 2^6 .. 2^14, beta = 1, 2. Measured mean against the exact prediction;
    # slope of log E err on log n fitted by weighted least squares, against -2 beta / (2 beta + 1).
    rng6 = np.random.default_rng(SEED + 7)
    ns = [2 ** e for e in range(6, 21)]
    rate = {}
    for b in (1, 2):
        rows6 = []
        for n in ns:
            M = cutoff(n, b)
            pred, al, fx_ = proj_exact(b, n, M)
            reps6 = 300
            errs = np.empty(reps6)
            ch = max(1, min(50, 2 ** 22 // n))
            for r in range(0, reps6, ch):
                Yr = fx_ + s3 * rng6.standard_normal((min(ch, reps6 - r), n))
                Cr = trig_coef_fft(Yr)[:, :M]
                errs[r:r + Yr.shape[0]] = np.sum((Cr - th_pad(b, M)) ** 2, axis=1) + tail_at(b, M)
            mc, se = float(errs.mean()), float(errs.std() / math.sqrt(reps6))
            assert abs(mc - pred) < 5 * se, (b, n, mc, pred, se)
            rows6.append({"n": n, "M": M, "mc": mc, "se": se, "pred": pred, "alias": al, "bias": tail_at(b, M)})
        lx = np.log([r["n"] for r in rows6]); ly = np.log([r["mc"] for r in rows6])
        w = np.array([(r["mc"] / r["se"]) ** 2 for r in rows6])
        A_ = np.column_stack([np.ones_like(lx), lx])
        cov = np.linalg.inv(A_.T @ (A_ * w[:, None]))
        coef = cov @ (A_.T @ (w * ly))
        slope, sse = float(coef[1]), float(math.sqrt(cov[1, 1]))
        lp = np.log([r["pred"] for r in rows6])
        slope_pred = float((cov @ (A_.T @ (w * lp)))[1])               # the same weighted fit on the exact values
        assert abs(slope - slope_pred) < 5 * sse + 1e-3, (b, slope, slope_pred, sse)
        tail_sl = float(np.polyfit(lx[-4:], ly[-4:], 1)[0])            # local slope over the last four n
        # the constant: E err / n^{-2b/(2b+1)}
        consts = [r["mc"] * r["n"] ** (2 * b / (2 * b + 1)) for r in rows6]
        rate[str(b)] = {"rows": rows6, "slope": slope, "sse": sse, "slope_pred": slope_pred, "tail_slope": tail_sl, "theory": -2 * b / (2 * b + 1),
                        "Q": fam[b]["Q"], "const": [float(c_) for c_ in consts]}
        say(f"[D6] beta={b}: fitted slope {slope:.3f} +- {sse:.3f} (exact formula, same fit: {slope_pred:.3f}; theory {-2*b/(2*b+1):.3f}; over the last four n {tail_sl:.3f}); "
            f"E err * n^(2b/(2b+1)) from {consts[0]:.3f} to {consts[-1]:.3f}")
    # What the fitted slope depends on. Bias tail + sigma^2 M / n in closed form (aliasing left out: below 1e-7 of the total at these M):
    # (i) the same fit without the factor (1 + log j)^-0.6; (ii) M not rounded up; (iii) sizes far beyond the simulation.
    Jb = 1 << 22
    jb = np.arange(1, Jb + 1, dtype=float)
    for b in (1, 2):
        e_ = 2 * b / (2 * b + 1)

        def tail_of(cexp, cut):
            t2 = np.where((jb >= 2) & (jb <= cut), 4 * jb ** -(2 * b + 1.0) * (1 + np.log(jb)) ** (-2 * cexp), 0.0)
            return np.append(np.cumsum(t2[::-1])[::-1][1:], 0.0)                    # entry M - 1 is the tail beyond M

        def total(tl_, nn, ceil=True):
            m_ = nn ** (1 / (2 * b + 1))
            if ceil:
                Mi = np.array([cutoff(v, b) for v in nn])
                return tl_[Mi - 1] + s3 ** 2 * Mi / nn
            lo = np.floor(m_).astype(int); fr = m_ - lo
            return np.exp((1 - fr) * np.log(tl_[lo - 1]) + fr * np.log(tl_[lo])) + s3 ** 2 * m_ / nn
        nn = np.array(ns, dtype=float)
        t_log, t_nolog = tail_of(0.6, Jmax), tail_of(0.0, Jmax)
        ours = total(t_log, nn)
        assert np.allclose(ours, [r["pred"] for r in rate[str(b)]["rows"]], rtol=2e-3, atol=0)
        sl_ = lambda y_, x_: float(np.polyfit(np.log(x_), np.log(y_), 1)[0])
        far = 2.0 ** np.arange(20, 51)
        t_far = tail_of(0.6, Jb)
        smooth = total(t_log, nn, ceil=False) * nn ** e_
        d_ = np.diff(smooth)
        rate[str(b)].update({"slope_nolog": sl_(total(t_nolog, nn), nn), "slope_far": sl_(total(t_far, far[20:]), far[20:]),
                             "slope_mid": sl_(total(t_far, far[:21]), far[:21])})
        turns = int(np.sum(np.sign(d_[1:]) != np.sign(d_[:-1]))); cs_ = np.diff(rate[str(b)]["const"])
        turns_c = int(np.sum(np.sign(cs_[1:]) != np.sign(cs_[:-1])))
        assert turns < turns_c
        rate[str(b)].update({"turns_smooth": turns, "turns_ceil": turns_c})
        say(f"[D6] beta={b}: unweighted slope of bias + variance over the same n: {sl_(ours, nn):.3f}; without the log factor {rate[str(b)]['slope_nolog']:.3f}; "
            f"n = 2^20..2^40 {rate[str(b)]['slope_mid']:.3f}, n = 2^40..2^50 {rate[str(b)]['slope_far']:.3f} (theory {-e_:.3f}); "
            f"direction changes of the rescaled error {turns_c}, {turns} when M is not rounded up")
    out["D6"] = rate

    # D7: adaptive estimation (Corollary 3.16). Truth f_beta; estimators over R^{n-1}: hard (BIC) and soft (Lasso)
    # thresholding at the universal tau = sigma sqrt(2 log n / n) and at the book's (3.5) (alpha = 1/2) and (3.6) (delta = 0.05),
    # against the projection estimator that knows beta and one that assumes the other beta.
    rng7 = np.random.default_rng(SEED + 8)
    adapt = {}
    for b in (1, 2):
        other = 3 - b
        rows7 = []
        for n in ns:
            fx_ = f_grid(b, n)
            th = fam[b]["theta"]
            Mk = cutoff(n, b)
            Mw = cutoff(n, other)
            tu = s3 * math.sqrt(2 * math.log(n) / n)
            tb = math.sqrt(16 * s3 ** 2 * math.log(6 * math.e * (n - 1)) / (0.5 * n))
            tl = (8 * s3 * math.sqrt(2 * math.log(2 * (n - 1)) / n) + 8 * s3 * math.sqrt(2 * math.log(20) / n)) / 2
            reps7 = 200
            acc = {k: [] for k in ("known", "wrong", "hard", "soft", "hard_book", "soft_book")}
            thn = th_pad(b, n - 1)
            tail_n = tail_at(b, n - 1)
            ch = max(1, min(50, 2 ** 22 // n))
            for r in range(0, reps7, ch):
                Yr = fx_ + s3 * rng7.standard_normal((min(ch, reps7 - r), n))
                Cr = trig_coef_fft(Yr)
                def err(est, M=None):
                    if M is not None:
                        return np.sum((est[:, :M] - th_pad(b, M)) ** 2, axis=1) + tail_at(b, M)
                    return np.sum((est - thn) ** 2, axis=1) + tail_n
                acc["known"] += err(Cr, Mk).tolist()
                acc["wrong"] += err(Cr, Mw).tolist()
                acc["hard"] += err(hard(Cr, tu)).tolist()
                acc["soft"] += err(soft(Cr, tu)).tolist()
                acc["hard_book"] += err(hard(Cr, tb)).tolist()
                acc["soft_book"] += err(soft(Cr, tl)).tolist()
            row = {"n": n, "Mk": Mk, "Mw": Mw, "tu": tu, "tb": tb, "tl": tl}
            for k, v in acc.items():
                v = np.array(v)
                row[k] = float(v.mean()); row[k + "_se"] = float(v.std() / math.sqrt(v.size))
            rows7.append(row)
        sl = {}
        for k in ("known", "wrong", "hard", "soft", "hard_book", "soft_book"):
            lx = np.log([r["n"] for r in rows7]); ly = np.log([r[k] for r in rows7])
            sl[k] = float(np.polyfit(lx[4:], ly[4:], 1)[0])                 # n = 2^10 .. 2^20
        adapt[str(b)] = {"rows": rows7, "slopes": sl, "theory": -2 * b / (2 * b + 1)}
        last = rows7[-1]
        say(f"[D7] truth beta={b}: at n={last['n']}: known-beta projection {last['known']:.2e}, wrong-beta {last['wrong']:.2e}, "
            f"hard tau_u {last['hard']:.2e}, soft tau_u {last['soft']:.2e}, hard book tau {last['hard_book']:.2e}, soft book tau {last['soft_book']:.2e}; "
            "slopes over n = 2^10..2^20: " + ", ".join(f"{k} {v:.3f}" for k, v in sl.items()))
        # adaptivity: at the universal tau the ratio to the known-beta projection stays below the log factor of Corollary 3.16
        e7 = 2 * b / (2 * b + 1)
        assert all(r["hard"] <= math.log(r["n"]) ** e7 * r["known"] for r in rows7)
        nl = np.array([r["n"] for r in rows7][4:], dtype=float)
        adapt[str(b)]["slope_log"] = float(np.polyfit(np.log(nl), np.log((np.log(nl) / nl) ** e7), 1)[0])
        ahead = [r["n"] for r in rows7 if r["hard"] + 3 * math.hypot(r["hard_se"], r["wrong_se"]) < r["wrong"]]
        behind = [r["n"] for r in rows7 if r["hard"] - 3 * math.hypot(r["hard_se"], r["wrong_se"]) > r["wrong"]]
        adapt[str(b)].update({"ahead": ahead, "behind": behind})
        say(f"[D7] truth beta={b}: ratios to the known-beta projection at n={last['n']}: hard {last['hard'] / last['known']:.2f}, wrong beta {last['wrong'] / last['known']:.2f}, "
            f"(log n)^{e7:.3f} = {math.log(last['n']) ** e7:.2f}; slope of (log n/n)^{e7:.3f} over n = 2^10..2^20: {adapt[str(b)]['slope_log']:.3f}; "
            f"hard below wrong-beta by 3 s.e. at n = {ahead}, above by 3 s.e. at n = {behind}")
    # one sample of hard thresholding at n = 1024, beta = 1, for the coefficient picture
    n8 = 1024
    fx8 = f_grid(1, n8)
    Y8 = fx8 + s3 * np.random.default_rng(SEED + 9).standard_normal(n8)
    C8 = trig_coef_fft(Y8)
    tu8 = s3 * math.sqrt(2 * math.log(n8) / n8)
    kept = np.nonzero(np.abs(C8) > tu8)[0] + 1
    say(f"[D7] one sample n={n8}, beta=1: hard thresholding at tau_u = {tu8:.4f} keeps j = {kept.tolist()}")
    out["D7"] = adapt
    out["D7pic"] = {"n": n8, "tau": tu8, "y": r4(C8[:60], 5), "theta": r4(fam[1]["theta"][:60], 5), "kept": kept.tolist(),
                    "Mk": cutoff(n8, 1)}

    # ---------------------------------------------------------------- write
    import numpy, scipy, sklearn
    out["env"] = {"python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__,
                  "sklearn": sklearn.__version__, "machine": "MacBook (Apple silicon, macOS), run " + str(date.today())}
    say(f"[env] numpy {numpy.__version__}, scipy {scipy.__version__}, scikit-learn {sklearn.__version__}")
    D = HERE / "data"
    D.mkdir(exist_ok=True)
    (D / "ch03-misspec.json").write_text(json.dumps(out, indent=1))
    (D / f"ch03-misspec-{date.today()}.txt").write_text("\n".join(LOG) + "\n")
    js = "/* Generated by checks/ch03_misspec.py. Do not edit. */\nwindow.CH03 = " + json.dumps(out, separators=(",", ":")) + ";\n"
    (HERE / "assets" / "ch03-data.js").write_text(js)
    say(f"ok: wrote data/ch03-misspec.json and assets/ch03-data.js ({len(js):,} bytes)")


if __name__ == "__main__":
    main()
