#!/usr/bin/env python3
"""Every number on the Chapter 1 page (ch01.html, sub-Gaussian random variables) of the Rigollet HDS companion.

    .venv/bin/python books/rigollet-hds/checks/ch01_subgauss.py

The notes have no data and no code. Each block below predicts a number by hand (an exact formula, or the
inequality the notes prove) and measures it, by exact numerical integration where the law is known and by
seeded Monte Carlo otherwise, with tolerances sized to the quadrature or Monte Carlo error. It writes
data/ch01-subgauss.json, a dated log data/ch01-subgauss-<date>.txt, and assets/ch01-data.js (window.CH01).
"""
import itertools
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
from scipy import integrate, optimize, stats
from scipy.special import gamma, gammaln

HERE = Path(__file__).resolve().parent.parent
SEED = 20261210
LOG = []
out = {}
norm = stats.norm


def say(*a):
    s = " ".join(str(x) for x in a)
    LOG.append(s)
    print(s)


def mc_se(p, n):
    return math.sqrt(max(p * (1 - p), 1e-300) / n)


def r(x, d=6):
    return float(round(float(x), d))


def main():
    rng = np.random.default_rng(SEED)

    # ------------------------------------------------------------ 1. Figure 1.1: mass within k sigma
    within = [float(norm.cdf(k) - norm.cdf(-k)) for k in (1, 2, 3)]
    say(f"[1] P(|X - mu| <= k sigma), k = 1, 2, 3: {[round(w, 5) for w in within]}")
    assert abs(within[2] - 0.9973) < 1e-4            # the notes: ~0.997
    out["fig11"] = {"within": within}

    # ------------------------------------------------------------ 2. Proposition 1.1 (Mills)
    ts = np.linspace(0.25, 5, 96)
    exact = norm.sf(ts)
    bound = norm.pdf(ts) / ts
    assert np.all(bound >= exact)
    rows = []
    for t in (0.5, 1, 2, 3, 4):
        e, b = float(norm.sf(t)), float(norm.pdf(t) / t)
        rows.append({"t": t, "exact": e, "bound": b, "ratio": b / e})
    say("[2] Mills: " + ", ".join(f"t={q['t']}: exact {q['exact']:.3e}, bound {q['bound']:.3e}, ratio {q['ratio']:.3f}" for q in rows))
    # the ratio bound/exact -> 1 like 1 + 1/t^2 (asymptotic series); check at t = 4 within 1/t^4 terms
    assert abs(rows[-1]["ratio"] - (1 + 1 / 16)) < 3 / 4 ** 4
    # The notes print the bound for N(mu, sigma^2) as e^{-t^2/(2 sigma^2)}/(t sqrt(2 pi)), without the factor sigma: false for sigma = 2, t = 4.
    sg2, tq2 = 2.0, 4.0
    m_exact = float(norm.sf(tq2 / sg2))
    m_print = math.exp(-tq2 ** 2 / (2 * sg2 ** 2)) / (tq2 * math.sqrt(2 * math.pi))
    assert m_print < m_exact < sg2 * m_print
    say(f"    sigma = 2, t = 4: exact {m_exact:.5f}; bound as printed (no sigma) {m_print:.5f}; with the factor sigma {sg2 * m_print:.5f}")
    out["mills"] = {"rows": rows, "sigma2": {"exact": m_exact, "printed": m_print, "fixed": sg2 * m_print}, "two_sided_t2": float(math.sqrt(2 / math.pi) * math.exp(-2) / 2),
                    "two_sided_exact_t2": float(2 * norm.sf(2))}

    # ------------------------------------------------------------ 3. Gaussian MGF by Monte Carlo
    nmc = 2_000_000
    z = rng.standard_normal(nmc)
    mgf = []
    for s in (0.5, 1.0, 1.5):
        v = np.exp(s * z)
        m, se = float(v.mean()), float(v.std() / math.sqrt(nmc))
        th = math.exp(s * s / 2)
        assert abs(m - th) < 5 * se, (s, m, th, se)
        mgf.append({"s": s, "mc": m, "se": se, "exact": th})
    say("[3] MGF E exp(sZ): " + ", ".join(f"s={q['s']}: {q['mc']:.4f} +- {q['se']:.4f} vs {q['exact']:.4f}" for q in mgf))
    out["mgf"] = {"rows": mgf, "n": nmc}

    # ------------------------------------------------------------ 4. Figure 1.2: interval widths
    dl = np.linspace(0.002, 0.2, 100)
    w_exact = 2 * norm.ppf(1 - dl / 2)
    w_11 = 2 * np.sqrt(2 * np.log(2 / dl))
    w_fig = 2 * np.sqrt(2 * np.log(1 / dl))
    assert np.all(w_11 > w_exact) and np.all(w_fig > w_exact)
    pick = {}
    for d0 in (0.002, 0.01, 0.05, 0.1, 0.2):
        pick[str(d0)] = {"exact": float(2 * norm.ppf(1 - d0 / 2)), "eq11": float(2 * math.sqrt(2 * math.log(2 / d0))),
                         "fig": float(2 * math.sqrt(2 * math.log(1 / d0))),
                         "cover11": float(1 - 2 * norm.sf(math.sqrt(2 * math.log(2 / d0))))}
    say("[4] widths (sigma = 1, n = 1): " + "; ".join(f"delta={k}: exact {v['exact']:.3f}, (1.1) {v['eq11']:.3f}, "
                                                     f"2 sqrt(2 log 1/delta) {v['fig']:.3f}, coverage of (1.1) {v['cover11']:.5f}" for k, v in pick.items()))
    # Monte Carlo coverage of (1.1) at delta = 0.05, n = 10, sigma = 1
    nrep, nn = 400_000, 10
    xb = rng.standard_normal((nrep, nn)).mean(1)
    half = math.sqrt(2 * math.log(2 / 0.05) / nn)
    cov = float(np.mean(np.abs(xb) <= half))
    assert abs(cov - pick["0.05"]["cover11"]) < 5 * mc_se(cov, nrep)
    say(f"    Monte Carlo coverage of (1.1) at delta = 0.05, n = 10: {cov:.5f} (exact {pick['0.05']['cover11']:.5f})")
    out["fig12"] = {"delta": dl.round(5).tolist(), "exact": w_exact.round(5).tolist(), "eq11": w_11.round(5).tolist(),
                    "fig": w_fig.round(5).tolist(), "pick": pick, "cov_mc": cov, "cov_n": nn, "cov_reps": nrep}

    # ------------------------------------------------------------ 5. Lemma 1.3 (Chernoff) on three subG(1) laws
    sg = np.linspace(-4, 4, 801)
    a3 = math.sqrt(3)
    mg_rad = np.cosh(sg)
    mg_uni = np.where(np.abs(sg) < 1e-9, 1.0, np.sinh(a3 * sg) / (a3 * sg + 1e-300))
    env = np.exp(sg ** 2 / 2)
    assert np.all(mg_rad <= env * (1 + 1e-12)) and np.all(mg_uni <= env * (1 + 1e-12))
    t0 = 2.0
    s_star = t0  # argmin of s^2/2 - s t for sigma = 1
    tg = np.linspace(0, 4, 161)
    tails = {"gauss": norm.sf(tg).tolist(), "rad": np.where(tg < 1, 0.5, 0.0).tolist(),
             "uni": np.clip((a3 - tg) / (2 * a3), 0, None).tolist(), "env": np.exp(-tg ** 2 / 2).tolist()}
    for k in ("gauss", "rad", "uni"):
        assert np.all(np.array(tails[k]) <= np.array(tails["env"]) + 1e-15), k
    say(f"[5] Chernoff at t = 2: min_s exp(s^2/2 - 2s) = {math.exp(-2):.4f} at s = {s_star}; P(Z > 2) = {norm.sf(2):.4f}")
    out["chernoff"] = {"t": t0, "sstar": s_star, "bound": math.exp(-2), "gauss": float(norm.sf(2)),
                       "uni": float(max(0.0, (a3 - 2) / (2 * a3))), "rad": 0.0,
                       "tg": tg.round(4).tolist(), "tails": {k: [r(v, 8) for v in vv] for k, vv in tails.items()}}

    # ------------------------------------------------------------ 6. Lemmas 1.4 and 1.5: moments and the MGF back
    ks = list(range(1, 13))
    gm = [float(math.exp((k / 2 * math.log(2) + gammaln((k + 1) / 2) - 0.5 * math.log(math.pi)) / k)) for k in ks]
    lb = [float(math.exp((k / 2 * math.log(2) + math.log(k) + gammaln(k / 2)) / k)) for k in ks]
    sb = [float(math.exp(1 / math.e) * math.sqrt(k)) if k >= 2 else None for k in ks]
    um = [float(a3 / (k + 1) ** (1 / k)) for k in ks]
    for i, k in enumerate(ks):
        assert gm[i] <= lb[i] + 1e-12 and um[i] <= lb[i] and 1.0 <= lb[i]
        if k >= 2:
            assert lb[i] <= sb[i] + 1e-12
    assert abs(lb[0] - math.sqrt(2 * math.pi)) < 1e-12
    gap = [l / g for l, g in zip(lb, gm)]                  # Lemma 1.4 over the Gaussian moment norm
    kb = 1000
    gap_1000 = math.exp((math.log(kb) + gammaln(kb / 2) + 0.5 * math.log(math.pi) - gammaln((kb + 1) / 2)) / kb)
    assert all(a > b for a, b in zip(gap, gap[1:])) and 1 < gap_1000 < 1.005
    # The law that meets (1.3) with equality: symmetric W with P(|W| > t) = min(1, 2 exp(-t^2/2)).
    t1 = math.sqrt(2 * math.log(2))      # where 2 exp(-t^2/2) = 1

    def mgf_w(s):
        # E cosh(sW) = integral of cosh(st) dens(t) dt, dens = 2 t exp(-t^2/2) on t > t1, atom-free
        f = lambda t: t * (math.exp(s * t - t * t / 2) + math.exp(-s * t - t * t / 2))
        v, err = integrate.quad(f, t1, 60, points=[max(s, t1 + 1e-9)], limit=200)
        return v
    total = mgf_w(0.0)
    assert abs(total - 1) < 1e-9
    srow = []
    for s in (0.25, 0.5, 1.0, 1.5, 2.0):
        m = mgf_w(s)
        srow.append({"s": s, "mgf": m, "c": math.log(m) / s ** 2, "env4": math.exp(4 * s * s), "env05": math.exp(s * s / 2)})
        assert m <= math.exp(4 * s * s)
    sgrid = np.linspace(0.02, 2.5, 125)
    cgrid = [math.log(mgf_w(s)) / s ** 2 for s in sgrid]
    cmax = float(max(cgrid))
    # sup over s > 0 is the limit at 0, var(W)/2 = 1 + log 2: every value on the grid, and further out, is below it
    clim = 1 + math.log(2)
    assert cmax < clim and clim - cmax < 1e-3
    assert all(math.log(mgf_w(s)) / s ** 2 < clim for s in np.linspace(2.5, 12, 39))
    assert abs(2 * integrate.quad(lambda t: t * 2 * math.exp(-t * t / 2), t1, 60)[0] + t1 ** 2 - 2 * clim) < 1e-9
    say(f"[6] Lemma 1.4 bound at k = 1: {lb[0]:.4f} = sqrt(2 pi); Gaussian moment norms {[round(g, 3) for g in gm[:6]]}...")
    say(f"    Lemma 1.4 over the Gaussian norm: {gap[0]:.3f} at k = 1, {gap[-1]:.3f} at k = 12, {gap_1000:.3f} at k = 1000")
    say(f"    Lemma 1.5 on the extremal law W: log E e^(sW) / s^2 peaks at {cmax:.3f} (bound 4, Gaussian 0.5)")
    # Lemma 1.5 needs E X = 0: X = Bernoulli(1/2) on {0, 1} meets (1.3) with sigma^2 = 1/(2 log 2)
    sig2 = 1 / (2 * math.log(2))
    tt = np.linspace(1e-6, 0.999999, 2000)
    assert np.all(0.5 <= np.exp(-tt ** 2 / (2 * sig2)) + 1e-12)
    sx = 0.01
    lhs, rhs = (1 + math.exp(sx)) / 2, math.exp(4 * sig2 * sx * sx)
    assert lhs > rhs
    say(f"    counterexample without E X = 0: Bernoulli(1/2), sigma^2 = {sig2:.4f}, s = {sx}: E e^(sX) = {lhs:.6f} > e^(4 sigma^2 s^2) = {rhs:.6f}")
    out["moments"] = {"k": ks, "gauss": gm, "lemma": lb, "simple": sb, "uni": um, "rad": [1.0] * len(ks),
                      "srow": srow, "sgrid": sgrid.round(4).tolist(), "cgrid": [r(c, 5) for c in cgrid], "cmax": cmax, "clim": clim, "gap": gap,
                      "bern": {"sig2": sig2, "s": sx, "lhs": lhs, "rhs": rhs}}

    # ------------------------------------------------------------ 7. Theorem 1.6 / Corollary 1.7: weighted sums
    n7 = 20
    a = np.arange(1, n7 + 1, dtype=float)
    a = a / np.linalg.norm(a)
    reps7 = 1_000_000
    S = np.zeros(reps7)
    for i in range(n7):
        S += a[i] * (2 * rng.integers(0, 2, reps7) - 1)
    tq = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    srows = []
    for t in tq:
        p = float(np.mean(S > t))
        b = math.exp(-t * t / 2)
        assert p <= b + 5 * mc_se(p, reps7)
        srows.append({"t": t, "mc": p, "bound": b, "gauss": float(norm.sf(t))})
    # S |i| lives on the even integers -210, ..., 210 (|i| = sqrt(2870)): bins of width 6 with odd edges hold three atoms each,
    # so the bars show the law and not a beat between bins and lattice
    edges = np.arange(-213, 214, 6) / math.sqrt(2870)
    hist, edges = np.histogram(S, bins=edges, density=True)
    assert abs(float(np.sum(hist * np.diff(edges))) - 1) < 1e-12
    say("[7] Rademacher sum with |a|_2 = 1, n = 20: " + ", ".join(f"t={q['t']}: {q['mc']:.4g} <= {q['bound']:.4g}" for q in srows))
    # averages: X-bar of n Rademachers, P(X-bar > t) vs exp(-n t^2/2), exact binomial
    avg = []
    for nn in (10, 40, 160):
        for t in (0.2, 0.4):
            kmin = math.floor(nn * (1 + t) / 2) + 1     # X-bar > t <=> #heads > n(1+t)/2
            p = float(stats.binom.sf(kmin - 1, nn, 0.5))
            b = math.exp(-nn * t * t / 2)
            assert p <= b
            avg.append({"n": nn, "t": t, "exact": p, "bound": b})
    out["sums"] = {"n": n7, "a": a.round(5).tolist(), "rows": srows, "hist": hist.round(5).tolist(),
                   "edges": edges.round(4).tolist(), "reps": reps7, "avg": avg}

    # ------------------------------------------------------------ 8. Hoeffding's lemma and inequality
    p8 = 0.2
    ss = np.linspace(-8, 8, 321)
    psi = np.log((1 - p8) * np.exp(-p8 * ss) + p8 * np.exp((1 - p8) * ss))
    assert np.all(psi <= ss ** 2 / 8 + 1e-12)
    # psi''(s) = variance of X under the tilted law; tilted P(X = 1 - p) = q(s)
    q = p8 * np.exp(ss) / (1 - p8 + p8 * np.exp(ss))
    var_t = q * (1 - q)
    assert np.all(var_t <= 0.25 + 1e-15)
    s_half = float(math.log((1 - p8) / p8))      # tilt at which q = 1/2, the variance peaks at 1/4
    # cosh(s) <= e^{s^2/2}, and 1/2 is the best constant: log cosh(s)/s^2 -> 1/2 at 0
    sm = np.linspace(0.01, 5, 500)
    ratio = np.log(np.cosh(sm)) / sm ** 2
    assert ratio.max() <= 0.5 and ratio[0] > 0.4999
    # Hoeffding vs exact binomial for Bernoulli(0.1) means, n = 100
    n8, pb = 100, 0.1
    hr = []
    for t in (0.05, 0.1, 0.15, 0.2):
        kmin = math.floor(n8 * (pb + t)) + 1
        ex = float(stats.binom.sf(kmin - 1, n8, pb))
        ho = math.exp(-2 * n8 * t * t)
        ga = math.exp(-n8 * t * t / (2 * pb * (1 - pb)))   # the Gaussian-type tail with the true variance
        assert ex <= ho
        hr.append({"t": t, "exact": ex, "hoeff": ho, "gauss_var": ga})
    say("[8] Hoeffding, n = 100, Bernoulli(0.1): " + ", ".join(f"t={q['t']}: exact {q['exact']:.3e}, Hoeffding {q['hoeff']:.3e}" for q in hr))
    out["hoeff"] = {"p": p8, "s": ss.round(3).tolist(), "psi": psi.round(5).tolist(), "var": var_t.round(5).tolist(),
                    "s_half": s_half, "cosh_ratio_max": float(ratio.max()), "n": n8, "pb": pb, "rows": hr}

    # ------------------------------------------------------------ 9. sub-exponential: Laplace and chi-square
    # Laplace(1): MGF 1/(1 - s^2), |s| < 1. Smallest lambda with 1/(1-s^2) <= exp(s^2 lambda^2/2) on |s| <= 1/lambda.
    def lap_ok(lam):
        s = np.linspace(1e-6, 1 / lam, 4000)
        return bool(np.all(-np.log1p(-s ** 2) <= s ** 2 * lam ** 2 / 2 + 1e-15))
    lo, hi = 1.0, 3.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if lap_ok(mid) else (mid, hi)
    lam_lap = hi
    lam_lap_formula = 1 / math.sqrt(1 - math.exp(-0.5))
    assert abs(lam_lap - lam_lap_formula) < 1e-6 and lap_ok(2.0)
    s9 = np.linspace(-0.5, 0.5, 201)
    assert np.all(1 / (1 - s9 ** 2) <= np.exp(2 * s9 ** 2))

    # chi-square minus one: Z = X^2 - 1, MGF e^{-s}/sqrt(1-2s), s < 1/2. Smallest lambda with subE(lambda).
    def chi_ok(lam):
        s = np.concatenate([np.linspace(-1 / lam, -1e-6, 3000), np.linspace(1e-6, min(1 / lam, 0.4999999), 3000)])
        lhs = -s - 0.5 * np.log1p(-2 * s)
        return bool(np.all(lhs <= s ** 2 * lam ** 2 / 2 + 1e-15))
    lo, hi = 1.0, 16.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if chi_ok(mid) else (mid, hi)
    lam_chi = hi
    assert chi_ok(16.0) and lam_chi < 16
    say(f"[9] smallest subE parameter: Laplace(1) {lam_lap:.4f} (closed form 1/sqrt(1 - e^(-1/2)) = {lam_lap_formula:.4f}); "
        f"chi^2_1 - 1: {lam_chi:.4f} (Lemma 1.12 gives 16)")
    out["subexp"] = {"lam_lap": lam_lap, "lam_chi": lam_chi, "lemma112": 16.0}

    # ------------------------------------------------------------ 10. Bernstein for Laplace averages (exact tails)
    n10, lam10 = 10, 2.0     # Laplace(1) is subE(2): checked above (lap_ok(2))

    def lap_sum_sf(x, n):
        # S = G1 - G2 with G1, G2 ~ Gamma(n, 1) independent
        f = lambda g: stats.gamma.pdf(g, n) * stats.gamma.sf(x + g, n)
        v, _ = integrate.quad(f, 0, np.inf, limit=400, epsabs=0, epsrel=1e-10)
        return v

    def lap_sum_sf_closed(x, n):
        # the same tail as a finite sum: P(G1 > x + G2) = E e^{-(x+G2)} sum_{j<n} (x+G2)^j / j!
        return math.exp(-x) * sum(math.comb(j, i) * x ** (j - i) * math.gamma(n + i) / (math.gamma(n) * 2 ** (n + i)) / math.factorial(j)
                                  for j in range(n) for i in range(j + 1))
    tb = np.linspace(0.05, 7, 140)
    ex10 = np.array([lap_sum_sf(n10 * t, n10) for t in tb])
    bern = np.exp(-n10 / 2 * np.minimum(tb ** 2 / lam10 ** 2, tb / lam10))
    gaus = np.exp(-n10 * tb ** 2 / (2 * 2.0))    # Gaussian tail with the true variance 2
    assert np.all(ex10 <= bern)
    assert max(abs(lap_sum_sf_closed(n10 * t, n10) / e - 1) for t, e in zip(tb, ex10)) < 1e-8
    # the parabola of Theorem 1.13 continued past t = lambda: a bound only up to the point where it meets the exact tail
    cross = float(optimize.brentq(lambda t: math.log(lap_sum_sf_closed(n10 * t, n10)) + n10 * t * t / (2 * lam10 ** 2), 2, 12))
    cross_g = float(optimize.brentq(lambda t: math.log(lap_sum_sf_closed(n10 * t, n10)) + n10 * t * t / 4, 1.2, 6))
    say(f"[10] the parabola e^(-n t^2/8), continued past t = 2, falls below the exact tail at t = {cross:.3f}; e^(-n t^2/4) at t = {cross_g:.3f}")
    # Monte Carlo check of the exact tail at t = 1
    reps10 = 400_000
    L = rng.laplace(size=(reps10, n10)).mean(1)
    p1 = float(np.mean(L > 1.0))
    e1 = lap_sum_sf(n10 * 1.0, n10)
    assert abs(p1 - e1) < 5 * mc_se(e1, reps10)
    say(f"[10] Laplace mean, n = 10: P(X-bar > 1) exact {e1:.4e}, MC {p1:.4e}; at t = 4 exact {lap_sum_sf(40, 10):.3e}, "
        f"Bernstein {math.exp(-5 * min(4, 2)):.3e}, Gaussian-variance tail {math.exp(-10 * 16 / 4):.3e}")
    out["bern"] = {"n": n10, "lam": lam10, "t": tb.round(4).tolist(), "exact": [float(v) for v in ex10],
                   "bound": [float(v) for v in bern], "gauss": [float(v) for v in gaus], "mc1": p1, "ex1": e1, "cross": cross, "cross_g": cross_g, "reps": reps10,
                   "t4": {"exact": lap_sum_sf(40, 10), "bern": math.exp(-10), "gauss": math.exp(-40)}}

    # ------------------------------------------------------------ 11. Theorem 1.14: Gaussian maxima
    def emax(N):
        f = lambda x: x * N * norm.pdf(x) * math.exp((N - 1) * norm.logcdf(x))
        v, _ = integrate.quad(f, -12, 12, points=[0, math.sqrt(2 * math.log(N))], limit=400)
        return v

    def emaxabs(N):
        f = lambda x: -math.expm1(N * math.log1p(-2 * norm.sf(x)))
        v, _ = integrate.quad(f, 0, 14, points=[math.sqrt(2 * math.log(2 * N))], limit=400)
        return v
    Ns = [2 ** j for j in range(1, 21)]
    em = [emax(N) for N in Ns]
    ea = [emaxabs(N) for N in Ns]
    b1 = [math.sqrt(2 * math.log(N)) for N in Ns]
    b2 = [math.sqrt(2 * math.log(2 * N)) for N in Ns]
    for i in range(len(Ns)):
        assert em[i] <= b1[i] and ea[i] <= b2[i]
    assert abs(emax(2) - 1 / math.sqrt(math.pi)) < 1e-9          # E max of two = 1/sqrt(pi)
    # Monte Carlo at N = 1024 (independent) and equicorrelated rho = 0.5
    reps11, N11 = 20_000, 1024
    Zm = rng.standard_normal((reps11, N11))
    mi = Zm.max(1)
    mc_ind = float(mi.mean()); se_ind = float(mi.std() / math.sqrt(reps11))
    assert abs(mc_ind - emax(N11)) < 5 * se_ind
    z0 = rng.standard_normal(reps11)
    rho = 0.5
    mr = math.sqrt(rho) * z0 + math.sqrt(1 - rho) * mi
    mc_rho = float(mr.mean()); se_rho = float(mr.std() / math.sqrt(reps11))
    assert abs(mc_rho - math.sqrt(1 - rho) * emax(N11)) < 5 * se_rho
    # dependence can also raise the maximum: X_2 = -X_1 has E max = E|X_1| = sqrt(2/pi) > 1/sqrt(pi)
    e_anti = float(integrate.quad(lambda x: abs(x) * norm.pdf(x), -12, 12, points=[0])[0])
    assert abs(e_anti - math.sqrt(2 / math.pi)) < 1e-9 and em[0] < e_anti < b1[0]
    say(f"[11] N = 2: E max is {em[0]:.4f} for independent X_1, X_2, {e_anti:.4f} for X_2 = -X_1; bound {b1[0]:.4f}")
    # tail: P(max > t) vs N exp(-t^2/2), N = 100
    tm = np.linspace(2, 5, 61)
    tail_ex = 1 - norm.cdf(tm) ** 100
    tail_b = np.minimum(1.0, 100 * np.exp(-tm ** 2 / 2))
    assert np.all(tail_ex <= tail_b)
    i1k = Ns.index(1024)
    say(f"[11] E max of N iid N(0,1): N=2: {em[0]:.4f} (1/sqrt(pi)); N=1024: {em[i1k]:.4f} vs sqrt(2 log N) {b1[i1k]:.4f}; "
        f"N=2^20: {em[-1]:.4f} vs {b1[-1]:.4f} (ratio {em[-1]/b1[-1]:.3f}); MC N=1024: {mc_ind:.4f} +- {se_ind:.4f}; rho=0.5: {mc_rho:.4f}")
    out["max"] = {"N": Ns, "emax": em, "emaxabs": ea, "b1": b1, "b2": b2, "mc_ind": mc_ind, "se_ind": se_ind, "mc_rho": mc_rho,
                  "se_rho": se_rho, "rho": rho, "anti": e_anti, "N11": N11, "reps": reps11, "tm": tm.round(3).tolist(),
                  "tail_ex": [float(v) for v in tail_ex], "tail_b": [float(v) for v in tail_b]}

    # ------------------------------------------------------------ 12. Lemma 1.15 / Theorem 1.16: the l1 ball
    # In 2D: a random direction c and the vertex of B1 where c^T x peaks; in d dims max over B1 = |X|_inf.
    c2 = np.array([0.83, 0.42])
    verts = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=float)
    vbest = int(np.argmax(verts @ c2))
    # check on a fine sample of B1 that no interior point beats the vertex
    U = rng.uniform(-1, 1, (200_000, 2))
    U = U[np.abs(U).sum(1) <= 1]
    assert (U @ c2).max() <= (verts @ c2).max() + 1e-12
    ds = [2, 10, 100, 1000, 10000]
    l1rows = []
    for d in ds:
        reps = max(2000, 2_000_000 // d)
        X = rng.standard_normal((reps, d))
        m = np.abs(X).max(1)
        l1rows.append({"d": d, "mc": float(m.mean()), "se": float(m.std() / math.sqrt(reps)), "exact": emaxabs(d),
                       "bound": math.sqrt(2 * math.log(2 * d))})
        assert abs(l1rows[-1]["mc"] - l1rows[-1]["exact"]) < 5 * l1rows[-1]["se"]
    say("[12] max over B1 = |X|_inf: " + ", ".join(f"d={q['d']}: {q['exact']:.3f} <= {q['bound']:.3f}" for q in l1rows))
    out["poly"] = {"c": c2.tolist(), "vbest": vbest, "rows": l1rows}

    # ------------------------------------------------------------ 13. Lemma 1.18 and Theorem 1.19: nets of the disk
    cand = rng.uniform(-1, 1, (60_000, 2))
    cand = cand[(cand ** 2).sum(1) <= 1]
    nets = {}

    def farthest(P):
        """Point of the unit disk farthest from the finite set P. The distance to P has its maximum at a point with three
        nearest points of P (a circumcentre), on the circle with two (a bisector meets the circle), or opposite one point."""
        c = [np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, 2 * math.pi, 721)]
        c += [-q / np.linalg.norm(q) for q in P if np.linalg.norm(q) > 1e-9]
        for i, j in itertools.combinations(range(len(P)), 2):
            d, m = P[j] - P[i], (P[j] @ P[j] - P[i] @ P[i]) / 2      # bisector: x . d = m
            L = np.linalg.norm(d)
            h = m / L
            if abs(h) <= 1:
                u, w = d / L, np.array([-d[1], d[0]]) / L
                c += [h * u + math.sqrt(1 - h * h) * w, h * u - math.sqrt(1 - h * h) * w]
        for i, j, k in itertools.combinations(range(len(P)), 3):
            A = np.array([P[j] - P[i], P[k] - P[i]])
            if abs(np.linalg.det(A)) > 1e-12:
                x = np.linalg.solve(A, [(P[j] @ P[j] - P[i] @ P[i]) / 2, (P[k] @ P[k] - P[i] @ P[i]) / 2])
                if x @ x <= 1:
                    c.append(x)
        c = np.array(c)
        dist = np.sqrt(((c[:, None] - P[None]) ** 2).sum(-1).min(1))
        b = int(np.argmax(dist))
        return float(dist[b]), c[b]
    for eps in (0.6, 0.4, 0.25):
        pts = [np.zeros(2)]
        P = np.zeros((1, 2))
        for x in cand:
            if np.min(((P - x) ** 2).sum(1)) > eps * eps:
                P = np.vstack([P, x])
        # finish the greedy scan where the ball is farthest from the net, until nothing is farther than eps
        while True:
            far, xf = farthest(P)
            if far <= eps:
                break
            P = np.vstack([P, xf])
        assert (P ** 2).sum(1).max() <= 1 + 1e-12
        # it is an eps-net of the whole disk (farthest() is exact), and pairwise distances exceed eps
        Dm = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)) + np.eye(len(P)) * 9
        assert Dm.min() > eps
        cover = np.sqrt(((cand[:, None, :] - P[None]) ** 2).sum(-1).min(1))
        assert cover.max() <= far + 1e-12
        nets[str(eps)] = {"pts": P.round(4).tolist(), "count": len(P), "far": far, "vol": (1 + 2 / eps) ** 2, "bound": (3 / eps) ** 2}
    say("[13] greedy eps-nets of the disk: " + ", ".join(f"eps={k}: {v['count']} points, farthest point of the disk at {v['far']:.4f}, <= (1+2/eps)^2 = {v['vol']:.1f} <= (3/eps)^2 = {v['bound']:.1f}" for k, v in nets.items()))
    for k, v in nets.items():
        assert v["count"] <= v["vol"] <= v["bound"]
    l2rows = []
    for d in (1, 4, 16, 64, 256, 1024):
        reps = 20000
        X = rng.standard_normal((reps, d))
        nrm = np.sqrt((X ** 2).sum(1))
        ex = math.sqrt(2) * math.exp(gammaln((d + 1) / 2) - gammaln(d / 2))
        se = float(nrm.std() / math.sqrt(reps))
        assert abs(nrm.mean() - ex) < 5 * se
        q95 = float(stats.chi.ppf(0.95, d))
        hp = 4 * math.sqrt(d) + 2 * math.sqrt(2 * math.log(1 / 0.05))
        assert ex <= 4 * math.sqrt(d) and q95 <= hp
        l2rows.append({"d": d, "mean": ex, "mc": float(nrm.mean()), "se": se, "bound": 4 * math.sqrt(d), "q95": q95, "hp": hp})
    say("[13] max over B2 = |X|_2: " + ", ".join(f"d={q['d']}: E {q['mean']:.3f} vs 4 sqrt(d) {q['bound']:.1f}; 95% {q['q95']:.3f} vs {q['hp']:.2f}" for q in l2rows))
    out["net"] = {"nets": nets, "l2": l2rows}

    problems(rng)

    import numpy, scipy
    out["env"] = {"python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__,
                  "machine": "MacBook (Apple silicon, macOS)", "date": str(date.today()), "seed": SEED}
    D = HERE / "data"
    D.mkdir(exist_ok=True)
    (D / "ch01-subgauss.json").write_text(json.dumps(out, indent=1))
    (D / f"ch01-subgauss-{date.today()}.txt").write_text("\n".join(LOG) + "\n")
    js = "/* Generated by checks/ch01_subgauss.py. Do not edit. */\nwindow.CH01 = " + json.dumps(out, separators=(",", ":")) + ";\n"
    (HERE / "assets" / "ch01-data.js").write_text(js)
    say(f"ok: wrote data/ch01-subgauss.json and assets/ch01-data.js ({len(js):,} bytes)")


def problems(rng):
    P = {}
    # ------------------------------------------------------------ Problem 1.1: weighted sums of subE(lambda)
    lam = 2.0
    a = np.array([1.0, 1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.2, 0.1])
    reps = 2_000_000
    S = np.zeros(reps)
    for ai in a:
        S += ai * rng.laplace(size=reps)
    a2, ainf = float(np.linalg.norm(a)), float(np.abs(a).max())
    rows = []
    for t in (1, 2, 4, 6, 8, 10, 12):
        p = float(np.mean(np.abs(S) > t))
        b = 2 * math.exp(-0.5 * min(t * t / (lam ** 2 * a2 ** 2), t / (lam * ainf)))
        assert p <= b + 5 * mc_se(p, reps)
        rows.append({"t": t, "mc": p, "bound": b})
    say("[P1.1] Laplace weighted sum, C = 1/2: " + ", ".join(f"t={q['t']}: {q['mc']:.3e} <= {q['bound']:.3e} (x{q['bound'] / q['mc']:.1f})" for q in rows))
    P["p11"] = {"a": a.tolist(), "a2": a2, "ainf": ainf, "lam": lam, "rows": rows, "reps": reps, "kink": lam * a2 ** 2 / ainf}

    # ------------------------------------------------------------ Problem 1.2: chi-square
    s = np.linspace(1e-4, 0.4999, 2000)
    lphi = -s - 0.5 * np.log1p(-2 * s)
    assert np.all(lphi <= s ** 2 / (1 - 2 * s) + 1e-15)
    # MGF by quadrature at s = 0.2
    f = lambda z: math.exp(0.2 * (z * z - 1) - z * z / 2) / math.sqrt(2 * math.pi)
    mq, _ = integrate.quad(f, -40, 40, points=[0])
    assert abs(mq - math.exp(-0.2) / math.sqrt(0.6)) < 1e-9
    tt = np.concatenate([np.logspace(-10, -2, 200), np.linspace(0.01, 12, 400)])
    exc = stats.chi2.sf(1 + 2 * tt + 2 * np.sqrt(tt), 1)
    assert np.all(exc <= np.exp(-tt))
    rc = exc * np.exp(tt)
    assert np.all(np.diff(rc) < 1e-12)                    # the ratio falls from its limit at t -> 0, P(|Z| > 1)
    worst_c = float(2 * norm.sf(1))
    assert rc.max() < worst_c and worst_c - rc[0] < 1e-4
    rows = []
    for n in (1, 10, 100, 1000):
        for d in (0.1, 0.01, 0.001):
            L = math.log(1 / d)
            x = n + 2 * math.sqrt(n * L) + 2 * L
            p = float(stats.chi2.sf(x, n))
            assert p <= d
            rows.append({"n": n, "delta": d, "x": x, "p": p, "q": float(stats.chi2.ppf(1 - d, n))})
    say(f"[P1.2] (b) holds on (0, 1/2); (c) sup over t of P(Y > 2t + 2 sqrt t) e^t = {worst_c:.4f} (t -> 0); (d) "
        + ", ".join(f"n={q['n']}, delta={q['delta']}: P = {q['p']:.2e}" for q in rows if q['delta'] == 0.01))
    # n -> infinity: the level is sqrt(2 log(1/delta)) standard deviations out, so the probability tends to P(Z > sqrt(2 log(1/delta)))
    lim01 = float(norm.sf(math.sqrt(2 * math.log(100))))
    big = float(stats.chi2.sf(1e8 + 2 * math.sqrt(1e8 * math.log(100)) + 2 * math.log(100), 1e8))
    assert abs(big / lim01 - 1) < 2e-3
    say(f"    (d) at delta = 0.01: limit for n -> infinity {lim01:.2e}, not delta (n = 10^8: {big:.2e}); (c) at t = 1: ratio {float(stats.chi2.sf(5, 1)) * math.e:.4f}")
    P["p12"] = {"mgf02": mq, "lim01": lim01, "worst_c": worst_c, "rows": rows}

    # ------------------------------------------------------------ Problem 1.3: the printed variance proxy fails
    reps3, NMAX = 200, 10 ** 6
    idx = np.arange(2, NMAX + 1)
    sp = np.log(idx) ** -0.25            # sigma_i for sigma_i^2 = (log i)^{-1/2}  (C = 1)
    sc = np.log(idx) ** -0.5             # sigma_i for sigma_i^2 = 1/log i
    cps = [10, 100, 1000, 10 ** 4, 10 ** 5, 10 ** 6]
    Mp = np.zeros((reps3, len(cps)))
    Mc = np.zeros((reps3, len(cps)))
    for rr in range(reps3):
        z = rng.standard_normal(NMAX - 1)
        xp, xc = np.maximum.accumulate(z * sp), np.maximum.accumulate(z * sc)
        Mp[rr] = xp[np.array(cps) - 2]
        Mc[rr] = xc[np.array(cps) - 2]
    mp, mc = Mp.mean(0), Mc.mean(0)
    # predicted growth for the printed sequence: sigma_N sqrt(2 log N) = sqrt 2 (log N)^{1/4}
    pred = [math.sqrt(2) * math.log(N) ** 0.25 for N in cps]
    assert mp[-1] > mp[2] + 0.3 and abs(mc[-1] - mc[2]) < 0.1
    # expected number of i <= N with X_i > 2 under the printed variances: grows without bound
    def count(N, t=2.0, C=1.0):
        i = np.arange(2, N + 1)
        return float(norm.sf(t / np.sqrt(C * np.log(i) ** -0.5)).sum())
    cnt = [count(N) for N in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7)]
    assert all(cnt[i + 1] > cnt[i] * 3 for i in range(len(cnt) - 1))
    say("[P1.3] E max_{2<=i<=N}: printed sigma_i^2 = (log i)^(-1/2): " + ", ".join(f"N={N}: {m:.3f}" for N, m in zip(cps, mp))
        + "; sigma_i^2 = 1/log i: " + ", ".join(f"{m:.3f}" for m in mc) + f"; expected exceedances of 2: {[round(c, 1) for c in cnt]}")
    P["p13"] = {"N": cps, "printed": mp.tolist(), "fixed": mc.tolist(), "se_p": (Mp.std(0) / math.sqrt(reps3)).tolist(),
                "se_c": (Mc.std(0) / math.sqrt(reps3)).tolist(), "pred": pred, "count": cnt, "countN": [3, 4, 5, 6, 7], "reps": reps3}

    # ------------------------------------------------------------ Problem 1.4: operator norm of a subG matrix
    Cbook = 2 * math.sqrt(2 * math.log(12))
    rows = []
    for (n, m) in ((20, 20), (100, 50), (200, 200), (400, 100)):
        reps = 60
        g = [np.linalg.norm(rng.standard_normal((n, m)), 2) for _ in range(reps)]
        rd = [np.linalg.norm(2.0 * rng.integers(0, 2, (n, m)) - 1, 2) for _ in range(reps)]
        sc_ = math.sqrt(n) + math.sqrt(m)
        rows.append({"n": n, "m": m, "gauss": float(np.mean(g)), "rad": float(np.mean(rd)), "scale": sc_,
                     "rg": float(np.mean(g)) / sc_, "rr": float(np.mean(rd)) / sc_})
        assert rows[-1]["rg"] < Cbook and rows[-1]["rr"] < Cbook
    say(f"[P1.4] E||A|| / (sqrt n + sqrt m) (constant from the net proof {Cbook:.3f}): "
        + ", ".join(f"{q['n']}x{q['m']}: Gauss {q['rg']:.3f}, Rademacher {q['rr']:.3f}" for q in rows))
    P["p14"] = {"C": Cbook, "rows": rows}

    # ------------------------------------------------------------ Problem 1.5: l_q norms
    qq = np.linspace(1.0001, 60, 3000)
    g = np.sqrt(2) * np.exp((np.log(qq) + gammaln(qq / 2)) / qq)       # Lemma 1.4 moment bound / sigma, real q
    rat = g / np.sqrt(qq)
    assert np.all(g <= 4 * np.sqrt(qq)) and rat.max() < math.sqrt(2 * math.pi)       # sup = sqrt(2 pi), the limit q -> 1
    ratmax = float(rat.max())
    rows = []
    for n in (10, 1000):
        reps = 4000 if n == 10 else 400
        X = rng.standard_normal((reps, n))
        for q in (1.5, 2.0, 4.0, round(math.log(n), 3)):
            if q <= 1:
                continue
            v = (np.abs(X) ** q).sum(1) ** (1 / q)
            b = 4 * n ** (1 / q) * math.sqrt(q)
            assert v.mean() <= b
            rows.append({"n": n, "q": q, "mc": float(v.mean()), "bound": b})
    xm = []
    for n in (10, 100, 1000, 10000):
        e = 0.0
        f = lambda x: -math.expm1(n * math.log1p(-2 * norm.sf(x)))
        e, _ = integrate.quad(f, 0, 14, limit=300)
        xm.append({"n": n, "emax": e, "b": 4 * math.e * math.sqrt(math.log(n)), "b14": math.sqrt(2 * math.log(2 * n))})
        assert e <= xm[-1]["b"]
    # (a): equality at the all-ones vector, strict elsewhere
    n5 = 7
    ones = np.ones(n5)
    for q in (2, 3, 6):
        assert abs(np.linalg.norm(ones, 2) - np.linalg.norm(ones, q) * n5 ** (0.5 - 1 / q)) < 1e-12
    Y = rng.standard_normal((10000, n5))
    for q in (3, 6):
        assert np.all(np.linalg.norm(Y, 2, axis=1) <= np.linalg.norm(Y, q, axis=1) * n5 ** (0.5 - 1 / q) * (1 + 1e-12))
    say(f"[P1.5] max over q > 1 of sqrt2 (q Gamma(q/2))^(1/q) / sqrt q = {ratmax:.4f} (limit at 1: {math.sqrt(2 * math.pi):.4f}; needs <= 4); "
        + ", ".join(f"n={q['n']}, q={q['q']}: {q['mc']:.3f} <= {q['bound']:.2f}" for q in rows)
        + "; E max|X_i|: " + ", ".join(f"n={q['n']}: {q['emax']:.3f} vs 4e sqrt(log n) {q['b']:.2f}" for q in xm))
    P["p15"] = {"ratmax": ratmax, "rows": rows, "xm": xm, "qgrid": qq[::30].round(3).tolist(), "rat": rat[::30].round(4).tolist()}

    # ------------------------------------------------------------ Problem 1.6: subsets of the sphere with small nets
    C6 = 3.0
    lc = math.log(C6)
    # c1 collects sqrt(1 + 2 log C / log 2) (net term), sqrt 2 (the log 2 inside log(2/delta)), 2 sqrt 2 / sqrt(log 2)
    # (eps times 4 sigma sqrt p with eps = sqrt(d / 2p)) and 2 (eps times the log 2 part of Theorem 1.19's deviation term)
    c1 = math.sqrt(1 + 2 * lc / math.log(2)) + math.sqrt(2) + 2 * math.sqrt(2) / math.sqrt(math.log(2)) + 2
    c2 = math.sqrt(2) + 2
    rows = []
    delta = 0.05
    for (p, d) in ((100, 1), (100, 5), (1000, 5), (1000, 50), (1000, 1000)):
        reps = 4000
        Xs = rng.standard_normal((reps, p))
        Q, _ = np.linalg.qr(rng.standard_normal((p, d)))
        mx = np.linalg.norm(Xs @ Q, axis=1)          # max over the unit sphere of span(Q) of theta^T X
        q95 = float(np.quantile(mx, 1 - delta))
        b = c1 * math.sqrt(d * math.log(2 * p / d)) + c2 * math.sqrt(math.log(1 / delta))
        assert q95 <= b
        rows.append({"p": p, "d": d, "q95": q95, "bound": b, "thm119": 4 * math.sqrt(p) + 2 * math.sqrt(2 * math.log(1 / delta))})
    say(f"[P1.6] c1 = {c1:.3f}, c2 = {c2:.3f} for C = 3: " + ", ".join(f"p={q['p']}, d={q['d']}: 95% {q['q95']:.2f} <= {q['bound']:.1f} (Thm 1.19: {q['thm119']:.1f})" for q in rows))
    P["p16"] = {"C": C6, "c1": c1, "c2": c2, "delta": delta, "rows": rows}

    # ------------------------------------------------------------ Problem 1.7: covering and packing, exact on finite sets
    def cover_pack(K, eps, sets=False):
        n = len(K)
        D = np.sqrt(((K[:, None] - K[None]) ** 2).sum(-1))
        within = D <= eps
        far = D > eps
        best_c, best_p = n, 1
        masks = np.array(list(itertools.product([0, 1], repeat=n)), dtype=bool)[1:]
        sizes = masks.sum(1)
        order = np.argsort(sizes, kind="stable")
        masks, sizes = masks[order], sizes[order]
        # covering: smallest subset N with every point within eps of N
        cov = (masks.astype(np.int32) @ within.astype(np.int32)) > 0
        ok = cov.all(1)
        best_c = int(sizes[ok].min())
        c_set = np.flatnonzero(masks[np.flatnonzero(ok & (sizes == best_c))[0]]).tolist()
        # packing: largest subset with all pairwise distances > eps
        close = (~far) & ~np.eye(n, dtype=bool)
        bad = ((masks.astype(np.int32) @ close.astype(np.int32)) * masks).sum(1) > 0
        best_p = int(sizes[~bad].max())
        p_set = np.flatnonzero(masks[np.flatnonzero(~bad & (sizes == best_p))[0]]).tolist()
        return (best_c, best_p, c_set, p_set) if sets else (best_c, best_p)
    res = []
    for seed in range(6):
        rk = np.random.default_rng(SEED + 100 + seed)
        K = rk.uniform(0, 1, (13, 2))
        for eps in (0.1, 0.15, 0.2, 0.3, 0.4):
            c1_, p1_ = cover_pack(K, eps)
            c2_, p2_ = cover_pack(K, 2 * eps)
            assert c2_ <= p2_ <= c1_
            res.append({"seed": seed, "eps": eps, "C_eps": c1_, "C_2eps": c2_, "P_2eps": p2_})
    tight = sum(1 for q in res if q["C_2eps"] == q["P_2eps"]) , sum(1 for q in res if q["P_2eps"] == q["C_eps"])
    say(f"[P1.7] {len(res)} (set, eps) cases on 13-point sets: C(2eps) <= P(2eps) <= C(eps) in all; left equality in {tight[0]}, right in {tight[1]}")
    # the example drawn on the page: seed 0, eps = 0.15
    rk = np.random.default_rng(SEED + 100)
    K0 = rk.uniform(0, 1, (13, 2))
    cA, pA, cset_e, _ = cover_pack(K0, 0.15, sets=True)
    cB, pB, cset_2e, pset_2e = cover_pack(K0, 0.30, sets=True)
    P["p17"] = {"sets": {"C_eps": cset_e, "C_2eps": cset_2e, "P_2eps": pset_2e}, "eps0": 0.15, "cases": len(res), "tight": list(tight), "rows": res, "K": K0.round(4).tolist(),
                "ex": next(q for q in res if q["seed"] == 0 and q["eps"] == 0.15)}

    # ------------------------------------------------------------ Problem 1.8: median of means
    G, kk = 40, 25
    n = G * kk
    dlt = math.exp(-G / 8)
    nu = 3.0
    sig = math.sqrt(nu / (nu - 2))           # t_3 has variance 3
    reps = 100_000
    mom = np.empty(reps)
    mean = np.empty(reps)
    grp = np.empty(reps)
    chunk = 5000
    for c0 in range(0, reps, chunk):
        X = rng.standard_t(nu, (chunk, G, kk))
        gm = X.mean(2)
        mom[c0:c0 + chunk] = np.median(gm, 1)
        mean[c0:c0 + chunk] = gm.mean(1)
        grp[c0:c0 + chunk] = gm[:, 0]
    one = rng.standard_t(nu, (G, kk))
    one_means = one.mean(1)
    thr_g = 2 * sig / math.sqrt(kk)
    pg = float(np.mean(grp > thr_g))
    assert pg <= 0.25
    pb = float(stats.binom.sf(G // 2 - 1, G, 0.25))
    pm = float(np.mean(mom > thr_g))
    assert pm <= pb + 5 * mc_se(pb, reps)
    thr = 4 * sig * math.sqrt(2 * math.log(1 / dlt) / n)
    assert abs(thr - thr_g) < 1e-12
    p_mom = float(np.mean(mom > thr))
    p_mean = float(np.mean(mean > thr))
    q_mom, q_mean = float(np.quantile(mom, 1 - dlt)), float(np.quantile(mean, 1 - dlt))
    gauss_q = sig * math.sqrt(2 * math.log(1 / dlt) / n)
    hoeff_bin = math.exp(-G / 8)
    say(f"[P1.8] t_3 data (sigma^2 = 3), n = {n} = {G} groups x {kk}, delta = e^-5 = {dlt:.5f}: P(group mean - mu > 2 sigma/sqrt k) = {pg:.4f} <= 1/4; "
        f"P(Bin(40, 1/4) >= 20) = {pb:.2e}; P(MoM - mu > {thr:.4f}) = {p_mom:.2e}; (1-delta) quantiles: MoM {q_mom:.4f}, mean {q_mean:.4f}, "
        f"sigma sqrt(2 log(1/delta)/n) = {gauss_q:.4f}")
    # A law where the empirical mean is not sub-Gaussian at level delta: X = +-a with probability q/2 each, else 0,
    # variance a^2 q = 1, with n q = lam = 0.02. X-bar >= a/n as soon as there are more + jumps than - jumps.
    lam_j = 0.02
    qj = lam_j / n
    aj = 1 / math.sqrt(qj)
    Nj = np.arange(0, 60)
    pN = stats.binom.pmf(Nj, n, qj)
    p_up = float(sum(pN[m] * stats.binom.sf(m // 2, m, 0.5) for m in range(1, 60)))
    dev_mean = aj / n
    subg_w = math.sqrt(2 * math.log(1 / dlt) / n)
    assert p_up > dlt and dev_mean > subg_w
    p_mom_jump = float(stats.binom.sf(G // 2 - 1, n, qj))      # MoM moves only if >= G/2 observations jump
    assert p_mom_jump < 1e-40
    say(f"    jump law (+-{aj:.1f} w.p. {qj / 2:.1e} each, variance 1): P(X-bar - mu >= {dev_mean:.4f}) = {p_up:.4f} > delta, while "
        f"sigma sqrt(2 log(1/delta)/n) = {subg_w:.4f}; P(MoM != mu) <= {p_mom_jump:.1e}")
    P["p18"] = {"G": G, "k": kk, "n": n, "delta": dlt, "jump": {"lam": lam_j, "q": qj, "a": aj, "p_up": p_up, "dev": dev_mean,
                "subg": subg_w, "p_mom": p_mom_jump}, "nu": nu, "sigma": sig, "reps": reps, "p_group": pg, "p_bin": pb,
                "p_mom_grp": pm, "thr": thr, "p_mom": p_mom, "p_mean": p_mean, "q_mom": q_mom, "q_mean": q_mean,
                "gauss_q": gauss_q, "hoeff": hoeff_bin,
                "one_means": one_means.round(4).tolist(), "one_mom": float(np.median(one_means)), "one_mean": float(one_means.mean()),
                "one_max": float(np.abs(one).max()), "hist_mom": np.histogram(mom, bins=50, range=(-0.4, 0.4))[0].tolist(),
                "hist_mean": np.histogram(mean, bins=50, range=(-0.4, 0.4))[0].tolist()}
    out["prob"] = P


if __name__ == "__main__":
    main()
