#!/usr/bin/env python3
"""Every number on the Introduction page (ch00.html) of the Rigollet HDS companion.

    .venv/bin/python books/rigollet-hds/checks/ch00_intro.py

The notes give no data for Figure 1 and no code. The model below is this page's own, seeded and
stated on the page: X ~ Uniform[0, 1], f(x) = sin(3 pi x), Y = f(X) + eps with eps ~ N(0, 0.4^2).
Each block asserts a hand prediction (an identity or an inequality) against its measured value with
a tolerance sized to the Monte Carlo error, then writes data/ch00-intro.json, a dated log, and
assets/ch00-data.js (window.CH00).
"""
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
from scipy.special import gammaln
from scipy.stats import norm

HERE = Path(__file__).resolve().parent.parent
SEED = 20261210
SIG = 0.4
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    LOG.append(s)
    print(s)


def f(x):
    return np.sin(3 * np.pi * x)


def sample(rng, n):
    x = rng.uniform(0, 1, n)
    return x, f(x) + SIG * rng.standard_normal(n)


# L2(P_X) norms by a fine midpoint rule on [0, 1] (P_X uniform): error O(h^2) = 1e-8 here.
GX = (np.arange(20000) + 0.5) / 20000


def l2sq(h):
    return float(np.mean(h(GX) ** 2))


def polyfit_fn(x, y, deg):
    """Least squares over polynomials of degree <= deg (ERM over a linear class)."""
    V = np.vander(2 * x - 1, deg + 1, increasing=True)
    c, *_ = np.linalg.lstsq(V, y, rcond=None)
    return lambda t: np.vander(2 * np.asarray(t) - 1, deg + 1, increasing=True) @ c


def cosbasis(t, K):
    """phi_0 = 1, phi_k = sqrt(2) cos(k pi t): orthonormal in L2(Uniform[0, 1])."""
    t = np.asarray(t, dtype=float)
    k = np.arange(K + 1)
    B = np.sqrt(2) * np.cos(np.pi * np.outer(t, k))
    B[:, 0] = 1.0
    return B


def cosfit_fn(x, y, K):
    """Least squares over span(phi_0, ..., phi_K): ERM over a linear class of smooth functions."""
    c, *_ = np.linalg.lstsq(cosbasis(x, K), y, rcond=None)
    return lambda t: cosbasis(t, K) @ c


def interp_fn(x, y):
    o = np.argsort(x)
    xs, ys = x[o], y[o]
    return lambda t: np.interp(t, xs, ys)


def main():
    rng = np.random.default_rng(SEED)
    out = {"seed": SEED, "sigma": SIG, "model": "X ~ U[0,1], f(x) = sin(3 pi x), eps ~ N(0, 0.16)"}

    # ---------------------------------------------------------------- 1. the regression function
    xs, ys = sample(rng, 400)
    bins = np.linspace(0, 1, 11)
    cm = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (xs >= a) & (xs < b)
        cm.append([round((a + b) / 2, 3), round(float(ys[m].mean()), 4), int(m.sum()),
                   round(float(np.mean(f(np.linspace(a, b, 1001)))), 4),
                   # sd of Y inside the bin: the noise and the spread of f(X) over the bin both count
                   round(math.sqrt(SIG ** 2 + float(np.var(f(np.linspace(a, b, 1001))))), 4)])
    worst = max(abs(c[1] - c[3]) / (c[4] / math.sqrt(c[2])) for c in cm)
    say(f"[1] binned means of Y vs mean of f per bin: worst gap {worst:.2f} standard errors")
    assert worst < 4.0
    out["joint"] = {"x": [round(v, 3) for v in xs[:300]], "y": [round(v, 3) for v in ys[:300]], "binned": cm, "worst": worst}

    # ---------------------------------------------------------------- 2. best prediction: R(g) = sigma^2 + ||f - g||^2
    N = 2_000_000
    X = rng.uniform(0, 1, N)
    Y = f(X) + SIG * rng.standard_normal(N)
    cands = {"f": f, "zero": lambda t: 0 * t, "shift": lambda t: f(t) + 0.3, "line": lambda t: 1 - 2 * t}
    rows = []
    for name, g in cands.items():
        r = (Y - g(X)) ** 2
        mc, se = float(r.mean()), float(r.std() / math.sqrt(N))
        pred = SIG ** 2 + l2sq(lambda t: f(t) - g(t))
        say(f"[2] R({name}) MC {mc:.5f} +- {se:.5f}, sigma^2 + ||f-g||^2 = {pred:.5f}")
        assert abs(mc - pred) < 5 * se
        rows.append({"g": name, "mc": round(mc, 4), "se": round(se, 5), "noise": SIG ** 2,
                     "gap": round(pred - SIG ** 2, 4), "pred": round(pred, 4)})
    out["risk"] = rows

    # ---------------------------------------------------------------- 3. expectation vs high-probability bounds
    DEG = 6                                   # K: the class spans phi_0, ..., phi_6 (7 functions)
    reps = 4000
    est, lam25 = {}, np.empty(reps)
    for n in (25, 50, 100, 200, 400, 800):
        errs = np.empty(reps)
        for r in range(reps):
            x, y = sample(rng, n)
            fh = cosfit_fn(x, y, DEG)
            errs[r] = np.mean((fh(GX) - f(GX)) ** 2)
            if n == 25:
                lam25[r] = np.linalg.eigvalsh(cosbasis(x, DEG).T @ cosbasis(x, DEG) / n)[0]
        est[n] = errs
    fbar = cosfit_fn(GX, f(GX), DEG)          # L2(P_X) projection of f on the class
    bias = l2sq(lambda t: fbar(t) - f(t))
    rows = []
    for n, e in est.items():
        rows.append({"n": n, "mean": float(e.mean()), "se": float(e.std() / math.sqrt(reps)),
                     "med": float(np.median(e)), "q90": float(np.quantile(e, 0.9)), "q95": float(np.quantile(e, 0.95)),
                     "var_part": float(e.mean() - bias)})
    # n E||fhat - fbar||^2 tends to the sandwich trace tr(G^-1 H), G = E[phi phi^T], H = E[(sigma^2 + r^2) phi phi^T],
    # r = f - fbar: sigma^2 (DEG + 1) when the model is well specified, a little more here because r != 0.
    Phi = cosbasis(GX, DEG)
    rr = f(GX) - fbar(GX)
    G = Phi.T @ Phi / GX.size
    H = (Phi * (SIG ** 2 + rr ** 2)[:, None]).T @ Phi / GX.size
    sand = float(np.trace(np.linalg.solve(G, H)))
    vn = [(r["n"], r["var_part"] * r["n"]) for r in rows]
    say(f"[3] bias ||fbar - f||^2 = {bias:.6f}; n * (E||fhat-f||^2 - bias): " +
        ", ".join(f"n={n}: {v:.3f}" for n, v in vn) + f"; limit tr(G^-1 H) = {sand:.3f}, sigma^2 (deg+1) = {SIG**2*(DEG+1):.3f}")
    se800 = rows[-1]["se"] * rows[-1]["n"]
    assert abs(vn[-1][1] - sand) < 0.1 * sand + 5 * se800      # O(1/n) approach at n = 800, plus MC error
    e50, e25 = est[50], est[25]
    # n = 25: the average is carried by a few samples whose design is nearly singular
    top = np.argsort(e25)[-4:]
    share = float(e25[top].sum() / e25.sum())
    assert share > 0.5 and lam25[top].max() < 0.1 * np.median(lam25)
    say(f"[3] n=25: mean {e25.mean():.3f} +- {e25.std() / math.sqrt(reps):.3f}, median {np.median(e25):.4f}; the 4 largest of {reps} errors carry "
        f"{100 * share:.0f}% of the sum, smallest eigenvalue of Phi'Phi/n there at most {lam25[top].max():.1e}, median over samples {np.median(lam25):.3f}")
    hist, edges = np.histogram(e50, bins=40, range=(0, float(np.quantile(e50, 0.995))))
    beyond = int(np.sum(e50 > edges[-1]))
    say(f"[3] n=50: {beyond} of {reps} errors lie beyond the histogram's right edge {edges[-1]:.4f}; largest {e50.max():.3f}; "
        f"Markov's level for delta = 0.1 is {10 * e50.mean():.3f}")
    out["bounds"] = {"beyond": beyond, "share25": share, "deg": DEG, "reps": reps, "bias": bias, "rows": rows, "sandwich": sand,
                     "hist50": {"counts": hist.tolist(), "edges": [round(v, 5) for v in edges.tolist()]},
                     "max50": float(e50.max())}
    say(f"[3] n=50: mean {rows[1]['mean']:.4f}, 90% quantile {rows[1]['q90']:.4f}, 95% {rows[1]['q95']:.4f}")

    # ---------------------------------------------------------------- 4. other measures of error (one sample, n = 50)
    x50, y50 = sample(rng, 50)
    fh = cosfit_fn(x50, y50, DEG)
    d = fh(GX) - f(GX)
    x0 = 0.5
    i_sup = int(np.argmax(np.abs(d)))
    meas = {"x0": x0, "d0": float(abs(fh(np.array([x0]))[0] - f(x0))), "dinf": float(np.abs(d).max()),
            "xsup": float(GX[i_sup]), "d1": float(np.mean(np.abs(d))), "d2": float(math.sqrt(np.mean(d ** 2))), "d2sq": float(np.mean(d ** 2)),
            "fhat": [round(float(v), 4) for v in fh(np.linspace(0, 1, 101))],
            "x": [round(v, 4) for v in x50], "y": [round(v, 4) for v in y50]}
    assert meas["d1"] <= meas["d2"] <= meas["dinf"] + 1e-12   # Lp norms increase with p on a probability space
    say(f"[4] d0(x0=0.5) {meas['d0']:.4f}, d1 {meas['d1']:.4f}, d2 {meas['d2']:.4f}, dinf {meas['dinf']:.4f} at x={meas['xsup']:.3f}")
    out["measures"] = meas

    # ---------------------------------------------------------------- 5. ERM, Figure 1 redrawn (same sample as block 4)
    fi = interp_fn(x50, y50)
    Xt = rng.uniform(0, 1, 400_000)
    Yt = f(Xt) + SIG * rng.standard_normal(Xt.size)
    erm = {}
    for name, g in (("interp", fi), ("smooth", fh)):
        emp = float(np.mean((y50 - g(x50)) ** 2))
        r = (Yt - g(Xt)) ** 2
        erm[name] = {"emp": emp, "risk": float(r.mean()), "se": float(r.std() / math.sqrt(Xt.size)),
                     "est": l2sq(lambda t: g(t) - f(t))}
    say(f"[5] interpolant: empirical risk {erm['interp']['emp']:.2e}, risk {erm['interp']['risk']:.4f}; "
        f"cosine ERM (K = 6): empirical {erm['smooth']['emp']:.4f}, risk {erm['smooth']['risk']:.4f}; R(f) = {SIG**2:.4f}")
    assert erm["interp"]["emp"] < 1e-20 and erm["interp"]["risk"] > erm["smooth"]["risk"] + 10 * erm["smooth"]["se"]
    for k in erm:   # R(fhat) = sigma^2 + ||fhat - f||^2 again, on fresh test points
        assert abs(erm[k]["risk"] - SIG ** 2 - erm[k]["est"]) < 5 * erm[k]["se"]
    av = {"interp": [], "smooth": []}
    for r in range(2000):                      # the same comparison averaged over fresh samples of n = 50
        x, y = sample(rng, 50)
        gi, gs = interp_fn(x, y), cosfit_fn(x, y, DEG)
        av["interp"].append(l2sq(lambda t: gi(t) - f(t)))
        av["smooth"].append(l2sq(lambda t: gs(t) - f(t)))
    erm["avg"] = {k: {"mean": float(np.mean(v)), "se": float(np.std(v) / math.sqrt(len(v)))} for k, v in av.items()}
    say(f"[5] over 2000 samples: E||interp - f||^2 = {erm['avg']['interp']['mean']:.4f}, E||cosine - f||^2 = {erm['avg']['smooth']['mean']:.4f}")
    assert erm["avg"]["interp"]["mean"] > 2 * erm["avg"]["smooth"]["mean"]
    for k in av:                               # where the drawn sample stands among the 2000
        erm["avg"][k]["below"] = float(np.mean(np.array(av[k]) < erm[k]["est"]))
    f3 = cosfit_fn(GX, f(GX), 2)               # too small a class: no fit on three cosines gets below this error
    erm["bias3"] = l2sq(lambda t: f3(t) - f(t))
    say(f"[5] the drawn sample: interpolant {erm['interp']['est']:.4f} (above {100 * erm['avg']['interp']['below']:.0f}% of the 2000), "
        f"cosine fit {erm['smooth']['est']:.4f} (above {100 * erm['avg']['smooth']['below']:.0f}%); floor with three cosines {erm['bias3']:.4f}")
    assert erm["bias3"] > erm["avg"]["interp"]["mean"] + 10 * erm["avg"]["interp"]["se"]
    out["erm"] = erm

    # ---------------------------------------------------------------- 6. misspecified linear model and Pythagoras
    lin = polyfit_fn(GX, f(GX), 1)               # fbar: projection on affine functions in L2(P_X)
    flin = polyfit_fn(x50, y50, 1)               # fhat: least squares line on the sample
    a = l2sq(lambda t: flin(t) - f(t))
    b = l2sq(lambda t: flin(t) - lin(t))
    c = l2sq(lambda t: lin(t) - f(t))
    say(f"[6] ||fhat-f||^2 {a:.6f} = ||fhat-fbar||^2 {b:.6f} + ||fbar-f||^2 {c:.6f}; residual {a-b-c:.2e}")
    assert abs(a - b - c) < 1e-6   # midpoint-rule orthogonality error is O(h^2)
    orc = []
    for n in (25, 50, 100, 200, 400, 800):
        e = np.empty(2000)
        for r in range(2000):
            x, y = sample(rng, n)
            g = polyfit_fn(x, y, 1)
            e[r] = l2sq(lambda t: g(t) - f(t))
        orc.append({"n": n, "mean": float(e.mean()), "se": float(e.std() / math.sqrt(e.size)), "excess_n": float((e.mean() - c) * n)})
    say("[6] E||fhat-f||^2 for the line: " + ", ".join(f"n={o['n']}: {o['mean']:.4f}" for o in orc) + f"; oracle floor {c:.4f}")
    assert all(o["mean"] > c for o in orc) and orc[-1]["mean"] - c < 0.05 * c
    out["oracle"] = {"fbar": [round(float(v), 5) for v in lin(np.array([0.0, 1.0]))],
                     "fhat": [round(float(v), 5) for v in flin(np.array([0.0, 1.0]))],
                     "total": a, "stoch": b, "approx": c, "rows": orc}

    # ---------------------------------------------------------------- 7. Figure 2: structured vectors in R^50
    d = 50
    j = np.arange(1, d + 1)
    mono = 1 / j
    smooth = np.cos(2 * np.pi * (j - 1) / (d - 1) * 0.9) * 0.5 + 0.5
    pc = np.repeat([1.0, 0.45, 0.0, 0.45], [7, 12, 9, 22])
    Q, _ = np.linalg.qr(np.random.default_rng(SEED + 7).standard_normal((d, d)))
    other = Q @ smooth
    back = Q.T @ other
    assert np.abs(back - smooth).max() < 200 * np.finfo(float).eps * np.abs(smooth).sum()
    jumps = int(np.sum(pc[1:] != pc[:-1]))
    say(f"[7] piecewise-constant vector has {jumps} jumps; Psi^T(Psi mu) recovers mu to {np.abs(back - smooth).max():.1e}")
    out["fig2"] = {"mono": mono.round(4).tolist(), "smooth": smooth.round(4).tolist(), "pc": pc.tolist(),
                   "other": other.round(4).tolist(), "jumps": jumps}

    # ---------------------------------------------------------------- 8. price of not knowing the support
    def log_sum_binom(dd, k):
        lv = np.array([gammaln(dd + 1) - gammaln(i + 1) - gammaln(dd - i + 1) for i in range(k + 1)])
        m = lv.max()
        return float(m + math.log(np.exp(lv - m).sum()))
    cnt = {}
    for dd in (50, 1000):
        rr = []
        for k in range(1, 21):
            ls = log_sum_binom(dd, k)
            bd = k * math.log(math.e * dd / k)
            assert ls <= bd + 1e-9               # sum_{j<=k} C(d, j) <= (ed/k)^k
            rr.append({"k": k, "logsum": ls, "bound": bd, "klogdk": k * math.log(dd / k) if dd > k else 0.0})
        cnt[dd] = rr
    say("[8] log sum_{j<=k} C(d,j) vs k log(ed/k): d=1000, k=5: "
        f"{cnt[1000][4]['logsum']:.2f} vs {cnt[1000][4]['bound']:.2f}; k=20: {cnt[1000][19]['logsum']:.2f} vs {cnt[1000][19]['bound']:.2f}")
    gap = max(r["bound"] - r["logsum"] for r in cnt[1000])
    say(f"[8] d=1000, k=1..20: the bound exceeds the exact log count by at most {gap:.3f}")
    assert gap < 2.6                             # the page says "less than 2.6"
    out["count"] = {str(k): v for k, v in cnt.items()}
    terms = [math.comb(20, j) for j in range(4)]
    out["count_small"] = {"d": 20, "k": 3, "terms": terms, "total": sum(terms), "log": math.log(sum(terms)),
                          "bound": 3 * math.log(math.e * 20 / 3)}
    say(f"[8] d=20, k=3: supports {terms} total {sum(terms)}, log {math.log(sum(terms)):.4f} <= {3*math.log(math.e*20/3):.4f}")

    # ---------------------------------------------------------------- 9. nonparametric: bias-variance in the sequence model
    Cc, gam, n_np, sig_np = 1.0, 1.0, 200, 1.0
    K = np.arange(1, 200001)
    tail_full = 2 * np.cumsum((Cc * K ** -gam)[::-1] ** 2)[::-1]   # tail_full[k0] = 2 sum_{k > k0} alpha_k^2 (index k0 -> k > k0)
    rows = []
    for k0 in range(0, 41):
        approx = float(tail_full[k0]) + 2 * float(Cc ** 2 * (K[-1]) ** (1 - 2 * gam) / (2 * gam - 1))  # add the tail beyond K
        bound = 2 * Cc ** 2 * k0 ** (1 - 2 * gam) / (2 * gam - 1) if k0 > 0 else float("inf")
        stoch = (2 * k0 + 1) * sig_np ** 2 / n_np
        if k0 > 0:
            assert Cc ** 2 * k0 ** (1 - 2 * gam) < approx <= bound   # the first constant alone is too small, the second is enough
        rows.append({"k0": k0, "approx": approx, "bound": bound if k0 > 0 else None, "stoch": stoch, "total": approx + stoch})
    best = min(rows, key=lambda r: r["total"])
    # Monte Carlo check of the total at k0 = best and k0 = 5 in the sequence model y_k = alpha_k + (sig/sqrt n) xi_k
    alpha = np.concatenate([[1.0], Cc * np.arange(1, 401) ** -gam])   # alpha_0 and |k| = 1..400 (both signs share |alpha|)
    mcs = {}
    for k0 in (best["k0"], 5, 25):
        m = 1 + 2 * k0
        e = np.empty(20000)
        for r in range(e.size):
            noise = sig_np / math.sqrt(n_np) * rng.standard_normal(m)
            e[r] = float(np.sum(noise ** 2))
        pred = next(r for r in rows if r["k0"] == k0)
        mc = float(e.mean()) + pred["approx"]
        se = float(e.std() / math.sqrt(e.size))
        assert abs(mc - pred["total"]) < 5 * se
        mcs[k0] = {"mc": mc, "se": se, "pred": pred["total"]}
    say(f"[9] gamma=1, C=1, sigma^2/n = 1/200: best k0 = {best['k0']} with risk {best['total']:.4f}; MC agrees: " +
        ", ".join(f"k0={k}: {v['mc']:.4f} vs {v['pred']:.4f}" for k, v in mcs.items()))
    out["nonpar"] = {"C": Cc, "gamma": gam, "n": n_np, "sigma": sig_np, "rows": rows, "best": best["k0"],
                     "mc": {str(k): v for k, v in mcs.items()}}

    # ---------------------------------------------------------------- 10. matrix model M = S + N
    mr = np.random.default_rng(SEED + 10)
    m1, m2, rk, sn = 30, 20, 2, 0.5
    U = np.linalg.qr(mr.standard_normal((m1, rk)))[0]
    V = np.linalg.qr(mr.standard_normal((m2, rk)))[0]
    S = U @ np.diag([12.0, 7.0]) @ V.T
    Nm = sn * mr.standard_normal((m1, m2))
    M = S + Nm
    u, sv, vt = np.linalg.svd(M)
    Shat = (u[:, :rk] * sv[:rk]) @ vt[:rk]
    errM = float(np.linalg.norm(M - S) ** 2)
    errS = float(np.linalg.norm(Shat - S) ** 2)
    sn_op = float(np.linalg.norm(Nm, 2))
    say(f"[10] singular values of M: {np.round(sv[:5], 3).tolist()}; ||N||_op = {sn_op:.3f} "
        f"(sigma(sqrt m1 + sqrt m2) = {sn*(math.sqrt(m1)+math.sqrt(m2)):.3f}); |M-S|_F^2 = {errM:.2f}, |Shat-S|_F^2 = {errS:.2f}")
    assert errS < errM / 5 and errS <= 2 * rk * 4 * sn_op ** 2   # rank-r truncation: |Shat - S|_F^2 <= 8 r ||N||_op^2
    rep = np.empty((2000, 4))                    # the same S under 2000 fresh noise matrices (own generator)
    rr10 = np.random.default_rng(SEED + 110)
    for r in range(len(rep)):
        Nr = sn * rr10.standard_normal((m1, m2))
        ur, sr, vr = np.linalg.svd(S + Nr, full_matrices=False)
        known = sum(float(U[:, i] @ Nr @ V[:, i]) ** 2 for i in range(rk))   # error if both pairs of directions were known
        rep[r] = [np.linalg.norm(Nr) ** 2, np.linalg.norm((ur[:, :rk] * sr[:rk]) @ vr[:rk] - S) ** 2, known, sr[1]]
    rm, rs = rep.mean(0), rep.std(0) / math.sqrt(len(rep))
    say(f"[10] 2000 noise draws: |M-S|_F^2 {rm[0]:.2f} +- {rs[0]:.2f}, |Shat-S|_F^2 {rm[1]:.2f} +- {rs[1]:.2f} (sd {rep[:, 1].std():.2f}), "
        f"with known directions {rm[2]:.3f} +- {rs[2]:.3f} (exact r sigma^2 = {rk * sn ** 2}); second singular value of M {rm[3]:.2f} (S has 7)")
    assert abs(rm[0] - m1 * m2 * sn ** 2) < 5 * rs[0] and abs(rm[2] - rk * sn ** 2) < 5 * rs[2]
    out["matrix"] = {"avgM": float(rm[0]), "avgS": float(rm[1]), "sdS": float(rep[:, 1].std()), "avgKnown": float(rm[2]), "avgSv2": float(rm[3]), "m1": m1, "m2": m2, "rank": rk, "sigma": sn, "sv": sv.round(4).tolist(),
                     "svS": np.linalg.svd(S, compute_uv=False)[:rk].round(4).tolist(), "nop": sn_op,
                     "errM": errM, "errS": errS,
                     "S": S.round(3).tolist(), "N": Nm.round(3).tolist(), "Shat": Shat.round(3).tolist()}

    # ---------------------------------------------------------------- 11. testing two Gaussian means
    n_t = 50
    tests = []
    for delta in (0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8):
        th = 2 * norm.cdf(-math.sqrt(n_t) * delta / 2)            # type I + type II of the midpoint test
        reps_t = 200000
        z0 = rng.standard_normal(reps_t) / math.sqrt(n_t)              # mean of n draws under theta = 0
        z1 = delta + rng.standard_normal(reps_t) / math.sqrt(n_t)      # under theta' = delta
        mc = float(np.mean(z0 > delta / 2) + np.mean(z1 <= delta / 2))
        se = math.sqrt(2 * th / 2 * (1 - th / 2) / reps_t)
        assert abs(mc - th) < 5 * se + 1e-12
        tests.append({"delta": delta, "theory": th, "mc": mc, "se": se})
    say("[11] n=50: type I + type II of the best test: " + ", ".join(f"delta={t['delta']}: {t['theory']:.4f}" for t in tests))
    unit = {str(z): float(2 * norm.cdf(-z / 2)) for z in (1, 2, 4)}   # separation z / sqrt(n)
    say("[11] at separation z/sqrt(n): " + ", ".join(f"z={z}: {v:.4f}" for z, v in unit.items()))
    out["test"] = {"n": n_t, "rows": tests, "unit": unit}

    # ---------------------------------------------------------------- write
    import numpy, scipy
    out["env"] = {"python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__,
                  "machine": "MacBook (Apple silicon, macOS), run " + str(date.today())}
    D = HERE / "data"
    D.mkdir(exist_ok=True)
    (D / "ch00-intro.json").write_text(json.dumps(out, indent=1))
    (D / f"ch00-intro-{date.today()}.txt").write_text("\n".join(LOG) + "\n")
    (HERE / "assets").mkdir(exist_ok=True)
    js = "/* Generated by checks/ch00_intro.py. Do not edit. */\nwindow.CH00 = " + json.dumps(out, separators=(",", ":")) + ";\n"
    (HERE / "assets" / "ch00-data.js").write_text(js)
    say(f"ok: wrote data/ch00-intro.json and assets/ch00-data.js ({len(js):,} bytes)")


if __name__ == "__main__":
    main()
