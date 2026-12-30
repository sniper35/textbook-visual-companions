#!/usr/bin/env python3
"""Chapter 2 (A tiny history of RLHF), Lambert 2026: every measured number on the companion page.

    python3 books/lambert-rlhf/checks/ch02_toys.py            # about a minute on a laptop
    python3 books/lambert-rlhf/checks/ch02_toys.py --quick    # small run counts, to test the script

Three small, seeded experiments. None reproduces a figure of the book (the chapter has no measured
figure); each is an analogue that makes one idea of the chapter measurable.

A. Over-optimisation under best-of-n (section 2.2, item 1; Gao, Schulman and Hilton 2023).
   A completion has two hidden features, quality q and length l, both N(0, 1) under the reference
   policy. The reward model scores s = q + l. The true reward is g = q + 0.5 l - 0.5 l^2: length
   helps a little and then hurts. Best-of-n keeps the completion with the highest s. Two routes:
   Monte Carlo, and exact integration over the distribution of the maximum of n normals.
   The KL of best-of-n from the reference, log n - (n - 1)/n, is checked by integration too.
B. Scores or comparisons (section 2.1: TAMER asked for scores, Christiano et al. for comparisons).
   A rater perceives U = R + b_rater + e. A score label reports U; a comparison label reports which
   of two clips had the larger U, so the rater's offset b cancels. Linear reward over 6 features.
C. The KL-regularised optimum (section 2.2, Ziegler et al. 2019) used by the page's KL dial:
   pi*(y) = pi_ref(y) exp(r(y)/beta) / Z, checked against mirror ascent on the simplex.

Writes data/ch02-results.json and assets/ch02-data.js; print the log to data/ch02-toys-YYYY-MM-DD.txt.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
QUICK = "--quick" in sys.argv
R = {}


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ A. best-of-n over-optimisation
def phi(x):
    return np.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def Phi(x):
    return 0.5 * np.vectorize(math.erfc)(-x / math.sqrt(2))


X = np.linspace(-9, 9, 72001)
DX = X[1] - X[0]
PX, FX = phi(X), Phi(X)


def max_moments(n):
    """E[M], E[M^2] and the KL of the max's density from the reference, for M = max of n N(0,1)."""
    f = n * PX * FX ** (n - 1)
    m1, m2 = (f * X).sum() * DX, (f * X * X).sum() * DX
    with np.errstate(divide="ignore", invalid="ignore"):
        integrand = np.where(f > 1e-300, f * np.log(np.maximum(n * FX ** (n - 1), 1e-300)), 0.0)
    return m1, m2, integrand.sum() * DX


def gold_given_max(m1, m2):
    """E[g] when the kept completion has proxy score S = sqrt(2) M. E[g | S = s] = 3s/4 - s^2/8 - 1/4."""
    return 0.75 * math.sqrt(2) * m1 - 0.25 * m2 - 0.25


def part_a():
    log("## A. Best-of-n against a reward model that likes length (exact and Monte Carlo)")
    log("E[g | s] = 3s/4 - s^2/8 - 1/4, from q = s/2 + u, l = s/2 - u with u ~ N(0, 1/2) independent of s.")
    ns = [2 ** k for k in range(0, 14)]
    runs = 300 if QUICK else 8000
    rng = np.random.default_rng(20261129)
    rows = []
    for n in ns:
        m1, m2, kl_int = max_moments(n)
        kl = math.log(n) - (n - 1) / n
        gold_x, proxy_x, ctrl_x = gold_given_max(m1, m2), math.sqrt(2) * m1, m1 / math.sqrt(2) - 0.5
        g_sum = g_sq = p_sum = c_sum = 0.0
        chunk = max(1, min(runs, 2_000_000 // (n * 3)))
        done = 0
        while done < runs:
            b = min(chunk, runs - done)
            q, l, e = rng.normal(size=(3, b, n))
            s = q + l
            k = s.argmax(1)
            qk, lk = q[np.arange(b), k], l[np.arange(b), k]
            g = qk + 0.5 * lk - 0.5 * lk * lk
            g_sum += g.sum(); g_sq += (g * g).sum(); p_sum += s[np.arange(b), k].sum()
            sc = q + e                                    # control: equally noisy proxy, error unrelated to length
            kc = sc.argmax(1)
            qc, lc = q[np.arange(b), kc], l[np.arange(b), kc]
            c_sum += (qc + 0.5 * lc - 0.5 * lc * lc).sum()
            done += b
        g_mc = g_sum / runs
        se = math.sqrt(max(g_sq / runs - g_mc ** 2, 0) / runs)
        rows.append(dict(n=n, kl=kl, kl_int=kl_int, proxy=proxy_x, gold=gold_x, ctrl=ctrl_x,
                         gold_mc=g_mc, gold_se=se, proxy_mc=p_sum / runs, ctrl_mc=c_sum / runs))
        log(f"n={n:5d}  KL={kl:6.3f} (integrated {kl_int:6.3f})  proxy {proxy_x:6.3f} (MC {p_sum / runs:6.3f})  "
            f"true {gold_x:6.3f} (MC {g_mc:6.3f} +- {se:.3f})  control {ctrl_x:6.3f} (MC {c_sum / runs:6.3f})")
    kl_res = max(abs(r["kl"] - r["kl_int"]) for r in rows)
    z = max(abs(r["gold"] - r["gold_mc"]) / r["gold_se"] for r in rows if r["gold_se"] > 0)
    best = max(rows, key=lambda r: r["gold"])
    # Peak located on a fine grid of n, from the exact route.
    fine = [(n, gold_given_max(*max_moments(n)[:2])) for n in range(10, 140)]
    n_peak, g_peak = max(fine, key=lambda t: t[1])
    # Gao et al.'s best-of-n form: gain(d) = d (alpha - beta d), d = sqrt(KL), gain measured from n = 1.
    d = np.array([math.sqrt(r["kl"]) for r in rows])
    y = np.array([r["gold"] - rows[0]["gold"] for r in rows])
    A = np.stack([d, -d * d], 1)
    (al, be), *_ = np.linalg.lstsq(A, y, rcond=None)
    rms = float(np.sqrt(((A @ np.array([al, be]) - y) ** 2).mean()))
    log(f"KL formula against integration: largest |difference| {kl_res:.1e}")
    log(f"Monte Carlo against exact: largest |difference| / s.e. = {z:.2f} over {len(rows)} values of n")
    log(f"true reward peaks at n = {n_peak} (exact, integer n), value {g_peak:.3f}; KL there {math.log(n_peak) - (n_peak - 1) / n_peak:.2f} nats")
    log(f"fit gain(d) = d (alpha - beta d): alpha {al:.3f}, beta {be:.3f}, peak d* = {al / (2 * be):.2f} "
        f"(KL {(al / (2 * be)) ** 2:.2f}), rms residual {rms:.3f} on gains from 0 to {y.max():.2f}")
    assert kl_res < 1e-4 and z < 4.5
    R["bon"] = dict(rows=rows, n_peak=n_peak, g_peak=g_peak, kl_peak=math.log(n_peak) - (n_peak - 1) / n_peak,
                    fit=dict(alpha=float(al), beta=float(be), rms=rms, d_star=float(al / (2 * be))),
                    kl_res=kl_res, z_max=z, runs=runs, best_pow2=best["n"])


# ------------------------------------------------------------------ B. scores or comparisons
def fit_scores(F, y):
    A = np.hstack([F, np.ones((len(F), 1))])
    w, *_ = np.linalg.lstsq(A, y, rcond=None)
    return w[:-1]


def fit_comparisons(D, z, l2=1e-3, iters=60):
    """Logistic regression without intercept on feature differences D (n, d), labels z in {0, 1}. Newton's method."""
    w = np.zeros(D.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(D @ w, -50, 50)))
        g = D.T @ (p - z) + l2 * w
        Hm = (D * (p * (1 - p))[:, None]).T @ D + l2 * np.eye(D.shape[1])
        step = np.linalg.solve(Hm, g)
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return w


def accuracy(w, w_star):
    """Fraction of random clip pairs ordered as the true reward orders them: 1 - angle / pi (exact for Gaussian features)."""
    c = float(w @ w_star / (np.linalg.norm(w) * np.linalg.norm(w_star) + 1e-300))
    return 1 - math.acos(max(-1.0, min(1.0, c))) / math.pi


def part_b():
    log("\n## B. Scores or comparisons: held-out pairwise accuracy of the learned reward")
    d, T, sigma, raters = 6, 10, 0.5, 20
    seeds = 60 if QUICK else 400
    Ns = [8, 16, 32, 64, 128, 256, 512, 1024]
    taus = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    log(f"d = {d} features, clips of T = {T} steps, rater noise sd {sigma}, {raters} raters, {seeds} seeds; accuracy = 1 - angle(w, w*)/pi")
    acc = {(k, tau, N): [] for k in ("score", "compare") for tau in taus for N in Ns}
    for seed in range(seeds):
        rng = np.random.default_rng(1000 + seed)
        w_star = rng.normal(size=d)
        w_star /= np.linalg.norm(w_star) * math.sqrt(T)             # the true return of a clip has sd 1
        Nmax = Ns[-1]
        F1, F2 = rng.normal(0, math.sqrt(T), (2, Nmax, d))          # summed features of clips
        who1, who2 = rng.integers(raters, size=(2, Nmax))
        e1, e2, e3 = rng.normal(0, sigma, (3, Nmax))
        offsets = rng.normal(size=raters)                           # scaled by tau below
        R1, R2 = F1 @ w_star, F2 @ w_star
        for tau in taus:
            b = tau * offsets
            y = R1 + b[who1] + e1                                   # a score: the rater's own number
            z = ((R1 + e2) - (R2 + e3) > 0).astype(float)           # one rater compares two clips: b cancels
            for N in Ns:
                acc[("score", tau, N)].append(accuracy(fit_scores(F1[:N], y[:N]), w_star))
                acc[("compare", tau, N)].append(accuracy(fit_comparisons(F1[:N] - F2[:N], z[:N]), w_star))
        if seed == 0:                                               # sampled check of the angle formula
            P1, P2 = rng.normal(0, math.sqrt(T), (2, 200000, d))
            w = fit_scores(F1[:64], (R1 + e1)[:64])
            samp = float(((P1 - P2) @ w > 0).astype(int).__eq__(((P1 - P2) @ w_star > 0).astype(int)).mean())
            log(f"angle formula {accuracy(w, w_star):.4f} against 200,000 sampled pairs {samp:.4f}")
            R["angle_check"] = [accuracy(w, w_star), samp]
    out = {}
    for tau in taus:
        out[str(tau)] = {}
        for k in ("score", "compare"):
            m = [float(np.mean(acc[(k, tau, N)])) for N in Ns]
            se = [float(np.std(acc[(k, tau, N)], ddof=1) / math.sqrt(seeds)) for N in Ns]
            out[str(tau)][k] = dict(mean=m, se=se)
        diff = [np.array(acc[("compare", tau, N)]) - np.array(acc[("score", tau, N)]) for N in Ns]
        out[str(tau)]["diff"] = dict(mean=[float(x.mean()) for x in diff], se=[float(x.std(ddof=1) / math.sqrt(seeds)) for x in diff])
        log(f"tau={tau:3.1f}  " + "  ".join(f"N={N}: score {out[str(tau)]['score']['mean'][i]:.3f} compare {out[str(tau)]['compare']['mean'][i]:.3f}"
                                         f" (diff {out[str(tau)]['diff']['mean'][i]:+.3f} +- {out[str(tau)]['diff']['se'][i]:.3f})"
                                         for i, N in enumerate(Ns) if N in (32, 128, 512)))
    R["prefs"] = dict(Ns=Ns, taus=taus, seeds=seeds, sigma=sigma, d=d, T=T, raters=raters, acc=out)


# ------------------------------------------------------------------ C. the KL dial
PI_REF = [0.30, 0.20, 0.15, 0.12, 0.10, 0.07, 0.05, 0.01]
REWARD = [0.6, 1.0, 0.2, -0.3, 1.4, 0.4, -0.8, -1.0]
PROXY = REWARD[:-1] + [3.0]                       # the reward model's blind spot: y8 scores 3.0, its true reward is -1.0


def kl_opt(beta, r):
    lo = np.log(PI_REF) + np.array(r) / beta
    p = np.exp(lo - lo.max())
    return p / p.sum()


def part_c():
    log("\n## C. KL-regularised optimum pi* = pi_ref exp(r / beta) / Z against mirror ascent")
    ref = np.array(PI_REF)
    worst = 0.0
    table = []
    for r, name in ((REWARD, "true reward"), (PROXY, "reward model with a blind spot")):
        for beta in (0.1, 0.3, 1.0, 3.0):
            p_cf = kl_opt(beta, r)
            p = ref.copy()                        # mirror ascent on the simplex: p <- p exp(eta * gradient) / Z, eta = 0.5 / beta
            for _ in range(200):                  # gradient of E_p[r] - beta KL(p || ref) is r - beta (log p/ref + 1)
                lo = np.log(p) + 0.5 / beta * (np.array(r) - beta * np.log(p / ref))
                p = np.exp(lo - lo.max()); p /= p.sum()
            err = float(np.abs(p - p_cf).max())
            worst = max(worst, err)
            obj = lambda q: (q * np.array(r)).sum(-1) - beta * (q * np.log(q / ref)).sum(-1)
            pert = np.random.default_rng(7).dirichlet(np.ones(8), 20000)
            trials = np.vstack([(1 - w) * p_cf + w * pert[i::4] for i, w in enumerate((0.3, 0.1, 0.01, 0.001))])
            gap = float(obj(p_cf) - obj(trials).max())     # > 0: no random nearby distribution does better
            assert gap > 0, gap
            er = float((p_cf * np.array(REWARD)).sum())
            kl = float((p_cf * np.log(p_cf / ref)).sum())
            table.append(dict(reward=name, beta=beta, true_reward=er, kl=kl, err=err, gap=gap, p8=float(p_cf[-1])))
            log(f"{name:32s} beta={beta:4.1f}  E[true r]={er:6.3f}  KL={kl:5.3f}  pi*(y8)={p_cf[-1]:.3f}  |closed form - mirror ascent| {err:.1e}  best of 20,000 perturbations is {gap:.1e} lower")
    log(f"largest difference between the two routes: {worst:.1e}")
    assert worst < 1e-9
    R["dial"] = dict(pi_ref=PI_REF, reward=REWARD, proxy=PROXY, table=table, worst=worst,
                     ref_true_reward=float((ref * np.array(REWARD)).sum()))


def main():
    t0 = time.time()
    log(f"# ch02 toys  numpy {np.__version__}  {'QUICK' if QUICK else 'full'} run")
    part_a()
    part_b()
    part_c()
    text = json.dumps(R, separators=(",", ":"))
    out = HERE / "data" / "ch02-results.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(text, encoding="utf-8")
    if not QUICK:
        (HERE / "assets").mkdir(exist_ok=True)
        (HERE / "assets" / "ch02-data.js").write_text(
            "/* Generated by checks/ch02_toys.py from data/ch02-results.json. Do not edit. */\nwindow.CH02 = " + text + ";\n", encoding="utf-8")
    log(f"\nwrote data/ch02-results.json ({out.stat().st_size} bytes)  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
