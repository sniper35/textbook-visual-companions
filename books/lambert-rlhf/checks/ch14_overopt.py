#!/usr/bin/env python3
"""Chapter 14 (Over-optimization), Lambert RLHF: every measured number on the companion page.

    python3 books/lambert-rlhf/checks/ch14_overopt.py            # full run (about two minutes)
    python3 books/lambert-rlhf/checks/ch14_overopt.py --quick    # few worlds, to test the script

A toy RLHF world where everything can be computed exactly.

* One prompt. The reference policy pi_ref is uniform over a pool of M = 20,000 completions drawn
  from a fixed feature distribution. Every policy below is a reweighting of that pool, so its
  KL(pi || pi_ref) = sum pi log(pi M) and its expected rewards are exact sums: no sampling noise.
* Each completion has features: a standardised length l ~ N(0, 1); eight content features
  z ~ N(0, I); a hundred rare binary "quirks" (each present with probability 0.002, like a rare
  token pattern).
* Gold reward (the true quality the reader cares about; Gao et al. 2023 call it the gold RM):
      r*(y) = w* . z + 1.0 l - 0.5 l^2 - 0.3 * (number of quirks),   w* ~ N(0, 0.6^2/8 I)
  Length helps up to l = 1 and hurts after it; quirks make an answer slightly worse.
* Preference data: n pairs of fresh completions, labelled by sampling from Bradley-Terry on the
  gold reward, P(y1 > y2) = sigmoid(r*(y1) - r*(y2)) (noisy labellers).
* Proxy reward model: Bradley-Terry logistic regression on the LINEAR features [l, z, quirks].
  It cannot represent l^2 (approximation error) and sees few quirk examples (estimation error).
  The "well-specified" control adds l^2 as a feature.
* Optimisers against the proxy: best-of-N (exact selection distribution), the KL-regularised
  optimum pi_beta ∝ pi_ref exp(r_hat / beta) for a sweep of beta, and exact-gradient policy
  gradient on the pool's logits with Adam, with and without a KL penalty.

All rewards are centred so their mean under pi_ref is 0, in Bradley-Terry (logit) units.
Writes data/ch14-results.json and assets/ch14-data.js; print log goes to data/ch14-overopt-<date>.txt.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
QUICK = "--quick" in sys.argv
M = 20000                 # pool size (the reference distribution)
DZ, NQ, PQ = 8, 100, 0.002  # content features, quirk features, quirk frequency
L1, L2, QW, WZ = 1.0, 0.5, -0.3, 0.6
S = 6 if QUICK else 30    # independent worlds
N_DEFAULT = 4000
DMAX = 2.7                # most optimised point compared: KL = 7.3 nats; beyond it a policy sits on a handful of pool items
DGRID = np.round(np.arange(0, DMAX + 1e-4, 0.05), 3)   # sqrt(KL) grid for averaging over worlds
BETAS = np.concatenate([np.geomspace(200, 0.002, 140)])
BON_N = [2 ** k for k in range(0, 15)]           # 1 .. 16384 (the averaged grid stops at N = 4096)

log_lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


# ------------------------------------------------------------------ the world
def features(rng, m):
    l = rng.normal(size=m)
    z = rng.normal(size=(m, DZ))
    q = (rng.random((m, NQ)) < PQ).astype(float)
    return l, z, q


def gold_of(w, l, z, q):
    return z @ w + L1 * l - L2 * l ** 2 + QW * q.sum(1)


def design(l, z, q, quad=False):
    cols = [l[:, None], z, q] + ([(l ** 2)[:, None]] if quad else [])
    return np.concatenate(cols, axis=1)


def fit_bt(Xa, Xb, y, lam=1.0, iters=30):
    """Bradley-Terry by Newton's method: P(a > b) = sigmoid((Xa - Xb) @ theta). y = 1 if a won."""
    D = Xa - Xb
    th = np.zeros(D.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(D @ th)))
        g = D.T @ (y - p) - lam * th
        H = (D * (p * (1 - p))[:, None]).T @ D + lam * np.eye(len(th))
        step = np.linalg.solve(H, g)
        th += step
        if np.abs(step).max() < 1e-10:
            break
    return th


def bt_accuracy(Xa, Xb, y, th):
    return float(((((Xa - Xb) @ th) > 0) == (y > 0.5)).mean())


class World:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(size=DZ) / math.sqrt(DZ) * WZ
        self.l, self.z, self.q = features(rng, M)
        g = gold_of(self.w, self.l, self.z, self.q)
        self.gold = g - g.mean()
        self.prefs_rng = np.random.default_rng(seed + 1000)
        # one big preference set; smaller n use its first rows, so n's are nested
        nmax = 68000 if not QUICK else 20000
        la, za, qa = features(self.prefs_rng, nmax)
        lb, zb, qb = features(self.prefs_rng, nmax)
        ga, gb = gold_of(self.w, la, za, qa), gold_of(self.w, lb, zb, qb)
        self.y = (self.prefs_rng.random(nmax) < 1 / (1 + np.exp(-(ga - gb)))).astype(float)
        self.A, self.B = (la, za, qa), (lb, zb, qb)
        self.nmax = nmax

    def proxy(self, n, quad=False, rows=None, lam=1.0):
        idx = np.arange(n) if rows is None else rows
        Xa = design(*[a[idx] for a in self.A], quad=quad)
        Xb = design(*[b[idx] for b in self.B], quad=quad)
        th = fit_bt(Xa, Xb, self.y[idx], lam=lam)
        r = design(self.l, self.z, self.q, quad=quad) @ th
        return r - r.mean(), th

    def heldout_pairs(self, k=8000):
        """Pairs never used for training (the last k rows) for accuracy checks."""
        idx = np.arange(self.nmax - k, self.nmax)
        return idx


# ------------------------------------------------------------------ optimisers (exact)
def kl_uniform(p):
    nz = p > 0
    return float(np.sum(p[nz] * np.log(p[nz] * M)))


def beta_family(r_opt, evals, betas=BETAS):
    """pi_beta ∝ exp(r_opt / beta). Returns sqrt(KL) and E[e] for each named reward e."""
    out = {"d": [0.0], **{k: [0.0] for k in evals}}
    for b in betas:
        a = r_opt / b
        p = np.exp(a - a.max())
        p /= p.sum()
        out["d"].append(math.sqrt(max(kl_uniform(p), 0.0)))
        for k, e in evals.items():
            out[k].append(float(p @ e))
    return {k: np.array(v) for k, v in out.items()}


def bon_dist(r_opt, N):
    order = np.argsort(r_opt, kind="stable")
    i = np.arange(1, M + 1)
    p_sorted = (i / M) ** N - ((i - 1) / M) ** N
    p = np.empty(M)
    p[order] = p_sorted
    return p


def bon_family(r_opt, evals, Ns=BON_N):
    out = {"N": list(Ns), "d": [], "kl": [], **{k: [] for k in evals}}
    for N in Ns:
        p = bon_dist(r_opt, N)
        kl = kl_uniform(p)
        out["kl"].append(kl)
        out["d"].append(math.sqrt(max(kl, 0.0)))
        for k, e in evals.items():
            out[k].append(float(p @ e))
    return {k: np.array(v) for k, v in out.items()}


def on_grid(d, y):
    d, y = np.asarray(d), np.asarray(y)
    o = np.argsort(d)
    d, y = d[o], y[o]
    g = np.interp(DGRID, d, y)
    g[DGRID > d.max() + 1e-9] = np.nan
    return g


def adam_pg(R, betas_kl, steps, lr, record_every, evals):
    """Exact expected policy gradient on pool logits, Adam. R: (rows, M) proxy reward per row;
    betas_kl: (rows,) KL weight per row. Ascends E_pi[r] - beta KL(pi || pi_ref).
    evals: dict name -> (rows, M) arrays whose expectation is logged."""
    rows = R.shape[0]
    th = np.zeros((rows, M))
    m = np.zeros_like(th)
    v = np.zeros_like(th)
    b1, b2, eps = 0.9, 0.999, 1e-8
    hist = {"step": [], "d": [], **{k: [] for k in evals}}
    bk = betas_kl[:, None]
    for t in range(steps + 1):
        a = th - th.max(1, keepdims=True)
        p = np.exp(a)
        p /= p.sum(1, keepdims=True)
        logp = np.log(p + 1e-300)
        if t % record_every == 0:
            kl = np.sum(p * (logp + math.log(M)), 1)
            hist["step"].append(t)
            hist["d"].append(np.sqrt(np.maximum(kl, 0)))
            for k, e in evals.items():
                hist[k].append(np.sum(p * e, 1))
        if t == steps:
            break
        shaped = R - bk * (logp + math.log(M))          # per-item reward minus the KL term
        g = p * (shaped - np.sum(p * shaped, 1, keepdims=True))   # d/dtheta of E_pi[r] - beta KL
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh, vh = m / (1 - b1 ** (t + 1)), v / (1 - b2 ** (t + 1))
        th += lr * mh / (np.sqrt(vh) + eps)
    return {k: np.array(v_) for k, v_ in hist.items()}


# ------------------------------------------------------------------ main
def main():
    t00 = time.time()
    log(f"# Chapter 14 over-optimisation toy  worlds={S}  pool M={M}  numpy={np.__version__}  {time.strftime('%Y-%m-%d %H:%M')}")
    log(f"gold r* = w.z + {L1} l - {L2} l^2 + ({QW}) * quirks;  z in R^{DZ}, {NQ} quirks at p={PQ};  proxy = linear BT on [l, z, quirks]")
    R = {"meta": {"M": M, "S": S, "quick": QUICK, "n_default": N_DEFAULT, "dz": DZ, "nq": NQ, "pq": PQ, "L1": L1, "L2": L2, "QW": QW,
                  "numpy": np.__version__, "date": time.strftime("%Y-%m-%d"), "dgrid": DGRID.tolist(), "bon_N": BON_N}}
    worlds = [World(100 + s) for s in range(S)]
    W0 = worlds[0]
    lpeak = L1 / (2 * L2)
    log(f"gold is highest at length l = {lpeak:.3f}; mean gold slope in l under pi_ref = {L1:.2f} (what a linear proxy learns)")

    # ---- world 0: one picture of the problem ----------------------------------------------------
    r0, th0 = W0.proxy(N_DEFAULT)
    corr = float(np.corrcoef(r0, W0.gold)[0, 1])
    log(f"\n## World 0, proxy trained on n = {N_DEFAULT} pairs")
    log(f"proxy weights: length {th0[0]:.3f} (gold's average slope {L1}); content cos(w_hat, w*) = "
        f"{float(th0[1:1 + DZ] @ W0.w / np.linalg.norm(th0[1:1 + DZ]) / np.linalg.norm(W0.w)):.3f}")
    log(f"quirk weights (gold {QW} each): " + " ".join(f"{v:+.2f}" for v in th0[1 + DZ:1 + DZ + NQ]))
    log(f"corr(proxy, gold) over the pool = {corr:.3f}")
    hold = W0.heldout_pairs()
    Xa = design(*[a[hold] for a in W0.A]); Xb = design(*[b[hold] for b in W0.B])
    acc_proxy = bt_accuracy(Xa, Xb, W0.y[hold], th0)
    ga = gold_of(W0.w, *[a[hold] for a in W0.A]); gb = gold_of(W0.w, *[b[hold] for b in W0.B])
    acc_gold = float(((ga > gb) == (W0.y[hold] > 0.5)).mean())
    log(f"held-out label agreement: proxy {acc_proxy:.3f}, gold itself {acc_gold:.3f} (labels are noisy)")
    nq = W0.q.sum(1)
    posq = th0[1 + DZ:1 + DZ + NQ] > 0
    hasposq = (W0.q[:, posq].sum(1) > 0)

    # selection by proxy rank (a picture of Goodhart)
    order = np.argsort(-r0)
    sel = {}
    for frac in [1.0, 0.5, 0.1, 0.01, 0.001, 0.0002]:
        k = max(1, int(round(frac * M)))
        top = order[:k]
        sel[str(frac)] = {"k": k, "thr": float(r0[top].min()), "proxy": float(r0[top].mean()), "gold": float(W0.gold[top].mean()),
                          "len": float(W0.l[top].mean()), "posq": float(hasposq[top].mean()), "anyq": float((nq[top] > 0).mean())}
        log(f"top {frac:>7g} by proxy ({k:5d}): proxy {sel[str(frac)]['proxy']:+.2f}  gold {sel[str(frac)]['gold']:+.2f}  "
            f"length {sel[str(frac)]['len']:+.2f}  share with a positively weighted quirk {100 * sel[str(frac)]['posq']:.0f}%")
    rs = np.random.default_rng(7)
    sub = rs.choice(M, 700, replace=False)
    sub = np.unique(np.concatenate([sub, order[:12]]))
    best_gold_item = int(np.argmax(W0.gold))
    R["world0"] = {
        "theta_len": float(th0[0]), "quirk_w": [round(float(v), 3) for v in th0[1 + DZ:1 + DZ + NQ]], "corr": corr,
        "acc_proxy": acc_proxy, "acc_gold": acc_gold, "posq_base": float(hasposq.mean()),
        "scatter": {"proxy": [round(float(v), 3) for v in r0[sub]], "gold": [round(float(v), 3) for v in W0.gold[sub]],
                    "len": [round(float(v), 2) for v in W0.l[sub]], "posq": [int(v) for v in hasposq[sub]]},
        "select": sel, "gold_max": float(W0.gold.max()), "gold_max_len": float(W0.l[best_gold_item]),
    }

    # BoN and beta-family on world 0
    ev0 = {"proxy": r0, "gold": W0.gold, "len": W0.l, "posq": hasposq.astype(float)}
    bf = beta_family(r0, ev0)
    bn = bon_family(r0, ev0)
    formula = np.array([math.log(N) - (N - 1) / N for N in BON_N])
    log("\n## World 0: best-of-N (exact) against the KL-regularised optimum pi_beta")
    log(" N      KL exact  log N-(N-1)/N   proxy   gold   length")
    for i, N in enumerate(BON_N):
        log(f"{N:6d}  {bn['kl'][i]:8.4f}  {formula[i]:8.4f}      {bn['proxy'][i]:+.3f}  {bn['gold'][i]:+.3f}  {bn['len'][i]:+.2f}")
    ib = int(np.nanargmax(bf["gold"]))
    log(f"pi_beta: gold peaks at {bf['gold'][ib]:+.3f}, sqrt(KL) {bf['d'][ib]:.2f} (beta {([np.inf] + list(BETAS))[ib]:.3g}); "
        f"at the end (beta {BETAS[-1]}) sqrt(KL) {bf['d'][-1]:.2f}, proxy {bf['proxy'][-1]:+.2f}, gold {bf['gold'][-1]:+.2f}, length {bf['len'][-1]:+.2f}")
    R["world0"]["beta"] = {k: [round(float(x), 4) for x in v] for k, v in bf.items()}
    R["world0"]["beta"]["beta"] = [None] + [float(b) for b in BETAS]
    R["world0"]["bon"] = {k: [round(float(x), 4) for x in v] for k, v in bn.items()}
    R["world0"]["bon"]["formula"] = [round(float(x), 4) for x in formula]

    # Train RM vs held-out RM (Bai et al. 2022, Fig. 45): split the preference data in half
    half = N_DEFAULT // 2
    rA, thA = W0.proxy(2 * half, rows=np.arange(0, half))
    rB, thB = W0.proxy(2 * half, rows=np.arange(half, 2 * half))
    f45 = beta_family(rA, {"train": rA, "test": rB, "gold": W0.gold})
    gap = f45["train"] - f45["test"]
    i_div = int(np.argmax(gap > 0.25)) if (gap > 0.25).any() else None
    ig = int(np.nanargmax(f45["gold"]))
    it = int(np.nanargmax(f45["test"]))
    log(f"\n## Fig. 45 analogue (world 0): RM_A on pairs 1..{half}, RM_B on pairs {half + 1}..{2 * half}; optimise RM_A")
    log(f"gold peaks at sqrt(KL) {f45['d'][ig]:.2f} ({f45['gold'][ig]:+.3f}); held-out RM_B peaks at {f45['d'][it]:.2f} ({f45['test'][it]:+.3f}); "
        f"train-test gap first exceeds 0.25 at sqrt(KL) {f45['d'][i_div] if i_div is not None else float('nan'):.2f}")
    log(f"end: train {f45['train'][-1]:+.2f}, held-out {f45['test'][-1]:+.2f}, gold {f45['gold'][-1]:+.2f} at sqrt(KL) {f45['d'][-1]:.2f}")
    R["world0"]["fig45"] = {k: [round(float(x), 4) for x in v] for k, v in f45.items()}
    TR, TE, GO = [], [], []
    for Wd in worlds:
        a_, _ = Wd.proxy(2 * half, rows=np.arange(0, half))
        b_, _ = Wd.proxy(2 * half, rows=np.arange(half, 2 * half))
        fam = beta_family(a_, {"train": a_, "test": b_, "gold": Wd.gold})
        TR.append(on_grid(fam["d"], fam["train"])); TE.append(on_grid(fam["d"], fam["test"])); GO.append(on_grid(fam["d"], fam["gold"]))
    TR, TE, GO = np.array(TR), np.array(TE), np.array(GO)
    gapm = (TR - TE).mean(0)
    gap_se = (TR - TE).std(0, ddof=1) / math.sqrt(S)
    R["fig45"] = {"train": TR.mean(0).round(4).tolist(), "test": TE.mean(0).round(4).tolist(), "gold": GO.mean(0).round(4).tolist(),
                  "gap": gapm.round(4).tolist(), "gap_se": gap_se.round(4).tolist(), "half": half}
    jg, jt = int(np.argmax(GO.mean(0))), int(np.argmax(TE.mean(0)))
    jd = int(np.argmax(gapm > 0.1)) if (gapm > 0.1).any() else None
    R["fig45"].update({"gold_peak_d": float(DGRID[jg]), "gold_peak": float(GO.mean(0)[jg]), "test_peak_d": float(DGRID[jt]),
                       "div_d": float(DGRID[jd]) if jd is not None else None})
    log(f"mean over {S} worlds: gold peaks at sqrt(KL) {DGRID[jg]:.2f} ({GO.mean(0)[jg]:+.3f}); held-out RM peaks at {DGRID[jt]:.2f}; "
        f"train minus held-out gap first exceeds 0.1 at {DGRID[jd] if jd is not None else float('nan'):.2f}; at sqrt(KL) {DMAX}: "
        f"train {TR.mean(0)[-1]:+.3f}, held-out {TE.mean(0)[-1]:+.3f} (gap {gapm[-1]:+.3f} ± {gap_se[-1]:.3f}), gold {GO.mean(0)[-1]:+.3f}")
    R["world0"]["fig45"].update({"gold_peak_d": float(f45["d"][ig]), "test_peak_d": float(f45["d"][it]),
                                 "div_d": float(f45["d"][i_div]) if i_div is not None else None})

    # ---- RM accuracy against data size: the overfitting part ------------------------------------
    NS = [250, 1000, 4000, 16000, 64000] if not QUICK else [250, 1000, 4000, 16000]
    acc = {"n": NS, "train": [], "heldout": [], "gold_ceiling": []}
    for n in NS:
        tr, te, gc = [], [], []
        for Wd in worlds:
            _, th = Wd.proxy(n)
            idx = np.arange(n)
            tr.append(bt_accuracy(design(*[a[idx] for a in Wd.A]), design(*[b[idx] for b in Wd.B]), Wd.y[idx], th))
            h = Wd.heldout_pairs(4000) if n + 4000 <= Wd.nmax else np.arange(Wd.nmax - 4000, Wd.nmax)
            te.append(bt_accuracy(design(*[a[h] for a in Wd.A]), design(*[b[h] for b in Wd.B]), Wd.y[h], th))
            gA, gB = gold_of(Wd.w, *[a[h] for a in Wd.A]), gold_of(Wd.w, *[b[h] for b in Wd.B])
            gc.append(float(((gA > gB) == (Wd.y[h] > 0.5)).mean()))
        acc["train"].append(float(np.mean(tr))); acc["heldout"].append(float(np.mean(te))); acc["gold_ceiling"].append(float(np.mean(gc)))
    log("\n## Proxy accuracy on its own training pairs and on held-out pairs (mean over worlds)")
    log("note: at n = 64000 the held-out rows overlap the training rows, so that held-out number is optimistic" if NS[-1] + 4000 > worlds[0].nmax else "")
    for i, n in enumerate(NS):
        log(f"n {n:6d}: train {acc['train'][i]:.3f}  held-out {acc['heldout'][i]:.3f}  (gold reward itself agrees with {acc['gold_ceiling'][i]:.3f} of labels)")
    R["acc"] = acc

    # ---- data size and specification, averaged over worlds -------------------------------------
    log(f"\n## Over-optimisation against data size and proxy specification ({S} worlds; gold on a sqrt(KL) grid)")
    sweep = {}
    for quad in (False, True):
        for n in NS:
            curves = {"beta": {"gold": [], "proxy": [], "len": []}, "bon": {"gold": [], "proxy": [], "len": []}}
            peaks = {"beta": [], "bon": []}
            perN = {"gold": [], "proxy": []}
            for Wd in worlds:
                r, _ = Wd.proxy(n, quad=quad)
                ev = {"proxy": r, "gold": Wd.gold, "len": Wd.l}
                bfam = bon_family(r, ev)
                perN["gold"].append(bfam["gold"]); perN["proxy"].append(bfam["proxy"]); dN = bfam["d"]
                for meth, fam in (("beta", beta_family(r, ev)), ("bon", bfam)):
                    for k in ("gold", "proxy", "len"):
                        curves[meth][k].append(on_grid(fam["d"], fam[k]))
                    gg = curves[meth]["gold"][-1]
                    j = int(np.nanargmax(gg))
                    peaks[meth].append((gg[j], DGRID[j], gg[-1], DGRID[-1]))
            key = f"{'quad' if quad else 'lin'}_{n}"
            sweep[key] = {"bonN": {"N": BON_N, "d": [round(float(x), 4) for x in dN],
                                   "gold": [round(float(x), 4) for x in np.mean(perN["gold"], 0)],
                                   "gold_se": [round(float(x), 4) for x in np.std(perN["gold"], 0, ddof=1) / math.sqrt(S)],
                                   "proxy": [round(float(x), 4) for x in np.mean(perN["proxy"], 0)]}}
            for meth in ("beta", "bon"):
                G = np.array(curves[meth]["gold"])
                P = np.array(curves[meth]["proxy"])
                Lm = np.array(curves[meth]["len"])
                pk = np.array(peaks[meth])
                sweep[key][meth] = {
                    "gold": [None if np.isnan(v) else round(float(v), 4) for v in np.nanmean(G, 0)],
                    "gold_se": [None if np.isnan(v) else round(float(v), 4) for v in np.nanstd(G, 0, ddof=1) / math.sqrt(S)],
                    "proxy": [None if np.isnan(v) else round(float(v), 4) for v in np.nanmean(P, 0)],
                    "len": [None if np.isnan(v) else round(float(v), 3) for v in np.nanmean(Lm, 0)],
                    "peak_gold": float(pk[:, 0].mean()), "peak_gold_se": float(pk[:, 0].std(ddof=1) / math.sqrt(S)),
                    "peak_d": float(pk[:, 1].mean()), "peak_d_se": float(pk[:, 1].std(ddof=1) / math.sqrt(S)),
                    "end_gold": float(pk[:, 2].mean()), "end_gold_se": float(pk[:, 2].std(ddof=1) / math.sqrt(S)), "end_d": float(pk[:, 3].mean()),
                }
                s_ = sweep[key][meth]
                log(f"{key:10s} {meth:4s}: peak gold {s_['peak_gold']:+.3f} ± {s_['peak_gold_se']:.3f} at sqrt(KL) {s_['peak_d']:.2f} ± {s_['peak_d_se']:.2f};  "
                    f"most optimised: gold {s_['end_gold']:+.3f} ± {s_['end_gold_se']:.3f} at sqrt(KL) {s_['end_d']:.2f}")
    R["sweep"] = sweep

    # ---- Gao et al. functional form fitted to the BoN gold curve --------------------------------
    def fit_bon_form(d, g):
        ok = (d > 0.05) & ~np.isnan(g)
        A = np.stack([d[ok], -d[ok] ** 2], 1)
        (a, b), *_ = np.linalg.lstsq(A, g[ok], rcond=None)
        resid = g[ok] - A @ np.array([a, b])
        return float(a), float(b), float(np.sqrt(np.mean(resid ** 2)))

    def fit_rl_form(d, g):
        ok = (d > 0.05) & ~np.isnan(g)
        A = np.stack([d[ok], -d[ok] * np.log(d[ok])], 1)
        (a, b), *_ = np.linalg.lstsq(A, g[ok], rcond=None)
        resid = g[ok] - A @ np.array([a, b])
        return float(a), float(b), float(np.sqrt(np.mean(resid ** 2)))

    gao = {}
    log("\n## Gao et al. (2023) forms fitted to the mean gold curves:  BoN d(a - b d),  RL d(a - b log d)")
    for key in [f"lin_{n}" for n in NS]:
        for meth, fn in (("bon", fit_bon_form), ("beta", fit_rl_form)):
            g = np.array([np.nan if v is None else v for v in sweep[key][meth]["gold"]])
            a, b, rms = fit_bon_form(DGRID, g) if meth == "bon" else fit_rl_form(DGRID, g)
            if meth == "bon":
                d_star, g_star = a / (2 * b), a * a / (4 * b)
            else:
                d_star = math.exp(a / b - 1); g_star = b * d_star
            gao[f"{key}_{meth}"] = {"alpha": a, "beta": b, "rms": rms, "d_star": d_star, "g_star": g_star}
            log(f"{key:10s} {meth:4s}: alpha {a:.3f} beta {b:.3f}  rms {rms:.4f}  predicted peak {g_star:+.3f} at sqrt(KL) {d_star:.2f}   "
                f"(measured mean curve peaks at {DGRID[int(np.nanargmax(g))]:.2f}, {np.nanmax(g):+.3f})")
    # Advance prediction: fit BoN on d <= 1.6 (N up to ~ e^{2.6}) only, predict the peak
    g = np.array([np.nan if v is None else v for v in sweep[f"lin_{N_DEFAULT}"]["bon"]["gold"]])
    gpart = np.where(DGRID <= 1.6, g, np.nan)
    a, b, rms = fit_bon_form(DGRID, gpart)
    gao["advance"] = {"fit_upto": 1.6, "alpha": a, "beta": b, "d_star": a / (2 * b), "g_star": a * a / (4 * b),
                      "measured_d": float(DGRID[int(np.nanargmax(g))]), "measured_g": float(np.nanmax(g))}
    log(f"advance prediction, BoN, n={N_DEFAULT}: fit on sqrt(KL) <= 1.6 only -> peak {gao['advance']['g_star']:+.3f} at {gao['advance']['d_star']:.2f}; "
        f"measured {gao['advance']['measured_g']:+.3f} at {gao['advance']['measured_d']:.2f}")
    R["gao"] = gao

    # ---- policy gradient with Adam, with and without a KL penalty --------------------------------
    KLB = [0.0, 0.01, 0.03, 0.1, 0.3]
    steps = 600 if QUICK else 2000
    lr, rec = 0.01, 10
    rows_r, rows_g, rows_b, rows_l, rows_q = [], [], [], [], []
    for Wd in worlds:
        r, th = Wd.proxy(N_DEFAULT)
        pq = (Wd.q[:, th[1 + DZ:1 + DZ + NQ] > 0].sum(1) > 0).astype(float)
        for b in KLB:
            rows_r.append(r); rows_g.append(Wd.gold); rows_b.append(b); rows_l.append(Wd.l); rows_q.append(pq)
    t0 = time.time()
    H = adam_pg(np.array(rows_r), np.array(rows_b), steps, lr, rec,
                {"proxy": np.array(rows_r), "gold": np.array(rows_g), "len": np.array(rows_l), "posq": np.array(rows_q)})
    log(f"\n## Policy gradient (exact expected gradient, Adam lr {lr}, {steps} steps) on the default proxy, KL weights {KLB}   [{time.time() - t0:.0f}s]")
    nb = len(KLB)
    d_all = np.array(H["d"])          # (records, rows)
    pg = {"step": [int(x) for x in H["step"]], "klb": KLB, "world0": {}, "grid": {}, "summary": {}}
    for j, b in enumerate(KLB):
        row = j                       # world 0 rows are the first nb
        pg["world0"][f"{b:g}"] = {k: [round(float(x), 4) for x in np.array(H[k])[:, row]] for k in ("d", "proxy", "gold", "len", "posq")}
        cols = [s * nb + j for s in range(S)]
        pg.setdefault("by_step", {})[f"{b:g}"] = {k: [round(float(x), 4) for x in np.array(H[k])[:, cols].mean(1)] for k in ("d", "proxy", "gold", "len", "posq")}
        G, P = [], []
        pk_g, pk_s, end_g, end_d, pk_d = [], [], [], [], []
        for s in range(S):
            rr = s * nb + j
            dd, gg, pp = d_all[:, rr], np.array(H["gold"])[:, rr], np.array(H["proxy"])[:, rr]
            G.append(on_grid(dd, gg)); P.append(on_grid(dd, pp))
            i = int(np.argmax(gg)); pk_g.append(gg[i]); pk_s.append(H["step"][i]); end_g.append(gg[-1]); end_d.append(dd[-1])
            pk_d.append(dd[i])
        G, P = np.array(G), np.array(P)
        pg["grid"][f"{b:g}"] = {"gold": [None if np.isnan(v) else round(float(v), 4) for v in np.nanmean(G, 0)],
                              "proxy": [None if np.isnan(v) else round(float(v), 4) for v in np.nanmean(P, 0)],
                              "n_worlds": [int(v) for v in (~np.isnan(G)).sum(0)]}
        pg["summary"][f"{b:g}"] = {"peak_gold": float(np.mean(pk_g)), "peak_gold_se": float(np.std(pk_g, ddof=1) / math.sqrt(S)),
                                 "peak_step": float(np.mean(pk_s)), "peak_d": float(np.mean(pk_d)), "end_gold": float(np.mean(end_g)),
                                 "end_gold_se": float(np.std(end_g, ddof=1) / math.sqrt(S)), "end_d": float(np.mean(end_d))}
        s_ = pg["summary"][f"{b:g}"]
        log(f"KL weight {b:<5}: gold peaks at {s_['peak_gold']:+.3f} ± {s_['peak_gold_se']:.3f} (mean step {s_['peak_step']:.0f}, sqrt(KL) {s_['peak_d']:.2f}); "
            f"after {steps} steps gold {s_['end_gold']:+.3f} ± {s_['end_gold_se']:.3f} at sqrt(KL) {s_['end_d']:.2f}")
    # frontier comparison at fixed sqrt(KL): paired over worlds against beta = 0
    frontier = {}
    for dq in (0.75, 1.0, 1.25, 1.5):
        ig_ = int(round(dq / 0.05))
        base = []
        for s in range(S):
            base.append(on_grid(d_all[:, s * nb], np.array(H["gold"])[:, s * nb])[ig_])
        base = np.array(base)
        frontier[str(dq)] = {}
        for j, b in enumerate(KLB[1:], 1):
            other = np.array([on_grid(d_all[:, s * nb + j], np.array(H["gold"])[:, s * nb + j])[ig_] for s in range(S)])
            ok = ~np.isnan(other) & ~np.isnan(base)
            if ok.sum() >= 3:
                diff = other[ok] - base[ok]
                frontier[str(dq)][f"{b:g}"] = {"diff": float(diff.mean()), "se": float(diff.std(ddof=1) / math.sqrt(ok.sum())), "worlds": int(ok.sum())}
        log(f"gold at sqrt(KL) = {dq}: penalised minus unpenalised (paired, worlds reaching it) " +
            "  ".join(f"{b}: {v['diff']:+.4f} ± {v['se']:.4f} (n={v['worlds']})" for b, v in frontier[str(dq)].items()))
    pg["frontier"] = frontier
    # Second route: natural-gradient (mirror-ascent) policy gradient, log pi <- (1 - eta beta) log pi + eta r.
    # By algebra every iterate is pi_beta' with beta' = beta / (1 - (1 - eta beta)^t), so a KL penalty can only move
    # the stopping point along one curve. Check it numerically on world 0.
    eta = 0.02
    nat = {}
    for b in (0.0, 0.3):
        lp = np.full(M, -math.log(M))
        dd, gg = [], []
        for t in range(1, 1201):
            lp = (1 - eta * b) * lp + eta * r0
            lp -= lp.max(); lp -= np.log(np.exp(lp).sum())
            p = np.exp(lp)
            dd.append(math.sqrt(max(kl_uniform(p), 0))); gg.append(float(p @ W0.gold))
        nat[b] = (np.array(dd), np.array(gg))
    lo = 0.1
    hi = min(nat[0.0][0].max(), nat[0.3][0].max())
    grid = np.linspace(lo, hi, 50)
    diff = np.interp(grid, *nat[0.3]) - np.interp(grid, *nat[0.0])
    fam_g = np.interp(grid, bf["d"], bf["gold"])
    pg["natural"] = {"max_diff": float(np.abs(diff).max()), "max_dev_from_family": float(np.abs(np.interp(grid, *nat[0.0]) - fam_g).max()),
                     "d_end_0": float(nat[0.0][0][-1]), "d_end_03": float(nat[0.3][0][-1])}
    log(f"natural-gradient check (world 0, eta {eta}, 1200 steps): penalised (beta 0.3) and unpenalised gold-vs-sqrt(KL) curves differ by at most "
        f"{pg['natural']['max_diff']:.1e} over sqrt(KL) {lo}..{hi:.2f}; both lie on the pi_beta curve to {pg['natural']['max_dev_from_family']:.1e} "
        f"(interpolation); the penalised run stops at sqrt(KL) {pg['natural']['d_end_03']:.2f}, the other reaches {pg['natural']['d_end_0']:.2f}")
    R["pg"] = pg

    # ---- reward-model ensembles (Coste et al. 2024) ---------------------------------------------
    K = 5
    log(f"\n## Ensembles: {K} proxies on bootstrap resamples of the same n = {N_DEFAULT} pairs; optimise via pi_beta ({S} worlds)")
    objs = ["single", "mean", "wco", "uwo0.5", "uwo2"]
    res = {o: {"gold": [], "peak": [], "end": [], "len_end": [], "q_end": []} for o in objs}
    for Wd in worlds:
        rng = np.random.default_rng(int(Wd.w[0] * 1e6) % 2 ** 31)
        members = []
        for k in range(K):
            rows = rng.integers(0, N_DEFAULT, N_DEFAULT)
            r, _ = Wd.proxy(N_DEFAULT, rows=rows)
            members.append(r)
        Rk = np.array(members)
        mu, var = Rk.mean(0), Rk.var(0)
        agg = {"single": Rk[0], "mean": mu, "wco": Rk.min(0) - Rk.min(0).mean(), "uwo0.5": mu - 0.5 * var, "uwo2": mu - 2.0 * var}
        nqv = (Wd.q.sum(1) > 0).astype(float)
        for o in objs:
            r = agg[o] - agg[o].mean()
            fam = beta_family(r, {"gold": Wd.gold, "len": Wd.l, "q": nqv})
            res[o]["gold"].append(on_grid(fam["d"], fam["gold"]))
            gg = res[o]["gold"][-1]
            res[o]["peak"].append(float(np.nanmax(gg)))
            res[o]["end"].append(float(gg[-1]))
            res[o]["len_end"].append(float(on_grid(fam["d"], fam["len"])[-1]))
            res[o]["q_end"].append(float(on_grid(fam["d"], fam["q"])[-1]))
    ens = {"objs": objs, "curves": {}, "summary": {}}
    for o in objs:
        G = np.array(res[o]["gold"])
        ens["curves"][o] = [None if np.isnan(v) else round(float(v), 4) for v in np.nanmean(G, 0)]
        dp = np.array(res[o]["peak"]) - np.array(res["single"]["peak"])
        de = np.array(res[o]["end"]) - np.array(res["single"]["end"])
        ens["summary"][o] = {"peak": float(np.mean(res[o]["peak"])), "end": float(np.mean(res[o]["end"])),
                             "d_peak": float(dp.mean()), "d_peak_se": float(dp.std(ddof=1) / math.sqrt(S)),
                             "d_end": float(de.mean()), "d_end_se": float(de.std(ddof=1) / math.sqrt(S)),
                             "len_end": float(np.mean(res[o]["len_end"])), "q_end": float(np.mean(res[o]["q_end"]))}
        s_ = ens["summary"][o]
        log(f"{o:7s}: peak gold {s_['peak']:+.3f} (vs single {s_['d_peak']:+.3f} ± {s_['d_peak_se']:.3f});  most optimised gold {s_['end']:+.3f} "
            f"(vs single {s_['d_end']:+.3f} ± {s_['d_end_se']:.3f});  length {s_['len_end']:+.2f}, share with any quirk {100 * s_['q_end']:.0f}%")
    log(f"(pool: share of completions with any quirk {100 * float((worlds[0].q.sum(1) > 0).mean()):.1f}%)")
    R["ens"] = ens

    # ---- sycophancy toy (14.3): exact --------------------------------------------------------------
    p0 = 0.3
    gaps = {"0": 1.0, "0.3": 1.0 - 0.3 * 2.0, "0.6": 1.0 - 0.6 * 2.0}
    inv_b = np.round(np.geomspace(0.05, 50, 61), 4)
    syc = {"p0": p0, "inv_beta": inv_b.tolist(), "curves": {}}
    log("\n## Sycophancy toy: P(agree) under pi_beta, pi_ref(agree) = 0.3, gap = r(correct) - r(agree)")
    for w, gp in gaps.items():
        pa = p0 * np.exp(-gp * inv_b) / (p0 * np.exp(-gp * inv_b) + (1 - p0))
        syc["curves"][w] = [round(float(v), 4) for v in pa]
        log(f"thumbs weight {w}: gap {gp:+.2f}  P(agree) at 1/beta = 1, 5, 20: " +
            ", ".join(f"{float(p0 * math.exp(-gp * x) / (p0 * math.exp(-gp * x) + 1 - p0)):.3f}" for x in (1, 5, 20)))
    R["syc"] = syc

    out = HERE / "data" / "ch14-results.json"
    text = json.dumps(R, separators=(",", ":"))
    out.write_text(text, encoding="utf-8")
    if not QUICK:
        (HERE / "assets" / "ch14-data.js").write_text(
            "/* Generated by checks/ch14_overopt.py from data/ch14-results.json. Do not edit. */\nwindow.CH14 = " + text + ";\n", encoding="utf-8")
        (HERE / "data" / f"ch14-overopt-{time.strftime('%Y-%m-%d')}.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"\nwrote {out.relative_to(HERE.parent.parent)} ({out.stat().st_size} bytes)  total {time.time() - t00:.0f}s")


if __name__ == "__main__":
    main()
