#!/usr/bin/env python3
"""Chapter 11 (Preference data), Lambert RLHF: every measured number on the companion page.

    python3 books/lambert-rlhf/checks/ch11_preference_data.py            # everything, under a minute
    python3 books/lambert-rlhf/checks/ch11_preference_data.py --quick    # small sizes, to test the script

Writes data/ch11-results.json and assets/ch11-data.js (window.CH11) and prints a log; keep the log as
data/ch11-preference-data-YYYY-MM-DD.txt. Seeded and deterministic. numpy only.

The chapter is prose: it reports practice, not experiments. Each part below is a small simulated
analogue of one claim, built so the mechanism can be seen. None of it is a measurement of a real
annotation campaign, and the page says so.

  A  on-policy against off-policy pairs for a reward model (11.2)
  B  ratings against pairwise rankings when annotators differ in their offsets (11.2.2)
  C  verbosity bias: labelers' taste for length, the reward model, and best-of-N (11.3)
  D  Arena-style leaderboards: online Elo against a Bradley-Terry fit of the same votes (11.2.1)
  E  the arithmetic of Fig. 38 (11.2.5)
  F  annotator agreement, majority votes and a split population (11.4)
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
QUICK = "--quick" in sys.argv
LOG = []


def log(s=""):
    print(s)
    LOG.append(s)


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_bt(D, y, w=None, l2=1e-3, iters=60):
    """Bradley-Terry / logistic regression without intercept by Newton's method.
    D: (n, d) feature differences chosen-minus-other, y: (n,) 1 if the first item won, w: optional sample weights."""
    n, d = D.shape
    w = np.ones(n) if w is None else w
    th = np.zeros(d)
    for _ in range(iters):
        p = sig(D @ th)
        g = D.T @ (w * (p - y)) + l2 * th
        H = (D * (w * p * (1 - p))[:, None]).T @ D + l2 * np.eye(d)
        step = np.linalg.solve(H, g)
        th -= step
        if np.abs(step).max() < 1e-10:
            break
    return th


R = {"date": "2026-11-29", "numpy": np.__version__}


# ---------------------------------------------------------------------------------------------------
# A. On-policy against off-policy pairs.
#    A response is summarised by two numbers: competence c and style s. The true reward is
#    r*(c, s) = 3 tanh(c) + s: competence matters a lot until answers are good, then levels off.
#    Off-policy pool: four other models of very different competence (c around -2, -1, 0, 1), similar style.
#    The policy: one competent model (c around 1.6) whose samples differ from each other mostly in style.
#    Labels: Bradley-Terry draws from the true reward. Reward model: linear, r = w_c c + w_s s.
#    Score: how often the reward model orders two fresh policy samples the same way as r*.
# ---------------------------------------------------------------------------------------------------
POOL = [-2.0, -1.0, 0.0, 1.0]
POL_C, POL_SDC, POL_SDS = 1.6, 0.25, 0.5


def rstar(c, s):
    return 3 * np.tanh(c) + s


def draw_pool(rng, n):
    m = np.array(POOL)[rng.integers(len(POOL), size=n)]
    return m + 0.4 * rng.normal(size=n), 0.3 * rng.normal(size=n)


def draw_pol(rng, n):
    return POL_C + POL_SDC * rng.normal(size=n), POL_SDS * rng.normal(size=n)


def pairs(rng, n, src):
    c1, s1 = src(rng, n)
    c2, s2 = src(rng, n)
    y = (rng.random(n) < sig(rstar(c1, s1) - rstar(c2, s2))).astype(float)
    return np.stack([c1 - c2, s1 - s2], 1), y


def policy_acc(th, rng, n=20000):
    c1, s1 = draw_pol(rng, n)
    c2, s2 = draw_pol(rng, n)
    D = np.stack([c1 - c2, s1 - s2], 1)
    return float(np.mean(np.sign(D @ th) == np.sign(rstar(c1, s1) - rstar(c2, s2))))


def part_a():
    log("## A  on-policy against off-policy pairs (11.2)")
    log("true reward r*(c, s) = 3 tanh(c) + s; reward model linear in (c, s); score = agreement with r* on fresh policy pairs")
    ns = [100, 300, 1000, 3000, 10000] if not QUICK else [100, 1000]
    seeds = 30 if not QUICK else 4
    curve = {"n": ns}
    for name in ["off", "on", "mix"]:
        m, se = [], []
        for n in ns:
            accs = []
            for s in range(seeds):
                rng = np.random.default_rng(100 + s)
                if name == "off":
                    D, y = pairs(rng, n, draw_pool)
                elif name == "on":
                    D, y = pairs(rng, n, draw_pol)
                else:
                    a, b = pairs(rng, n // 2, draw_pool)
                    c, d = pairs(rng, n - n // 2, draw_pol)
                    D, y = np.concatenate([a, c]), np.concatenate([b, d])
                accs.append(policy_acc(fit_bt(D, y), np.random.default_rng(5000 + s)))
            m.append(round(float(np.mean(accs)), 4))
            se.append(round(float(np.std(accs, ddof=1) / math.sqrt(seeds)), 4))
        curve[name] = {"mean": m, "se": se}
        log(f"{name:4s} " + "  ".join(f"n={n}: {mm:.3f}+-{ss:.3f}" for n, mm, ss in zip(ns, m, se)))
    # paired difference at n = 1000: same seeds, on minus off
    # How noisy are the labels themselves on policy pairs? P(label agrees with r*) = E[sigma(|gap|)].
    rng = np.random.default_rng(7)
    c1, s1 = draw_pol(rng, 200000)
    c2, s2 = draw_pol(rng, 200000)
    lab_pol = float(np.mean(sig(np.abs(rstar(c1, s1) - rstar(c2, s2)))))
    c1, s1 = draw_pool(rng, 200000)
    c2, s2 = draw_pool(rng, 200000)
    lab_pool = float(np.mean(sig(np.abs(rstar(c1, s1) - rstar(c2, s2)))))
    log(f"label agrees with the true order: policy pairs {lab_pol:.3f}, pool pairs {lab_pool:.3f}")
    # The fits drawn in the scene: one seed, 3,000 pairs each.
    rng = np.random.default_rng(0)
    th_off = fit_bt(*pairs(rng, 3000, draw_pool))
    th_on = fit_bt(*pairs(rng, 3000, draw_pol))
    acc_off = policy_acc(th_off, np.random.default_rng(1))
    acc_on = policy_acc(th_on, np.random.default_rng(1))
    local = 3 * (1 - math.tanh(POL_C) ** 2)
    log(f"scene fits (3,000 pairs): off-policy w = ({th_off[0]:.3f}, {th_off[1]:.3f}) acc {acc_off:.3f};"
        f" on-policy w = ({th_on[0]:.3f}, {th_on[1]:.3f}) acc {acc_on:.3f}; slope of r* in c at c = 1.6: {local:.3f}")
    # Points for the scene: 48 pool samples and 24 policy samples.
    rng = np.random.default_rng(11)
    pc, ps = draw_pool(rng, 48)
    qc, qs = draw_pol(rng, 24)
    R["onpolicy"] = {"curve": curve, "label_agree_policy": round(lab_pol, 4), "label_agree_pool": round(lab_pool, 4),
                     "w_off": [round(float(v), 4) for v in th_off], "w_on": [round(float(v), 4) for v in th_on],
                     "acc_off": round(acc_off, 4), "acc_on": round(acc_on, 4), "local_slope_c": round(local, 4),
                     "pool_pts": [[round(float(a), 3), round(float(b), 3)] for a, b in zip(pc, ps)],
                     "pol_pts": [[round(float(a), 3), round(float(b), 3)] for a, b in zip(qc, qs)],
                     "seeds": seeds}


# ---------------------------------------------------------------------------------------------------
# B. Ratings against rankings.
#    Four completions per prompt with true quality q ~ N(0, 1). A judgment is made by an annotator with
#    a personal offset b ~ N(0, sd_b) (lenient or harsh) and noise e ~ N(0, sd_e).
#    Ratings: score = clip(round(3 + q + b + e), 1, 5); the pair is the top-rated completion against a random
#    strictly lower one (UltraFeedback's rule); a prompt whose four ratings tie yields nothing.
#      R-many: each completion rated by a different annotator (offsets differ inside the prompt).
#      R-one:  one annotator rates all four (offset shared, cancels).
#    Ranking: one annotator sees two random completions and picks the one with higher q + e.
# ---------------------------------------------------------------------------------------------------
def ratings_vs_rankings(sd_b, sd_e, n, rng):
    K = 4
    q = rng.normal(size=(n, K))
    out = {}
    for design in ["many", "one"]:
        b = rng.normal(0, sd_b, size=(n, K)) if design == "many" else np.repeat(rng.normal(0, sd_b, size=(n, 1)), K, 1)
        score = np.clip(np.rint(3 + q + b + rng.normal(0, sd_e, size=(n, K))), 1, 5)
        top = score.max(1, keepdims=True)
        is_top = score == top
        # chosen: a random top-rated completion; rejected: a random strictly lower one
        u = rng.random((n, K))
        chosen = np.argmax(np.where(is_top, u, -1), 1)
        lower = score < top
        has = lower.any(1)
        rejected = np.argmax(np.where(lower, rng.random((n, K)), -1), 1)
        idx = np.arange(n)
        ok = q[idx, chosen] > q[idx, rejected]
        out["ratings_" + design] = {"acc": float(ok[has].mean()), "yield": float(has.mean()),
                                    "gap": float(np.abs(q[idx, chosen] - q[idx, rejected])[has].mean()),
                                    "judgments_per_pair": float(K / has.mean())}
    idx = np.arange(n)
    # one annotator orders all four (offset cancels, no rounding): top against a random other
    perceived = q + rng.normal(0, sd_e, size=(n, K))
    top = perceived.argmax(1)
    other = (top + 1 + rng.integers(K - 1, size=n)) % K
    ok = q[idx, top] > q[idx, other]
    out["rank4"] = {"acc": float(ok.mean()), "yield": 1.0, "gap": float(np.abs(q[idx, top] - q[idx, other]).mean()), "judgments_per_pair": 1.0}
    i = rng.integers(K, size=n)
    j = (i + 1 + rng.integers(K - 1, size=n)) % K
    pick_i = q[idx, i] + rng.normal(0, sd_e, n) > q[idx, j] + rng.normal(0, sd_e, n)
    ok = pick_i == (q[idx, i] > q[idx, j])
    out["ranking"] = {"acc": float(ok.mean()), "yield": 1.0, "gap": float(np.abs(q[idx, i] - q[idx, j]).mean()), "judgments_per_pair": 1.0}
    return out


def part_b():
    log("\n## B  ratings against rankings (11.2.2)")
    log("4 completions/prompt, q ~ N(0,1); rating = clip(round(3 + q + b + e), 1, 5); e ~ N(0, 0.5); b ~ N(0, sd_b) per annotator")
    n = 40000 if not QUICK else 4000
    sds = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
    rows = []
    for k, sd_b in enumerate(sds):
        o = ratings_vs_rankings(sd_b, 0.5, n, np.random.default_rng(200 + k))
        rows.append({"sd_b": sd_b, **{key: {kk: round(vv, 4) for kk, vv in v.items()} for key, v in o.items()}})
        log(f"sd_b {sd_b:4.2f}: ratings, many raters acc {o['ratings_many']['acc']:.3f} (yield {o['ratings_many']['yield']:.3f}, mean gap {o['ratings_many']['gap']:.2f})"
            f" | ratings, one rater acc {o['ratings_one']['acc']:.3f} (yield {o['ratings_one']['yield']:.3f})"
            f" | one annotator ranks all four acc {o['rank4']['acc']:.3f} (mean gap {o['rank4']['gap']:.2f})"
            f" | pairwise acc {o['ranking']['acc']:.3f} (mean gap {o['ranking']['gap']:.2f})")
    se = math.sqrt(0.25 / n)
    log(f"standard error of each accuracy: at most {se:.4f} ({n} prompts)")
    R["ratings"] = {"rows": rows, "n": n, "sd_e": 0.5, "se_max": round(se, 4)}


# ---------------------------------------------------------------------------------------------------
# C. Verbosity bias.
#    A response has quality q ~ N(0,1) and length l (standardised) with corr(q, l) = rho.
#    Labelers choose by sigma(2 (q1 - q2) + beta (l1 - l2)): beta is their taste for length.
#    The reward model sees length exactly and quality only through a noisy proxy qh = q + N(0, sd_p^2),
#    and fits r = w_q qh + w_l l by Bradley-Terry. Then best-of-16 picks with it.
# ---------------------------------------------------------------------------------------------------
def verbosity(beta, rho, sd_p, n, rng, n_bon=4000, N=16):
    def resp(m):
        q = rng.normal(size=m)
        l = rho * q + math.sqrt(1 - rho ** 2) * rng.normal(size=m)
        return q, l, q + rng.normal(0, sd_p, m)
    q1, l1, h1 = resp(n)
    q2, l2, h2 = resp(n)
    y = (rng.random(n) < sig(2 * (q1 - q2) + beta * (l1 - l2))).astype(float)
    chosen_longer = float(np.mean(np.where(y == 1, l1 > l2, l2 > l1)))
    w = fit_bt(np.stack([h1 - h2, l1 - l2], 1), y)
    q, l, h = resp(n_bon * N)
    q, l, h = q.reshape(n_bon, N), l.reshape(n_bon, N), h.reshape(n_bon, N)
    idx = np.arange(n_bon)

    def pick(score):
        k = score.argmax(1)
        return q[idx, k], l[idx, k]
    rm, lc, orc = pick(w[0] * h + w[1] * l), pick(w[0] * h), pick(q)
    d = rm[0] - lc[0]                               # paired over the same prompts
    m = lambda v: float(v.mean())
    return {"chosen_longer": chosen_longer, "w_q": float(w[0]), "w_l": float(w[1]),
            "bon_rm": (m(rm[0]), m(rm[1])), "bon_lc": (m(lc[0]), m(lc[1])), "bon_oracle": (m(orc[0]), m(orc[1])),
            "rm_minus_lc_q": m(d), "rm_minus_lc_se": float(d.std(ddof=1) / math.sqrt(n_bon)),
            "se_q": float(rm[0].std(ddof=1) / math.sqrt(n_bon))}


def part_c():
    log("\n## C  verbosity bias (11.3)")
    log("labels ~ sigma(2 dq + beta dl); corr(q, l) = 0.3; reward model sees l exactly and q + N(0, 0.7^2); best-of-16 over 4,000 prompts")
    n = 20000 if not QUICK else 4000
    rows = []
    for k, beta in enumerate([0.0, 0.25, 0.5, 1.0]):
        o = verbosity(beta, 0.3, 0.7, n, np.random.default_rng(300 + k))
        rows.append({"beta": beta, **{kk: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v]) for kk, v in o.items()}})
        log(f"beta {beta:4.2f}: chosen longer {o['chosen_longer']:.3f}  w_q {o['w_q']:.3f}  w_l {o['w_l']:.3f}  "
            f"best-of-16 (q, l): RM {o['bon_rm'][0]:.3f}, {o['bon_rm'][1]:.3f} | length dropped {o['bon_lc'][0]:.3f}, {o['bon_lc'][1]:.3f} | by true q {o['bon_oracle'][0]:.3f}, {o['bon_oracle'][1]:.3f}"
            f"  | quality RM minus length-dropped {o['rm_minus_lc_q']:+.3f} +- {o['rm_minus_lc_se']:.3f} (paired)")
    # Same with no quality noise: the reward model's length weight then equals beta (a check that can fail)
    o = verbosity(0.5, 0.3, 0.0, 100000, np.random.default_rng(399))
    log(f"control, quality seen exactly, beta 0.5: w_q {o['w_q']:.3f} (expect 2)  w_l {o['w_l']:.3f} (expect 0.5)")
    assert abs(o["w_q"] - 2) < 0.15 and abs(o["w_l"] - 0.5) < 0.1
    # the chosen-longer rate predicted by hand for beta = 0: P(sign(dl) = sign of the label). Monte Carlo above; exact
    # value needs an integral, so just report the beta = 0 row as the 'no bias' baseline.
    R["verbosity"] = {"rows": rows, "n": n, "rho": 0.3, "sd_p": 0.7, "N": 16, "control": {"w_q": round(o["w_q"], 4), "w_l": round(o["w_l"], 4)}}


# ---------------------------------------------------------------------------------------------------
# D. Arena-style leaderboards: online Elo against the Bradley-Terry fit, on the same votes.
# ---------------------------------------------------------------------------------------------------
TRUE_ELO = [1300, 1260, 1230, 1220, 1160, 1100]
NAMES = ["M1", "M2", "M3", "M4", "M5", "M6"]
SCALE = 400 / math.log(10)


def arena_votes(rng, n, tie=0.15):
    m = len(TRUE_ELO)
    a = rng.integers(m, size=n)
    b = (a + 1 + rng.integers(m - 1, size=n)) % m
    p = sig((np.array(TRUE_ELO)[a] - np.array(TRUE_ELO)[b]) / SCALE)
    u = rng.random(n)
    s = np.where(rng.random(n) < tie, 0.5, (u < p).astype(float))   # 1 = a wins, 0 = b wins, 0.5 = tie
    return a, b, s


def online_elo(a, b, s, k=4.0, init=1000.0):
    r = np.full(len(TRUE_ELO), init)
    hist = []
    for i in range(len(a)):
        e = 1 / (1 + 10 ** ((r[b[i]] - r[a[i]]) / 400))
        r[a[i]] += k * (s[i] - e)
        r[b[i]] -= k * (s[i] - e)
        hist.append(r.copy())
    return r, np.array(hist)


def bt_elo(a, b, s, anchor=1000.0):
    """Bradley-Terry by maximum likelihood; a tie counts as half a win for each side. Elo scale, mean = anchor."""
    m = len(TRUE_ELO)
    D = np.zeros((len(a), m))
    D[np.arange(len(a)), a] = 1
    D[np.arange(len(a)), b] = -1
    th = fit_bt(D, s, l2=1e-6)
    r = th * SCALE
    return r - r.mean() + anchor


def part_d():
    log("\n## D  online Elo against Bradley-Terry on the same votes (11.2.1, Arena)")
    n = 6000 if not QUICK else 1500
    a, b, s = arena_votes(np.random.default_rng(400), n)
    truth = np.array(TRUE_ELO, float) - np.mean(TRUE_ELO) + 1000
    bt = bt_elo(a, b, s)
    el4, hist4 = online_elo(a, b, s, 4)
    el32, _ = online_elo(a, b, s, 32)
    log(f"{n} votes, 15% ties, true ratings (mean 1000): {np.round(truth, 1).tolist()}")
    log(f"Bradley-Terry: {np.round(bt, 1).tolist()}")
    log(f"online Elo K=4: {np.round(el4, 1).tolist()}   K=32: {np.round(el32, 1).tolist()}")
    # order sensitivity: the same votes in 200 random orders
    P = 200 if not QUICK else 20
    rng = np.random.default_rng(401)
    fin4, fin32 = [], []
    for _ in range(P):
        o = rng.permutation(n)
        fin4.append(online_elo(a[o], b[o], s[o], 4)[0])
        fin32.append(online_elo(a[o], b[o], s[o], 32)[0])
    fin4, fin32 = np.array(fin4), np.array(fin32)
    sd4, sd32 = fin4.std(0), fin32.std(0)
    flip4 = float(np.mean(fin4[:, 3] > fin4[:, 2]))
    flip32 = float(np.mean(fin32[:, 3] > fin32[:, 2]))
    log(f"same votes, {P} orders: spread (sd) of final rating K=4 {np.round(sd4, 1).tolist()}  K=32 {np.round(sd32, 1).tolist()}")
    log(f"M4 above M3 (true gap 10): K=4 in {100 * flip4:.0f}% of orders, K=32 in {100 * flip32:.0f}%; Bradley-Terry does not depend on order")
    # bootstrap the BT fit: resample votes
    B = 200 if not QUICK else 20
    boots = np.array([bt_elo(a[i], b[i], s[i]) for i in [rng.integers(n, size=n) for _ in range(B)]])
    lo, hi = np.percentile(boots, 2.5, 0), np.percentile(boots, 97.5, 0)
    log("Bradley-Terry 95% bootstrap intervals: " + ", ".join(f"{NAMES[k]} [{lo[k]:.0f}, {hi[k]:.0f}]" for k in range(len(NAMES))))
    flipbt = float(np.mean(boots[:, 3] > boots[:, 2]))
    log(f"M4 above M3 in {100 * flipbt:.0f}% of bootstrap resamples (this is sampling noise in the votes, not order)")
    step = max(1, n // 300)
    R["arena"] = {"n": n, "tie": 0.15, "names": NAMES, "truth": np.round(truth, 1).tolist(), "bt": np.round(bt, 1).tolist(),
                  "elo4": np.round(el4, 1).tolist(), "elo32": np.round(el32, 1).tolist(), "orders": P,
                  "sd4": np.round(sd4, 1).tolist(), "sd32": np.round(sd32, 1).tolist(), "flip4": round(flip4, 3), "flip32": round(flip32, 3),
                  "boot_lo": np.round(lo, 1).tolist(), "boot_hi": np.round(hi, 1).tolist(), "flip_boot": round(flipbt, 3),
                  "hist_t": list(range(step, n + 1, step)), "hist4": np.round(hist4[step - 1::step], 1).T.tolist()}


# ---------------------------------------------------------------------------------------------------
# E. Figure 38, read from the page image: labeled datapoints per weekly batch of a ~$500K contract.
# ---------------------------------------------------------------------------------------------------
def part_e():
    log("\n## E  Fig. 38 arithmetic (11.2.5)")
    weeks = [2000, 5000, 10000, 20000, 30000, 30000]
    tot = sum(weeks)
    log(f"batches {weeks}: total {tot}; at $500,000 that is ${500000 / tot:.2f} per labeled comparison if every one is kept")
    log(f"share delivered by the end of week 3: {sum(weeks[:3]) / tot:.3f}; weeks 5-6: {sum(weeks[4:]) / tot:.3f}")
    R["fig38"] = {"weeks": weeks, "total": tot, "price": 500000, "per_label": round(500000 / tot, 2)}


# ---------------------------------------------------------------------------------------------------
# F. Agreement and majority votes.
# ---------------------------------------------------------------------------------------------------
def maj(p, k):
    """P(majority of k independent annotators, each right with prob p, is right); k odd."""
    return sum(math.comb(k, i) * p ** i * (1 - p) ** (k - i) for i in range(k // 2 + 1, k + 1))


def part_f():
    log("\n## F  agreement, majority votes and a split population (11.4)")
    a = 0.726                                     # InstructGPT training labelers' inter-annotator agreement (Ouyang et al., 2022)
    p = (1 + math.sqrt(2 * a - 1)) / 2
    log(f"agreement a = p^2 + (1-p)^2 = {a}  =>  p = {p:.4f} (if every annotator were right with the same p, independently)")
    rows = {k: round(maj(p, k), 4) for k in [1, 3, 5, 7, 9]}
    log("majority of k right: " + "  ".join(f"k={k}: {v:.3f}" for k, v in rows.items()))
    # Monte Carlo check of the closed form
    rng = np.random.default_rng(600)
    mc = float(np.mean((rng.random((400000, 3)) < p).sum(1) >= 2))
    log(f"Monte Carlo, k = 3: {mc:.4f} against {rows[3]:.4f}")
    assert abs(mc - rows[3]) < 0.004
    # Split population: a fraction f of people prefer A. Soft labels give the reward model P(A) = f;
    # majority-of-k labels give P(A) = P(Binomial(k, f) > k/2), which overstates consensus.
    split = {}
    for f in [0.55, 0.6, 0.7]:
        split[f] = {k: round(maj(f, k), 4) for k in [1, 3, 5, 9]}
        gap_soft = math.log(f / (1 - f))
        gap_maj5 = math.log(split[f][5] / (1 - split[f][5]))
        log(f"f = {f}: P(majority says A) " + "  ".join(f"k={k}: {v:.3f}" for k, v in split[f].items())
            + f"   reward gap learned: soft {gap_soft:.3f}, majority-of-5 {gap_maj5:.3f}")
    R["agreement"] = {"a": a, "p": round(p, 4), "maj": rows, "mc3": round(mc, 4),
                      "split": {str(f): v for f, v in split.items()}}


def main():
    t0 = time.time()
    log(f"# Chapter 11 checks, numpy {np.__version__}, {R['date']}{' (quick)' if QUICK else ''}")
    part_a()
    part_b()
    part_c()
    part_d()
    part_e()
    part_f()
    out = HERE / "data" / "ch11-results.json"
    text = json.dumps(R, separators=(",", ":"))
    if not QUICK:
        out.write_text(text, encoding="utf-8")
        (HERE / "assets" / "ch11-data.js").write_text(
            "/* Generated by checks/ch11_preference_data.py from data/ch11-results.json. Do not edit. */\nwindow.CH11 = " + text + ";\n",
            encoding="utf-8")
        log(f"\nwrote data/ch11-results.json ({len(text)} bytes) and assets/ch11-data.js")
    log(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
