#!/usr/bin/env python3
"""Chapter 12 (Synthetic data & distillation), Lambert RLHF: every measured number on the companion page.

    python3 books/lambert-rlhf/checks/ch12_distill.py     # numpy only, under a minute

Writes data/ch12-results.json and assets/ch12-data.js (window.CH12) and prints the log kept as
data/ch12-distill-2026-11-29.txt. Everything is exact (sums over a vocabulary or dynamic programming over
contexts) or seeded. If data/ch12-box-*.json exist (the GPU runs of checks/ch12_box_sdpo.py), their summaries
are added under "box".

Parts
  A  eq. 143-144 and the two KL gradients, checked two ways
  B  temperature (fig. 39): entropy of a softened teacher
  C  model collapse: a vocabulary of facts re-estimated from its own samples, with and without real data
  D  forward against reverse KL when the student cannot copy the teacher (mode covering and mode seeking)
  E  exposure bias, eq. 147-148: a slip that is never repaired against one that is
  F  offline KD against on-policy distillation, exactly: a bigram student, a second-order teacher
  G  eq. 150: the per-token advantage is an unbiased, single-sample estimate of minus the reverse KL
  H  eq. 151: the minimiser of a weighted sum of reverse KLs is the normalised geometric mean of the teachers
  I  human against AI labels (p. 161 rule of thumb): noise averages out, bias does not
  J  a judge asked k times, in one order or both
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

np.seterr(divide='ignore')

HERE = Path(__file__).resolve().parent.parent
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def kl(p, q):
    m = p > 0
    return float((p[m] * (np.log(p[m]) - np.log(q[m]))).sum())


def ent(p):
    m = p > 0
    return float(-(p[m] * np.log(p[m])).sum())


R = {}

# ------------------------------------------------------------------------------------------ A
log("## A. eq. 143-144: cross-entropy = teacher entropy + forward KL; the gradients of both KL directions")
rng = np.random.default_rng(12)
worst = 0.0
for _ in range(200):
    V = rng.integers(2, 200)
    q, p = softmax(rng.normal(0, 2, V)), softmax(rng.normal(0, 2, V))
    H_qp = float(-(q * np.log(p)).sum())
    worst = max(worst, abs(H_qp - (ent(q) + kl(q, p))))
log(f"200 random (q, p) pairs, |V| from 2 to 199: max |H(q,p) - H(q) - KL(q||p)| = {worst:.1e}")
z, q = rng.normal(0, 1.5, 12), softmax(rng.normal(0, 1.5, 12))
p = softmax(z)
g_fwd = p - q                                                  # d KL(q||p) / dz, analytic
g_rev = p * (np.log(p) - np.log(q) - kl(p, q))                 # d KL(p||q) / dz, analytic
h = 1e-6
num_f = np.array([(kl(q, softmax(z + h * e)) - kl(q, softmax(z - h * e))) / (2 * h) for e in np.eye(12)])
num_r = np.array([(kl(softmax(z + h * e), q) - kl(softmax(z - h * e), q)) / (2 * h) for e in np.eye(12)])
R["A"] = {"identity_max_residual": worst, "grad_fwd_residual": float(abs(num_f - g_fwd).max()),
          "grad_rev_residual": float(abs(num_r - g_rev).max())}
log(f"d KL(q||p)/dz = p - q:  max |analytic - central difference| = {R['A']['grad_fwd_residual']:.1e}")
log(f"d KL(p||q)/dz = p (log p - log q - KL):  max |analytic - central difference| = {R['A']['grad_rev_residual']:.1e}")
assert worst < 1e-10 and R["A"]["grad_fwd_residual"] < 1e-7 and R["A"]["grad_rev_residual"] < 1e-7

# ------------------------------------------------------------------------------------------ B
log("\n## B. fig. 39: a teacher's next-token logits softened by temperature")
words = ["Paris", "Lyon", "France", "the", "London", "banana"]
zT = np.array([6.0, 3.2, 2.6, 1.0, 2.2, -2.0])
R["B"] = {"words": words, "logits": zT.tolist(), "rows": []}
for tau in (0.5, 1, 2, 4):
    pt = softmax(zT / tau)
    R["B"]["rows"].append({"tau": tau, "p": [round(float(x), 4) for x in pt], "H": ent(pt)})
    log(f"tau = {tau}: p = {np.round(pt, 3).tolist()}  entropy {ent(pt):.3f} nats (max {math.log(6):.3f})")

# ------------------------------------------------------------------------------------------ C
log("\n## C. model collapse: re-estimate a Zipf vocabulary of facts from N samples of the previous generation")
Vc, Nc, G, seeds = 1000, 5000, 30, 30
ranks = np.arange(1, Vc + 1)
real = ranks ** -1.1
real /= real.sum()
C = {"V": Vc, "N": Nc, "G": G, "seeds": seeds, "real_entropy": ent(real), "mix": {}}
for lam in (0.0, 0.1, 0.5):
    surv, H, tail = np.zeros((seeds, G + 1)), np.zeros((seeds, G + 1)), np.zeros((seeds, G + 1))
    for sd in range(seeds):
        g = np.random.default_rng(1000 + sd)
        m = real.copy()
        for gen in range(G + 1):
            surv[sd, gen], H[sd, gen], tail[sd, gen] = (m > 0).sum(), ent(m), m[100:].sum()
            mix = (1 - lam) * m + lam * real                     # each generation's training data: own samples + real
            m = g.multinomial(Nc, mix) / Nc                      # maximum-likelihood fit = the empirical frequencies
    C["mix"][str(lam)] = {"surviving": surv.mean(0).round(2).tolist(), "surviving_se": (surv.std(0, ddof=1) / math.sqrt(seeds)).round(2).tolist(),
                          "entropy": H.mean(0).round(4).tolist(), "tail_mass": tail.mean(0).round(4).tolist()}
    log(f"real-data share {lam:.1f}: facts with any probability  gen 0 {surv[:, 0].mean():.0f}  gen 1 {surv[:, 1].mean():.0f}  "
        f"gen 10 {surv[:, 10].mean():.0f}  gen 30 {surv[:, 30].mean():.0f} (+- {surv[:, 30].std(ddof=1) / math.sqrt(seeds):.1f});  "
        f"mass beyond the top 100: {tail[:, 0].mean():.3f} -> {tail[:, 30].mean():.3f}")
R["C"] = C

# ------------------------------------------------------------------------------------------ D
log("\n## D. forward against reverse KL, teacher = two bumps, student = one bump (cannot copy the teacher)")
Vd = 40
x = np.arange(Vd)


def bump(mu, sd):
    return softmax(-0.5 * ((x - mu) / sd) ** 2)


teacher = 0.6 * bump(10, 3) + 0.4 * bump(29, 3)
mus, sds = np.arange(0, Vd - 1 + 1e-9, 0.1), np.exp(np.linspace(math.log(0.6), math.log(25), 160))
best = {"forward": (1e9, None), "reverse": (1e9, None)}
for mu in mus:
    for sd in sds:
        s = bump(mu, sd)
        f, r = kl(teacher, s), kl(s, teacher)
        if f < best["forward"][0]:
            best["forward"] = (f, (mu, sd))
        if r < best["reverse"][0]:
            best["reverse"] = (r, (mu, sd))
valley = (x >= 16) & (x <= 23)
D = {"teacher": teacher.round(5).tolist(), "valley": [16, 23], "teacher_valley": float(teacher[valley].sum())}
for k, (v, (mu, sd)) in best.items():
    s = bump(mu, sd)
    D[k] = {"mu": round(float(mu), 2), "sd": round(float(sd), 3), "kl": v, "valley": float(s[valley].sum()),
            "p": s.round(5).tolist(), "other_kl": kl(s, teacher) if k == "forward" else kl(teacher, s)}
    log(f"{k:8s} KL fit: mu {mu:.1f}, sd {sd:.2f}; student mass in tokens 16-23 {s[valley].sum():.3f} (teacher {teacher[valley].sum():.3f})")
R["D"] = D
assert D["forward"]["valley"] > 5 * D["teacher_valley"] and D["reverse"]["valley"] < 2 * D["teacher_valley"]

# ------------------------------------------------------------------------------------------ E
log("\n## E. exposure bias (eq. 147-148): two-state chain, on the teacher's path or off it")


def chain_cost(eps, L, recover):
    """Expected number of off-path steps in L steps. On the path the student slips with prob eps; off it, it
    returns with prob `recover` per step (0: it never saw those states, as in behaviour cloning)."""
    off, total = 0.0, 0.0
    for _ in range(L):
        off = off * (1 - recover) + (1 - off) * eps
        total += off
    return total


Ls = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
E = {"eps": 0.001, "L": Ls, "bc": [], "dagger": []}
for L in Ls:
    E["bc"].append(chain_cost(0.001, L, 0.0))
    E["dagger"].append(chain_cost(0.001, L, 0.999))
bc_slope = math.log(E["bc"][Ls.index(100)] / E["bc"][Ls.index(10)]) / math.log(10)
dg_slope = math.log(E["dagger"][Ls.index(100)] / E["dagger"][Ls.index(10)]) / math.log(10)
E["slopes"] = {"bc": bc_slope, "dagger": dg_slope}
log(f"eps = 0.001: L = 100 -> BC {E['bc'][Ls.index(100)]:.3f} off-path steps (eps L^2 / 2 = {0.001 * 100 * 99 / 2:.3f}),"
    f" DAgger {E['dagger'][Ls.index(100)]:.4f} (eps L = 0.1); log-log slope from L=10 to 100: BC {bc_slope:.2f}, DAgger {dg_slope:.2f}")
R["E"] = E

# ------------------------------------------------------------------------------------------ F
log("\n## F. offline KD (eq. 145) against on-policy distillation (eq. 149), exactly: bigram student, 2nd-order teacher")
Vf, BOS = 6, 6
g = np.random.default_rng(7)
logitsT = g.normal(0, 1.2, (Vf + 1, Vf + 1, Vf))
forbid = np.zeros((Vf + 1, Vf + 1, Vf), bool)
for a in range(Vf + 1):
    for b in range(Vf + 1):
        for c in range(Vf):
            forbid[a, b, c] = (c == b) or (c == a)               # the teacher never repeats either of the last two tokens
logitsT[forbid] -= 8.0
Tq = softmax(logitsT)                                          # Tq[a, b, :] = teacher's next token after (a, b)
ERR = forbid.astype(float)


def rollout_stats(policy, L):
    """policy(a, b) -> next-token distribution. Exact DP over the last two tokens.
    Returns per-step context distributions d[t][a, b] and the probability of no forbidden token in L steps."""
    d = np.zeros((Vf + 1, Vf + 1))
    d[BOS, BOS] = 1.0
    clean = d.copy()
    ds = []
    for _ in range(L):
        ds.append(d)
        nd, nc = np.zeros_like(d), np.zeros_like(d)
        for a in range(Vf + 1):
            for b in range(Vf + 1):
                if d[a, b] == 0:
                    continue
                pc = policy(a, b)
                nd[b, :Vf] += d[a, b] * pc
                nc[b, :Vf] += clean[a, b] * pc * (1 - ERR[a, b])
        d, clean = nd, nc
    return ds, float(clean.sum())


Lf = 24
dT, _ = rollout_stats(lambda a, b: Tq[a, b], Lf)
wT = sum(dT)                                                   # teacher-visited contexts, summed over positions


def offline_kd():
    """argmin_S  sum_t E_{(a,b) ~ teacher} KL(T[a,b] || S[b]): the weighted average of the teacher's rows."""
    S = np.zeros((Vf + 1, Vf))
    for b in range(Vf + 1):
        w = wT[:, b]
        S[b] = (w[:, None] * Tq[:, b]).sum(0) / w.sum() if w.sum() > 0 else 1.0 / Vf
    return S


def opd(iters=200, damp=0.5):
    """Fixed point of: roll out the student, then argmin_S sum_t E_{(a,b) ~ student} KL(S[b] || T[a,b]).
    For fixed contexts the minimiser is the normalised geometric mean of the teacher rows (part H)."""
    S = offline_kd()
    for it in range(iters):
        dS, _ = rollout_stats(lambda a, b: S[b], Lf)
        wS = sum(dS)
        new = np.zeros_like(S)
        for b in range(Vf + 1):
            w = wS[:, b]
            if w.sum() == 0:
                new[b] = S[b]
                continue
            new[b] = softmax((w[:, None] * np.log(Tq[:, b])).sum(0) / w.sum())
        delta = np.abs(new - S).max()
        S = damp * S + (1 - damp) * new
        if delta < 1e-12:
            break
    return S, (it + 1, float(delta))


def fit_rows(w, reverse):
    """For fixed context weights w[a, b]: forward KL -> weighted average of teacher rows; reverse -> geometric mean."""
    S = np.zeros((Vf + 1, Vf))
    for bb in range(Vf + 1):
        ww = w[:, bb]
        if ww.sum() == 0:
            S[bb] = 1.0 / Vf
        elif reverse:
            S[bb] = softmax((ww[:, None] * np.log(Tq[:, bb])).sum(0) / ww.sum())
        else:
            S[bb] = (ww[:, None] * Tq[:, bb]).sum(0) / ww.sum()
    return S


def on_policy(reverse, iters=200, damp=0.5):
    S = fit_rows(wT, reverse)
    for _ in range(iters):
        dS, _ = rollout_stats(lambda a, b: S[b], Lf)
        S = damp * S + (1 - damp) * fit_rows(sum(dS), reverse)
    return S


S_kd = offline_kd()
S_opd, (iters, last_delta) = opd()
S_off_rev, S_on_fwd = fit_rows(wT, True), on_policy(False)


def evaluate(S, L):
    dS, clean = rollout_stats(lambda a, b: S[b], L)
    tok = len(dS)
    err = sum((dS[t][:, :, None] * S[None, :, :] * ERR).sum() for t in range(tok)) / tok
    tlp = sum((dS[t][:, :, None] * S[None, :, :] * np.log(Tq)).sum() for t in range(tok)) / tok      # teacher log-prob of student tokens
    cov = sum((dT[t][:, :, None] * Tq * np.log(S[None, :, :])).sum() for t in range(min(tok, len(dT)))) / min(tok, len(dT))
    Hs = sum((dS[t].sum(0)[:, None] * -(S * np.log(S))).sum() for t in range(tok)) / tok
    rev = sum((dS[t][:, :, None] * S[None] * (np.log(S[None]) - np.log(Tq))).sum() for t in range(tok)) / tok
    return {"err_per_token": float(err), "p_clean": clean, "teacher_logp": float(tlp), "student_logp_teacher": float(cov),
            "entropy": float(Hs), "reverse_kl": float(rev)}


Fres = {"V": Vf, "L": Lf, "opd_iters": iters, "opd_last_delta": last_delta}
dTT, cleanT = rollout_stats(lambda a, b: Tq[a, b], Lf)
teacher_err = sum((dTT[t][:, :, None] * Tq * ERR).sum() for t in range(Lf)) / Lf
teacher_H = sum((dTT[t][:, :, None] * -(Tq * np.log(Tq))).sum() for t in range(Lf)) / Lf
Fres["teacher"] = {"err_per_token": float(teacher_err), "p_clean": cleanT, "entropy": float(teacher_H)}
Fres["offline_kd"], Fres["opd"] = evaluate(S_kd, Lf), evaluate(S_opd, Lf)
lens = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]
Fres["lens"] = lens
Fres["clean_vs_L"] = {"offline_kd": [rollout_stats(lambda a, b: S_kd[b], L)[1] for L in lens],
                      "opd": [rollout_stats(lambda a, b: S_opd[b], L)[1] for L in lens],
                      "teacher": [rollout_stats(lambda a, b: Tq[a, b], L)[1] for L in lens]}
Fres["grid"] = {"off_fwd": evaluate(S_kd, Lf), "off_rev": evaluate(S_off_rev, Lf), "on_fwd": evaluate(S_on_fwd, Lf), "on_rev": evaluate(S_opd, Lf)}
for k_, e in Fres["grid"].items():
    log(f"2x2 {k_}: forbidden {100 * e['err_per_token']:.2f}% per token; P(clean 24) {e['p_clean']:.3f}; coverage {e['student_logp_teacher']:.3f}; entropy {e['entropy']:.3f}")
Fres["S_kd"], Fres["S_opd"] = S_kd.round(4).tolist(), S_opd.round(4).tolist()
for name in ("offline_kd", "opd"):
    e = Fres[name]
    log(f"{name:10s}: forbidden tokens {100 * e['err_per_token']:.2f}% per token; P(no slip in {Lf} tokens) {e['p_clean']:.3f}; "
        f"teacher log-prob of its tokens {e['teacher_logp']:.3f}; its log-prob of teacher tokens {e['student_logp_teacher']:.3f}; "
        f"entropy {e['entropy']:.3f}; reverse KL to teacher {e['reverse_kl']:.3f} nats/token")
log(f"teacher   : forbidden {100 * teacher_err:.3f}% per token; P(no slip in {Lf}) {cleanT:.3f}; entropy {teacher_H:.3f}")
log("P(no slip) against length L: " + ", ".join(f"L={L}: KD {a:.3f} OPD {b:.3f}" for L, a, b in zip(lens, Fres["clean_vs_L"]["offline_kd"], Fres["clean_vs_L"]["opd"])))
log(f"OPD: {iters} damped iterations; largest change in the last one {last_delta:.1e}")
R["F"] = Fres
assert Fres["opd"]["err_per_token"] < Fres["offline_kd"]["err_per_token"]
assert Fres["offline_kd"]["student_logp_teacher"] > Fres["opd"]["student_logp_teacher"]

# ------------------------------------------------------------------------------------------ G
log("\n## G. eq. 150: A_t = log pi_T(a_t) - log pi_theta(a_t) for a token sampled from the student")
g = np.random.default_rng(3)
ps, qt = softmax(g.normal(0, 1.5, 20)), softmax(g.normal(0, 1.5, 20))
A = np.log(qt) - np.log(ps)
exact = float((ps * A).sum())
draws = g.choice(20, size=200_000, p=ps)
mc, se = float(A[draws].mean()), float(A[draws].std(ddof=1) / math.sqrt(len(draws)))
z0 = np.log(ps)
pg = (ps * A)[:, None] * (np.eye(20) - ps[None, :])                     # E_a[A(a) d log p(a)/dz], exact sum over a
pg = pg.sum(0)
num = np.array([(kl(softmax(z0 + 1e-6 * e), qt) - kl(softmax(z0 - 1e-6 * e), qt)) / 2e-6 for e in np.eye(20)])
R["G"] = {"minus_kl": -kl(ps, qt), "exact_mean_A": exact, "mc_mean_A": mc, "mc_se": se,
          "pg_vs_grad_residual": float(abs(pg + num).max()), "A_sd": float(A[draws].std())}
log(f"E_student[A] = {exact:.5f} = -KL(student||teacher) = {-kl(ps, qt):.5f};  200,000 samples: {mc:.4f} +- {se:.4f}")
log(f"E[A grad log pi] = -grad KL(pi||pi_T): max residual over 20 logits {R['G']['pg_vs_grad_residual']:.1e}")
assert abs(exact + kl(ps, qt)) < 1e-12 and abs(mc - exact) < 4 * se and R["G"]["pg_vs_grad_residual"] < 1e-7

# ------------------------------------------------------------------------------------------ H
log("\n## H. eq. 151: argmin_p sum_k w_k KL(p || q_k) is the normalised geometric mean of the teachers")
g = np.random.default_rng(5)
Vh = 8
qs = softmax(g.normal(0, 1.4, (3, Vh)))
w = np.array([0.5, 0.3, 0.2])
geo = softmax((w[:, None] * np.log(qs)).sum(0))
zz = np.zeros(Vh)
for it in range(20000):                                        # plain gradient descent on the student's logits
    p = softmax(zz)
    grad = sum(w[k] * p * (np.log(p) - np.log(qs[k]) - kl(p, qs[k])) for k in range(3))
    zz -= 0.5 * grad
p_gd = softmax(zz)
arith = (w[:, None] * qs).sum(0)
obj = lambda p: sum(w[k] * kl(p, qs[k]) for k in range(3))
R["H"] = {"teachers": qs.round(4).tolist(), "w": w.tolist(), "geometric": geo.round(4).tolist(), "arithmetic": arith.round(4).tolist(),
          "gd_residual": float(abs(p_gd - geo).max()), "obj_geo": obj(geo), "obj_arith": obj(arith)}
log(f"gradient descent against closed form: max |p_gd - geometric mean| = {R['H']['gd_residual']:.1e}; "
    f"objective at the geometric mean {obj(geo):.4f}, at the arithmetic mixture {obj(arith):.4f}")
assert R["H"]["gd_residual"] < 1e-6 and obj(geo) < obj(arith)

# ------------------------------------------------------------------------------------------ I
log("\n## I. human labels (noisy, unbiased) against AI labels (clean, biased toward length), linear reward model")


def fit_logistic(X, y, iters=60):
    w = np.zeros(X.shape[1])
    for _ in range(iters):                                     # Newton's method, tiny ridge for stability
        p = 1 / (1 + np.exp(-np.clip(X @ w, -500, 500)))
        Hm = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(X.shape[1])
        w += np.linalg.solve(Hm, X.T @ (y - p) - 1e-6 * w)
    return w


b_bias, flip, kappa_h, kappa_ai = 0.5, 0.25, 2.0, 4.0
Ns = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]
seedsI = 40
gtest = np.random.default_rng(99)
Xt = gtest.normal(size=(50_000, 2))                            # (quality gap, length gap) of held-out pairs
acc = {"human": np.zeros((seedsI, len(Ns))), "ai": np.zeros((seedsI, len(Ns)))}
for sd in range(seedsI):
    g = np.random.default_rng(500 + sd)
    X = g.normal(size=(max(Ns), 2))
    yh = (g.random(len(X)) < 1 / (1 + np.exp(-kappa_h * X[:, 0]))).astype(float)
    yh = np.where(g.random(len(X)) < flip, 1 - yh, yh)        # an annotator who is careless a quarter of the time
    ya = (g.random(len(X)) < 1 / (1 + np.exp(-kappa_ai * (X[:, 0] + b_bias * X[:, 1])))).astype(float)
    for j, n in enumerate(Ns):
        for name, y in (("human", yh), ("ai", ya)):
            w_ = fit_logistic(X[:n], y[:n])
            acc[name][sd, j] = np.mean(np.sign(Xt @ w_) == np.sign(Xt[:, 0]))
I = {"N": Ns, "seeds": seedsI, "bias": b_bias, "flip": flip, "cost": {"human": 1.0, "ai": 0.01},
     "predicted_ai_limit": 1 - math.atan(b_bias) / math.pi}
for name in acc:
    I[name] = acc[name].mean(0).round(4).tolist()
    I[name + "_se"] = (acc[name].std(0, ddof=1) / math.sqrt(seedsI)).round(4).tolist()
diff = acc["human"] - acc["ai"]
I["diff"] = diff.mean(0).round(4).tolist()
I["diff_se"] = (diff.std(0, ddof=1) / math.sqrt(seedsI)).round(4).tolist()
for j, n in enumerate(Ns):
    log(f"N = {n:6d} labels: human {I['human'][j]:.3f} +- {I['human_se'][j]:.3f}   AI {I['ai'][j]:.3f} +- {I['ai_se'][j]:.3f}   "
        f"human - AI {I['diff'][j]:+.3f} +- {I['diff_se'][j]:.3f}")
log(f"predicted AI limit 1 - arctan({b_bias})/pi = {I['predicted_ai_limit']:.4f}")
# Same budget: $100 buys 100 human labels or 10,000 AI labels.
j100, j10k = Ns.index(100), None
R["I"] = I

# ------------------------------------------------------------------------------------------ J
log("\n## J. a judge asked k times: per-call noise averages out, a position bias needs the swapped order")
g = np.random.default_rng(31)
dq = g.normal(0, 0.6, 20000)                                   # quality gap (A minus B) of each pair
pos = 0.8                                                      # the judge's extra logit for whatever is shown first
J = {"ks": [1, 2, 4, 8, 16, 32], "same_order": [], "both_orders": [], "pos_bias": pos}
for k in J["ks"]:
    pA = 1 / (1 + np.exp(-(3 * dq + pos)))                     # A shown first
    pB = 1 / (1 + np.exp(-(-3 * dq + pos)))                    # swapped: B shown first, judge says "first is better"
    votes1 = g.binomial(k, pA)
    same = np.where(votes1 * 2 == k, 0.5, (votes1 * 2 > k)).astype(float)
    half = max(1, k // 2)                                      # k calls in all: k/2 in each order (k = 1: one order only)
    va = g.binomial(half, pA)
    vb = g.binomial(half, pB) if k > 1 else np.zeros_like(va)
    score = va / half - (vb / half if k > 1 else 0.5)          # >0: A preferred
    both = np.where(score == 0, 0.5, score > 0).astype(float)
    truth = (dq > 0).astype(float)
    J["same_order"].append(float(np.mean(np.where(same == 0.5, 0.5, same == truth))))
    J["both_orders"].append(float(np.mean(np.where(both == 0.5, 0.5, both == truth))))
    log(f"k = {k:2d}: one order {J['same_order'][-1]:.3f}   both orders {J['both_orders'][-1]:.3f}")
R["J"] = J

# ------------------------------------------------------------------------------------------ box runs
box = {}
for f in sorted((HERE / "data").glob("ch12-box-*.json")):
    box[f.stem.replace("ch12-box-", "")] = json.loads(f.read_text())
if box:
    R["box"] = box
    log(f"\nbox results included: {', '.join(box)}")

out = HERE / "data" / "ch12-results.json"
text = json.dumps(R, separators=(",", ":"))
out.write_text(text, encoding="utf-8")
(HERE / "assets" / "ch12-data.js").write_text(
    "/* Generated by checks/ch12_distill.py from data/ch12-results.json. Do not edit. */\nwindow.CH12 = " + text + ";\n", encoding="utf-8")
log(f"\nwrote data/ch12-results.json ({len(text)} bytes) and assets/ch12-data.js")
if "--log" in sys.argv:
    (HERE / "data" / "ch12-distill-2026-11-29.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
