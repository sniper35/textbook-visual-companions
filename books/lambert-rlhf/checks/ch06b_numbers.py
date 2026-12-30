#!/usr/bin/env python3
"""Chapter 6b (Lambert pp. 79-100): every computed number on the companion page that is not a training run.

    python3 books/lambert-rlhf/checks/ch06b_numbers.py

Sections, in page order:
  agg       the p. 82-83 worked example and per-token gradient weights of eq. 69-71
  async     generation/training timelines of fig. 26 with heavy-tailed answer lengths (seeded simulation)
  tis       bias and variance of truncated importance sampling (eq. 72-73) against the cap C, exact enumeration
  center    score centering (eq. 79-87): the identities checked on random instances, and a small training run
  whiten    the PPO listing (p. 93) whitens advantages over padding too; how much that moves real tokens
  gae       bias and variance of GAE (eq. 92) against lambda on a toy token chain with an imperfect value function
  clip      PPO clip fraction against gradient steps per batch (sec. 6.4.2)
Writes data/ch06b-numbers.json. Seeded and deterministic.
"""
import json
import math
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
R = {}
LOG = []


def log(s=""):
    print(s)
    LOG.append(s)


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


# ---------------------------------------------------------------- aggregation (p. 82-83)
def agg():
    log("## agg: loss aggregation, eq. 69-71")
    s1, s2 = np.array([1, 1, 1, 1, 10.0]), np.array([1.0] * 9 + [10])
    st1 = (s1.mean() + s2.mean()) / 2
    st2 = (s1.sum() + s2.sum()) / (len(s1) + len(s2))
    st3 = [float(s1.sum() / 10), float(s2.sum() / 10)]
    log(f"p. 82: means {s1.mean():.2f}, {s2.mean():.2f}; strategy 1 {st1:.3f}; strategy 2 {st2:.3f}; strategy 3 per sequence {st3}, batch {np.mean(st3):.3f}")
    # per-token weight d loss / d l_{i,t} for lengths 4 and 7 (B = 2), L_max = 7
    lens, B, Lmax = [4, 7], 2, 7
    w = {"sequence": [1 / (B * n) for n in lens], "token": [1 / sum(lens)] * 2, "fixed": [1 / (B * Lmax)] * 2}
    log(f"per-token weight dL/dl (lengths 4, 7): {json.dumps({k: [round(x, 4) for x in v] for k, v in w.items()})}; times the advantage 2 these are the book's 0.25/0.1429, 0.1818, 0.1429")
    R["agg"] = {"st1": st1, "st2": st2, "st3": st3, "weights": w}


# ---------------------------------------------------------------- asynchronous RL (fig. 26)
def asyncsim():
    log("\n## async: idle time when a batch waits for its longest answer (fig. 26)")
    rng = np.random.default_rng(26)
    out = {}
    for sigma in (0.25, 0.5, 1.0, 1.5):
        idle = []
        for _ in range(2000):
            L = np.minimum(rng.lognormal(np.log(2000), sigma, 64), 32768)
            idle.append(1 - L.mean() / L.max())
        out[str(sigma)] = float(np.mean(idle))
        log(f"lognormal answer lengths, sigma {sigma}: 64 answers per batch, median 2,000 tokens, cap 32,768 -> decode slots idle while waiting for the longest: {100 * np.mean(idle):.1f}%")
    # three schedules: g = generation time, u = update time, per batch, in arbitrary units
    sched = {}
    for g, u in ((3.0, 1.0), (1.0, 1.0), (1.0, 3.0)):
        merged = g + u                       # both phases on every GPU, one after the other
        separate = g + u                     # half the GPUs generate, half train; each waits for the other
        asyn = max(g, u)                     # one step off-policy: both halves busy at once
        sched[f"{g}:{u}"] = {"merged_step": merged, "separate_step": separate, "async_step": asyn,
                             "separate_util": (g + u) / (2 * separate), "async_util": (g + u) / (2 * asyn)}
        log(f"g = {g}, u = {u}: time per step merged {merged}, separate {separate} (each half busy {100 * (g + u) / (2 * separate):.0f}%), asynchronous {asyn} (busy {100 * (g + u) / (2 * asyn):.0f}%)")
    R["async"] = {"idle_by_sigma": out, "schedules": sched}


# ---------------------------------------------------------------- truncated importance sampling (eq. 72-73)
def tis():
    log("\n## tis: truncated importance sampling, exact over a 64-token vocabulary, 400 random positions")
    rng = np.random.default_rng(72)
    V, n_inst, N = 64, 400, 64
    Cs = [1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0, np.inf]
    res = {}
    for noise in (0.1, 0.3, 1.0):
        bias2 = np.zeros(len(Cs) + 1)
        var = np.zeros(len(Cs) + 1)
        maxw = []
        for _ in range(n_inst):
            z = 3.0 * rng.normal(size=V)                      # peaked next-token distributions, like an LM
            pl = softmax(z)                                   # learner
            ps = softmax(z + noise * rng.normal(size=V))      # sampler: same weights, different kernels/precision
            f = rng.normal(size=V)                            # what is being averaged (advantage x score component)
            truth = (pl * f).sum()
            rho = pl / ps
            maxw.append(rho.max())
            for i, C in enumerate(Cs + ["none"]):
                w = np.ones(V) if C == "none" else np.minimum(rho, C)
                m = (ps * w * f).sum()
                bias2[i] += (m - truth) ** 2
                var[i] += (ps * (w * f) ** 2).sum() - m ** 2
        bias = np.sqrt(bias2 / n_inst)
        var = var / n_inst
        mse = bias ** 2 + var / N
        rows = [{"C": (None if C == np.inf else C) if C != "none" else "none", "bias": float(b), "var": float(v), "mse": float(e)}
                for C, b, v, e in zip(Cs + ["none"], bias, var, mse)]
        res[str(noise)] = {"rows": rows, "median_max_ratio": float(np.median(maxw))}
        log(f"sampler logits = learner logits + N(0, {noise}^2): median of the largest ratio at a position {np.median(maxw):.2f}")
        for r in rows:
            log(f"   C = {str(r['C']):>5s}: rms bias {r['bias']:.4f}  variance per sample {r['var']:.4f}  MSE of a {N}-sample mean {r['mse']:.5f}")
    R["tis"] = {"V": V, "instances": n_inst, "N": N, "by_noise": res}


# ---------------------------------------------------------------- score centering (eq. 79-87)
def center():
    log("\n## center: score centering, with the logits as parameters (xi_v = e_v - pi_learner)")
    rng = np.random.default_rng(79)
    worst = {"eq79": 0.0, "eq83": 0.0, "eq87": 0.0, "approx_sum": 0.0}
    for _ in range(200):
        V, k = 30, 5
        z = 2.0 * rng.normal(size=V)
        pl = softmax(z)
        ps = softmax(z + 0.7 * rng.normal(size=V))
        A = rng.normal(size=V) + 0.8                          # an advantage per sampled token, mean not 0
        xi = np.eye(V) - pl[None, :]                          # row v: d log pi_l(v) / d logits
        worst["eq79"] = max(worst["eq79"], np.abs((pl[:, None] * xi).sum(0)).max())   # E_learner[xi] = 0
        xibar = (ps[:, None] * xi).sum(0)                     # eq. 80
        EA = (ps * A).sum()
        cov = (ps[:, None] * (A[:, None] - EA) * (xi - xibar)).sum(0)
        lhs = (ps[:, None] * A[:, None] * (xi - xibar)).sum(0)   # E_sampler[A (xi - xibar)]
        worst["eq83"] = max(worst["eq83"], np.abs(lhs - cov).max())
        head = np.argsort(-ps)[:k]
        inH = np.zeros(V, bool)
        inH[head] = True
        kappa = (1 - ps[inH].sum()) / (1 - pl[inH].sum())
        pshat = np.where(inH, ps, kappa * pl)                 # eq. 86
        full = (pshat[:, None] * xi).sum(0)                   # left side of eq. 87
        headonly = ((ps - kappa * pl)[inH][:, None] * xi[inH]).sum(0)   # right side of eq. 87
        worst["eq87"] = max(worst["eq87"], np.abs(full - headonly).max())
        worst["approx_sum"] = max(worst["approx_sum"], abs(pshat.sum() - 1))
    log(f"200 random positions, V = 30, k = 5: max |E_learner[xi]| {worst['eq79']:.1e}; max |E_s[A(xi - xibar)] - Cov_s(A, xi)| {worst['eq83']:.1e}; "
        f"max |sum over V vs head-only form of (87)| {worst['eq87']:.1e}; |sum pi_hat - 1| {worst['approx_sum']:.1e}")

    # A small training run at one position with a 20-token vocabulary and a reward per token. The sampler is the
    # learner as it was `lag` updates ago (an asynchronous system where the actors' weights trail the learner's).
    # Advantages are the raw rewards (A = r >= 0, mean well above 0), or reward minus the batch mean.
    V, steps, lr, Bsz, lag = 20, 300, 1.0, 64, 8
    rew = np.linspace(0, 1, V) ** 2
    out = {}
    for mode in ("on-policy", "stale", "stale, centered", "stale, batch-mean baseline"):
        rng = np.random.default_rng(80)
        traj, drift = [], []
        for seed in range(20):
            th = np.random.default_rng(seed).normal(size=V) - 2.0 * rew
            past = [th.copy()] * lag
            r_seed = []
            for _ in range(steps):
                pl = softmax(th)
                ps = pl if mode == "on-policy" else softmax(past[0])
                v = rng.choice(V, size=Bsz, p=ps)
                A = rew[v] - (rew[v].mean() if mode.endswith("baseline") else 0.0)
                score = np.eye(V)[v] - pl                      # xi for each sampled token
                if mode == "stale, centered":
                    score = score - (ps - pl)                  # minus xibar = E_sampler[xi] = ps - pl
                drift.append(float(np.abs(A.mean() * (ps - pl)).sum()))
                past = past[1:] + [th.copy()]
                th = th + lr * (A[:, None] * score).mean(0)
                r_seed.append(float((softmax(th) * rew).sum()))
            traj.append(r_seed)
        traj = np.array(traj)
        half = traj[:, :100].mean(1)
        out[mode] = {"mean": traj.mean(0)[::3].tolist(), "first100": float(half.mean()), "first100_se": float(half.std(ddof=1) / math.sqrt(20)),
                     "final": float(traj[:, -50:].mean()), "drift": float(np.mean(drift)), "per_seed_first100": half.tolist()}
        log(f"   {mode:28s}: expected reward, mean over steps 1-100 {out[mode]['first100']:.4f} +- {out[mode]['first100_se']:.4f}; "
            f"over the last 50 {out[mode]['final']:.4f}; mean |E[A](pi_s - pi_l)| {out[mode]['drift']:.4f}")
    for a_, b_ in (("stale", "stale, centered"), ("stale", "on-policy")):
        d = np.array(out[b_]["per_seed_first100"]) - np.array(out[a_]["per_seed_first100"])
        out[f"{b_} minus {a_}"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))]
        log(f"   paired, steps 1-100: ({b_}) - ({a_}) = {d.mean():+.4f} +- {d.std(ddof=1) / math.sqrt(len(d)):.4f}")
    R["center"] = {"worst": worst, "train": out, "steps": steps}


# ---------------------------------------------------------------- PPO whitening over padding (p. 93)
def whiten():
    log("\n## whiten: the p. 93 listing whitens advantages over every position of the (B*G, L) tensor")
    rng = np.random.default_rng(93)
    shifts = []
    for _ in range(500):
        N, L = 16, 64
        lens = rng.integers(8, L + 1, N)
        mask = (np.arange(L)[None, :] < lens[:, None]).astype(float)
        rewards = np.zeros((N, L))
        rewards[np.arange(N), lens - 1] = rng.random(N) < 0.5
        values = 0.5 + 0.1 * rng.normal(size=(N, L))          # the value head outputs something everywhere
        returns = np.zeros((N, L))
        run = np.zeros(N)
        for t in reversed(range(L)):
            run = (rewards[:, t] + run) * mask[:, t]
            returns[:, t] = run
        adv = returns - values
        book = (adv - adv.mean()) / (adv.std(ddof=1) + 1e-8)  # torch .std() is unbiased
        m = (adv * mask).sum() / mask.sum()
        s = np.sqrt((((adv - m) * mask) ** 2).sum() / mask.sum())
        fixed = (adv - m) / (s + 1e-8)
        shifts.append([np.abs(book - fixed)[mask > 0].mean(), (book * mask).sum() / mask.sum(), 1 - mask.mean()])
    sh = np.array(shifts).mean(0)
    log(f"16 completions of 8-64 tokens padded to 64, rewards 0/1, values about 0.5: padding is {100 * sh[2]:.0f}% of the tensor")
    log(f"   mean change of a real token's advantage {sh[0]:.3f}; mean advantage over real tokens after the book's whitening {sh[1]:+.3f} (0 when masked)")
    R["whiten"] = {"mean_abs_change": float(sh[0]), "mean_real_adv": float(sh[1]), "pad_frac": float(sh[2])}


# ---------------------------------------------------------------- GAE lambda (eq. 92)
def gae():
    log("\n## gae: error of the GAE advantage against lambda, toy token chain")
    rng = np.random.default_rng(92)
    L, E = 32, 20000
    lams = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.98, 1.0]
    res = {}
    for name, shrink, noise in (("noisy value", 1.0, 0.15), ("shrunk value", 0.6, 0.05), ("untrained value", 0.0, 0.0)):
        # Hidden quality x_t of the partial answer: each token moves it by a step d_t ~ N(0, 0.1^2);
        # the final reward is x_L. True V(s_t) = x_t, the true advantage of token t is d_t.
        d = 0.1 * rng.normal(size=(E, L))
        x = np.concatenate([np.zeros((E, 1)), np.cumsum(d, 1)], 1)       # x_0 .. x_L
        Vhat = shrink * x[:, :L] + noise * rng.normal(size=(E, L))         # value head at s_0 .. s_{L-1}
        r = np.zeros((E, L))
        r[:, -1] = x[:, L]
        rows = []
        for lam in lams:
            adv = np.zeros((E, L))
            run = np.zeros(E)
            nxt = np.zeros(E)
            for t in reversed(range(L)):
                nd = 0.0 if t == L - 1 else 1.0
                delta = r[:, t] + nd * nxt - Vhat[:, t]
                run = delta + lam * nd * run
                adv[:, t] = run
                nxt = Vhat[:, t]
            err = adv - d
            # Write the estimate as carry x (true advantage) + noise. `carry` is how much of the true advantage the
            # estimate holds (1 = unbiased); the policy gradient's signal-to-noise ratio is carry^2 var(d) / var(noise).
            carry = (adv * d).sum() / (d * d).sum()
            noise_var = float(((adv - carry * d) ** 2).mean())
            rows.append({"lam": lam, "mse": float((err ** 2).mean()), "carry": float(carry), "noise": noise_var,
                         "snr": float(carry ** 2 * (d * d).mean() / noise_var)})
        best = max(rows, key=lambda q: q["snr"])
        res[name] = {"rows": rows, "best": best["lam"]}
        log(f"   {name} (value head = {shrink} x + N(0, {noise}^2)):")
        for q in rows:
            log(f"      lam {q['lam']:4.2f}: carries {q['carry']:.3f} of the true advantage, noise variance {q['noise']:.4f}, "
                f"signal-to-noise {q['snr']:.3f}, MSE {q['mse']:.4f}")
        log(f"      best signal-to-noise at lam = {best['lam']}")
    R["gae"] = {"L": L, "episodes": E, "lams": lams, "cases": res}


# ---------------------------------------------------------------- clip fraction vs gradient steps (6.4.2)
def clip():
    log("\n## clip: PPO clip fraction against gradient steps per batch (soft-max policy, 32 prompts x 50 tokens)")
    rng = np.random.default_rng(98)
    P, V, Bsz, eps, lr = 32, 50, 1024, 0.2, 0.3
    res = []
    for steps in (1, 2, 4, 8, 16):
        cf, kl = [], []
        for seed in range(20):
            g = np.random.default_rng(seed)
            th0 = 2.0 * g.normal(size=(P, V))
            rew = g.random((P, V))
            pi0 = softmax(th0)
            s = g.integers(0, P, Bsz)
            a = np.array([g.choice(V, p=pi0[i]) for i in s])
            A = rew[s, a] - (pi0 * rew).sum(1)[s]
            A = (A - A.mean()) / (A.std() + 1e-8)
            old = np.log(pi0[s, a])
            th = th0.copy()
            fr = []
            mb = Bsz // steps                                  # the batch split into `steps` minibatches, one pass
            for k in range(steps):
                idx = np.arange(k * mb, (k + 1) * mb)
                pi = softmax(th)
                ratio = np.exp(np.log(pi[s[idx], a[idx]]) - old[idx])
                l1, l2 = -A[idx] * ratio, -A[idx] * np.clip(ratio, 1 - eps, 1 + eps)
                fr.append(float((l2 > l1).mean()))
                active = l1 >= l2                              # gradient flows only through the unclipped branch
                grad = np.zeros_like(th)
                coef = np.where(active, A[idx] * ratio, 0.0) / mb
                onehot = np.zeros((mb, V))
                onehot[np.arange(mb), a[idx]] = 1
                np.add.at(grad, s[idx], coef[:, None] * (onehot - pi[s[idx]]))
                th = th + lr * P * grad
            pin = softmax(th)
            cf.append(np.mean(fr))
            kl.append(float((pi0 * (np.log(pi0) - np.log(pin))).sum(1).mean()))
        res.append({"steps": steps, "clip_frac": float(np.mean(cf)), "kl": float(np.mean(kl))})
        log(f"   {steps:2d} gradient steps per batch: clip fraction {np.mean(cf):.3f}   KL(old || new) after the batch {np.mean(kl):.4f}")
    R["clip"] = res


def main():
    t0 = time.time()
    for f in (agg, asyncsim, tis, center, whiten, gae, clip):
        f()
    log(f"\ntotal {time.time() - t0:.1f} s")
    (HERE / "data" / "ch06b-numbers.json").write_text(json.dumps(R, separators=(",", ":")), encoding="utf-8")
    head = f"# checks/ch06b_numbers.py, run {time.strftime('%Y-%m-%d')}, numpy {np.__version__}\n"
    (HERE / "data" / f"ch06b-numbers-{time.strftime('%Y-%m-%d')}.txt").write_text(head + "\n".join(LOG) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
