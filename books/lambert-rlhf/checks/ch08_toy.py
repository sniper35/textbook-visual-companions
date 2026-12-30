#!/usr/bin/env python3
"""Chapter 8 (Direct alignment algorithms), Lambert RLHF: every toy number on the companion page.

    python3 books/lambert-rlhf/checks/ch08_toy.py

Writes data/ch08-toy.json (merged into assets/ch08-data.js by checks/ch08_build_data.py) and prints a log,
kept as data/ch08-toy-2026-11-29.txt. Seeded and deterministic. numpy only.

A "completion" here is one of K items, and a policy is a probability vector over them: the bandit form of
the RLHF problem that the derivation in Section 8.1.2 works with (one prompt x, sums over y).

  A. The derivation, checked two ways: the closed form (eq. 110) against direct gradient ascent on the
     objective (eq. 97); the identity J(pi) = beta log Z - beta KL(pi || pi*); the Bradley-Terry step (eq. 119);
     the gradient (eq. 123) against finite differences.
  B. DPO trained on sampled preferences recovers pi*: KL(pi* || pi_theta) against the number of pairs.
  C. Offline against online preference data (Section 8.5), same label budget, paired over seeds.
  D. Preference displacement (Section 8.2) in a log-linear policy with three completions.
  E. Section 8.3's memory claim, by accounting (bytes per parameter); the box measures it.
"""
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = {}


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def kl(p, q):
    return float(np.sum(p * (np.log(p) - np.log(q))))


def sig(x):
    return 1 / (1 + np.exp(-x))


def objective(pi, ref, r, beta):                     # eq. 97 for one prompt
    return float(pi @ r - beta * kl(pi, ref))


# The page's running example: six completions of one prompt.
REF = np.array([0.30, 0.25, 0.20, 0.12, 0.08, 0.05])
R = np.array([0.2, 1.0, -0.5, 1.6, 0.4, 2.2])
BETA = 1.0


def pi_star(ref, r, beta):                            # eq. 110
    w = ref * np.exp(r / beta)
    return w / w.sum(), float(w.sum())


# ------------------------------------------------------------------------------------------------ A
def part_a():
    print("== A. The derivation of Section 8.1.2, checked numerically")
    ps, Z = pi_star(REF, R, BETA)
    print(f"example: pi_ref {REF.tolist()}, r {R.tolist()}, beta {BETA}")
    print(f"  Z = {Z:.4f}, beta log Z = {BETA * np.log(Z):.4f}, pi* = {np.round(ps, 4).tolist()}")
    print(f"  J(pi_ref) = {objective(REF, REF, R, BETA):.4f}, J(pi*) = {objective(ps, REF, R, BETA):.4f}, "
          f"J(greedy) = {objective(np.eye(6)[R.argmax()] * (1 - 1e-12) + 1e-12 / 6, REF, R, BETA):.4f}")
    OUT["example"] = dict(ref=REF.tolist(), r=R.tolist(), beta=BETA, Z=Z, pistar=ps.tolist(),
                          J_ref=objective(REF, REF, R, BETA), J_star=objective(ps, REF, R, BETA))
    rng = np.random.default_rng(8)
    worst = dict(ascent=0.0, stationary=0.0, beaten=0, identity=0.0, bt=0.0, grad=0.0, rstar=0.0)
    for trial in range(200):
        K = int(rng.integers(3, 12))
        ref = rng.dirichlet(np.ones(K))
        r = rng.normal(0, 1.5, K)
        beta = float(np.exp(rng.uniform(np.log(0.2), np.log(5))))
        ps, Z = pi_star(ref, r, beta)
        # Route 2: gradient ascent on the logits of pi, from pi_ref, on the exact objective.
        z = np.log(ref).copy()
        for _ in range(40000):
            pi = softmax(z)
            g = r - beta * (np.log(pi) - np.log(ref))         # d J / d pi, up to a constant
            z += 2.0 / beta * pi * (g - pi @ g)               # chain rule through the softmax
        worst["ascent"] = max(worst["ascent"], float(np.abs(softmax(z) - ps).max()))
        # Stationarity: at pi* the gradient of J along the simplex is zero (J is strictly concave, so this is
        # the maximum), and no random policy beats it.
        g = r - beta * (np.log(ps) - np.log(ref))
        worst["stationary"] = max(worst["stationary"], float(np.abs(g - ps @ g).max()))
        Jstar = objective(ps, ref, r, beta)
        worst["beaten"] += int(sum(objective(q, ref, r, beta) > Jstar for q in rng.dirichlet(np.ones(K) * 0.5, 50)))
        # Identity: J(pi) = beta log Z - beta KL(pi || pi*), for random pi.
        pi = rng.dirichlet(np.ones(K))
        worst["identity"] = max(worst["identity"], abs(objective(pi, ref, r, beta) - (beta * np.log(Z) - beta * kl(pi, ps))))
        # eq. 115 recovers r exactly; eq. 119 equals the Bradley-Terry probability of eq. 111.
        rstar = beta * np.log(ps / ref) + beta * np.log(Z)
        worst["rstar"] = max(worst["rstar"], float(np.abs(rstar - r).max()))
        i, j = rng.choice(K, 2, replace=False)
        bt = np.exp(r[i]) / (np.exp(r[i]) + np.exp(r[j]))
        dpo = sig(beta * np.log(ps[i] / ref[i]) - beta * np.log(ps[j] / ref[j]))
        worst["bt"] = max(worst["bt"], abs(bt - dpo))
        # eq. 123 against central differences, for a tabular policy pi_theta = softmax(theta).
        th = rng.normal(0, 1, K)
        c, rj = i, j

        def loss(t):
            p = softmax(t)
            return -np.log(sig(beta * np.log(p[c] / ref[c]) - beta * np.log(p[rj] / ref[rj])))
        p = softmax(th)
        u = beta * np.log(p[c] / ref[c]) - beta * np.log(p[rj] / ref[rj])
        glog = lambda k: np.eye(K)[k] - p                        # grad of log softmax(theta)[k]
        g123 = -beta * sig(-u) * (glog(c) - glog(rj))
        fd = np.array([(loss(th + 1e-6 * np.eye(K)[k]) - loss(th - 1e-6 * np.eye(K)[k])) / 2e-6 for k in range(K)])
        worst["grad"] = max(worst["grad"], float(np.abs(fd - g123).max()))
    for k, v in worst.items():
        print(f"  200 random problems, {'random policies (of 10,000) beating pi*: ' + str(v) if k == 'beaten' else f'largest residual, {k:10s}: {v:.1e}'}")
    assert worst["ascent"] < 1e-4 and worst["stationary"] < 1e-12 and worst["beaten"] == 0 and worst["identity"] < 1e-10 and worst["bt"] < 1e-12 and worst["grad"] < 1e-7 and worst["rstar"] < 1e-10
    OUT["derivation_residuals"] = worst


# ------------------------------------------------------------------------------------------------ B
def dpo_fit(ref, pairs, beta, steps=3000, lr=2.0, delta0=None, track=None):
    """Full-batch gradient descent on the mean DPO loss over a tabular policy log pi = log ref + delta - logZ.
    pairs: (n, 2) int array, column 0 chosen. Returns delta."""
    K = len(ref)
    d = np.zeros(K) if delta0 is None else delta0.copy()
    c, rj = pairs[:, 0], pairs[:, 1]
    n = len(pairs)
    for s in range(steps):
        h = beta * (d[c] - d[rj])                     # DPO logits; the normaliser cancels inside a pair
        w = sig(-h)                                    # the weight of eq. 96
        g = np.zeros(K)
        np.add.at(g, c, -beta * w / n)
        np.add.at(g, rj, beta * w / n)
        d -= lr * g
        if track is not None and (s + 1) in track:
            track[s + 1] = softmax(np.log(ref) + d)
    return d


def bt_pairs(rng, sample, r, n):
    """n preference pairs: two different completions drawn by `sample`, labelled by Bradley-Terry on r."""
    out = []
    while len(out) < n:
        a, b = sample(), sample()
        if a == b:
            continue
        out.append((a, b) if rng.random() < sig(r[a] - r[b]) else (b, a))
    return np.array(out)


def part_b():
    print("== B. DPO on sampled preferences recovers pi* (the six-completion example, beta = 1)")
    ps, _ = pi_star(REF, R, BETA)
    sizes, seeds = [30, 100, 300, 1000, 3000], 20
    res = {}
    for n in sizes:
        vals, sep = [], []
        for seed in range(seeds):
            rng = np.random.default_rng(1000 + seed)
            pairs = bt_pairs(rng, lambda: int(rng.integers(6)), R, n)          # pairs drawn uniformly
            d = dpo_fit(REF, pairs, BETA, steps=4000, lr=3.0)
            vals.append(kl(ps, softmax(np.log(REF) + d)))
            # Separation: some completion that won every comparison it was in, or lost every one. Then the DPO
            # loss has no finite minimiser and gradient descent keeps pushing that completion's probability.
            wins, losses = np.bincount(pairs[:, 0], minlength=6), np.bincount(pairs[:, 1], minlength=6)
            sep.append(bool(((wins > 0) & (losses == 0)).any() or ((losses > 0) & (wins == 0)).any()))
        vals = np.array(vals)
        sep = np.array(sep)
        if sep.any():
            print(f"         separated data in {sep.sum()} of {seeds} seeds: mean KL {vals[sep].mean():.4f} there, "
                  f"{vals[~sep].mean() if (~sep).any() else float('nan'):.4f} elsewhere")
        res[n] = dict(mean=float(vals.mean()), se=float(vals.std(ddof=1) / np.sqrt(seeds)), median=float(np.median(vals)))
        print(f"  {n:5d} pairs: KL(pi* || pi_DPO) = {vals.mean():.4f} ± {res[n]['se']:.4f} (median {np.median(vals):.4f}), {seeds} seeds")
    # One run tracked over training, for the figure: 1000 pairs.
    rng = np.random.default_rng(1000)
    pairs = bt_pairs(rng, lambda: int(rng.integers(6)), R, 1000)
    marks = [0, 10, 20, 50, 100, 200, 400, 700, 1000, 1500, 2000, 3000, 4000]
    track = {m: None for m in marks[1:]}
    d = dpo_fit(REF, pairs, BETA, steps=4000, lr=3.0, track=track)
    traj = [REF.tolist()] + [track[m].tolist() for m in marks[1:]]
    kls = [kl(ps, np.array(p)) for p in traj]
    print("  one run, 1000 pairs, KL by step:", ", ".join(f"{m}: {v:.4f}" for m, v in zip(marks, kls)))
    print("  its final pi:", np.round(traj[-1], 4).tolist(), " pi*:", np.round(ps, 4).tolist())
    # The implicit reward: beta * delta should equal r up to one constant.
    shift = BETA * d - R
    print(f"  implicit reward beta*log(pi/pi_ref) minus r: spread {shift.max() - shift.min():.3f} (0 = equal up to a constant)")
    OUT["recover"] = dict(sizes=sizes, seeds=seeds, kl={str(k): v for k, v in res.items()}, steps=marks, traj=traj, kl_traj=kls,
                          implicit_minus_r=shift.tolist())


# ------------------------------------------------------------------------------------------------ C
def part_c():
    print("== C. Offline against online preference data, same label budget (an analogue of Section 8.5)")
    K, beta, budget, rounds, seeds = 20, 0.5, 400, 10, 40
    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(5000 + seed)
        z = rng.normal(0, 1.5, K)
        ref = softmax(z)
        r = -0.6 * (z - z.mean()) / z.std() + 0.8 * rng.normal(0, 1, K)       # the best completions are rare under pi_ref
        ps, _ = pi_star(ref, r, beta)
        J = lambda p: objective(p, ref, r, beta)
        # Offline: every pair drawn from pi_ref before training.
        pairs = bt_pairs(rng, lambda: int(rng.choice(K, p=ref)), r, budget)
        p_off = softmax(np.log(ref) + dpo_fit(ref, pairs, beta, steps=3000, lr=2.0))
        # Online: ten rounds, each drawn from the current policy, refit on everything so far.
        d, data = np.zeros(K), np.zeros((0, 2), int)
        for _ in range(rounds):
            cur = softmax(np.log(ref) + d)
            data = np.vstack([data, bt_pairs(rng, lambda: int(rng.choice(K, p=cur)), r, budget // rounds)])
            d = dpo_fit(ref, data, beta, steps=3000, lr=2.0)
        p_on = softmax(np.log(ref) + d)
        rows.append(dict(J_ref=J(ref), J_star=J(ps), J_off=J(p_off), J_on=J(p_on),
                         R_off=float(p_off @ r), R_on=float(p_on @ r), R_star=float(ps @ r), R_ref=float(ref @ r),
                         KL_off=kl(p_off, ref), KL_on=kl(p_on, ref), KL_star=kl(ps, ref),
                         cover_off=float(len(np.unique(pairs)) / K), cover_on=float(len(np.unique(data)) / K)))
    A = {k: np.array([row[k] for row in rows]) for k in rows[0]}
    gap = lambda a: (A["J_star"] - A[a])                 # shortfall from the optimum, per problem
    se = lambda v: float(v.std(ddof=1) / np.sqrt(len(v)))
    summ = {}
    for name in ("ref", "off", "on"):
        v = gap("J_" + name)
        summ[name] = dict(shortfall=float(v.mean()), se=se(v))
        print(f"  {name:4s}: J* - J = {v.mean():.4f} ± {se(v):.4f}")
    diff = gap("J_off") - gap("J_on")
    summ["paired_off_minus_on"] = dict(mean=float(diff.mean()), se=se(diff), online_better=int((diff > 0).sum()), seeds=seeds)
    print(f"  paired shortfall, offline minus online: {diff.mean():.4f} ± {se(diff):.4f}; online better on {(diff > 0).sum()} of {seeds}")
    print(f"  expected reward: ref {A['R_ref'].mean():.3f}, offline {A['R_off'].mean():.3f}, online {A['R_on'].mean():.3f}, pi* {A['R_star'].mean():.3f}")
    print(f"  KL to ref: offline {A['KL_off'].mean():.3f}, online {A['KL_on'].mean():.3f}, pi* {A['KL_star'].mean():.3f}")
    print(f"  completions that appear in some pair: offline {A['cover_off'].mean():.2f}, online {A['cover_on'].mean():.2f}")
    summ.update(R={k: float(A["R_" + k].mean()) for k in ("ref", "off", "on", "star")},
                KL={k: float(A["KL_" + k].mean()) for k in ("off", "on", "star")},
                cover={k: float(A["cover_" + k].mean()) for k in ("off", "on")},
                setup=dict(K=K, beta=beta, budget=budget, rounds=rounds, seeds=seeds),
                per_seed=dict(off=gap("J_off").tolist(), on=gap("J_on").tolist()))
    OUT["online"] = summ


# ------------------------------------------------------------------------------------------------ D
def part_d():
    print("== D. Preference displacement in a log-linear policy (three completions, one pair)")
    phi = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 3.0]])          # chosen c, rejected r, unseen u
    beta, lr, steps = 1.0, 0.5, 40
    th = np.zeros(2)
    rows = []
    for s in range(steps + 1):
        lp = np.log(softmax(phi @ th))
        rows.append(dict(step=s, c=float(lp[0]), r=float(lp[1]), u=float(lp[2]), margin=float(lp[0] - lp[1])))
        h = beta * (lp[0] - lp[1])                                  # reference = the start, so log-ratio gaps = log-prob gaps
        th += lr * beta * sig(-h) * (phi[0] - phi[1])              # gradient descent on -log sigma(h)
    for s in (0, 1, 5, 10, 20, 40):
        r = rows[s]
        print(f"  step {s:2d}: log pi(c) {r['c']:+.3f}  log pi(r) {r['r']:+.3f}  log pi(u) {r['u']:+.3f}  margin {r['margin']:+.3f}")
    assert rows[-1]["c"] < rows[0]["c"] and rows[-1]["r"] < rows[0]["r"] and rows[-1]["margin"] > 0
    OUT["displacement"] = dict(phi=phi.tolist(), beta=beta, lr=lr, rows=rows)


# ------------------------------------------------------------------------------------------------ E
def part_e():
    print("== E. Section 8.3: what the reference model costs, by accounting (bytes per parameter)")
    cases = {
        "bf16 weights, bf16 AdamW (the companion trainer)": (2 + 2 + 4, 2),
        "mixed precision: bf16 weights, fp32 master + AdamW": (2 + 2 + 4 + 8, 2),
        "inference only (no optimizer, no gradients)": (2, 2),
    }
    acc = {}
    for name, (pol, ref) in cases.items():
        share = ref / (pol + ref)
        acc[name] = dict(policy_bytes=pol, ref_bytes=ref, saving=share)
        print(f"  {name}: policy {pol} B/param + reference {ref} B/param -> caching saves {100 * share:.0f}% of parameter memory")
    print("  (activations come on top; the box measurement in data/ch08-box-results.json includes them)")
    OUT["memory_accounting"] = acc


if __name__ == "__main__":
    t0 = time.time()
    print("# ch08_toy.py, numpy", np.__version__, time.strftime("%Y-%m-%d"))
    part_a(); part_b(); part_c(); part_d(); part_e()
    (HERE / "data" / "ch08-toy.json").write_text(json.dumps(OUT))
    print(f"# done in {time.time() - t0:.1f} s; wrote data/ch08-toy.json")
