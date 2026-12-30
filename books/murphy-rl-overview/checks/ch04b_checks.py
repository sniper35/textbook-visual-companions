"""Every number on the Chapter 4b page of the Murphy RL companion (Sections 4.4 and 4.5).

    .venv/bin/python books/murphy-rl-overview/checks/ch04b_checks.py > books/murphy-rl-overview/data/ch04b-checks-2026-12-22.txt

Writes assets/ch04b-data.js (window.CH04B) for the scenes and widgets. Seeded and deterministic; about a minute on a laptop.
Every comparison of random runs is made on two batches of seeds, printed one after the other.
"""
import json
import sys
from pathlib import Path

import numpy as np

BOOK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BOOK / 'code')]
import ch04b_examples as ex  # noqa: E402

DATA = {}
G9 = 0.9
TR = lambda A: np.swapaxes(A, -1, -2)


def section(title):
    print(f'\n== {title}')


def r(x, k=4):
    return np.round(np.asarray(x, float), k).tolist()


def se(x):
    x = np.asarray(x, float)
    return x.std(0, ddof=1) / np.sqrt(len(x))


# ---------------------------------------------------------------- 4.4.1, 4.4.2: what a target keeps
TARGETS = ['RP', 'PP', 'VP', 'OP', 'ZP', 'ZP+RP', 'OP+RP']


def corridor():
    section('4.4.2 the corridor: signs right with chance 0.8 and 0.6, walking away pays 0.5')
    steps = ex.corridor()
    for t, info in enumerate(steps):
        for (s, c), x in info.items():
            if c == 0:
                print(f'  t={t} signs {s:2s}  P(left) = {x["b"]:.4f}  mean rewards {r(x["r"])}')
    pLL = 0.8 * 0.6 + 0.2 * 0.4
    print(f'  P(the signs agree) = {pLL:.2f}; best value 0.56 * {2 * 0.48 / 0.56 - 1:.4f} + 0.44 * 0.5 = {0.56 * (2 * 0.48 / 0.56 - 1) + 0.22:.4f}')
    def updatable(codes):                                               # (4.29) tested directly: is U(z, o') a function?
        for t in (0, 1):
            seen = {}
            for h, x in steps[t].items():
                for o, (_, h2) in x['nxt'].items():
                    if seen.setdefault((codes[t][h], o), codes[t + 1][h2]) != codes[t + 1][h2]:
                        return False
        return True
    out = {}
    for rec in (False, True):
        for k in TARGETS:
            codes = ex.coarsest(steps, k, rec)
            n, v = [len(set(c.values())) for c in codes], ex.carried_value(steps, codes)
            out.setdefault(k, {})['rec' if rec else 'alone'] = dict(codes=[[codes[t][h] for h in steps[t]] for t in range(3)], n=n, v=r(v))
            print(f'  {k:6s}{"with (4.29)" if rec else "alone":12s} classes {n}  can be updated from itself: {updatable(codes)}  value of carrying it: {v:.4f}')
            assert updatable(codes) or not rec
    for k in ('RP', 'VP', 'PP', 'OP+RP'):
        assert np.isclose(out[k]['alone']['v'], 0.5) and np.isclose(out[k]['rec']['v'], 0.62)
    for k in ('OP', 'ZP'):
        assert np.isclose(out[k]['rec']['v'], 0.5)
    assert np.isclose(out['ZP+RP']['alone']['v'], 0.62)
    # is 0.50 forced by VP? every code of the four pairs of signs at time 1 that satisfies VP
    junction = {w: np.array(steps[2][w, 0]['r']) for w in ('LL', 'LR', 'RL', 'RR')}
    pw = dict(LL=0.28, LR=0.22, RL=0.22, RR=0.28)
    for part in (('LL RR', 'LR RL'), ('LL RR', 'LR', 'RL'), ('LL', 'RR', 'LR RL'), ('LL', 'RR', 'LR', 'RL')):
        v = sum(max(sum(pw[w] * junction[w] for w in g.split())) for g in part)
        print(f'  a code that satisfies VP at time 1: {" | ".join(part):18s} earns {v:.4f}')
    low = ex.corridor(leave=0.4)
    q = {s: low[2][s, 0]['r'] for s in ('LR', 'RL')}
    print(f'  if walking away paid 0.4: LR {r(q["LR"])}, RL {r(q["RL"])}: the best action differs, and PP has merged the two')
    print(f'  best value then: {0.56 * 5 / 7 + 0.44 * 5 / 11:.4f}')
    DATA['corridor'] = out
    # reference values for the interactive figure, at settings that include the ends of the sliders
    ref = []
    for acc in ((0.8, 0.6), (0.5, 0.5), (0.95, 0.7), (0.7, 0.7), (0.95, 0.95), (0.6, 0.9)):
        for leave in (0.0, 0.5, 1.0):
            st = ex.corridor(acc, leave)
            row = {}
            for k in TARGETS:
                row[k] = []
                for rec in (False, True):
                    cs = ex.coarsest(st, k, rec)
                    row[k].append([[len(set(c.values())) for c in cs], r(ex.carried_value(st, cs, acc))])
            ref.append([acc, leave, row])
    DATA['corridorRef'] = ref


def dreamer():
    section('4.4.1.3 the loss (4.21) for one step: prior 0.8 left, the second sign says left')
    prior, like = np.array([0.8, 0.2]), np.array([0.6, 0.4])
    exact = prior * like / (prior @ like)
    kl = lambda p, q: sum(a * np.log(a / b) for a, b in zip(p, q) if a > 0)
    rows = []
    for name, q in (('ignores the sign', prior), ('exact posterior', exact), ('jumps to certainty', np.array([1.0, 0.0]))):
        a, b = -(q @ np.log(like)), kl(q, prior)
        rows.append([name, r(q[0]), r(a), r(b), r(a + b)])
        print(f'  {name:20s} E(left) = {q[0]:.4f}  L_o = {a:.4f}  L_z = {b:.4f}  sum {a + b:.4f}')
    print(f'  -ln P(sign) = -ln {prior @ like:.2f} = {-np.log(prior @ like):.4f}')
    grid = np.linspace(0, 1, 100001)[1:-1]
    tot = -(grid * np.log(0.6) + (1 - grid) * np.log(0.4)) + grid * np.log(grid / 0.8) + (1 - grid) * np.log((1 - grid) / 0.2)
    print(f'  minimum of the sum over all encoders: {tot.min():.4f} at E(left) = {grid[tot.argmin()]:.4f}')
    assert abs(tot.min() + np.log(0.56)) < 1e-8 and abs(grid[tot.argmin()] - exact[0]) < 1e-4
    DATA['dreamer'] = rows


# ---------------------------------------------------------------- 4.4.2.6 to 4.4.2.8: collapse
def train(P, arm, seeds, steps=10000, lr=0.2, ratio=None, rho=0.01, Y=None, scale=0.5, k=2, marks=()):
    """Expected-gradient training of a linear encoder Phi [S, n, k] and predictor M. ratio None: M is solved exactly at every step.
    arm: 'online' (gradient through the target), 'stop' (stop-gradient), 'ema' (slow copy as the target). Y: extra regression target."""
    n, S = len(P), len(seeds)
    Phi = np.stack([scale * np.random.default_rng([7, s]).normal(size=(n, k)) for s in seeds])
    g2 = [np.random.default_rng([8, s]) for s in seeds]
    M = np.stack([scale * g.normal(size=(k, k)) for g in g2])
    W = np.stack([scale * g.normal(size=(k, Y.shape[1])) for g in g2]) if Y is not None else None
    Bar, Phi0, keep = Phi.copy(), Phi.copy(), []
    for t in range(steps + 1):
        if t in marks:
            keep.append(Phi.copy())
        if t == steps:
            break
        Tg = Bar if arm == 'ema' else Phi
        if ratio is None:
            M = np.linalg.pinv(TR(Phi) @ Phi, rcond=1e-12) @ (TR(Phi) @ P @ Tg)
        E = Phi @ M - P @ Tg
        G = E @ TR(M) / n                                              # through the prediction only
        if arm == 'online':
            G = G + (Phi - TR(P) @ Phi @ M) / n                        # and through the target; P is doubly stochastic
        if ratio is not None:
            M = M - lr * ratio * TR(Phi) @ E / n
        if Y is not None:
            D = Phi @ W - Y
            G, W = G + D @ TR(W) / n, W - lr * TR(Phi) @ D / n
        Phi = Phi - lr * G
        if arm == 'ema':
            Bar = (1 - rho) * Bar + rho * Phi
    return Phi0, Phi, keep


def grade(Phi0, Phi, V):
    """spread of the rooms (relative to the start), both singular values, and R^2 of the best linear reading of V."""
    cen = lambda F: np.linalg.norm(F - F.mean(1, keepdims=True), axis=(1, 2))
    r2 = []
    for F in Phi:
        w = np.linalg.lstsq(F, V, rcond=1e-6)[0]
        r2.append(1 - ((F @ w - V) ** 2).sum() / ((V - V.mean()) ** 2).sum())
    return cen(Phi) / cen(Phi0), np.linalg.svd(Phi, compute_uv=0), np.array(r2)


def collapse():
    section('4.4.2.7 self-prediction in six rooms, linear encoder with two numbers per room')
    P = ex.rooms()
    lam, U = np.linalg.eigh(P)
    lam, U = lam[::-1], U[:, ::-1]
    print('  eigenvalues of P:', r(lam, 3))
    rew = np.eye(6)[5]
    V = np.linalg.solve(np.eye(6) - G9 * P, P @ rew)
    top = U[:, :2]
    best = 1 - ((top @ (top.T @ V) - V) ** 2).sum() / ((V - V.mean()) ** 2).sum()
    print(f'  value of a reward in the last room {r(V, 3)}; R^2 of the constant plus the slowest mode {best:.4f}')
    B1, B2 = range(100), range(100, 200)
    res = {}
    for name, arm, kw in (('online', 'online', {}), ('stop', 'stop', {}), ('ema', 'ema', {}),
                          ('online+rec', 'online', dict(Y=np.eye(6))), ('online+rew', 'online', dict(Y=rew[:, None])), ('stop+rew', 'stop', dict(Y=rew[:, None]))):
        res[name] = []
        for seeds in (B1, B2):
            p0, p1, _ = train(P, arm, seeds, **kw)
            sp, sv, r2 = grade(p0, p1, V)
            res[name].append(dict(spread=r(np.median(sp)), lo=r(sp.min()), hi=r(sp.max()), sv2=r(np.median(sv[:, 1] / sv[:, 0])), r2=r(np.median(r2)), r2lo=r(np.quantile(r2, 0.1)), r2hi=r(np.quantile(r2, 0.9)), dead=int((sp < 0.01).sum())))
            c = res[name][-1]
            if arm == 'stop' and not kw:
                off = np.linalg.norm(p1 - top @ (top.T @ p1), axis=(1, 2)) / np.linalg.norm(p1, axis=(1, 2))
                print(f'  stop, seeds {seeds.start}-{seeds.stop - 1}: part of Phi outside the constant and the slowest mode: median {np.median(off):.4f}, largest {off.max():.4f}, above 0.01 in {(off > 0.01).sum()} of 100')
                for i in np.where(off > 0.01)[0]:
                    print(f'    seed {seeds[i]}: share of Phi along each eigenvector of P {r(np.linalg.norm(U.T @ p1[i], axis=1) / np.linalg.norm(p1[i]), 2)}')
            print(f'  {name:11s} seeds {seeds.start:3d}-{seeds.stop - 1}: spread / start median {c["spread"]:.4f} [{c["lo"]:.4f}, {c["hi"]:.4f}]; second over first singular value {c["sv2"]:.4f}; R^2 of V median {c["r2"]:.3f} (10-90%: {c["r2lo"]:.3f} to {c["r2hi"]:.3f}); collapsed {c["dead"]} of 100')
    for b in (0, 1):
        assert res['online'][b]['dead'] == 100 and res['stop'][b]['dead'] == 0 and res['ema'][b]['dead'] == 0
        assert abs(res['stop'][b]['r2'] - best) < 1e-3
    # the reward and reconstruction arms again with twice the steps: is the state reached a resting state?
    for name, kw in (('online+rec', dict(Y=np.eye(6))), ('online+rew', dict(Y=rew[:, None]))):
        p0, p1, _ = train(P, 'online', B1, steps=30000, **kw)
        sp, sv, r2 = grade(p0, p1, V)
        print(f'  {name}, 30,000 steps instead of 10,000: spread {np.median(sp):.4f}, second over first {np.median(sv[:, 1] / sv[:, 0]):.4f}, R^2 median {np.median(r2):.3f}')
    # conservation
    for lr in (0.2, 0.02):
        p0, p1, _ = train(P, 'stop', range(20), steps=int(400 / lr), lr=lr)
        drift = np.linalg.norm(TR(p1) @ p1 - TR(p0) @ p0, axis=(1, 2)) / np.linalg.norm(TR(p0) @ p0, axis=(1, 2))
        print(f'  stop-gradient, exact predictor, step size {lr}: relative change of Phi^T Phi, largest of 20 seeds {drift.max():.5f}')
    rng = np.random.default_rng(3)
    worst = 0
    for _ in range(200):                                               # any P, any state weights: the gradient is orthogonal to Phi
        n, k = 7, 3
        Q, d, F = rng.dirichlet(np.ones(n), n), rng.dirichlet(np.ones(n)), rng.normal(size=(n, k))
        M = np.linalg.solve(F.T @ (d[:, None] * F), F.T @ (d[:, None] * (Q @ F)))
        worst = max(worst, np.abs(F.T @ (d[:, None] * (F @ M - Q @ F)) @ M.T).max())
    print(f'  Phi^T times the gradient for 200 random P, state weights and encoders (exact predictor): largest entry {worst:.1e}')
    assert worst < 1e-10
    # the frames of the scene: seed 0
    marks = [0, 10, 60, 400, 10000]
    fr = {a: [r(k[0], 4) for k in train(P, a, [0], marks=marks)[2]] for a in ('online', 'stop')}
    for a in fr:
        F = [np.array(f) for f in fr[a]]
        print(f'  scene, seed 0, {a}: size {[round(float(np.linalg.norm(f)), 3) for f in F]} spread {[round(float(np.linalg.norm(f - f.mean(0))), 3) for f in F]} at steps {marks}')
    end = np.array(fr['stop'][-1])
    proj = end - top @ (top.T @ end)
    print(f'  scene, stop-gradient: part of Phi outside the constant and the slowest mode {np.linalg.norm(proj):.4f} of {np.linalg.norm(end):.4f}')
    # how fast must the predictor be?
    ratios, sweep = [0.03, 0.1, 0.3, 1, 3, 10], {}
    for arm in ('stop', 'ema'):
        sweep[arm] = []
        for q in ratios:
            row = []
            for seeds in (B1, B2):
                p0, p1, _ = train(P, arm, seeds, ratio=q, lr=0.2, steps=10000)
                row.append(int((grade(p0, p1, V)[0] < 0.01).sum()))
            sweep[arm].append(row)
            print(f'  {arm}, predictor step {q:5} times the encoder step: collapsed {row[0]} and {row[1]} of 100')
    p0, p1, _ = train(P, 'ema', B1, ratio=0.03, lr=0.2, steps=30000)
    longer = int((grade(p0, p1, V)[0] < 0.01).sum())
    print(f'  ema, predictor step 0.03 times the encoder step, 30,000 steps instead of 10,000: collapsed {longer} of 100')
    # one latent number, the geometry of a single step
    f = np.array([3.0, 0, 2, -1, 1, 1])
    Pf = P @ f
    m = f @ Pf / (f @ f)
    e = Pf - m * f
    print(f'  one number per room, phi = {f.tolist()}: P phi = {r(Pf)}, best predictor m = {m:.4f}, |phi| = {np.linalg.norm(f):.3f}, |error| = {np.linalg.norm(e):.3f}, phi . error = {f @ e:.1e}')
    loss = lambda u: sum(P[i, j] * (m * u[i] - u[j]) ** 2 for i in range(6) for j in range(6)) / 2
    g = np.array([(loss(f + 1e-5 * d) - loss(f - 1e-5 * d)) / 2e-5 for d in np.eye(6)])
    print(f'  minus the full gradient = 2 m e - (1 - m^2) phi: largest difference {np.abs(-g - (2 * m * e - (1 - m * m) * f)).max():.1e}; inward part (1 - m^2) = {1 - m * m:.4f}')
    assert np.abs(-g - (2 * m * e - (1 - m * m) * f)).max() < 1e-7
    DATA['why'] = dict(f=r(f), Pf=r(Pf), m=r(m), n=r(np.linalg.norm(f)), e=r(np.linalg.norm(e)))
    DATA['collapse'] = dict(emaLonger=longer, P=r(P), lam=r(lam, 3), u2=r(U[:, 1] * np.sign(U[0, 1])), res=res, frames=fr, marks=marks, best=r(best), ratios=ratios, sweep=sweep, V=r(V, 3))


# ---------------------------------------------------------------- 4.4.2.1, 4.4.3: the wrong objective
def mismatch():
    section('4.4.2.1 a model that may look at one bit: lamp (persists 0.98) or door (persists 0.8)')
    H = lambda p: -(p * np.log(p) + (1 - p) * np.log(1 - p))
    out = {}
    for look, pc, pd in (('lamp', 0.98, 0.5), ('door', 0.5, 0.8)):
        # cross-entropy of the best model of this form, enumerated over (lamp', door') given (lamp, door) = (0, 0)
        nll = -sum((0.98 if c == 0 else 0.02) * (0.8 if d == 0 else 0.2) * np.log((pc if c == 0 else 1 - pc) * (pd if d == 0 else 1 - pd)) for c in (0, 1) for d in (0, 1))
        say = pd                                                       # predicted chance that the door seen now is the right guess
        verr = np.mean([(say - 0.8) ** 2, ((1 - say) - 0.2) ** 2, 0])
        act = 'guess' if say > 0.6 else 'pass'
        earn = 0.8 if act == 'guess' else 0.6
        out[look] = dict(nll=r(nll), say=say, verr=r(verr), act=act, earn=earn)
        print(f'  looks at the {look}: loss {nll:.4f} nats, predicts a right guess with chance {say}, mean squared value error over the three actions {verr:.4f}, so it will {act}, and earns {earn}')
    print(f'  by hand: H(0.98) + ln 2 = {H(0.98) + np.log(2):.4f}, ln 2 + H(0.8) = {np.log(2) + H(0.8):.4f}, both bits {H(0.98) + H(0.8):.4f}')
    # a game about the lamp instead
    print(f'  if the guess is about the lamp: the lamp model earns 0.98, the door model says 0.5 and passes for 0.6; value errors 0 and {np.mean([0.48 ** 2, 0.48 ** 2, 0]):.4f}')
    DATA['mismatch'] = out


# ---------------------------------------------------------------- 4.4.4.1: compounding errors
def line(p, n):
    P = np.zeros((n, n))
    for i in range(n):
        P[i, min(i + 1, n - 1)] += p
        P[i, i] += 1 - p
    return P


def compounding():
    section('4.4.4.1 a walk on a line: the world advances with chance 0.8, the model believes 0.9')
    A, B = line(0.8, 40), line(0.9, 40)
    a = b = np.eye(40)[0]
    tv, frames = [0.0], {}
    for k in range(1, 26):
        a, b = a @ A, b @ B
        tv.append(np.abs(a - b).sum() / 2)
        if k in (1, 5, 10, 20):
            frames[k] = [r(a[:24]), r(b[:24])]
            print(f'  k = {k:2d}: distance {tv[-1]:.4f}, bound k * 0.1 = {min(1, k * 0.1):.1f}; mean cell {a @ np.arange(40):.1f} against {b @ np.arange(40):.1f}')
    assert all(tv[k] <= 0.1 * k + 1e-12 for k in range(26))
    rng, worst = np.random.default_rng(0), 0
    for _ in range(300):
        n = 6
        P, Q = rng.dirichlet(np.ones(n) * 0.5, n), rng.dirichlet(np.ones(n) * 0.5, n)
        Q = 0.8 * P + 0.2 * Q
        eps = np.abs(P - Q).sum(1).max() / 2
        x = y = np.eye(n)[0]
        for k in range(1, 15):
            x, y = x @ P, y @ Q
            worst = max(worst, np.abs(x - y).sum() / 2 / (k * eps))
    print(f'  300 random chains, k up to 14: largest ratio of distance to k * eps {worst:.3f}')
    assert worst <= 1 + 1e-9
    print('  a case near the bound: the model slips off for good with chance 0.02 a step:', {k: round(1 - 0.98 ** k, 3) for k in (1, 5, 10)}, 'bound', {k: round(0.02 * k, 2) for k in (1, 5, 10)})
    # the value of a k-step rollout that ends in a noisy critic
    n = 12
    P, rew = line(0.6, n), np.eye(n)[-1]
    V = np.linalg.solve(np.eye(n) - G9 * P, P @ rew)
    ref = []
    for ph, d in ((0.8, 1.0), (0.7, 1.0), (0.65, 1.0), (0.9, 1.0), (0.8, 0.3), (0.6, 1.0), (0.8, 0.0)):
        H = line(ph, n)
        est, Pk, m, c = V.copy(), np.eye(n), [], []
        for k in range(31):
            m.append(((est - V) ** 2).mean())
            c.append(d ** 2 * G9 ** (2 * k) * (Pk ** 2).sum(1).mean())
            est, Pk = H @ (rew + G9 * est), Pk @ H
        m, c = np.array(m), np.array(c)
        tot = np.sqrt(m + c)
        ref.append([ph, d, int(tot.argmin()), r(tot[[0, 1, 5, 30]]), r(tot.min())])
        print(f'  model {ph}, critic noise {d}: root mean square error at k = 0, 1, 5, 30: {r(tot[[0, 1, 5, 30]], 3)}; best k = {tot.argmin()} with {tot.min():.3f}; model part at 1, 5, 30: {r(np.sqrt(m)[[1, 5, 30]], 3)}')
    draws = np.random.default_rng(1).normal(size=(20000, n))            # the critic part against sampled noise
    H, est = line(0.8, n), V + draws
    for _ in range(3):
        est = (rew + G9 * est) @ H.T
    print(f'  the k = 3 entry for model 0.8, noise 1 by 20,000 sampled critics: {np.sqrt(((est - V) ** 2).mean()):.4f}')
    DATA['compound'] = dict(tv=r(tv), frames=frames, ref=ref, V=r(V))


# ---------------------------------------------------------------- 4.4.5: exploration
LINE, TVS, START = 10, 4, 2


def noisy_world():
    N = LINE + TVS
    T = np.zeros((N, 2, N))
    for c in range(LINE):
        for a, d in ((0, -1), (1, 1)):
            T[c, a, c] += 0.1
            if c == 0 and a == 0:
                T[c, a, LINE:] += 0.9 / TVS
            else:
                T[c, a, min(c + d, LINE - 1)] += 0.9
    T[LINE:, 0, LINE:] = 1 / TVS
    T[LINE:, 1, 0] = 1
    return T


def explore(rule, S, seed, marks, K=5):
    """An agent that plans in its learned model for a bonus. Returns model error at the marks and the share of time at the screen."""
    T = noisy_world()
    N, cdf = len(T), T.cumsum(-1)
    rng, ii = np.random.default_rng([seed, 5]), np.arange(S)
    s, V, screen, out = np.full(S, START), np.zeros((S, N)), np.zeros(S), []
    cnt = rng.dirichlet(np.full(N, 0.3), size=(K, S, N, 2))              # each member starts from its own prior
    for t in range(1, max(marks) + 1):
        if rule == 'random':
            a = rng.integers(0, 2, S)
        else:
            sur, dis = ex.bonuses(cnt)
            b, m = (dis if rule == 'disagree' else sur), (cnt / cnt.sum(-1, keepdims=True)).mean(0)
            for _ in range(25):
                Q = b + 0.95 * np.einsum('sxay,sy->sxa', m, V)
                V = Q.max(-1)
            a = np.argmax(Q[ii, s] + 1e-9 * rng.random((S, 2)), 1)
        s2 = (rng.random(S)[:, None] > cdf[s, a]).sum(1).clip(0, N - 1)
        w = rng.poisson(1, (K, S))                                      # online bootstrap: a member sees a transition 0, 1, 2 ... times
        cnt[:, ii, s, a, s2] += w
        s = s2
        screen += s >= LINE
        if t in marks:
            p = (cnt / cnt.sum(-1, keepdims=True)).mean(0)
            out.append(0.5 * np.abs(p - T).sum(-1).mean((1, 2)))
    return np.array(out), screen / max(marks)


def bonus_curves():
    section('4.4.5 the two bonuses against the number of visits, mean over 2,000 ensembles of five')
    T, rng, ns = noisy_world(), np.random.default_rng(11), [0, 1, 2, 4, 8, 16, 32, 64, 128]
    N, S, out = len(T), 2000, {}
    for name, (s, a) in (('screen', (LINE, 0)), ('corridor', (5, 1))):
        cnt, rows, prev = rng.dirichlet(np.full(N, 0.3), size=(5, S, 1)), [], 0
        for n in ns:
            for _ in range(n - prev):
                z = rng.choice(N, S, p=T[s, a])
                cnt[:, np.arange(S), 0, z] += rng.poisson(1, (5, S))
            prev = n
            sur, dis = ex.bonuses(cnt)
            rows.append([n, r(sur.mean(), 3), r(dis.mean(), 3)])
        out[name] = rows
        print(f'  {name}: [visits, surprise, disagreement] {rows}')
    print(f'  entropy of the truth: screen {np.log(4):.3f}, corridor {-(0.9 * np.log(0.9) + 0.1 * np.log(0.1)):.3f}')
    DATA['bonus'] = out


def exploration():
    bonus_curves()
    section('4.4.5 a corridor of ten cells with a screen that shows random pictures beyond the left end')
    marks, out = [25, 50, 100, 200, 400, 800], {}
    for rule in ('random', 'surprise', 'disagree'):
        out[rule] = []
        for seed in (1, 2):
            e, tv = explore(rule, 100, seed, marks)
            out[rule].append(dict(err=r(e.mean(1)), se=r(se(e.T)), tv=r(tv.mean(), 3)))
            print(f'  {rule:9s} batch {seed}: model error {r(e.mean(1), 3)} (se {r(se(e.T), 3)}) at steps {marks}; time at the screen {tv.mean():.3f}')
    for b in (0, 1):
        e = {k: v[b]['err'] for k, v in out.items()}
        assert e['disagree'][-1] < e['random'][-1] < e['surprise'][-1]
    pool = {k: dict(err=r(np.mean([x['err'] for x in v], 0)), se=r(np.sqrt(np.sum(np.array([x['se'] for x in v]) ** 2, 0)) / 2), tv=r(np.mean([x['tv'] for x in v]), 3)) for k, v in out.items()}
    for k, v in pool.items():
        print(f'  both batches, {k:9s}: {r(v["err"], 3)} (se {r(v["se"], 3)}), time at the screen {v["tv"]}')
    DATA['explore'] = dict(marks=marks, pool=pool, batches=out)


# ---------------------------------------------------------------- 4.5: predictive representations
def small_sr():
    section('4.5.2 three states by hand, gamma = 0.5')
    T = np.array([[0, 1, 0], [0.5, 0, 0.5], [0, 0, 1]])
    M = ex.successor(T, 0.5)
    print('  M * 7 =', r(M * 7, 6), ' row sums', r(M.sum(1)))
    acc = np.zeros((3, 3))
    parts = []
    for t in range(4):
        acc += 0.5 ** t * np.linalg.matrix_power(T, t + 1)
        parts.append(r(acc[0], 4))
        print(f'  first {t + 1} terms of the series, row s0: {parts[-1]}')
    print('  (I - g T)^-1 * 7 =', r(np.linalg.inv(np.eye(3) - 0.5 * T) * 7, 6))
    print('  V for reward 1 in s2:', r(M @ [0, 0, 1]), ' for reward 3 in s1, -1 in s0:', r(M @ [-1, 3, 0]))
    DATA['small'] = dict(parts=parts, M=r(M))


def figure_410():
    section('4.5.2 Figure 4.10 of the survey: the 22-cell maze, goal absorbing, reward -0.1 and 1 at the goal')
    mz = ex.Maze()
    n, goal, ag = mz.n, mz.ix[0, 4], mz.ix[3, 0]
    R = np.where(np.arange(n) == goal, 1.0, -0.1)
    U = np.full((n, 4), 0.25)
    b = [1.14, .62, .28, .14, .08, 2.28, .98, .46, .15, .06, 6.02, .16, 6.95, 5.97, 2.19, .87, .45, 6.76, 4.21, 2.01, 1.06, .53]
    print(f'  numbers printed in panel (b): {len(b)}, their sum {sum(b):.2f}; a row of M sums to at most 1 / (1 - gamma) = 10 for gamma = 0.9')
    print(f'  value of the agent cell from the printed row, equation (4.54): {np.dot(b, R):.2f}; printed in panel (e): -1.92')
    for g in (0.9, 0.99):
        P = mz.P(U)
        P[goal] = 0
        M = ex.successor(P, g)
        print(f'  exact, random policy, gamma {g}: row sum {M[ag].sum():.2f}, M(s13, s14) = {M[ag, mz.ix[3, 1]]:.2f}, M(s13, s12) = {M[ag, mz.ix[2, 4]]:.2f}, V(s13) = {(M @ R)[ag]:.2f}')
    path = [(3, 1), (3, 2), (3, 3), (3, 4), (2, 4), (1, 4), (0, 4)]
    print('  optimal path:', [round(0.9 ** k, 2) for k in range(7)], ' value', round(sum(0.9 ** k * R[mz.ix[c]] for k, c in enumerate(path)), 3), '(panel c and the path in panel f agree with gamma = 0.9)')
    V = np.zeros(n)
    for _ in range(300):
        V = np.where(np.arange(n) == goal, 0, (R[mz.nxt] + 0.9 * V[mz.nxt]).max(1))
    f = dict(zip([(3, 0)] + path, [0.06, 0.18, 0.31, 0.46, 0.62, 0.80, 1.00, 0.00]))
    off = [c for c in mz.free if c not in f]
    print(f'  panel (f): largest difference on the path {max(abs(V[mz.ix[c]] - v) for c, v in f.items()):.3f}; printed 0.00 in the {len(off)} other cells, where the best values run from {min(V[mz.ix[c]] for c in off):.2f} to {max(V[mz.ix[c]] for c in off):.2f} (s4: {V[mz.ix[0, 3]]:.2f}, s9: {V[mz.ix[1, 3]]:.2f}, s1: {V[mz.ix[0, 0]]:.2f})')


def maze():
    section('4.5.1, 4.5.2 the maze without an end: reward 1 for every arrival in the goal cell, gamma = 0.9')
    mz = ex.Maze()
    n, ix = mz.n, mz.ix
    U, ag = np.full((n, 4), 0.25), ix[3, 0]
    P = mz.P(U)
    assert np.allclose(P, P.T)
    M = ex.successor(P, G9)
    A, B = np.eye(n)[ix[0, 4]], np.eye(n)[ix[4, 4]]
    col = np.array([float(c == 4) for _, c in mz.free])
    print(f'  general value functions from the agent cell (3,0): right column, gamma 0.5: {(ex.successor(P, .5) @ col)[ag] * .5:.3f}, 0.9: {(M @ col)[ag] * .1:.3f}, 0.99: {(ex.successor(P, .99) @ col)[ag] * .01:.3f} (times 1 - gamma); long run {col.mean():.3f}')
    gvf = {str(g): r((1 - g) * ex.successor(P, g) @ col) for g in (0.5, 0.9, 0.99)}
    print(f'  row of the agent cell sums to {M[ag].sum():.3f}; largest entry {M[ag].max():.3f}')
    piA = mz.greedy(A, mz.optimal(A, G9), G9)
    MA = ex.successor(mz.P(piA), G9)
    out = dict(free=mz.free, gvf=gvf, col=r(col), rowU=r(M[ag]), rowA=r(MA[ag]), piA=r(piA, 3))
    out['VA'], out['VB'] = r(M @ A), r(M @ B)
    for nm, r0 in (('A', A), ('B', B)):
        direct = np.linalg.solve(np.eye(n) - G9 * P, P @ r0)
        print(f'  goal {nm}, random policy: M r against a fresh solve, largest difference {np.abs(M @ r0 - direct).max():.1e}; V at the agent {(M @ r0)[ag]:.3f}')
    best = mz.optimal(B, G9)
    for nm, Mx in (('random', M), ('piA', MA)):
        V = Mx @ B
        p2 = mz.greedy(B, V, G9)
        V2 = ex.successor(mz.P(p2), G9) @ B
        p3 = mz.greedy(B, V2, G9)
        V3 = ex.successor(mz.P(p3), G9) @ B
        blind = int((np.abs((B[mz.nxt] + G9 * V[mz.nxt])).max(1) < 1e-12).sum())
        print(f'  new goal (4,4), old policy {nm}: mean value over the 22 cells: keep it {V.mean():.3f}, greedy on its SR {V2.mean():.3f}, greedy again after re-evaluating {V3.mean():.3f}, best {best.mean():.3f}; cells where every action looks worth 0: {blind}')
        out[f'keep_{nm}'], out[f'once_{nm}'], out[f'pi_{nm}'] = r(V), r(V2), r(p2, 3)
    out['bestB'] = r(best)
    means = []
    for g0 in mz.free:                                                  # is greedy on the random walk's SR always optimal here?
        e = np.eye(n)[ix[g0]]
        means.append(np.abs(ex.successor(mz.P(mz.greedy(e, M @ e, G9)), G9) @ e - mz.optimal(e, G9)).max())
    print(f'  greedy on the random walk, each of the 22 cells as the goal: largest loss of value {max(means):.1e}')
    two = np.eye(n)[ix[0, 0]] * 1.0 + np.eye(n)[ix[4, 4]] * 1.3
    Vt = ex.successor(mz.P(mz.greedy(two, M @ two, G9)), G9) @ two
    print(f'  with two rewards, 1 in (0,0) and 1.3 in (4,4): mean value {Vt.mean():.3f}, best {mz.optimal(two, G9).mean():.3f}, cells that lose {int((mz.optimal(two, G9) - Vt > 1e-6).sum())}')
    # a wall is built
    W = {frozenset(((3, 3), (3, 4))), frozenset(((4, 3), (4, 4)))}
    mw = ex.Maze(W)
    old, now = MA @ A, ex.successor(mw.P(piA), G9) @ A
    opt = mw.optimal(A, G9)
    print(f'  wall between columns 3 and 4 in the two bottom rows, goal (0,4), policy A: agent cell, old SR says {old[ag]:.2f}, true {now[ag]:.2f}, best possible {opt[ag]:.2f}')
    print(f'    cell (3,3): old SR {old[ix[3, 3]]:.2f}, true {now[ix[3, 3]]:.2f}, best {opt[ix[3, 3]]:.2f}; mean over cells {old.mean():.2f}, {now.mean():.2f}, {opt.mean():.2f}')
    out.update(wallOld=r(old), wallNow=r(now), wallOpt=r(opt))
    # the same numbers when every tie goes to one action: first, last, or 300 random choices per cell
    def one_action(pi, rule):
        g = np.random.default_rng(rule)
        m = pi > 0
        a = m.argmax(1) if rule == 0 else 3 - m[:, ::-1].argmax(1) if rule == 1 else np.argmax(m * (1 + g.random(m.shape)), 1)
        return np.eye(4)[a]
    seen = []
    for rule in range(302):
        p1 = one_action(piA, rule)
        M1 = ex.successor(mz.P(p1), G9)
        V = M1 @ B
        p2 = one_action(mz.greedy(B, V, G9), rule + 1000 if rule > 1 else rule)
        q1 = max(np.abs(ex.successor(mz.P(one_action(mz.greedy(np.eye(n)[g0], M @ np.eye(n)[g0], G9), rule)), G9) @ np.eye(n)[g0] - mz.optimal(np.eye(n)[g0], G9)).max() for g0 in range(n)) if rule < 22 else 0
        q2 = ex.successor(mz.P(one_action(mz.greedy(two, M @ two, G9), rule)), G9) @ two
        w1 = ex.successor(mw.P(p1), G9) @ A
        seen.append([V.mean(), (V < 1e-12).sum(), ((B[mz.nxt] + G9 * V[mz.nxt]).max(1) < 1e-12).sum(), (ex.successor(mz.P(p2), G9) @ B).mean(), q1,
                     (mz.optimal(two, G9) - q2 > 1e-6).sum(), w1.mean(), w1[ix[3, 3]], (M1 @ A).mean()])
    for nm, x in zip(('old policy on the new goal, mean value', '  cells worth 0', '  blind cells', '  greedy once, mean value', 'greedy on the random walk, largest loss over 22 goals', '  two rewards, cells that lose', 'after the wall, mean true value', '  true value of (3,3)', 'before the wall, mean value'), np.array(seen).T):
        print(f'  ties to one action, 302 rules: {nm}: {x.min():.3f} to {x.max():.3f}')
    # eigenvectors
    lam, E = np.linalg.eigh(P)
    v = E[:, -2] * np.sign(E[0, -2])
    mu = lam / (1 - G9 * lam)
    print(f'  random walk: P symmetric; eigenvalues {r(lam[::-1][:3], 3)}; of M {r(np.linalg.eigvalsh(M)[::-1][:3], 3)} = lam / (1 - g lam) {r(np.sort(mu)[::-1][:3], 3)}; |M v - mu v| = {np.abs(M @ v - mu[-2] * v).max():.1e}')
    Adj = P * 4 * (1 - np.eye(n)) + np.diag(np.diag(P) * 4)              # neighbours, with a loop for every bump
    Dg = np.diag(Adj.sum(1) ** -0.5)
    L = Dg @ (np.diag(Adj.sum(1)) - Adj) @ Dg
    print(f'  Laplacian (4.90): |L v - (1 - lam) v| = {np.abs(L @ v - (1 - lam[-2]) * v).max():.1e}')
    out['slow'], out['lam2'], out['mu2'] = r(v), r(lam[-2], 3), r(mu[-2], 2)
    J = np.ones((n, n)) / n
    pinv = np.linalg.inv(np.eye(n) - P + J)                              # commute times of a symmetric walk
    com = n * (np.diag(pinv)[:, None] + np.diag(pinv)[None] - 2 * pinv)
    i, j = np.unravel_index(com.argmax(), com.shape)
    print(f'  mean number of steps there and back: largest {com.max():.1f} between {mz.free[i]} and {mz.free[j]}; between (0,2) and (4,2), the ends of v: {com[ix[0, 2], ix[4, 2]]:.1f}; number of zero cells of V_A for the new goal {int((np.abs(MA @ B) < 1e-12).sum())}')
    print('  entries of v:', {str(mz.free[q]): round(float(v[q]), 3) for q in np.argsort(-np.abs(v))[:4]})
    # a shortcut (a two-way portal in place of one bump into a wall) between every pair of cells next to a wall
    def hitting(Q):
        Z = np.linalg.inv(np.eye(n) - Q + J)
        return n * (n * np.trace(Z) - Z.sum()) / (n * (n - 1))
    border, ranks = [i for i in range(n) if P[i, i] > 0], []
    for a in range(len(border)):
        for b in border[a + 1:]:
            Q = P.copy()
            i = border[a]
            Q[[i, b], [i, b]] -= 0.25; Q[[i, b], [b, i]] += 0.25
            ranks.append((hitting(Q), mz.free[i], mz.free[b], Q))
    ranks.sort(key=lambda x: x[0])
    H = np.array([[0 if a == b else com[a, b] / 2 for b in range(n)] for a in range(n)])
    assert np.isclose(hitting(P), H.sum() / (n * (n - 1)))
    print(f'  shortcuts between {len(ranks)} pairs of cells; mean steps from a cell to another: none {hitting(P):.1f}; best shortcut {ranks[0][1]} to {ranks[0][2]} {ranks[0][0]:.1f}; next {ranks[1][1]} to {ranks[1][2]} {ranks[1][0]:.1f}')
    assert {ranks[0][1], ranks[0][2]} == {(0, 2), (4, 2)}
    for nm, Q in (('no shortcut', P), ('best shortcut', ranks[0][3])):
        for seed in (0, 1):
            g3, cq = np.random.default_rng(seed), Q.cumsum(1)
            s, seen, T, t = np.full(4000, ag), np.zeros((4000, n), bool), np.zeros(4000), 0
            seen[:, ag] = True
            while (T == 0).any():
                t += 1
                s = np.minimum((g3.random(4000)[:, None] > cq[s]).sum(1), n - 1)
                seen[np.arange(4000), s] = True
                T[(T == 0) & seen.all(1)] = t
            print(f'  steps until a random walk from (3,0) has seen all cells, {nm}, 4,000 walks, seed {seed}: {T.mean():.1f} (se {T.std() / 4000 ** 0.5:.1f})')
    # successor measure: occupancy is not the chance of reaching
    far = ix[0, 4]
    Q = P.copy()
    # first arrival at move k counts with chance 0.9^(k-1), the chance that the walk has not been stopped before
    hit = np.linalg.solve(np.eye(n) - 0.9 * np.where(np.arange(n)[None] == far, 0, P), P[:, far])
    print(f'  a walk from (3,0) stopped with chance 0.1 after each move, corner (0,4): chance to stop there (successor measure) {(0.1 * M)[ag, far]:.4f}; chance to have passed it by then {hit[ag]:.4f}; without a stop it is reached for sure')
    mc = np.random.default_rng(0)
    cdf = P.cumsum(1)
    s, alive, been = np.full(400000, ag), np.ones(400000, bool), np.zeros(400000, bool)
    while alive.any():
        s = np.where(alive, np.minimum((mc.random(len(s))[:, None] > cdf[s]).sum(1), n - 1), s)
        been |= s == far
        alive &= mc.random(len(s)) < 0.9
    cnt = np.bincount(s, minlength=n) / len(s)
    print(f'  400,000 walks stopped with chance 0.1 after each move: share that end in the agent cell {cnt[ag]:.4f} against (1 - g) M = {(0.1 * M)[ag, ag]:.4f}; largest difference over cells {np.abs(cnt - 0.1 * M[ag]).max():.4f}; passed the corner {been.mean():.4f}')
    assert abs(been.mean() - hit[ag]) < 0.001
    DATA['maze'] = out


def revaluation():
    section('4.5.2 learning by walking: the goal moves at 20,000 moves, a wall appears at 40,000')
    mz, W = ex.Maze(), {frozenset(((3, 3), (3, 4))), frozenset(((4, 3), (4, 4)))}
    mw, n = ex.Maze(W), mz.n
    U = np.full((n, 4), 0.25)
    A, B = np.eye(n)[mz.ix[0, 4]], np.eye(n)[mz.ix[4, 4]]
    truth = [ex.successor(mz.P(U), G9) @ A, ex.successor(mz.P(U), G9) @ B, ex.successor(mw.P(U), G9) @ B]
    marks = sorted({100, 300, 1000, 3000, 10000, 20000, 20100, 20300, 21000, 22000, 25000, 30000, 40000, 40100, 40300, 41000, 42000, 45000, 50000, 60000})
    eta, names, out = 0.05, ['model', 'SR', 'TD'], []
    for batch in (1, 2):
        S = 40
        rng, ii = np.random.default_rng([batch, 9]), np.arange(S)
        s = np.full(S, mz.ix[3, 0])
        V, M, Rh, seen = np.zeros((S, n)), np.zeros((S, n, n)), np.zeros((S, n)), np.tile(np.arange(n)[None, :, None], (S, 1, 4))
        E = np.zeros((3, len(marks), S))
        for t in range(1, 60001):
            ph = 0 if t <= 20000 else 1 if t <= 40000 else 2
            env, rew = (mw if ph == 2 else mz), (A if ph == 0 else B)
            a = rng.integers(0, 4, S)
            s2 = env.nxt[s, a]
            V[ii, s] += eta * (rew[s2] + G9 * V[ii, s2] - V[ii, s])
            d = G9 * M[ii, s2] - M[ii, s]
            d[ii, s2] += 1
            M[ii, s] += eta * d
            Rh[ii, s2] = rew[s2]                                        # both SR and model remember the last reward seen in a cell
            seen[ii, s, a] = s2                                         # the model: where did this move lead last time?
            s = s2
            if t in marks:
                j = marks.index(t)
                for q in range(S):
                    Ph = np.zeros((n, n))
                    np.add.at(Ph, (np.repeat(np.arange(n), 4), seen[q].reshape(-1)), 0.25)
                    vm = np.linalg.solve(np.eye(n) - G9 * Ph, Ph @ Rh[q])
                    E[0, j, q], E[1, j, q], E[2, j, q] = [np.sqrt(((v - truth[ph]) ** 2).mean()) for v in (vm, M[q] @ Rh[q], V[q])]
        out.append(dict(err=r(E.mean(2)), se=r(E.std(2, ddof=1) / S ** 0.5)))
        for i, nm in enumerate(names):
            print(f'  batch {batch}, {nm:5s}', ' '.join(f'{m}:{e:.3f}' for m, e in zip(marks, E[i].mean(1))))
    print('  root mean square value of the three truths:', [round(float(np.sqrt((v ** 2).mean())), 3) for v in truth])
    for b in out:
        e, i = np.array(b['err']), [marks.index(m) for m in (20300, 40300)]
        assert e[1, i[0]] < e[2, i[0]] and e[0, i[1]] < e[1, i[1]]
    pool = r(np.mean([b['err'] for b in out], 0)), r(np.sqrt(np.sum(np.array([b['se'] for b in out]) ** 2, 0)) / 2)
    for i, nm in enumerate(names):
        print(f'  both batches, {nm:5s}', ' '.join(f'{m}:{e:.3f}({q:.3f})' for m, e, q in zip(marks, pool[0][i], pool[1][i])))
    DATA['reval'] = dict(v0=r(np.sqrt((truth[0] ** 2).mean())), marks=marks, err=pool[0], se=pool[1])


def tied(Q):
    return Q > Q.max(1, keepdims=True) - 1e-9


def tie_rules(env):
    """Libraries of old policies under 22 rules for ties between moves: first, last, 20 random choices per state.
    A policy with nothing left to gain stays where it is."""
    out = []
    for rule in range(22):
        g = np.random.default_rng(rule)
        pick = lambda m: np.where(m[:, 0], 0, m.argmax(1) if rule == 0 else 4 - m[:, ::-1].argmax(1) if rule == 1 else np.argmax(m * (1 + g.random(m.shape)), 1))
        out.append([(p, ex.successor_features(env.nxt, env.phi, p, G9, 60)) for p in (pick(tied(env.solve(w))) for w in ((1, 0), (0, 1)))])
    return out


def gpi_range(env, psis, w):
    """Lowest and highest start value of GPI over every way to choose among tied actions, in every state."""
    m, rew, out = tied(np.max([q @ w for q in psis], 0)), env.phi @ w, []
    for f, off in ((np.min, 99.0), (np.max, -99.0)):
        V = np.zeros(len(m))
        for _ in range(60):
            V = f(np.where(m, rew + G9 * V[env.nxt], off), axis=1)
        out.append(V[env.start])
    return out


def policy_improvement():
    section('4.5.3.1 generalized policy improvement on the 5 x 5 floor, two apples and two bottles of milk, gamma = 0.9')
    env = ex.Pantry()
    old = [ex.first_best(env.solve(w)) for w in ((1, 0), (0, 1))]
    psis = [ex.successor_features(env.nxt, env.phi, p, G9) for p in old]

    def route(pi):
        s, out, last = env.start, [env.start // 16], 1                  # the way up to the last item that is picked up
        for _ in range(24):
            s2 = env.nxt[s, pi[s]]
            out.append(int(s2 // 16))
            last = len(out) if s2 % 16 != s % 16 else last
            s = s2
        return out[:last]
    print('  successor features of the start, by policy:', r([env.phi[env.start, p[env.start]] + G9 * q[env.nxt[env.start, p[env.start]], p[env.nxt[env.start, p[env.start]]]] for p, q in zip(old, psis)], 3))
    libs, wide = tie_rules(env), []
    sweep = []
    for k in range(72):
        w = np.array([np.cos(np.pi * k / 36), np.sin(np.pi * k / 36)])
        pg = ex.gpi(psis, w)
        vo = [env.value(w, p) for p in old]
        vg, Q = env.value(w, pg), env.solve(w)
        vs = Q.max(1)
        assert (vg >= np.max(vo, 0) - 1e-9).all() and (vs >= vg - 1e-9).all()
        sweep.append([r([v[env.start] for v in vo]), r(vg[env.start]), r(vs[env.start]), route(pg), route(ex.first_best(Q))])
        span = [x for ps in libs for x in gpi_range(env, [q for _, q in ps], w)] + [vg[env.start]]
        wide.append((max(span) - min(span), max(np.ptp([ps[i][1][env.start, ps[i][0][env.start]] @ w for ps in libs]) for i in (0, 1))))
        if k % 9 == 0 or k in (6, 12):
            print(f'  angle {5 * k:3d} w = ({w[0]:+.2f}, {w[1]:+.2f}): old {sweep[-1][0]}  GPI {sweep[-1][1]}  best {sweep[-1][2]}')
    eq = sum(abs(x[1] - x[2]) < 1e-6 for x in sweep)
    gain = sum(x[1] > max(x[0]) + 1e-6 for x in sweep)
    print(f'  of 72 directions of w, measured from the start: GPI is optimal in {eq}, better than both old policies in {gain}; all three equal the best in {sum(max(x[0]) > x[2] - 1e-6 for x in sweep)}')
    print(f'  ties: 22 rules for the old policies, and every choice among tied actions for GPI: the value from the start changes by at most {max(x[0] for x in wide):.1e} for GPI and {max(x[1] for x in wide):.1e} for the old policies, over the 72 directions')
    assert np.max(wide) < 1e-6
    short = [5 * k for k, x in enumerate(sweep) if x[1] < x[2] - 1e-6]
    print(f'  GPI falls short at the angles {short}; largest gap {max(x[2] - x[1] for x in sweep):.3f}')
    ident = max(np.abs(env.value(w, p) - (q @ np.array(w, float))[np.arange(len(p)), p]).max() for p, q in zip(old, psis) for w in ((1, 1), (0.3, -2)))
    print(f'  psi . w against the value computed directly: largest difference {ident:.1e}')
    one = {}
    for w in ((1, 1), (1, -1), (-1, -1)):
        pg, Q = ex.gpi(psis, np.array(w, float)), env.solve(w)
        one[str(w)] = dict(old=r([env.value(w, p)[env.start] for p in old], 3), gpi=r(env.value(w, pg)[env.start], 3), best=r(Q.max(1)[env.start], 3), rg=route(pg), rb=route(ex.first_best(Q)))
        print(f'  w = {w}: old {one[str(w)]["old"]}, GPI {one[str(w)]["gpi"]}, best {one[str(w)]["best"]}; route {[divmod(c, 5) for c in one[str(w)]["rg"]]}; best route {[divmod(c, 5) for c in one[str(w)]["rb"]]}')
    routes = [route(p) for p in old]
    here = int(np.flatnonzero([c == 5 for c in one['(1, 1)']['rg']])[0])    # the decision after the first apple, w = (1, 1)
    s1, best = env.start, env.solve((1, 1))
    for _ in range(here):
        s1 = env.nxt[s1, ex.gpi(psis, np.ones(2))[s1]]
    print('  after the first apple, stay/up/down/left/right: apple policy', r(psis[0][s1].sum(1), 3), 'milk policy', r(psis[1][s1].sum(1), 3), 'best', r(best[s1], 3))
    print('  routes of the old policies:', [[divmod(c, 5) for c in q] for q in routes])
    # outside the span of the training tasks: a third kind of item nobody was trained on
    e3 = ex.Pantry(items=[((3, 4), 0), ((0, 3), 1), ((4, 2), 2), ((0, 1), 2)], kinds=3)
    o3 = [ex.first_best(e3.solve(w)) for w in ((1, 0, 0), (0, 1, 0))]
    p3 = [ex.successor_features(e3.nxt, e3.phi, p, G9) for p in o3]
    rng, low = np.random.default_rng(4), 0
    for w in [np.array([0, 0, 1.0])] + [rng.normal(size=3) for _ in range(40)]:
        vg, vo = e3.value(w, ex.gpi(p3, w)), np.max([e3.value(w, p) for p in o3], 0)
        low = min(low, (vg - vo).min())
        if w[0] == 0:
            print(f'  third item, w = (0, 0, 1), outside the span of (1,0,0) and (0,1,0): old {r([e3.value(w, p)[e3.start] for p in o3], 3)}, GPI {vg[e3.start]:.3f}, best {e3.solve(w).max(1)[e3.start]:.3f}')
    print(f'  41 weight vectors with a third entry: smallest advantage of GPI over the old policies in any state {low:.1e}')
    assert low > -1e-9
    worst = 0
    for _ in range(300):                                                # random MDPs, random old policies
        n = 6
        T, R = rng.dirichlet(np.ones(n) * 0.3, (n, 3)), rng.normal(size=(n, 3))
        qs = []
        for _ in range(2):
            p = rng.integers(0, 3, n)
            v = np.linalg.solve(np.eye(n) - G9 * T[np.arange(n), p], R[np.arange(n), p])
            qs.append(R + G9 * T @ v)
        qm = np.max(qs, 0)
        p = qm.argmax(1)
        v = np.linalg.solve(np.eye(n) - G9 * T[np.arange(n), p], R[np.arange(n), p])
        worst = min(worst, (R + G9 * T @ v - qm).min())
    print(f'  300 random MDPs with random old policies: smallest Q(new) - max Q(old) = {worst:.1e}')
    assert worst > -1e-9
    DATA['gpi'] = dict(sweep=sweep, one=one, routes=routes, items=[[list(p), k] for p, k in env.items], eq=eq, gain=gain)


# ---------------------------------------------------------------- the formulas of the survey that we box
def slips():
    section('slips: numerical tests')
    rng = np.random.default_rng(5)
    P, R = rng.dirichlet(np.ones(4), 4), rng.normal(size=4)
    V = np.linalg.solve(np.eye(4) - G9 * P, R)
    lam = 0.5
    G = np.linalg.solve(np.eye(4) - G9 * lam * P, R + G9 * (1 - lam) * P @ V)
    Gp = np.linalg.solve(np.eye(4) - G9 * lam * P, R + G9 * (1 - lam) * V)
    print(f'  (4.27) with the exact V of a random 4-state chain, lambda 0.5: V(h_t+1) returns V to {np.abs(G - V).max():.1e}; printed V(h_t) misses by {np.abs(Gp - V).max():.3f}')
    lamr = ex.lambda_returns([0, 0, 1], [0.81, 0.9, 1, 0], 0.9, 0.0)
    print(f'  three steps to a reward of 1, exact values 0.81, 0.9, 1, lambda 0, as printed: {r(lamr)}')
    Phi = rng.normal(size=(4, 2))
    psi = ex.successor(P, G9) @ Phi
    print(f'  (4.62) holds for T(I - gT)^-1 Phi to {np.abs(P @ (Phi + G9 * psi) - psi).max():.1e}; for the printed (4.61) it misses by {np.abs(P @ (Phi + G9 * (q := np.linalg.inv(np.eye(4) - G9 * P) @ Phi)) - q).max():.3f}')
    print(f'  the two differ by Phi: {np.abs(q - psi * G9 - Phi).max():.1e} (printed = Phi + gamma * correct)')
    # (4.86) and (4.89) on an action-conditioned example
    T = rng.dirichlet(np.ones(3), (3, 2)); pi = np.array([[.3, .7], [.5, .5], [.9, .1]])
    Tp = np.einsum('sa,saz->sz', pi, T)
    mu = 0.1 * (T + G9 * np.einsum('sax,xz->saz', T, ex.successor(Tp, G9)))
    back = 0.1 * T + G9 * np.einsum('sax,xb,xbz->saz', T, pi, mu)
    print(f'  (4.85) in the form (1 - g) T(target | s, a) + g sum over s2 T(s2 | s, a) sum over a2 ...: residual {np.abs(back - mu).max():.1e}; rows sum to {mu.sum(-1).min():.4f}')
    bad = G9 * T * np.einsum('xb,xbz->z', pi, mu)[None, None]
    print(f'  (4.89) read literally, second term only: it sums to {bad.sum(-1).round(3).tolist()} over the targets instead of {G9}')
    # (4.45): which sign of the entropy? two actions
    Q = np.array([1.0, 0.0]); p = np.linspace(1e-6, 1 - 1e-6, 100001)
    H = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    for nm, f in (('max Q - H', p * Q[0] - H), ('min Q - H', -(p * Q[0] - H)), ('max Q + H', p * Q[0] + H)):
        print(f'  (4.45), two actions worth 1 and 0, {nm}: chance of the better action {p[f.argmax()]:.3f}')
    print(f'  softmax of (1, 0): {np.exp(1) / (1 + np.exp(1)):.3f}')
    print('  log det C for variances (1, 1): correlation 0:', 0.0, ' correlation 0.99:', round(float(np.log(1 - 0.99 ** 2)), 3), '; it falls without bound as features become copies')


def self_checks():
    section('self-checks')
    T = np.array([[0.5, 0.5], [0, 1]])
    M = ex.successor(T, 0.5)
    print('  1: two states, gamma 0.5: M =', r(M), ' (I - gT)^-1 =', r(np.linalg.inv(np.eye(2) - 0.5 * T)), ' V for r = (0, 1):', r(M @ [0, 1]), ' r = (3, 1):', r(M @ [3, 1]))
    T2 = np.array([[1.0, 0], [0, 1]])
    print('     after the change s0 -> s0 for sure: V for r = (0, 1):', r(ex.successor(T2, 0.5) @ [0, 1]))
    # 2: scalar collapse
    a, eta = 0.9, 0.1
    for nm in ('online', 'stop'):
        f, g = 1.0, 1.0
        for _ in range(200):
            m = a                                                     # two states +-1 with x' = +-1, correlation a; z = f x
            grad = 2 * f * (1 - a * a) if nm == 'online' else 2 * (m * f - a * f) * m
            f -= eta * grad
        print(f'  2: scalar encoder, correlation 0.9, 200 steps of 0.1, {nm}: f = {f:.6f}')
    f = 1.0
    f_hist = [f]
    m = 0.5
    for _ in range(200):
        f -= eta * 2 * (m * f - a * f) * m
        f_hist.append(f)
    print(f'     stop-gradient with the predictor stuck at m = 0.5: f after 1, 200 steps {f_hist[1]:.4f}, {f_hist[-1]:.3g}')
    m, f = 1.2, 1.0
    for _ in range(200):
        f -= eta * 2 * (m * f - a * f) * m
    print(f'     stuck at m = 1.2: f after 200 steps {f:.2g}; factor per step {1 - 2 * eta * 1.2 * 0.3:.3f}')
    v, rr = [0.81, 0.9, 1.0, 0.0], [0, 0, 1.0]
    for lam in (0.0, 0.5, 1.0):
        G, out = v[-1], []
        for t in (2, 1, 0):
            G = rr[t] + 0.9 * ((1 - lam) * v[t + 1] + lam * G)
            out.append(round(G, 4))
        print(f'  3: lambda {lam}: as printed {r(ex.lambda_returns(rr, v, 0.9, lam))}, repaired {out[::-1]}')
    # iterate the critic on the printed target, lambda 0
    w = [0.0, 0.0, 0.0, 0.0]
    for _ in range(3000):
        G = ex.lambda_returns(rr, w, 0.9, 0.0)
        w = G + [0.0]
    print('     a critic trained to the printed target with lambda 0 settles at', r(w[:3], 3))
    for lam in (0.5, 0.95):
        w = [0.0] * 4
        for _ in range(3000):
            w = ex.lambda_returns(rr, w, 0.9, lam) + [0.0]
        print(f'     with lambda {lam}: {r(w[:3], 3)}')


def main():
    np.set_printoptions(suppress=True)
    corridor(); dreamer(); collapse(); mismatch(); compounding(); exploration()
    small_sr(); figure_410(); maze(); revaluation(); policy_improvement(); slips(); self_checks()
    out = BOOK / 'assets' / 'ch04b-data.js'
    out.write_text('/* Written by checks/ch04b_checks.py. Do not edit. */\nwindow.CH04B = ' + json.dumps(DATA, separators=(',', ':')) + ';\n')
    print('\nall checks pass; wrote assets/ch04b-data.js')


if __name__ == '__main__':
    main()
