"""Every number on the Chapter 3a page of the Murphy RL companion (Sections 3.1 and 3.2).

    .venv/bin/python books/murphy-rl-overview/checks/ch03a_checks.py > books/murphy-rl-overview/data/ch03a-checks-2026-12-22.txt

Writes assets/ch03a-data.js (window.CH03A) for the scenes and widgets. Seeded and deterministic; about a minute on a laptop.
The networks of Section 3.2.6 are trained by ch03a_train.py; this script reads their saved results and reruns one short setting.
"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

BOOK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BOOK / 'code'), str(BOOK / 'checks')]
import ch03a_examples as ex  # noqa: E402

DATA = {}
G8 = ex.GAMMA
ZERO = np.zeros(3)
JSTAR = 5.96


def section(title):
    print(f'\n== {title}')


def r(x, k=4):
    """Round for the data file."""
    return np.round(np.asarray(x, float), k).tolist()


def moments(theta, fn, trajs=None):
    """Exact mean and variance, per component, of fn(episode) over all trajectories."""
    trajs = trajs or ex.trajectories(theta)
    P, X = np.array([p for p, _ in trajs]), np.array([fn(e) for _, e in trajs])
    mean = P @ X
    return mean, P @ (X - mean) ** 2


def J_of(theta):
    """V(s0) for an array of parameters [..., 3], by the same dynamic programming as ex.values."""
    p = 1 / (1 + np.exp(-np.asarray(theta, float)))
    V2 = (1 - p[..., 2]) * 2 + p[..., 2] * 3
    V1 = (1 - p[..., 1]) * 4 + p[..., 1] * G8 * V2
    return (1 - p[..., 0]) * (3 + G8 * (0.7 * V1 + 0.3 * V2)) + p[..., 0] * (2 + G8 * (0.3 * V1 + 0.7 * V2))


def finite_difference(theta, h=1e-5):
    return np.array([(ex.values(theta + h * e)[0][0] - ex.values(theta - h * e)[0][0]) / (2 * h) for e in np.eye(3)])


# ---------------------------------------------------------------- 3.1.1 to 3.1.5
def the_mdp():
    section('3.1.1 the three-state MDP, gamma = 0.8, theta = 0')
    V, Q = ex.values(ZERO)
    print('  V =', r(V[:3]), ' Q =', r(Q))
    trajs = ex.trajectories(ZERO)
    rows = []
    for p, e in trajs:
        R = sum(G8 ** t * x[2] for t, x in enumerate(e))
        f = sum(ex.score(ZERO, s, a) for s, a, _ in e)
        rows.append(dict(path=[[s, a] for s, a, _ in e], rew=[x[2] for x in e], p=p, R=R, f=f.tolist(), push=(p * R * f).tolist()))
        print(f'  {" ".join(f"s{s}:a{a}(r={x:g})" for s, a, x in e):42s} p = {p:.5f}  R = {R:.3f}  scores {f}  p R f = {(p * R * f).round(4)}')
    P, R = np.array([x['p'] for x in rows]), np.array([x['R'] for x in rows])
    print(f'  {len(rows)} trajectories, probabilities add to {P.sum():.6f}; J = sum p R = {P @ R:.4f}, V(s0) = {V[0]:.4f}')
    assert len(rows) == 14 and np.isclose(P.sum(), 1) and np.isclose(P @ R, V[0])
    best = max((ex.values(np.array([1, 1, 1]) * np.where(np.array(d) == 1, 50.0, -50.0))[0][0], d) for d in itertools.product((0, 1), repeat=3))
    print(f'  best of the 8 deterministic policies: actions {best[1]}, J* = {best[0]:.4f}')
    assert np.isclose(best[0], JSTAR) and best[1] == (0, 0, 1)
    enum = sum(np.array(x['push']) for x in rows)
    fd, th = finite_difference(ZERO), ex.policy_gradient(ZERO)
    print('  gradient: enumeration of (3.6)', r(enum), ' finite differences', r(fd), ' theorem (3.24)', r(th))
    assert np.allclose(enum, th, atol=1e-12) and np.allclose(fd, th, atol=1e-8)
    pos, neg = sum(max(x['push'][1], 0) for x in rows), sum(min(x['push'][1], 0) for x in rows)
    print(f'  component of s1: pushes up {pos:.4f}, pushes down {neg:.4f}, sum {pos + neg:.4f}')
    worst = 0
    rng = np.random.default_rng(1)
    for _ in range(200):
        t = rng.normal(0, 1.5, 3)
        e = moments(t, lambda ep: ex.estimate(t, ep, 'total'))[0]
        worst = max(worst, np.abs(e - ex.policy_gradient(t)).max(), np.abs(finite_difference(t) - e).max())
        assert np.isclose(J_of(t), ex.values(t)[0][0])
    print(f'  the same three at 200 random theta: largest difference {worst:.1e}')
    assert worst < 1e-8
    DATA['mdp'] = dict(V=r(V[:3], 3), Q=r(Q, 3), rho=r(ex.visitation(ZERO)), grad=r(th), rows=[dict(path=x['path'], rew=x['rew'], p=r(x['p'], 5), R=r(x['R'], 3), f=x['f'], push=r(x['push'], 5)) for x in rows],
                       s1up=r(pos), s1down=r(neg))


def triangle():
    section('3.1.2 the products f_k * gamma^l r_l of (3.9) to (3.13), exact mean vector and spread')
    out = []
    for k in range(3):
        for l in range(3):
            fn = lambda e: ex.score(ZERO, *e[k][:2]) * G8 ** l * e[l][2] if k < len(e) and l < len(e) else np.zeros(3)
            m, v = moments(ZERO, fn)
            out.append(dict(k=k, l=l, mean=r(m), sd=r(np.sqrt(v.sum()), 3)))
            print(f'  f_{k} r_{l}: mean {r(m)}  root of the total variance {np.sqrt(v.sum()):.3f}')
            if l < k:
                assert np.allclose(m, 0, atol=1e-12)
    assert np.allclose(sum(np.array(c['mean']) for c in out if c['l'] >= c['k']), ex.policy_gradient(ZERO))
    print('  (f_2 r_1 is 0 in every episode: a third decision is only reached through s1 with a1, and that pays 0)')
    DATA['triangle'] = out


def estimators():
    section('3.1.2 to 3.2.1 four estimators at theta = 0: exact mean and variance over the 14 trajectories, and 200,000 sampled episodes')
    V, Q = ex.values(ZERO)
    g = ex.policy_gradient(ZERO)
    trajs = ex.trajectories(ZERO)
    P = np.array([p for p, _ in trajs])
    n = 200000
    pick = np.random.default_rng(2).choice(len(trajs), n, p=P)
    DATA['est'], far = {}, 0.0
    for kind in ('total', 'to go', 'baseline', 'td'):
        X = np.array([ex.estimate(ZERO, e, kind, V) for _, e in trajs])
        m = P @ X
        v = P @ (X - m) ** 2
        S = X[pick]
        sm, se = S.mean(0), S.std(0, ddof=1) / np.sqrt(n)
        # standard error of the total variance, by splitting the sample into 40 parts
        parts = np.array([c.var(0, ddof=1).sum() for c in np.array_split(S, 40)])
        print(f'  {kind:9s} mean {r(m)}  variance per component {r(v, 3)}  total {v.sum():.3f} | sampled mean {r(sm)} (se {r(se)}), total variance {parts.mean():.3f} (se {parts.std(ddof=1) / 40 ** 0.5:.3f})')
        assert np.allclose(m, g, atol=1e-12) and (np.abs(sm - g) < 4 * se + 1e-12).all() and abs(parts.mean() - v.sum()) < 4 * parts.std(ddof=1) / 40 ** 0.5
        DATA['est'][kind] = dict(var=r(v, 3), tot=r(v.sum(), 3), sm=r(sm), se=r(se))
        far = max(far, (np.abs(sm - g) / se).max())
    print(f'  largest distance of a sampled mean from the exact one: {far:.1f} standard errors')
    assert far < 3
    for a, b in (('total', 'to go'), ('to go', 'baseline'), ('baseline', 'td'), ('total', 'td')):
        print(f'  variance ratio {a} / {b}: {DATA["est"][a]["tot"] / DATA["est"][b]["tot"]:.2f}')
    for kind in ('total', 'td'):
        print(f'  episodes until the rms error of the average equals the length of the gradient, {kind}: {DATA["est"][kind]["tot"] / (g @ g):.1f}')
    print(f'  |g|^2 = {g @ g:.4f}, |g| = {np.sqrt(g @ g):.4f}')

    section('3.1.5 a baseline at s0')
    f = np.array([-0.5, 0.5])
    for b in (0.0, 4.7, 10.0):
        print(f'  b = {b:4.1f}: pushes pi f (Q - b) = {r(0.5 * f * (Q[0] - b))}, sum {float((0.5 * f * (Q[0] - b)).sum()):.4f}')
        assert np.isclose((0.5 * f * (Q[0] - b)).sum(), g[0])
    bs = np.linspace(0, 10, 101)
    G0 = [(p, e[0][1], sum(G8 ** t * x[2] for t, x in enumerate(e))) for p, e in trajs]
    var = [sum(p * (f[a] * (G - b)) ** 2 for p, a, G in G0) - g[0] ** 2 for b in bs]
    spread_G = sum(p * G * G for p, _, G in G0) - sum(p * G for p, _, G in G0) ** 2
    print(f'  variance of f (G_0 - b): b = 0 {var[0]:.3f}, b = 4.7 {var[47]:.3f}, b = 10 {var[100]:.3f}; smallest at b = {bs[int(np.argmin(var))]:.1f}; the variance of G_0 is {spread_G:.4f}')
    DATA['base'] = dict(b=r(bs, 2), var=r(var, 3))
    rng = np.random.default_rng(3)
    worst, shift = 0, 0
    for _ in range(200):
        t, w = rng.normal(0, 1.5, 3), np.append(rng.normal(0, 5, 3), 0)
        m = moments(t, lambda e: ex.estimate(t, e, 'baseline', w))[0]
        cur = moments(t, lambda e: ex.estimate(t, e, 'baseline', ex.values(t)[0]))[0]          # V of the current policy, which depends on theta
        worst = max(worst, np.abs(m - ex.policy_gradient(t)).max(), np.abs(cur - ex.policy_gradient(t)).max())
        h = 1e-5
        dV = [(ex.values(t + h * e)[0][:3] - ex.values(t - h * e)[0][:3]) / (2 * h) for e in np.eye(3)]
        shift = max(shift, np.abs(dV).max())
    print(f'  200 random theta with a random baseline and with the current V_pi: largest change of the mean {worst:.1e}, while grad_theta V_pi itself is as large as {shift:.2f}')
    assert worst < 1e-12 and shift > 0.1
    bad = moments(ZERO, lambda e: sum(G8 ** t * -(1.0 if a == 1 else 0.0) * ex.score(ZERO, s, a) for t, (s, a, _) in enumerate(e)))[0]
    print(f'  a "baseline" that depends on the action, b = 1 for a1 and 0 for a0, moves the mean by {r(bad)}')


def bandit():
    section('3.1.5 one state, two actions, sure rewards: variance p (1 - p) (b - b*)^2 with b* = (1 - p) r1 + p r0')
    rng = np.random.default_rng(4)
    for _ in range(300):
        p, r0, r1, b = rng.uniform(0.02, 0.98), *rng.normal(0, 3, 3)
        x1, x0 = (1 - p) * (r1 - b), -p * (r0 - b)
        m = p * x1 + (1 - p) * x0
        v = p * (x1 - m) ** 2 + (1 - p) * (x0 - m) ** 2
        assert np.isclose(m, p * (1 - p) * (r1 - r0)) and np.isclose(v, p * (1 - p) * (b - ((1 - p) * r1 + p * r0)) ** 2)
    print('  formula agrees with enumeration on 300 random cases')
    p, r1, r0 = 0.9, 1.0, 0.0
    bstar, V = (1 - p) * r1 + p * r0, p * r1 + (1 - p) * r0
    for nm, b in (('none', 0.0), ('V', V), ('b*', bstar)):
        print(f'  p = 0.9, r1 = 1, r0 = 0: baseline {nm:4s} = {b:.2f}, variance {p * (1 - p) * (b - bstar) ** 2:.5f}')


def visitation():
    section('3.1.4 the discounted visitation measure at theta = 0')
    at = np.zeros((3, 4))
    for p, e in ex.trajectories(ZERO):
        for t in range(3):
            at[t, e[t][0] if t < len(e) else ex.END] += p
    rho = (G8 ** np.arange(3)) @ at[:, :3]
    for t in range(3):
        print(f'  t = {t}: P(s_t = s0, s1, s2, end) = {r(at[t])}')
    print(f'  rho = {r(rho)}, sum over the three states {rho.sum():.3f} (undiscounted: {at[:, :3].sum():.3f} decisions an episode)')
    end = 1 / (1 - G8) - rho.sum()
    print(f'  1/(1 - gamma) = {1 / (1 - G8):.1f}: the end state holds the other {end:.3f}; normalised p = {r((1 - G8) * rho)} and {(1 - G8) * end:.3f} for the end')
    assert np.allclose(rho, ex.visitation(ZERO))
    DATA['visit'] = dict(at=r(at), rho=r(rho), norm=r((1 - G8) * rho), end=r((1 - G8) * end))

    section('3.1.4 the recursion of the proof, grad V(s) = sum_a grad pi Q + gamma sum_a pi sum_s2 p grad V(s2)')
    V, Q = ex.values(ZERO)
    local = np.array([sum(0.5 * Q[s, a] * ex.score(ZERO, s, a) for a in (0, 1)) for s in range(3)])
    dV = np.zeros((4, 3))
    for s in (2, 1, 0):
        dV[s] = local[s] + G8 * sum(0.5 * p * dV[s2] for a in (0, 1) for p, _, s2 in ex.STEP[s][a])
        fd = [(ex.values(1e-5 * e)[0][s] - ex.values(-1e-5 * e)[0][s]) / 2e-5 for e in np.eye(3)]
        print(f'  local term at s{s} {r(local[s])}, grad V(s{s}) = {r(dV[s])}, finite differences {r(fd)}')
        assert np.allclose(dV[s], fd, atol=1e-8)
    print('  sum of rho(s) times local term:', r(rho @ local))
    for s in range(3):
        print(f'  chance of the move s{s} -> s1, s2: {[r(sum(0.5 * p for a in (0, 1) for p, _, s2 in ex.STEP[s][a] if s2 == j), 3) for j in (1, 2)]}')
    DATA['proof'] = dict(local=r(local), dV=r(dV[:3]))


# ---------------------------------------------------------------- learning on the MDP
MARKS = [1, 3, 10, 30, 100, 300, 1000, 3000]
R_ = np.array([[3.0, 2.0], [4.0, 0.0], [2.0, 0.0]])


def learn(kind, runs, episodes, lr, lr_w, U, marks=MARKS, sign=1.0):
    """The listings `reinforce` and `a2c` for many runs at once. U: uniforms [episodes, 3 steps, 2, runs]. Returns J, theta, w at the marks."""
    th, w, i = np.zeros((runs, 3)), np.zeros((runs, 4)), np.arange(runs)
    out = []
    for n in range(episodes):
        s, path = np.zeros(runs, int), []
        for t in range(3):
            on = s < 3
            k = np.minimum(s, 2)
            p1 = 1 / (1 + np.exp(-th[i, k]))
            a = (U[n, t, 0] < p1).astype(int)
            u = U[n, t, 1]
            rew = R_[k, a] + np.where((k == 2) & (a == 1) & (u < 0.5), 6.0, 0.0)
            s2 = np.where(k == 0, np.where(u < np.where(a == 0, 0.7, 0.3), 1, 2), np.where((k == 1) & (a == 1), 2, 3))
            if kind == 'a2c':
                d = (rew + G8 * w[i, s2] - w[i, k]) * on
                w[i, k] += lr_w * d
                th[i, k] += lr * G8 ** t * d * (a - p1)
            path.append((k, a - p1, rew * on, on))
            s = np.where(on, s2, 3)
        if kind != 'a2c':
            G = np.zeros(runs)
            back = []
            for k, f, rew, on in reversed(path):
                G = rew + G8 * G
                back.append((k, f, G, on))
            for t, (k, f, G, on) in enumerate(reversed(back)):
                d = (G - w[i, k]) * on
                w[i, k] += sign * lr_w * d
                th[i, k] += lr * G8 ** t * d * f
        if n + 1 in marks:
            out.append((J_of(th), th.copy(), w.copy()))
    return out


def same_as_listing(U):
    """Feed the listings the uniforms of one run, episode by episode, and compare the final parameters."""
    worst = 0
    for kind, lr, lr_w in (('reinforce', 0.1, 0.0), ('reinforce', 0.3, 0.1), ('a2c', 0.3, 0.1)):
        vec = learn(kind, 2, 60, lr, lr_w, U[:60, :, :, :2], marks=[60])[0]
        for run in (0, 1):
            class Rng:
                def __init__(s): s.ep, s.t, s.k = -1, 0, 0
                def random(s):
                    v = U[s.ep, s.t, s.k, run]
                    s.t, s.k = (s.t, 1) if s.k == 0 else (s.t + 1, 0)
                    return v
            rng = Rng()
            inner = ex.act_and_step

            def step(theta, s, g):
                if s == 0:
                    g.ep, g.t, g.k = g.ep + 1, 0, 0
                return inner(theta, s, g)
            ex.act_and_step = step
            try:
                th, w = (ex.a2c if kind == 'a2c' else ex.reinforce)(60, lr, lr_w, rng)
            finally:
                ex.act_and_step = inner
            worst = max(worst, np.abs(th - vec[1][run]).max(), np.abs(w - vec[2][run]).max())
    return worst


RUNS = 400


def learning():
    section(f'3.1.3, 3.1.6, 3.2.1 learning from theta = 0, w = 0: exact J of the stochastic policy, {RUNS} runs, 3,000 episodes')
    U = np.random.default_rng(5).random((max(MARKS), 3, 2, RUNS))
    print(f'  vectorised learner against the listings on the same random numbers, 60 episodes: largest difference {same_as_listing(U):.1e}')
    assert same_as_listing(U) < 1e-10
    print(f'  start J = 4.70, best possible {JSTAR}. Step sizes chosen by the mean of J over the marks {MARKS}; the same random numbers for every setting')
    best = {}
    grids = dict(plain=('reinforce', [(a, 0.0) for a in (0.01, 0.03, 0.1, 0.3, 1.0)]),
                 baseline=('reinforce', [(a, b) for a in (0.1, 0.3, 1.0, 3.0) for b in (0.03, 0.1, 0.3, 1.0)]),
                 a2c=('a2c', [(a, b) for a in (0.1, 0.3, 1.0, 3.0, 10.0) for b in (0.03, 0.1, 0.3, 1.0)]))
    for name, (kind, grid) in grids.items():
        for lr, lr_w in grid:
            J = np.array([o[0] for o in learn(kind, RUNS, max(MARKS), lr, lr_w, U)])
            m = J.mean(1)
            print(f'  {name:9s} eta_theta {lr:<5} eta_w {lr_w:<5}', ' '.join(f'{v:.3f}' for v in m), f'| mean over marks {m.mean():.4f}')
            if name not in best or m.mean() > best[name][0]:
                best[name] = (m.mean(), lr, lr_w, J)
    DATA['learn'] = dict(marks=MARKS)
    for name, (_, lr, lr_w, J) in best.items():
        se = J.std(1, ddof=1) / RUNS ** 0.5
        print(f'  chosen {name}: eta_theta {lr}, eta_w {lr_w}; J at the marks', ' '.join(f'{v:.3f} (se {e:.3f})' for v, e in zip(J.mean(1), se)))
        DATA['learn'][name] = dict(J=r(J.mean(1), 3), se=r(se, 3), lr=lr, lrw=lr_w)
    for a, b in (('baseline', 'plain'), ('a2c', 'baseline')):
        d = best[a][3] - best[b][3]
        print(f'  paired difference {a} - {b}:', ' '.join(f'{v:+.3f} (se {e:.3f})' for v, e in zip(d.mean(1), d.std(1, ddof=1) / RUNS ** 0.5)))

    section('3.1.6 Algorithm 4 with line 7 as printed (minus sign), the chosen step sizes')
    _, lr, lr_w, _ = best['baseline']
    lr_w = 0.1
    good, bad = learn('reinforce', RUNS, 100, lr, lr_w, U, marks=[10, 30, 100]), learn('reinforce', RUNS, 100, lr, lr_w, U, marks=[10, 30, 100], sign=-1.0)
    for j, n in enumerate((10, 30, 100)):
        print(f'  after {n:3d} episodes, eta_theta {lr}, eta_w {lr_w}: median |w(s0)| {np.median(np.abs(good[j][2][:, 0])):.3g} with plus, {np.median(np.abs(bad[j][2][:, 0])):.3g} with minus; mean J {good[j][0].mean():.3f} (se {good[j][0].std(ddof=1) / RUNS ** 0.5:.3f}) and {bad[j][0].mean():.3f} (se {bad[j][0].std(ddof=1) / RUNS ** 0.5:.3f})')
    DATA['minus'] = dict(good=r([np.median(np.abs(o[2][:, 0])) for o in good], 2), bad=r([np.median(np.abs(o[2][:, 0])) for o in bad], 2), Jgood=r([o[0].mean() for o in good], 3), Jbad=r([o[0].mean() for o in bad], 3))

    section('3.2.3 two time scales: A2C with eta_theta fixed and the critic faster or slower')
    lr = 0.3
    ratios = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
    DATA['two'] = dict(ratios=ratios, lr=lr, J=[], se=[], err=[], errse=[])
    ref = None
    for q in ratios:
        o = learn('a2c', RUNS, 1000, lr, q * lr, U, marks=[30, 100, 300, 1000])
        J = np.array([x[0] for x in o])
        err = []
        for _, th, w in o:
            Vt = np.array([ex.values(t)[0][:3] for t in th])
            err.append(np.sqrt(((w[:, :3] - Vt) ** 2).mean(1)))
        err = np.array(err)
        se = J.std(1, ddof=1) / RUNS ** 0.5
        ese = err.std(1, ddof=1) / RUNS ** 0.5
        print(f'  eta_w / eta_theta = {q:<5} J after 30, 100, 300, 1000 episodes', ' '.join(f'{v:.3f} (se {e:.3f})' for v, e in zip(J.mean(1), se)), '| critic rms error', ' '.join(f'{v:.2f} (se {e:.2f})' for v, e in zip(err.mean(1), ese)))
        for key, val in (('J', J.mean(1)), ('se', se), ('err', err.mean(1)), ('errse', ese)):
            DATA['two'][key].append(r(val, 5 if key == 'err' else 3))


# ---------------------------------------------------------------- 3.2.1 and 3.2.2
def with_critic(theta, w, lam, discount=True):
    """Exact mean and total variance of the GAE(lambda) gradient estimate with critic w."""
    def fn(e):
        states = [x[0] for x in e] + [ex.END]
        adv, _ = ex.gae([x[2] for x in e], np.asarray(w, float)[states], G8, lam)
        return sum((G8 ** t if discount else 1.0) * adv[t] * ex.score(theta, s, a) for t, (s, a, _) in enumerate(e))
    m, v = moments(theta, fn)
    return m, v


WRONG = [4.7, 2.0, 4.0, 0.0]


def critic_error():
    section('3.2.1 a wrong critic: V says (4.7, 3, 2.5), the critic says (4.7, 2, 4)')
    V, Q = ex.values(ZERO)
    g = ex.policy_gradient(ZERO)
    for nm, w in (('exact', list(V)), ('wrong', WRONG)):
        q = np.array([[sum(p * (x + G8 * w[s2]) for p, x, s2 in ex.STEP[s][a]) for a in (0, 1)] for s in range(3)])
        m, v = with_critic(ZERO, w, 0.0)
        print(f'  {nm}: E[r + gamma w(s2) | s, a] = {r(q)}, gaps {r(q[:, 1] - q[:, 0])}, gradient {r(m)}, total variance {v.sum():.3f}')
        e = np.array(w) - V
        want = [ex.visitation(ZERO)[s] * 0.25 * G8 * (sum(p * e[s2] for p, _, s2 in ex.STEP[s][1]) - sum(p * e[s2] for p, _, s2 in ex.STEP[s][0])) for s in range(3)]
        assert np.allclose(m - g, want, atol=1e-12)                       # bias = rho pi pi' gamma (difference of the expected error after a1 and a0)
        print(f'     bias {r(m - g)}, predicted from the error at the next states {r(want)}')
        if nm == 'wrong':
            DATA['wrong'] = dict(w=w[:3], q=r(q, 3), m=r(m), bias=r(m - g), var=r(v.sum(), 3))
    m, v = with_critic(ZERO, [100.0, 3.0, 2.5, 0.0], 0.0)
    print(f'  error of 95.3 at s0 only, which is never a next state: gradient {r(m)}, total variance {v.sum():.1f}')
    assert np.allclose(m, g, atol=1e-12)
    rng = np.random.default_rng(6)
    for _ in range(100):
        t, w = rng.normal(0, 1, 3), np.append(rng.normal(3, 3, 3), 0)
        assert np.allclose(with_critic(t, w, 1.0)[0], ex.policy_gradient(t), atol=1e-12)            # lambda = 1 is unbiased for every critic
    print('  lambda = 1 leaves no bias for 100 random critics')
    # one step of Algorithm 5 by hand, with w = 0.9 V-like round numbers
    w = np.array([4.0, 3.0, 2.0])
    d = 3 + G8 * w[1] - w[0]
    print(f'  one step of A2C: w = {w.tolist()}, s0 a0 r 3 -> s1: target {3 + G8 * w[1]:.2f}, delta {d:.2f}, w(s0) -> {w[0] + 0.5 * d:.2f}, theta(s0) -> {-0.5 * 0.5 * d:.3f}, pi(a0|s0) -> {1 - 1 / (1 + np.exp(0.25 * d)):.4f}')
    d2 = 0 + G8 * w[2] - w[1]
    print(f'     next step s1 a1 r 0 -> s2: target {G8 * w[2]:.2f}, delta {d2:.2f}, w(s1) -> {w[1] + 0.5 * d2:.2f}, theta(s1) -> {0.5 * G8 * d2 * 0.5:.3f}, pi(a1|s1) -> {1 / (1 + np.exp(-0.5 * G8 * d2 * 0.5)):.4f}')


def dial():
    section('3.2.2 GAE with the wrong critic: exact bias and variance against lambda at theta = 0')
    g = ex.policy_gradient(ZERO)
    lams = np.linspace(0, 1, 101)
    bias2, var = [], []
    for l in lams:
        m, v = with_critic(ZERO, WRONG, l)
        bias2.append(float((m - g) @ (m - g)))
        var.append(float(v.sum()))
    bias2, var = np.array(bias2), np.array(var)
    for j in (0, 25, 50, 75, 90, 95, 100):
        print(f'  lambda {lams[j]:.2f}: squared bias {bias2[j]:.4f}, variance of one episode {var[j]:.3f}')
    assert np.all(np.diff(bias2) < 1e-12)
    print(f'  the variance is smallest at lambda = {lams[var.argmin()]:.2f} ({var.min():.3f}), so it is not monotone here')
    exact = [float(with_critic(ZERO, ex.values(ZERO)[0], l)[1].sum()) for l in lams]
    assert np.all(np.diff(exact) > 0)
    print(f'  with the exact critic: no bias at any lambda, variance rises from {exact[0]:.3f} to {exact[-1]:.3f}')
    # an exact critic does not make lambda = 0 best in general: one shared log-odds at 0, gamma = 1; a0 ends with 0, a1 leads to a
    # second decision where a0 pays +10 or -10 and a1 pays 0. V = 0 is exact there.
    for l in (0.0, 0.5, 1.0):
        est = [(0.5, 0.0)] + [(0.125, 0.5 * l * x - 0.5 * x) for x in (10.0, -10.0)] + [(0.25, 0.0)]
        print(f'  counterexample to "lambda = 0 is best when the critic is exact", lambda {l}: mean {sum(p * e for p, e in est):.1f}, variance {sum(p * e * e for p, e in est):.4f}')
    DATA['dial'] = dict(lams=r(lams, 2), bias2=r(bias2, 5), var=r(var, 4), exact=r(exact, 4), best=[])
    rng = np.random.default_rng(7)
    trajs = ex.trajectories(ZERO)
    P = np.array([p for p, _ in trajs])
    for N in (1, 10, 100, 1000):
        mse = bias2 + var / N
        j = int(mse.argmin())
        print(f'  N = {N:4d} episodes: best lambda {lams[j]:.2f} with rms error {np.sqrt(mse[j]):.4f}; lambda 0 gives {np.sqrt(mse[0]):.4f}, lambda 1 gives {np.sqrt(mse[-1]):.4f}; length of the gradient {np.sqrt(g @ g):.4f}')
        DATA['dial']['best'].append(dict(N=N, lam=r(lams[j], 2), rms=r(np.sqrt(mse[j]), 4), rms0=r(np.sqrt(mse[0]), 4), rms1=r(np.sqrt(mse[-1]), 4)))
    # simulation of the N = 100 row
    for l in (0.0, 0.5, 1.0):
        X = np.array([sum(G8 ** t * A * ex.score(ZERO, s, a) for t, ((s, a, _), A) in enumerate(zip(e, ex.gae([x[2] for x in e], np.array(WRONG)[[x[0] for x in e] + [3]], G8, l)[0]))) for _, e in trajs])
        est = X[rng.choice(len(trajs), (4000, 100), p=P)].mean(1)
        sq = ((est - g) ** 2).sum(1)
        want = bias2[int(round(l * 100))] + var[int(round(l * 100))] / 100
        print(f'  simulated, lambda {l}, N = 100, 4,000 batches: mean squared error {sq.mean():.5f} (se {sq.std(ddof=1) / 4000 ** 0.5:.5f}), exact {want:.5f}')
        assert abs(sq.mean() - want) < 4 * sq.std(ddof=1) / 4000 ** 0.5
    DATA['dial']['mc'] = []

    section('3.2.2 one episode: rewards 3, 0, 6 through s0, s1, s2, critic (4, 3, 2)')
    v = np.array([4.0, 3.0, 2.0, 0.0])
    rew = [3.0, 0.0, 6.0]
    d = [rew[t] + G8 * v[t + 1] - v[t] for t in range(3)]
    print('  TD errors', r(d))
    nstep = [sum(G8 ** l * d[l] for l in range(n)) for n in (1, 2, 3)]
    direct = [3 + G8 * 3 - 4, 3 + 0 + G8 ** 2 * 2 - 4, 3 + 0 + G8 ** 2 * 6 - 4]
    print('  n-step advantages at t = 0:', r(nstep), 'from (3.39) and (3.40):', r(direct))
    assert np.allclose(nstep, direct)
    for l in (0.0, 0.5, 1.0):
        print(f'  lambda {l}: A = {r(ex.gae(rew, v, G8, l)[0])}')
    l = 0.5
    printed = sum(l ** (n - 1) * nstep[n - 1] for n in (1, 2, 3)) / sum(l ** (n - 1) for n in (1, 2, 3))
    full = (1 - l) * (nstep[0] + l * nstep[1]) + l ** 2 * nstep[2]
    print(f'  (3.45) with weights lambda^(n-1), n = 1..3, lambda = 0.5: {printed:.4f}; weights 0.5, 0.25, 0.25: {full:.4f}; recursion (3.47): {ex.gae(rew, v, G8, l)[0][0]:.4f}')
    assert np.isclose(full, ex.gae(rew, v, G8, l)[0][0]) and abs(printed - full) > 0.05
    plain = sum(nstep) / 3
    print(f'  at lambda = 1 the printed average is {plain:.4f}, and the return minus the baseline is {nstep[2]:.4f}')
    DATA['gae'] = dict(d=r(d, 3), n=r(nstep, 3), A=r(ex.gae(rew, v, G8, 0.5)[0], 3), A1=r(ex.gae(rew, v, G8, 1.0)[0], 3), printed=r(printed, 3))


def discount_conventions():
    section('3.2.2 (3.48) with and without gamma^t, exact critic')
    V, Q = ex.values(ZERO)
    g = ex.policy_gradient(ZERO)
    for nm, disc in (('with gamma^t', True), ('without', False)):
        print(f'  {nm:14s} mean {r(with_critic(ZERO, V, 0.0, disc)[0])}')
    mc = moments(ZERO, lambda e: sum(sum(G8 ** i * e[i][2] for i in range(t, len(e))) * ex.score(ZERO, s, a) for t, (s, a, _) in enumerate(e)))[0]
    b = moments(ZERO, lambda e: sum((sum(G8 ** i * e[i][2] for i in range(t, len(e))) - V[s]) * ex.score(ZERO, s, a) for t, (s, a, _) in enumerate(e)))
    print(f'  Psi of (3.49): {r(mc)}; Psi of (3.50): {r(b[0])} with total variance {b[1].sum():.3f} against {DATA["est"]["baseline"]["tot"]} when V is multiplied by gamma^t too')
    assert np.allclose(mc, g) and np.allclose(b[0], g)
    # is the undiscounted-state version the gradient of anything? Its Jacobian would have to be symmetric.
    h = 1e-4
    field = lambda t: with_critic(t, ex.values(t)[0], 0.0, False)[0]
    t0 = np.array([0.5, -0.5, 0.3])
    Jm = np.array([(field(t0 + h * e) - field(t0 - h * e)) / (2 * h) for e in np.eye(3)])
    Jd = np.array([(ex.policy_gradient(t0 + h * e) - ex.policy_gradient(t0 - h * e)) / (2 * h) for e in np.eye(3)])
    print(f'  asymmetry of the Jacobian at theta = (0.5, -0.5, 0.3): {np.abs(Jm - Jm.T).max():.4f} without gamma^t, {np.abs(Jd - Jd.T).max():.1e} with it')
    assert np.abs(Jm - Jm.T).max() > 1e-3 and np.abs(Jd - Jd.T).max() < 1e-6
    DATA['disc'] = dict(without=r(with_critic(ZERO, V, 0.0, False)[0]))


def algorithm_7():
    section('3.2.2 Algorithm 7 on the MDP: 20 runs, 200 batches of 16 episodes, plain SGD with step size 1, lambda = 0.9')
    for c_ent in (0.0, 0.01, 0.3):
        J = []
        for seed in range(20):
            net = ex.TableNet()
            th = ex.actor_critic_gae(net, torch.optim.SGD(net.parameters(), lr=1.0), 200, 16, G8, 0.9, np.random.default_rng(100 + seed), c_ent=c_ent)
            J.append(ex.values(th)[0][0])
        J = np.array(J)
        print(f'  entropy weight {c_ent:<4}: exact J of the final stochastic policy {J.mean():.3f} (se {J.std(ddof=1) / 20 ** 0.5:.3f}), smallest {J.min():.3f}; best possible {JSTAR}')
        DATA.setdefault('alg7', []).append([c_ent, r(J.mean(), 3), r(J.std(ddof=1) / 20 ** 0.5, 3)])


# ---------------------------------------------------------------- 3.2.4
def natural():
    section('3.2.4 natural gradient')
    kl = lambda d, s: d * d / (2 * s * s)
    print(f'  area shared by two Gaussians with means 1 apart: {1 - math.erf(0.5 / 0.5 / 2 ** 0.5):.3f} for sigma 0.5, {1 - math.erf(0.5 / 2 / 2 ** 0.5):.3f} for sigma 2')
    print(f'  two Gaussians whose means differ by 1: KL = {kl(1, 0.5):.3f} at sigma 0.5, {kl(1, 2):.3f} at sigma 2')
    sig = lambda x: 1 / (1 + np.exp(-x))
    bern = lambda p, q: p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
    for t in (0.0, 4.0):
        p, q = sig(t), sig(t + 1)
        print(f'  softmax with log-odds {t:.0f} -> {t + 1:.0f}: probability {p:.4f} -> {q:.4f}, KL {bern(p, q):.5f}, half F d^2 = {p * (1 - p) / 2:.5f}')
    F, g = ex.fisher(ZERO), ex.policy_gradient(ZERO)
    print(f'  at theta = 0: F diagonal {r(np.diag(F))}, g {r(g)}, F^-1 g {r(np.linalg.solve(F, g))}')
    start = np.array([3.0, 3.0, -3.0])
    g0, F0 = ex.policy_gradient(start), ex.fisher(start)
    V0, Q0 = ex.values(start)
    pi0 = ex.policy(start)
    print(f'  bad start theta = (3, 3, -3): chance of the better action {r([pi0[0, 0], pi0[1, 0], pi0[2, 1]])}, J = {V0[0]:.4f}')
    print(f'     rho {r(ex.visitation(start))}, g {r(g0)}, F diagonal {r(np.diag(F0))}, F^-1 g {r(np.linalg.solve(F0, g0))}, Q gaps {r(Q0[:, 1] - Q0[:, 0])}')
    assert np.allclose(np.linalg.solve(F0, g0), Q0[:, 1] - Q0[:, 0])
    eps = 0.01
    first = {}
    for nm, d in (('plain', g0), ('natural', np.linalg.solve(F0, g0))):
        d = ex.step_of_size(d, F0, eps)
        t = start + d
        real = float(sum(ex.visitation(start)[s] * bern(pi0[s, 1], ex.policy(t)[s, 1]) for s in range(3)))
        share = np.diag(F0) * d ** 2 / eps
        print(f'     share of the step size d^T F d spent on s0, s1, s2 by the {nm} direction: {r(share, 3)}')
        first[nm] = dict(d=r(d, 3), gain=r(J_of(t) - V0[0], 4), lin=r(g0 @ d, 4))
        print(f'  first step of size d^T F d = {eps}, {nm}: {r(d)}, predicted gain g^T d {g0 @ d:.4f}, real gain {J_of(t) - V0[0]:.4f}, exact weighted KL {real:.5f} against eps/2 = {eps / 2}')

    def ascend(nm, eta, t, goal=5.9, limit=100000):
        """Exact gradient ascent with a fixed step size. Returns the J curve up to the first value above the goal."""
        t, J = np.array(t, float), [float(J_of(t))]
        while J[-1] <= goal and len(J) <= limit:
            g = ex.policy_gradient(t)
            t = t + eta * (g if nm == 'plain' else np.linalg.solve(ex.fisher(t), g))
            J.append(float(J_of(t)))
        return J
    race = {}
    for nm in ('plain', 'natural'):
        # the smallest step size that passes J = 5.9 within 40 steps from theta = 0, by bisection
        lo, hi = 0.0, 50.0 if nm == 'plain' else 2.0
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if len(ascend(nm, mid, ZERO, limit=60)) - 1 <= 40 else (mid, hi)
        curves = {k: ascend(nm, hi, np.array([1, 1, -1]) * k) for k in (0.0, 3.0, 6.0)}
        counts = {k: len(c) - 1 for k, c in curves.items()}
        print(f'  {nm:8s} fixed step size {hi:.4f}: steps until J > 5.9 from theta = 0, (3, 3, -3), (6, 6, -6): {list(counts.values())}')
        assert counts[0.0] == 40
        race[nm] = dict(eta=r(hi, 3), counts=list(counts.values()), J0=r(curves[0.0], 3), J3=r(curves[3.0], 3))
    DATA['nat'] = dict(first=first, race=race, g=r(g0), F=r(np.diag(F0)), nat=r(np.linalg.solve(F0, g0), 6), J0=r(V0[0], 3), rho=r(ex.visitation(start), 3), good=r([pi0[0, 0], pi0[1, 0], pi0[2, 1]], 3))

    section('3.2.4 the constants of (3.55), (3.61), (3.62) and (3.67), (3.68)')
    rng = np.random.default_rng(8)
    A = rng.normal(size=(4, 4))
    F, g = A @ A.T + np.eye(4), rng.normal(size=4)
    for m in (0.5, 2.0):
        d = -np.linalg.solve(F, g) / (2 * m)
        print(f'  multiplier {m}: gradient of (3.61) at -F^-1 g / (2 m) has length {np.abs(g + 2 * m * F @ d).max():.1e}; at -m F^-1 g it is {np.linalg.norm(g - 2 * m * m * g):.3f} (|g| = {np.linalg.norm(g):.3f})')
        assert np.allclose(g + 2 * m * F @ d, 0, atol=1e-10)
    for eps in (0.01, 0.04):
        d = -np.sqrt(eps) * g / np.linalg.norm(g)
        ang = rng.normal(size=(200000, 4))
        ang *= np.sqrt(eps) / np.linalg.norm(ang, axis=1)[:, None]
        assert (ang @ g).min() >= d @ g - 1e-12
        print(f'  minimise g^T d with |d|^2 <= {eps}: step size {np.sqrt(eps) / np.linalg.norm(g):.4f}')
    # (3.67), (3.68): exact expectations at theta = 0, uncentred
    pi, rho, (V, Q) = ex.policy(ZERO), ex.visitation(ZERO), ex.values(ZERO)
    for c in (1.0, 10.0):
        Adv = c * (Q - V[:3, None])
        gk = sum(rho[s] * pi[s, a] * Adv[s, a] * ex.score(ZERO, s, a) for s in range(3) for a in (0, 1))
        Fk = sum(rho[s] * pi[s, a] * Adv[s, a] ** 2 * np.outer(ex.score(ZERO, s, a), ex.score(ZERO, s, a)) for s in range(3) for a in (0, 1))
        print(f'  rewards times {c:g}: F^-1 g with the F of (3.68) = {r(np.linalg.solve(Fk, gk))}, with the Fisher matrix = {r(np.linalg.solve(ex.fisher(ZERO), gk))}')
    # the minus sign of delta = - eta F^-1 g with g as defined in (3.67)
    d = 0.1 * np.linalg.solve(ex.fisher(ZERO), ex.policy_gradient(ZERO))
    print(f'  J at theta = 0: {ex.values(ZERO)[0][0]:.4f}; after + 0.1 F^-1 g: {ex.values(d)[0][0]:.4f}; after - 0.1 F^-1 g: {ex.values(-d)[0][0]:.4f}')
    # compatible critic: least squares of Q on the scores gives the natural gradient (weighted by rho pi)
    rows = [(np.sqrt(rho[s] * pi[s, a]) * ex.score(ZERO, s, a), np.sqrt(rho[s] * pi[s, a]) * (Q[s, a] - V[s])) for s in range(3) for a in (0, 1)]
    w = np.linalg.lstsq(np.array([x for x, _ in rows]), np.array([y for _, y in rows]), rcond=None)[0]
    print(f'  least-squares fit of the advantage on the scores: w = {r(w)} = F^-1 g')
    assert np.allclose(w, [-1.16, -2, 1])


# ---------------------------------------------------------------- 3.2.6
def deterministic():
    section("3.2.6 deterministic policy gradient: s' = s + a, reward -(s^2 + a^2), gamma = 0.9, a = -k s")
    k = np.linspace(0, 1, 200001)
    P = ex.cost_to_go(k)
    kstar, Pstar = k[P.argmin()], P.min()
    print(f'  best k = {kstar:.4f}, P = {Pstar:.4f}; root of 0.9 P^2 - 0.8 P - 1 = 0: {(0.8 + np.sqrt(0.64 + 3.6)) / 1.8:.4f}, 0.9 P/(1 + 0.9 P) = {0.9 * Pstar / (1 + 0.9 * Pstar):.4f}')
    # V = -P s^2 against a rollout
    for kk in (0.2, kstar):
        s, tot = 1.0, 0.0
        for t in range(400):
            tot += 0.9 ** t * -(s * s + (kk * s) ** 2)
            s *= 1 - kk
        assert np.isclose(tot, -ex.cost_to_go(kk))
    P2, s = ex.cost_to_go(0.2), 1.0
    a = -0.2
    dq = -2 * a - 1.8 * P2 * (s + a)
    print(f'  k = 0.2, s = 1: P = {P2:.4f}, action {a}, Q = {-(s * s + a * a) - 0.9 * P2 * (s + a) ** 2:.4f}, dQ/da = {dq:.4f}, dmu/dk = {-s}, product {-s * dq:.4f}')
    amax = -0.9 * P2 / (1 + 0.9 * P2)
    print(f'     Q(1, a) is largest at a = {amax:.4f}, where it is {-(1 + amax ** 2) - 0.9 * P2 * (1 + amax) ** 2:.4f}')
    h = 1e-5
    for kk in (0.2, 0.5, 0.9):
        fd = -(ex.cost_to_go(kk + h) - ex.cost_to_go(kk - h)) / (2 * h)
        print(f'  k = {kk}: theorem (3.71) {ex.dpg(kk, [1.0]):.5f}, finite difference of J {fd:.5f}')
        assert np.isclose(ex.dpg(kk, [1.0]), fd, rtol=1e-5)
    kk, path = 0.2, [0.2]
    for _ in range(12):
        kk += 0.05 * ex.dpg(kk, [1.0])
        path.append(kk)
    print('  gradient ascent from 0.2 with step 0.05:', r(path, 3))
    # off-policy: states from a behaviour controller, (3.73) with the exact critic of the current controller
    kk = 0.2
    states = np.random.default_rng(9).normal(0, 1, 1000)
    for _ in range(60):
        slope = 2 * kk * states - 1.8 * ex.cost_to_go(kk) * (1 - kk) * states
        kk += 0.1 * np.mean(-states * slope)
    print(f'  (3.73) with 1,000 states from somebody else and the exact critic: k -> {kk:.4f}')
    assert abs(kk - kstar) < 1e-3

    section('3.2.6 score-function estimate against the deterministic gradient, one state s = 1, k = 0.2, exact critic')
    c, q0 = 1 + 0.9 * P2, -(s * s + a * a) - 0.9 * P2 * (s + a) ** 2
    gk = -s * dq
    rng, rows = np.random.default_rng(10), []
    for sg in (1.0, 0.5, 0.2, 0.1, 0.05):
        x = rng.normal(size=400000)
        q = -(1 + (a + sg * x) ** 2) - 0.9 * P2 * (s + a + sg * x) ** 2
        plain, base = -s * x / sg * q, -s * x / sg * (q - q0)
        v = [plain.var(ddof=1), base.var(ddof=1)]
        # exact: with q - q0 = A sg x - c sg^2 x^2, A = -gk. var base = 2 A^2 + 15 c^2 sg^2; plain adds the baseline terms
        exact_b = 2 * gk ** 2 + 15 * c ** 2 * sg ** 2
        exact_p = exact_b + q0 ** 2 / sg ** 2 - 6 * q0 * c
        rows.append([sg, exact_p, exact_b])
        print(f'  sigma {sg:<5} mean {plain.mean():.3f} (se {np.sqrt(v[0] / 400000):.3f}) and {base.mean():.3f} (se {np.sqrt(v[1] / 400000):.3f}), exact {gk:.4f}; variance without baseline {v[0]:.1f} (exact {exact_p:.1f}), with baseline {v[1]:.2f} (exact {exact_b:.2f})')
        assert abs(plain.mean() - gk) < 4 * np.sqrt(v[0] / 400000) and abs(base.mean() - gk) < 4 * np.sqrt(v[1] / 400000)
        assert abs(v[0] / exact_p - 1) < 0.03 and abs(v[1] / exact_b - 1) < 0.05
    DATA['dpg'] = dict(k=r(kstar, 3), P=r(Pstar, 3), P2=r(P2, 3), dq=r(-gk, 3), q0=r(q0, 3), amax=r(amax, 3), path=r(path, 3), var=[r(x, 2) for x in rows], curve=r(ex.cost_to_go(np.linspace(0.1, 1, 91)), 4))


def twin_critics():
    section('3.2.6.3 an actor that climbs a noisy critic: truth Q(a) = -a^2 on [-2, 2], smooth random errors with standard deviation 0.5')
    rng = np.random.default_rng(11)
    grid = np.linspace(-2, 2, 161)
    K = 0.25 * np.exp(-0.5 * ((grid[:, None] - grid[None]) / 0.3) ** 2) + 1e-9 * np.eye(161)
    L = np.linalg.cholesky(K)
    n = 4000
    E1, E2 = (L @ rng.normal(size=(161, n))).T, (L @ rng.normal(size=(161, n))).T
    Q = -grid ** 2
    q1, q2 = Q + E1, Q + E2
    j = q1.argmax(1)
    i = np.arange(n)
    noise = np.clip(rng.normal(0, 0.2, (200,)), -0.5, 0.5)
    jj = np.clip(np.round((np.clip(grid[j][:, None] + noise[None], -2, 2) + 2) / 0.025).astype(int), 0, 160)
    mn = np.minimum(q1, q2)
    res = dict(one=q1[i, j] - Q[j], two=mn[i, j] - Q[j], smooth=q1[i[:, None], jj].mean(1) - Q[jj].mean(1), both=mn[i[:, None], jj].mean(1) - Q[jj].mean(1), loss=-Q[j])
    for nm, x in res.items():
        print(f'  {nm:7s} mean {x.mean():+.3f} (se {x.std(ddof=1) / n ** 0.5:.3f})')
    e = next(k for k in range(n) if 0.6 < abs(grid[j[k]]) < 1.1 and q1[k, j[k]] - Q[j[k]] > 0.7 and q2[k, j[k]] < q1[k, j[k]] - 0.5)
    a = j[e]
    print(f'  drawn example, pair {e}, the first with an actor 0.6 to 1.1 from the optimum, an error above 0.7 and critics 0.5 apart there: a = {grid[a]:.3f}, critic 1 says {q1[e, a]:.3f}, critic 2 {q2[e, a]:.3f}, truth {Q[a]:.3f}')
    DATA['twin'] = dict(grid=r(grid[::2], 3), q1=r(q1[e][::2], 3), q2=r(q2[e][::2], 3), a=r(grid[a], 3), v1=r(q1[e, a], 2), v2=r(q2[e, a], 2), v=r(Q[a], 2), n=n, pair=e,
                        **{k: [r(x.mean(), 5), r(x.std(ddof=1) / n ** 0.5, 3)] for k, x in res.items()})


def td3():
    section('3.2.6 trained networks (ch03a_train.py): eleven batches of 40 runs, 3,000 environment steps, graded by the final actor without noise')
    import ch03a_train as tr
    D = json.loads(tr.OUT.read_text())
    k, P = tr.optimum()
    assert np.isclose(k, D['k']) and np.isclose(P, D['P'])
    vstar = float(-P * (tr.STARTS ** 2).mean())
    print(f'  k* = {k:.4f}; value of the best controller, mean over 31 starts in [-1.5, 1.5]: {vstar:.3f}; seeds {D["seeds"]}; training took {D["wall_seconds"]} s')
    worst = float(tr.true_value(lambda s: torch.full_like(s, 2.0), tr.STARTS).mean())
    print(f'  the controller a = 2 in every state is worth {worst:.0f}, a loss of {vstar - worst:.0f}')
    DATA['td3'] = dict(marks=D['marks'], vstar=r(vstar, 2), worst=r(worst, 0), seeds=D['seeds'])
    final = {}
    for kind in ('ddpg', 'td3', 'printed'):
        g, b = np.array(D[kind]['gap']), np.array(D[kind]['bias'])
        n, parts = g.shape[1], g[-1].reshape(-1, D['runs_per_seed'])
        final[kind] = g[-1]
        print(f'  {kind:8s} {n} runs. Loss against the best controller at steps {D["marks"]}: median {r(np.median(g, 1), 3)}')
        print(f'           at the end: quartiles {r(np.quantile(g[-1], [0.25, 0.75]), 3)}, mean {g[-1].mean():.3f} (se {g[-1].std(ddof=1) / n ** 0.5:.3f}); median of each batch of 40 {r(np.median(parts, 1), 3)}')
        print(f'           runs with a loss above 1 at the marks: {(g > 1).sum(1).tolist()}; in each batch at the end: {(parts > 1).sum(1).tolist()}; above 0.5 / 2 / 1000 at the end: {(g[-1] > 0.5).sum()} / {(g[-1] > 2).sum()} / {(g[-1] > 1000).sum()}')
        print(f'           critic minus true value at the end: mean {b[-1].mean():+.3f} (se {b[-1].std(ddof=1) / n ** 0.5:.3f}), positive in {(b[-1] > 0).sum()} runs')
        DATA['td3'][kind] = dict(n=n, med=r(np.median(g, 1), 3), bad=(g > 1).sum(1).tolist(), away=int((g[-1] > 1000).sum()))
    m = D['runs_per_seed']
    same = np.concatenate([final['td3'][m * i:m * i + m] for i, q in enumerate(D['seeds']) if q in D['printed_seeds']])
    print(f'  TD3 on the {len(same)} runs with the seeds of the printed objective: median {np.median(same):.3f}, largest loss {same.max():.1f}')
    x, y = final['ddpg'], final['td3']
    n, d = len(x), x - y
    print(f'  paired by run, loss of DDPG minus loss of TD3 at the end: {d.mean():.3f} (se {d.std(ddof=1) / n ** 0.5:.3f}), positive in {(d > 0).sum()} of {n}')
    one, other = int(((x > 1) & (y <= 1)).sum()), int(((y > 1) & (x <= 1)).sum())
    print(f'  loss above 1: only DDPG {one}, only TD3 {other}, both {int(((x > 1) & (y > 1)).sum())}; difference of the shares {(one - other) / n:.3f} (se {((one + other - (one - other) ** 2 / n) / n ** 2) ** 0.5:.3f})')
    pick = np.random.default_rng(9).integers(0, n, (4000, n))
    lo, hi = np.quantile(np.median(x[pick], 1) - np.median(y[pick], 1), [0.025, 0.975])
    print(f'  difference of the medians {np.median(x) - np.median(y):.3f}, 95 percent bootstrap interval {lo:.3f} to {hi:.3f}')
    torch.set_num_threads(4)
    seed = D['seeds'][0]
    again = np.array(tr.train('td3', m, 100, seed, [100])['gap'][0])
    diff = np.abs(again - np.array(D['td3']['gap'][0][:m])) / np.array(D['td3']['gap'][0][:m])
    print(f'  rerun of the first 100 steps of TD3, seed {seed}: median relative difference of the losses {np.median(diff):.1e}')
    assert np.median(diff) < 0.05


# ---------------------------------------------------------------- self-checks
def self_checks():
    section('3.1.3 one episode of REINFORCE by hand')
    G2 = 6.0; G1 = G8 * G2; G0 = 3 + G8 * G1
    print(f'  returns {G0:.2f}, {G1:.2f}, {G2:.2f}; update with eta 0.1: {[round(0.1 * x, 4) for x in (-0.5 * G0, 0.5 * G8 * G1, 0.5 * G8 ** 2 * G2)]}; minus V: {[round(0.1 * x, 4) for x in (-0.5 * (G0 - 4.7), 0.5 * G8 * (G1 - 3), 0.5 * G8 ** 2 * (G2 - 2.5))]}')
    sig = lambda x: 1 / (1 + np.exp(-x))
    print(f'  chances of the actions taken after the update: {sig(0.342):.3f}, {sig(0.192):.3f}, {sig(0.192):.3f}')

    section('self-check: reward-to-go can raise the variance')
    rows = {'total': [], 'to go': []}
    for a0, a1 in itertools.product((0, 1), repeat=2):
        rew = [-10.0, 10.0 + a1]
        f = [a0 - 0.5, a1 - 0.5]
        rows['total'].append([f[0] * sum(rew), f[1] * sum(rew)])
        rows['to go'].append([f[0] * sum(rew), f[1] * rew[1]])
    for nm, x in rows.items():
        x = np.array(x)
        print(f'  {nm}: mean {x.mean(0)}, variance {x.var(0)}')
    y = np.array([[(a0 - 0.5) * (a1 - 0.5), (a1 - 0.5) * (10.0 + a1 - 10.5)] for a0, a1 in itertools.product((0, 1), repeat=2)])
    print(f'  to go with the baseline V = (0.5, 10.5): mean {y.mean(0)}, variance {y.var(0)}')

    section('self-check: gamma = 0.5')
    ex.GAMMA = 0.5
    V, Q = ex.values(ZERO)
    print(f'  V {r(V[:3], 6)}, Q {r(Q, 6)}, rho {r(ex.visitation(ZERO), 6)}, gradient {r(ex.policy_gradient(ZERO), 6)}')
    visits = DATA['visit']['at']
    n = np.array(visits)[:, :3].sum(0)
    print(f'  without gamma^t the weights are the plain visits {r(n)}: {r(n * 0.25 * (Q[:, 1] - Q[:, 0]), 6)}')
    ex.GAMMA = G8

    section('self-check: the missing stop-gradient (policy frozen at one half)')
    net = ex.TableNet()
    S = [(s, a, p * 0.5, x, s2) for s in range(3) for a in (0, 1) for p, x, s2 in ex.STEP[s][a]]
    for fixed in (False, True):
        net = ex.TableNet()
        for _ in range(4000):                                    # expected gradient: every outcome weighted by its chance, state by state
            total = 0
            for s, a, p, x, s2 in S:
                v_next = net.value[s2:s2 + 1] if s2 < 3 else torch.zeros(1, dtype=torch.float64)
                done = torch.tensor([float(s2 == 3)], dtype=torch.float64)
                args = (torch.tensor([s]), torch.tensor([a]), torch.tensor([x], dtype=torch.float64), v_next, done)
                if fixed:
                    y = (args[2] + G8 * (1 - done) * v_next).detach()
                    total = total + p * ex.actor_critic_loss(net, args[0], args[1], y - net.value[s:s + 1], y, c_ent=0.0)
                else:
                    total = total + p * ex.critic_step(net, *args)
            net.zero_grad()
            total.backward()
            with torch.no_grad():
                net.value -= 0.5 * net.value.grad
            if net.value.grad.abs().max() < 1e-10:
                break
        w = net.value.detach().numpy()
        gap1 = G8 * w[2] - 4
        print(f'  {"repaired" if fixed else "as written"}: critic settles at {r(w)}; gap of the actions at s1 judged by it {gap1:.3f} (truth -2)')
    H = np.log(2)
    w2 = 2.5 + H; w1 = 2 + 0.4 * w2 + H; w0 = 2.5 + 0.4 * (w1 + w2) + H
    print(f'  by hand, value plus entropy ln 2 = {H:.4f} at every decision: {w0:.4f}, {w1:.4f}, {w2:.4f}')

    section('self-check: the matrix of (3.68) at theta = 0 gives 4 / gap')
    print('  4 / gap =', r(4 / np.array([-1.16, -2.0, 1.0])))


def main():
    np.set_printoptions(suppress=True)
    np.seterr(over='ignore')                                # diverging settings push log-odds past exp's range; the probability is then exactly 0 or 1
    the_mdp(); triangle(); estimators(); bandit(); visitation(); learning(); critic_error(); dial(); discount_conventions(); algorithm_7()
    natural(); deterministic(); twin_critics(); td3(); self_checks()
    out = BOOK / 'assets' / 'ch03a-data.js'
    out.write_text('/* Written by checks/ch03a_checks.py. Do not edit. */\nwindow.CH03A = ' + json.dumps(DATA, separators=(',', ':')) + ';\n')
    print('\nall checks pass; wrote assets/ch03a-data.js')


if __name__ == '__main__':
    main()
