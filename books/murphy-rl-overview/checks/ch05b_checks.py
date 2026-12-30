"""Every number on the "Multi-Agent RL Algorithms" page (Chapter 5, Section 5.3).

    .venv/bin/python books/murphy-rl-overview/checks/ch05b_checks.py > books/murphy-rl-overview/data/ch05b-checks-2026-12-22.txt

Writes assets/ch05b-data.js (window.CH05B) for the scenes and widgets. Seeded and deterministic; about a minute on a laptop.
The repeated training runs are in checks/ch05b_train.py, saved in data/ch05b-runs-2026-12-22.json and spot-checked here.
"""
import json
import sys
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, fsolve

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / 'code'))
import ch05b_examples as ex  # noqa: E402

DATA = {}
SETUPS = json.loads((BOOK / 'data' / 'ch05b-setups-2026-12-22.json').read_text())['counts']  # ch05b_train.py setups
RUNS = json.loads((BOOK / 'data' / 'ch05b-runs-2026-12-22.json').read_text())
KUHN = ex.kuhn()


def section(title):
    print(f'\n== {title}')


def r(x, k=4):
    return (np.round(np.asarray(x, float), k) + 0.0).tolist()


def fine(top, n=61):
    """Whole numbers from 1 to top, evenly spread on a log axis: curves are drawn through these."""
    return tuple(int(k) for k in np.unique(np.round(np.geomspace(1, top, n))))


def mse(x):
    x = np.asarray(x, float)
    return x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x))


def two(p):
    return np.array([p, 1 - p])


def frac(v):
    return str(Fr(float(v)).limit_denominator(2000))


# ---------------------------------------------------------------- 5.3.1 and 5.3.2
def moving_target():
    section('team game: A,A pays 8, one alone on A costs 12, the rest 0; the other agent plays A with x')
    M = ex.penalty_game()
    for x in (0, 1 / 3, 3 / 8, 0.5, 1):
        v = M @ np.array([x, (1 - x) / 2, (1 - x) / 2])
        print(f'  x = {x:.3f}: value of A {v[0]:+.3f}, of B {v[1]:+.3f}, of C {v[2]:+.3f}')
    assert np.isclose(20 * 3 / 8 - 12, -12 * 3 / 8)
    print('  joint table for n agents with 3 actions:', {n: 3 ** n for n in (2, 5, 10)}, 'separate tables:', {n: 3 * n for n in (2, 5, 10)})
    # both learn by exact softmax policy gradients (step 0.05) from several common starting probabilities of A
    paths = {}
    for x0 in (1 / 3, 0.36, 0.39, 0.45):
        th = np.log(np.array([x0, (1 - x0) / 2, (1 - x0) / 2]))
        p = ex.softmax(th)
        out = [p[0]]
        for _ in range(400):
            q = M @ p
            th = th + 0.05 * p * (q - p @ q)
            p = ex.softmax(th)
            out.append(p[0])
        paths[round(x0, 3)] = r(out[::5], 4)
        print(f'  both learn from x = {x0:.3f}: P(A) after 100 steps {out[100]:.3f}, after 400 {out[400]:.3f}')
    DATA['target'] = paths


def iql():
    section('Algorithm 18, two-step game: value agent 1 learns for entering B, against 1 + 7 (1 - eps/2); 20 seeds, two batches')
    rows = []
    for e in (1.0, 0.5, 0.3, 0.1):
        v = [np.array(RUNS['iql'][f'{e}, batch {b}']) for b in (0, 1)]
        exact = 1 + 7 * (1 - e / 2)
        a, b = mse(v[0]), mse(v[1])
        print(f'  eps {e}: exact {exact:.2f}; learned {a[0][0]:.3f} (se {a[1][0]:.3f}), {b[0][0]:.3f} (se {b[1][0]:.3f}); runs in which the greedy team earns 8: '
              f'{int((v[0][:, 1] == 8).sum())}, {int((v[1][:, 1] == 8).sum())} of 20')
        assert abs(np.r_[v[0][:, 0], v[1][:, 0]].mean() - exact) < 0.15
        rows.append([e, exact, float(a[0][0]), float(a[1][0]), float(b[0][0]), float(b[1][0]), int((v[0][:, 1] == 8).sum()), int((v[1][:, 1] == 8).sum())])
    print('  threshold: 1 + 7 (1 - eps/2) = 7 at eps =', Fr(2, 7), '=', round(2 / 7, 4))
    Q = ex.independent_q(1.0, 20000, np.random.default_rng(0))
    assert np.isclose(Q[0][0, 1], RUNS['iql']['1.0, batch 0'][0][0])
    DATA['iql'] = r(rows)

    section('Algorithm 19, two-step game: 6000 updates, actor step 0.05, 40 seeds, two batches')
    DATA['maa2c'] = {}
    for c, K in ((0.05, 32), (0.05, 256), (2.0, 32), (2.0, 256)):
        v = [np.array(RUNS['maa2c'][f'critic {c}, K {K}, batch {b}']) for b in (0, 1)]
        n = [int((w[:, 0] > 0.5).sum()) for w in v]
        print(f'  critic step {c}, K = {K}: runs with P(game B) > 0.5: {n[0]}, {n[1]} of 40; mean J {mse(v[0])[0][1]:.3f} (se {mse(v[0])[1][1]:.3f}), {mse(v[1])[0][1]:.3f} (se {mse(v[1])[1][1]:.3f})')
        DATA['maa2c'][f'{c},{K}'] = n
    pi, _ = ex.maa2c(6000, np.random.default_rng(0), 32, 0.05, 2.0)
    assert np.isclose(pi[0, 0, 1], RUNS['maa2c']['critic 2.0, K 32, batch 0'][0][0])

    def exact_climb(b0, steps=4000, lr=0.1):                 # exact gradient of J for all logits, state 2 starts uniform
        z = np.array([np.log(b0 / (1 - b0)), 0.0, 0.0])      # log-odds: enter B; B for agent 1; B for agent 2 in game B
        for _ in range(steps):
            e, p, q = 1 / (1 + np.exp(-z))
            v = p * (1 - q) + q * (1 - p) + 8 * p * q
            z = z + lr * np.array([e * (1 - e) * (v - 7), e * p * (1 - p) * (1 + 6 * q), e * q * (1 - q) * (1 + 6 * p)])
        return 1 / (1 + np.exp(-z[0]))
    b = brentq(lambda b: exact_climb(b) - 0.5, 0.3, 0.95, xtol=1e-4)
    print(f'  exact gradient ascent from uniform play in game B: P(enter B) goes from 0.5 to {exact_climb(0.5):.4f}; it needs a start above {b:.3f} to end in B')
    DATA['maa2c']['start'] = round(b, 3)
    # Monte Carlo mean of the MAA2C actor step at the uniform policy with the exact critic equals the gradient of J
    V = np.array([0.5 * 7 + 0.5 * 2.5, 7, 2.5])
    g = sum(0.25 * ([V[1], V[2]][a1] - V[0]) * (np.eye(2)[a1] - 0.5) for a1 in (0, 1) for _ in (0, 1))
    h = 1e-6
    J = lambda z: 7 * (1 - 1 / (1 + np.exp(-z))) + 2.5 / (1 + np.exp(-z))
    print(f'  (5.39) with (5.40) at the start state: {r(g)}; finite difference for the logit of B {(J(h) - J(-h)) / 2 / h:.4f}')
    assert np.isclose(g[1], (J(h) - J(-h)) / 2 / h, atol=1e-6)


def pennies():
    section('matching pennies, gradient ascent (5.44)')
    P = ex.PENNIES
    k = 0.05
    path = ex.learn(P, 0.7, 0.5, 20000, k)
    rad = np.hypot(*(path - 0.5).T)
    wall = int(np.argmax(((path == 0) | (path == 1)).any(1)))
    print(f'  step {k}: growth per step sqrt(1 + 16 k^2) = {np.sqrt(1 + 16 * k * k):.5f}, measured {rad[1] / rad[0]:.5f}; angle per step atan(4k) = {np.arctan(4 * k):.5f} rad, '
          f'a turn takes {2 * np.pi / np.arctan(4 * k):.1f} steps, growth per turn {(1 + 16 * k * k) ** (np.pi / np.arctan(4 * k)):.3f}')
    print(f'  start (0.7, 0.5): first touches the border at step {wall}; predicted from radius 0.2 to 0.5: {np.log(2.5) / np.log(np.sqrt(1 + 16 * k * k)):.1f} steps')
    late = path[10000:]
    print(f'  steps 10000 to 20000: P(heads) of player 1 between {late[:, 0].min():.3f} and {late[:, 0].max():.3f}; current exploitability mean '
          f'{np.mean([ex.exploitability(P, two(a), two(b)) for a, b in late]):.3f}')
    marks = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 20000]
    ae = [ex.exploitability(P, two(path[:n, 0].mean()), two(path[:n, 1].mean())) for n in marks]
    ce = [ex.exploitability(P, two(path[n - 1, 0]), two(path[n - 1, 1])) for n in marks]
    many = fine(20000)
    aa = [ex.exploitability(P, two(path[:n, 0].mean()), two(path[:n, 1].mean())) for n in many]
    cc = [ex.exploitability(P, two(path[n - 1, 0]), two(path[n - 1, 1])) for n in many]
    print('  exploitability of the average', dict(zip(marks, r(ae, 5))))
    print('  exploitability of the current', dict(zip(marks, r(ce, 3))))
    for kk in (0.1, 0.05, 0.01, 0.001):
        n = np.log(2.5) / np.log(np.sqrt(1 + 16 * kk * kk))
        print(f'  step {kk}: from radius 0.2 to the border {n:.0f} steps, {n * np.arctan(4 * kk) / 2 / np.pi:.2f} turns')
    section('constant steps: where does the average of gradient ascent settle? start (0.8, 0.5)')
    for name, A in (('pennies', ex.PENNIES), ('biased pennies', ex.SKEWED)):
        for k in (0.01, 0.05, 0.1):
            q = ex.learn(A, 0.8, 0.5, 100000, k)
            q = np.cumsum(q, 0) / np.arange(1, len(q) + 1)[:, None]
            e = [ex.exploitability(A, two(q[t][0]), two(q[t][1])) for t in (400, 10000, 100000)]
            print(f'  {name}, step {k}: exploitability of the average after 400, 10000, 100000 updates {r(e)}, average policies {r(q[-1], 3)}')
            assert (e[-1] > 0.2 * k) == (name == 'biased pennies')
    section('WoLF, small rate half of the large one')
    out = {}
    for kk in (0.05, 0.01, 0.001):
        w = ex.learn(P, 0.7, 0.5, int(3 * 2 * np.pi / 4 / kk / 0.7), kk, 'wolf', 0.5, 0.5, 0.5)
        d = w - 0.5
        rr = np.hypot(*d.T)
        cross = [i for i in range(1, len(d)) if (d[i] * d[i - 1] < 0).any() or ((d[i] == 0).any() and i > 1)]
        out[kk] = rr[cross[:8]]
        print(f'  step {kk}: distance at the first quarter turns {r(rr[cross[:6]])}; one full turn multiplies by {rr[cross[4]] / rr[cross[0]]:.3f}')
    print('  theory for small steps: a factor sqrt(1/2) = 0.7071 per quarter, 1/4 per turn')
    assert abs(out[0.001][4] / out[0.001][0] - 0.25) < 0.01
    w = ex.learn(P, 0.7, 0.5, 300, k, 'wolf', 0.5, 0.5, 0.5)
    m = ex.matrix_mmd(P, 0.7, 0.5, 300, lambda k: 0.2, lambda k: 0.1)
    m0 = ex.matrix_mmd(P, 0.7, 0.5, 300, lambda k: 0.0, lambda k: 0.1)
    for name, q in (('WoLF, step 0.05', w), ('magnet, alpha 0.2, eta 0.1', m), ('no magnet, eta 0.1', m0)):
        e = [ex.exploitability(P, two(a), two(b)) for a, b in q]
        print(f'  {name}: exploitability of the current policies at 0, 50, 100, 200, 300: {r([e[i] for i in (0, 50, 100, 200, 300)])}')
    DATA['pennies'] = dict(path=r(path[:401]), wolf=r(w), magnet=r(m), mirror=r(m0), marks=many, avg=r(aa, 5), cur=r(cc, 4), wall=wall)


# ---------------------------------------------------------------- 5.3.4
def decomposition():
    section('two-step game: sum and monotone mix')
    B, U = ex.TWO_STEP[2], np.ones((2, 2)) / 4
    add = ex.additive_fit(B, U)
    print('  additive fit of game B', r(add), 'max', add.max(), '; game A fits exactly at 7, so VDN enters A')
    loss, top, F = ex.monotone_fit(B, U)
    print('  monotone fit of game B', r(F), 'error', round(loss, 12), 'greedy', top)
    assert np.allclose(add, [[-1.5, 2.5], [2.5, 6.5]]) and np.allclose(F, B)
    for b in (0, 1):
        m = RUNS['mixing'][f'batch {b}']
        for k in ('two-step, sum, lr 0.01', 'two-step, sum, lr 0.03', 'two-step, mixing, lr 0.03', 'two-step, mixing, lr 0.01'):
            print(f'  trained, batch {b}, {k}: enters B in {m[k]["enters_B"]} of 100 runs, median values at the start {m[k]["start"]}, median table of B {m[k]["B"]}')

    section('penalty game, 9 cells weighted equally')
    W = np.ones((3, 3))
    M = ex.penalty_game()
    add = ex.additive_fit(M, W)
    loss, top, F = ex.monotone_fit(M, W)
    print('  p = 12: additive fit', r(add, 3), 'error', round(((M - add) ** 2).sum(), 2))
    print('  p = 12: best monotone fit', r(F, 3), 'error', round(loss, 2), 'greedy', top)
    wrong = ex.isotonic(M, W)                                # ranking with A at the bottom for both agents
    print('  p = 12: best fit with A ranked last', r(wrong, 3), 'error', round(((M - wrong) ** 2).sum(), 2))
    assert np.isclose(loss, 288) and np.isclose(((M - wrong) ** 2).sum(), 320)
    root = 8 / (np.sqrt(2.5) - 1)
    print(f'  errors for a general penalty p: 2 p^2 with A on top, 0.8 (8 + p)^2 with A last; equal at p = 8/(sqrt(5/2) - 1) = {root:.3f}; the additive fit prefers A for p < 8')
    for p in (4, 7.9, 8.1, 10, 12, 13.7, 13.8, 16, 20):
        G = ex.penalty_game(p)
        a = ex.additive_fit(G, W)
        l2, t2, _ = ex.monotone_fit(G, W)
        ok = np.unravel_index(a.argmax(), (3, 3)) == (0, 0)
        print(f'    p = {p}: additive picks A,A: {ok}; best monotone fit: error {l2:.2f}, picks A,A: {t2 == (0, 0)}')
        assert ok == (p < 8) and (t2 == (0, 0)) == (p < root)
        assert np.isclose(l2, min(2 * p * p, 0.8 * (8 + p) ** 2))
    for b in (0, 1):
        m = RUNS['mixing'][f'batch {b}']
        for k in ('p4', 'p12', 'p20'):
            print(f'  trained mixing networks, batch {b}, {k}: ' + '; '.join(f'step {lr}: right in {m[f"{k}, lr {lr}"]["right"]} of 100, median error {np.median(m[f"{k}, lr {lr}"]["loss"]):.1f}' for lr in (0.01, 0.03)))
    print('  the same networks in eight setups (width, start scale, step size), new seeds, two batches of 100: counts that choose A,A; for the two-step game counts that enter B')
    for k, c in SETUPS.items():
        print(f'    {k}: p = 4 {c["p4"]}, p = 12 {c["p12"]} (of these in the best fit {c["p12 best fit"]}), p = 20 {c["p20"]}, two-step {c["two"]}')
    tot = {g: [sum(c[g]) for c in SETUPS.values()] for g in ('p4', 'p12', 'p20', 'two')}
    print('    of 200, smallest and largest over the setups:', {g: (min(v), max(v)) for g, v in tot.items()})
    assert max(tot['p12']) < 50 and min(tot['p4']) > 150 and max(tot['p20']) < 50 and min(tot['two']) > 100
    fit, pairs, loss = ex.train_mixer(M, 1, 100, 3000, 0.03)
    assert sum(p == (0, 0) for p in pairs) == RUNS['mixing']['batch 0']['p12, lr 0.03']['right']
    i = int(np.argsort(loss)[50])
    print(f'  the run with the median error: table {r(fit[i], 2)}, greedy {pairs[i]}')
    DATA['mix'] = dict(add=r(add, 3), good=r(F, 3), bad=r(wrong, 3), median=r(fit[i], 2), root=round(root, 3))
    both = lambda k, f: sum(RUNS['mixing'][f'batch {b}'][k][f] for b in (0, 1))
    DATA['setups'] = {g: [min(v), max(v)] for g, v in tot.items()}
    DATA['train'] = dict(two=[both(f'two-step, mixing, lr {lr}', 'enters_B') for lr in (0.01, 0.03)], sum=[both(f'two-step, sum, lr {lr}', 'enters_B') for lr in (0.01, 0.03)],
                         p12=both('p12, lr 0.03', 'right'))
    assert both('p12, lr 0.01', 'right') == DATA['train']['p12']
    print('  data from exploring agents, P(A) = x each: the additive fit and independent values prefer A for x > p/(8 + 2p)')
    for p, x in ((12, 0.37), (12, 0.38), (20, 0.41), (20, 0.42)):
        v = np.array([x, (1 - x) / 2, (1 - x) / 2])
        G = ex.penalty_game(p)
        a, q = ex.additive_fit(G, np.outer(v, v)), G @ v
        print(f'    p = {p}, x = {x}: additive picks A: {a[:, 0].argmax() == 0}, independent value of A minus B {q[0] - q[1]:+.3f}, threshold {p / (8 + 2 * p):.3f}')
        assert (a[0, 0] > a[1, 0]) == (q[0] > q[1]) == (x > p / (8 + 2 * p)) and np.isclose(a[0, 0] - a[1, 0], q[0] - q[1])


# ---------------------------------------------------------------- the counterfactual baseline
def credit():
    section('one-sample gradient of agent 1, team reward = how many of n agents choose action 1, all policies 1/2')
    rows = []
    for n in range(1, 11):
        T = sum(np.indices((2,) * n)).astype(float)
        v = [ex.gradient_moments(T, [two(0.5)] * n, 0, b) for b in ('none', 'V', 'COMA')]
        assert all(np.allclose(m, [-0.25, 0.25]) for m, _ in v)
        assert np.isclose(v[1][1], (n - 1) / 8) and np.isclose(v[0][1], n * (n + 1) / 8 - 1 / 8)
        rows.append([n] + r([x[1] for x in v]))
    print('  n, variance with no baseline, V, counterfactual:', rows, '= (n^2 + n - 1)/8, (n - 1)/8, 0')
    M, u = ex.penalty_game(), [np.ones(3) / 3] * 2
    v = [ex.gradient_moments(M, u, 0, b) for b in ('none', 'V', 'COMA')]
    print('  penalty game, uniform policies: mean', r(v[0][0]), 'variances', r([x[1] for x in v], 2))
    print('  its counterfactual baselines for the partner on A, B, C:', r(M.mean(0), 3), 'and V =', round(M.mean(), 3))
    DATA['credit'] = dict(add=rows, penalty=r([x[1] for x in v], 2), mean=r(v[0][0]))
    section('is it always better? random teams: rewards normal(0, 1), policies uniform on the simplex, two actions each')
    rng = np.random.default_rng(0)
    for n, cases in ((2, 1000), (3, 1000), (4, 500), (6, 100)):
        for b in (0, 1):
            q = []
            for _ in range(cases):
                R, pol = rng.normal(size=(2,) * n), [rng.dirichlet([1, 1]) for _ in range(n)]
                q.append([ex.gradient_moments(R, pol, 0, k)[1] for k in ('V', 'COMA')])
            q = np.array(q)
            print(f'  n = {n}, batch {b}, {cases} cases: counterfactual baseline has the larger variance in {(q[:, 1] > q[:, 0] * (1 + 1e-9)).mean():.3f}; median ratio to V {np.median(q[:, 1] / q[:, 0]):.3f}')
    for n in (2, 4):
        worst = 0
        for _ in range(500):
            R, pol = rng.normal(size=(2,) * n), [two(0.5)] + [rng.dirichlet([1, 1]) for _ in range(n - 1)]
            a, b = [ex.gradient_moments(R, pol, 0, k)[1] for k in ('V', 'COMA')]
            worst = max(worst, b / a)
        print(f'  n = {n}, agent 1 plays 1/2: largest ratio in 500 cases {worst:.4f}')
        assert worst <= 1 + 1e-9
    section('self-check 3: agent 1 plays action 1 with 9/10, agent 2 with 1/2, reward 1 only if agent 1 plays 1 and agent 2 plays 0')
    R, pol = np.array([[0.0, 0.0], [1.0, 0.0]]), [np.array([0.1, 0.9]), two(0.5)]
    for b in ('none', 'V', 'COMA'):
        m, v = ex.gradient_moments(R, pol, 0, b)
        print(f'  {b}: mean {r(m)}, variance {v:.4f}')
    # the best baseline that may look at the others: weights pi(a) * |score(a)|^2
    var = lambda b0: 0.5 * 2 * (0.1 * 0.81 * (0 - b0) ** 2 + 0.9 * 0.01 * (1 - b0) ** 2) - 2 * 0.045 ** 2
    print(f'  with the best baseline 0.1 for partner on 0: {var(0.1):.4f}; formula check at 0.9: {var(0.9):.4f}')
    # a baseline that peeks at the own action: b = reward itself
    print('  a baseline equal to half of the own reward halves the mean gradient, so it is biased')


# ---------------------------------------------------------------- 5.3.7, 5.3.8
def populations():
    section('Figure 5.7: PSRO on rock, paper, scissors from (R, P)')
    A, N = ex.RPS, 'RPS'
    steps = [([0], [1]), ([0, 2], [1]), ([0, 2], [0, 1]), ([0, 1, 2], [0, 1]), ([0, 1, 2], [0, 1, 2])]
    table = []
    for k, (a, b) in enumerate(steps, 1):
        x, y = np.zeros(3), np.zeros(3)
        x[a], y[b] = ex.solve(A[np.ix_(a, b)])[:2]
        u1, u2 = A @ y, -(x @ A)
        b1, b2 = [''.join(N[i] for i in np.flatnonzero(u > u.max() - 1e-9)) for u in (u1, u2)]
        e = ex.exploitability(A, x, y)
        print(f'  k = {k}: sets {"".join(N[i] for i in a)}, {"".join(N[i] for i in b)}; sigma1 {[frac(v) for v in x]}, sigma2 {[frac(v) for v in y]}; '
              f'values for player 1 {[frac(v) for v in u1]}, for player 2 {[frac(v) for v in u2]}; best responses {b1} and {b2}; exploitability {e:.4f}')
        table.append(dict(x=r(x), y=r(y), u1=r(u1), u2=r(u2), b1=b1, b2=b2, e=round(e, 4)))
    assert table[3]['b1'] == 'PS' and np.isclose(table[3]['u1'][0], -2 / 3, atol=1e-3)
    DATA['fig57'] = table

    section('responding in Kuhn poker (64 by 64 matrix), 100 random starts, two batches; exploitability')
    K = ex.normal_form(KUHN)
    rounds = {'self': 50, 'fp': 1000, 'psro': 15}
    marks = {'self': [1, 2, 5, 10, 20, 50], 'fp': [1, 2, 5, 10, 20, 50, 100, 300, 1000], 'psro': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15]}
    DATA['oracle'] = {}
    for m in ('self', 'fp', 'psro'):
        for b in (0, 1):
            rng = np.random.default_rng(100 + b)
            n = 100 if m != 'fp' else 30
            o = np.array([ex.respond(K, m, tuple(rng.integers(64, size=2)), rounds[m], rng)[0] for _ in range(n)])
            mean, se = mse(o)
            print(f'  {m}, batch {b}, {n} starts: ' + ', '.join(f'{k}: {mean[k - 1]:.4f} ({se[k - 1]:.4f})' for k in marks[m]) + f'; smallest {o.min():.4f}, largest at the end {o[:, -1].max():.4f}')
            if m == 'psro':
                first = np.array([np.argmax(q < 1e-9) + 1 for q in o])
                print(f'    zero for the first time in round: min {first.min()}, median {np.median(first):.0f}, max {first.max()}; runs in which it rises at least once {(np.diff(o, axis=1) > 1e-9).any(1).mean():.2f}')
                again = sum((np.diff(q[f - 1:]) > 1e-9).any() for q, f in zip(o, first))
                print(f'    runs in which it rises again after a zero, since the game among policies has several equilibria: {again} of {n}')
                assert (o[:, -1] < 1e-9).all()
            if m == 'self':
                print(f'    share of runs whose exploitability is ever below 0.1: {(o < 0.1).any(1).mean():.2f}')
            DATA['oracle'][f'{m}{b}'] = [[k, round(float(mean[k - 1]), 5), round(float(se[k - 1]), 5)] for k in marks[m]]
            if b == 0 and m != 'self':
                DATA['oracle'][f'{m}Curve'] = [[k + 1, round(float(v), 5)] for k, v in enumerate(mean[:50])]
            if b == 0:
                DATA['oracle'][f'{m}One'] = r(o[0][:50], 4)
    section('the same on random 20 by 20 zero-sum games with normal(0, 1) entries, 20 games, two batches')
    for b in (0, 1):
        rng = np.random.default_rng(200 + b)
        res = {m: [] for m in rounds}
        for _ in range(20):
            G, start = rng.normal(size=(20, 20)), tuple(rng.integers(20, size=2))
            for m in rounds:
                res[m].append(ex.respond(G, m, start, 40, rng)[0])
        print(f'  batch {b}: ' + '; '.join(f'{m}: ' + ', '.join(f'{k}: {np.mean(v, 0)[k - 1]:.3f} ({mse(v)[1][k - 1]:.3f})' for k in (5, 10, 20, 40)) for m, v in res.items()))


# ---------------------------------------------------------------- 5.3.9
def cfr():
    section('CFR on Kuhn poker')
    u = ex.uniform(KUHN)
    q, own, others = ex.counterfactual_values(KUHN, u)
    first = {}
    for s in q:
        v = sum(u[s][a] * q[s][a] for a in q[s])
        first[s] = dict(q={a: frac(x) for a, x in q[s].items()}, v=frac(v), regret={a: frac(x - v) for a, x in q[s].items()}, own=frac(own[s]), others=frac(others[s]))
    for s in ('J', 'Q', 'K', 'Jcb', 'Qcb', 'Kcb', 'Jc', 'Qc', 'Kc', 'Jb', 'Qb', 'Kb'):
        print(f'  iteration 1, {s}: {first[s]}')
    # (5.58) against direct enumeration over the leaves for the queen facing a bet
    brute = {a: sum(Fr(1, 6) * Fr(1, 2) * (Fr(2) * (1 if c == 'J' else -1) if a == 'c' else -1) for c in 'JK') for a in 'fc'}
    print('  by hand at Qb:', {a: str(v) for a, v in brute.items()})
    assert all(np.isclose(float(brute[a]), q['Qb'][a]) for a in brute)
    R = {s: dict.fromkeys(p, 0.0) for s, p in u.items()}
    its = []
    for k in range(1, 4):
        pi = {s: ex.regret_matching(R[s]) for s in R}
        q, own, others = ex.counterfactual_values(KUHN, pi)
        for s in R:
            v = sum(pi[s][a] * q[s][a] for a in q[s])
            for a in q[s]:
                R[s][a] += q[s][a] - v
        bet = {s: round(float(list(p.values())[1]), 4) for s, p in pi.items()}
        nxt = {s: ex.regret_matching(R[s]) for s in R}
        its.append(dict(play={s: r(list(p.values())) for s, p in pi.items()}, q={s: r(list(p.values()), 5) for s, p in q.items()}, R={s: r(list(p.values()), 5) for s, p in R.items()}, own={s: round(float(v), 4) for s, v in own.items()}))
        print(f'  iteration {k}: P(second action) {bet}; at Qb: others {frac(others["Qb"])}, q {[frac(x) for x in q["Qb"].values()]}, R {[frac(x) for x in R["Qb"].values()]}, next {[frac(x) for x in nxt["Qb"].values()]}')
    DATA['cfr'] = dict(its=its)
    marks = (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000)
    many = sorted(set(marks) | set(fine(10000)))
    avg, R, log = ex.cfr(KUHN, 10000, many)
    rows = [[k, ex.tree_exploitability(KUHN, log[k][0]), ex.tree_exploitability(KUHN, log[k][1]), ex.expected(KUHN, log[k][0])[0]] for k in marks]
    for k, a, c, v in rows:
        print(f'  after {k}: exploitability of the average {a:.5f} (times sqrt k {a * k ** 0.5:.3f}), of the current {c:.4f}; value of the average {v:.5f}')
    slope = np.polyfit(np.log(marks[7:]), np.log([w[1] for w in rows[7:]]), 1)[0]
    last = [w[2] for w in rows if w[0] >= 100]
    print(f'  value -1/18 = {-1 / 18:.5f}; slope of the average on log axes from 100 on {slope:.2f}; current policy from 100 on between {min(last):.3f} and {max(last):.3f} at these marks')
    print('  average policy after 10000:', {s: round(float(list(p.values())[1]), 3) for s, p in avg.items()})
    DATA['cfr']['avg'] = {s: round(float(list(p.values())[1]), 4) for s, p in avg.items()}
    dense = [[k, ex.tree_exploitability(KUHN, log[k][0]), ex.tree_exploitability(KUHN, log[k][1]), ex.expected(KUHN, log[k][0])[0]] for k in many]
    late = [w[2] for w in dense if w[0] >= 100]
    print(f'  at {len(many)} marks: current policy from 100 on between {min(late):.3f} and {max(late):.3f}; current better than the average at {[w[0] for w in dense if w[2] < w[1] - 1e-9]}')
    t = avg['J']['b']
    print(f'  t = P(bet J) = {t:.3f}; an equilibrium has bet K = 3t = {3 * t:.3f} (here {avg["K"]["b"]:.3f}), call Qcb = t + 1/3 = {t + 1 / 3:.3f} (here {avg["Qcb"]["c"]:.3f})')
    # bound of Zinkevich and others: average overall regret of player i <= range * |I_i| sqrt(|A|) / sqrt(T)
    print(f'  bound on the exploitability after 10000 iterations, 4 * 6 * sqrt(2) / 100 = {4 * 6 * 2 ** 0.5 / 100:.3f}; measured {rows[-1][1]:.4f}')
    regret = [sum(max(max(R[s].values()), 0) for s in ex.info_sets(KUHN)[i]) / 10000 for i in (0, 1)]
    print(f'  sum of positive counterfactual regrets / T: {r(regret, 5)}, half their sum {sum(regret) / 2:.5f} is at least the exploitability')
    assert sum(regret) / 2 >= rows[-1][1] and abs(rows[-1][3] + 1 / 18) < 1e-3
    curve = {'cfrAvg': [[k, round(a, 6)] for k, a, _, _ in dense], 'cfrLast': [[k, round(c, 5)] for k, _, c, _ in dense],
             'value': [[k, round(float(v), 5)] for k, _, _, v in dense]}

    section('one deal sampled per iteration, 20 seeds, two batches')
    ms = (10, 30, 100, 300, 1000, 3000)
    for b in (0, 1):
        o = []
        for s in range(20):
            lg = ex.cfr(KUHN, 3000, ms, np.random.default_rng(1000 * b + s))[2]
            o.append([[ex.tree_exploitability(KUHN, lg[k][j]) for k in ms] for j in (0, 1)])
        m, se = mse(o)
        print(f'  batch {b}: average {dict(zip(ms, r(m[0])))} (se {r(se[0])}), current {dict(zip(ms, r(m[1], 3)))} (se {r(se[1], 3)})')
        curve[f'sampled{b}'] = [[k] + [round(float(w), 5) for w in (m[0][i], se[0][i], m[1][i], se[1][i])] for i, k in enumerate(ms)]
    DATA['kuhn'] = curve

    section('the average policy: weights by own reach, and a plain mean')
    pols, R = [], {s: dict.fromkeys(p, 0.0) for s, p in u.items()}
    for _ in range(1000):
        pi = {s: ex.regret_matching(R[s]) for s in R}
        pols.append(pi)
        q, own, _ = ex.counterfactual_values(KUHN, pi)
        for s in R:
            v = sum(pi[s][a] * q[s][a] for a in q[s])
            for a in q[s]:
                R[s][a] += q[s][a] - v
    for n in (10, 100, 1000):
        S = {s: dict.fromkeys(p, 0.0) for s, p in u.items()}
        for pi in pols[:n]:
            own = ex.counterfactual_values(KUHN, pi)[1]
            for s in S:
                for a in S[s]:
                    S[s][a] += own[s] * pi[s][a]
        good, plain = ex.average(S), ex.average_as_written(pols[:n])
        rng = np.random.default_rng(n)
        opp = {s: dict(zip(p, rng.dirichlet([1, 1]))) for s, p in u.items()}
        mix = lambda own_pi, i: {s: (own_pi if s in ex.info_sets(KUHN)[i] else opp)[s] for s in u}
        truth = np.mean([ex.expected(KUHN, mix(pi, 0))[0] for pi in pols[:n]])
        g, w = ex.expected(KUHN, mix(good, 0))[0], ex.expected(KUHN, mix(plain, 0))[0]
        print(f'  first {n} policies of player 1 against one fixed random opponent: mean return {truth:.5f}, weighted average {g:.5f}, plain mean {w:.5f}; exploitability {ex.tree_exploitability(KUHN, good):.5f} and {ex.tree_exploitability(KUHN, plain):.5f}')
        assert np.isclose(truth, g, atol=1e-12)


# ---------------------------------------------------------------- 5.3.10
def magnets():
    section('biased pennies [[2, -1], [-1, 1]]: Nash equilibrium heads with 2/5 for both, value 1/5')
    A = ex.SKEWED
    x, y, v = ex.solve(A)
    print('  LP:', r(x), r(y), round(v, 6))

    def qre(a):
        f = lambda z: [z[0] - (A[0] - A[1]) @ ex.softmax(np.array([z[1], 0.0])) / a, z[1] + ex.softmax(np.array([z[0], 0.0])) @ (A[:, 0] - A[:, 1]) / a]
        return [1 / (1 + np.exp(-z)) for z in fsolve(f, [-0.4, -0.4], xtol=1e-13)]
    al = lambda c: (lambda k: c)
    rows = []
    for a in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
        p, q = qre(a)
        c2 = 25 * p * (1 - p) * q * (1 - q)
        lim = 2 * a / (c2 - a * a) if c2 > a * a else np.inf  # (1 + eta^2 c2) < (1 + alpha eta)^2
        P = ex.matrix_mmd(A, 0.8, 0.5, 20000, al(a), al(0.1))
        e = ex.exploitability(A, two(p), two(q))
        print(f'  alpha {a}: QRE ({p:.4f}, {q:.4f}), exploitability {e:.4f}; MMD with eta 0.1 ends at {r(P[-1])}; locally stable for eta < {lim:.3f}; theorem allows eta <= alpha/4 = {a / 4:.4f}')
        near = np.abs(P[-1] - [p, q]).max() < 1e-6
        assert near == (0.1 < lim)
        rows.append([a, p, q, e])
    DATA['qre'] = r(rows)
    for eta, want in ((0.06, True), (0.08, False)):
        P = ex.matrix_mmd(A, 0.41, 0.39, 20000, al(0.05), al(eta))
        print(f'  alpha 0.05, eta {eta}: distance from the QRE after 20000 steps {np.abs(P[-1] - qre(0.05)).max():.2e}')
        assert (np.abs(P[-1] - qre(0.05)).max() < 1e-4) == want
    P = ex.matrix_mmd(A, 0.8, 0.5, 400, al(0.2), al(0.04))
    d = np.array([np.sum(np.array([w, 1 - w]) * np.log(np.array([w, 1 - w]) / two(a))) for w, col in zip(qre(0.2), P.T) for a in col]).reshape(2, -1).sum(0)
    rate = (d[300] / d[100]) ** (1 / 200)
    print(f'  alpha 0.2, eta 0.04: KL distance to the QRE falls by {rate:.5f} a step; the theorem promises at least {1 / (1 + 0.2 * 0.04):.5f}')
    assert (d[1:] <= d[:-1] / (1 + 0.2 * 0.04) + 1e-15).all()
    sched = {'none': (al(0.0), al(0.1)), 'fixed': (al(0.2), al(0.1)), 'both fall': (lambda k: k ** -0.5, lambda k: k ** -0.5),
             'both fall, quarter step': (lambda k: k ** -0.5, lambda k: 0.25 * k ** -0.5),  # tried first; both are reported on the page
             'only alpha falls': (lambda k: k ** -0.5, al(0.1))}
    DATA['skew'] = {}
    DATA['update'] = r(ex.mmd_update(np.array([0.7, 0.3]), np.array([0.0, 1.0]), 0.5, 1.0), 4)
    print('  one update of (0.7, 0.3) with q = (0, 1), alpha 0.5, eta 1:', DATA['update'])
    ms = (10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000)
    sched['weak magnet, constant step'] = (al(0.05), al(0.1))
    for name, (a, e) in sched.items():
        P = ex.matrix_mmd(A, 0.8, 0.5, 100000, a, e)
        many = [k for k in fine(100000, 101) if k >= 10]
        ff = [ex.exploitability(A, two(P[k][0]), two(P[k][1])) for k in many]
        ee = [ex.exploitability(A, two(P[k][0]), two(P[k][1])) for k in ms]
        print(f'  {name}: exploitability of the last policies {dict(zip(ms, [round(float(w), 4) for w in ee]))}; on {len(many)} marks it goes up {sum(np.diff(ff) > 1e-6)} times')
        DATA['skew'][name] = dict(path=r(P[:301], 4), e=[[k, round(float(w), 5)] for k, w in zip(many, ff)])

    section('MMD on Kuhn poker, last policy, uniform magnet')
    marks = sorted({100, 1000, 3000} | set(fine(10000)))
    for a in (0.5, 0.2, 0.1):
        pi, log = ex.mmd(KUHN, 10000 if a == 0.2 else 3000, al(a), al(a), marks)
        q = ex.action_values(KUHN, pi)
        res = max(np.abs(ex.softmax(np.array(list(q[s].values())) / a) - list(pi[s].values())).max() for s in pi)
        print(f'  alpha = eta = {a}: exploitability at 100, 1000, 3000: {r([ex.tree_exploitability(KUHN, log[k]) for k in (100, 1000, 3000)])}; distance from softmax(q/alpha) {res:.1e}')
        if a == 0.2:
            DATA['kuhn']['mmdFixed'] = [[k, round(ex.tree_exploitability(KUHN, log[k]), 5)] for k in marks]
    grid = {}
    for a in (0.5, 1.0, 2.0, 4.0):
        for e in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
            _, log = ex.mmd(KUHN, 1000, lambda k: a * k ** -0.5, lambda k: e * k ** -0.5, (1000,))
            grid[a, e] = ex.tree_exploitability(KUHN, log[1000])
    best = min(grid, key=grid.get)
    ref = next(v for k, v in DATA['kuhn']['cfrAvg'] if k == 1000)
    print(f'  {len(grid)} settings, from {min(grid.values()):.4f} to {max(grid.values()):.4f}; below the CFR average {ref:.4f}: {[k for k, v in grid.items() if v < ref]}')
    assert 0.5 < best[0] < 4 and 0.5 < best[1] < 16  # the best is inside the range
    print('  alpha = a / sqrt(k), eta = e / sqrt(k), exploitability after 1000:', {k: round(float(v), 4) for k, v in grid.items()}, 'best', best)
    _, log = ex.mmd(KUHN, 10000, lambda k: best[0] * k ** -0.5, lambda k: best[1] * k ** -0.5, marks)
    DATA['kuhn']['mmdFall'] = [[k, round(ex.tree_exploitability(KUHN, log[k]), 5)] for k in marks]
    print('  best setting:', {k: v for k, v in DATA['kuhn']['mmdFall'] if k in (100, 1000, 3000, 10000)})
    five = ex.kuhn('12345')
    _, _, lc = ex.cfr(five, 1000, (100, 300, 1000))
    _, lm = ex.mmd(five, 1000, lambda k: best[0] * k ** -0.5, lambda k: best[1] * k ** -0.5, (100, 300, 1000))
    print('  five cards, same setting: CFR average', {k: round(ex.tree_exploitability(five, lc[k][0]), 4) for k in lc}, 'CFR current', {k: round(ex.tree_exploitability(five, lc[k][1]), 3) for k in lc},
          'MMD last', {k: round(ex.tree_exploitability(five, lm[k]), 4) for k in lm})

    section('(5.66) and (5.67): the first terms')
    old, new, q = np.array([0.9, 0.1]), np.array([0.4, 0.6]), np.array([0.0, 1.0])
    inner, ratio, printed = new @ q, (old * (new / old) * (q - old @ q)).sum(), (old * new * q).sum()
    print(f'  pi_old {old.tolist()}, pi {new.tolist()}, q {q.tolist()}: <pi, q> = {inner:.2f}; E_old[ratio * A] = {ratio:.2f} = <pi, q> - v_old with v_old = {old @ q:.2f}; E_old[pi q] = {printed:.2f}')
    assert np.isclose(ratio, inner - old @ q)


# ---------------------------------------------------------------- 5.3.11
def search():
    section('Algorithm 20: player 2 holds the queen after a check. Blueprint: uniform, but player 1 opens with a bet 1/4 (J), 3/4 (K)')
    bp = ex.uniform(KUHN)
    bp['J'], bp['K'] = {'c': 0.75, 'b': 0.25}, {'c': 0.25, 'b': 0.75}
    probs, nodes = ex.belief(KUHN, 'Qc', bp)
    exact = ex.action_values(KUHN, bp)['Qc']
    print('  belief (J, K):', r(probs), 'exact values', {a: round(float(v), 4) for a, v in exact.items()})
    new = ex.mmd_update(two(0.5), np.array([0.5, 1.0]), 0.1, 1.0)
    print('  update alpha 0.1, eta 1:', r(new), 'by hand 1/(1 + exp(-0.5/1.1)) =', round(1 / (1 + np.exp(-0.5 / 1.1)), 4))
    assert np.allclose(probs, [0.75, 0.25]) and np.allclose(list(exact.values()), [0.5, 1.0])
    out = []
    for B in (1, 10, 100, 1000):
        rng = np.random.default_rng(B)
        res = [ex.mmds(KUHN, 'Qc', bp, B, 0.1, 1.0, rng) for _ in range(300)]
        p, q = np.array([w[0][1] for w in res]), np.array([w[1] for w in res])
        print(f'  budget {B}: values {r(q.mean(0), 3)} with standard deviation {r(q.std(0, ddof=1), 3)}; P(bet) mean {p.mean():.3f}, standard deviation {p.std(ddof=1):.3f}')
        out.append([B, float(p.mean()), float(p.std(ddof=1)), float(np.quantile(p, 0.05)), float(np.quantile(p, 0.95))])
    # as printed: the division sits inside the loop
    q, N = np.zeros(2), np.zeros(2)
    e = np.array([0.5, 1.0])
    for n in range(1, 101):
        q = (q + e) / n
    print('  if line 9 stays in the loop, expected values after 100 passes:', r(q, 5), 'and the update gives P(bet) =', round(float(ex.mmd_update(two(0.5), q, 0.1, 1.0)[1]), 4))
    # update equivalence: MMDS with exact values at every set is one MMD step
    one, _ = ex.mmd(KUHN, 1, lambda k: 0.1, lambda k: 1.0)
    uq = ex.action_values(KUHN, ex.uniform(KUHN))
    assert all(np.allclose(list(one[s].values()), ex.mmd_update(two(0.5), np.array(list(uq[s].values())), 0.1, 1.0)) for s in one)
    print('  exact search at all 12 sets equals one MMD step; exploitability of the uniform blueprint',
          round(ex.tree_exploitability(KUHN, ex.uniform(KUHN)), 4), 'and after the step', round(ex.tree_exploitability(KUHN, one), 4))
    DATA['search'] = dict(out=r(out))


def self_checks():
    section('self-check 1: a mixer with a zero weight')
    q1, q2 = np.array([0.0, 1.0]), np.array([0.0, 1.0])
    f = np.array([[q2[j] for j in range(2)] for i in range(2)])
    print('  f(q1, q2) = q2: joint maximisers', [tuple(int(v) for v in w) for w in np.argwhere(f == f.max())], '; individual maximisers', (int(q1.argmax()), int(q2.argmax())))
    print('  the penalty game with q1 = q2 = (1, 0, 0) satisfies IGM, although its table falls from f(0, 0) = 0 to f(1, 0) = -12:',
          np.unravel_index(ex.penalty_game().argmax(), (3, 3)) == (0, 0))
    section('self-check 2: steps that shrink, and players who move in turn')
    d = np.array([0.2, 0.0])
    for k in range(1, 100001):
        c = 0.05 / k
        d = np.array([d[0] + 4 * c * d[1], d[1] - 4 * c * d[0]])
    print(f'  kappa = 0.05/k: distance from 0.2 to {np.hypot(*d):.4f} after 100000 steps; exp(8 * 0.05^2 * pi^2/6) * 0.2 = {0.2 * np.exp(8 * 0.0025 * np.pi ** 2 / 6):.4f}')
    a, b, rad = 0.2, 0.0, []
    for _ in range(100000):
        a += 4 * 0.05 * b
        b -= 4 * 0.05 * a
        rad.append(np.hypot(a, b))
    print(f'  in turn, kappa 0.05: distance between {min(rad):.4f} and {max(rad):.4f} over 100000 steps')
    assert 0.17 < min(rad) and max(rad) < 0.23
    section('self-check 4: equilibrium family at Qb with P(bet J) = b, P(bet K) = 3b')
    for b in (0.1, 0.25, 1 / 3):
        pi = ex.uniform(KUHN)
        pi['J'], pi['K'], pi['Q'] = {'c': 1 - b, 'b': b}, {'c': 1 - 3 * b, 'b': 3 * b}, {'c': 1.0, 'b': 0.0}
        q = ex.counterfactual_values(KUHN, pi)[0]['Qb']
        print(f'  b = {b:.3f}: fold {q["f"]:.5f}, call {q["c"]:.5f}, -4b/6 = {-4 * b / 6:.5f}')
        assert np.isclose(q['f'], q['c'])
    pi['J'], pi['K'] = {'c': 0.7, 'b': 0.3}, {'c': 0.4, 'b': 0.6}
    q = ex.counterfactual_values(KUHN, pi)[0]['Qb']
    print(f'  bet J 0.3, bet K 0.6: fold {q["f"]:.4f}, call {q["c"]:.4f}; the average of the two is the value of a coin {np.mean(list(q.values())):.4f}')
    section('self-check 5: two policies, enter then left, and stay out then right')
    print('  weighted: enter 1/2, left 1; plain mean: enter 1/2, left 1/2')


if __name__ == '__main__':
    moving_target()
    iql()
    pennies()
    decomposition()
    credit()
    populations()
    cfr()
    magnets()
    search()
    self_checks()
    out = BOOK / 'assets' / 'ch05b-data.js'
    out.write_text('/* Written by checks/ch05b_checks.py. Do not edit by hand. */\nwindow.CH05B = ' + json.dumps(DATA, separators=(',', ':'), default=lambda x: x.item()) + ';\n')
    print('\nall assertions passed')
