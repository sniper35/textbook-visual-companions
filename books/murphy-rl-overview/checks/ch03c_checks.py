"""Every number on the "RL as Inference" page (Chapter 3, Section 3.6) of the Murphy RL companion.

    .venv/bin/python books/murphy-rl-overview/checks/ch03c_checks.py > books/murphy-rl-overview/data/ch03c-checks-2026-12-22.txt

Writes assets/ch03c-data.js (window.CH03C) for the scenes and widgets. Seeded and deterministic; under a minute on a laptop.
The training runs of Algorithm 11 come from data/ch03c-sac-2026-12-22.json, written by checks/ch03c_train.py.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize

BOOK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BOOK / 'code'), str(BOOK / 'checks')]
import ch03c_examples as ex  # noqa: E402
import ch03c_train as tr  # noqa: E402

DATA = {}


def section(title):
    print(f'\n== {title}')


def r(x, k=6):
    return np.round(np.asarray(x, float), k).tolist()


def se(x):
    x = np.asarray(x, float)
    return x.std(ddof=1) / len(x) ** 0.5


def kl(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return float((p[p > 0] * np.log(p[p > 0] / q[p > 0])).sum())


def entropy(p):
    p = np.asarray(p, float)
    return float(-(p[p > 0] * np.log(p[p > 0])).sum())


def softmax(x):
    e = np.exp(np.asarray(x) - np.max(x))
    return e / e.sum()


# ---------------------------------------------------------------- 3.6 and 3.6.1
def paths():
    section('3.6.1 the road map: eight plans of three moves, reward = minus cost, uniform prior')
    P, R = ex.road_map()
    prior = np.full((6, 2), 0.5)
    all_ = ex.enumerate_paths(P, R, prior, 3, 0)
    names = [''.join('ud'[a] for a in aa) for _, aa, _, _ in all_]
    cost = np.array([-g for *_, g in all_])
    assert len(all_) == 8 and all(np.isclose(p, 1 / 8) for _, _, p, _ in all_)
    post = {}
    for eta in (0.25, 1.0, 4.0):
        w = np.exp(-cost / eta)
        post[eta] = w / w.sum()
        print(f'  eta = {eta}: posterior of the plans {dict(zip(names, post[eta].round(4).tolist()))}')
        assert names[int(np.argmax(post[eta]))] == 'udd'
        pi, V = ex.backward(P, R, prior, eta, 3, True)
        joint = [np.prod([pi[t][s, a] for t, (s, a) in enumerate(zip(ss, aa))]) for ss, aa, _, _ in all_]
        assert np.allclose(joint, post[eta])
        assert np.isclose(V[0], eta * np.log(np.exp(-cost / eta).mean()))
        piq, Vq = ex.backward(P, R, prior, eta, 3, False)
        assert np.allclose(Vq, V) and all(np.allclose(a, b) for a, b in zip(pi, piq))
        if eta == 1:
            node = [pi[0][0, 0], pi[1][1, 0], pi[1][2, 0], pi[2][3, 0], pi[2][4, 0]]
            print(f'  eta = 1 by messages: P(up | node, O = 1) at A, B, C, D, E = {np.round(node, 4)}; their products give the same eight numbers')
            print(f'  weights exp(-cost) {np.exp(-cost).round(5)}; their mean {np.exp(-cost).mean():.5f}, log evidence {V[0]:.4f}')
            first = float(post[eta][[i for i, n in enumerate(names) if n[0] == "u"]].sum())
            print(f'  posterior that the first move is up: {first:.4f}')
            DATA['paths'] = {'names': names, 'cost': cost.tolist(), 'states': [list(q[0]) for q in all_], 'node': r(node), 'first': first}
    DATA['paths']['post'] = {str(k): r(v) for k, v in post.items()}
    # the last action needs its prior factor: a policy that takes 'up' with probability 0.9 everywhere
    pr = np.tile([0.9, 0.1], (6, 1))
    al2 = ex.enumerate_paths(P, R, pr, 3, 0)
    full = np.array([p * math.exp(g) for _, _, p, g in al2])
    cut = np.array([p / pr[ss[2], aa[2]] * math.exp(g) for ss, aa, p, g in al2])
    full, cut = full / full.sum(), cut / cut.sum()
    i = names.index('udd')
    print(f'  policy with P(up) = 0.9: posterior of the plan udd with all three policy factors {full[i]:.4f}, with the last factor left out as printed in (3.125) {cut[i]:.4f}')
    pi, _ = ex.backward(P, R, pr, 1.0, 3, True)
    assert np.isclose(full[i], pi[0][0, 0] * pi[1][1, 1] * pi[2][4, 1]) and abs(full[i] - cut[i]) > 0.05


# ---------------------------------------------------------------- 3.6.2
def lottery():
    section('3.6.2 the lottery: work pays 1 for certain, a ticket pays 5 with probability 0.1, eta = 1, uniform prior')
    P, R = ex.lottery()
    prior = np.full((4, 2), 0.5)
    e = math.e
    joint = np.array([0.5 * e, 0.05 * e ** 5, 0.45])
    evid = joint.sum()
    post = joint / evid
    all_ = ex.enumerate_paths(P, R, prior, 2, 0)
    w = np.array([p * math.exp(g) for _, _, p, g in all_])
    assert np.isclose(w.sum(), evid)
    ticket = post[1] + post[2]
    dice = post[1] / ticket
    print(f'  weights 1/2 e, 0.05 e^5, 0.45 = {joint.round(4)}, sum {evid:.4f}, log evidence {math.log(evid):.4f}')
    print(f'  posterior of work, win, lose = {post.round(4)}; ticket {ticket:.4f}; win given ticket {dice:.4f} (true 0.1)')
    pi, V = ex.backward(P, R, prior, 1.0, 2, True)
    piq, Vq = ex.backward(P, R, prior, 1.0, 2, False)
    assert np.isclose(pi[0][0, 1], ticket) and np.isclose(V[0], math.log(evid))
    rew = lambda q: q * 0.5 + (1 - q) * 1
    ce = math.log(0.1 * e ** 5 + 0.9)
    print(f'  value of the ticket: exp-average {ce:.4f}, true average 0.5; work 1')
    q = piq[0][0, 1]
    print(f'  expected reward in the real world: posterior action policy {rew(ticket):.4f}, variational policy {rew(q):.4f} (ticket {q:.4f}), always work 1')

    # the bound as a function of q = probability of the ticket
    J = lambda q: rew(q) - kl([1 - q, q], [0.5, 0.5])
    parts = {}
    for name, x in (('prior', 0.5), ('posterior', ticket), ('best', q)):
        actions = kl([1 - x, x], [1 - ticket, ticket])
        chance = x * kl([0.1, 0.9], [dice, 1 - dice])
        parts[name] = r([x, rew(x), kl([1 - x, x], [.5, .5]), J(x), math.log(evid) - J(x), actions, chance])
        print(f'  q = {x:.4f} ({name}): reward {rew(x):.4f} - KL {kl([1 - x, x], [.5, .5]):.4f} = J {J(x):.4f}; gap {math.log(evid) - J(x):.4f} = actions {actions:.4f} + dice {chance:.4f}; entropy form: {rew(x):.4f} + {entropy([1 - x, x]):.4f} - log 2 = {rew(x) + entropy([1 - x, x]) - math.log(2):.4f}')
        assert np.isclose(J(x) + actions + chance, math.log(evid))
    grid = np.linspace(0.001, 0.999, 999)
    vals = np.array([J(x) for x in grid])
    assert abs(grid[vals.argmax()] - q) < 2e-3 and np.isclose(Vq[0], J(q))
    k2 = kl([0.1, 0.9], [dice, 1 - dice])
    print(f'  KL of the true dice from the posterior dice {k2:.4f}')
    # as printed in (3.142): minus the entropy
    wrong = np.array([rew(x) - entropy([1 - x, x]) for x in grid])
    right = np.array([rew(x) + entropy([1 - x, x]) for x in grid])
    print(f'  (3.142) with minus the entropy: the best q on (0, 1) is {grid[wrong.argmax()]:.3f}, that is always work; with plus: {grid[right.argmax()]:.3f}')
    DATA['lot'] = {'post': r(post), 'ticket': ticket, 'dice': dice, 'logev': math.log(evid), 'q': q, 'ce': ce, 'parts': parts, 'curve': [[round(float(x), 4), round(float(J(x)), 5)] for x in np.linspace(0.001, 0.999, 120)], 'rew': [rew(ticket), rew(q)]}

    # the same statement on random problems: with random transitions the posterior is never less optimistic than the bound
    rng = np.random.default_rng(1)
    worst = np.inf
    for _ in range(200):
        P = rng.dirichlet(np.full(3, 0.5), size=(3, 2))
        R = rng.normal(size=(3, 2))
        pr = rng.dirichlet(np.ones(2), size=3)
        all_ = ex.enumerate_paths(P, R, pr, 3, 0)
        ev = math.log(sum(p * math.exp(g) for _, _, p, g in all_))
        pi, V = ex.backward(P, R, pr, 1.0, 3, True)
        piq, Vq = ex.backward(P, R, pr, 1.0, 3, False)
        assert np.isclose(V[0], ev)
        # J of the variational policy by enumeration, all terms of (3.134)
        j = 0
        for ss, aa, p, g in all_:
            qp = np.prod([piq[t][ss[t], aa[t]] * P[ss[t], aa[t], ss[t + 1]] for t in range(3)])
            j += qp * (g - math.log(qp / p)) if qp > 0 else 0
        assert np.isclose(j, Vq[0], atol=1e-9)
        worst = min(worst, ev - j)
    print(f'  200 random MDPs (3 states, 2 actions, 3 steps): messages equal enumeration, J equals the recursion, log evidence - J at least {worst:.4f}')
    assert worst > 0

    # the constraint of (3.137)
    print(f'  (3.137): with gamma = 0.9 and the sum from t = 1, the total mass of d is {0.9 / 0.1:.0f}, so a normalised policy gives {0.9 / 0.1:.0f}, not 1')


# ---------------------------------------------------------------- 3.6.3 and 3.6.4
def em():
    section('3.6.3 EM control and KL control: one state, G = (1, 0.5, 0), eta = 1')
    G = np.array([1, 0.5, 0])
    pi, rows = np.full(3, 1 / 3), []
    for k in range(9):
        ev = math.log(pi @ np.exp(G))
        q = pi * np.exp(G) / (pi @ np.exp(G))
        rows.append({'pi': r(pi), 'q': r(q), 'J0': float(pi @ G), 'ev': ev, 'Jq': float(q @ G - kl(q, pi)), 'reward': float(pi @ G)})
        assert np.isclose(rows[-1]['Jq'], ev) and np.allclose(pi, softmax(k * G))
        print(f'  round {k}: pi_p = {pi.round(4)}, reward {pi @ G:.4f}, J before the E step {pi @ G:.4f}, after {rows[-1]["Jq"]:.4f} = log evidence {ev:.4f}')
        pi = q
    assert all(b['ev'] > a['ev'] for a, b in zip(rows, rows[1:]))
    print(f'  KL control keeps the uniform prior and stops at {softmax(G).round(4)}, reward {softmax(G) @ G:.4f}')
    DATA['em'] = rows


# ---------------------------------------------------------------- 3.6.5
def mpo():
    section('3.6.5 MPO: one state, Q(a) = -(a - 2)^2 / 2, old policy N(0, 1), M = 8 samples, epsilon = 0.5')
    def draw(seed):
        a = np.sort(np.random.default_rng(seed).normal(size=(1, 8)))
        q = -0.5 * (a - 2) ** 2
        eta = float(ex.temperature(q, 0.5))
        w = ex.e_step(q, eta)
        return a, q, eta, w, *ex.m_step(a, w)
    a, q, eta, w, mu, var = draw(0)                          # the scene and the widget show seed 0, taken without looking
    print('  seed 0')
    k = float((w * np.log(w * 8)).sum())
    print(f'  actions {a[0].round(3)}\n  Q {q[0].round(3)}\n  eta = {eta:.4f}; weights {w[0].round(4)}; ESS {ex.ess(w)[0]:.3f}; KL to equal weights {k:.4f}')
    print(f'  fit: mean {mu[0]:.4f}, variance {var[0]:.4f} (sd {var[0] ** .5:.4f})')
    assert abs(k - 0.5) < 1e-6
    # exact: q is N(2 / (1 + eta), eta / (1 + eta)); choose eta so that its KL is 0.5
    klg = lambda m, v: 0.5 * (v + m * m - 1 - math.log(v))
    ex_eta = brentq(lambda h: klg(2 / (1 + h), h / (1 + h)) - 0.5, 0.05, 50)
    m, v = 2 / (1 + ex_eta), ex_eta / (1 + ex_eta)
    print(f'  exact E step: eta = {ex_eta:.4f}, q = N({m:.4f}, {v:.4f}) (sd {v ** .5:.4f})')
    fits = np.array([(z[4][0], z[5][0] ** .5, ex.ess(z[3])[0]) for z in map(draw, range(4000))])
    print(f'  4,000 draws of eight, seeds 0 to 3999: median error of the fitted mean {np.median(np.abs(fits[:, 0] - m)):.4f}, of the fitted sd {np.median(np.abs(fits[:, 1] - v ** .5)):.4f}')
    print(f'    median fitted mean {np.median(fits[:, 0]):.4f}, median fitted sd {np.median(fits[:, 1]):.4f}, sd too small in {(fits[:, 1] < v ** .5).mean():.4f} of the draws, median ESS {np.median(fits[:, 2]):.4f}')
    print(f'    seed 0 against the exact answer: mean {mu[0] - m:+.4f}, sd {var[0] ** .5 - v ** .5:+.4f}')
    # population effective sample size, E[w]^2 / E[w^2] by quadrature and as Z(eta)^2 / Z(eta / 2)
    x = np.linspace(-12, 12, 40001)
    dens = np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    Z = lambda h: np.trapezoid(dens * np.exp(-0.5 * (x - 2) ** 2 / h), x)
    frac = lambda h: Z(h) ** 2 / Z(h / 2)
    closed = lambda h: math.sqrt(h * (h + 2)) / (h + 1) * math.exp(4 / (h + 2) - 4 / (h + 1))
    for h in (0.1, 0.5, ex_eta, 5, 50):
        assert np.isclose(frac(h), closed(h))
        print(f'    eta = {h:.3f}: large-sample ESS/M = {frac(h):.4f}')
    many = np.random.default_rng(0).normal(size=(4000, 8))
    e8 = ex.ess(ex.e_step(-0.5 * (many - 2) ** 2, ex_eta))
    print(f'  at the exact eta, ESS of 8 samples averages {e8.mean():.3f} (se {se(e8):.3f})')
    DATA['mpo'] = {'a': r(a[0]), 'q': r(q[0]), 'eta': eta, 'w': r(w[0]), 'ess': float(ex.ess(w)[0]), 'mu': float(mu[0]), 'sd': float(var[0] ** .5), 'exact': r([ex_eta, m, v ** .5])}

    section('3.6.5 the dual (3.145) with the state average inside or outside the logarithm: two states, exact expectations')
    Q = np.array([[1.0, 0, 0], [6.0, 5, 5]])                 # the second state is worth 5 more, whatever the action
    pi = np.full(3, 1 / 3)
    eps = 0.1

    def q_of(h):
        return np.array([softmax(row / h) for row in Q])
    mean_kl = lambda h: np.mean([kl(row, pi) for row in q_of(h)])
    out = lambda h: h * eps + h * np.mean([math.log(np.mean(np.exp(row / h - row.max() / h))) + row.max() / h for row in Q])
    ins = lambda h: h * eps + h * (math.log(np.mean(np.exp((Q - Q.max()) / h))) + Q.max() / h)
    best = {}
    for name, g in (('outside', out), ('inside', ins)):
        hs = np.exp(np.linspace(math.log(0.02), math.log(100), 200_001))
        h = hs[np.argmin([g(x) for x in hs[::200]]) * 200]
        res = minimize(lambda z: g(math.exp(z[0])), [math.log(h)], method='Nelder-Mead', options=dict(xatol=1e-10, fatol=1e-14))
        best[name] = math.exp(res.x[0])
        print(f'  logarithm {"inside" if name == "outside" else "outside"} the state average: eta = {best[name]:.4f}, KL(q || pi) averaged over states = {mean_kl(best[name]):.5f} (asked for {eps})')
    assert abs(mean_kl(best['outside']) - eps) < 1e-6 and abs(mean_kl(best['inside']) - eps) > 0.02
    # what the printed dual does solve: a joint distribution over states and actions
    h = best['inside']
    j = np.exp(Q / h)
    j /= j.sum()
    print(f'  the printed form bounds a joint q(s, a) instead: KL = {kl(j.ravel(), np.full(6, 1 / 6)):.5f}, and moves the states to weights {j.sum(axis=1).round(3)} from 1/2 each')
    assert abs(kl(j.ravel(), np.full(6, 1 / 6)) - eps) < 1e-6
    DATA['dual'] = {'out': [best['outside'], mean_kl(best['outside'])], 'in': [best['inside'], mean_kl(best['inside'])]}

    section('3.6.5 the prior (3.147): scalar Gaussian policy with sd 0.5, F = 4, theta moves by 0.1')
    d, F = 0.1, 4.0
    print(f'  KL(old || new) = {d * d / (2 * 0.25):.4f}; d F d / 2 = {d * F * d / 2:.4f}; d F^-1 d = {d / F * d:.4f}')

    section('3.6.5 sixty rounds with M = 20 samples, epsilon = 0.1, optimum at a = 4, 60 seeds')
    res = {}
    for name, em_ in (('free', None), ('limited', 0.05)):
        O = np.zeros((60, 61, 2))
        for s in range(60):
            g = np.random.default_rng(s)
            mu, var = 0.0, 1.0
            O[s, 0] = mu, var
            for t in range(60):
                a = g.normal(size=(1, 20)) * var ** .5 + mu
                q = -0.5 * (a - 4) ** 2
                w = ex.e_step(q, ex.temperature(q, 0.1))
                m, v = ex.m_step(a, w)
                m, v = float(m[0]), max(float(v[0]), 1e-12)
                if em_:
                    m, v = ex.limited_m_step(mu, var, m, v, em_)
                mu, var = m, v
                O[s, t + 1] = mu, var
        res[name] = O
        for t in (10, 20, 40, 60):
            print(f'  {name:8s} round {t}: mean of the policy {O[:, t, 0].mean():.4f} (se {se(O[:, t, 0]):.4f}), median sd {np.median(O[:, t, 1] ** .5):.4f}')
    d = res['limited'][:, 60, 0] - res['free'][:, 60, 0]
    print(f'  paired difference of the means at round 60: {d.mean():.4f} (se {se(d):.4f})')
    mu, var, exact = 0.0, 1.0, [[0.0, 1.0]]
    klab = lambda m, v, m0, v0: 0.5 * (v / v0 + (m - m0) ** 2 / v0 - 1 - math.log(v / v0))
    for t in range(60):
        f = lambda lh: (lambda h: ((mu / var + 4 / h) / (1 / var + 1 / h), 1 / (1 / var + 1 / h)))(math.exp(lh))
        lh = brentq(lambda z: klab(*f(z), mu, var) - 0.1, -40, 20)
        mu, var = f(lh)
        exact.append([mu, var ** .5])
    print(f'  exact expectations: mean {exact[10][0]:.3f} after 10 rounds, {exact[20][0]:.3f} after 20, {exact[60][0]:.4f} after 60, sd {exact[60][1]:.4f}')
    DATA['runs'] = {k: {'mu': r(v[:, :, 0].mean(0), 4), 'se': r([se(v[:, t, 0]) for t in range(61)], 4), 'sd': r(np.median(v[:, :, 1] ** .5, axis=0), 5)} for k, v in res.items()}
    DATA['runs']['exact'] = {'mu': r([e[0] for e in exact], 4), 'sd': r([e[1] for e in exact], 5)}


# ---------------------------------------------------------------- 3.6.6
def smc():
    section('3.6.6 sequential Monte Carlo on the road map, eta = 1')
    P, R = ex.road_map()
    prior = np.full((6, 2), 0.5)
    exact = DATA['paths']['first']
    rng = np.random.default_rng(7)
    N, s, first, hist = 8, np.zeros(8, int), None, []
    for t in range(3):
        a = (rng.random(N)[:, None] > prior[s].cumsum(axis=1)[:, :-1]).sum(axis=1)
        first = a if first is None else first
        w = np.exp(R[s, a] - R[s, a].max())
        w /= w.sum()
        s2 = (rng.random(N)[:, None] > P[s, a].cumsum(axis=1)[:, :-1]).sum(axis=1)
        keep = np.sort(rng.choice(N, N, p=w))
        hist.append({'from': s.tolist(), 'a': a.tolist(), 'to': s2.tolist(), 'w': r(w, 4), 'ess': float(1 / (w ** 2).sum()), 'keep': keep.tolist(), 'first0': first.tolist(), 'first': first[keep].tolist()})
        s, first = s2[keep], first[keep]
        print(f'  move {t + 1}: ESS {hist[-1]["ess"]:.2f} of 8; survivors whose first move was up: {(first == 0).sum()} of 8')
    err = []
    for N in (8, 32, 128, 512, 2048):
        e = np.array([ex.smc_first_action(P, R, prior, 1.0, 3, 0, N, np.random.default_rng(k))[0] for k in range(400)])
        rm = math.sqrt(np.mean((e - exact) ** 2))
        err.append([N, rm, e.mean(), se(e)])
        if N == 8:
            far = abs(np.mean(first == 0) - exact)
            print(f'  the run of the scene (seed 7) misses by {far:.4f}; of 400 runs with 8 particles {np.mean(np.abs(e - exact) >= far - 1e-9):.4f} miss by at least as much')
        print(f'  N = {N:5d}: mean {e.mean():.4f} (se {se(e):.4f}), exact {exact:.4f}, root mean squared error {rm:.4f}')
    slope = np.polyfit(np.log([q[0] for q in err]), np.log([q[1] for q in err]), 1)[0]
    print(f'  slope of the error on log-log axes {slope:.3f}')
    PL, RL = ex.lottery()
    e = np.array([ex.smc_first_action(PL, RL, np.full((4, 2), .5), 1.0, 2, 0, 2048, np.random.default_rng(k))[1] for k in range(100)])
    print(f'  the lottery, 2,048 particles, 100 runs: share of the ticket {e.mean():.4f} (se {se(e):.4f}); posterior {DATA["lot"]["ticket"]:.4f}, variational policy {DATA["lot"]["q"]:.4f}')
    assert abs(e.mean() - DATA['lot']['ticket']) < 4 * se(e) + 0.005
    DATA['smc'] = {'hist': hist, 'err': [r(q, 5) for q in err], 'lot': r([e.mean(), se(e)], 5)}


# ---------------------------------------------------------------- 3.6.7
def awr():
    section('3.6.7 one policy for two states: which states does the weighted fit listen to?')
    Q = np.array([[5.0, 4.0], [0.0, 1.5]])
    V = Q.mean(axis=1, keepdims=True)
    forms = {'q': np.exp(Q), 'norm': np.exp(Q) / np.exp(Q).sum(axis=1, keepdims=True), 'adv': np.exp(Q - V)}
    DATA['awr'] = {}
    for k, w in forms.items():
        p = w[:, 1].sum() / w.sum()
        share = w.sum(axis=1) / w.sum()
        res = minimize(lambda z: -(w * np.log([1 / (1 + math.exp(z[0])), 1 / (1 + math.exp(-z[0]))])).sum() / w.sum(), [0.0], tol=1e-12)
        assert np.isclose(1 / (1 + math.exp(-res.x[0])), p, atol=1e-5)
        value = float(np.mean((1 - p) * Q[:, 0] + p * Q[:, 1]))
        DATA['awr'][k] = {'w': r(w), 'p': p, 'share': r(share), 'value': value}
        print(f'  {k:5s}: weights {w.round(3).tolist()}, share of the two states {share.round(3)}, fitted P(right) = {p:.4f}, mean Q {value:.4f}')
    a = np.exp(Q - V) / np.exp(Q - V).sum(axis=1, keepdims=True)
    assert np.allclose(a, forms['norm'])
    print('  after dividing by Z(s), exp(Q) and exp(Adv) give the same policy, state by state; the best single policy is always right, mean Q 2.75 against 2.5')


# ---------------------------------------------------------------- 3.6.8.2
def soft():
    section('3.6.8.2 one state, Q = (1, 0.8, 0)')
    Q = np.array([[1, 0.8, 0]])
    f = lambda p, al: float(p @ Q[0] + al * entropy(p))
    al = 0.5
    V, pi = ex.soft_max(Q, al)
    print(f'  alpha = 0.5: softmax {pi[0].round(4)}, V = {V[0]:.4f}')
    tab = {}
    for name, p in (('uniform', np.full(3, 1 / 3)), ('greedy', np.array([1.0, 0, 0])), ('softmax', pi[0])):
        tab[name] = r([p @ Q[0], al * entropy(p), f(p, al)])
        print(f'    {name:8s} mean Q {p @ Q[0]:.4f} + 0.5 H {al * entropy(p):.4f} = {f(p, al):.4f}')
    assert np.isclose(f(pi[0], al), V[0])
    rng = np.random.default_rng(0)
    assert max(f(p, al) for p in rng.dirichlet(np.ones(3), 20000)) <= V[0]
    curve = []
    for al in np.exp(np.linspace(math.log(0.01), math.log(10), 121)):
        V, p = ex.soft_max(Q, al)
        assert 1 - 1e-12 <= V[0] <= 1 + al * math.log(3) + 1e-12
        curve.append(r([al, V[0], V[0] - al * math.log(3), *p[0]], 5))
    print(f'  alpha 0.01: V {curve[0][1]}, minus alpha log 3: {curve[0][2]}, policy {curve[0][3:]}; alpha 10: V {curve[-1][1]}, minus alpha log 3: {curve[-1][2]} (mean of Q {Q.mean():.4f}), policy {curve[-1][3:]}')
    DATA['soft'] = {'pi': r(pi[0]), 'V': float(ex.soft_max(Q, 0.5)[0][0]), 'tab': tab, 'curve': curve}


def grid():
    section('3.6.8.2 the 3 x 4 grid, slip 0.1 to each side, gamma = 0.9: exact soft-optimal policies')
    P, R, cells = ex.grid_world()
    n, g = len(cells), 0.9
    start, door = cells.index((2, 0)), cells.index((0, 2))
    out = {'cells': cells, 'sol': []}

    def solve(al, form):
        V = np.zeros(n + 1)
        for _ in range(1500):
            Q = ex.soft_backup(P, R, g, V)
            v, pi = ex.soft_max(Q, al)
            new = v - (al * math.log(4) if form == 'kl' else 0)
            new[-1] = 0
            done = np.abs(new - V).max() < 1e-12 * max(1, al)
            V = new
            if done:
                break
        T = np.einsum('sa,sax->sx', pi, P)
        ret = np.linalg.solve(np.eye(n + 1) - g * T, (pi * R).sum(axis=1))
        d = np.zeros(n + 1)
        d[start] = 1
        d = d @ np.linalg.matrix_power(T, 50)
        ent = np.mean([entropy(p) for p in pi[:n]]) / math.log(4)
        return {'V': r(V[:n], 5), 'pi': r(pi[:n], 5), 'ret': float(ret[start]), 'over': float(d[-1]), 'ent': ent}
    alphas = [0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 1, 2, 5, 20]
    for al in alphas:
        row = {'alpha': al, 'ent': solve(al, 'ent'), 'kl': solve(al, 'kl')}
        out['sol'].append(row)
        e, k = row['ent'], row['kl']
        print(f'  alpha {al:6.3f} | entropy bonus: reward {e["ret"]:+.4f}, over within 50 moves {e["over"]:.3f}, mean H/log 4 {e["ent"]:.3f}, at the door {np.round(e["pi"][door], 3)} | KL to uniform: reward {k["ret"]:+.4f}, over {k["over"]:.3f}, H/log 4 {k["ent"]:.3f}, at the door {np.round(k["pi"][door], 3)}')
    assert out['sol'][-1]['kl']['ent'] > 0.9999 and out['sol'][-1]['ent']['pi'][door][3] < 0.01
    # the conditions behind 22 against 100 percent: the size of the rewards, the discount and the cut-off of 50 moves
    def chain(al, form, scale=1.0, disc=g):
        V = np.zeros(n + 1)
        for _ in range(20000):
            v, pi = ex.soft_max(ex.soft_backup(P, R * scale, disc, V), al)
            new = v - (al * math.log(4) if form == 'kl' else 0)
            new[-1] = 0
            if np.abs(new - V).max() < 1e-12:
                break
            V = new
        T = np.einsum('sa,sax->sx', pi, P)
        over = lambda m: np.linalg.matrix_power(T, m)[start, -1]
        return over(50), over(100), over(500), np.linalg.solve(np.eye(n) - T[:n, :n], np.ones(n))[start]
    for lab, kw in (('as on the page', {}), ('rewards times 10', {'scale': 10.0}), ('gamma = 0.8', {'disc': 0.8})):
        for form in ('ent', 'kl'):
            o = chain(0.1, form, **kw)
            print(f'  alpha = 0.1, {lab}, {form}: over within 50, 100, 500 moves {o[0]:.4f}, {o[1]:.4f}, {o[2]:.4f}; mean length {o[3]:.2f} moves')
    assert np.isclose(chain(0.1, 'ent', scale=10.0)[0], chain(0.01, 'ent')[0])
    uni = np.full((n + 1, 4), 0.25)
    T = np.einsum('sa,sax->sx', uni, P)
    d = np.zeros(n + 1)
    d[start] = 1
    print(f'  uniform policy: over within 50 moves {(d @ np.linalg.matrix_power(T, 50))[-1]:.3f}')
    # without an end the constant is harmless: the same grid with every ending replaced by a restart in the start cell
    P2 = P[:n, :, :n].copy()
    P2[:, :, start] += P[:n, :, n]
    for al in (0.1, 20):
        a, b = np.zeros(n), np.zeros(n)
        for _ in range(3000):
            va, pa = ex.soft_max(R[:n] + g * P2 @ a, al)
            vb, pb = ex.soft_max(R[:n] + g * P2 @ b, al)
            a, b = va, vb - al * math.log(4)
        assert np.allclose(pa, pb, atol=1e-9) and np.allclose(a - b, al * math.log(4) / (1 - g))
        print(f'  restart instead of ending, alpha = {al}: both forms give the same policy (largest difference {np.abs(pa - pb).max():.1e}), H/log 4 {np.mean([entropy(p) for p in pa]) / math.log(4):.4f}')
    out['start'], out['door'] = start, door
    DATA['grid'] = out

    section('3.6.8.2 to 3.6.8.4 soft policy iteration on the grid, alpha = 0.02')
    hist = ex.soft_policy_iteration(P, R, g, 0.02, 12)
    vs = hist[-1][1]
    rows = []
    for k, (pi, V, Q) in enumerate(hist[:7]):
        rows.append({'V': r(V[:n], 5), 'pi': r(pi[:n], 5), 'gap': float(np.abs(V - vs).max())})
        print(f'  round {k}: V(start) = {V[start]:+.4f}, largest gap to V* {rows[-1]["gap"]:.2e}, H at the start {entropy(pi[start]):.3f}')
    for (_, _, a), (_, _, b) in zip(hist, hist[1:]):
        assert (b >= a - 1e-12).all()
    # evaluation by repeated backups of (3.151), from Q = 0, for the uniform policy
    pi = hist[0][0]
    Q, errs = np.zeros_like(R), []
    ent = np.full(n + 1, math.log(4))
    ent[-1] = 0
    for k in range(61):
        errs.append(float(np.abs(Q - hist[0][2]).max()))
        Q = R + g * P @ ((pi * Q).sum(axis=1) + 0.02 * ent)
    assert all(b <= 0.9 * a + 1e-12 for a, b in zip(errs, errs[1:]))
    print(f'  repeated backups of (3.151) for the uniform policy: largest error {errs[0]:.4f}, {errs[10]:.4f} after 10, {errs[60]:.1e} after 60')
    q0 = hist[0][2][start]
    print(f'  the start cell after round 0: Q = {q0.round(4)}, softmax(Q / 0.02) = {hist[1][0][start].round(4)}, softmax(Q / 1) = {softmax(q0).round(4)}')
    DATA['softpi'] = {'rows': rows, 'opt': r(vs[:n], 5), 'q0': r(q0, 5), 'p1': r(hist[1][0][start], 5)}


# ---------------------------------------------------------------- 3.6.8.3 to 3.6.8.5
def sac():
    section('3.6.8 one transition through the three losses (numbers chosen by hand)')
    g, al = 0.9, 0.2
    y = -0.5 + g * (min(2.0, 1.6) - al * (-0.3))
    l1, l2 = (1.2 - y) ** 2, (0.7 - y) ** 2
    actor = al * 0.4 - (1.3 + 0.9) / 2
    print(f'  y = -0.5 + 0.9 (1.6 + 0.06) = {y:.4f}; critic losses {l1:.4f}, {l2:.4f}; actor loss 0.2 * 0.4 - 1.1 = {actor:.4f}')
    print(f'  temperature: J = -alpha (log pi + H_bar) with log pi = 0.4, H_bar = -1: slope -(0.4 - 1) = {-(0.4 - 1):+.2f}, so descent lowers alpha')
    print(f'  a uniform density of width e^-1 = {math.exp(-1):.4f} has entropy -1; the whole interval (-1, 1) has {math.log(2):.4f}')

    section('Algorithm 11 against dynamic programming: 20 seeds, 4,000 steps')
    d = json.loads((BOOK / 'data' / 'ch03c-sac-2026-12-22.json').read_text())
    marks, runs = d['cfg']['marks'], {}
    vstar, a, dens = tr.optimal()
    print(f'  soft-optimal value averaged over the 101 grid states {vstar.mean():.4f}')
    # the best that squashed Gaussians can do: exact soft policy iteration with projection (3.166)
    mu, ls = np.zeros(101), np.zeros(101)
    last = None
    for it in range(40):
        V, *_ = tr.evaluate(mu, ls)
        if last is not None and np.abs(V - last).max() < 1e-7:
            break
        last = V
        nodes = np.broadcast_to(a, (101, len(a)))
        Q = tr.reward(tr.S[:, None], nodes) + tr.GAMMA * tr.expected_next(V, nodes)

        def loss(p, i):
            act, lp = tr.squashed(np.array([p[0]]), np.array([p[1]]))
            return float((tr.ALPHA * lp[0] - np.interp(act[0], a, Q[i])) @ tr.E_W)
        for i in range(101):
            z = minimize(loss, [mu[i], ls[i]], args=(i,), method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-10))
            mu[i], ls[i] = z.x
    best = float(np.mean(vstar - V))
    print(f'  best squashed Gaussian policy (exact projection, {it} rounds): V* - V = {best:.4f}')
    for n in ('2', '1'):
        gp, bi = np.array(d['runs'][n]['gap']), np.array(d['runs'][n]['bias'])
        runs[n] = {'gap': r(gp.mean(1), 5), 'gse': r([se(x) for x in gp], 5), 'bias': r(bi.mean(1), 5), 'bse': r([se(x) for x in bi], 5)}
        for m, x, z in zip(marks, gp, bi):
            print(f'  {n} critic(s), step {m:4d}: V* - V_pi {x.mean():.4f} (se {se(x):.4f}); critic minus truth {z.mean():+.4f} (se {se(z):.4f})')
    G2, G1, B2, B1 = (np.array(d['runs'][n][k]) for k in ('gap', 'bias') for n in ('2', '1'))
    for j in (3, 5, 9):
        print(f'  step {marks[j]}: one critic minus two, paired: critic error {np.mean(B1[j] - B2[j]):+.4f} (se {se(B1[j] - B2[j]):.4f}), V* - V_pi {np.mean(G1[j] - G2[j]):+.4f} (se {se(G1[j] - G2[j]):.4f})')
    short = dict(tr.CFG, steps=500, marks=[0, 250])
    again = tr.train([0, 1], 2, short)
    old = np.array(d['runs']['2']['gap'])
    print(f'  short rerun of seeds 0 and 1: V* - V_pi at step 250 {again["gap"][1].round(4)}, saved {old[1][:2].round(4)}')
    assert np.allclose(again['gap'][0], old[0][:2], atol=1e-3)
    DATA['sac'] = {'marks': marks, 'runs': runs, 'best': best, 'vstar': float(vstar.mean()), 'paired': r([np.mean(B1[9] - B2[9]), se(B1[9] - B2[9]), np.mean(G1[9] - G2[9]), se(G1[9] - G2[9])], 5)}


def critics():
    section('3.6.8.3 why two critics: four actions, true Q = 0, critic errors N(0, 1), 400,000 draws')
    rng = np.random.default_rng(0)
    e = rng.normal(size=(2, 400_000, 4))
    rows = []
    for al in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10):
        p1 = np.exp((e[0] - e[0].max(1, keepdims=True)) / al)
        p1 /= p1.sum(1, keepdims=True)
        m = e.mean(0)
        p2 = np.exp((m - m.max(1, keepdims=True)) / al)
        p2 /= p2.sum(1, keepdims=True)
        one, two, other = (p1 * e[0]).sum(1), (p2 * e.min(0)).sum(1), (p1 * e[1]).sum(1)
        rows.append(r([al, one.mean(), two.mean(), other.mean()], 5))
        print(f'  alpha {al:5.2f}: error of the target, one critic {one.mean():+.4f} (se {se(one):.4f}), minimum of two {two.mean():+.4f} (se {se(two):.4f}), graded by an independent critic {other.mean():+.4f}')
    print(f'  limits: one critic, alpha to 0: E max of 4 normals = {np.max(e[0], 1).mean():.4f}; two critics, alpha to infinity: -1/sqrt(pi) = {-1 / math.sqrt(math.pi):.4f}')
    zero = brentq(lambda al: float((lambda p: (p * e.min(0)).sum(1).mean())((lambda z: z / z.sum(1, keepdims=True))(np.exp((e.mean(0) - e.mean(0).max(1, keepdims=True)) / al)))), 0.2, 1)
    print(f'  the error of the minimum of two crosses zero at alpha = {zero:.4f}')
    # one draw for the scene, selected: critic 1 has one clear favourite, and critic 2 disagrees with it (the page says so)
    for seed in range(1000):
        z = np.random.default_rng(seed).normal(size=(2, 4)).round(1)
        if z[0].max() > 1.2 and z[0].max() - np.sort(z[0])[-2] > 0.5 and z[1][z[0].argmax()] < 0 and np.argmax(z.mean(0)) != np.argmax(z[0]):
            break
    pa, pb = softmax(z[0] / 0.2), softmax(z.mean(0) / 0.2)
    print(f'  one draw (seed {seed}): critic 1 {z[0]}, critic 2 {z[1]}; policy of critic 1 {pa.round(3)}, target {pa @ z[0]:.3f}; policy of the average {pb.round(3)}, minimum {z.min(0)}, target {pb @ z.min(0):.3f}')
    DATA['critics'] = {'rows': rows, 'draw': r(z, 2), 'pa': r(pa), 'ta': float(pa @ z[0]), 'pb': r(pb), 'tb': float(pb @ z.min(0))}


def squash():
    section('3.6.8.4 the squashed Gaussian: u ~ N(0.4, 0.7^2), a = tanh(u)')
    mu, sd = 0.4, 0.7
    x = np.linspace(-9, 9, 6001)
    w = np.exp(-x * x / 2)
    w /= w.sum()
    a = np.linspace(-0.9999, 0.9999, 20001)
    u = np.arctanh(a)
    normal = np.exp(-0.5 * ((u - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
    dens = normal / (1 - a ** 2)
    print(f'  integral over a of the density of u: {np.trapezoid(normal, a):.4f}; with the factor 1 / (1 - a^2): {np.trapezoid(dens, a):.4f}')
    for uu in (0.4, 2.0):
        print(f'    at u = {uu}: a = {math.tanh(uu):.4f}, slope 1 - a^2 = {1 - math.tanh(uu) ** 2:.4f}, correction -log slope = {-math.log(1 - math.tanh(uu) ** 2):+.4f}')
    hist = np.histogram(np.tanh(mu + sd * np.random.default_rng(0).normal(size=1_000_000)), bins=20, range=(-1, 1), density=True)[0]
    cdf = lambda v: 0.5 * (1 + math.erf((math.atanh(v) - mu) / sd / math.sqrt(2))) if abs(v) < 1 else (v > 0) * 1.0
    exact = np.array([(cdf(-1 + 0.1 * (i + 1)) - cdf(-1 + 0.1 * i)) / 0.1 for i in range(20)])
    assert np.abs(hist - exact).max() < 0.02

    section('3.6.8.4 the actor loss on Q(a) = -2 (a - 0.6)^2, alpha = 0.2, with and without the correction')
    Q, al = (lambda v: -2 * (v - 0.6) ** 2), 0.2
    slope = lambda uu: 2 * (math.log(2) - uu - np.logaddexp(0, -2 * uu))

    def J(p, corrected):
        uu = p[0] + math.exp(p[1]) * x
        ent = p[1] + 0.5 * math.log(2 * math.pi * math.e) + (w @ slope(uu) if corrected else 0)
        return w @ Q(np.tanh(uu)) + al * ent
    g = (np.arange(400_000) + 0.5) / 200_000 - 1
    e = np.exp(Q(g) / al)
    Z = 2 * e.mean()
    opt = minimize(lambda p: -J(p, True), [0.5, -1], method='Nelder-Mead', options=dict(xatol=1e-9, fatol=1e-13, maxiter=9999))
    m, s = opt.x[0], math.exp(opt.x[1])
    ent = float((J(opt.x, True) - w @ Q(np.tanh(m + s * x))) / al)
    print(f'  best of all densities alpha log Z = {al * math.log(Z):.4f}; best squashed Gaussian {-opt.fun:.4f} at mu = {m:.3f}, sd = {s:.3f}; KL to the exact softmax {(al * math.log(Z) + opt.fun) / al:.4f}; its entropy {ent:.4f}')

    def train(corrected, steps=30001, lr=0.01):
        p, mo, ve, path = np.array([0.0, 0.0]), np.zeros(2), np.zeros(2), []
        for t in range(1, steps + 1):
            if t - 1 in (0, 100, 1000, 3000, 10000, 30000):
                path.append([t - 1, p[0], math.exp(p[1])])
            uu, sg = p[0] + math.exp(p[1]) * x, math.exp(p[1])
            aa = np.tanh(uu)
            du = -4 * (aa - 0.6) * (1 - aa ** 2) - (al * 2 * aa if corrected else 0)     # d/du of Q(tanh u) + alpha log(1 - tanh^2 u)
            grad = np.array([w @ du, w @ (du * sg * x) + al])
            mo, ve = 0.9 * mo + 0.1 * grad, 0.999 * ve + 0.001 * grad ** 2
            p = p + lr * mo / (1 - 0.9 ** t) / (np.sqrt(ve / (1 - 0.999 ** t)) + 1e-8)
        return path
    good, bad = train(True), train(False)
    out = lambda q: float(w @ (np.abs(np.tanh(q[1] + q[2] * x)) > 0.95))
    for name, path in (('corrected', good), ('uncorrected', bad)):
        print(f'  {name}: ' + '; '.join(f'step {q[0]}: mu {q[1]:.3f}, sd {q[2]:.4g}, mass beyond 0.95 {out(q):.3f}' for q in path))
    assert abs(good[-1][1] - m) < 1e-3 and abs(good[-1][2] - s) < 1e-3 and all(b[2] > a[2] for a, b in zip(bad[1:], bad[2:]))
    print(f'  mean Q: corrected {w @ Q(np.tanh(good[-1][1] + good[-1][2] * x)):.4f}, uncorrected at step 30,000 {w @ Q(np.tanh(bad[-1][1] + bad[-1][2] * x)):.4f}')
    b = bad[-1]
    print(f'  uncorrected objective as the sd grows at mu = 0: ' + ', '.join(f'sd {q:.0e}: {J([0, math.log(q)], False):.3f}' for q in (1, 1e2, 1e4, 1e6, 1e8)))
    DATA['squash'] = {'opt': r([m, s, ent]), 'good': [r(q + [out(q)], 5) for q in good], 'bad': [r(q + [out(q)], 5) for q in bad], 'wrongmass': float(np.trapezoid(normal, a)), 'Z': Z}

    section('3.6.8.4 the noise term: sd, not variance, and the two gradient estimators')
    n = np.random.default_rng(0).normal(size=1_000_000)
    print(f'  sigma = 0.5: variance of mu + sigma^2 eps {np.var(0.25 * n):.4f}, of mu + sigma eps {np.var(0.5 * n):.4f} (sigma^2 = 0.25)')
    eps = np.random.default_rng(1).normal(size=200_000)
    uu = m0 = 0.0
    uu, sg = 0.0 + 1.0 * eps, 1.0
    aa = np.tanh(uu)
    lp = -0.5 * eps ** 2 - 0.5 * math.log(2 * math.pi) - slope(uu)
    f = al * lp - Q(aa)                                      # the actor loss (3.167) for one sample, minimised
    rep = al * 2 * aa + 4 * (aa - 0.6) * (1 - aa ** 2)       # d/dmu through the sample
    sco = f * eps                                            # score function; the extra term E[d log pi / d mu] is zero
    base = (f - f.mean()) * eps
    xx = x
    truth = w @ (al * 2 * np.tanh(xx) + 4 * (np.tanh(xx) - 0.6) * (1 - np.tanh(xx) ** 2))
    print(f'  gradient for mu at mu = 0, sd = 1: exact {truth:.4f}; reparameterised {rep.mean():.4f}, sd {rep.std():.3f}; score function {sco.mean():.4f}, sd {sco.std():.3f}; with a baseline {base.mean():.4f}, sd {base.std():.3f}')
    assert abs(rep.mean() - truth) < 5 * se(rep) and abs(sco.mean() - truth) < 5 * se(sco)


def temperature():
    section('3.6.8.5 the temperature loss: one state, Q = (1, 0.8, 0), target entropy 0.8')
    Q = np.array([1, 0.8, 0])
    H = lambda al: entropy(softmax(Q / al))
    star = brentq(lambda al: H(al) - 0.8, 0.02, 5)
    al, rows = 1.0, []
    for k in range(41):
        rows.append(r([al, H(al), *softmax(Q / al)], 5))
        al = al * math.exp(-1.0 * (H(al) - 0.8))
    print(f'  alpha* = {star:.4f}, policy {softmax(Q / star).round(4)}')
    for k in (0, 1, 2, 5, 10, 40):
        print(f'  step {k}: alpha {rows[k][0]:.4f}, entropy {rows[k][1]:.4f}, slope of J {rows[k][1] - 0.8:+.4f}')
    assert abs(rows[40][0] - star) < 1e-4
    DATA['temp'] = {'star': star, 'rows': rows, 'pstar': r(softmax(Q / star))}
    # ten times larger rewards need a ten times larger temperature for the same policy
    s10 = brentq(lambda al: entropy(softmax(10 * Q / al)) - 0.8, 0.02, 50)
    print(f'  rewards times 10: alpha* = {s10:.4f}')


# ---------------------------------------------------------------- 3.6.9
def efe():
    section('3.6.9 active inference: which of two arms pays (z = L or R)? look, or pull the left arm')
    pz = np.array([0.5, 0.5])
    lik = {'look': np.array([[0.95, 0.05, 0, 0], [0.05, 0.95, 0, 0]]), 'pull': np.array([[0, 0, 0.8, 0.2], [0, 0, 0.2, 0.8]])}
    Rw = np.array([0, 0, 0.5, 0])                            # cue says L, cue says R, pays, does not pay
    po = np.exp(Rw) / np.exp(Rw).sum()
    print(f'  preferred outcomes p(o) = exp(R(o)) / Z = {po.round(4)}')
    DATA['efe'] = {}
    for a, L in lik.items():
        joint = pz[:, None] * L
        q_o = joint.sum(axis=0)
        ok = q_o > 0
        post = joint[:, ok] / q_o[ok]
        mi = float(sum(q * kl(post[:, i], pz) for i, q in enumerate(q_o[ok])))
        extr = float(-(q_o[ok] * np.log(po[ok])).sum())
        printed = 0.0                                        # E KL(q(z|o) || p(z|o)) with q the exact posterior
        DATA['efe'][a] = r([mi, extr, extr + printed, extr - mi, *q_o])
        print(f'  {a}: q(o) = {q_o.round(3)}, information about z {mi:.4f}, -E log p(o) = {extr:.4f}; (3.172) with exact posteriors {extr + printed:.4f}; with minus the information {extr - mi:.4f}')
    L, Pm = DATA['efe']['look'], DATA['efe']['pull']
    assert L[2] > Pm[2] and L[3] < Pm[3]
    print(f'  pulling at once pays with probability 0.5; after looking, the better arm pays with probability {0.95 * 0.8 + 0.05 * 0.2:.3f}')
    # an approximate posterior that ignores a noisier cue pays less in the printed first term, so it prefers less informative actions
    for rel in (0.95, 0.75, 0.5):
        q = np.array([0.5, 0.5])                             # an agent that keeps its prior whatever it sees
        print(f'    a belief that never updates: E KL(q || posterior) = {kl(q, [rel, 1 - rel]):.4f} for a cue of reliability {rel}')


def self_checks():
    section('self-check 1: work pays 0.5, the ticket pays 2 with probability 0.2, eta = 1 and eta = 0.5')
    for h in (1.0, 0.5):
        t, wk = 0.2 * math.exp(2 / h) + 0.8, math.exp(0.5 / h)
        v = math.exp(0.4 / h)
        print(f'  eta {h}: weights ticket {t:.4f}, work {wk:.4f}: posterior ticket {t / (t + wk):.4f}, win given ticket {0.2 * math.exp(2 / h) / t:.4f}; variational {v / (v + wk):.4f}')
    P, R = ex.lottery(0.2, 2, 0.5)
    for h in (1.0, 0.5):
        a, b = (ex.backward(P, R, np.full((4, 2), .5), h, 2, o)[0][0][0, 1] for o in (True, False))
        print(f'    by messages: {a:.4f}, {b:.4f}')

    section('self-check 2: stay (reward 0) or exit (reward 1), gamma = 0.9')
    for al in (0.02, 0.1, 0.2, 1.0):
        res = []
        for c in (0, al * math.log(2)):
            v = brentq(lambda v: al * np.logaddexp(0.9 * v / al, 1 / al) - c - v, -5, 200 * max(1, al))
            res.append([v, 1 / (1 + math.exp((0.9 * v - 1) / al))])
        print(f'  alpha {al}: entropy form V = {res[0][0]:.4f}, P(exit) = {res[0][1]:.4f}; KL form V = {res[1][0]:.4f}, P(exit) = {res[1][1]:.4f}')
    a0 = brentq(lambda al: 1 + al * math.log(2) - 1 / 0.9, 0.01, 1)
    print(f'  P(exit) = 1/2 in the entropy form where 0.9 V = 1, V = 1 + alpha log 2: alpha = {(1 / 0.9 - 1) / math.log(2):.4f}')
    x = brentq(lambda z: z ** (1 / 0.9) - z - 1, 1, 100)     # large alpha: e^{v} = e^{0.9 v} + 1
    print(f'  alpha to infinity, entropy form: P(exit) tends to {1 / (1 + x):.4f}')
    assert np.isclose(a0, (1 / 0.9 - 1) / math.log(2))

    section('self-check 3: MPO by hand, actions 0, 1, 2 with Q = 0, 1, 2 and eta = 1')
    a = np.array([[0.0, 1, 2]])
    w = ex.e_step(a, 1.0)
    mu, var = ex.m_step(a, w)
    k = float((w * np.log(3 * w)).sum())
    print(f'  weights {w[0].round(4)}, ESS {ex.ess(w)[0]:.4f}, mean {mu[0]:.4f}, variance {var[0]:.4f}, KL {k:.4f}')
    for h in (0.5, 1.0, 2.0):
        ww = ex.e_step(a, h)
        print(f'    eta {h}: KL {float((ww * np.log(3 * ww)).sum()):.4f}, g(eta) for epsilon = 0.1: {h * 0.1 + h * math.log(np.mean(np.exp(a / h))):.4f}')
    h = float(ex.temperature(a, 0.1))
    ww = ex.e_step(a, h)
    print(f'    epsilon = 0.1: eta = {h:.4f}, weights {ww[0].round(4)}, ESS {ex.ess(ww)[0]:.4f}')

    section('self-check 4: MPO with actions from the buffer, Q = (1, 0.5, 0), eta = 1, uniform buffer')
    q = np.array([1, 0.5, 0])
    print(f'  every round returns {softmax(q).round(4)}; the right method after 5 rounds {softmax(5 * q).round(4)}')
    b = np.array([0.7, 0.2, 0.1])
    print(f'  a buffer that is 70, 20, 10 percent gives {(b * np.exp(q) / (b @ np.exp(q))).round(4)}; one with action 1 missing (0, 0.5, 0.5) gives {(np.array([0, .5, .5]) * np.exp(q) / (np.array([0, .5, .5]) @ np.exp(q))).round(4)}')

    section('self-check 5: off-policy without importance weights; two-step returns')
    # one state s, buffer action b in {0, 1} with r = (0, 1), next state x where actions pay (0, 2); behaviour (0.9, 0.1), policy (0.2, 0.8)
    beh, pol, rx = np.array([0.9, 0.1]), np.array([0.2, 0.8]), np.array([0, 2.0])
    print(f'  one-step target with a fresh action: r + 0.9 * {pol @ rx:.2f} = r + {0.9 * pol @ rx:.3f}; with the stored next action: r + {0.9 * beh @ rx:.3f}; stored with weights pi / b: r + {0.9 * (beh * pol / beh) @ rx:.3f}')


if __name__ == '__main__':
    paths()
    lottery()
    em()
    mpo()
    smc()
    awr()
    soft()
    grid()
    sac()
    critics()
    squash()
    temperature()
    efe()
    self_checks()
    out = BOOK / 'assets' / 'ch03c-data.js'
    out.write_text('/* Written by checks/ch03c_checks.py. Do not edit by hand. */\nwindow.CH03C = ' + json.dumps(DATA, separators=(',', ':'), default=lambda x: x.item()) + ';\n')
    print('\nall assertions passed')
