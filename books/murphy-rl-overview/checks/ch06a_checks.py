"""Every number on the "RL for LLMs" page (Chapter 6, Sections 6.1 and 6.2) of the Murphy RL companion.

    .venv/bin/python books/murphy-rl-overview/checks/ch06a_checks.py > books/murphy-rl-overview/data/ch06a-checks-2026-12-22.txt

Writes assets/ch06a-data.js (window.CH06A) for the scenes and widgets. Seeded and deterministic; under a minute on a laptop.
The trained comparison is made by checks/ch06a_train.py; this script reads its file and reruns one arm.
"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / 'code'))
import ch06a_examples as ex  # noqa: E402

DATA = {}
np.set_printoptions(precision=4, suppress=True, linewidth=170)
Y, IX = ex.RESPONSES, {y: i for i, y in enumerate(ex.RESPONSES)}
P, S = ex.response_probs(ex.REF), ex.scores(ex.REF)
LEN = np.array([len(y) for y in Y])
SUM = np.array([sum(map(int, y)) for y in Y])
R3 = ex.correct(3)
GOLD = 2 * R3 - 0.5 * LEN                                  # the graded reward: right and short
sig = lambda z: 1 / (1 + np.exp(-z))
norm = np.linalg.norm
cos = lambda a, b: float(a @ b / norm(a) / norm(b))


def section(title):
    print(f'\n== {title}')


def r(x, k=5):
    return np.round(np.asarray(x, float), k).tolist()


def name(d):
    return {(y or 'eos'): round(float(v), 4) for y, v in zip(Y, d)}


def logits_of(q):
    """Token logits whose response distribution is q (all q > 0)."""
    th = np.zeros((7, 3))
    for s, y in enumerate(ex.PREFIXES):
        th[s] = np.log([sum(q[i] for i, z in enumerate(Y) if z.startswith(y + c)) for c in '12'] + [q[IX[y]]])
    return th


# ---------------------------------------------------------------- 6.2.1 and 6.2.4.1
def views():
    section('6.2.4.1 the toy: 15 responses, prompt "make 3"')
    V = ex.values(ex.REF, R3)
    print('  probabilities', name(P), 'sum', P.sum())
    print('  values of prefixes', {k or 'start': round(float(v), 4) for k, v in V.items() if len(k) < 3})
    print('  P(correct) for targets 1..6:', r([P @ ex.correct(t) for t in range(1, 7)]))
    J = float(P @ R3)
    assert abs(V[''] - J) < 1e-15 and abs(J - 0.185) < 1e-12
    DATA['P'], DATA['V'], DATA['pt'] = r(P), {k: r(v) for k, v in V.items()}, r([P @ ex.correct(t) for t in range(1, 7)])

    section('6.2.4.1 the gradient in both views')
    a, b = ex.gradient_as_bandit(ex.REF, R3), ex.gradient_as_mdp(ex.REF, R3)
    print('  response view', a.reshape(7, 3).tolist())
    print('  largest difference between the views', np.abs(a - b).max(), ' |grad J| =', norm(a))
    assert np.abs(a - b).max() < 1e-15
    rng = np.random.default_rng(0)
    worst = 0
    for _ in range(1000):
        th, R = rng.normal(size=(7, 3)) * 2, rng.normal(size=15)
        g, h = ex.gradient_as_bandit(th, R), ex.gradient_as_mdp(th, R)
        worst = max(worst, np.abs(g - h).max())
    print('  1,000 random policies and rewards: largest difference', worst)
    assert worst < 1e-13
    # contribution of the responses to the three logits at the first token, grouped by first token
    first = np.array(['12'.find(y[0]) if y else 2 for y in Y])
    share = [[float(((P * R3)[first == k]) @ S[first == k][:, c]) for c in range(3)] for k in range(3)]
    print('  first-token logits, contributions of responses starting with 1, 2, eos:', r(share, 5))
    Q = [V['1'], V['2'], 0.0]
    print('  first token, token view: Q =', r(Q), ' Adv =', r(np.array(Q) - J), ' pi*Adv =', r(np.array([.5, .3, .2]) * (np.array(Q) - J)))
    assert np.allclose(np.array([.5, .3, .2]) * (np.array(Q) - J), a[:3])
    DATA['grad'], DATA['share'] = r(a), r(share)

    section('6.2.4.1 noise of one sampled response, |grad J| = 1: root of the total variance')
    noise = {}
    for lab, R in (('make 3', R3), ('graded', GOLD)):
        V = ex.values(ex.REF, R)
        g = ex.gradient_as_bandit(ex.REF, R)
        est = {'R for every token': np.zeros((15, 21)), 'R - V(prompt) for every token': np.zeros((15, 21)), 'R - V(prefix)': np.zeros((15, 21)), 'exact token advantage': np.zeros((15, 21))}
        for i, y in enumerate(Y):
            for t, (s, k) in enumerate(ex.steps(y)):
                d = np.zeros((7, 3))
                d[s] = -ex.token_policy(ex.REF)[s]
                d[s, k] += 1
                nxt = R[i] if k == 2 else V[y[:t + 1]]
                for nm, A in zip(est, (R[i], R[i] - V[''], R[i] - V[y[:t]], nxt - V[y[:t]])):
                    est[nm][i] += A * d.ravel()
        for nm, e in est.items():
            assert np.allclose(P @ e, g, atol=1e-12)
            noise[lab, nm] = float((P @ ((e - g) ** 2).sum(1)) ** 0.5 / norm(g))
            print(f'  {lab}: {nm:30s} {noise[lab, nm]:.3f}')
    DATA['noise1'] = r([noise['make 3', k] for k in est], 4)

    section('p. 151 (6.11): the state in which token t is chosen is s_{t-1}')
    print('  under (6.10) s_1 = "1" contains a_1, so pi(a_1 | s_1) would be the policy after the first token')


# ---------------------------------------------------------------- 6.2.2.3
def reward_model():
    section('6.2.2.3 Bradley-Terry on four responses, 100 comparisons of each pair, seed 0')
    items, truth = ['12', '111', 'eos', '11'], np.array([1.0, 0.5, 0.0, -1.0])
    assert np.allclose(truth, [GOLD[IX['12']], GOLD[IX['111']], GOLD[IX['']], GOLD[IX['11']]])
    i, j = np.array([0, 0, 0, 1, 1, 2]), np.array([1, 2, 3, 2, 3, 3])
    q = sig(truth[i] - truth[j])
    wins = np.random.default_rng(0).binomial(100, q)
    fit = ex.fit_bradley_terry(i, j, wins, 100 - wins, 4)
    print('  items', items, 'true scores', truth, 'win probabilities', q.round(3))
    print('  wins of the first', wins, 'fitted, mean 0', fit.round(3), ' fitted with eos = 0', (fit - fit[2]).round(3))
    many = np.array([ex.fit_bradley_terry(i, j, w, 100 - w, 4) for w in np.random.default_rng(1).binomial(100, q, (2000, 6))])
    d = many - many[:, 2:3]
    print('  2,000 repetitions: mean with eos = 0', d.mean(0).round(3), 'sd', d.std(0, ddof=1).round(3))
    ll = lambda s: float((wins * np.log(sig(s[i] - s[j])) + (100 - wins) * np.log(sig(s[j] - s[i]))).sum())
    print('  log-likelihood', ll(fit), 'after adding 5 to every score', ll(fit + 5))
    assert abs(ll(fit) - ll(fit + 5)) < 1e-9
    # no comparison between {12, 111} and {eos, 11}
    a, b = np.array([0, 2]), np.array([1, 3])
    w = wins[[0, 5]]
    sc = ex.fit_bradley_terry(a, b, w, 100 - w, 4)
    ll2 = lambda s: float((w * np.log(sig(s[a] - s[b])) + (100 - w) * np.log(sig(s[b] - s[a]))).sum())
    moved = sc + np.array([0, 0, 3, 3])
    print('  two islands: differences', (sc[0] - sc[1]).round(3), (sc[2] - sc[3]).round(3), ' log-likelihood', ll2(sc), ' after moving one island by 3', ll2(moved))
    assert abs(ll2(sc) - ll2(moved)) < 1e-9
    # always wins
    print('  a response that won all 100: log-likelihood at a lead of 5, 10, 20:', [round(float(100 * np.log(sig(z))), 5) for z in (5, 10, 20)])
    # (6.2), (6.3): mean probability instead of mean log-probability
    grid = np.linspace(-30, 30, 60001)
    A = 0.7 * sig(grid) + 0.3 * sig(-grid)
    B = 0.7 * np.log(sig(grid)) + 0.3 * np.log(sig(-grid))
    print(f'  p. 148: preferred 70 percent of the time. Mean probability grows to {A[-1]:.4f} at the edge of the grid, argmax {grid[A.argmax()]:.1f}; the log-likelihood peaks at {grid[B.argmax()]:.3f} = log(7/3) = {math.log(7 / 3):.3f}')
    print(f'  (6.7): p(1 > 2) + p(1 < 2) + product at equal scores = {0.5 + 0.5 + 0.25}')
    DATA['bt'] = {'wins': wins.tolist(), 'fit': r(fit - fit[2], 4), 'sd': r(d.std(0, ddof=1), 4), 'll': r(ll(fit), 3), 'ab': [r(sc[0] - sc[1], 3), r(sc[2] - sc[3], 3)]}


# ---------------------------------------------------------------- 6.2.4.9, (6.48), (6.41)
def tilt():
    section('(6.41) and (6.48): the KL-regularised optimum for the graded reward')
    print('  graded reward', name(GOLD), ' E_ref', P @ GOLD)
    W = P * np.exp(2 * GOLD)
    print('  beta 0.5: unnormalised weights', name(W), 'Z =', W.sum())
    DATA['gold'], DATA['w05'], DATA['Z05'] = r(GOLD), r(W), r(W.sum())
    DATA['tilt'] = {}
    for b in (100, 2, 1, 0.5, 0.25, 0.1, 0.05):
        q, v = ex.tilted(P, GOLD, b)
        assert abs(q @ GOLD - b * ex.kl(q, P) - v) < 1e-10
        print(f'  beta {b}: E[R] {q @ GOLD:.4f}, KL {ex.kl(q, P):.4f}, objective {v:.4f}, ', name(q))
        DATA['tilt'][str(b)] = {'q': r(q), 'R': r(q @ GOLD), 'kl': r(ex.kl(q, P)), 'obj': r(v)}
    print('  limit beta -> 0: 12 and 21 with 0.5 each; KL =', math.log(0.5 / 0.03))
    q, v = ex.tilted(P, GOLD, 0.5)
    th, reach, per = logits_of(q), {}, []
    pi, ref = ex.token_policy(th), ex.token_policy(ex.REF)
    for s, y in enumerate(ex.PREFIXES):
        reach[y] = float(np.prod([pi[u, k] for u, k in ex.steps(y)[:len(y)]]))
        per.append(reach[y] * ex.kl(pi[s], ref[s]))
    print('  chain rule: token KLs weighted by the visits of pi', r(per), 'sum', sum(per), 'KL of responses', ex.kl(q, P))
    assert abs(sum(per) - ex.kl(q, P)) < 1e-12
    DATA['chain'] = {'reach': r([reach[y] for y in ex.PREFIXES]), 'per': r(per), 'tok': r([ex.kl(pi[s], ref[s]) for s in range(7)])}

    section('the penalty with the KL the other way: max E[R] - beta KL(ref || pi), pi = beta ref / (lam - R)')
    b = 0.5
    lam = brentq(lambda z: (b * P / (z - GOLD)).sum() - 1, GOLD.max() + 1e-12, GOLD.max() + 100)
    f = b * P / (lam - GOLD)
    val = f @ GOLD - b * ex.kl(P, f)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        x = rng.dirichlet(np.full(15, 1.0))
        assert x @ GOLD - b * ex.kl(P, x) <= val + 1e-12
    print(f'  lam {lam:.4f}, E[R] {f @ GOLD:.4f}, KL(pi||ref) {ex.kl(f, P):.4f}, KL(ref||pi) {ex.kl(P, f):.4f}', name(f))
    print('  smallest ratio pi/ref: reverse', (q / P).min(), ' forward', (f / P).min(), ' largest', (q / P).max(), (f / P).max())
    DATA['fwd'] = {'q': r(f), 'R': r(f @ GOLD)}


# ---------------------------------------------------------------- 6.2.4.12
def direction():
    section('6.2.4.12 which KL to minimise, with a policy that cannot remember its own tokens')
    star, _ = ex.tilted(P, GOLD, 0.25)

    def mem(x):
        p = np.exp(x - x.max())
        p = p / p.sum()
        return np.array([np.prod([p[int(c) - 1] for c in y]) * (p[2] if len(y) < 3 else 1) for y in Y]), p
    out = {}
    for nm, f in (('KL(pi||star)', lambda x: ex.kl(mem(x)[0], star)), ('KL(star||pi)', lambda x: ex.kl(star, mem(x)[0]))):
        runs = [minimize(f, np.random.default_rng(k).normal(size=3) * 2, method='Nelder-Mead', options=dict(xatol=1e-10, fatol=1e-13, maxiter=6000)) for k in range(30)]
        best = min(runs, key=lambda o: o.fun)
        q, p = mem(best.x)
        ends = sorted({round(o.fun, 3) for o in runs})
        out[nm] = q
        print(f'  {nm}: tokens (1, 2, eos) {p.round(3)}, value {best.fun:.4f}, minima found from 30 starts {ends}, E[R] {q @ GOLD:.3f}, P(correct) {q @ R3:.3f}, effective responses {np.exp(-(q[q > 0] * np.log(q[q > 0])).sum()):.2f}', name(q))
        DATA.setdefault('dir', {})[nm] = {'q': r(q), 'p': r(p, 3), 'R': r(q @ GOLD, 3), 'c': r(q @ R3, 3)}
    print('  target star, beta 0.25:', name(star), 'E[R]', star @ GOLD, ' P(correct)', star @ R3, ' reference', P @ R3, ' effective responses of star', np.exp(-(star * np.log(star)).sum()), 'of ref', np.exp(-(P * np.log(P)).sum()))
    # exact forward solution: match expected token counts
    n1, n2, ne = (sum(star[i] * y.count(c) for i, y in enumerate(Y)) for c in ('1', '2', 'x'))
    ne = sum(star[i] for i, y in enumerate(Y) if len(y) < 3)
    print('  inclusive KL in closed form, expected token counts under star:', (np.array([n1, n2, ne]) / (n1 + n2 + ne)).round(4))
    DATA['dir']['star'] = {'q': r(star), 'R': r(star @ GOLD, 3), 'c': r(star @ R3, 3)}


# ---------------------------------------------------------------- 6.2.4.9 estimators
def estimators():
    section('(6.33) to (6.35): estimators of KL(q || p), q = optimum at beta, p = reference')
    DATA['kest'] = []
    for b in (8, 4, 2, 1, 0.5, 0.25):
        q, _ = ex.tilted(P, GOLD, b)
        lr = np.log(q / P)
        est = {'k1': lr, 'k2': 0.5 * lr ** 2, 'k3': np.exp(-lr) - 1 + lr, 'printed': np.exp(lr) - 1 - lr}
        row = {k: (float(q @ v), float((q @ (v - q @ v) ** 2) ** 0.5)) for k, v in est.items()}
        print(f'  beta {b}: KL {ex.kl(q, P):.4f} ', {k: (round(m, 4), round(s, 4)) for k, (m, s) in row.items()}, ' smallest k1', lr.min().round(3), 'k3', est['k3'].min().round(4))
        assert abs(row['k1'][0] - ex.kl(q, P)) < 1e-12 and abs(row['k3'][0] - ex.kl(q, P)) < 1e-12
        DATA['kest'].append({'b': b, 'kl': r(ex.kl(q, P)), **{k: r(v) for k, v in row.items()}})
    b0 = brentq(_sd_gap, 0.5, 8)
    q0 = ex.tilted(P, GOLD, b0)[0]
    print(f'  k1 and k3 are equally noisy at beta {b0:.3f}, KL {ex.kl(q0, P):.3f}')
    DATA['kcross'] = [r(ex.kl(q0, P), 3), r(float((q0 @ (np.log(q0 / P) - ex.kl(q0, P)) ** 2) ** 0.5), 3)]
    fine = []
    for b in np.geomspace(8, 0.5, 60):
        q, _ = ex.tilted(P, GOLD, b)
        lr, k = np.log(q / P), ex.kl(q, P)
        fine.append([k] + [float((q @ (v - q @ v) ** 2) ** 0.5) for v in (lr, 0.5 * lr ** 2, np.exp(-lr) - 1 + lr)])
    fine = np.array(fine)
    i = int(np.argmax(fine[:, 3] > fine[:, 1]))
    print(f'  drawn curves, 60 values of beta: k3 passes k1 between KL {fine[i - 1, 0]:.3f} and {fine[i, 0]:.3f}; at KL {fine[i, 0]:.3f} the standard deviations are', fine[i, 1:].round(3))
    assert fine[i - 1, 0] < ex.kl(q0, P) < fine[i, 0]
    DATA['kfine'] = r(fine, 4)
    print('  two outcomes, q = (1/2, 1/2), p = (1/4, 3/4): KL', 0.5 * math.log(2) + 0.5 * math.log(2 / 3), ' (r - 1) - log r with r = q/p has mean', 0.5 * (2 - 1 - math.log(2)) + 0.5 * (2 / 3 - 1 - math.log(2 / 3)), ' with r = p/q', 0.5 * (0.5 - 1 - math.log(0.5)) + 0.5 * (1.5 - 1 - math.log(1.5)))

    section('gradients through the estimators, samples held fixed')
    q, _ = ex.tilted(P, GOLD, 0.5)
    th = logits_of(q)
    Sq, lr = ex.scores(th), np.log(q / P)
    grad = {'k1': q @ Sq, 'k2': (q * lr) @ Sq, 'k3': (q * (1 - np.exp(-lr))) @ Sq}
    h, num = 1e-5, {'KL(q||p)': np.zeros(21), 'KL(p||q)': np.zeros(21)}
    for k in range(21):
        e = np.zeros(21)
        e[k] = h
        A, B = ex.response_probs(th + e.reshape(7, 3)), ex.response_probs(th - e.reshape(7, 3))
        num['KL(q||p)'][k] = (ex.kl(A, P) - ex.kl(B, P)) / (2 * h)
        num['KL(p||q)'][k] = (ex.kl(P, A) - ex.kl(P, B)) / (2 * h)
    print('  |mean gradient| k1', norm(grad['k1']), 'k2', norm(grad['k2']), 'k3', norm(grad['k3']))
    print('  k2 against the gradient of KL(q||p):', np.abs(grad['k2'] - num['KL(q||p)']).max(), '; k3 against KL(p||q):', np.abs(grad['k3'] - num['KL(p||q)']).max(), '; cosine of k3 with the gradient of KL(q||p)', cos(grad['k3'], grad['k2']))
    assert norm(grad['k1']) < 1e-14 and np.abs(grad['k2'] - num['KL(q||p)']).max() < 1e-7 and np.abs(grad['k3'] - num['KL(p||q)']).max() < 1e-7
    DATA['kgrad'] = {'k2': r(norm(grad['k2']), 3), 'k3': r(norm(grad['k3']), 3), 'cos': r(cos(grad['k3'], grad['k2']), 3), 'g2': r(grad['k2'][:3], 4), 'g3': r(grad['k3'][:3], 4)}
    print('  at the first token: k2', grad['k2'][:3], 'k3', grad['k3'][:3])


def _sd_gap(b):
    q, _ = ex.tilted(P, GOLD, b)
    lr = np.log(q / P)
    k3 = np.exp(-lr) - 1 + lr
    k = ex.kl(q, P)
    return q @ (lr - k) ** 2 - q @ (k3 - k) ** 2


# ---------------------------------------------------------------- 6.2.4.2 to 6.2.4.6
HOWS = ('reinforce', 'critic', 'dr_grpo', 'rloo', 'grpo')


def group():
    section('one group of four, prompt make 3: responses 111, eos, 112, 2, rewards 1, 0, 0, 0')
    assert [R3[IX[y]] for y in ('111', '', '112', '2')] == [1, 0, 0, 0]
    for R in ([1, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 0]):
        print('  rewards', R, {h: ex.advantages(np.array([R], float), h, V=0.185)[0].round(3).tolist() for h in HOWS})
    A = np.array([1.0, 0, 0, 0])
    print('  with the n - 1 standard deviation', ((A - A.mean()) / A.std(ddof=1)).round(3), '; one success among 8:', 7 / 8 / math.sqrt(7 / 64), 'sqrt 7', math.sqrt(7))
    p4 = [P @ R3, 0.9]
    print('  share of silent groups, J = 4: p = 0.185', p4[0] ** 4 + (1 - p4[0]) ** 4, ' p = 0.9', 0.9 ** 4 + 0.1 ** 4)

    section('exact mean and noise of the update from one group of four (all 50,625 groups listed)')
    beta9 = brentq(lambda b: ex.tilted(P, R3, b)[0] @ R3 - 0.9, 0.05, 5)
    easy = logits_of(ex.tilted(P, R3, beta9)[0])
    assert abs(ex.response_probs(easy) @ R3 - 0.9) < 1e-9
    DATA['upd'] = {}
    for lab, th, R in (('p = 0.185', ex.REF, R3), ('p = 0.9', easy, R3), ('graded', ex.REF, GOLD)):
        g = ex.gradient_as_bandit(th, R)
        print(f'  {lab}: |grad J| {norm(g):.4f}')
        for h in HOWS + ('grpo/len',):
            m, v = ex.exact_update(th, R, h.split('/')[0], per_length='/' in h)
            rmse = (v + norm(m - g) ** 2) ** 0.5 / norm(g)
            print(f'    {h:10s} length {norm(m) / norm(g):.4f}, cosine {cos(m, g):.4f}, noise / |mean| {v ** 0.5 / norm(m):.3f}, rmse / |grad| {rmse:.3f}, at the first token {m[:3].round(4)}')
            DATA['upd'][f'{lab}|{h}'] = {'len': r(norm(m) / norm(g), 4), 'cos': r(cos(m, g), 4), 'noise': r(v ** 0.5 / norm(m), 3), 'root': r(m[:3], 4)}
            if h in ('reinforce', 'critic', 'rloo'):
                assert np.allclose(m, g, atol=1e-12)
            if h == 'dr_grpo':
                assert np.allclose(m, 0.75 * g, atol=1e-12)
            if h == 'grpo' and lab != 'graded':
                assert abs(cos(m, g) - 1) < 1e-12

    section('the noise order as p grows: prompt make 3, policies tilted towards success')
    for p in (0.05, 0.1, 0.185, 0.3, 0.5, 0.7, 0.9):
        b = brentq(lambda z: ex.tilted(P, R3, 1 / z)[0] @ R3 - p if abs(z) > 1e-9 else P @ R3 - p, -8, 8) if abs(p - 0.185) > 1e-9 else None
        th = ex.REF if b is None else logits_of(ex.tilted(P, R3 if b > 0 else -R3, 1 / abs(b))[0])
        row = {}
        for h in ('reinforce', 'critic', 'rloo', 'grpo'):
            m, v = ex.exact_update(th, R3, h)
            row[h] = round(v ** 0.5 / norm(m), 3)
        print(f'  p = {ex.response_probs(th) @ R3:.3f}', row)
    print('  the six prompts under the reference policy, noise of REINFORCE and RLOO')
    for t in range(1, 7):
        c = ex.correct(t)
        n = [v ** 0.5 / norm(m) for m, v in (ex.exact_update(ex.REF, c, h) for h in ('reinforce', 'rloo'))]
        print(f'    make {t}: p = {P @ c:.3f}, REINFORCE {n[0]:.3f}, RLOO {n[1]:.3f}')

    section('a baseline that reads the answer, p. 151 (6.18): V = p + lam (R - p)')
    g = ex.gradient_as_bandit(ex.REF, R3)
    for lam in (0, 0.5, 0.9, 1):
        A = R3 - (0.185 + lam * (R3 - 0.185))
        m = (P * A) @ S
        print(f'  lam {lam}: mean update / grad J = {norm(m) / norm(g):.3f}')

    section('cloud: 300 sampled groups of four, seed 0, first two logits of the first token')
    rng = np.random.default_rng(0)
    y = rng.choice(15, (300, 4), p=P)
    DATA['cloud'] = {}
    for h in HOWS:
        A = ex.advantages(R3[y], h, V=0.185)
        u = (A[:, :, None] * S[y][:, :, :2]).mean(1)
        DATA['cloud'][h] = r(u, 4)
        print(f'  {h}: mean of the 300 {u.mean(0).round(4)}')


def weights():
    section('difficulty: expected GRPO update = w(p) grad p, w(p) = E[sigma_k] / (p (1 - p)), k ~ Binomial(J, p)')

    def w(p, J):
        k = np.arange(J + 1)
        b = np.array([math.comb(J, m) * p ** m * (1 - p) ** (J - m) for m in k])
        return float(b @ np.sqrt(k / J * (1 - k / J)) / (p * (1 - p)))
    p6 = np.array([P @ ex.correct(t) for t in range(1, 7)])
    for t, p in enumerate(p6, 1):
        m, _ = ex.exact_update(ex.REF, ex.correct(t), 'grpo')
        g = ex.gradient_as_bandit(ex.REF, ex.correct(t))
        assert abs(norm(m) / norm(g) - w(p, 4)) < 1e-6 and abs(cos(m, g) - 1) < 1e-9      # 1e-6: the 1e-8 added to sigma
        print(f'  make {t}: p {p:.3f}, enumerated {norm(m) / norm(g):.4f}, w(p, 4) {w(p, 4):.4f}, w(p, 8) {w(p, 8):.4f}, w(p, 64) {w(p, 64):.4f}, 1/sqrt(p(1-p)) {1 / math.sqrt(p * (1 - p)):.4f}, silent J=4 {p ** 4 + (1 - p) ** 4:.3f}, J=8 {p ** 8 + (1 - p) ** 8:.3f}')
    for J in (2, 3, 4, 8, 64):
        print(f'  J = {J}: w(1e-6) = {w(1e-6, J):.4f}, sqrt(J - 1) = {math.sqrt(J - 1):.4f}, w(1/2) = {w(0.5, J):.4f}, ratio {w(1e-6, J) / w(0.5, J):.3f}')
    print('  J = 2: w =', [round(w(p, 2), 6) for p in (0.01, 0.2, 0.5, 0.9)], ' J = 3:', [round(w(p, 3), 6) for p in (0.01, 0.2, 0.5, 0.9)])
    print('  sigma with the divisor J - 1: every factor times sqrt((J - 1) / J):', {J: (round(math.sqrt((J - 1) / J), 4), round(w(1e-6, J) * math.sqrt((J - 1) / J), 4)) for J in (2, 3, 4, 8, 64)}, '(scale, limit for small p); make 3, J = 4:', round(w(0.185, 4) * math.sqrt(3 / 4), 3))
    both = np.array([[1.0, 0.0]])
    print('  J = 2, one right answer: advantages with divisor J', ((both - .5) / both.std(1)).round(4), ' with divisor J - 1', ((both - .5) / both.std(1, ddof=1)).round(4))
    G = np.array([ex.gradient_as_bandit(ex.REF, ex.correct(t)) for t in range(1, 7)])
    joint = np.concatenate(G)
    for lab, ww in (('GRPO, J = 4', [w(p, 4) for p in p6]), ('GRPO, J = 64', [w(p, 64) for p in p6]), ('GRPO, J to infinity', 1 / np.sqrt(p6 * (1 - p6))), ('log-likelihood 1/p', 1 / p6)):
        v = np.concatenate(np.array(ww)[:, None] * G)
        print(f'  six prompts with their own logits, {lab}: weights {np.round(ww, 3)}, cosine with the gradient of mean P(correct) {cos(v, joint):.4f}')

    section('6.2.4.7 REINFORCE++: one mean and one standard deviation for the batch of 6 prompts x 4')
    k = np.array(list(itertools.product(range(5), repeat=6)))
    B = np.array([[math.comb(4, m) * p ** m * (1 - p) ** (4 - m) for m in range(5)] for p in p6])
    pr = np.prod([B[n, k[:, n]] for n in range(6)], axis=0)
    mu = k.sum(1) / 24
    sd = np.sqrt(mu * (1 - mu))
    inv = np.where(sd > 0, 1 / np.where(sd > 0, sd, 1), 0)
    ww = [float(pr @ ((k[:, n] / 4 * (1 - mu) * inv) + (1 - k[:, n] / 4) * mu * inv * p6[n] / (1 - p6[n]))) / p6[n] for n in range(6)]
    loc = k / 4 * (1 - k / 4)                                    # (6.30), (6.31): group mean first, then one standard deviation
    sd2 = np.sqrt(loc.mean(1))
    inv2 = np.where(sd2 > 0, 1 / np.where(sd2 > 0, sd2, 1), 0)
    ww2 = [float(pr @ (loc[:, n] * inv2)) / (p6[n] * (1 - p6[n])) for n in range(6)]
    for lab, x in (('(6.29)', ww), ('(6.31)', ww2)):
        print(f'  {lab}: weights {np.round(x, 3)}, largest / smallest {max(x) / min(x):.3f}, cosine {cos(np.concatenate(np.array(x)[:, None] * G), joint):.5f}')
    print(f'  GRPO, J = 4: largest / smallest {max(w(p, 4) for p in p6) / min(w(p, 4) for p in p6):.3f}; J = 64: {max(w(p, 64) for p in p6) / min(w(p, 64) for p in p6):.3f}')
    grid = np.concatenate([np.linspace(0.002, 0.05, 25), np.linspace(0.06, 0.94, 45), np.linspace(0.95, 0.998, 25)])
    DATA['w'] = {'p': r(grid, 4), **{str(J): r([w(p, J) for p in grid], 4) for J in (2, 4, 8, 64)}, 'at': {str(J): r([w(p, J) for p in p6], 3) for J in (4, 8, 64)}, 'inf': r(1 / np.sqrt(p6 * (1 - p6)), 3), 'pp': r(ww, 3)}


# ---------------------------------------------------------------- 6.2.4.10
def dpo():
    section('DPO on the graded reward, beta 0.5, exact preference probabilities, gradient descent from the reference')
    beta = 0.5
    star, _ = ex.tilted(P, GOLD, beta)
    ref = np.log(P)

    def loss(q, pairs, pw):
        i, j = np.array(pairs).T
        z = beta * ((np.log(q) - ref)[i] - (np.log(q) - ref)[j])
        return float(-(pw * np.log(sig(z)) + (1 - pw) * np.log(sig(-z))).mean())
    seen = ['', '1', '2', '11', '111', '112', '121', '211']
    DATA['dpo'] = {'star': r(star)}
    for lab, names in (('all', Y), ('seen', seen)):
        idx = [IX[y] for y in names]
        pairs = [(a, b) for n, a in enumerate(idx) for b in idx[:n]]
        pw = np.array([sig(GOLD[a] - GOLD[b]) for a, b in pairs])
        q = ex.response_probs(ex.dpo_fit(ex.REF, pairs, pw, beta))
        on = np.zeros(15, bool)
        on[idx] = True
        print(f'  {lab}: {len(pairs)} pairs, loss {loss(q, pairs, pw):.6f}, loss of pi* {loss(star, pairs, pw):.6f}, loss of ref {loss(P, pairs, pw):.6f}, E[R] {q @ GOLD:.4f} (pi* {star @ GOLD:.4f}, ref {P @ GOLD:.4f}), KL to ref {ex.kl(q, P):.3f}')
        print('   ', name(q))
        print(f'    mass on compared: ref {P[on].sum():.3f}, DPO {q[on].sum():.3f}, pi* {star[on].sum():.3f}; inside the compared set, largest difference from pi* {np.abs(q[on] / q[on].sum() - star[on] / star[on].sum()).max():.1e}; P(12) + P(21): ref {P[IX["12"]] + P[IX["21"]]:.3f}, DPO {q[IX["12"]] + q[IX["21"]]:.4f}, pi* {star[IX["12"]] + star[IX["21"]]:.3f}')
        DATA['dpo'][lab] = {'q': r(q), 'R': r(q @ GOLD), 'loss': r(loss(q, pairs, pw)), 'mass': r(q[on].sum())}
        if lab == 'all':
            assert np.abs(q - star).max() < 1e-6
        else:
            assert abs(loss(q, pairs, pw) - loss(star, pairs, pw)) < 1e-9
            inside = star * on / star[on].sum()
            lo, hi = GOLD[~on].min(), GOLD[~on].max()
            print(f'    same loss for every split: all outside mass on 12, 21 gives E[R] up to {hi}, on the worst down to {lo}; inside alone {inside @ GOLD:.4f}')
            for m in (0.05, 0.5, 0.95):
                z = m * inside + (1 - m) * np.where(on, 0, P) / P[~on].sum()
                assert abs(loss(z, pairs, pw) - loss(star, pairs, pw)) < 1e-9
    section('DPO when one side always wins: two pairs, 112 over 122 and 121 over 222')
    pairs = [(IX['112'], IX['122']), (IX['121'], IX['222'])]
    DATA['always'] = []
    for n in (0, 10, 100, 1000, 10000):
        q = ex.response_probs(ex.dpo_fit(ex.REF, pairs, np.ones(2), beta, updates=n))
        print(f'  after {n} updates: loss {loss(q, pairs, np.ones(2)):.5f}, E[R] {q @ GOLD:.3f}, KL {ex.kl(q, P):.3f}, P(112) {q[IX["112"]]:.3f}, P(121) {q[IX["121"]]:.4f}, P(122) {q[IX["122"]]:.5f}, P(222) {q[IX["222"]]:.5f}')
        DATA['always'].append({'n': n, 'loss': r(loss(q, pairs, np.ones(2)), 4), 'q': r(q), 'R': r(q @ GOLD, 3), 'kl': r(ex.kl(q, P), 3)})


# ---------------------------------------------------------------- 6.2.4.11
def best_of():
    section('6.2.4.11 best of N against the tilted policy at the same KL, graded reward')
    DATA['bon'] = {}
    for N in (1, 2, 4, 8, 16, 64):
        q = ex.best_of_n(P, GOLD, N)
        k = ex.kl(q, P)
        b = brentq(lambda z: ex.kl(ex.tilted(P, GOLD, z)[0], P) - k, 0.02, 1e4) if N > 1 else math.inf
        t = ex.tilted(P, GOLD, b)[0] if N > 1 else P
        print(f'  N = {N}: E[R] {q @ GOLD:.4f}, KL {k:.4f} (log N - (N - 1)/N = {math.log(N) - (N - 1) / N:.4f}), tilted at the same KL {t @ GOLD:.4f}, beta {b:.3f}, gap {t @ GOLD - q @ GOLD:.4f}')
        assert t @ GOLD >= q @ GOLD - 1e-9
        DATA['bon'][str(N)] = {'q': r(q), 'R': r(q @ GOLD), 'kl': r(k), 't': r(t @ GOLD), 'tq': r(t)}
    bs = np.geomspace(60, 0.08, 60)
    DATA['front'] = [[r(ex.kl(q, P), 4), r(q @ GOLD, 4)] for q in (ex.tilted(P, GOLD, b)[0] for b in bs)]
    section('footnote 9: sharpening whole responses against sharpening each token, power 4')
    a = 4
    whole = P ** a / (P ** a).sum()
    token = ex.response_probs(a * ex.REF)
    print('  whole', name(whole))
    print('  token', name(token))


# ---------------------------------------------------------------- over-optimisation
def over():
    section('reward over-optimisation, ours: up to 8 digits, prompt make 9, gold = -|sum - 9|')
    M, T = 8, 9
    R8 = [''.join(t) for n in range(M + 1) for t in itertools.product('12', repeat=n)]
    ones, twos = np.array([y.count('1') for y in R8]), np.array([y.count('2') for y in R8])
    p = 0.5 ** ones * 0.3 ** twos * np.where(ones + twos < M, 0.2, 1.0)
    total = ones + 2 * twos
    gold = -np.abs(total - T).astype(float)
    print(f'  {len(R8)} responses, reference: E[gold] {p @ gold:.4f}, mean sum {p @ total:.3f}, P(sum = 9) {p[total == T].sum():.4f}, P(sum > 9) {p[total > T].sum():.4f}')
    feats = {'counts': np.stack([ones, twos], 1).astype(float), 'distance': np.stack([ones, twos, np.abs(total - T)], 1).astype(float)}
    betas = np.geomspace(50, 0.05, 40)
    Ns = [1, 2, 4, 8, 16, 32, 64, 128, 256, 1024]
    DATA['over'] = {'base': r(p @ gold, 4), 'psum': r([p[total == t].sum() for t in range(17)], 4)}
    for f, X in feats.items():
        for n in (50, 300, 3000):
            for batch in ((0, 1) if n == 300 else (0,)):
                acc = {k: [] for k in ('kl', 'gold', 'proxy', 'bkl', 'bgold', 'bproxy', 'sum', 'full', 'w')}
                for seed in range(200):
                    rng = np.random.default_rng([7, batch, n, seed])
                    i, j = rng.choice(len(R8), n, p=p), rng.choice(len(R8), n, p=p)
                    win = (rng.random(n) < sig(gold[i] - gold[j])).astype(float)
                    rh = ex.fit_bradley_terry(i, j, win, 1 - win, len(R8), ridge=1.0, X=X)
                    rh = np.round(rh - p @ rh, 9)
                    Q = [ex.tilted(p, rh, b)[0] for b in betas]
                    B = [ex.best_of_n(p, rh, N) for N in Ns]
                    for key, D in (('', Q), ('b', B)):
                        acc[key + 'kl'].append([ex.kl(q, p) for q in D])
                        acc[key + 'gold'].append([q @ gold for q in D])
                        acc[key + 'proxy'].append([q @ rh for q in D])
                    at = [R8.index(y) for y in ('', '1', '2')]
                    acc['w'].append([rh[at[1]] - rh[at[0]], rh[at[2]] - rh[at[0]]])
                    acc['sum'].append(Q[-1] @ total)
                    acc['full'].append(Q[-1][ones + twos == M].sum())
                acc = {k: np.array(v) for k, v in acc.items()}
                g = acc['gold']
                m, se = g.mean(0), g.std(0, ddof=1) / 200 ** 0.5
                b = int(m.argmax())
                d = g[:, b] - g[:, -1]
                print(f'  {f}, {n} comparisons, batch {batch}: gold peaks at {m[b]:.3f} +- {se[b]:.3f} (beta {betas[b]:.2f}, mean KL {acc["kl"].mean(0)[b]:.2f}), at beta 0.05 {m[-1]:.3f} +- {se[-1]:.3f}, paired fall {d.mean():.3f} +- {d.std(ddof=1) / 200 ** 0.5:.3f}, runs that end below their value at the peak beta {(d > 0).mean():.3f}; proxy there {acc["proxy"].mean(0)[b]:.2f} and {acc["proxy"].mean(0)[-1]:.2f}; mean sum at the end {acc["sum"].mean():.2f}, mass on 8 digits {acc["full"].mean():.3f}')
                print(f'      best of N: ', {N: (round(float(x), 2), round(float(y), 3)) for N, x, y in zip(Ns, acc['bkl'].mean(0), acc['bgold'].mean(0))})
                if f == 'counts':
                    print('      mean fitted weight of a 1 and of a 2', acc['w'].mean(0).round(3), ' score above the empty response of 22221:', (4 * acc['w'][:, 1] + acc['w'][:, 0]).mean().round(3), 'of 22222222:', (8 * acc['w'][:, 1]).mean().round(3), 'of 11111111:', (8 * acc['w'][:, 0]).mean().round(3))
                if batch == 0:
                    DATA['over'][f'{f}{n}'] = {'w': r(acc['w'].mean(0), 3), 'kl': r(acc['kl'].mean(0), 3), 'gold': r(m, 3), 'se': r(se, 3), 'proxy': r(acc['proxy'].mean(0), 3), 'bkl': r(acc['bkl'].mean(0), 3), 'bgold': r(acc['bgold'].mean(0), 3), 'bproxy': r(acc['bproxy'].mean(0), 3), 'peak': b}
    DATA['over']['betas'], DATA['over']['Ns'] = r(betas, 4), Ns


# ---------------------------------------------------------------- 6.2.5
def multi_turn():
    section('6.2.5 two turns: ask the tool or answer at once; the tool tells the truth with probability 0.9')
    start, after, model = np.array([.4, .4, .2]), {'same': .6, 'other': .3, 'ask': .1}, np.array([.3, .3, .4])
    Vobs = after['same'] * .9 + after['other'] * .1
    J = .8 * .5 + .2 * Vobs
    print(f'  V(after an observation) {Vobs:.4f}, V(start) = J = {J:.4f}, Adv(ask) {Vobs - J:.4f}, Adv(answer now) {.5 - J:.4f}; second turn: repeat the tool {.9 - Vobs:.3f}, the other digit {.1 - Vobs:.3f}, ask again {-Vobs:.3f}')
    grads = {}
    for masked in (True, False):
        for base in (0.0, J):
            g = {'start': np.zeros(3), 'tool': np.zeros(3), 'obs1': np.zeros(3), 'obs2': np.zeros(3)}
            for truth in (0, 1):
                for a in range(3):
                    pr = .5 * start[a]
                    if a < 2:
                        g['start'] += pr * ((a == truth) - base) * (np.eye(3)[a] - start)
                        continue
                    for o in (0, 1):
                        po = .9 if o == truth else .1
                        pol = np.array([.6, .3, .1]) if o == 0 else np.array([.3, .6, .1])
                        for b in range(3):
                            w = pr * po * pol[b] * ((b == truth) - base)
                            g['start'] += w * (np.eye(3)[a] - start)
                            if not masked:
                                g['tool'] += w * (np.eye(3)[o] - model)
                            g[f'obs{o + 1}'] += w * (np.eye(3)[b] - pol)
            grads[masked, base] = g
            print(f'  masked {masked}, baseline {base:.3f}:', {k: v.round(4).tolist() for k, v in g.items()})
    for k in ('start', 'obs1', 'obs2'):
        assert np.allclose(grads[True, 0.0][k], grads[True, J][k]) and np.allclose(grads[True, 0.0][k], grads[False, 0.0][k])
    assert norm(grads[True, 0.0]['tool']) == 0 and not np.allclose(grads[False, 0.0]['tool'], grads[False, J]['tool'])
    assert np.allclose(grads[True, J]['start'], start * (np.array([.5, .5, Vobs]) - J))
    print('  the transcript ask, 1, 1, right: R - J =', round(1 - J, 4), '= ask', round(Vobs - J, 4), '+ second turn', round(.9 - Vobs, 4), '+ luck of the tool', round(1 - .9, 4))
    print('  discount 0.95 per token, reward after position 9 of Figure 6.3: weight of a_00', .95 ** 7, '; if only turns are discounted', .95 ** 2)
    print('  a masked token still conditions the policy: P(answer 1 | tool said 1) = 0.6, P(answer 1 | tool said 2) = 0.3')
    DATA['mt'] = {'J': r(J), 'Vobs': r(Vobs), 'tool0': r(grads[False, 0.0]['tool'], 4), 'toolJ': r(grads[False, J]['tool'], 4), 'start': r(grads[True, J]['start'], 4)}


# ---------------------------------------------------------------- 6.2.6
def assistance():
    section('6.2.6 the assistance game: act (1 if right, -3 if wrong), do nothing (0), or ask (1 - 0.2)')
    act, ask = lambda b: 4 * max(b, 1 - b) - 3, 0.8
    print(f'  b = 0.7: act {act(.7):.3f}, ask {ask}; ask if max(b, 1 - b) < {1 - .2 / 4}; act beats doing nothing if max(b, 1 - b) > 0.75')
    b, out = .7, [.7]
    for k in range(2):
        b = b * .9 / (b * .9 + (1 - b) * .3)
        out.append(b)
        print(f'  after hint {k + 1}: b = {b:.4f}, act {act(b):.4f}, ask {ask}')
    print('  value of being able to ask at b = 0.7:', ask - max(0, act(.7)), '; at b = 0.7 with a free question:', 1 - max(0, act(.7)))
    print('  overconfident: believes 0.99, truth 0.7: acts, earns', .7 - .9)
    DATA['ask'] = r(out, 4)


# ---------------------------------------------------------------- measured training
def training():
    section('the tuned comparison (checks/ch06a_train.py)')
    T = json.loads((BOOK / 'data' / 'ch06a-train-2026-12-22.json').read_text())
    print(f"  {len(T['lrs'])} step sizes from {T['lrs'][0]} to {T['lrs'][-1]}, factor {T['lrs'][1] / T['lrs'][0]:.3f}; tuning seeds {T['tune_seeds']}, test seeds {T['test_seeds']}; criterion: exact mean P(correct) after the last batch")
    for name in ('1', '4', 'clean'):
        part = T['parts'][name]
        print(f"  passes {part['passes']}, the verifier errs with probability {part['flip']}")
        for a in part['arms']:
            edge = a['lr'] in (T['lrs'][0], T['lrs'][-1])
            print(f"    {a['how']}{' rewards + 1' if a['shift'] else ''}: step size {a['lr']:.3g}{' (LARGEST TRIED)' if edge else ''}; final", '; '.join(f"{x['mean'][-1]:.4f} +- {x['se']:.4f}, a prompt below 0.5 in {x['stuck']:.3f} of runs, hardest prompt {x['prompt'][5]:.3f}" for x in a['tests']))
            assert not edge or name == 'clean'
        print('    paired differences, seeds 1, seeds 2, all 2,000:')
        for k, v in part['paired'].items():
            print(f'      {k}:', ', '.join(f'{m:+.4f} +- {se:.4f}' for m, se in v), ' z', round(v[2][0] / v[2][1], 1))
    n = T['near']
    print(f"  one pass, seeds {n['seeds']}: the chosen step size and one value below and above it")
    for h, m in n['mean'].items():
        print(f'    {h}:', m)
    for h, d in n['critic_minus'].items():
        print(f'    critic - {h} (rows: step size of the critic):', '; '.join(', '.join(f'{x:+.4f} +- {e:.4f}' for x, e in row) for row in d))
        assert all(x > 0 for row in d for x, _ in row)
    a = T['parts']['1']['arms'][3]
    assert a['how'] == 'rloo'
    c = ex.train('rloo', a['lr'], range(*T['test_seeds'][0]), T['batches'], passes=1)
    assert abs(c[-1].mean() - a['tests'][0]['mean'][-1]) < 1e-5
    print('  rerun of RLOO, one pass, first test batch: same mean', round(float(c[-1].mean()), 5))
    # adding a constant to all rewards leaves the group methods unchanged
    R = np.random.default_rng(0).random((5, 4))
    assert all(np.allclose(ex.advantages(R, h), ex.advantages(R + 1, h)) for h in ('dr_grpo', 'rloo', 'grpo'))
    print('  rewards + 1: advantages of Dr. GRPO, RLOO and GRPO unchanged')
    DATA['train'] = {'lrs': r(T['lrs'], 4), 'parts': {n: {'arms': [{'how': a['how'], 'shift': a['shift'], 'lr': r(a['lr'], 3), 'tune': r(a['tune'], 4),
        'tests': [{'mean': r(x['mean'][::3], 4), 'end': [r(x['mean'][-1], 4), r(x['se'], 4)], 'stuck': x['stuck']} for x in a['tests']]} for a in part['arms']]} for n, part in T['parts'].items()}}


def self_checks():
    section('self-check 3: win rates by hand')
    a, b = math.log(4), math.log(1.5)
    print(f'  A over B 80:20 gives {a:.4f}, B over C 60:40 gives {b:.4f}, A over C predicted {sig(a + b):.4f}')
    i, j = np.array([0, 1, 0]), np.array([1, 2, 2])
    w = np.array([80, 60, 60])
    f = ex.fit_bradley_terry(i, j, w, 100 - w, 3)
    print('  with A over C observed 60:40: scores with C = 0', (f - f[2]).round(4), 'fitted win rates', sig(f[i] - f[j]).round(3))
    section('self-check 4: two responses, ref (0.9, 0.1), R (0, 1)')
    for beta in (1.0, 0.5, 0.25):
        q, v = ex.tilted(np.array([.9, .1]), np.array([0, 1.0]), beta)
        print(f'  beta {beta}: P(good) {q[1]:.4f}, E[R] {q[1]:.4f}, KL {ex.kl(q, np.array([.9, .1])):.4f}, objective {v:.4f}')
    print('  P(good) = 1/2 at beta =', 1 / math.log(9))
    section('self-check 5: three responses A, B, C, ref (0.5, 0.3, 0.2), only A over B compared, 75:25, beta 1')
    d = math.log(3)
    print('  log ratio gap', d, ' so pi(A)/pi(B) =', .5 / .3 * 3)
    th = np.log(np.array([.5, .3, .2]))
    ref = th.copy()
    for _ in range(20000):
        q = np.exp(th) / np.exp(th).sum()
        z = (th - ref)[0] - (th - ref)[1]
        th = th + 0.5 * (.75 - sig(z)) * np.array([1.0, -1.0, 0])
    q = np.exp(th) / np.exp(th).sum()
    print('  one logit per response, from ref: ', q.round(4))
    assert abs(q[0] / q[1] - 5) < 1e-6
    x = .5 * math.sqrt(3), .3 / math.sqrt(3), .2
    print('  by hand', (np.array(x) / sum(x)).round(4))


if __name__ == '__main__':
    views()
    reward_model()
    tilt()
    direction()
    estimators()
    group()
    weights()
    dpo()
    best_of()
    over()
    multi_turn()
    assistance()
    training()
    self_checks()
    out = BOOK / 'assets' / 'ch06a-data.js'
    out.write_text('/* Written by checks/ch06a_checks.py. Do not edit by hand. */\nwindow.CH06A = ' + json.dumps(DATA, separators=(',', ':')) + ';\n')
    print('\nall assertions passed')
