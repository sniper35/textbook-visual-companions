"""Every number on the Chapter 1 page of the Murphy RL companion.

    .venv/bin/python books/murphy-rl-overview/checks/ch01_checks.py > books/murphy-rl-overview/data/ch01-checks-2026-12-22.txt

Writes assets/ch01-data.js (window.CH01) for the scenes and widgets. Seeded and deterministic; about a minute on a laptop.
"""
import itertools
import json
import sys
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / 'code'))
import ch01_examples as ex  # noqa: E402

DATA = {}


def section(title):
    print(f'\n== {title}')


def r(x, k=4):
    """Round for the data file."""
    return np.round(np.asarray(x, float), k).tolist()


# ---------------------------------------------------------------- Section 1.1
def expected_utility():
    section('1.1.1 delivery tree: V of every policy, exactly')
    # road: 6 for sure. shortcut: clear 7/10 -> 10; blocked 3/10 -> then wait (8 or -4, even odds) or turn back (3).
    p_clear, wait, back = Fr(7, 10), Fr(8 - 4, 2), Fr(3)
    V = {'road': Fr(6), 'shortcut, then wait': p_clear * 10 + (1 - p_clear) * wait,
         'shortcut, then turn back': p_clear * 10 + (1 - p_clear) * back}
    for k, v in V.items():
        print(f'  {k:26s} V = {float(v):.2f}')
    assert max(V, key=V.get) == 'shortcut, then turn back' and float(max(V.values())) == 7.9
    assert float(V['shortcut, then wait']) == 7.6 and wait == 2


def discounting():
    section('1.1.2 returns and the discount factor')
    print('  G for r = (2, 0, 1, 4), gamma = 0.5:', ex.returns([2, 0, 1, 4], 0.5))
    print(f'  0.99^15 = {0.99 ** 15:.4f}, 0.99^17 = {0.99 ** 17:.4f}')
    print(f'  gamma = 0.95: 1/(1 - gamma) = {1 / 0.05:.0f} steps = {0.1 / 0.05:.1f} s at 0.1 s a step')

    g2 = 0.95 ** 0.5
    print(f'  self-check 1: at 0.05 s a step the same discount per second needs gamma = sqrt(0.95) = {g2:.4f}: horizon {1 / (1 - g2):.1f} steps = {0.05 / (1 - g2):.2f} s')

    section('1.1.2 discounting as a chance 1 - gamma of ending after every step')
    gamma, n = 0.9, 200000
    rng = np.random.default_rng(1)
    length = rng.geometric(1 - gamma, n)                       # number of rewards received, at least one
    se = length.std(ddof=1) / np.sqrt(n)
    print(f'  reward 1 a step: mean undiscounted total over {n:,} episodes = {length.mean():.3f} (se {se:.3f}); 1/(1 - gamma) = {1 / (1 - gamma):.1f}')
    assert abs(length.mean() - 10) < 4 * se
    # a changing reward, r_t = t mod 3: the identity is about every reward sequence, not only a constant one
    reward = np.arange(400) % 3
    totals = np.concatenate([[0], np.cumsum(reward)])[np.minimum(length, 400)]
    exact = float(np.sum(reward * gamma ** np.arange(400)))
    se3 = totals.std(ddof=1) / np.sqrt(n)
    print(f'  reward 0, 1, 2, 0, 1, 2, ...: mean undiscounted total = {totals.mean():.3f} (se {se3:.3f}); discounted sum = {exact:.3f}')
    assert abs(totals.mean() - exact) < 4 * se3
    alive = [(length > t).mean() for t in range(41)]
    print(f'  share still running after 10 steps: {alive[10]:.4f}, gamma^10 = {gamma ** 10:.4f}; after 7: {alive[7]:.4f}, gamma^7 = {gamma ** 7:.4f}')
    first = length[:12]
    print(f'  first twelve lengths: {first.tolist()}, mean {first.mean():.2f}')
    DATA['survive'] = dict(gamma=gamma, n=n, lengths=first.tolist(), firstMean=r(first.mean(), 2), alive=r(alive), mean=r(length.mean(), 3), se=r(se, 3))


def corridor():
    section('1.1.3 and 1.2.1 belief in the corridor (doors at cells 1, 2, 5)')
    door, wall = ex.P_DOOR, 1 - ex.P_DOOR
    b0 = np.full(ex.CELLS, 1 / ex.CELLS)
    b1 = ex.update(b0, door)
    p2 = ex.predict(b1, ex.RIGHT)
    b2 = ex.update(p2, door)
    p3 = ex.predict(b2, ex.RIGHT)
    b3 = ex.update(p3, wall)
    names = ['prior', 'after o1 = door', 'predicted, a1 = right', 'after o2 = door', 'predicted, a2 = right', 'after o3 = wall']
    for nm, b in zip(names, [b0, b1, p2, b2, p3, b3]):
        print(f'  {nm:24s}', ' '.join(f'{x:.4f}' for x in b))
    # Brute force: enumerate every world path and condition by counting probability.
    obs = [door, door, wall]
    post, norm = np.zeros(ex.CELLS), 0
    for path in itertools.product(range(ex.CELLS), repeat=3):
        p = 1 / ex.CELLS * obs[0][path[0]]
        for t in (1, 2):
            p *= ex.RIGHT[path[t - 1], path[t]] * obs[t][path[t]]
        post[path[2]] += p
        norm += p
    print(f'  recursion against enumeration of {ex.CELLS ** 3} paths: largest difference {np.abs(post / norm - b3).max():.1e}')
    assert np.allclose(post / norm, b3, rtol=0, atol=1e-12)

    with_obs, without = float(p2 @ door), float((b0 @ ex.RIGHT) @ door)
    joint = sum(1 / ex.CELLS * door[i] * ex.RIGHT[i, j] * door[j] for i in range(ex.CELLS) for j in range(ex.CELLS))
    brute = joint / float(b0 @ door)
    print(f'  p(o2 = door | o1 = door, a1): brute force {brute:.4f}, belief given o1 {with_obs:.4f}, (1.16) as printed (no o1) {without:.4f}')
    assert np.isclose(brute, with_obs) and abs(brute - without) > 0.05
    print(f'  predicted chance of a wall at t = 3: {float(p3 @ wall):.4f}')
    DATA['corridor'] = dict(b0=r(b0), b1=r(b1), p2=r(p2), b2=r(b2), p3=r(p3), b3=r(b3), wall3=r(p3 @ wall), next=dict(right=r(with_obs), printed=r(without)))


# ---------------------------------------------------------------- Section 1.2
def figure_1_3():
    section('1.2.2 the MDP of Figure 1.3, gamma = 0.9')
    P, R, gamma = ex.P, ex.R, 0.9
    r_sa = (P * R).sum(axis=2)
    print('  R(s, a) by (1.20):', r(r_sa))
    Q = ex.optimal_q(P, R, gamma)
    print('  Q* =', r(Q))
    best = None
    for acts in itertools.product(range(2), repeat=3):
        V = ex.policy_value(P, R, np.eye(2)[list(acts)], gamma)
        if best is None or V.sum() > best[1].sum():
            best = (acts, V)
    print(f'  best of the 8 deterministic policies: actions {best[0]}, V = {r(best[1])}; max_a Q* = {r(Q.max(axis=1))}')
    assert np.allclose(best[1], Q.max(axis=1), atol=1e-9) and tuple(Q.argmax(axis=1)) == best[0]
    uniform = ex.policy_value(P, R, np.full((3, 2), 0.5), gamma)
    print('  V of the uniform random policy =', r(uniform))
    # one trajectory under the uniform policy, s0 -a1-> s2 -a1-> s1 -a0-> s0
    prob = 0.5 * 1.0 * 0.5 * 0.3 * 0.5 * 0.7
    G = 0 + gamma * 0 + gamma ** 2 * 5
    print(f'  trajectory s0 a1 s2 a1 s1 a0 s0: probability {prob:.5f}, return {G:.2f}')
    DATA['mdp'] = dict(rsa=r(r_sa, 2), Q=r(Q, 2), V=r(Q.max(axis=1), 2), uniform=r(uniform, 2), traj=dict(p=round(prob, 5), G=round(G, 2)))


def beta_bandit():
    section('1.2.6 belief-state MDP of Figure 1.4: arms Beta(1, 1) and Beta(2, 2), two pulls left')
    mean = lambda ab: Fr(ab[0], ab[0] + ab[1])

    def value(arms, pulls):
        """Best expected number of successes, by enumerating the tree of beliefs. Returns (value, list of action values)."""
        if pulls == 0:
            return Fr(0), []
        q = []
        for i, (a, b) in enumerate(arms):
            up = arms[:i] + ((a + 1, b),) + arms[i + 1:]
            dn = arms[:i] + ((a, b + 1),) + arms[i + 1:]
            m = mean((a, b))
            q.append(m * (1 + value(up, pulls - 1)[0]) + (1 - m) * value(dn, pulls - 1)[0])
        return max(q), q
    prior = ((1, 1), (2, 2))
    v, q = value(prior, 2)
    print(f'  both arms have mean {mean(prior[0])} and {mean(prior[1])}')
    print(f'  value of pulling arm 1 first {q[0]} = {float(q[0]):.4f}, arm 2 first {q[1]} = {float(q[1]):.4f}')
    assert q == [Fr(13, 12), Fr(21, 20)]
    # simulation of the two plans, to check the tree
    rng = np.random.default_rng(2)
    n = 400000
    mu = np.stack([rng.beta(1, 1, n), rng.beta(2, 2, n)])
    for first in (0, 1):
        r1 = rng.random(n) < mu[first]
        second = np.where(r1, first, 1 - first)                 # stay after a success, switch after a failure
        r2 = rng.random(n) < mu[second, np.arange(n)]
        tot = r1.astype(float) + r2
        se = tot.std(ddof=1) / np.sqrt(n)
        print(f'  simulated, arm {first + 1} first: {tot.mean():.4f} (se {se:.4f})')
        assert abs(tot.mean() - float(q[first])) < 4 * se
    # self-check 2: an unknown arm Beta(1, 1) against a known arm that pays p
    unknown = lambda p: Fr(1, 2) * (1 + max(Fr(2, 3), p)) + Fr(1, 2) * max(Fr(1, 3), p)
    for p in (Fr(55, 100), Fr(5, 9), Fr(57, 100)):
        print(f'  known arm {float(p):.4f}: unknown first {float(unknown(p)):.4f}, known twice {float(2 * p):.4f}')
    assert unknown(Fr(5, 9)) == 2 * Fr(5, 9) and unknown(Fr(55, 100)) > 2 * Fr(55, 100) and unknown(Fr(57, 100)) < 2 * Fr(57, 100)
    # the threshold on p with more pulls left, by bisection on the exact tree (an arm that is known never changes)
    def known(a, b, p, pulls):
        if pulls == 0:
            return 0.0, 0.0
        m = a / (a + b)
        keep = p + max(known(a, b, p, pulls - 1))
        ask = m * (1 + max(known(a + 1, b, p, pulls - 1))) + (1 - m) * max(known(a, b + 1, p, pulls - 1))
        return ask, keep
    for pulls in (1, 2, 3, 4, 5, 6):
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2
            ask, keep = known(1, 1, mid, pulls)
            lo, hi = (mid, hi) if ask > keep else (lo, mid)
        print(f'  {pulls} pulls left: the unknown arm is the better first pull for p below {lo:.4f}')
    # (1.26) as printed adds failures to the first parameter
    print('  one success on Beta(1, 1): posterior mean 2/3 with successes added to the first parameter, 1/3 as (1.26) prints it')


def one_unknown_function():
    section('1.2.7 one unknown function, four ways to query it')
    f = lambda x: 0.9 * np.exp(-((x - 0.72) / 0.13) ** 2) + 0.55 * np.exp(-((x - 0.22) / 0.12) ** 2) - 0.1
    ell, noise = 0.12, 1e-6
    kern = lambda a, b: 0.5 ** 2 * np.exp(-0.5 * ((a[:, None] - b[None]) / ell) ** 2)
    x = np.array([0.1, 0.3, 0.6, 0.95])
    y = f(x)
    grid = np.linspace(0, 1, 201)
    from scipy.stats import norm

    def posterior(x):
        """Gaussian process belief over R given the queries x: mean, sd and expected improvement on the grid."""
        A, k = kern(x, x) + noise * np.eye(len(x)), kern(grid, x)
        mean = k @ np.linalg.solve(A, f(x))
        sd = np.sqrt(np.maximum(0.25 - np.einsum('ij,ji->i', k, np.linalg.solve(A, k.T)), 0))
        gain, safe = mean - f(x).max(), np.maximum(sd, 1e-12)
        ei = np.where(sd > 1e-3, gain * norm.cdf(gain / safe) + sd * norm.pdf(gain / safe), 0)
        return mean, sd, ei
    mean, sd, ei = posterior(x)
    bo, al = grid[ei.argmax()], grid[sd.argmax()]
    arms = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    arm_mean = np.interp(arms, grid, mean)
    h = 1e-6
    w0 = 0.3
    grad = (f(w0 + h) - f(w0 - h)) / (2 * h)
    lr = 0.02
    path = [w0]
    for _ in range(12):
        g = (f(path[-1] + h) - f(path[-1] - h)) / (2 * h)
        path.append(path[-1] + lr * g)
    top = grid[f(grid).argmax()]
    print(f'  queries {x.tolist()} -> values {r(y, 3)}')
    print(f'  true optimum at {top:.3f} with value {f(top):.3f}')
    print(f'  expected improvement is largest at {bo:.3f}; posterior sd is largest at {al:.3f} (sd {sd.max():.3f})')
    print(f'  posterior mean of the five arms {arms.tolist()}: {r(arm_mean, 3)}, best arm by belief {arms[arm_mean.argmax()]}, true values {r(f(arms), 3)}')
    print(f'  gradient ascent from {w0}: gradient {grad:.3f}, first step to {path[1]:.4f}, after 12 steps {path[-1]:.4f} with value {f(path[-1]):.3f}')
    xb, xa = x.copy(), x.copy()
    for k in range(1, 7):
        m_b, _, ei_b = posterior(xb)
        xb = np.append(xb, grid[ei_b.argmax()])
        xa = np.append(xa, grid[posterior(xa)[1].argmax()])
        err = lambda q: np.sqrt(np.mean((posterior(q)[0] - f(grid)) ** 2))
        print(f'  after {k} more queries: BayesOpt asked at {xb[-1]:.3f}, best value seen {f(xb).max():.3f}, rms error of the mean {err(xb):.3f}; '
              f'active learning asked at {xa[-1]:.3f}, best value seen {f(xa).max():.3f}, rms error {err(xa):.3f}')
    mb, sb, _ = posterior(xb)
    ma, sa, _ = posterior(xa)
    DATA['query'] = dict(boMean=r(mb), boSd=r(sb), alMean=r(ma), alSd=r(sa), boErr=r(err(xb), 3), alErr=r(err(xa), 3), boNext=r(xb[4:], 3), boNextY=r(f(xb[4:]), 3), alNext=r(xa[4:], 3), alNextY=r(f(xa[4:]), 3), x=x.tolist(), y=r(y), grid=r(grid, 3), f=r(f(grid)), mean=r(mean), sd=r(sd), ei=r(ei, 5), bo=r(bo, 3), al=r(al, 3), arms=arms.tolist(),
                         armMean=r(arm_mean, 3), path=r(path), pathY=r(f(np.array(path))), grad=r(grad, 3), lr=lr, top=r(top, 3), topY=r(f(top), 3))


# ---------------------------------------------------------------- Section 1.3
RUNS = 200
BUDGET = 3000
MARKS = [10, 20, 30, 50, 100, 200, 300, 500, 1000, 2000, 3000]


def v0_of(policy):
    """V_pi(s0) for a batch of policies [runs, s, a], exactly."""
    P_pi = np.einsum('rsa,sat->rst', policy, ex.P)
    r_pi = np.einsum('rsa,sa->rs', policy, (ex.P * ex.R).sum(axis=2))
    return np.linalg.solve(np.eye(3) - 0.9 * P_pi, r_pi[..., None])[:, 0, 0]


def stream(runs, steps, rng):
    """Uniform random behaviour: the same transitions feed Q-learning and the model-based learner."""
    cum = ex.P.cumsum(axis=2)
    s = np.zeros(runs, int)
    for _ in range(steps):
        a = rng.integers(0, 2, runs)
        s2 = np.minimum((rng.random(runs)[:, None] > cum[s, a]).sum(axis=1), 2)
        yield s, a, ex.R[s, a, s2], s2
        s = s2


def q_learning(runs, lr, seed):
    Q, out, i = np.zeros((runs, 3, 2)), [], np.arange(runs)
    for t, (s, a, rew, s2) in enumerate(stream(runs, BUDGET, np.random.default_rng(seed)), 1):
        Q[i, s, a] += lr * (rew + 0.9 * Q[i, s2].max(axis=1) - Q[i, s, a])
        if t in MARKS:
            out.append(v0_of(np.eye(2)[Q.argmax(axis=2)]))
    return np.array(out)


def model_based(runs, seed):
    N, S, out, i = np.zeros((runs, 3, 2, 3)), np.zeros((runs, 3, 2)), [], np.arange(runs)
    for t, (s, a, rew, s2) in enumerate(stream(runs, BUDGET, np.random.default_rng(seed)), 1):
        N[i, s, a, s2] += 1
        S[i, s, a] += rew
        if t in MARKS:
            n = N.sum(axis=3)
            seen = np.maximum(n, 1)
            Ph = N / seen[..., None] + (n == 0)[..., None] * np.eye(3)[None, :, None, :]   # untried pair: stay put, reward 0
            Q = np.zeros((runs, 3, 2))
            for _ in range(250):
                Q = S / seen + 0.9 * np.einsum('rsat,rt->rsa', Ph, Q.max(axis=2))
            out.append(v0_of(np.eye(2)[Q.argmax(axis=2)]))
    return np.array(out)


def reinforce(runs, lr, seed, budget=BUDGET, horizon=50, greedy=False):
    """(1.21)-style episodes of 50 steps, softmax policy, reward-to-go, no baseline. On-policy: it must collect its own data.
    Graded by the softmax policy it samples from, or with greedy=True by its more likely action. Grading draws no random numbers."""
    rng = np.random.default_rng(seed)
    cum = ex.P.cumsum(axis=2)
    theta, out, i = np.zeros((runs, 3, 2)), {0: v0_of(np.full((runs, 3, 2), 0.5))}, np.arange(runs)
    disc = 0.9 ** np.arange(horizon)
    for used in range(horizon, budget + 1, horizon):
        z = np.exp(theta - theta.max(axis=2, keepdims=True))
        pi = z / z.sum(axis=2, keepdims=True)
        s = np.zeros(runs, int)
        S, A, Rw = [], [], []
        for _ in range(horizon):
            a = (rng.random(runs) > pi[i, s, 0]).astype(int)
            s2 = np.minimum((rng.random(runs)[:, None] > cum[s, a]).sum(axis=1), 2)
            S.append(s); A.append(a); Rw.append(ex.R[s, a, s2])
            s = s2
        G, grad = np.zeros(runs), np.zeros_like(theta)
        for t in reversed(range(horizon)):
            G = Rw[t] + 0.9 * G
            score = -pi[i, S[t]]
            score[i, A[t]] += 1
            np.add.at(grad, (i, S[t]), (disc[t] * G)[:, None] * score)
        theta += lr * grad
        z = np.exp(theta - theta.max(axis=2, keepdims=True))
        out[used] = v0_of(np.eye(2)[theta.argmax(axis=2)] if greedy else z / z.sum(axis=2, keepdims=True))
    return out


def three_families():
    section(f'1.3 three families on the MDP of Figure 1.3: exact V(s0) of the learned policy, {RUNS} seeds')
    vstar = float(ex.optimal_q(ex.P, ex.R, 0.9)[0].max())
    uniform = float(v0_of(np.full((1, 3, 2), 0.5))[0])
    print(f'  V*(s0) = {vstar:.4f}; uniform random policy {uniform:.4f}')
    mean_se = lambda a: (a.mean(axis=1), a.std(axis=1, ddof=1) / np.sqrt(a.shape[1]))
    mb = model_based(RUNS, 10)
    qs = {lr: q_learning(RUNS, lr, 10) for lr in (0.02, 0.05, 0.1, 0.2, 0.5)}
    for lr, q in qs.items():
        print(f'  Q-learning lr {lr:<5}: ' + ' '.join(f'{x:.2f}' for x in q.mean(axis=1)))
    auc = {lr: q.mean() for lr, q in qs.items()}
    lr_q = max(auc, key=auc.get)
    q = qs[lr_q]
    rf = {}
    for lr in (0.01, 0.03, 0.1, 0.3, 1.0):
        d = reinforce(RUNS, lr, 11)
        rf[lr] = np.array([d[m] for m in (50, 100, 200, 300, 500, 1000, 2000, 3000)])
        print(f'  REINFORCE lr {lr:<5} (from 50): ' + ' '.join(f'{x:.2f}' for x in rf[lr].mean(axis=1)))
    lr_r = max(rf, key=lambda k: rf[k].mean())
    print(f'  best step sizes by mean over the marks: Q-learning {lr_q}, REINFORCE {lr_r}')
    print('  transitions     ', MARKS)
    for nm, arr in (('model-based', mb), ('Q-learning', q)):
        m, se = mean_se(arr)
        print(f'  {nm:12s} mean', ' '.join(f'{x:.3f}' for x in m))
        print(f'  {"":12s} se  ', ' '.join(f'{x:.3f}' for x in se))
    m, se = mean_se(rf[lr_r])
    print('  REINFORCE    mean (from 50)', ' '.join(f'{x:.3f}' for x in m))
    print('               se            ', ' '.join(f'{x:.3f}' for x in se))
    g = reinforce(RUNS, lr_r, 11, greedy=True)
    print('  the same REINFORCE runs graded by the greedy policy:', ' '.join(f'{g[m].mean():.3f}' for m in (50, 100, 200, 300, 500, 1000, 2000, 3000)))
    print('    standard errors:', ' '.join(f'{g[m].std(ddof=1) / len(g[m]) ** 0.5:.3f}' for m in (50, 100, 200, 300, 500, 1000, 2000, 3000)))
    d = mb - q
    dm, dse = mean_se(d)
    print('  paired difference, model-based minus Q-learning:', ' '.join(f'{a:.3f}({b:.3f})' for a, b in zip(dm, dse)))
    share = lambda a: (a > vstar - 1e-9).mean(axis=1)
    print('  share of runs with the optimal policy, model-based:', r(share(mb), 3))
    print('  share of runs with the optimal policy, Q-learning :', r(share(q), 3))
    DATA['families'] = dict(vstar=r(vstar, 3), uniform=r(uniform, 3), marks=MARKS, marksR=[50, 100, 200, 300, 500, 1000, 2000, 3000],
                            mb=r(mb.mean(axis=1), 3), mbSe=r(mean_se(mb)[1], 3), q=r(q.mean(axis=1), 3), qSe=r(mean_se(q)[1], 3), qLr=lr_q,
                            rf=r(m, 3), rfSe=r(se, 3), rfLr=lr_r, runs=RUNS, mbShare=r(share(mb), 3), qShare=r(share(q), 3))
    return vstar, lr_r


def one_transition():
    section('1.3 one transition (s1, a0, r = 5, s0) seen by three learners; the starting tables are chosen by hand')
    q, target = 1.0, 5 + 0.9 * 2.0
    print(f'  value-based: Q(s1, a0) = {q}, max Q(s0, .) = 2, step 0.5: target {target:.1f}, TD error {target - q:.1f}, new Q {q + 0.5 * (target - q):.1f}')
    step = 0.1 * 6.0 * (1 - 0.5)
    print(f'  policy-based: pi = 0.5, G = 6, step 0.1: theta changes by +{step:.1f} and {-step:.1f}, pi(a0 | s1) becomes {1 / (1 + np.exp(-2 * step)):.3f}')
    print(f'  model-based: counts to s0, s1, s2 from 6, 1, 2 to 7, 1, 2: p(s0 | s1, a0) from {6 / 9:.3f} to {7 / 10:.3f}')


def t_maze():
    section('1.3.4 T-maze with a corridor of 4 steps: best success rate of a policy that sees the last k observations')
    L = 4
    rates = []
    for k in range(1, 7):
        views = {}
        for cue in 'UD':
            seq = [cue] + ['-'] * (L - 1) + ['T']                # observation at t = 0 .. L; the junction is t = L
            views[cue] = tuple(seq[max(0, L + 1 - k):L + 1])
        keys = sorted(set(views.values()))
        best = max(np.mean([dict(zip(keys, acts))[views[c]] == c for c in 'UD']) for acts in itertools.product('UD', repeat=len(keys)))
        rates.append(float(best))
    print('  k = 1..6:', rates)
    assert rates == [0.5] * 4 + [1.0] * 2
    DATA['tmaze'] = dict(L=L, rates=rates)


def exploration():
    section('1.3.5 Table 1.2 recomputed: epsilon = 0.1, tau = 1')
    printed = [(0.00, 1.00), (0.12, 0.88), (0.45, 0.55), (0.53, 0.48), (0.98, 0.02), (1.00, 0.00)]
    rows = [(1, 9), (4, 6), (4.9, 5.1), (5.05, 4.95), (7, 3), (8, 2)]
    out = []
    for row, pr in zip(rows, printed):
        e, b = ex.epsilon_greedy(row, 0.1), ex.boltzmann(row, 1)
        flag = '' if np.allclose(np.round(b, 2), pr) else f'   printed {pr}'
        print(f'  R = {row}: eps-greedy {e.round(2).tolist()}  Boltzmann {b[0]:.4f} {b[1]:.4f}{flag}')
        out.append([row[0], row[1], r(e[0], 2), r(b[0], 6)])
    print(f'  row 4 to six digits: {ex.boltzmann((5.05, 4.95), 1)[0]:.6f}, which rounds to 0.52')
    DATA['explore'] = out

    section('1.3.5 dithering: chance of reaching the far end of a 20-cell corridor within 200 steps, no reward seen yet')
    N, T, runs = 20, 200, 20000
    # random walk, exactly
    p = np.zeros(N + 1)
    p[0] = 1
    for _ in range(T):
        q = np.zeros(N + 1)
        q[N] = p[N]
        q[1:N + 1] += 0.5 * p[:N]
        q[0:N - 1] += 0.5 * p[1:N]
        q[0] += 0.5 * p[0]
        p = q
    print(f'  uniform random actions, exact: {p[N]:.4f}; mean hitting time N(N + 1) = {N * (N + 1)}')
    rng = np.random.default_rng(3)

    def walk(repeat, n):
        pos, left, act = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
        hit = np.zeros(n, bool)
        hist = [pos.copy()]
        for _ in range(T):
            new = left == 0
            act = np.where(new, rng.integers(0, 2, n) * 2 - 1, act)
            left = np.where(new, rng.zipf(2.0, n) if repeat else 1, left) - 1
            pos = np.where(hit, pos, np.clip(pos + act, 0, N))
            hit |= pos == N
            hist.append(pos.copy())
        return hit, np.array(hist)
    res = {}
    for nm, rep in (('one step at a time', False), ('repeated, n ~ zipf(2)', True)):
        hit, hist = walk(rep, runs)
        se = np.sqrt(hit.mean() * (1 - hit.mean()) / runs)
        print(f'  {nm:24s} {runs:,} runs: {hit.mean():.4f} (se {se:.4f})')
        res[rep] = (hit, hist, se)
    assert abs(res[False][0].mean() - p[N]) < 4 * res[False][2]
    # one run of each to draw: the first whose fate is the majority's for repeats (reaches) and for single steps (does not)
    pick = lambda rep, want: int(np.flatnonzero(res[rep][0] == want)[0])
    DATA['dither'] = dict(N=N, T=T, exact=r(p[N]), single=r(res[False][0].mean()), singleSe=r(res[False][2]), repeat=r(res[True][0].mean()), repeatSe=r(res[True][2]), runs=runs,
                          pathSingle=res[False][1][:, pick(False, False)].tolist(), pathRepeat=res[True][1][:, pick(True, True)].tolist())
    hit_at = DATA['dither']['pathRepeat'].index(N)
    hit, hist = res[True][:2]
    arrival = np.where(hit, (hist == N).argmax(axis=0), T + 1)      # T + 1 stands for 'not within T steps'
    median, early = float(np.median(arrival)), float((arrival <= hit_at).mean())
    print(f'  repeated: median arrival at step {median:.0f}; {early:.3f} of the runs are in by step {hit_at}')
    DATA['dither'].update(median=median, early=r(early, 3))
    print(f'  drawn runs: single steps gets as far as cell {max(DATA["dither"]["pathSingle"])}; repeated reaches cell {N} at step {hit_at}')


def shaping():
    section('1.3.6 shaping: a 5-cell chain, goal reward 10 on entering cell 4, ball at cell 1, gamma = 0.9')
    n, gamma, goal = 5, 0.9, 4

    def chain(F):
        P, R = np.zeros((n, 2, n)), np.zeros((n, 2, n))
        for s in range(n):
            for a, d in ((0, -1), (1, 1)):
                s2 = s if s == goal else min(max(s + d, 0), n - 1)
                P[s, a, s2] = 1
                R[s, a, s2] = 0 if s == goal else (10.0 if s2 == goal else 0.0) + F(s, s2)
        return P, R
    plain = ex.optimal_q(*chain(lambda s, s2: 0), gamma)
    bonus = ex.optimal_q(*chain(lambda s, s2: 2.0 if s2 == 1 else 0.0), gamma)
    phi = np.array([0, 2.0, 0, 0, 0])
    pot = ex.optimal_q(*chain(lambda s, s2: gamma * phi[s2] - phi[s]), gamma)
    act = lambda Q: ' '.join(''.join('LR'[a] for a in (0, 1) if q[a] > q.max() - 1e-9) for q in Q[:goal])     # LR marks a tie
    print(f'  no shaping : V = {r(plain.max(axis=1), 3)}, actions {act(plain)}')
    print(f'  bonus +2   : V = {r(bonus.max(axis=1), 3)}, actions {act(bonus)}; toggling 0-1 forever earns 2/(1 - 0.81) = {2 / 0.19:.3f} from cell 0, going to the goal 2 + 7.29 = {2 + 7.29:.2f}')
    print(f'               in cell 1 both moves are worth the same: left {bonus[1, 0]:.3f}, right {bonus[1, 1]:.3f}')
    print(f'  potential  : V = {r(pot.max(axis=1), 3)}, actions {act(pot)}; V + Phi = {r(pot.max(axis=1) + phi, 3)}')
    assert act(plain) == act(pot) == 'R R R R' and act(bonus) == 'R LR L R'
    assert np.allclose(pot[:goal] + phi[:goal, None], plain[:goal], atol=1e-9)
    lap = [gamma * 2 - 0, gamma * 0 - 2]
    print(f'  one lap 0 -> 1 -> 0 under the potential pays {lap[0]:.1f} then {lap[1]:.1f}: discounted {lap[0] + gamma * lap[1]:.4f}')
    DATA['shape'] = dict(plain=r(plain.max(axis=1), 2), bonus=r(bonus.max(axis=1), 2), pot=r(pot.max(axis=1), 2), phi=phi.tolist(), qPlain=r(plain, 2), qPot=r(pot, 2), qBonus=r(bonus, 2))

    section('1.3.6 shaping on 2,000 random MDPs (5 states, 3 actions, gamma = 0.9)')
    rng = np.random.default_rng(4)
    same_pot = same_free = same_sa = biased = 0
    worst = 0.0
    for _ in range(2000):
        P = rng.dirichlet(np.full(5, 0.5), (5, 3))
        R = rng.normal(size=(5, 3, 5))
        Q = ex.optimal_q(P, R, 0.9, 1e-10)
        phi = rng.normal(size=5) * 2
        Qp = ex.optimal_q(P, R + 0.9 * phi[None, None] - phi[:, None, None], 0.9, 1e-10)
        worst = max(worst, np.abs(Qp + phi[:, None] - Q).max())
        same_pot += (Qp.argmax(axis=1) == Q.argmax(axis=1)).all()
        free = rng.normal(size=(5, 5)) * 2                      # a bonus on s -> s2 that is no potential difference
        same_free += (ex.optimal_q(P, R + free[:, None], 0.9, 1e-10).argmax(axis=1) == Q.argmax(axis=1)).all()
        # potential-based advice: Phi(s, a). For the optimal policy, Q changes by -Phi(s, a), so greedy on it alone is biased.
        psi = rng.normal(size=(5, 3)) * 2
        pi = np.eye(3)[Q.argmax(axis=1)]
        nxt = (P @ (pi * psi).sum(axis=1))                      # E[Phi(s2, pi(s2))]
        r_adv = (P * R).sum(axis=2) + 0.9 * nxt - psi
        Vpi = np.linalg.solve(np.eye(5) - 0.9 * np.einsum('sa,sat->st', pi, P), (pi * r_adv).sum(axis=1))
        Qadv = r_adv + 0.9 * P @ Vpi
        same_sa += (Qadv.argmax(axis=1) == Q.argmax(axis=1)).all()
        biased += ((Qadv + psi).argmax(axis=1) == Q.argmax(axis=1)).all()
    print(f'  potential Phi(s): optimal actions unchanged in {same_pot} of 2000, largest |Q_shaped + Phi - Q*| = {worst:.1e}')
    print(f'  arbitrary bonus of the same size: unchanged in {same_free} of 2000')
    print(f'  advice Phi(s, a): greedy on the shaped Q unchanged in {same_sa} of 2000; greedy on shaped Q + Phi in {biased} of 2000')
    assert same_pot == 2000 and biased == 2000 and worst < 1e-7
    DATA['shapeRandom'] = dict(potential=int(same_pot), free=int(same_free), advice=int(same_sa), biased=int(biased))

    section('1.3.6 shaping equals initialising Q with Phi (tabular Q-learning, same stream of transitions)')
    phi = np.array([0.5, 3.0, -1.0])
    A, B = np.zeros((1, 3, 2)), np.tile(phi[None, :, None], (1, 1, 2))
    gap = 0.0
    for s, a, rew, s2 in stream(1, 2000, np.random.default_rng(5)):
        A[0, s, a] += 0.1 * (rew + 0.9 * phi[s2] - phi[s] + 0.9 * A[0, s2].max() - A[0, s, a])
        B[0, s, a] += 0.1 * (rew + 0.9 * B[0, s2].max() - B[0, s, a])
        gap = max(gap, np.abs(A + phi[None, :, None] - B).max())
    print(f'  largest difference over 2,000 updates: {gap:.1e}')
    assert gap < 1e-10

    section('self-check 3: a potential that is not zero at a terminal state')
    # from s: exit A pays 1, exit B pays 2, both terminal. Phi(A) = 5, Phi(B) = Phi(s) = 0, gamma = 0.9.
    A_, B_ = 1 + 0.9 * 5, 2 + 0.9 * 0
    print(f'  shaped rewards: exit A {A_:.1f}, exit B {B_:.1f}; original 1 and 2')
    assert A_ > B_


def statistics(vstar, lr):
    section('1.3.7 the interquartile mean and its standard error')
    budget = 200                                               # four episodes of training: far from converged, so seeds differ
    pop = reinforce(200000, lr, 20, budget=budget)[budget] / vstar
    s = np.sort(pop)
    true = s[len(s) // 4: 3 * len(s) // 4].mean()
    print(f'  population: final V(s0)/V* of 200,000 REINFORCE runs (lr {lr}, {budget} transitions); mean {pop.mean():.4f}, sd {pop.std():.4f}, IQM {true:.4f}')
    print('  quantiles 5, 25, 50, 75, 95 percent:', r(np.quantile(pop, [.05, .25, .5, .75, .95]), 3))
    n = 20
    sample = np.sort(pop[:n])
    keep = sample[5:15]
    rng = np.random.default_rng(6)
    boot = np.sort(rng.choice(sample, (2000, n)), axis=1)[:, 5:15].mean(axis=1)
    lo, hi = np.quantile(boot, [.025, .975])
    naive = keep.std(ddof=1) / np.sqrt(n)
    proper = ex.iqm_standard_error(sample)
    print(f'  the drawn sample of {n}: mean {sample.mean():.4f}, IQM {ex.iqm(sample):.4f}, dropped {n // 2}')
    print(f'  standard error: trimmed data over sqrt(n) {naive:.4f}, winsorised formula {proper:.4f}, bootstrap {boot.std(ddof=1):.4f}')
    print(f'  bootstrap 95% interval [{lo:.4f}, {hi:.4f}]')
    hist, edges = np.histogram(boot, bins=24)
    from scipy.stats import t as student
    reps = 4000
    rows = []
    for n in (10, 20, 50, 100):
        x = np.sort(pop[rng.integers(0, len(pop), (reps, n))], axis=1)
        cut = n // 4
        kept = x[:, cut:n - cut]
        est = kept.mean(axis=1)
        se_naive = kept.std(axis=1, ddof=1) / np.sqrt(n)
        w = np.clip(x, x[:, [cut]], x[:, [n - cut - 1]])
        se_prop = w.std(axis=1, ddof=1) / ((1 - 2 * cut / n) * np.sqrt(n))
        se_kept = kept.std(axis=1, ddof=1) / np.sqrt(n - 2 * cut)
        q_naive, q_prop = 1.96, student.ppf(.975, n - 2 * cut - 1)
        target = true
        cov = lambda half: float((np.abs(est - target) <= half).mean())
        bcov, bsd = 0, []
        for row in x[:2000]:
            b = np.sort(rng.choice(row, (500, n)), axis=1)[:, cut:n - cut].mean(axis=1)
            l, h = np.quantile(b, [.025, .975])
            bcov += l <= target <= h
            bsd.append(b.std(ddof=1))
        both = [[cov(m * se) for se in (se_naive, se_kept, se_prop)] for m in (q_naive, q_prop)]
        rows.append(dict(n=n, sd=r(est.std(ddof=1)), naive=r(se_naive.mean()), proper=r(se_prop.mean()), boot=r(np.mean(bsd)), covNaive=r(cov(q_naive * se_naive), 3),
                         covKept=r(cov(q_naive * se_kept), 3), covProper=r(cov(q_prop * se_prop), 3), covBoot=r(bcov / 2000, 3), t=r(float(q_prop), 2), covNaiveT=r(both[1][0], 3)))
        e = rows[-1]
        print(f"  n = {n:3d}: true sd of the IQM {e['sd']:.4f}; mean estimated se: trimmed {e['naive']:.4f}, winsorised {e['proper']:.4f}, bootstrap {e['boot']:.4f}; "
              f"95% coverage: {e['covNaive']:.3f}, {e['covProper']:.3f}, {e['covBoot']:.3f}; trimmed sd over the root of the runs kept: {e['covKept']:.3f}")
        print(f"           multiplier 1.96 for the trimmed interval, Student t with {n - 2 * cut - 1} degrees of freedom = {q_prop:.2f} for the winsorised one. The same multiplier for all three "
              f"(trimmed, sd over the root of the runs kept, winsorised): 1.96 -> " + ', '.join(f'{c:.3f}' for c in both[0]) + f"; {q_prop:.2f} -> " + ', '.join(f'{c:.3f}' for c in both[1]))
    print(f'  coverage noise: at most {np.sqrt(.25 / 2000):.3f} (se)')
    DATA['iqm'] = dict(sample=r(sample), mean=r(sample.mean(), 3), iqm=r(ex.iqm(sample), 3), naive=r(naive, 3), proper=r(proper, 3), bootSe=r(boot.std(ddof=1), 3), lo=r(lo, 3), hi=r(hi, 3),
                       hist=hist.tolist(), edges=r(edges), true=r(true, 3), rows=rows, budget=budget, lr=lr)
    # normal data, where the ratio has a closed form
    z = np.sort(rng.normal(size=(20000, 100)), axis=1)
    est = z[:, 25:75].mean(axis=1).std(ddof=1)
    nv = (z[:, 25:75].std(axis=1, ddof=1) / 10).mean()
    print(f'  normal data, n = 100: true sd {est:.4f}, trimmed formula {nv:.4f}, ratio {est / nv:.2f}')

    section('self-check 5: eight runs by hand')
    x = np.array([10, 40, 50, 52, 56, 58, 60, 90.0])
    kept = x[2:6]
    w = np.clip(x, 50, 58)
    print(f'  mean {x.mean():.2f}, IQM {ex.iqm(x):.2f}, sd of the kept four {kept.std(ddof=1):.3f} -> /sqrt(8) = {kept.std(ddof=1) / np.sqrt(8):.3f}')
    print(f'  winsorised runs {w.tolist()}, sd {w.std(ddof=1):.3f} -> se {ex.iqm_standard_error(x):.3f}')
    print(f'  Student t, 3 degrees of freedom: {student.ppf(.975, 3):.2f}; half width of the winsorised 95% interval {student.ppf(.975, 3) * ex.iqm_standard_error(x):.2f}')
    print(f'  ratio {ex.iqm_standard_error(x) / (kept.std(ddof=1) / np.sqrt(8)):.2f}')


def misprints():
    section('(1.35) as printed, on one state that loops to itself with reward 1, gamma = 0.9')
    good = bad = 0.0
    for _ in range(3000):
        good += 0.1 * (1 + 0.9 * good - good)
        bad = 1 + 0.9 * bad - bad
    print(f'  true value 1/(1 - 0.9) = 10; with Q added back and a step size {good:.4f}; as printed {bad:.4f} (= 1/1.1)')
    assert np.isclose(good, 10) and np.isclose(bad, 1 / 1.1)

    section('self-check 4: bootstrapping through the end of an episode')
    print(f'  masked V = {r(ex.learn_chain_fixed())}; unmasked V = {r(ex.learn_chain())}; 1/(1 - 0.81) = {1 / 0.19:.4f}, 0.9/(1 - 0.81) = {0.9 / 0.19:.4f}')


def main():
    expected_utility()
    discounting()
    corridor()
    figure_1_3()
    beta_bandit()
    one_unknown_function()
    vstar, lr = three_families()
    one_transition()
    t_maze()
    exploration()
    shaping()
    statistics(vstar, lr)
    misprints()
    out = BOOK / 'assets' / 'ch01-data.js'
    out.write_text('/* Written by checks/ch01_checks.py. Do not edit. */\nwindow.CH01 = ' + json.dumps(DATA, separators=(',', ':')) + ';\n')
    print('\nall checks pass; wrote assets/ch01-data.js')


if __name__ == '__main__':
    main()
