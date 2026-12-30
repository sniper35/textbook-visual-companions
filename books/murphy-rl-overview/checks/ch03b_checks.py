"""Every number on the "Policy Improvement: TRPO, PPO and Off-Policy Methods" page (Chapter 3, Sections 3.3 to 3.5).

    .venv/bin/python books/murphy-rl-overview/checks/ch03b_checks.py > books/murphy-rl-overview/data/ch03b-checks-2026-12-22.txt

Writes assets/ch03b-data.js (window.CH03B) for the scenes and widgets. Seeded and deterministic; about a minute on a laptop.
"""
import json
import sys
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm
from scipy.optimize import brentq, minimize, minimize_scalar

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / 'code'))
import ch03b_examples as ex  # noqa: E402
from ch03b_examples import GAMMA, GO, STAY, evaluate, lower_bound, policy, sigmoid  # noqa: E402

DATA = {}
P, R = ex.P, ex.R
COIN, TARGET = policy(0.5, 0.5), policy(0.1, 0.9)


def section(title):
    print(f'\n== {title}')


def r(x, k=5):
    return np.round(np.asarray(x, float), k).tolist()


def mse(x):
    x = np.asarray(x, float)
    return x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x))


def J(x1, x2=None, gamma=GAMMA):
    return evaluate(policy(x1, x1 if x2 is None else x2), gamma)[0][0]


# ---------------------------------------------------------------- Section 3.3.1
def world():
    section('the loop: s1 go s2, s2 stays (reward 1) or goes to s3, s3 back to s1; gamma = 0.9')
    h, g = Fr(1, 2), Fr(9, 10)                               # coin policy by hand
    # V1 = h g V1 + h g V2, V2 = h (1 + g V2) + h g V3, V3 = g V1
    ratio = h * g / (1 - h * g)                              # V1 = ratio V2
    V2 = h / (1 - h * g - h * g * g * ratio)
    V1 = ratio * V2
    V, adv, p = evaluate(COIN)
    print(f'  coin: V = {V1} , {V2} , {g * V1} = {r(V)}; Adv(go, stay) in s1 {r(adv[0])}, in s2 {r(adv[1])}; p = {r(p)}')
    assert np.allclose(V, [float(V1), float(V2), float(g * V1)], atol=1e-13) and np.allclose((COIN * adv).sum(1), 0, atol=1e-13)
    xs = np.linspace(0, 1, 201)
    curve = [J(x) for x in xs]
    best = minimize_scalar(lambda x: -J(x), bounds=(0.5, 1), method='bounded', options=dict(xatol=1e-10))
    print(f'  one shared probability x of stay: J(0) = {curve[0]:.4f}, J(0.5) = {J(0.5):.4f}, J(1) = {abs(curve[-1]):.4f}; best x = {best.x:.4f}, J = {-best.fun:.4f}')
    tab = max(J(a, b) for a in (0, 1) for b in (0, 1))
    p9, one9 = evaluate(policy(0, 1))[2], (policy(0, 1) * adv).sum(1)
    print(f'  self-check 1: from the coin to go in s1, stay in s2: mean old advantage {r(one9)}, new visitation {r(p9)}, gain {10 * p9 @ one9:.5f}')
    print(f'  best policy with separate probabilities: go in s1, stay in s2, J = {tab:.4f}')
    assert np.isclose(tab, 9)
    DATA['world'] = dict(V=r(V), adv=r(adv[:2]), p=r(p), x=r(xs), J=r(curve), best=[best.x, -best.fun])
    return best.x, -best.fun


def difference():
    section('performance difference lemma, from the coin to x = 0.8')
    new = policy(0.8, 0.8)
    V, adv, p_old = evaluate(COIN)
    p_new = evaluate(new)[2]
    m = (new * adv).sum(1)
    gain = J(0.8) - J(0.5)
    print(f'  mean old advantage under the new policy: {r(m)}; old visitation {r(p_old)}, new visitation {r(p_new)}')
    print(f'  10 * sum p_new m = {10 * p_new @ m:.5f}, true gain {gain:.5f}; 10 * sum p_old m = {10 * p_old @ m:.5f} (the surrogate)')
    print(f'  terms with the new p: {r(10 * p_new * m)}, with the old p: {r(10 * p_old * m)}')
    assert np.isclose(10 * p_new @ m, gain, atol=1e-12)
    DATA['pdl'] = dict(m=r(m), pold=r(p_old), pnew=r(p_new), gain=gain, sur=10 * p_old @ m, tnew=r(10 * p_new * m), told=r(10 * p_old * m), Vnew=r(evaluate(new)[0]))
    last = policy(1.0, 1.0)
    p1, m1 = evaluate(last)[2], (last * adv).sum(1)
    print(f'  to x = 1: mean old advantage {r(m1)}, new visitation {r(p1)}: true gain {10 * p1 @ m1:.5f} = {J(1.0) - J(0.5):.5f}, surrogate {10 * p_old @ m1:.5f}')
    rng = np.random.default_rng(0)
    worst = 0
    for _ in range(2000):
        a, b, g = policy(*rng.random(2)), policy(*rng.random(2)), rng.uniform(0.1, 0.99)
        Va, A, _ = evaluate(a, g)
        Vb, _, pb = evaluate(b, g)
        worst = max(worst, abs(Vb[0] - Va[0] - pb @ (b * A).sum(1) / (1 - g)) * (1 - g))
    print(f'  2,000 random pairs and discounts: largest error of the lemma {worst:.1e} (times 1 - gamma)')
    assert worst < 1e-12


def bound(best_x, best_J):
    section('the lower bound (3.85), from the coin')
    rows = {}
    for x in (0.505, 0.51, 0.55, 0.6, 0.7, 0.8, 0.9, 1.0):
        g, s, q = lower_bound(policy(x, x), COIN)
        rows[x] = (g, s, q)
        print(f'  x = {x:5.3f}: gain {g:+.4f}, surrogate {s:+.4f}, penalty {q:.4f}, bound {s - q:+.4f}; off by {g - s:+.5f}')
    _, s1, q1 = lower_bound(policy(0.6, 0.6), COIN)          # surrogate linear, penalty quadratic in the step
    a, b = s1 / 0.1, q1 / 0.01
    step, guar = a / (2 * b), a * a / (4 * b)
    g, s, q = lower_bound(policy(0.5 + step, 0.5 + step), COIN)
    print(f'  surrogate = {a:.4f} d, penalty = {b:.2f} d^2 for a step d; bound is zero at d = {a / b:.4f}, largest at d = {step:.5f}: guaranteed {guar:.5f}, true gain {g:.5f}')
    assert np.isclose(s - q, guar)
    true_at_step = g
    ds = np.linspace(-0.01, 0.03, 81)
    fine = [lower_bound(policy(0.5 + d, 0.5 + d), COIN) for d in ds]
    assert all(q[0] >= q[1] - q[2] - 1e-12 for q in fine)
    xs = np.linspace(0.3, 1, 141)
    wide = [lower_bound(policy(x, x), COIN) for x in xs]

    print('  where the bound loses, x = 0.6:')
    new = policy(0.6, 0.6)
    V, adv, p = evaluate(COIN)
    pn, m = evaluate(new)[2], (new * adv).sum(1)
    real = abs((pn - p) @ m) * 10
    holder = np.abs(pn - p).sum() * np.abs(m).max() * 10
    tvs = p @ (0.5 * np.abs(new - COIN).sum(1))
    print(f'    true correction {real:.5f}; largest |mean adv| times the real shift of p {holder:.5f}; with the shift bounded by the TV {rows[0.6][2]:.5f}')
    print(f'    real shift |p_new - p_old|_1 = {np.abs(pn - p).sum():.5f}, its bound 2 gamma/(1-gamma) E TV = {18 * tvs:.5f}; C = {np.abs(m).max():.5f}, E TV = {tvs:.5f}')

    def climb(gamma, frac=0.99, cap=10 ** 6):
        top = -minimize_scalar(lambda x: -J(x, gamma=gamma), bounds=(0.5, 1), method='bounded', options=dict(xatol=1e-10)).fun
        x, n, path = 0.5, 0, [0.5]
        while J(x, gamma=gamma) < frac * top and n < cap:
            _, s, q = lower_bound(policy(x + 1e-4, x + 1e-4), policy(x, x), gamma)
            x += (s / 1e-4) / (2 * q / 1e-8)
            n += 1
            path.append(x)
        return n, x, top, path
    for gamma in (0.5, 0.9, 0.95, 0.99):
        n, x, top, path = climb(gamma)
        _, s, q = lower_bound(policy(0.501, 0.501), COIN, gamma)
        print(f'  gamma = {gamma}: first step {s / 1e-3 / (2 * q / 1e-6):.6f}; maximising the bound needs {n} exact updates to come within 1 % of the best shared J = {top:.4f} (x = {x:.4f})')
        if gamma == 0.9:
            Js = [J(x) for x in path]
            assert np.all(np.diff(Js) > 0) and np.isclose(top, best_J)
            DATA['climb'] = n
    rng = np.random.default_rng(1)
    slack = []
    for _ in range(5000):
        g, s, q = lower_bound(policy(*rng.random(2)), policy(*rng.random(2)), rng.uniform(0.1, 0.99))
        slack.append(g - s + q)
    print(f'  5,000 random pairs of policies and discounts: smallest gain minus bound {min(slack):.2e}')
    assert min(slack) > -1e-10
    DATA['bound'] = dict(d=r(ds), fine=r(np.array(fine).T), x=r(xs), wide=r(np.array(wide).T), a=a, b=b, step=step, guar=guar, gain=true_at_step, links=r([real, holder, rows[0.6][2]]))

    section('two separate numbers: the exact surrogate never misleads')
    worst = np.inf
    for _ in range(5000):
        x = rng.uniform(0.02, 0.98, 2)
        A = evaluate(policy(*x))[1]
        v, t = A[:2, STAY] - A[:2, GO], rng.exponential(5)
        y = sigmoid(np.log(x / (1 - x)) + t * v)
        worst = min(worst, J(*y) - J(*x))
    print(f'  5,000 random starts and step lengths along the natural gradient, one number per state: smallest gain {worst:.2e}')
    assert worst > -1e-10


# ---------------------------------------------------------------- Section 3.3.2
def trpo():
    section('TRPO, two numbers, from stay = (0.8, 0.2), delta = 0.05')
    x, delta = np.array([0.8, 0.2]), 0.05
    th = np.log(x / (1 - x))
    _, adv, p = evaluate(policy(*x))
    f = p[:2] * x * (1 - x)
    v, g = adv[:2, STAY] - adv[:2, GO], f * (adv[:2, STAY] - adv[:2, GO])
    eta = np.sqrt(2 * delta / (v @ (f * v)))

    def kl(theta):
        y = sigmoid(theta)
        return p[:2] @ (x * np.log(x / y) + (1 - x) * np.log((1 - x) / (1 - y)))
    angle = np.degrees(np.arccos(g @ v / np.linalg.norm(g) / np.linalg.norm(v)))
    print(f'  p = {r(p)}, g = {r(g)}, F = diag{r(f)}, natural gradient v = {r(v)}, angle between them {angle:.1f} degrees, eta = {eta:.4f}')
    tries = []
    for j in range(3):
        t = th + eta * 0.8 ** j * v
        L = p @ (policy(*sigmoid(t)) * adv).sum(1)
        tries.append([*t, kl(t), J(*sigmoid(t))])
        print(f'  shrink 0.8^{j}: theta = {r(t)}, x = {r(sigmoid(t))}, KL = {kl(t):.5f}, quadratic model {0.5 * (t - th) @ (f * (t - th)):.5f}, L = {L:.4f}, J = {J(*sigmoid(t)):.4f}')
    new, k, j = ex.trpo_step(th, delta)
    assert j == 1 and tries[0][2] > delta >= k and np.allclose(new, tries[1][:2])
    print(f'  J before: {J(*x):.4f}')
    # the plain gradient, scaled to the same quadratic size
    s = np.sqrt(2 * delta / (g @ (f * g)))
    y = th + s * g
    print(f'  plain gradient scaled to the same quadratic model: x = {r(sigmoid(y))}, L = {p @ (policy(*sigmoid(y)) * adv).sum(1):.4f}, J = {J(*sigmoid(y)):.4f}; first-order gain g.d: {g @ (y - th):.4f} against {g @ (eta * v):.4f}')
    assert g @ (eta * v) > g @ (y - th)

    phi = np.linspace(0, 2 * np.pi, 73)
    quad = th + np.sqrt(2 * delta) * np.stack([np.cos(phi), np.sin(phi)], 1) / np.sqrt(f)
    true = []
    for a in phi:
        u = np.array([np.cos(a), np.sin(a)]) / np.sqrt(f)
        true.append(th + brentq(lambda t: kl(th + t * u) - delta, 1e-6, 4) * u)
    path, t = [th], th
    while J(*sigmoid(t)) < 0.99 * 9:
        t, k, _ = ex.trpo_step(t, delta)
        assert k <= delta
        path.append(t)
    print(f'  repeated TRPO steps come within 1 % of J* = 9 after {len(path) - 1} updates: J = {r([J(*sigmoid(q)) for q in path], 3)}')
    gx, gy = np.linspace(-1, 4, 26), np.linspace(-4.2, 1.8, 31)
    DATA['trpo'] = dict(th=r(th), g=r(g), v=r(v), eta=eta, f=r(f), p=r(p), tries=r(tries), quad=r(quad, 3), true=r(true, 3), J0=J(*x), angle=angle, gx=r(gx), gy=r(gy),
                        J=r([[J(*sigmoid(np.array([a, b]))) for a in gx] for b in gy], 2), path=r(path, 3), pathJ=r([J(*sigmoid(q)) for q in path], 3))

    q, seen = th.copy(), []                                   # do the updates of Scene 4 stay near the optimum?
    while J(*sigmoid(q)) < 8.99:                             # further on the probabilities round to 0 and 1
        q, _, _ = ex.trpo_step(q, 0.05)
        seen.append(J(*sigmoid(q)))
    seen = np.array(seen)
    t0 = int(np.flatnonzero(seen >= 0.99 * 9)[0])
    print(f'  two numbers, delta = 0.05: first within 1 % after {t0 + 1} updates, and J rises in every later update until 8.99, after {len(seen)}: {bool((np.diff(seen) > 0).all())}')

    def shared_trpo(gamma, delta, updates=1000):             # one shared number, exact TRPO, for the comparison with the bound
        value = lambda x: evaluate(policy(x, x), gamma)[0][0]
        top = max(value(x) for x in np.linspace(0.5, 0.9999, 20000))
        z, hist = 0.0, []
        for _ in range(updates):
            x1 = sigmoid(z)
            _, A, q = evaluate(policy(x1, x1), gamma)
            slope = x1 * (1 - x1) * (q[:2] @ (A[:2, STAY] - A[:2, GO]))
            F = x1 * (1 - x1) * q[:2].sum()
            step = np.sqrt(2 * delta / F) * np.sign(slope)
            for _ in range(30):
                y1 = sigmoid(z + step)
                if q[:2].sum() * (x1 * np.log(x1 / y1) + (1 - x1) * np.log((1 - x1) / (1 - y1))) <= delta:
                    break
                step *= 0.8
            z += step
            hist.append(value(sigmoid(z)))
        return np.array(hist), top

    print(f'  shared number, exact TRPO from the coin, 1,000 updates (maximising the bound needs {DATA["climb"]} and never falls):')
    for gamma in (0.9, 0.99):
        for delta in (0.001, 0.01, 0.05):
            h, top = shared_trpo(gamma, delta)
            ok = np.flatnonzero(h >= 0.99 * top)
            if len(ok):
                k = ok[0]
                print(f'    gamma = {gamma}, delta = {delta}: first within 1 % after {k + 1} updates, J = {h[k]:.4f}, next {h[k + 1]:.4f}; later updates outside 1 %: {(h[k + 1:] < 0.99 * top).mean():.3f}, lowest {h[k + 1:].min():.4f}; best {top:.4f}')
            else:
                print(f'    gamma = {gamma}, delta = {delta}: never within 1 %; updates 101 to 1,000 stay between {h[100:].min():.4f} and {h[100:].max():.4f}; best {top:.4f}')

    section('F = g g^T with g the mean gradient, p. 65')
    G = np.outer(g, g)
    print(f'  rank {np.linalg.matrix_rank(G)} of 2; g/|g|^2 solves G v = g: residual {np.abs(G @ (g / (g @ g)) - g).max():.1e}, and so does g/|g|^2 + c (g2, -g1): residual {np.abs(G @ (g / (g @ g) + 3 * np.array([g[1], -g[0]])) - g).max():.1e}')
    S = np.zeros((2, 2))
    mix = policy(*x)
    for s in (0, 1):
        for a in (GO, STAY):
            score = np.zeros(2)
            score[s] = a - x[s]
            S += p[s] * mix[s, a] * np.outer(score, score)
    assert np.allclose(S, np.diag(f))
    print(f'  mean of score score^T = diag{r(np.diag(S))}, the matrix of the quadratic model of the KL')
    h = 1e-3
    fd = [(kl(th + h * e) + kl(th - h * e)) / h ** 2 for e in np.eye(2)]
    print(f'  second differences of the KL: {r(fd)}')
    assert np.allclose(fd, f, rtol=1e-5)

    section('Pinsker: KL <= eps^2/2 gives TV <= eps/2')
    rng, worst = np.random.default_rng(2), 0
    for _ in range(20000):
        a, b = rng.dirichlet(np.ones(4) * 0.5), rng.dirichlet(np.ones(4) * 0.5)
        k = np.sum(a * np.log(np.maximum(a, 1e-300) / np.maximum(b, 1e-300)))
        worst = max(worst, 0.5 * np.abs(a - b).sum() / np.sqrt(k / 2))
    e = 0.01
    tight = e / np.sqrt(0.5 * ((0.5 + e) * np.log(1 + 2 * e) + (0.5 - e) * np.log(1 - 2 * e)))
    print(f'  largest TV / sqrt(KL/2) over 20,000 random pairs: {worst:.4f}; for (0.51, 0.49) against a coin: {tight:.5f}')
    assert worst <= 1 and tight > 0.999


# ---------------------------------------------------------------- Section 3.3.3
def clip_terms(x, x_k=0.5, eps=0.2):
    """The four kinds of sample of the shared policy: s1 go, s1 stay, s2 go, s2 stay."""
    _, adv, p = evaluate(policy(x_k, x_k))
    out = []
    for s in (0, 1):
        for a in (GO, STAY):
            rho = (x / x_k) if a == STAY else (1 - x) / (1 - x_k)
            A, wt = adv[s, a], p[s] * 0.5
            out.append((rho, A, wt, min(rho * A, np.clip(rho, 1 - eps, 1 + eps) * A)))
    return out


def ppo_exact():
    section('clipping on the loop, exact, from the coin, eps = 0.2')
    for x in (0.55, 0.7):
        for name, (rho, A, wt, val) in zip(('s1 go  ', 's1 stay', 's2 go  ', 's2 stay'), clip_terms(x)):
            h = 1e-6
            d = [(q[3]) for q in clip_terms(x + h)], [(q[3]) for q in clip_terms(x - h)]
            i = ('s1 go  ', 's1 stay', 's2 go  ', 's2 stay').index(name)
            print(f'  x = {x}: {name} ratio {rho:.2f}, Adv {A:+.4f}, weight {wt:.4f}, term {val:+.4f}, slope in x {(d[0][i] - d[1][i]) / 2 / h:+.4f}')
    xs = np.linspace(0.3, 1, 141)
    clip = [10 * sum(w * v for _, _, w, v in clip_terms(x)) for x in xs]
    sur = [lower_bound(policy(x, x), COIN)[1] for x in xs]
    gain = [J(x) - J(0.5) for x in xs]
    i = int(np.argmax(clip))
    print(f'  clipped objective / (1 - gamma) peaks at x = {xs[i]:.3f} with {clip[i]:.4f}; at x = 1 it is {clip[-1]:.4f}, the surrogate {sur[-1]:.4f}, the true change {gain[-1]:.4f}')
    assert np.isclose(xs[i], 0.6)
    x, path = 0.5, [0.5]
    for _ in range(60):
        grid = np.linspace(0, 1, 100001)
        _, A, p = evaluate(policy(x, x))
        tot = 0
        for s in (0, 1):
            for a, pr in ((GO, 1 - grid), (STAY, grid)):
                b = 1 - x if a == GO else x
                rho = pr / b
                tot = tot + p[s] * b * np.minimum(rho * A[s, a], np.clip(rho, 0.8, 1.2) * A[s, a])
        x = grid[int(np.argmax(tot))]
        path.append(x)
    print(f'  maximising the exact clipped objective again and again: x = {r(path[:12], 4)} ... {path[-1]:.4f}, J = {r([J(q) for q in path[:12]], 4)} ... {J(path[-1]):.4f}')
    DATA['clip'] = dict(x=r(xs), clip=r(clip), sur=r(sur), gain=r(gain), path=r(path))


def batch(rng, n, T, x):
    """n independent rollouts of T steps from the policy x = (n, 2), as arrays [n, T]."""
    s = np.zeros(n, int)
    S, A, Rw, S2, Cut = (np.zeros((n, T), t) for t in (int, int, float, int, bool))
    ix = np.arange(n)
    for t in range(T):
        pr = np.where(s < 2, x[ix, np.minimum(s, 1)], 0.0)
        a = (rng.random(n) < pr).astype(int)
        s2 = P[s, a].argmax(1)
        cut = rng.random(n) > GAMMA
        S[:, t], A[:, t], Rw[:, t], S2[:, t], Cut[:, t] = s, a, R[s, a], s2, cut
        s = np.where(cut, 0, s2)
    return S, A, Rw, S2, Cut


def gae_batch(Rw, v, v2, cut, lam):
    adv, last = np.zeros_like(Rw), np.zeros(len(Rw))
    for t in reversed(range(Rw.shape[1])):
        last = Rw[:, t] + GAMMA * v2[:, t] - v[:, t] + GAMMA * lam * last * ~cut[:, t]
        adv[:, t] = last
    return adv


def policy_gradient(z, S, A, adv, old, eps, shared):
    """Gradient of the mean (clipped) surrogate with respect to the log-odds z = (n, 2), plus the ratios."""
    y = sigmoid(z)
    ix = np.arange(len(z))[:, None]
    ys, os = y[ix, np.minimum(S, 1)], old[ix, np.minimum(S, 1)]
    rho = np.where(S == 2, 1.0, np.where(A == STAY, ys / os, (1 - ys) / (1 - os)))
    live = np.ones_like(rho, bool) if eps is None else ~(((adv > 0) & (rho > 1 + eps)) | ((adv < 0) & (rho < 1 - eps)))
    per = np.where(S == 2, 0.0, live * rho * adv * (A - ys))
    g = np.stack([(per * (S == s)).mean(1) for s in (0, 1)], 1)
    if shared:
        g = np.repeat(g.sum(1, keepdims=True), 2, 1)
    return g, rho, live


def epochs():
    section('many epochs on one batch, 400 seeds, T = 256, shared number from the coin, GAE(0.95) with the exact critic of the coin')
    n, T, M, lr = 400, 256, 200, 2.0
    rng = np.random.default_rng(3)
    V = evaluate(COIN)[0]
    S, A, Rw, S2, Cut = batch(rng, n, T, np.full((n, 2), 0.5))
    adv = gae_batch(Rw, V[S], V[S2], Cut, 0.95)
    old = np.full((n, 2), 0.5)
    # the numpy gradient is the gradient that autograd finds for the listing
    z = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    s, a = torch.as_tensor(S[0]), torch.as_tensor(A[0])
    lp = torch.where(s < 2, torch.nn.functional.logsigmoid(torch.where(a == STAY, 1.0, -1.0) * z), 0.0 * z)
    zero = torch.zeros(T, dtype=torch.float64)
    ex.ppo_loss(lp, torch.where(s < 2, np.log(0.5), 0.0).double(), torch.as_tensor(adv[0]), zero, zero, zero).backward()
    mine = policy_gradient(np.full((1, 2), 0.7), S[:1], A[:1], adv[:1], old[:1], 0.2, True)[0][0, 0]
    print(f'  one batch: autograd {-z.grad.item():.8f}, by hand {mine:.8f}')
    assert np.isclose(-z.grad.item(), mine)
    out, marks = {}, [0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200]
    base = J(0.5)
    for name, eps in (('clip', 0.2), ('free', None)):
        zt, rows, extra = np.zeros((n, 2)), [], []
        for m in range(M + 1):
            g, rho, live = policy_gradient(zt, S, A, adv, old, eps, True)
            if m in marks:
                rows.append([J(q) - base for q in sigmoid(zt[:, 0])])
                extra.append([sigmoid(zt[:, 0]).mean(), np.mean([np.abs(q[s < 2] - 1).max() for q, s in zip(rho, S)]), (~live).mean() if eps else 0.0])
            zt = zt + lr * g
        mean, se = mse(np.array(rows).T)
        worse = (np.array(rows) < 0).mean(1)
        out[name] = dict(mean=r(mean), se=r(se), worse=r(worse), x=r([e[0] for e in extra]), ratio=r([e[1] for e in extra]), dead=r([e[2] for e in extra]))
        for k, m in enumerate(marks):
            if m in (1, 5, 10, 20, 50, 100, 200):
                print(f'  {name}, {m:3d} epochs: change of J {mean[k]:+.4f} (se {se[k]:.4f}), runs below the start {worse[k]:.3f}, mean x {extra[k][0]:.3f}, mean largest |ratio - 1| {extra[k][1]:.3f}, clipped samples {extra[k][2]:.3f}')
    d = np.array(out['clip']['mean']) - np.array(out['free']['mean'])
    print(f'  first epoch: identical updates, difference {d[1]:.1e}')
    assert abs(d[1]) < 1e-12
    DATA['epochs'] = dict(marks=marks, n=n, T=T, lr=lr, **out)

    section('the same clipped batches with other step sizes: the clip does not bound the ratio')
    rows = []
    for lr2 in (0.5, 2, 8, 32):
        zt, top = np.zeros((n, 2)), np.zeros(n)
        for m in range(30):
            g, rho, _ = policy_gradient(zt, S, A, adv, old, 0.2, True)
            zt = zt + lr2 * g
        x = sigmoid(zt[:, 0])
        big = np.maximum(x, 1 - x) / 0.5
        m, se = mse(big)
        dm, ds = mse([J(q) - base for q in x])
        rows.append([lr2, m, se, (big > 1.2).mean(), dm, ds])
        print(f'  step size {lr2:4}: after 30 epochs the larger ratio is {m:.3f} (se {se:.3f}), above 1.2 in {(big > 1.2).mean():.3f} of the runs; change of J {dm:+.4f} (se {ds:.4f})')
    DATA['epochs']['lrs'] = r(rows)


def ppo_training():
    section('Algorithm 9 in full: 40 seeds, T = 256, M = 10, eps = 0.2, step size 1, critic learned from zero, 150 iterations')
    res = {}
    for shared, best in ((True, DATA['world']['best'][1]), (False, 9.0)):
        for eps in (0.2, None):
            for M in (10,):
                rng = np.random.default_rng(4)
                n, T = 40, 256
                z, w = np.zeros((n, 2)), np.zeros((n, 3))
                hist = [[J(*q) for q in sigmoid(z)]]
                ix = np.arange(n)[:, None]
                for _ in range(150):
                    old = sigmoid(z)
                    S, A, Rw, S2, Cut = batch(rng, n, T, old)
                    adv = gae_batch(Rw, w[ix, S], w[ix, S2], Cut, 0.95)
                    y = adv + w[ix, S]
                    for _ in range(M):
                        g, _, _ = policy_gradient(z, S, A, adv, old, eps, shared)
                        e = y - w[ix, S]
                        z = z + g
                        w = w + np.stack([(e * (S == s)).mean(1) for s in range(3)], 1)
                    hist.append([J(*q) for q in sigmoid(z)])
                H = np.array(hist)
                m, se = mse(H[-1])
                fell = np.diff(H, axis=0) < 0
                drop, late = fell.mean(), fell[H[:-1] > 0.99 * best].sum() / fell.sum()
                key = ('shared' if shared else 'table') + ('_clip' if eps else '_free')
                res[key] = r([m, se, drop, H[-1].min()])
                print(f'  {"one shared number" if shared else "two numbers      "}, {"clipped  " if eps else "unclipped"}: final J {m:.4f} (se {se:.4f}, worst run {H[-1].min():.4f}) of {best:.4f}; J fell in {drop:.3f} of the updates, {late:.3f} of these from a J within 1 % of the best')
    DATA['ppo'] = res


def ppo_second_batch():
    section('Algorithm 9 with one shared number, a second batch of 40 seeds')
    for eps in (0.2, None):
        rng, n, T = np.random.default_rng(104), 40, 256
        z, w, ix = np.zeros((n, 2)), np.zeros((n, 3)), np.arange(n)[:, None]
        for _ in range(150):
            old = sigmoid(z)
            S, A, Rw, S2, Cut = batch(rng, n, T, old)
            adv = gae_batch(Rw, w[ix, S], w[ix, S2], Cut, 0.95)
            y = adv + w[ix, S]
            for _ in range(10):
                g, _, _ = policy_gradient(z, S, A, adv, old, eps, True)
                e = y - w[ix, S]
                z, w = z + g, w + np.stack([(e * (S == s)).mean(1) for s in range(3)], 1)
        H = np.array([J(*q) for q in sigmoid(z)])
        m, se = mse(H)
        print(f'  {"clipped  " if eps else "unclipped"}: final J {m:.4f} (se {se:.4f}, worst run {H.min():.4f})')


def ppo_listing():
    section('Algorithm 9, the listing on the page')
    J1, _ = ex.ppo(150, 256, 10, 1.0, np.random.default_rng(0))
    J2, _ = ex.ppo(150, 256, 10, 1.0, np.random.default_rng(0), shared=True)
    print(f'  the listing, seed 0: two numbers {J1[-1]:.4f}, one number {J2[-1]:.4f}; updates in which J fell: {(np.diff(J1) < 0).mean():.3f}, {(np.diff(J2) < 0).mean():.3f}')


# ---------------------------------------------------------------- Section 3.3.4
def two_kls():
    section('VMPO: which KL covers modes')
    a = np.arange(21)
    bump = lambda m, s: np.exp(-0.5 * ((a - m) / s) ** 2) / np.exp(-0.5 * ((a - m) / s) ** 2).sum()
    pk = 0.5 * bump(5, 1.5) + 0.5 * bump(15, 1.5)
    KL = lambda p, q: float(np.sum(p * (np.log(np.maximum(p, 1e-300)) - np.log(np.maximum(q, 1e-300)))))
    fits = {}
    for name, f in (('first', lambda t: KL(bump(t[0], np.exp(t[1])), pk)), ('second', lambda t: KL(pk, bump(t[0], np.exp(t[1]))))):
        best = min((minimize(f, [m, np.log(s)], method='Nelder-Mead', options=dict(xatol=1e-9, fatol=1e-12)) for m in (4, 10, 11, 16) for s in (1.5, 5)), key=lambda q: q.fun)
        m, s = best.x[0], np.exp(best.x[1])
        fits[name] = (m, s, best.fun)
        print(f'  one bump, minimise KL({"pi || pi_k" if name == "first" else "pi_k || pi"}): centre {m:.3f}, width {s:.3f}, KL {best.fun:.4f}, entropy {-np.sum(bump(m, s) * np.log(np.maximum(bump(m, s), 1e-300))):.3f}')
    DATA['kl'] = dict(pk=r(pk), first=r(bump(*fits['first'][:2])), second=r(bump(*fits['second'][:2])), fit=r([*fits['first'], *fits['second']]))

    def solve_first(pk, A, d):                               # max E_pi A, KL(pi || pk) <= d
        w, _ = ex.e_step(A, pk, d)
        return pk * w

    def solve_second(pk, A, d):                              # max E_pi A, KL(pk || pi) <= d: pi = pk lam / (nu - A)
        def pi_of(u):
            q = pk / (A.max() + np.exp(u) - A)
            return q / q.sum()
        return pi_of(brentq(lambda u: KL(pk, pi_of(u)) - d, -30, 15))
    pk4, A4, d = np.array([0.4, 0.1, 0.1, 0.4]), np.array([1.0, 0.5, -0.5, -1.0]), 0.5
    A4 = A4 - pk4 @ A4
    one, two = solve_first(pk4, A4, d), solve_second(pk4, A4, d)
    H = lambda p: float(-np.sum(p * np.log(np.maximum(p, 1e-300))))
    print(f'  four actions, pi_k = {pk4.tolist()}, Adv = {A4.tolist()}, delta = {d}: KL(pi||pi_k) gives {r(one, 4)}, entropy {H(one):.4f}, E Adv {one @ A4:.4f}; KL(pi_k||pi) gives {r(two, 4)}, entropy {H(two):.4f}, E Adv {two @ A4:.4f}; pi_k entropy {H(pk4):.4f}')
    assert np.isclose(KL(one, pk4), d, atol=1e-6) and np.isclose(KL(pk4, two), d, atol=1e-6)
    for f, sol, con in ((solve_first, one, lambda q: d - KL(q, pk4)), (solve_second, two, lambda q: d - KL(pk4, q))):
        num = minimize(lambda q: -q @ A4, pk4, bounds=[(1e-9, 1)] * 4, constraints=[dict(type='eq', fun=lambda q: q.sum() - 1), dict(type='ineq', fun=con)], method='SLSQP', options=dict(ftol=1e-13, maxiter=500))
        assert np.isclose(-num.fun, sol @ A4, atol=1e-5)
    N = 1000
    for n_act, d2 in ((4, 0.1), (10, 0.1), (10, 0.3)):
        rng, less, small = np.random.default_rng(5), 0, 0
        for _ in range(N):
            q, A = rng.dirichlet(np.ones(n_act)), rng.normal(size=n_act)
            q = 0.98 * q + 0.02 / n_act
            A = A - q @ A
            o, t = solve_first(q, A, d2), solve_second(q, A, d2)
            less += H(o) < H(t)
            small += (o / q).min() < (t / q).min()
        print(f'  {N} random cases with {n_act} actions and delta = {d2}: KL(pi||pi_k) leaves the lower entropy in {less / N:.3f}, and the smaller least ratio pi/pi_k in {small / N:.3f}')
    DATA['kl'].update(four=dict(pk=r(pk4), A=r(A4), one=r(one), two=r(two), H=r([H(pk4), H(one), H(two)])))

    section('VMPO: the E step on the loop, coin, delta = 0.1')
    V, adv, p = evaluate(COIN)
    prob = np.append(np.outer(p[:2], [0.5, 0.5]).ravel(), p[2])      # s1 go, s1 stay, s2 go, s2 stay, s3
    A = np.append(adv[:2].ravel(), 0.0)
    w, lam = ex.e_step(A, prob, 0.1)
    dual = minimize_scalar(lambda q: q * 0.1 + q * np.log(prob @ np.exp(A / q)), bounds=(0.05, 20), method='bounded', options=dict(xatol=1e-10))
    psi = prob * w
    marg = [psi[0] + psi[1], psi[2] + psi[3], psi[4]]
    print(f'  weights {r(w, 4)}, lambda = {lam:.4f} by the constraint, {dual.x:.4f} by the dual (3.102); E_psi Adv = {psi @ A:.4f} = dual value {dual.fun:.4f}')
    print(f'  state probabilities before {r(p, 4)}, after the E step {r(marg, 4)}')
    print(f'  policy read off psi: stay {psi[1] / marg[0]:.4f} in s1, {psi[3] / marg[1]:.4f} in s2')
    assert np.isclose(lam, dual.x, rtol=1e-4) and np.isclose(psi @ A, dual.fun, atol=1e-6)
    def fixed_states(lam):                                   # psi = p(s) pi(a|s) as in (3.97): one normaliser per state
        q = 0.5 * np.exp(adv[:2] / lam)
        q /= q.sum(1, keepdims=True)
        return q, float((p[:2, None] * q * np.log(q / 0.5)).sum())
    lam2 = brentq(lambda u: fixed_states(u)[1] - 0.1, 0.05, 50)
    q2 = fixed_states(lam2)[0]
    print(f'  with the state probabilities held fixed, as (3.97) says: lambda = {lam2:.4f}, stay {q2[0, 1]:.4f}, {q2[1, 1]:.4f}, E Adv = {(p[:2, None] * q2 * adv[:2]).sum():.4f}')
    DATA['vmpo'] = dict(w=r(w), lam=lam, before=r(p), after=r(marg))
    shared_x = brentq(lambda x: prob[:4] @ (w[:4] * np.array([-1 / (1 - x), 1 / x] * 2)), 0.01, 0.99)
    print(f'  M step without its constraint for the shared number: x = {shared_x:.4f}')


# ---------------------------------------------------------------- Section 3.4.1
def moments(T, pi, pi_b, gamma=GAMMA):
    """Exact mean and variances of one trajectory's estimate from s1: ordinary, per decision, on-policy."""
    q = np.where(pi_b > 0, pi ** 2 / np.where(pi_b > 0, pi_b, 1), 0)
    a, b, c, v, z, mc = np.ones(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
    for _ in range(T):
        c = (q * (R ** 2 * (P @ a) + 2 * gamma * R * (P @ b) + gamma ** 2 * (P @ c))).sum(1)
        b = (q * (R * (P @ a) + gamma * (P @ b))).sum(1)
        a = (q * (P @ a)).sum(1)
        z = (q * (R ** 2 + 2 * gamma * R * (P @ v) + gamma ** 2 * (P @ z))).sum(1)
        mc = (pi * (R ** 2 + 2 * gamma * R * (P @ v) + gamma ** 2 * (P @ mc))).sum(1)
        v = (pi * (R + gamma * (P @ v))).sum(1)
    return v[0], c[0] - v[0] ** 2, z[0] - v[0] ** 2, mc[0] - v[0] ** 2, a[0]


def simulate(rng, n, T, x):
    s, rew, ratio = np.zeros(n, int), np.zeros((n, T)), np.ones((n, T))
    for t in range(T):
        a = (rng.random(n) < 0.5).astype(int)
        a[s == 2] = GO
        rew[:, t] = R[s, a]
        ratio[:, t] = np.where(s == 2, 1.0, TARGET[s, a] / 0.5)
        s = P[s, a].argmax(1)
    return rew, ratio


def importance():
    section('importance sampling: data from the coin, target stays with 0.1 in s1 and 0.9 in s2, gamma = 0.9')
    print(f'  one step: E ratio^2 = 0.1^2/0.5 + 0.9^2/0.5 = {0.01 / 0.5 + 0.81 / 0.5:.2f}')
    q = np.where(COIN > 0, TARGET ** 2 / np.where(COIN > 0, COIN, 1), 0)
    rate = max(abs(np.linalg.eigvals(np.einsum('sa,sat->st', q, P))))
    print(f'  growth of E W^2 per step in the long run: {rate:.4f}; per-decision second moment {rate * 0.81:.4f}')
    Ts = [1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30]
    rows = [moments(T, TARGET, COIN) for T in Ts]
    for T, (v, i, d, m, w) in zip(Ts, rows):
        need = [k / (0.1 * v) ** 2 if v else 0 for k in (i, d, m)]
        print(f'  T = {T:2d}: J = {v:.4f}; standard deviation of one estimate: ordinary {i ** 0.5:.4g}, per decision {d ** 0.5:.4g}, on-policy {m ** 0.5:.4g}; trajectories for 10 % error: {need[0]:.3g}, {need[1]:.3g}, {need[2]:.3g}; E W^2 = {w:.4g}')
    # brute force for T = 5 over all action sequences, from the definitions
    T, tot = 5, np.zeros(6)
    for code in range(2 ** T):
        s, pb, rew, rat = 0, 1.0, [], []
        for t in range(T):
            a = code >> t & 1
            if s == 2 and a:
                pb = 0
            pb *= COIN[s, a]
            rew.append(R[s, a])
            rat.append(TARGET[s, a] / COIN[s, a] if COIN[s, a] else 0)
            s = P[s, a].argmax()
        if pb:
            o, d = ex.off_policy_estimates(np.array([rew]), np.array([rat]))
            tot += pb * np.array([1, o[0], o[0] ** 2, d[0], d[0] ** 2, 0])
    v, i, d, _, _ = moments(5, TARGET, COIN)
    assert np.allclose([tot[0], tot[1], tot[2] - v * v, tot[3], tot[4] - v * v], [1, v, i, v, d])
    print('  T = 5 again by listing all action sequences: means and variances agree')
    rng = np.random.default_rng(6)
    sets, n = 1000, 1000
    out = {}
    for T in (5, 20):
        est = []
        for _ in range(sets // 100):
            rew, ratio = simulate(rng, 100 * n, T, None)
            est.append([e.reshape(100, n).mean(1) for e in ex.off_policy_estimates(rew, ratio)])
        est = np.concatenate(est, 1)
        v = moments(T, TARGET, COIN)[0]
        for name, e in zip(('ordinary    ', 'per decision'), est):
            print(f'  T = {T:2d}, {sets} datasets of {n} trajectories, {name}: median {np.median(e):.4f}, mean {e.mean():.4f}, below half of J in {(e < v / 2).mean():.3f}; within 10 % in {(abs(e / v - 1) < 0.1).mean():.3f}; J = {v:.4f}')
        out[T] = dict(J=v, med=r(np.median(est, 1)), low=r((est < v / 2).mean(1)), hist=[np.histogram(np.minimum(e, 2.999 * v), bins=np.linspace(0, 3 * v, 31))[0].tolist() for e in est])
    # one path for the scene: go, stay, stay, go
    rew, rat = np.array([[0, 1, 1, 0.0]]), np.array([[1.8, 1.8, 1.8, 0.2]])
    o, d = ex.off_policy_estimates(rew, rat)
    print(f'  the path go, stay, stay, go: weights {r(np.cumprod(rat))}; ordinary {o[0]:.4f}, per decision {d[0]:.4f}')
    v2 = moments(2, TARGET, COIN)
    print(f'  T = 2 by hand: J = {v2[0]:.4f}')
    DATA['is'] = dict(T=Ts, J=r([q[0] for q in rows]), sd=[[float(f'{q[k] ** 0.5:.5g}') for q in rows] for k in (1, 2, 3)], sets=out, path=dict(w=r(np.cumprod(rat)), o=o[0], d=d[0]), rate=rate)

    section('self-check 3: per-decision weights can be noisier')
    rho = {GO: 0.4, STAY: 1.6}                               # target stays with 0.8, behaviour is a coin, one state, r0 = 1, r1 = -1
    o2 = d2 = o1 = d1 = 0
    for a in (0, 1):
        for b in (0, 1):
            o, d = rho[a] * rho[b] * (1 - 1), rho[a] - rho[a] * rho[b]
            o1, o2, d1, d2 = o1 + o / 4, o2 + o * o / 4, d1 + d / 4, d2 + d * d / 4
    print(f'  rewards +1 then -1, gamma = 1: ordinary mean {o1}, variance {o2 - o1 ** 2:.4f}; per decision mean {d1:.1e}, variance {d2 - d1 ** 2:.4f}')
    assert np.isclose(d2, (0.5 * (0.16 + 2.56)) * 0.36)


# ---------------------------------------------------------------- Section 3.4.2
def vtrace():
    section('V-trace on the loop: data from the coin, target (0.1, 0.9)')
    V, Vb = evaluate(TARGET)[0], evaluate(COIN)[0]
    print(f'  V_pi = {r(V)}, V_pib = {r(Vb)}')

    def operator(v, rb, cb):
        m, c = np.minimum(rb * COIN, TARGET), np.minimum(cb * COIN, TARGET)
        delta = (m * (R + GAMMA * P @ v - v[:, None])).sum(1)
        return v + np.linalg.solve(np.eye(3) - GAMMA * np.einsum('sa,sat->st', c, P), delta)
    rows = []
    for rb in (0.1, 0.2, 0.5, 1.0, 1.5, 1.8, 3.0):
        q = ex.truncated_policy(TARGET, COIN, rb)
        want = evaluate(q)[0]
        for cb in (0.0, min(1.0, rb), rb):
            v = np.zeros(3)
            for k in range(4000):
                v = operator(v, rb, cb)
            assert np.allclose(v, want, atol=1e-9)
        rows.append([rb, q[0, STAY], q[1, STAY], want[0], want[0] - V[0]])
        print(f'  rho_bar = {rb}: policy evaluated stays with {q[0, STAY]:.4f}, {q[1, STAY]:.4f}; V(s1) = {want[0]:.4f}, bias {want[0] - V[0]:+.4f}; the iteration ends there for c_bar = 0, {min(1.0, rb)}, {rb}')
    one = evaluate(ex.truncated_policy(TARGET, COIN, 1.0))[0]
    print(f'  rho_bar = 1: V = {r(one)}, bias {r(one - V)}')
    rates = {}
    for rb, cb in ((1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.8, 0.0), (1.8, 1.0), (1.8, 1.8)):
        e = np.eye(3)
        M = np.stack([operator(e[i], rb, cb) - operator(np.zeros(3), rb, cb) for i in range(3)], 1)
        rho = max(abs(np.linalg.eigvals(M)))
        v, k = np.zeros(3), 0
        goal = evaluate(ex.truncated_policy(TARGET, COIN, rb))[0]
        while abs(v - goal).max() > 0.01 * goal.max():
            v, k = operator(v, rb, cb), k + 1
        rates[f'{rb},{cb}'] = [float(rho), k]
        print(f'  rho_bar = {rb}, c_bar = {cb}: error shrinks by {rho:.4f} per sweep in the long run, {k} sweeps to 1 %')
    hi, tr = policy(0.95, 0.95), None
    tr = ex.truncated_policy(hi, COIN, 1.0)
    print(f'  target 0.95, 0.95 with rho_bar = 1: V-trace finds {evaluate(tr)[0][0]:.4f}, target {evaluate(hi)[0][0]:.4f}, coin {Vb[0]:.4f}: the value need not lie between')
    b3, t3 = np.ones(3) / 3, np.array([1, 2, 0]) / 3
    q3 = np.minimum(b3, t3)
    print(f'  three actions, behaviour {r(b3, 3)}, target {r(t3, 3)}, rho_bar = 1: policy evaluated {r(q3 / q3.sum(), 3)}, not between the two')
    curves = {}
    for cb in (0.0, 0.5, 1.0):
        v, c = np.zeros(3), [0.0]
        for _ in range(40):
            v = operator(v, 1.0, cb)
            c.append(v[0])
        curves[str(cb)] = r(c)
    grid = np.round(np.arange(0.05, 2.001, 0.05), 2)
    DATA['vtrace'] = dict(V=r(V), Vb=r(Vb), one=r(one), rows=r(rows), rates=rates, curves=curves, grid=[[float(g), evaluate(ex.truncated_policy(TARGET, COIN, g))[0][0]] for g in grid])

    def spread(v, rb, cb, T):
        """Exact standard deviation of one target for s1, at the fixed point v, pooled over the visits of a stretch of T steps."""
        ratio = np.divide(TARGET, COIN, out=np.zeros((3, 2)), where=COIN > 0)
        rho, c = np.minimum(rb, ratio), GAMMA * np.minimum(cb, ratio)
        d = rho * (R + GAMMA * P @ v - v[:, None])
        m, q, M, Q2 = np.zeros(3), np.zeros(3), [], []
        for _ in range(T):                                   # the walk goes on with probability 0.9
            m, q = (COIN * (d + c * GAMMA * (P @ m))).sum(1), (COIN * (d ** 2 + 2 * d * c * GAMMA * (P @ m) + c ** 2 * GAMMA * (P @ q))).sum(1)
            M.append(m[0])
            Q2.append(q[0])
        s, visit = np.array([1.0, 0.0, 0.0]), []
        for _ in range(T):
            visit.append(s[0])
            s = GAMMA * s @ np.einsum('sa,sat->st', COIN, P) + (1 - GAMMA) * np.array([1.0, 0.0, 0.0])
        visit = np.array(visit) / np.sum(visit)
        M, Q2 = np.array(M), np.array(Q2)
        step = GAMMA * np.einsum('sa,sat->st', COIN * c ** 2, P)
        return np.sqrt(visit @ Q2[::-1] - (visit @ M[::-1]) ** 2), [np.sqrt(Q2[k - 1] - M[k - 1] ** 2) for k in (5, 10, 20, 50)], max(abs(np.linalg.eigvals(step)))

    print('  sampled: 40 seeds, 1,500 stretches of 50 steps each, table step size 1/(20 (1 + k/20)) per visit')
    for rb, cb in ((1.0, 1.0), (2.0, 1.0), (2.0, 2.0)):
        rng, n, T = np.random.default_rng(7), 40, 50
        v, ix, tail = np.zeros((n, 3)), np.arange(n)[:, None], []
        for k in range(1500):
            S, A, Rw, S2, Cut = batch(rng, n, T, np.full((n, 2), 0.5))
            ratio = np.where(S == 2, 1.0, TARGET[S, A] / 0.5)
            v0, v2, rho, c = v[ix, S], v[ix, S2], np.minimum(rb, ratio), np.minimum(cb, ratio)
            out, carry = np.zeros((n, T)), np.zeros(n)
            for t in reversed(range(T)):
                carry = rho[:, t] * (Rw[:, t] + GAMMA * v2[:, t] - v0[:, t]) + GAMMA * c[:, t] * carry * ~Cut[:, t]
                out[:, t] = carry
            if k == 0:
                ref = ex.vtrace(Rw[0], v0[0], v2[0], ratio[0], Cut[0], rb, cb)
                assert np.allclose(ref, out[0] + v0[0])
            lr = 1 / (1 + k / 20)
            for s in range(3):
                v[:, s] += lr * (out * (S == s)).sum(1) / (T * 0.4)   # a fixed divisor: dividing by the count biases the mean
            if k >= 1000:
                tail.append(np.where((S == 0), out, np.nan))
        m, se = mse(v[:, 0])
        want = evaluate(ex.truncated_policy(TARGET, COIN, rb))[0][0]
        sd = np.nanstd(np.concatenate(tail))
        goal = evaluate(ex.truncated_policy(TARGET, COIN, rb))[0]
        exact, by, grow = spread(goal, rb, cb, T)
        print(f'    rho_bar = {rb}, c_bar = {cb}: V(s1) = {m:.4f} (se {se:.4f}), exact fixed point {want:.4f}, V_pi {V[0]:.4f}; standard deviation of one target at s1: exact {exact:.3f}, in the sample {sd:.3f}; exact with 5, 10, 20, 50 steps to go {r(by, 3)}; the second moment of the weight grows by {grow:.3f} a step')
        assert abs(m - want) < 4 * se + 0.02
        DATA['vtrace'][f'sim_{rb}_{cb}'] = r([m, se, exact])
    print('  (3.109) as printed, on-policy with exact V = V_pi: target minus V(s) in expectation is V(s) itself, not 0')
    pi, v = TARGET, V
    T3 = np.einsum('sa,sat->st', pi, P)
    n_step = sum(np.linalg.matrix_power(GAMMA * T3, k) @ (pi * R).sum(1) for k in range(3)) + np.linalg.matrix_power(GAMMA * T3, 3) @ v
    print(f'    3-step return in expectation {r(n_step)}; with the extra V(s_i) {r(n_step + v)}')
    assert np.allclose(n_step, v)


def actor():
    section('off-policy actor: states from the coin, one shared number')
    pb = evaluate(COIN)[2]
    Vb, Ab, _ = evaluate(COIN)

    def approx(x, critic='pi'):                              # derivative (3.117) in x
        A = evaluate(policy(x, x))[1] if critic == 'pi' else Ab
        return sum(pb[s] * (A[s, STAY] - A[s, GO]) for s in (0, 1))
    Jb = lambda x: pb @ evaluate(policy(x, x))[0]
    true = lambda x: (Jb(x + 1e-6) - Jb(x - 1e-6)) / 2e-6
    for x in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
        print(f'  x = {x}: exact derivative of (3.116) {true(x):+.4f}; (3.117) with Q_pi {approx(x):+.4f}; with the values of the coin {approx(x, "b"):+.4f}; J = {J(x):.4f}')
    z1 = brentq(approx, 0.5, 0.999)
    z2 = brentq(true, 0.5, 0.999)
    print(f'  (3.116) is largest at x = {z2:.4f} (J there {J(z2):.4f}); (3.117) is zero at x = {z1:.4f} (J there {J(z1):.4f}); with the coin\'s values it is never zero, so x goes to 1 and J to {abs(J(1.0)):.1f}')
    xs = np.linspace(0.5, 0.995, 100)
    DATA['actor'] = dict(x=r(xs), true=r([true(x) for x in xs]), approx=r([approx(x) for x in xs]), coin=approx(0.5, 'b'), z=[z1, z2], Jz=[J(z1), J(z2)])
    assert np.isclose(J(z1), J(0.5), atol=1e-9)              # not a coincidence: see the page
    for name, flag in (('printed critic ', False), ('weighted critic', True)):
        rows = []
        for seed in range(24):
            x, w = ex.off_policy_ac(0.5, 2500, np.random.default_rng(seed), flag)
            rows.append([x, w[0], J(x)])
        m, se = mse(rows)
        assert abs(m[0] - (z1 if flag else 1.0)) < 0.006
        print(f'  Algorithm 10, {name}, 24 seeds, 2,500 episodes of coin data: x = {m[0]:.4f} (se {se[0]:.4f}), critic V(s1) = {m[1]:.3f} (se {se[1]:.3f}), J = {m[2]:.3f} (se {se[2]:.3f}); V_pib(s1) = {Vb[0]:.3f}')
        DATA['actor']['weighted' if flag else 'printed'] = r([m[0], se[0], m[1], se[1], m[2], se[2]])

    section('(3.121): actions from pi_ref, not from pi_k')
    rng = np.random.default_rng(8)

    def general(pi, pk, ref, gamma, printed):
        Vk, A, _ = evaluate(pk, gamma)
        p = evaluate(ref, gamma)[2]
        ratio = np.where(ref > 0, pi / np.where(ref > 0, ref, 1), 0)
        first = p @ ((pk if printed else ref) * ratio * A).sum(1) / (1 - gamma)
        C = np.abs((pi * A).sum(1)).max()
        return evaluate(pi, gamma)[0][0] - Vk[0], first - 2 * gamma * C / (1 - gamma) ** 2 * (p @ (0.5 * np.abs(pi - ref).sum(1)))
    for same, name in ((False, 'pi, pi_k and pi_ref drawn independently'), (True, 'pi = pi_ref, pi_k drawn independently')):
        bad = [0, 0]
        for _ in range(5000):
            tri = [policy(*rng.uniform(0.02, 0.98, 2)) for _ in range(3)]
            if same:
                tri[0] = tri[2]                              # no penalty, and the printed bound is 0
            for i, printed in enumerate((False, True)):
                g, b = general(*tri, GAMMA, printed)
                bad[i] += int(g < b - 1e-9)
        print(f'  5,000 random triples, {name}: the corrected bound fails {bad[0]} times, the printed one {bad[1]} times')
        assert bad[0] == 0 and bad[1] > 0
    g, b = general(COIN, policy(0.8, 0.8), COIN, 0.9, True)
    g2, b2 = general(COIN, policy(0.8, 0.8), COIN, 0.9, False)
    print(f'  pi = pi_ref = coin, pi_k = 0.8: true change {g:.4f}; printed bound {b:.4f}; corrected {b2:.4f}')
    DATA['ref'] = r([g, b, b2])

    section('(3.119): v_t in place of v_{t+1}, exact values of the coin, s1')
    print(f'  with V(s_(t+1)): go {0.9 * Vb[1] - Vb[0]:+.4f}, stay {0.9 * Vb[0] - Vb[0]:+.4f}; with V(s_t), the mean of v_t, as printed: go and stay {0.9 * Vb[0] - Vb[0]:+.4f}')
    one = [Vb[0] + (0.9 * Vb[1] - Vb[0]), Vb[0] + (0.9 * Vb[0] - Vb[0])]   # one-step target (3.112), rho = 1, after go and after stay
    print(f'  with the one-step target of s_t itself as v_t: go {0.9 * one[0] - Vb[0]:+.4f}, stay {0.9 * one[1] - Vb[0]:+.4f}; gap {0.9 * (one[0] - one[1]):.4f}, right gap {0.9 * (Vb[1] - Vb[0]):.4f}')

    section('mixture of policies against mixture of visits')
    a, b = policy(0.2, 0.2), policy(0.8, 0.8)
    pa, pb2, pm = evaluate(a)[2], evaluate(b)[2], evaluate((a + b) / 2)[2]
    print(f'  stay 0.2 and stay 0.8, half each: mean of the two visitations {r((pa + pb2) / 2, 4)}; visitation of the state-by-state mixture {r(pm, 4)}')

    section('(3.122): the first TD error twice')
    V = evaluate(COIN)[0]
    d, c = np.array([0.5, -0.2, 0.3]), np.array([1.0, 0.4, 1.0])
    ok = d[0] + sum(0.9 ** j * np.prod(c[1:j + 1]) * d[j] for j in range(1, 3))
    pr = d[0] + sum(0.9 ** j * np.prod(c[1:j + 1]) * d[j] for j in range(0, 3))
    print(f'  delta = (0.5, -0.2, 0.3), c = (1, 0.4, 1): from j = 1 {ok:.4f}, as printed {pr:.4f}')


# ---------------------------------------------------------------- Section 3.5
def shop():
    section('gradient-free: the shop')
    n = ex.CAP + 1
    G = np.array([[ex.shop_exact(lo, hi) for hi in range(n)] for lo in range(n)])
    lo, hi = np.unravel_index(G.argmax(), G.shape)
    h, gain = np.zeros(n), None
    Q = None
    for _ in range(3000):                                    # value iteration for the average reward over all policies
        Q = np.full((n, n), -np.inf)
        after = np.array([sum(pr * (ex.PRICE * min(d, y) - ex.HOLD * (y - min(d, y)) + h[y - min(d, y)]) for d, pr in enumerate(ex.DEMAND)) for y in range(n)])
        for s in range(n):
            for y in range(s, n):
                Q[s, y - s] = after[y] - ex.UNIT * (y - s) - ex.ORDER * (y > s)
        new = 0.5 * h + 0.5 * Q.max(1)
        gain, step = 2 * (new - h)[0], np.ptp(new - h)
        h = new - new[0]
        if step < 1e-12:
            break
    pol = Q.argmax(1)
    print(f'  best program: order up to {hi} when stock <= {lo}: {G[lo, hi]:.5f} a day; best of all policies by dynamic programming {gain:.5f}, orders {pol.tolist()}')
    assert np.isclose(gain, G[lo, hi], atol=1e-8)
    srt = np.sort(np.unique(G.round(6)))[::-1]
    print(f'  next best programs earn {srt[1:4]}; {(G > 0.95 * G.max()).sum()} of {n * n} are within 5 %')
    seeds, budget = 100, 160
    found, rnd = [], []
    for s in range(seeds):
        rng = np.random.default_rng(s)
        a, b = ex.cross_entropy(rng)
        found.append(G[a, b])
        rng = np.random.default_rng(10_000 + s)
        tr = rng.integers(0, n, (budget, 2))
        sc = [ex.shop_return(x, y, 200, rng) for x, y in tr]
        x, y = tr[int(np.argmax(sc))]
        rnd.append(G[x, y])
    for name, f in (('cross-entropy method', found), ('best of 160 random programs', rnd)):
        m, se = mse(f)
        print(f'  {name}: mean true profit {m:.4f} (se {se:.4f}), within 1 % of the best in {np.mean(np.array(f) > 0.99 * G.max()):.2f}, within 5 % in {np.mean(np.array(f) > 0.95 * G.max()):.2f} of {seeds} seeds, worst {min(f):.4f}')
    diff = np.array(found) - np.array(rnd)
    print(f'  difference {diff.mean():+.4f} (se {diff.std(ddof=1) / np.sqrt(seeds):.4f}, independent seeds)')
    print('  seeds 0 to 9 end at', [tuple(int(q) for q in ex.cross_entropy(np.random.default_rng(k))) for k in range(10)])
    # one run for the scene
    rng = np.random.default_rng(0)
    mean, std, rounds = np.array([7.0, 7.0]), np.array([4.0, 4.0]), []
    for _ in range(8):
        z = rng.normal(mean, std, size=(20, 2))
        t = np.clip(np.rint(z), 0, ex.CAP).astype(int)
        sc = np.array([ex.shop_return(a, b, 200, rng) for a, b in t])
        top = np.argsort(sc)[-5:]
        rounds.append(dict(mean=r(mean, 2), std=r(std, 2), pts=t.tolist(), top=sorted(int(q) for q in top)))
        mean, std = z[top].mean(0), z[top].std(0) + 0.3
    end = np.clip(np.rint(mean), 0, ex.CAP).astype(int)
    a, b = ex.cross_entropy(np.random.default_rng(0))
    assert (a, b) == tuple(end)
    print(f'  the run of the scene (seed 0) ends at {end.tolist()}, {G[tuple(end)]:.4f} a day; sampler means {[q["mean"] for q in rounds]}')
    DATA['shop'] = dict(G=r(G, 3), best=[int(lo), int(hi)], bestv=G[lo, hi], rounds=rounds, end=end.tolist(), endv=G[tuple(end)], cem=r(mse(found)), rnd=r(mse(rnd)))
    # both optimisers from the same starts, with the same budgets
    cell = lambda q: (min(max(round(float(q[0])), 0), ex.CAP), min(max(round(float(q[1])), 0), ex.CAP))

    def cem(rng, start, rounds, score, spread):
        mean, std = np.array(start, float), np.array([spread, spread])
        for _ in range(rounds):
            z = rng.normal(mean, std, size=(20, 2))
            top = z[np.argsort(score(z, rng))[-5:]]
            mean, std = top.mean(0), top.std(0) + 0.3
        return mean

    def es(rng, start, rounds, score, lr, sig=1.5):
        th = np.array(start, float)
        for _ in range(rounds):
            e = rng.normal(size=(10, 2))
            f = score(np.stack([th + sig * e, th - sig * e], 1).reshape(20, 2), rng).reshape(10, 2) @ [1.0, -1.0]
            th = th + lr * (f[:, None] * e).mean(0) / (2 * sig)
        return th
    memo = {}

    def fast(q, rng, days=200):                              # ex.shop_return with the days of each program tabulated
        if q not in memo:
            memo[q] = []
            for st in range(n):
                o = ex.order_up_to(st, *q)
                left = [st + o - min(d, st + o) for d in range(6)]
                memo[q].append([(y, ex.PRICE * (st + o - y) - ex.UNIT * o - ex.ORDER * (o > 0) - ex.HOLD * y) for y in left])
        tab, st, total = memo[q], 0, 0.0
        for d in rng.choice(6, size=days, p=ex.DEMAND).tolist():
            st, gain = tab[st][d]
            total += gain
        return total / days
    assert all(np.isclose(fast((lo, hi), np.random.default_rng(k)), ex.shop_return(lo, hi, 200, np.random.default_rng(k))) for k, (lo, hi) in enumerate([(1, 10), (7, 7), (3, 12), (0, 0), (9, 3)]))

    def exact(z, rng):
        k = np.clip(np.rint(z), 0, ex.CAP).astype(int)
        return G[k[:, 0], k[:, 1]]

    def noisy(z, rng):
        return np.array([fast(cell(q), rng) for q in z])
    same = [(7, 7)] * 100
    drawn, fresh = (np.random.default_rng(k).uniform(0, ex.CAP, (100, 2)) for k in (77, 78))
    table = {}

    def ends(run, starts, first, rounds, score, setting):
        q = [run(np.random.default_rng(first + k), starts[k], rounds, score, setting) for k in range(100)]
        f = np.array([G[cell(e)] for e in q])
        return q, f, f'{setting:g}: {f.mean():.3f} (se {mse(f)[1]:.3f}, within 1 % in {(f > 0.99 * G.max()).mean():.2f})'
    print('  the two optimisers, 100 runs per entry; random starts are uniform on [0, 14]^2 and the same for both')
    print('  one setting each, five values, chosen by the mean of 100 runs in every row, then 100 new runs (new seeds, new random starts)')
    for bname, rounds, score in (('6,000 exact profits', 300, exact), ('160 simulated runs of 200 days', 8, noisy)):
        for sname, tune, test in (('start (7, 7)', same, same), ('random starts', drawn, fresh)):
            for oname, run, grid in (('CEM, first spread', cem, (2.0, 4.0, 8.0, 16.0, 32.0)), ('ES, step size', es, (2.0, 5.0, 10.0, 20.0, 40.0))):
                tried = [ends(run, tune, 0, rounds, score, g) for g in grid]
                pick = grid[int(np.argmax([round(t[1].mean(), 6) for t in tried]))]
                q, f, text = ends(run, test, 1000, rounds, score, pick)
                table[f'{oname}, {bname}, {sname}'] = r([pick, *mse(f)], 4)
                print(f'    {bname}, {sname}, {oname}: tuning ' + '; '.join(t[2] for t in tried))
                print(f'      new runs with {text}, runs that end at 0 a day {(abs(f) < 1e-9).sum()}, mean of the others {f[abs(f) >= 1e-9].mean():.3f}, worst {f.min():.3f}, different profits at the end {len(set(f.round(6)))}')
                if rounds == 300 and tune is same and run is es:
                    centre = np.mean(q, 0)
    print(f'    programs that never order (order up to 0) earn {G[:, 0].min():.3f} to {G[:, 0].max():.3f} a day; order up to 1: {G[:, 1].min():.2f} to {G[:, 1].max():.2f}, up to 2: {G[:, 2].min():.2f} to {G[:, 2].max():.2f}')

    def smooth(th, sig=1.5):                                 # the smoothed objective, exactly
        def prob(m):
            edge = norm.cdf((np.arange(n - 1) + 0.5 - m) / sig)
            return np.diff(np.concatenate([[0.0], edge, [1.0]]))
        return prob(th[0]) @ G @ prob(th[1])
    top = minimize(lambda q: -smooth(q), centre, method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-12))
    print(f'    smoothed objective: mean end of ES {r(centre, 3)} has {smooth(centre):.4f}; its top {r(top.x, 3)} has {-top.fun:.4f} and rounds to {[int(q) for q in cell(top.x)]}, which earns {G[cell(top.x)]:.4f}')
    DATA['shop']['table'] = table


# ---------------------------------------------------------------- self-checks
def self_checks():
    section('self-check 2: the clip written the wrong way round')
    lr = torch.log(torch.tensor([1.5, 0.5, 1.5, 0.5], dtype=torch.float64)).requires_grad_()
    A = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)
    rho = lr.exp()
    (ex.policy_term_as_written(rho, A)).sum().backward()
    print(f'  slope of the term in the ratio, cases (1.5, +), (0.5, +), (1.5, -), (0.5, -): as written {r(lr.grad / rho.detach())}')
    n, T = 400, 256
    rng = np.random.default_rng(3)
    V = evaluate(COIN)[0]
    S, Ac, Rw, S2, Cut = batch(rng, n, T, np.full((n, 2), 0.5))
    adv = gae_batch(Rw, V[S], V[S2], Cut, 0.95)
    for name in ('correct', 'as written'):
        z = np.zeros(n)
        for m in range(200):
            x = sigmoid(z)[:, None]
            rho = np.where(S == 2, 1.0, np.where(Ac == STAY, x / 0.5, (1 - x) / 0.5))
            dead = ((adv > 0) & (rho > 1.2)) | ((adv < 0) & (rho < 0.8)) if name == 'correct' else rho > 1.2
            z = z + 2.0 * np.where(S == 2, 0.0, ~dead * rho * adv * (Ac - x)).mean(1)
        x = sigmoid(z)
        m, se = mse([J(q) - J(0.5) for q in x])
        print(f'  {name}: after 200 epochs on one batch mean x = {x.mean():.4f}, change of J {m:+.4f} (se {se:.4f}), runs below the start {np.mean([J(q) < J(0.5) for q in x]):.3f}')

    section('self-check 4: V-trace by hand, coin data, target stays with 0.2 in s1 and 0.6 in s2, rho_bar = 1')
    pi = policy(0.2, 0.6)
    q = ex.truncated_policy(pi, COIN, 1.0)
    print(f'  truncated policy: stay {Fr(2, 7)} = {q[0, STAY]:.4f}, {Fr(5, 9)} = {q[1, STAY]:.4f}; V = {r(evaluate(q)[0])}; V_pi = {r(evaluate(pi)[0])}; coin {r(evaluate(COIN)[0])}')
    assert np.isclose(q[0, STAY], 2 / 7) and np.isclose(q[1, STAY], 5 / 9)

    section('self-check 5: how far may you go')
    for gamma in (0.9, 0.99):
        V, A, p = evaluate(COIN, gamma)
        d1, d2 = A[0, STAY] - A[0, GO], A[1, STAY] - A[1, GO]
        a = (p[0] * d1 + p[1] * d2) / (1 - gamma)
        b = 2 * gamma * max(abs(d1), abs(d2)) * (p[0] + p[1]) / (1 - gamma) ** 2
        print(f'  gamma = {gamma}: gaps {d1:.4f}, {d2:.4f}; p {r(p)}; a = {a:.4f}, b = {b:.2f}; step {a / 2 / b:.6f}, guaranteed {a * a / 4 / b:.6f}; zero of the bound {a / b:.6f}')


if __name__ == '__main__':
    top = world()
    difference()
    bound(*top)
    trpo()
    ppo_exact()
    epochs()
    ppo_training()
    ppo_second_batch()
    ppo_listing()
    two_kls()
    importance()
    vtrace()
    actor()
    shop()
    self_checks()
    out = BOOK / 'assets' / 'ch03b-data.js'
    out.write_text('/* Written by checks/ch03b_checks.py. Do not edit by hand. */\nwindow.CH03B = ' + json.dumps(DATA, separators=(',', ':'), default=lambda x: x.item()) + ';\n')
    print('\nall assertions passed')
