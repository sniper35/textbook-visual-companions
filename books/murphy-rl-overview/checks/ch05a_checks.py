"""Every number on the "Games and Solution Concepts" page (Chapter 5, Sections 5.1 and 5.2) of the Murphy RL companion.

    .venv/bin/python books/murphy-rl-overview/checks/ch05a_checks.py > books/murphy-rl-overview/data/ch05a-checks-2026-12-22.txt

Writes assets/ch05a-data.js (window.CH05A) for the scenes and widgets. Seeded and deterministic; under a minute on a laptop.
"""
import itertools
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / 'code'))
import ch05a_examples as ex  # noqa: E402

DATA = {}
np.set_printoptions(precision=4, suppress=True)
P = lambda *v: np.array(v, float)
AB = lambda name: (ex.GAMES[name]['A'], ex.GAMES[name]['B'])


def section(title):
    print(f'\n== {title}')


def r(x, k=5):
    return np.round(np.asarray(x, float), k).tolist()


def mean_se(x):
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / len(x) ** 0.5


def worst(A, B, J, coarse):
    """Largest gain of any deviation from the joint distribution J (0 if none gains)."""
    return max(0.0, float((ex.obedience(A, B, coarse) @ J.ravel()).max()))


def payoff_corners(A, B, coarse):
    """Corners of the set of (coarse) correlated equilibria in the plane of the two returns, by linear programs in many directions."""
    pts = []
    for k in range(180):
        t = 2 * math.pi * k / 180 + 0.001
        p = ex.correlated(A, B, math.cos(t), math.sin(t), coarse)
        q = ((p * A).sum(), (p * B).sum())
        if not any(abs(q[0] - a) + abs(q[1] - b) < 1e-6 for a, b in pts):
            pts.append((float(q[0]), float(q[1])))
    return pts


# ---------------------------------------------------------------- 5.1.1
def matrix_games():
    section('5.1.1 matrix games: families by reward')
    for name in ('chicken', 'dilemma', 'sexes', 'rps'):
        A, B = AB(name)
        print(f'  {name}: zero-sum {bool(np.all(A + B == 0))}, common payoff {bool(np.all(A == B))}, cells {[(int(a), int(b)) for a, b in zip(A.ravel(), B.ravel())]}')
    A, B = AB('chicken')
    for p, q in ((0.5, 0.5), (1 / 3, 1 / 3)):
        u = ex.returns(A, B, P(p, 1 - p), P(q, 1 - q))
        print(f'  chicken, both stay with probability {p:.3f}: cells {np.outer(P(p, 1 - p), P(q, 1 - q)).round(4).tolist()}, returns {u[0]:.4f}, {u[1]:.4f}')

    section('5.1.1 counting 2 by 2 ordinal games (p. 122: 78 strict, p. 123: 726 with ties), up to swapping rows, columns and players')
    strict = list(itertools.permutations(range(4)))
    weak = [w for w in itertools.product(range(4), repeat=4) if set(w) == set(range(max(w) + 1))]
    row, col, tr = (2, 3, 0, 1), (1, 0, 3, 2), (0, 2, 1, 3)   # cells 0..3 = 11, 12, 21, 22

    def orbit(a, b):
        out = set()
        for f in itertools.product((0, 1), repeat=3):
            x, y = a, b
            for on, g in zip(f, (row, col)):
                if on:
                    x, y = tuple(x[i] for i in g), tuple(y[i] for i in g)
            if f[2]:
                x, y = tuple(y[i] for i in tr), tuple(x[i] for i in tr)
            out.add((x, y))
        return min(out)
    S, Wk = ({orbit(a, b) for a in L for b in L} for L in (strict, weak))
    best = lambda w: {i for i, v in enumerate(w) if v == max(w)}
    calm = sum(best(a) == best(b) for a, b in S)
    print(f'  strict rankings: {len(strict)}, games {len(S)}, no-conflict among them {calm}; rankings with ties: {len(weak)}, games {len(Wk)}')
    assert len(S) == 78 and len(Wk) == 726

    section('5.1.1 tit-for-tat in the repeated dilemma: best reply by dynamic programming on the state "what tit-for-tat does next"')
    A, _ = AB('dilemma')

    def best_reply(g):
        V = np.zeros(2)                                     # state 0: it cooperates next, 1: it defects next
        for _ in range(4000):
            Q = np.array([[A[a, s] + g * V[a] for a in (0, 1)] for s in (0, 1)])
            V = Q.max(1)
        return Q
    for g in (0.2, 0.3, 0.32, 0.34, 0.5, 0.9):
        Q = best_reply(g)
        print(f'  discount {g}: Q(cooperate) - Q(defect) while it cooperates = {Q[0, 0] - Q[0, 1]:+.4f}')
    g = brentq(lambda g: best_reply(g)[0, 0] - best_reply(g)[0, 1], 0.1, 0.9)
    print(f'  tit-for-tat against itself is an equilibrium from discount {g:.6f} on; always defect: -1/(1-g) = -3g/(1-g) at g = 1/3; one defection: gain 1, loss 4g, so g = 1/4')
    assert abs(g - 1 / 3) < 1e-6
    DATA['tft'] = r(g)


# ---------------------------------------------------------------- 5.1.2
def rounds():
    section('5.1.2 chicken twice: repeated (one state) and stochastic (a crash ends the game)')
    v, half = 14 / 3, {'S': 1 / 3, 'L': 2 / 3}
    for wreck in (False, True):
        T, sets = ex.two_rounds(wreck), None
        sets = ex.info_sets(T)
        p1 = 1 / (3 + v) if wreck else 1 / 3
        pi = {s: half for d in sets.values() for s in d}
        pi.update({'row': {'S': p1, 'L': 1 - p1}, 'col': {'S': p1, 'L': 1 - p1}})
        u = ex.expected(T, pi)
        print(f'  crash ends the game: {wreck}; sets per player {len(sets[0])}; first-round P(stay) = {p1:.4f} ({Fraction(p1).limit_denominator(100)}), returns {u.round(4)}, NashConv {ex.tree_nash_conv(T, pi):.1e}')
        assert abs(ex.tree_nash_conv(T, pi)) < 1e-12
        pi2 = {**pi, 'row': {'S': 0.0, 'L': 1.0}, 'col': {'S': 0.0, 'L': 1.0}, 'row SL': {'S': 0.0, 'L': 1.0}, 'col SL': {'S': 1.0, 'L': 0.0},
               'row LS': {'S': 1.0, 'L': 0.0}, 'col LS': {'S': 0.0, 'L': 1.0}}
        print(f'    leave first; whoever stayed alone must leave in round 2: returns {ex.expected(T, pi2).round(4)}, NashConv {ex.tree_nash_conv(T, pi2):.1e}')
        assert abs(ex.tree_nash_conv(T, pi2)) < 1e-12
    p = 1 / (3 + v)
    print(f'  stage game with a crash state: cells (S,S) 0; (S,L) {7 + v:.3f}, {2 + v:.3f}; (L,L) {6 + v:.3f}')
    print(f'  (5.3): chance that my staying ends the game = pi_other(S): {1 / 3:.4f} against the one-round mix, {p:.4f} against the new one')

    section('(5.12) as printed: the product starts at k = 1 while mu(s_0), o_0 and (5.13) count from 0. Sum over all histories of two rounds that start with s_0')
    states, tot, full = ('road', 'wreck'), 0.0, 0.0
    step = lambda s, a: 'wreck' if s == 'wreck' or a == ('S', 'S') else 'road'
    for a0 in ex.CHICKEN:
        for s1 in states:
            for a1 in ex.CHICKEN:
                for s2 in states:
                    k0, k1 = 0.25 * (step('road', a0) == s1), 0.25 * (step(s1, a1) == s2)
                    tot += k1
                    full += k0 * k1
    print(f'  uniform policies, start on the road: product from k = 1: {tot:.4f}; from k = 0: {full:.4f}')
    assert abs(full - 1) < 1e-12 and abs(tot - 8) < 1e-12


# ---------------------------------------------------------------- 5.1.3
def ice():
    section('5.1.3 the icy road: nature draws dry or icy, a crash on ice pays -6')
    for a, b, label in ((False, False, 'nobody sees the road'), (True, False, 'only the row driver sees it')):
        T = ex.icy_chicken(a, b)
        P1, P2, A, B = ex.to_normal_form(T)
        print(f'  {label}: matrix {A.shape}; rows {["".join(max(d, key=d.get) for d in p.values()) for p in P1]}')
        for X, Y in ex.all_nash(2 * A, 2 * B):              # doubled so that the entries are whole numbers
            u = ex.returns(A, B, P(*X), P(*Y))
            print(f'    equilibrium {[str(v) for v in X]} against {[str(v) for v in Y]}: returns {u[0]:.4f}, {u[1]:.4f}')
        if a:
            print(f'    matrix of the row driver {A.tolist()}, of the column driver {B.tolist()}')
    for w, c in (('dry', 0), ('icy', -6)):
        q = 1 / (3 - c)
        print(f'  {w}: gain of staying over leaving = 1 - {3 - c} q, zero at q = {q:.4f}')
    print('  belief of the column driver (dry, icy) = (0.5, 0.5); weights of its four nodes when the row driver stays with 2/3 on dry, 0 on ice:', [round(v, 4) for v in (0.5 * 2 / 3, 0.5 / 3, 0, 0.5)])


# ---------------------------------------------------------------- 5.1.4
def kuhn():
    section('5.1.4 Kuhn poker')
    T = ex.kuhn()
    sets = ex.info_sets(T)
    leaves = lambda t: 1 if t[0] == 'leaf' else sum(leaves(c) for c in (t[3].values() if t[0] == 'move' else [c for _, c in t[1]]))
    print(f'  information sets {list(sets[0])} and {list(sets[1])}; leaves {leaves(T)}; deterministic policies 2^6 = {2 ** 6} each')
    P1, P2, A, B = ex.to_normal_form(T)
    x, y, v = ex.solve_zero_sum(A)
    print(f'  linear program on the 64 by 64 matrix: value {v:.8f}, -1/18 = {-1 / 18:.8f}; one solution mixes {int((x > 1e-9).sum())} rows')
    for t in (0, 1 / 6, 1 / 3):
        pi = ex.kuhn_nash(t)
        print(f'  bluff with the jack {t:.4f}: value {ex.expected(T, pi)[0]:.6f}, NashConv {ex.tree_nash_conv(T, pi):.1e}')
    pi = {**ex.kuhn_nash(0.4), 'K': {'c': 0.0, 'b': 1.0}, 'Qcb': {'f': 1 - 11 / 15, 'c': 11 / 15}}
    print(f'  bluff 0.4 (outside the family, king always bets): NashConv {ex.tree_nash_conv(T, pi):.4f}')
    w = ex.uniform_policy(T)
    u = ex.expected(T, w)
    b1, b2 = (ex.best_response(T, i, w) for i in (0, 1))
    n = ex.tree_nash_conv(T, w)
    print(f'  uniform policies: returns {u.round(4)}; best response of player 1 earns {b1[1]:.4f} {b1[0]}; of player 2 {b2[1]:.4f} {b2[0]}')
    print(f'  NashConv {n:.6f} = {Fraction(n).limit_denominator(1000)}, exploitability {n / 2:.6f} = {Fraction(n / 2).limit_denominator(1000)}')
    brute = [max((ex.expected(T, {**w, **p})[i]) for p in ex.pure_policies(T, i)) for i in (0, 1)]
    assert np.allclose(brute, [b1[1], b2[1]])
    print(f'  the same by trying all 64 deterministic policies: {np.round(brute, 4)}')
    To = ex.kuhn(open_cards=True)
    wo = ex.uniform_policy(To)
    peek = [ex.best_response(To, i, wo)[1] for i in (0, 1)]
    print(f'  best response with a separate choice at every node (peeking at the other card): {np.round(peek, 4)}')

    section('5.2.1 one information set by hand: player 2 holds the queen and faces a bet')
    for name, pi in (('uniform', w), ('equilibrium with t = 1/3', ex.kuhn_nash(1 / 3))):
        wj, wk = pi['J']['b'] / 6, pi['K']['b'] / 6
        print(f'  against {name}: weights JQb {wj:.4f}, KQb {wk:.4f}; call {2 * wj - 2 * wk:+.4f}, fold {-(wj + wk):+.4f}; belief in the king {wk / (wj + wk):.4f}')
    pi = ex.kuhn_nash(1 / 3)
    joint = 0.5 * pi['K']['b']
    bet = 0.5 * (pi['K']['b'] + pi['J']['b'])
    print(f'  (5.8) to (5.10) treat hidden state and others\' actions as independent given my history: P(bet) P(K) = {bet * 0.5:.4f}; true P(bet, K) = {joint:.4f}')


# ---------------------------------------------------------------- 5.2.2, 5.2.3
def minimax():
    section('5.2.2 minimax: the duel, rows A, B, columns X, Y, Z')
    A, _ = AB('duel')
    x, y, v = ex.solve_zero_sum(A)
    print(f'  pure floors of the rows {A.min(1)}, pure ceilings of the columns {A.max(0)}: max min = {A.min(1).max():.0f}, min max = {A.max(0).min():.0f}')
    print(f'  linear program: x = {x.round(6)}, y = {y.round(6)}, v = {v:.6f}; x earns {(x @ A).round(4)} against X, Y, Z; A y = {(A @ y).round(4)}')
    for p in (0.2, 0.5, 0.8, 1.0):
        print(f'    p(A) = {p}: X {5 * p - 2:.2f}, Y {2 - 3 * p:.2f}, Z 1.00, floor {min(5 * p - 2, 2 - 3 * p, 1):.2f}')
    print(f'  Z costs player 2: {A[:, 2] @ x:.2f} against {v:.2f}')

    section('5.2.3 exploitability in rock, paper, scissors')
    A, B = AB('rps')
    rows = []
    U = np.full(3, 1 / 3)
    for name, x, y in (('rock, rock', P(1, 0, 0), P(1, 0, 0)), ('(1/2, 1/4, 1/4) twice', P(.5, .25, .25), P(.5, .25, .25)), ('uniform, rock', U, P(1, 0, 0)), ('uniform twice', U, U)):
        e, n, d = ex.exploitability(A, x, y), ex.nash_conv(A, B, x, y), ex.gains(A, B, x, y)
        mean = ((x @ A).min() - (A @ y).max()) / 2
        rows.append({'x': r(x), 'y': r(y), 'q1': r(A @ y), 'q2': r(x @ B), 'e': r(e), 'n': r(n), 'd': r(d)})
        print(f'  {name}: max J = {(A @ y).max():.4f}, min J = {(x @ A).min():.4f}, exploitability {e:.4f}, gains {np.round(d, 4)}, NashConv {n:.4f}; '
              f'mean return of the policies against best responses {mean:+.4f}')
        assert abs(n - 2 * e) < 1e-12 and abs(mean + e) < 1e-12
    DATA['expl'] = rows
    k = 24
    DATA['heat'] = [[i, j, r(ex.exploitability(A, *(P(i, j, k - i - j) / k,) * 2), 3)] for i in range(k + 1) for j in range(k + 1 - i)]


# ---------------------------------------------------------------- 5.2.4, 5.2.5
def nash():
    section('5.2.4 equilibria by enumeration of supports, exact')
    for name in ('chicken', 'sexes', 'dilemma'):
        A, B = AB(name)
        for X, Y in ex.all_nash(A, B):
            x, y = P(*X), P(*Y)
            print(f'  {name}: {[str(v) for v in X]} against {[str(v) for v in Y]}, action values {np.round(A @ y, 4)} and {np.round(x @ B, 4)}, returns {np.round(ex.returns(A, B, x, y), 4)}')
    A, B = AB('chicken')
    print(f'  chicken with exact 14/3: {Fraction(14, 3)} = {14 / 3:.4f}; both stay with 0.5: gains {np.round(ex.gains(A, B, P(.5, .5), P(.5, .5)), 4)}, NashConv {ex.nash_conv(A, B, P(.5, .5), P(.5, .5)):.4f}')
    A, B = AB('epsilon')
    for n, x, y in (('(A, C)', P(1, 0), P(1, 0)), ('(B, D)', P(0, 1), P(0, 1)), ('(A, D)', P(1, 0), P(0, 1)), ('(B, C)', P(0, 1), P(1, 0))):
        print(f'  (5.24) at {n}: gains {ex.gains(A, B, x, y)}, NashConv {ex.nash_conv(A, B, x, y):.0f}, returns {ex.returns(A, B, x, y)}')


# ---------------------------------------------------------------- 5.2.6
def quantal():
    section('5.2.6 quantal response in chicken: p = sigma((1 - 3 q) / alpha), q = sigma((1 - 3 p) / alpha)')
    from scipy.special import expit, logit
    sym = lambda a: brentq(lambda p: expit((1 - 3 * p) / a) - p, 1e-12, 1 - 1e-12, xtol=1e-14)
    g = lambda p: (1 - 3 * p) - 3 * p * (1 - p) * logit(p)
    pc = brentq(g, 0.01, 0.49)
    ac = 3 * pc * (1 - pc)
    print(f'  the symmetric solution splits at alpha = {ac:.4f}, p = {pc:.4f}')

    def roots(a):
        """All solutions, as crossings of q -> f(f(q)) with the diagonal in logit space."""
        z = np.linspace(-200, 40, 400001)
        f = lambda p: expit((1 - 3 * p) / a)
        h = lambda z: logit(np.clip(f(f(expit(z))), 1e-300, 1 - 1e-16)) - z
        v = h(z)
        i = np.flatnonzero(np.sign(v[:-1]) != np.sign(v[1:]))
        q = [float(expit(brentq(h, z[k], z[k + 1]))) for k in i]
        return [(float(f(t)), t) for t in q]
    for a in (3, 1, 0.8, 0.7, 0.5, 0.3, 0.1):
        rs = roots(a)
        print(f'  alpha {a}: {len(rs)} solutions, (p, q) = {[(round(s, 4), round(t, 4)) for s, t in rs]}')
        assert len(rs) == (3 if a < ac else 1)
    al = np.r_[np.linspace(0.02, 0.72, 71), ac]
    low = [min(roots(a)[0][1], roots(a)[-1][1]) for a in al[:-1]] + [pc]
    high = [float(expit((1 - 3 * t) / a)) for a, t in zip(al, low)]
    al2 = np.linspace(0.02, 1.2, 119)
    DATA['qre'] = {'ac': r(ac), 'pc': r(pc), 'low': r(np.c_[al, low]), 'high': r(np.c_[al, high]), 'sym': r([[a, sym(a)] for a in al2]),
                   'at': {str(a): r(roots(a)) for a in (1, 0.5)}}
    A, B = AB('chicken')
    for a in (1, 0.5):
        for p, q in roots(a):
            print(f'    alpha {a}: at ({p:.4f}, {q:.4f}) NashConv {ex.nash_conv(A, B, P(p, 1 - p), P(q, 1 - q)):.4f}, bound 2 alpha log 2 = {2 * a * math.log(2):.4f}')

    section('5.2.6 quantal response in rock, paper, scissors where rock\'s win pays 2: one solution per alpha')
    A, B = AB('rps2')
    al = np.geomspace(10, 0.01, 121)
    path = ex.qre(A, B, al)
    e = [ex.exploitability(A, x, y) for x, y in path]
    for k in (0, 20, 40, 60, 80, 100, 120):
        print(f'  alpha {al[k]:.4f}: x = {path[k][0].round(4)}, exploitability {e[k]:.4f}, bound alpha log 3 = {al[k] * math.log(3):.4f}')
    assert all(v <= a * math.log(3) for a, v in zip(al, e))
    rng = np.random.default_rng(0)
    far = 0.0
    from scipy.optimize import fsolve
    hits = 0
    for _ in range(200):
        z0 = np.r_[rng.dirichlet(np.ones(3)), rng.dirichlet(np.ones(3))]
        F = lambda z: np.r_[z[:3] - ex.soft_response(A @ z[3:], 0.3), z[3:] - ex.soft_response(z[:3] @ B, 0.3)]
        z = fsolve(F, z0, xtol=1e-11)
        if np.abs(F(z)).max() < 1e-9:
            hits += 1
            far = max(far, np.abs(z[:3] - ex.qre(A, B, [10, 3, 1, 0.3])[-1][0]).max())
    print(f'  200 random starts at alpha = 0.3: {hits} searches converged, all to the same point within {far:.1e}')
    DATA['qre0'] = {'al': r(al), 'x': r([p[0] for p in path]), 'e': r(e)}
    section('5.2.6 the same formula from private noise: Gumbel noise of scale alpha on each payoff, everybody takes the best')
    q = np.array([14 / 3, 5.0])
    G = np.random.default_rng(1).gumbel(size=(1_000_000, 2)) * 0.5
    share = float(((q + G).argmax(1) == 1).mean())
    print(f'  values 14/3 and 5, alpha 0.5: softmax {ex.soft_response(q, 0.5)[1]:.4f}, share of a million noisy maximisers {share:.4f}')
    assert abs(share - ex.soft_response(q, 0.5)[1]) < 0.003


# ---------------------------------------------------------------- 5.2.7
def correlated():
    section('5.2.7 correlated equilibria of chicken')
    A, B = AB('chicken')
    book = np.array([[0, 1], [1, 1]]) / 3
    low = np.array([[.2, .4], [.4, 0]])
    for name, J in (('the referee of p. 130', book), ('best', ex.correlated(A, B)), ('worst for both together', ex.correlated(A, B, -1, -1)), ('always leave, leave', np.array([[0, 0], [0, 1.]])),
                    ('coin over the two pure equilibria', np.array([[0, .5], [.5, 0]])), ('mixed equilibrium', np.outer(P(1, 2), P(1, 2)) / 9)):
        w = worst(A, B, J, False)
        told = [J[1] @ A[a] / J[1].sum() if J[1].sum() else float('nan') for a in (1, 0)]
        print(f'  {name}: {J.round(4).tolist()}, returns {(J * A).sum():.4f}, {(J * B).sum():.4f}; largest gain from disobeying {w:.4f}; row driver told L: obey {told[0]:.4f}, stay {told[1]:.4f}')
    assert worst(A, B, low, False) < 1e-12 and np.allclose(ex.correlated(A, B, -1, -1), low, atol=1e-8)
    for X, Y in ex.all_nash(A, B):
        assert worst(A, B, np.outer(P(*X), P(*Y)), False) < 1e-12
    print('  all three Nash equilibria satisfy the constraints')
    c = payoff_corners(A, B, False)
    print(f'  corners of the set of returns: {np.round(c, 4).tolist()}; exact: (7,2), (21/4,21/4), (2,7), (18/5,18/5)')
    DATA['ceChicken'] = r(c)

    section('5.2.7 and 5.2.11 coarse correlated equilibria')
    A2, B2 = AB('rps')
    D = np.eye(3) / 3
    print(f'  rock, paper, scissors with a referee who always sends the same action to both: gain with a reply fixed in advance {worst(A2, B2, D, True):.4f}, after seeing the recommendation {worst(A2, B2, D, False):.4f} (times 3 = {3 * worst(A2, B2, D, False):.4f} given that recommendation)')
    rng = np.random.default_rng(0)
    same = 0
    for _ in range(300):
        M = rng.integers(-9, 10, (2, 2, 2)).astype(float)
        J = rng.dirichlet(np.ones(4)).reshape(2, 2)
        a, b = ((ex.obedience(M[0], M[1], c) @ J.ravel()) for c in (False, True))
        assert np.allclose(np.sort(a), np.sort(b))
        same += 1
    print(f'  with two actions each the two sets of constraints are the same numbers: {same} of 300 random 2 by 2 games')
    A, B = AB('cycle')
    ce, cce = payoff_corners(A, B, False), payoff_corners(A, B, True)
    print(f'  the cycle game (win 1, else 0): corners of the returns, correlated {np.round(ce, 4).tolist()}, coarse {np.round(cce, 4).tolist()}')
    J = ex.correlated(A, B, 1, 0, True)
    print(f'    the coarse equilibrium that is best for player 1: {J.round(4).tolist()}, gain after a recommendation {worst(A, B, J, False):.4f}')
    DATA['cycle'] = {'ce': r(ce), 'cce': r(cce)}


# ---------------------------------------------------------------- 5.2.9, 5.2.10
def pareto():
    section('5.2.9 and 5.2.10 Pareto, welfare and fairness')
    A, B = AB('chicken')
    n = 24
    pts = [ex.returns(A, B, P(i, n - i) / n, P(j, n - j) / n) for i in range(n + 1) for j in range(n + 1)]
    DATA['cloud'] = r(pts, 4)
    U = np.array([ex.returns(A, B, P(i, 200 - i) / 200, P(j, 200 - j) / 200) for i in range(201) for j in range(201)])
    W, F = U.sum(1), U.prod(1)
    print(f'  chicken, independent policies on a 201 by 201 grid: largest W {W.max():.4f} at {U[W.argmax()]}, largest F {F.max():.4f} at {U[F.argmax()]}')
    for name, u in (('mixed equilibrium', (14 / 3, 14 / 3)), ('(S, L)', (7, 2)), ('(L, L)', (6, 6)), ('best correlated', (5.25, 5.25))):
        dom = bool(((U >= np.array(u) - 1e-12).all(1) & (U > np.array(u) + 1e-9).any(1)).any())
        print(f'    {name}: W = {sum(u):.4f}, F = {u[0] * u[1]:.4f}, dominated {dom}')
    n = 40
    J = np.array([(a, b, c, n - a - b - c) for a in range(n + 1) for b in range(n + 1 - a) for c in range(n + 1 - a - b)]) / n
    for g in ('sexes', 'dilemma'):
        A, B = AB(g)
        U = np.c_[J @ A.ravel(), J @ B.ravel()]
        k = U.prod(1).argmax()
        print(f'  {g}, all joint distributions in steps of 1/{n}: largest product {U[k].prod():.4f} at {J[k]}, returns {U[k]}; largest sum {U.sum(1).max():.4f}; product of returns in the four cells {(A * B).ravel() + 0.0}')
    A, B = AB('sexes')
    G = np.array([ex.returns(A, B, P(i, 200 - i) / 200, P(j, 200 - j) / 200) for i in range(201) for j in range(201)])
    print(f'  sexes, independent policies: largest product {G.prod(1).max():.4f}')
    A, B = AB('dilemma')
    print(f'  dilemma measured as years saved from a five-year sentence (add 5): products {((A + 5) * (B + 5)).ravel()}')


# ---------------------------------------------------------------- 5.2.11
def regret():
    section('5.2.11 regret matching in rock, paper, scissors where rock\'s win pays 2, expected rewards')
    A, B = AB('rps2')
    xs, ys = ex.regret_matching(A, B, 10000, [1, 0, 0], [0, 0, 0])
    cum = lambda z: np.cumsum(z, 0) / np.arange(1, len(z) + 1)[:, None]
    ax, ay = cum(xs), cum(ys)
    marks = np.unique(np.geomspace(1, 10000, 60).astype(int))
    avg = [ex.nash_conv(A, B, ax[t - 1], ay[t - 1]) for t in marks]
    last = [ex.nash_conv(A, B, xs[t - 1], ys[t - 1]) for t in marks]
    R = [np.array([(ys[:t] @ A.T).sum(0).max() - np.einsum('ti,ij,tj->', xs[:t], A, ys[:t]), (xs[:t] @ B).sum(0).max() - np.einsum('ti,ij,tj->', xs[:t], B, ys[:t])]) for t in marks]
    gap = max(abs(n - v.sum() / t) for n, v, t in zip(avg, R, marks))
    print(f'  NashConv of the average policies = sum of the average regrets, at {len(marks)} times, largest difference {gap:.1e}')
    assert gap < 1e-9
    for t in (1, 10, 100, 1000, 10000):
        print(f'  round {t}: average x {ax[t - 1].round(4)}, NashConv {ex.nash_conv(A, B, ax[t - 1], ay[t - 1]):.4f}; last x {xs[t - 1].round(4)}, NashConv {ex.nash_conv(A, B, xs[t - 1], ys[t - 1]):.4f}')
    l2 = np.array([ex.nash_conv(A, B, x, y) for x, y in zip(xs[1000:], ys[1000:])])
    print(f'  policies of rounds 1,001 to 10,000: NashConv min {l2.min():.4f}, median {np.median(l2):.4f}, max {l2.max():.4f}')
    for name, z in (('player 1', xs[1000:]), ('player 2', ys[1000:])):
        k = (z > 1e-12).sum(1)
        print(f'  same rounds, {name}: at a corner {(k == 1).mean():.3f}, on an edge {(k == 2).mean():.3f}, inside {(k == 3).mean():.3f}; largest change in one round (L1) {np.abs(np.diff(z, axis=0)).sum(1).max():.3f}')
        assert abs((k == 1).mean() - 0.5) < 0.02
    print(f'  first rounds: x {xs[:5].round(4).tolist()}, y {ys[:5].round(4).tolist()}')
    R1 = np.array([1., 0, 0])
    for t in range(3):
        q = A @ ys[t]
        R1 = R1 + q - xs[t] @ q
        print(f'    after round {t + 1}: action values {q.round(4)}, earned {xs[t] @ q:.4f}, regrets {R1.round(4)}')
    DATA['rm'] = {'x': r(xs[:300], 4), 'ax': r(ax[marks - 1], 4), 'marks': marks.tolist(), 'avg': r(avg), 'last': r(last)}

    section('5.2.11 exponential weights with a constant rate of 0.1, started near the equilibrium')
    e = P(1, 2, 1) / 4
    hx, hy = ex.hedge(A, B, 5000, P(.35, .40, .25), e, lambda t: 0.1)
    kl = np.array([(e * np.log(e / a)).sum() + (e * np.log(e / b)).sum() for a, b in zip(hx, hy)])
    hax, hay = cum(hx), cum(hy)
    print(f'  KL divergence from the equilibrium to the policies rises in every round: {bool((np.diff(kl) > 0).all())}; at rounds 1, 100, 1000: {kl[[0, 99, 999]].round(4)}')
    for t in (1, 100, 1000, 5000):
        print(f'  round {t}: average NashConv {ex.nash_conv(A, B, hax[t - 1], hay[t - 1]):.4f}, last {ex.nash_conv(A, B, hx[t - 1], hy[t - 1]):.4f}')
    hm = np.unique(np.geomspace(1, 5000, 60).astype(int))
    DATA['hedge'] = {'x': r(hx[:1000:2], 4), 'marks': hm.tolist(), 'avg': r([ex.nash_conv(A, B, hax[t - 1], hay[t - 1]) for t in hm]), 'last': r([ex.nash_conv(A, B, hx[t - 1], hy[t - 1]) for t in hm])}

    section('5.2.11 regret matching with sampled actions, 40 seeds a batch')
    T = 10000
    smp = {}
    for batch in (0, 1):
        rng = np.random.default_rng([5, batch])
        n = 40
        R1, R2 = np.zeros((n, 3)), np.zeros((n, 3))
        S1, S2 = np.zeros((n, 3)), np.zeros((n, 3))
        rows, idx = {}, np.arange(n)

        def pol(R):
            q = np.maximum(R, 0)
            s = q.sum(1, keepdims=True)
            return np.where(s > 0, q / np.where(s > 0, s, 1), 1 / 3)
        for t in range(1, T + 1):
            x, y = pol(R1), pol(R2)
            S1 += x
            S2 += y
            u = rng.random((2, n, 1))
            i, j = np.minimum((x.cumsum(1) < u[0]).sum(1), 2), np.minimum((y.cumsum(1) < u[1]).sum(1), 2)
            R1 += A[:, j].T - A[i, j][:, None]
            R2 += B[i, :] - B[i, j][:, None]
            if t in (100, 1000, 10000):
                nc = lambda X, Y: np.array([ex.nash_conv(A, B, a, b) for a, b in zip(X, Y)])
                rows[t] = (mean_se(nc(S1 / t, S2 / t)), mean_se(nc(x, y)))
        for t, (a, l) in rows.items():
            print(f'  batch {batch + 1}, round {t}: average policies {a[0]:.4f} (se {a[1]:.4f}), current policies {l[0]:.4f} (se {l[1]:.4f})')
        smp[batch] = {str(t): r([*a, *l], 4) for t, (a, l) in rows.items()}
    DATA['sampled'] = smp

    section('5.2.11 regret matching in the cycle game: the joint play against both kinds of constraint')
    A, B = AB('cycle')
    xs, ys = ex.regret_matching(A, B, 20000, [1, 0, 0], [0, 0, 0])
    J = np.cumsum(np.einsum('ti,tj->tij', xs, ys), 0) / np.arange(1, 20001)[:, None, None]
    path = []
    for t in np.unique(np.geomspace(1, 20000, 80).astype(int)):
        path.append([int(t), (J[t - 1] * A).sum(), (J[t - 1] * B).sum(), worst(A, B, J[t - 1], True), worst(A, B, J[t - 1], False)])
    for t in (10, 100, 1000, 10000, 20000):
        j = J[t - 1]
        prod = ex.nash_conv(A, B, j.sum(1), j.sum(0))
        print(f'  round {t}: returns {(j * A).sum():.4f}, {(j * B).sum():.4f}; gain with a fixed reply {worst(A, B, j, True):.4f}, after a recommendation {worst(A, B, j, False):.4f}; NashConv of the two averages played independently {prod:.4f}; draws {np.trace(j):.4f}')
    DATA['cyclePath'] = r(path, 4)
    A, B = AB('chicken')
    for s in ([1, 0], [0.3, 1], [0, 0]):
        xs, ys = ex.regret_matching(A, B, 10000, s, [0, 0])
        print(f'  chicken, starting regrets {s}: average policies {xs.mean(0).round(4)}, {ys.mean(0).round(4)}, last {xs[-1].round(4)}, {ys[-1].round(4)}')


# ---------------------------------------------------------------- 5.2.12
def shapley():
    section('5.2.12 Shapley values of a team of three')
    v = ex.TEAM
    for o in itertools.permutations('ABC'):
        t, m = frozenset(), {}
        for i in o:
            m[i] = v[t | {i}] - v[t]
            t |= {i}
        print(f'  order {"".join(o)}: {({i: m[i] for i in "ABC"})}')
    phi = ex.shapley_orders(v, 'ABC')
    loo = {i: v[frozenset('ABC')] - v[frozenset('ABC') - {i}] for i in 'ABC'}
    print(f'  average {({k: round(x, 6) for k, x in phi.items()})}, sum {sum(phi.values()):.6f}; by (5.38) {({k: round(x, 6) for k, x in ex.shapley_weights(v, "ABC").items()})}; leave one out {loo}, sum {sum(loo.values())}')
    print('  weights of (5.38) for |N| = 3, |S| = 0, 1, 2:', [str(Fraction(math.factorial(k) * math.factorial(2 - k), 6)) for k in range(3)])


# ---------------------------------------------------------------- 5.2.13
def stackelberg():
    section('5.2.13 Stackelberg')
    A, B = AB('commit')
    print(f'  our game: Nash {[([str(v) for v in X], [str(v) for v in Y]) for X, Y in ex.all_nash(A, B)]}, pure commitment {ex.commit(A, B, False)}, mixed {ex.commit(A, B)}')
    for d in (0, 0.25, 0.49, 0.5, 0.51, 0.75, 1):
        x = P(1 - d, d)
        q = x @ B
        j = int(np.argmax(np.round(q, 9) + 1e-6 * (x @ A)))
        print(f'    leader plays D with {d}: follower values {q.round(3)}, reply {"LR"[j]}, leader earns {x @ A[:, j]:.3f}, follower {q[j]:.3f}')
    for name in ('rps', 'chicken'):
        a, b = AB(name)
        s, m = ex.commit(a, b, False), ex.commit(a, b)
        print(f'  {name}: pure commitment earns {s[2]:.4f}, mixed commitment {m[2]:.4f} with {m[0].round(4)}')
    rng = np.random.default_rng(0)
    worse = less = tested = 0
    for _ in range(300):
        M = rng.integers(-9, 10, (2, 3, 3)).astype(float)
        eq = ex.all_nash(M[0], M[1])
        if not eq:
            continue
        tested += 1
        best = max(ex.returns(M[0], M[1], P(*X), P(*Y))[0] for X, Y in eq)
        assert ex.commit(M[0], M[1])[2] >= best - 1e-7
        worse += ex.commit(M[0], M[1], False)[2] < best - 1e-7
        less += ex.commit(M[0], M[1], False)[2] < min(ex.returns(M[0], M[1], P(*X), P(*Y))[0] for X, Y in eq) - 1e-7
    print(f'  {tested} random 3 by 3 games (whole rewards from -9 to 9, uniform): mixed commitment is never below the leader\'s best equilibrium; pure commitment is below its best equilibrium in {worse} and below its worst in {less}')
    T = ex.chicken_tree(follower_sees=True)
    threat = {'row': {'S': 0.0, 'L': 1.0}, 'col after S': {'S': 1.0, 'L': 0.0}, 'col after L': {'S': 1.0, 'L': 0.0}}
    lead = {'row': {'S': 1.0, 'L': 0.0}, 'col after S': {'S': 0.0, 'L': 1.0}, 'col after L': {'S': 1.0, 'L': 0.0}}
    for n, pi in (('threat: always stay', threat), ('backward induction', lead)):
        print(f'  chicken in turns, {n}: returns {ex.expected(T, pi)}, NashConv {ex.tree_nash_conv(T, pi):.1e}')
        assert abs(ex.tree_nash_conv(T, pi)) < 1e-12


def table():
    section('5.2 in one table: one example that satisfies each concept and one that does not')
    A, B = AB('rps')
    R, Pa, U, H = P(1, 0, 0), P(0, 1, 0), np.full(3, 1 / 3), P(.5, .25, .25)
    print(f'  best response to rock: paper gains {ex.gains(A, B, Pa, R)[0]:.0f}, rock gains {ex.gains(A, B, R, R)[0]:.0f}')
    print(f'  minimax: uniform is sure of {(U @ A).min():.2f}, (1/2, 1/4, 1/4) of {(H @ A).min():.2f}')
    A, B = AB('chicken')
    print(f'  Nash: (stay, leave) NashConv {ex.nash_conv(A, B, P(1, 0), P(0, 1)):.2f}; two coins {ex.nash_conv(A, B, P(.5, .5), P(.5, .5)):.2f}')
    a, b = AB('epsilon')
    print(f'  epsilon: (B, D) largest gain {max(ex.gains(a, b, P(0, 1), P(0, 1))):.1f}, so it holds for epsilon = 1 and fails for 0.5')
    for p in (0.4288, 1 / 3):
        print(f'  quantal response at alpha = 1: p = q = {p:.4f} is answered by {ex.soft_response(A @ P(p, 1 - p), 1.0)[0]:.4f}')
    book, leave = np.array([[0, 1], [1, 1]]) / 3, np.array([[0, 0], [0, 1.0]])
    print(f'  correlated: referee of p. 130 gain {worst(A, B, book, False):.2f}, always (L, L) gain {worst(A, B, leave, False):.2f}')
    a, b = AB('rps')
    print(f'  coarse: copying referee gain {worst(a, b, np.eye(3) / 3, True):.2f}, always (L, L) in chicken gain {worst(A, B, leave, True):.2f}')
    rA, rB = AB('rps2')
    print(f'  uniform play in the game of Scene 13 (rock wins 2): NashConv {ex.nash_conv(rA, rB, U, U):.4f}')
    print(f'  no regret: always rock against always paper loses 1 a round; scissors would have won 1; average regret {a[2, 1] - a[0, 1]:.0f}')
    a, b = AB('commit')
    print(f'  Stackelberg, pure: leader {ex.commit(a, b, False)[2]:.0f} at (D, R), {a[0, 0]:.0f} at (U, L)')


def self_checks():
    section('self-check 1: chicken in which staying alone pays the row driver 10 (the column driver still gets 7)')
    A, B = AB('chicken')
    A = A.copy()
    A[0, 1] = 10
    for X, Y in ex.all_nash(A, B):
        print(f'  {[str(v) for v in X]} against {[str(v) for v in Y]}: returns {np.round(ex.returns(A, B, P(*X), P(*Y)), 4)}, action values {np.round(A @ P(*Y), 4)}, {np.round(P(*X) @ B, 4)}')
    x, y = ex.qre(A, B, np.geomspace(20, 1, 40))[-1]
    x0, y0 = ex.qre(*AB('chicken'), np.geomspace(20, 1, 40))[-1]
    print(f'  quantal response at alpha = 1, followed down from uniform play: P(stay) {x[0]:.4f}, {y[0]:.4f}; in the original game {x0[0]:.4f}, {y0[0]:.4f}')

    section('self-check 2: Kuhn poker, player 1 always bets')
    T = ex.kuhn()
    bet = {**ex.uniform_policy(T), **{s: {'c': 0.0, 'b': 1.0} for s in 'JQK'}}
    c, v = ex.best_response(T, 1, bet)
    print(f'  best response {c}, value {v:.4f}; with the bug {ex.best_value_as_written(T, 1, bet):.4f}')
    w = ex.uniform_policy(T)
    print(f'  against uniform play: {ex.best_response(T, 1, w)[1]:.4f}, with the bug {ex.best_value_as_written(T, 1, w):.4f}; exploitability of uniform play would come out as {(ex.best_value_as_written(T, 0, w) + ex.best_value_as_written(T, 1, w)) / 2:.4f}')
    pi = ex.kuhn_nash(0)
    print(f'  an equilibrium would get exploitability {(ex.best_value_as_written(T, 0, pi) + ex.best_value_as_written(T, 1, pi)) / 2:.4f} from the function with the bug')

    pure = {s: {a: float(a == b) for a in acts} for d in ex.info_sets(T).values() for s, acts in d.items()
            for b in [dict(J='b', Jcb='f', Q='c', Qcb='c', K='b', Kcb='f', Jc='b', Jb='f', Qc='c', Qb='c', Kc='c', Kb='f')[s]]}
    bug, true = sum(ex.best_value_as_written(T, i, pure) for i in (0, 1)) / 2, sum(ex.best_response(T, i, pure)[1] for i in (0, 1)) / 2
    print(f'  the error is not largest at the equilibrium: a deterministic pair with {bug:.4f} reported, {true:.4f} true, error {bug - true:.4f}')
    assert abs(bug - 5 / 6) < 1e-9 and abs(true - 1 / 2) < 1e-9 and bug - true > 5 / 18

    section('self-check 3: referee in chicken, u = P(S, L) = P(L, S), v = P(L, L)')
    A, B = AB('chicken')
    for v in (0.4, 0.5, 0.6):
        J = np.array([[0, (1 - v) / 2], [(1 - v) / 2, v]])
        print(f'  v = {v}: returns {(J * A).sum():.3f}, gain from disobeying {worst(A, B, J, False):.4f}')
    print(f'  public recommendations: only equilibria can be recommended; best sum {max(7 + 2, 28 / 3):.4f}, private {10.5}')

    section('self-check 5: commitment in our game with a follower who breaks ties against the leader')
    A, B = AB('commit')
    for d in (0.5, 0.501, 0.51):
        print(f'  D with {d}: leader earns {P(1 - d, d) @ A[:, 1]:.3f} if the reply is R')
    A = np.array([[2, 4], [1, 3.]])
    print(f'  the follower cannot see the mix: U beats D against L by {A[0, 0] - A[1, 0]:.0f} and against R by {A[0, 1] - A[1, 1]:.0f}')


if __name__ == '__main__':
    matrix_games()
    rounds()
    ice()
    kuhn()
    minimax()
    nash()
    quantal()
    correlated()
    pareto()
    regret()
    shapley()
    stackelberg()
    table()
    self_checks()
    out = BOOK / 'assets' / 'ch05a-data.js'
    out.write_text('/* Written by checks/ch05a_checks.py. Do not edit by hand. */\nwindow.CH05A = ' + json.dumps(DATA, separators=(',', ':')) + ';\n')
    print('\nall assertions passed')
