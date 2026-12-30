"""Every number on the "Value Functions, Planning and TD Learning" page (Chapter 2, first half) of the Murphy RL companion.

    .venv/bin/python books/murphy-rl-overview/checks/ch02a_checks.py > books/murphy-rl-overview/data/ch02a-checks-2026-12-22.txt

Writes assets/ch02a-data.js (window.CH02A) for the scenes and widgets. Seeded and deterministic; about a minute on a laptop.
"""
import json
import sys
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / 'code'))
import ch02a_examples as ex  # noqa: E402

DATA = {}
GAMMA = 0.9
WALK = ex.WALK                                               # s2, s3, s2, s3, bottom exit (states 1, 2, 1, 2, 4)


def section(title):
    print(f'\n== {title}')


def r(x, k=6):
    return np.round(np.asarray(x, float), k).tolist()


def random_policy_value(n, gamma, slip=0.0):
    P, R = ex.column(n, slip)
    T, rew = P.mean(axis=1)[:n, :n], R.mean(axis=1)[:n]
    return np.linalg.solve(np.eye(n) - gamma * T, rew)


# ---------------------------------------------------------------- Section 2.1
def values():
    section('2.1.1 the column of Figure 2.1 under the fair random policy, gamma = 0.9')
    # by hand: v1 = g/2 v2, v3 = 1/2 + g/2 v2, v2 = g/2 (v1 + v3)
    h = Fr(9, 20)
    v2 = h * Fr(1, 2) / (1 - 2 * h * h)
    exact = [h * v2, v2, Fr(1, 2) + h * v2]
    print('  V_pi =', [str(v) for v in exact], '=', [round(float(v), 4) for v in exact])
    assert exact == [Fr(81, 476), Fr(45, 119), Fr(319, 476)]
    v = random_policy_value(3, GAMMA)
    assert np.allclose(v, [float(x) for x in exact], atol=1e-14)
    P, R = ex.column()
    q = ex.backup(P, R, GAMMA, np.r_[v, 0, 0])[:3]
    adv = q - v[:, None]
    for s in range(3):
        print(f'  s{s + 1}: Q(up) = {q[s, 0]:.4f}, Q(down) = {q[s, 1]:.4f}, Adv = {adv[s, 0]:+.4f}, {adv[s, 1]:+.4f}, mean Adv = {adv[s].mean():+.1e}')
    assert np.allclose(q.mean(axis=1), v) and np.isclose(adv[1, 1], 0.225)
    G = ex.lambda_returns([0, 0, 0, 1], np.zeros(4), [0, 0, 0, 1], GAMMA, 1.0)
    print('  the walk s2 s3 s2 s3 exit: returns', G.round(4))

    rng = np.random.default_rng(0)
    n = 10_000
    ret, firsts = np.zeros(n), np.zeros(n, int)
    for i in range(n):
        s, k, first = 1, 0, None
        while 0 <= s <= 2:
            a = int(rng.integers(2))
            first = a if first is None else first
            s += 2 * a - 1
            k += 1
        ret[i], firsts[i] = GAMMA ** (k - 1) * (s == 3), first
    se = ret.std(ddof=1) / np.sqrt(n)
    print(f'  {n:,} random walks from s2: mean return {ret.mean():.4f} (se {se:.4f}); reached the star in {np.mean(ret > 0):.3f}')
    split = []
    for a in (0, 1):
        x = ret[firsts == a]
        split += [x.mean(), x.std(ddof=1) / np.sqrt(len(x))]
        print(f'    first move {"down" if a else "up"}: {len(x):,} walks, mean {x.mean():.4f} (se {split[-1]:.4f})')
    assert abs(ret.mean() - v[1]) < 4 * se
    DATA['values'] = dict(v=r(v), q=r(q), adv=r(adv), mc=r([ret.mean(), se]), split=r(split), n=n, walk=r(G))


def bellman():
    section('2.1.2 one backup at s2 when a move slips the other way with probability 0.2')
    P, R = ex.column(3, 0.2)
    v = random_policy_value(3, GAMMA, 0.2)
    assert np.allclose(v, random_policy_value(3, GAMMA))     # the slip is symmetric, so a fair random walk is unchanged
    q = ex.backup(P, R, GAMMA, np.r_[v, 0, 0])[:3]
    print(f'  V_pi unchanged: {v.round(4)}; Q(s2, up) = {q[1, 0]:.4f}, Q(s2, down) = {q[1, 1]:.4f}')
    print(f'  mean over the policy {q[1].mean():.4f} (error {q[1].mean() - v[1]:+.1e}); max {q[1].max():.4f} (Bellman error in (2.4) {q[1].max() - v[1]:+.4f})')
    pol, opt = [np.zeros(5)], [np.zeros(5)]
    for _ in range(60):
        pol.append(ex.backup(P, R, GAMMA, pol[-1]).mean(axis=1))
        opt.append(ex.backup(P, R, GAMMA, opt[-1]).max(axis=1))
    vs = ex.value_iteration(P, R, GAMMA, 1e-12)[0]
    print(f'  iterating the averaging backup: V(s2) -> {pol[-1][1]:.4f}; iterating the max backup: V(s2) -> {opt[-1][1]:.4f}; V* = {vs[:3].round(5)}')
    assert abs(pol[-1][1] - v[1]) < 1e-6 and abs(opt[-1][1] - vs[1]) < 1e-6 and vs[1] - v[1] > 0.3
    # "reduces the Bellman error" holds for the largest error in the averaging equation, not for each state (start at V = 0) ...
    P, R = ex.column()                                       # the survey's column, no slip
    zero = [np.zeros(5), ex.backup(P, R, GAMMA, np.zeros(5)).mean(axis=1)]
    e0 = np.abs(ex.backup(P, R, GAMMA, zero[0]).mean(axis=1) - zero[0])[:3]
    e1 = np.abs(ex.backup(P, R, GAMMA, zero[1]).mean(axis=1) - zero[1])[:3]
    print(f'  error of V = 0 in the averaging equation, by state {e0.round(4)}; after one averaging backup {e1.round(4)}')
    assert e1.max() <= GAMMA * e0.max() + 1e-15 and e1[1] > e0[1]
    # ... and fails for the error the survey defines, with the maximum of (2.4): start at V*
    star = ex.value_iteration(P, R, GAMMA, 1e-12)[0]
    after = ex.backup(P, R, GAMMA, star).mean(axis=1)
    m0, m1 = (np.abs(ex.backup(P, R, GAMMA, u).max(axis=1) - u)[:3] for u in (star, after))
    print(f'  error in (2.4), with the maximum: at V* {m0.round(4)}; after one averaging backup, V = {after[:3].round(4)}, {m1.round(4)}')
    assert m0.max() < 1e-12 and np.allclose(m1, [0.32805, 0, 0.095])
    DATA['bellman'] = dict(v=r(v), q=r(q[1]), vs=r(vs[:3]), pol=r([x[1] for x in pol[:21]]), opt=r([x[1] for x in opt[:21]]))


def discount():
    section('2.1.3 Figure 2.1: Q* for three discounts')
    P, R = ex.column()
    out = {}
    for g in (0.0, 1.0, 0.9):
        V = np.zeros(5)
        for _ in range(500):
            V = ex.backup(P, R, g, V).max(axis=1)
        q = ex.backup(P, R, g, V)[:3]
        out[str(g)] = r(q)
        print(f'  gamma = {g}: Q* =', q.round(3).tolist())
    assert out['1.0'][0][0] == 0 and np.isclose(out['0.9'][1][0], 0.729)
    DATA['discount'] = out
    print('  gamma = 1: V = (c, c, c) solves (2.4) for c =', end=' ')
    for c in (0.5, 1, 2, 5):
        V = np.array([c, c, c, 0, 0.0])
        ok = np.allclose(ex.backup(P, R, 1.0, V).max(axis=1), V)
        print(f'{c}: {ok}', end='; ')
        assert ok == (c >= 1)
    print()
    # self-check 2: up in s2 and down in s1 are both greedy at gamma = 1, and together they loop for ever
    s, total = 1, 0
    for _ in range(1000):
        s = {0: 1, 1: 0}[s]
    print(f'  "down in s1, up in s2" is greedy for Q* at gamma = 1; after 1,000 moves it is in s{s + 1} with total reward {total}')


# ---------------------------------------------------------------- Section 2.2
ROWS = ['....+', '.#.#-', '.....', '.#...']
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]                   # up, down, left, right


def grid_world(rows=ROWS, slip=0.2):
    """Entering + pays 1, entering - pays -1, both end the episode. A move goes sideways with probability slip, half each way."""
    cells = [(i, j) for i, row in enumerate(rows) for j, x in enumerate(row) if x in '.+-']
    ix = {c: k for k, c in enumerate(cells)}
    P, R = np.zeros((len(cells), 4, len(cells))), np.zeros((len(cells), 4))
    for (i, j), s in ix.items():
        if rows[i][j] != '.':
            P[s, :, s] = 1
            continue
        for a in range(4):
            for b, p in [(a, 1 - slip)] + [(b, slip / 2) for b in ((2, 3) if a < 2 else (0, 1))]:
                to = (i + MOVES[b][0], j + MOVES[b][1])
                s2 = ix.get(to, s)                           # a wall or the border: stay
                P[s, a, s2] += p
                x = rows[cells[s2][0]][cells[s2][1]]
                R[s, a] += p * {'+': 1, '-': -1, '.': 0}[x]
    return P, R, cells, ix


def planning():
    P, R, cells, ix = grid_world()
    free = np.array([ROWS[i][j] == '.' for i, j in cells])
    S, A = int(free.sum()), 4
    section(f'2.2.1 value iteration on our slippery grid: {S} free cells, slip 0.2, gamma = 0.9')
    vs, pistar, _ = ex.value_iteration(P, R, GAMMA, 1e-13)
    V, hist, pis = np.zeros(len(P)), [], []
    for k in range(61):
        q = ex.backup(P, R, GAMMA, V)
        hist.append(V)
        pis.append(q.argmax(axis=1))
        V = q.max(axis=1)
    err = np.array([np.abs(h - vs).max() for h in hist])
    ratio = err[1:41] / err[:40]
    print(f'  largest error by sweep: ' + ', '.join(f'{k}: {err[k]:.4f}' for k in (0, 1, 2, 3, 5, 10, 20, 40)))
    print(f'  error ratio per sweep over 40 sweeps: largest {ratio.max():.4f}, smallest {ratio.min():.4f} (bound gamma = 0.9)')
    assert ratio.max() <= GAMMA + 1e-12
    for k in (1, 2, 3, 7, 10, 25):                           # the arrows drawn in Scene 4 are the only greedy action of their cell
        q = np.sort(ex.backup(P, R, GAMMA, hist[k]), axis=1)
        assert (q[hist[k] > 0, 3] - q[hist[k] > 0, 2] > 1e-9).all()
    print('  no ties among the greedy actions of cells with a positive value at sweeps 1, 2, 3, 7, 10, 25')
    gaps = []
    for k, h in enumerate(hist):                             # exact value of the greedy policy of V_k
        gaps.append(np.abs(vs - ex.evaluate(P, R, GAMMA, pis[k])).max())
    q = ex.backup(P, R, GAMMA, vs)
    greedy_ok = [bool(np.all(q[free, pis[k][free]] >= q[free].max(axis=1) - 1e-9)) for k in range(61)]
    first = next(k for k in range(61) if all(greedy_ok[k:]))
    print(f'  greedy policy of V_k is optimal in every cell from sweep {first} on, when the largest error is still {err[first]:.4f}')
    print(f'  loss of the greedy policy, max over cells: ' + ', '.join(f'{k}: {gaps[k]:.4f}' for k in range(0, first + 1)))
    bound = [2 * GAMMA * err[k] / (1 - GAMMA) for k in range(61)]
    assert all(g <= b + 1e-12 for g, b in zip(gaps, bound))
    _, _, n4 = ex.value_iteration(P, R, GAMMA, 1e-4)
    k4 = int(np.argmax(err <= 1e-4))
    print(f'  stopping rule for eps = 1e-4: stops after sweep {n4}, true error there {err[n4]:.2e}; the error first fell below 1e-4 at sweep {k4}')
    assert err[n4] <= 1e-4
    c = ix[(0, 3)]
    print(f'  worked backup at row 1, column 4, from V_1: ' + ', '.join(f'{x:.4f}' for x in ex.backup(P, R, GAMMA, hist[1])[c]))
    print(f'  V_1 there = {hist[1][c]:.4f}, V_2 = {hist[2][c]:.4f}, V* = {vs[c]:.4f}')
    # two starts: the distance between two value functions shrinks too, by at most gamma
    U = np.where(free, 1.0, 0.0)
    two = []
    W = np.zeros(len(P))
    for k in range(41):
        two.append([np.abs(U - vs).max(), np.abs(W - vs).max(), np.abs(U - W).max()])
        U, W = ex.backup(P, R, GAMMA, U).max(axis=1), ex.backup(P, R, GAMMA, W).max(axis=1)
    print(f'  from V = 1 in every free cell: errors ' + ', '.join(f'{k}: {two[k][0]:.4f}' for k in (0, 1, 5, 10, 20)))
    res = linprog(np.ones(len(P)), A_ub=(GAMMA * P - np.eye(len(P))[:, None, :]).reshape(-1, len(P)), b_ub=-R.reshape(-1), bounds=(None, None))
    print(f'  linear program (least V with V >= every backup): largest difference from V* {np.abs(res.x - vs).max():.1e}')
    assert np.abs(res.x - vs).max() < 1e-6

    section('2.2.3 policy iteration on the same grid, starting from "always up"')
    v, pi, history = ex.policy_iteration(P, R, GAMMA, np.zeros(len(P), int))
    assert np.allclose(v, vs, atol=1e-10)
    start = ix[(3, 0)]
    changed = [0] + [int((history[i][0][free] != history[i - 1][0][free]).sum()) for i in range(1, len(history))]
    for i, (p, u) in enumerate(history):
        print(f'  pi_{i}: {changed[i]} arrows changed; V(start) = {u[start]:.4f}; sum over free cells {u[free].sum():.4f}; largest gap to V* {np.abs(vs - u).max():.4f}')
        if i:
            assert (u >= history[i - 1][1] - 1e-12).all() and (u > history[i - 1][1] + 1e-9).any()
    q = np.sort(ex.backup(P, R, GAMMA, vs), axis=1)
    print(f'  smallest gap between the best and the second action at V*: {(q[free, 3] - q[free, 2]).min():.4f}, so the optimal policy is unique')
    assert (q[free, 3] - q[free, 2]).min() > 1e-6
    print(f'  {len(history)} policies evaluated, {len(history) - 1} improvements, out of 4^{S} = {4.0 ** S:.1e} deterministic policies')
    DATA['grid'] = dict(rows=ROWS, cells=cells, vs=r(vs), pistar=pistar.tolist(), V=[r(h) for h in hist[:41]], pi=[p.tolist() for p in pis[:41]],
                        err=[float(f'{e:.6g}') for e in err[:41]], errU=[float(f'{x[0]:.6g}') for x in two], first=first, gaps=r(gaps[:first + 1]), n4=n4,
                        free=S, start=start, changed=changed, PI=[dict(pi=p.tolist(), v=r(u), total=round(float(u[free].sum()), 4)) for p, u in history])
    corner = ex.backup(P, R, GAMMA, hist[1])[c]
    DATA['grid']['work'] = dict(cell=c, q=r(corner))
    for k in (0, 2):                                         # the same cell in sweeps 1 and 3, as in the code panel of Scene 4
        q = ex.backup(P, R, GAMMA, hist[k])[c]
        print(f'  the same cell from V_{k}: up, down, left, right = {q.round(4)}, max {q.max():.4f}')
        assert np.allclose(q.max(), {0: 0.8, 2: 0.96992}[k]) and (k or np.allclose(q, [0.1, 0.1, 0, 0.8]))

    section('2.2.3 the policy improvement theorem, (2.13): act by pi_2 for k steps, then by pi_1 for ever')
    s = np.arange(len(P))
    (old, u), (new, u2) = history[1], history[2]
    x, chain = u.copy(), []
    for k in range(31):
        chain.append(x.copy())
        x = R[s, new] + GAMMA * P[s, new] @ x
    chain = np.array(chain)
    assert (np.diff(chain, axis=0) >= -1e-12).all() and np.allclose(chain[-1], u2, atol=0.05)
    cell = ix[(3, 2)]
    show = {f'{cells[k]}': f'{u[k]:.4f} to {u2[k]:.4f}' for k in range(len(P)) if free[k]}
    print('  V_pi1 -> V_pi2 by cell:', show)
    print(f'  cell row 4, column 3: ' + ', '.join(f'{k}: {chain[k][cell]:.4f}' for k in (0, 1, 2, 3, 4, 5, 10, 20, 30)) + f', limit {u2[cell]:.4f}')
    DATA['improve'] = dict(cell=cell, chain=r(chain[:26, cell]), old=round(float(u[cell]), 4), new=round(float(u2[cell]), 4), piOld=old.tolist(), piNew=new.tolist())

    section('2.2.3 mixing the two steps: m evaluation sweeps after each improvement, until the largest error is below 1e-6')
    rows = []
    for m in (1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100, 200):
        V, imp = np.zeros(len(P)), 0
        while np.abs(V - vs).max() > 1e-6:
            q = ex.backup(P, R, GAMMA, V)
            p, V, imp = q.argmax(axis=1), q.max(axis=1), imp + 1     # the improvement and the first evaluation sweep in one
            for _ in range(m - 1):
                V = R[s, p] + GAMMA * P[s, p] @ V
        look = imp * (A + m - 1) * S
        rows.append([m, imp, look])
        print(f'  m = {m:3d}: {imp:3d} improvements, {imp * m:4d} sweeps, {look:6,d} one-action lookaheads')
    DATA['mpi'] = rows


MAZE = ['............', '.####.#####.', '.#....#...#.', '.#.####.#.#.', '...#....#.#.', '.#.#.##.#...', '.#...#....#.']


def shortest_path():
    section('2.2.2 real-time dynamic programming on our maze, cost 1 a move, gamma = 1')
    cells = [(i, j) for i, row in enumerate(MAZE) for j, x in enumerate(row) if x == '.']
    ix = {c: k for k, c in enumerate(cells)}
    succ = [[ix[(i + a, j + b)] for a, b in MOVES if (i + a, j + b) in ix] for i, j in cells]
    start, goal = ix[(0, 0)], ix[(6, 6)]
    succ[goal] = []
    dist, frontier = {goal: 0}, [goal]
    while frontier:
        nxt = []
        for s in frontier:
            for s2 in range(len(cells)):
                if s in succ[s2] and s2 not in dist:
                    dist[s2] = dist[s] + 1
                    nxt.append(s2)
        frontier = nxt
    d = np.array([dist[k] for k in range(len(cells))])
    print(f'  {len(cells)} cells, shortest path from the start {d[start]} moves, farthest cell {d.max()}')
    V, sweeps = np.zeros(len(cells)), 0
    while True:
        new = np.array([0 if s == goal else max(-1 + V[s2] for s2 in succ[s]) for s in range(len(cells))])
        sweeps += 1
        if np.array_equal(new, V):
            break
        V = new
    assert np.array_equal(V, -d)
    print(f'  value iteration from V = 0: {sweeps} sweeps (the last one changes nothing) = {sweeps * (len(cells) - 1)} backups')
    man = -np.array([abs(i - cells[goal][0]) + abs(j - cells[goal][1]) for i, j in cells], float)
    assert (man >= -d).all()
    out = dict(rows=MAZE, cells=cells, start=start, goal=goal, d=d.tolist(), viSweeps=sweeps, viBackups=sweeps * (len(cells) - 1))
    for name, V0 in (('zero', np.zeros(len(cells))), ('manhattan', man)):
        V, count, trials, snaps = V0.copy(), np.zeros(len(cells), int), 0, []
        while True:
            before = V.copy()
            walk, change = ex.rtdp_trial(succ, goal, start, V)
            assert (V >= -d - 1e-12).all()                   # V never falls below V*
            for s in walk[:-1]:
                count[s] += 1
            trials += 1
            snaps.append(dict(walk=walk, V=V.tolist(), count=count.tolist(), n=int(count.sum())))
            if change == 0:
                break
        assert V[start] == -d[start] and len(walk) - 1 == d[start]
        print(f'  RTDP from V0 = {name}: {trials} walks, {count.sum()} backups, {np.count_nonzero(count)} of {len(cells) - 1} cells ever backed up; '
              f'walk lengths {[len(x["walk"]) - 1 for x in snaps]}; V(start) = {V[start]:.0f}; cells backed up whose V is not yet V*: {int(np.sum((count > 0) & (V != -d)))}')
        out[name] = [snaps[0], snaps[min(4, len(snaps) - 2)], snaps[-1]]
        out[name + 'Trials'] = trials
    # a start below V* in a single cell: greedy walks avoid it, so it is never backed up and never corrected
    best = {cells[s] for s in out['manhattan'][-1]['walk']}
    tally = {True: [0, 0], False: [0, 0]}                    # on the best path or not: cells tried, cells that spoil the answer
    for bad in [c for c in cells if c not in (cells[start], cells[goal])]:
        V = man.copy()
        V[ix[bad]] = -100.0
        lens = []
        while True:
            walk, change = ex.rtdp_trial(succ, goal, start, V, max_steps=2000)
            lens.append(len(walk) - 1)
            if change == 0:
                break
        on = bad in best
        tally[on][0] += 1
        tally[on][1] += int(lens[-1] > d[start])
        if lens[-1] > d[start]:
            print(f'  manhattan start, but -100 at {bad}: walk lengths {lens}; settles on a path of {lens[-1]} moves with V(start) = {V[start]:.0f}; V there is still {V[ix[bad]]:.0f}')
            out.setdefault('bad', dict(cell=ix[bad], walk=walk, trials=len(lens), V=V.tolist()))
    assert len(out['bad']['walk']) - 1 > d[start]
    print(f'  -100 in one cell gives a longer path for {tally[True][1]} of the {tally[True][0]} cells between start and star on the best path, and for {tally[False][1]} of the {tally[False][0]} cells off it')
    assert tally == {True: [17, 16], False: [35, 0]}
    DATA['maze'] = out


# ---------------------------------------------------------------- Section 2.3
def sample_noise():
    section('2.3 how noisy is one target? exact variances at s2, random policy, gamma = 0.9')
    v = random_policy_value(3, GAMMA)
    second = random_policy_value(3, GAMMA ** 2)              # the only reward is 1 at the end, so G^2 obeys the same recursion with gamma^2
    var_mc = second - v ** 2
    target = np.array([[0, GAMMA * v[1]], [GAMMA * v[0], GAMMA * v[2]], [GAMMA * v[1], 1.0]])
    var_td = target.var(axis=1)
    for s in range(3):
        print(f'  s{s + 1}: V = {v[s]:.4f}; variance of the return {var_mc[s]:.4f} (sd {var_mc[s] ** 0.5:.3f}); of the TD target at V = V_pi {var_td[s]:.4f} (sd {var_td[s] ** 0.5:.3f}); ratio {var_mc[s] / var_td[s]:.2f}')
    rng = np.random.default_rng(1)
    G = []
    for _ in range(100_000):
        s, k = 1, 0
        while 0 <= s <= 2:
            s += 2 * int(rng.integers(2)) - 1
            k += 1
        G.append(GAMMA ** (k - 1) * (s == 3))
    print(f'  check by 100,000 walks from s2: variance of the return {np.var(G, ddof=1):.4f}')
    assert abs(np.var(G, ddof=1) - var_mc[1]) < 0.004
    DATA['noise'] = dict(mc=r(var_mc), td=r(var_td))


def random_episode(n, start, rng):
    """One walk of the fair random policy in a column of n cells: [(s, r, s2, terminal), ...]."""
    s, out = start, []
    while True:
        s2 = s + 2 * int(rng.integers(2)) - 1
        if s2 < 0:
            out.append((s, 0.0, n, 1))
            return out
        if s2 == n:
            out.append((s, 1.0, n + 1, 1))
            return out
        out.append((s, 0.0, s2, 0))
        s = s2


def learning():
    n, seeds, episodes = 9, 200, 100
    v = random_policy_value(n, GAMMA)
    section(f'2.3.2 MC against TD(0) on the column stretched to {n} cells: {seeds} paired seeds, random policy, start in the middle, V = 0 at first')
    print('  exact V:', v.round(4).tolist())
    lrs = np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8])
    marks = [0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    rec = np.zeros((2, seeds, len(lrs), len(marks)))
    lams = np.array([0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0])
    lrl = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
    sweep = np.zeros((seeds, len(lams), len(lrl)))
    lengths = []
    for seed in range(seeds):
        rng = np.random.default_rng([2, seed])
        V = np.zeros((2, len(lrs), n + 2))                   # one table per method and step size, all fed the same walks
        L = np.zeros((len(lams), len(lrl), n + 2))
        rec[:, seed, :, 0] = np.sqrt(np.mean(v ** 2))
        for e in range(1, episodes + 1):
            ep = random_episode(n, n // 2, rng)
            lengths.append(len(ep))
            G = 0.0
            for s, rew, _, _ in reversed(ep):                # every-visit Monte Carlo, (2.16)
                G = rew + GAMMA * G
                V[0, :, s] += lrs * (G - V[0, :, s])
            for s, rew, s2, _ in ep:                         # TD(0), (2.17); the value of an exit stays 0
                V[1, :, s] += lrs * (rew + GAMMA * V[1, :, s2] - V[1, :, s])
            if e in marks:
                rec[:, seed, :, marks.index(e)] = np.sqrt(np.mean((V[:, :, :n] - v) ** 2, axis=2))
            if e <= 10:                                      # online TD(lambda), (2.26) and (2.27)
                z = np.zeros((len(lams), n + 2))
                for s, rew, s2, _ in ep:
                    delta = rew + GAMMA * L[:, :, s2] - L[:, :, s]
                    z *= GAMMA * lams[:, None]
                    z[:, s] += 1
                    L += (lrl[None, :] * delta)[:, :, None] * z[:, None, :]
                sweep[seed] += np.sqrt(np.mean((L[:, :, :n] - v) ** 2, axis=2)) / 10
    print(f'  mean walk length {np.mean(lengths):.2f} (theory 25), RMS error of V = 0: {np.sqrt(np.mean(v ** 2)):.4f}')
    mean, se = rec.mean(axis=1), rec.std(axis=1, ddof=1) / np.sqrt(seeds)
    for i, name in enumerate(('MC', 'TD(0)')):
        for k, e in ((marks.index(10), 10), (marks.index(100), 100)):
            print(f'  {name:5s} RMS error after {e:3d} walks by step size: ' + ', '.join(f'{lr:g}: {mean[i, j, k]:.4f} ({se[i, j, k]:.4f})' for j, lr in enumerate(lrs)))
    best = {}
    for e in (10, 30, 100):
        k = marks.index(e)
        b = [int(mean[i, :, k].argmin()) for i in (0, 1)]
        diff = rec[0, :, b[0], k] - rec[1, :, b[1], k]
        best[e] = [float(lrs[b[0]]), float(mean[0, b[0], k]), float(lrs[b[1]]), float(mean[1, b[1], k]), float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(seeds))]
        print(f'  after {e} walks, best step size each: MC {lrs[b[0]]:g} -> {best[e][1]:.4f}, TD(0) {lrs[b[1]]:g} -> {best[e][3]:.4f}; MC minus TD {best[e][4]:.4f} (paired se {best[e][5]:.4f}); ratio {best[e][1] / best[e][3]:.2f}')
    DATA['learn'] = dict(n=n, seeds=seeds, lrs=lrs.tolist(), marks=marks, mean=r(mean), se=r(se), v=r(v), best={str(k): r(x) for k, x in best.items()})

    section(f'2.3.3 online TD(lambda): RMS error averaged over the first 10 walks, {seeds} seeds')
    m, s = sweep.mean(axis=0), sweep.std(axis=0, ddof=1) / np.sqrt(seeds)
    for i, lam in enumerate(lams):
        j = int(np.nanargmin(m[i]))
        print(f'  lambda = {lam:4.2f}: ' + ', '.join(f'{x:.4f}' if x < 10 else 'big' for x in m[i]) + f'   best step size {lrl[j]:g}: {m[i, j]:.4f} (se {s[i, j]:.4f})')
    jb = m.argmin(axis=1)
    top = int(m.min(axis=1).argmin())
    for i in (0, len(lams) - 1):
        d = sweep[:, i, jb[i]] - sweep[:, top, jb[top]]
        print(f'  best of lambda = {lams[i]:g} minus best overall (lambda = {lams[top]:g}): {d.mean():.4f} (paired se {d.std(ddof=1) / np.sqrt(seeds):.4f})')
    DATA['lam'] = dict(lams=lams.tolist(), lrs=lrl.tolist(), mean=r(np.minimum(m, 9)), se=r(np.minimum(s, 9)))


def control():
    section('2.3.1 Monte Carlo control on the column, epsilon = 0.2 held fixed')
    P, R = ex.column()
    eps, V = 0.2, np.zeros(5)
    for _ in range(2000):
        q = ex.backup(P, R, GAMMA, V)
        V = (1 - eps) * q.max(axis=1) + eps * q.mean(axis=1)
    q = ex.backup(P, R, GAMMA, V)[:3]
    print(f'  best epsilon-soft policy, exactly: V = {V[:3].round(4)}, Q(s2, down) = {q[1, 1]:.4f}; V* = [0.81, 0.9, 1.0], Q*(s2, down) = 0.9')
    est = []
    for seed in range(20):
        rng, Q, N = np.random.default_rng([3, seed]), np.zeros((5, 2)), np.zeros((5, 2))
        for _ in range(5000):
            s, ep = int(rng.integers(3)), []
            while s < 3:
                a = int(rng.integers(2)) if rng.random() < eps else int(Q[s].argmax())
                s2 = int(P[s, a].argmax())
                ep.append((s, a, R[s, a]))
                s = s2
            G = 0.0
            for s, a, rew in reversed(ep):
                G = rew + GAMMA * G
                N[s, a] += 1
                Q[s, a] += max(1 / N[s, a], 0.002) * (G - Q[s, a])
        est.append(Q[1, 1])
    est = np.array(est)
    print(f'  MC control, 20 seeds of 5,000 episodes: Q(s2, down) = {est.mean():.4f} (se {est.std(ddof=1) / np.sqrt(20):.4f}, sd over seeds {est.std(ddof=1):.4f})')
    assert abs(est.mean() - q[1, 1]) < 0.01 < 0.9 - est.mean()


def walk_numbers():
    section('2.3 the walk s2 s3 s2 s3 exit, step by step (gamma = 0.9)')
    V = np.zeros(5)
    G, log = 0.0, []
    for s, rew, _, _ in reversed(WALK):
        G = rew + GAMMA * G
        old = V[s]
        V[s] += 0.5 * (G - V[s])
        log.append([s, r(G, 5), r(old, 5), r(V[s], 5)])
    print('  MC, eta = 0.5, last visit first: (state, G, old V, new V) =', log)
    DATA['mcwalk'] = log
    V, log = np.zeros(5), []
    for ep in (WALK, [(1, 0.0, 2, 0), (2, 1.0, 4, 1)]):
        for s, rew, s2, end in ep:
            d = rew + GAMMA * V[s2] * (1 - end) - V[s]
            old = V[s]
            V[s] += 0.5 * d
            log.append([s, s2, rew, r(old, 5), r(d, 5), r(V[s], 5)])
    print('  TD(0), eta = 0.5, this walk and then s2 s3 exit: (s, s2, r, old V, delta, new V) =', log)
    DATA['tdwalk'] = log

    v = np.array([0.1, 0.3, 0.6, 0, 0])
    rew, nxt = [0, 0, 0, 1.0], [s2 for _, _, s2, _ in WALK]
    nstep = [sum(GAMMA ** k * rew[k] for k in range(n)) + GAMMA ** n * v[nxt[n - 1]] for n in range(1, 5)]
    lam = 0.5
    w = [(1 - lam) * lam ** (n - 1) for n in (1, 2, 3)] + [lam ** 3]
    back = ex.lambda_returns(rew, v[nxt], [0, 0, 0, 1], GAMMA, lam)
    print(f'  n-step returns with V = (0.1, 0.3, 0.6): {np.round(nstep, 5)}; weights {w}; lambda-return {np.dot(w, nstep):.5f}; recursion {back.round(5)}')
    assert np.isclose(sum(w), 1) and np.isclose(np.dot(w, nstep), back[0])
    DATA['nstep'] = dict(g=r(nstep, 5), w=w, back=r(back, 5), v=[0.1, 0.3, 0.6])

    z, tr = np.zeros(5), []
    for s, *_ in WALK:
        z *= GAMMA * 0.8
        z[s] += 1
        tr.append(r(z[:3], 4))
    fwd = ex.lambda_returns(rew, np.zeros(4), [0, 0, 0, 1], GAMMA, 0.8)
    print(f'  traces, lambda = 0.8: {tr}; forward view from V = 0: lambda-returns {fwd.round(4)}, s2 total {fwd[0] + fwd[2]:.4f}, s3 total {fwd[1] + fwd[3]:.4f}')
    assert np.allclose([fwd[0] + fwd[2], fwd[1] + fwd[3]], z[1:3])
    DATA['trace'] = tr

    section('2.3.4 forward and backward views from V = (0.1, 0.3, 0.6), lambda = 0.8, eta = 0.5')
    fwd = ex.lambda_returns(rew, v[nxt], [0, 0, 0, 1], GAMMA, 0.8)
    off_f, off_b, z = np.zeros(5), np.zeros(5), np.zeros(5)
    for t, (s, rw, s2, end) in enumerate(WALK):
        off_f[s] += fwd[t] - v[s]
        z *= GAMMA * 0.8
        z[s] += 1
        off_b += (rw + GAMMA * v[s2] * (1 - end) - v[s]) * z
    online = ex.td_lambda(WALK, v.copy(), GAMMA, 0.8, 0.5) - v
    print(f'  V frozen during the walk: forward {0.5 * off_f[1:3].round(6)}, backward {0.5 * off_b[1:3].round(6)}; V updated online: {online[1:3].round(6)}')
    assert np.allclose(off_f, off_b, atol=1e-14) and np.abs(online - 0.5 * off_f).max() > 0.01
    rng = np.random.default_rng(4)
    worst = 0
    for _ in range(200):                                     # the identity for random tables, walks, gamma and lambda
        ep, u, g, l = random_episode(6, 3, rng), rng.normal(size=8), rng.uniform(0, 1), rng.uniform(0, 1)
        f = ex.lambda_returns([e[1] for e in ep], u[[e[2] for e in ep]], [e[3] for e in ep], g, l)
        a, b, z = np.zeros(8), np.zeros(8), np.zeros(8)
        for t, (s, rw, s2, end) in enumerate(ep):
            a[s] += f[t] - u[s]
            z *= g * l
            z[s] += 1
            b += (rw + g * u[s2] * (1 - end) - u[s]) * z
        worst = max(worst, np.abs(a - b).max())
    print(f'  200 random cases with V frozen: largest forward minus backward {worst:.1e}')
    assert worst < 1e-10

    # true online TD(lambda) (Sutton and Barto, p. 300) against the online lambda-return algorithm, computed by brute force
    on, fw = true_online(WALK, v.copy(), GAMMA, 0.8, 0.5) - v, online_lambda_return(WALK, v, GAMMA, 0.8, 0.5) - v
    print(f'  true online TD(lambda) on the same walk: {on[1:3].round(6)}; online lambda-return algorithm {fw[1:3].round(6)}')
    assert np.allclose(on, fw, atol=1e-14) and np.allclose(on[1:3], [0.32434, 0.21434], atol=1e-5)
    worst = 0
    for _ in range(200):
        ep, u, g, l, eta = random_episode(6, 3, rng), rng.normal(size=8), rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0, 1)
        worst = max(worst, np.abs(true_online(ep, u.copy(), g, l, eta) - online_lambda_return(ep, u, g, l, eta)).max())
    print(f'  200 random cases: largest true online minus online lambda-return {worst:.1e}')
    assert worst < 1e-10


def true_online(episode, V, gamma, lam, eta):
    """The box on p. 300 of Sutton and Barto for a table: a dutch trace and two correction terms."""
    z, old = np.zeros_like(V), 0.0
    for s, rw, s2, end in episode:
        now, nxt = V[s], V[s2] * (1 - end)
        delta = rw + gamma * nxt - now
        zs = z[s]
        z *= gamma * lam
        z[s] += 1 - eta * gamma * lam * zs
        V += eta * (delta + now - old) * z
        V[s] -= eta * (now - old)
        old = nxt
    return V


def online_lambda_return(episode, V0, gamma, lam, eta):
    """At every horizon h redo all updates from V0, with lambda-returns cut off at h; the n-step return ending at time j uses the table of horizon j - 1."""
    tables = [V0.copy()]                                     # tables[h]: the table after horizon h
    for h in range(1, len(episode) + 1):
        V = V0.copy()
        for t in range(h):
            g_n, ret = [], 0.0
            for j in range(t + 1, h + 1):                    # the n-step return that ends at time j = t + n
                _, rw, s2, end = episode[j - 1]
                ret += gamma ** (j - 1 - t) * rw
                g_n.append(ret + gamma ** (j - t) * tables[j - 1][s2] * (1 - end))
            n = len(g_n)
            G = (1 - lam) * sum(lam ** i * g_n[i] for i in range(n - 1)) + lam ** (n - 1) * g_n[-1]
            V[episode[t][0]] += eta * (G - V[episode[t][0]])
        tables.append(V)
    return tables[-1]


def self_checks():
    section('self-check 3: leaving out no_grad')
    P, R = ex.column()
    exact = random_policy_value(3, GAMMA)
    M, y = [], []
    for s in range(3):
        for a in (0, 1):
            M.append(GAMMA * P[s, a, :3] - np.eye(3)[s])
            y.append(-R[s, a])
    ls = np.linalg.lstsq(np.array(M), np.array(y), rcond=None)[0]
    v2 = (1.8 / 2.81) / (3.62 - 2 * 1.8 ** 2 / 2.81)
    print(f'  least squares on the six transitions {ls.round(4)}; by hand V(s2) = {v2:.4f}, V(s1) = {1.8 / 2.81 * v2:.4f}, V(s3) = {(1 + 1.8 * v2) / 2.81:.4f}')
    good, bad = ex.fit_column(ex.td_loss), ex.fit_column(ex.td_loss_as_written)
    print(f'  torch with no_grad {good.round(4)} (exact {exact.round(4)}); without {bad.round(4)}')
    assert np.allclose(ls, bad, atol=1e-6) and np.isclose(v2, ls[1]) and np.allclose(good, exact, atol=1e-6)
    d = lambda V: np.array([(R[s] + GAMMA * P[s, :, :3] @ V - V[s]) for s in range(3)])
    for name, V in (('V_pi', exact), ('the other answer', ls)):
        e = d(V)
        print(f'  at {name}: mean squared TD error {np.mean(e ** 2):.4f} = squared mean {np.mean(e.mean(axis=1) ** 2):.4f} + variance {np.mean(e.var(axis=1)):.4f}')
    # no objective: the derivative matrix of the expected TD update is not symmetric when down has probability 0.7
    T = 0.3 * P[:3, 0, :3] + 0.7 * P[:3, 1, :3]
    J = GAMMA * T - np.eye(3)
    print(f'  derivatives of the expected TD update, down with probability 0.7: d(update of s1)/dV(s2) = {J[0, 1]:.2f}, d(update of s2)/dV(s1) = {J[1, 0]:.2f}')
    assert not np.allclose(J, J.T)

    section('self-check 4: lambda-returns by hand, r = (1, 0, 2), V(s1) = 1, V(s2) = 2, gamma = 0.9, lambda = 0.5')
    end = ex.lambda_returns([1, 0, 2.0], np.array([1, 2, 0.0]), [0, 0, 1], 0.9, 0.5)
    cut = ex.lambda_returns([1, 0, 2.0], np.array([1, 2, 5.0]), [0, 0, 0], 0.9, 0.5)
    print(f'  episode ended: {end.round(5)}; cut by a time limit with V(s3) = 5: {cut.round(5)}')
    G = 2.0                                                  # the printed start, G_T = v_t with t the last step, V(s2) = 2
    bad = []
    for rew, v1 in ((2.0, 0.0), (0.0, 2.0), (1.0, 1.0)):
        G = rew + 0.9 * (0.5 * v1 + 0.5 * G)
        bad.append(G)
    print(f'  started from V(s2) = 2 as printed: {np.round(bad[::-1], 5)}')
    direct = 0.5 * (1 + 0.9 * 1) + 0.25 * (1 + 0.81 * 2) + 0.25 * (1 + 0.81 * 2)
    assert np.isclose(direct, end[0]) and np.isclose(end[0], 2.26)


if __name__ == '__main__':
    values()
    bellman()
    discount()
    planning()
    shortest_path()
    sample_noise()
    walk_numbers()
    control()
    learning()
    self_checks()
    out = BOOK / 'assets' / 'ch02a-data.js'
    out.write_text('/* Written by checks/ch02a_checks.py. Do not edit by hand. */\nwindow.CH02A = ' + json.dumps(DATA, separators=(',', ':'), default=lambda x: x.item()) + ';\n')
    print('\nall assertions passed')
