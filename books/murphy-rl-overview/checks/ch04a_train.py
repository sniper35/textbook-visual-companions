"""The repeated random runs behind the "Planning with a Model" page (Murphy RL overview, Sections 4.1 to 4.3).

    .venv/bin/python books/murphy-rl-overview/checks/ch04a_train.py            # everything
    .venv/bin/python books/murphy-rl-overview/checks/ch04a_train.py mcts tuned  # these experiments only, the others are kept

Every experiment is run on two batches of seeds that share no seed, so that an order of methods can be tested on fresh runs.
Saves data/ch04a-runs-2026-12-22.json. About twenty minutes on a laptop with two processes. checks/ch04a_checks.py reads the
file, reruns a few seeds and compares.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / 'code'))
import ch04a_examples as ex  # noqa: E402

OUT = BOOK / 'data' / 'ch04a-runs-2026-12-22.json'
FORK, CORNER = 'O..XX....', 'X........'                      # O must block; O must take the centre
S0 = np.array([2.0, 0.0])
NEAR = ('S......', '.......', '#.#####', '.......', '.######', '...G...')   # the gap near the start
BOTH = ('S......', '.......', '#.###.#', '.......', '.######', '...G...')
GAME = ex.TicTacToe()


# ---------------------------------------------------------------- one run each: a function of its seed
def mcts_run(root, arm, sims, seed):
    rng, n = np.random.default_rng(seed), len(GAME.kids[root])
    best = [-v for v in (MM[k] for k in GAME.kids[root])]
    b = best.index(max(best))
    kw = {}
    if arm != 'uct':
        lean = {'flat': None, 'good': b, 'bad': 1}[arm]       # move 1 of the fork position is the trap that random play likes
        p = [1 / n] * n if lean is None else [0.5 if i == lean else 0.5 / (n - 1) for i in range(n)]
        kw = dict(select=ex.puct, prior=lambda s: p if s == root else [1 / len(GAME.kids[s])] * len(GAME.kids[s]))
    N, Q, calls = ex.mcts(GAME, root, sims, rng, **kw)
    top = max(N)                                             # moves with equally many visits share the point
    return [(N[b] == top) / N.count(top), N[b] / max(1, sum(N)), calls, Q[b]]


def selfplay_run(seed, marks=(0, 100, 300, 1000, 3000, 10000)):
    rng, net, out, done, calls = np.random.default_rng(seed), ex.TableNet(GAME), [], 0, 0
    for m in marks:
        calls += ex.self_play(GAME, net, m - done, 25, rng)
        done = m
        out.append([*map(float, ex.worst_case(GAME, ex.greedy(net.policy))), calls])
    return out


def dyna_run(N, seed, limit=60_000):
    env = ex.Maze()
    best, hit = ex.shortest(env), {}

    def look(k, Q, M, calls):
        if 'goal' not in hit and any(r > 0 for o in M.values() for r, _ in o):
            hit['goal'] = k
        if 'goal' in hit and ex.greedy_length(env, Q) == best:
            hit['done'], hit['calls'] = k, calls
            return True
    ex.dyna_q(env, limit, N, rng=np.random.default_rng(seed), on_step=look)
    return [hit['goal'], hit['done'], hit['calls']]


class Switch:
    """One maze for T real steps, another one afterwards."""

    def __init__(self, a, b, T):
        self.a, self.b, self.T, self.k = a, b, T, 0
        self.n, self.goal, self.start = a.n, a.goal, a.start

    def __call__(self, s, a, rng):
        self.k += 1
        return (self.a if self.k <= self.T else self.b)(s, a, rng)


def switch_run(kind, N, seed, T=10_000, extra=40_000):
    """Real steps after the change until the greedy path is shortest again (extra if never)."""
    A, B = (ex.Maze(NEAR), ex.Maze()) if kind == 'closes' else (ex.Maze(), ex.Maze(BOTH))
    best, hit = ex.shortest(B), [0, extra]

    def look(k, Q, M, calls):
        if k == T:
            hit[0] = int(ex.greedy_length(A, Q) == ex.shortest(A))
        if k > T and ex.greedy_length(B, Q) == best:
            hit[1] = k - T
            return True
    ex.dyna_q(Switch(A, B, T), T + extra, N, rng=np.random.default_rng(seed), on_step=look)
    return hit


def slip_run(counts, N, seed, steps=10_000):
    env = ex.Maze(slip=0.3)
    Q, _, _ = ex.dyna_q(env, steps, N, np.random.default_rng(seed), eta=0.1, counts=bool(counts))
    P, R = ex.maze_mdp(env)
    V = ex.evaluate(P, R, 0.95, np.eye(4)[np.argmax(Q, axis=1)])
    return [float(V[env.start]), max(Q[env.start])]


def mpc_run(arm, N, warm, seed, d=10, steps=16):
    S = ex.riccati(400, np.eye(2))[0][0]
    rng = np.random.default_rng(seed)
    plan = ex.cem if arm == 'cem' else ex.mppi
    kw = {'lam': float(arm[4:])} if arm.startswith('mppi') and arm[4:] else {}
    g, s = ex.mpc(plan, S0, d, steps, S, warm=bool(warm), N=N, sigma=2.0, rng=rng, **kw)
    return [float(-g + s @ S @ s - S0 @ S @ S0)]


def smc_plan(s, mu, sigma, N, S_end, rng, eta, inner=True):
    first, w = ex.smc_rhc(s, sigma, N, len(mu), S_end, eta, rng, inner=inner)
    return np.array([w @ first])


# 45 settings for every planner. Nine noise values are shared by all. Shooting has only the noise to tune, so it gets a finer
# grid that contains the nine; the others combine them with five elite shares or temperatures.
NOISE = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0)
TEMPS, SHARES = (0.1, 0.3, 1.0, 3.0, 10.0), (0.01, 0.02, 0.05, 0.1, 0.2)
GRID = {'shoot': [(round(0.5 + 0.1 * k, 1), None) for k in range(41)] + [(s, None) for s in (5.0, 6.0, 7.0, 8.0)],
        **{arm: [(s, v) for s in NOISE for v in (SHARES if arm == 'cem' else TEMPS)] for arm in ('cem', 'mppi', 'smc', 'smcend')}}
assert all(len(g) == 45 for g in GRID.values()) and {(s, None) for s in NOISE} <= set(GRID['shoot'])


def closed_loop(arm, N, sigma, value, seed, d=10, steps=16):
    S = ex.riccati(400, np.eye(2))[0][0]
    plan, kw = {'shoot': (ex.shooting, {}), 'cem': (ex.cem, {'keep': value}), 'mppi': (ex.mppi, {'lam': value}),
                'smc': (smc_plan, {'eta': value}), 'smcend': (smc_plan, {'eta': value, 'inner': False})}[arm]
    g, s = ex.mpc(plan, S0, d, steps, S, warm=not arm.startswith('smc'), N=N, sigma=sigma, rng=np.random.default_rng(seed), **kw)
    return float(-g + s @ S @ s - S0 @ S @ S0)


def tuned_job(arm, N, n):
    """Choose the setting with the smallest mean cost on 60 seeds, then run it on two batches of other seeds."""
    tried = [[*c, float(np.mean([closed_loop(arm, N, *c, 30_000 + k) for k in range(60)]))] for c in GRID[arm]]
    best = min(tried, key=lambda q: q[2])[:2]
    return [[[closed_loop(arm, N, *best, 10_000 * b + k)] for k in range(n)] for b in (1, 2)], tried


def smc_run(resample, N, eta, seed, d=10):
    """First action of the soft plan from particles, with and without resampling."""
    S = ex.riccati(400, np.eye(2))[0][0]
    first, w = ex.smc_rhc(S0, 2.0, N, d, S, eta, np.random.default_rng(seed), bool(resample))
    return [float(w @ first), float(1 / (w ** 2).sum())]


MM = ex.minimax(GAME)
SIMS = [10, 30, 100, 300, 1000, 3000]
PLANS = [0, 1, 3, 10, 30, 100]
TASKS = (
    [('mcts', (r, 'uct', k), 200) for r in (FORK, CORNER) for k in SIMS]
    + [('mcts', (FORK, a, k), 200) for a in ('flat', 'good', 'bad') for k in SIMS]
    + [('selfplay', (), 30)]
    + [('dyna', (N,), 100) for N in PLANS]
    + [('switch', (k, N), 50) for k in ('closes', 'opens') for N in (0, 1, 10, 100)]
    + [('slip', (c, N), 30) for c in (0, 1) for N in (0, 1, 3, 10, 30)]
    + [('mpc', (a, N, w), 100) for a, w in (('cem', 1), ('cem', 0), ('mppi', 1), ('mppi', 0), ('mppi0.3', 1), ('mppi3', 1)) for N in (50, 100, 200, 500, 1000, 2000)]
    + [('tuned', (a, N), 100) for a in GRID for N in (50, 100, 200, 500, 1000, 2000)]
    + [('smc', (r, N, eta), 400) for r in (0, 1) for N in (50, 200, 1000) for eta in (1.0, 0.1)])
RUN = {'mcts': mcts_run, 'selfplay': selfplay_run, 'dyna': dyna_run, 'switch': switch_run, 'slip': slip_run, 'mpc': mpc_run, 'smc': smc_run}


def job(task):
    name, args, n = task
    t = time.time()
    if name == 'tuned':
        runs, tried = tuned_job(*args, n)
        return name, args, runs, tried, time.time() - t
    return name, args, [[RUN[name](*args, 10_000 * batch + k) for k in range(n)] for batch in (1, 2)], None, time.time() - t


def tidy(x):
    x = np.round(np.asarray(x, float), 4).tolist()
    whole = lambda v: [whole(u) for u in v] if isinstance(v, list) else int(v) if v == int(v) else v
    return whole(x)


def main():
    t = time.time()
    only = sys.argv[1:]
    old = json.loads(OUT.read_text()) if only else {'runs': {}, 'tried': {}}
    keep = {f'{q[0]}|' + '|'.join(map(str, q[1])) for q in TASKS if q[0] not in only}
    res, tries = {k: v for k, v in old['runs'].items() if k in keep}, old.get('tried', {})
    with ProcessPoolExecutor(1 if only else 2) as pool:
        for name, args, runs, tried, secs in pool.map(job, [q for q in TASKS if not only or q[0] in only]):
            key = f'{name}|' + '|'.join(map(str, args))
            res[key] = [tidy(b) for b in runs]
            if tried:
                tries[key] = [[s, v, round(c, 4)] for s, v, c in tried]
            print(f'{name} {args}: {secs:.1f} s', flush=True)
    OUT.write_text(json.dumps({'runs': res, 'tried': tries}, separators=(',', ':')))
    print(f'{time.time() - t:.0f} s')


if __name__ == '__main__':
    main()
