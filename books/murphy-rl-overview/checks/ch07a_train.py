"""The long runs behind the "Exploration, Distributional RL and Intrinsic Motivation" page (Murphy RL overview, 7.1 to 7.4).

    .venv/bin/python books/murphy-rl-overview/checks/ch07a_train.py [part ...]      parts: tune exact curves fine bandit change context sea sea_small grid rnd
    WORKERS=1 in front keeps it to one process.

Every random experiment has two batches of runs that share no seed: batch 0 and batch 1. Dials are tuned on other seeds again.
Saves data/ch07a-runs-2026-12-22.json. checks/ch07a_checks.py reads the file, repeats a small part of it and compares.
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / 'code'))
import ch07a_examples as ex  # noqa: E402

OUT = BOOK / 'data' / 'ch07a-runs-2026-12-22.json'
FAMILIES = ['epsilon', 'epsilon/t', 'ucb', 'ucb constant', 'thompson']
# 15 values of the one dial of every family, equally spaced on a logarithmic scale
DIALS = {'epsilon': np.geomspace(0.002, 0.5, 15), 'epsilon/t': np.geomspace(0.05, 10, 15), 'ucb': np.geomspace(0.05, 3, 15),
         'ucb constant': np.geomspace(0.1, 5, 15), 'thompson': np.geomspace(0.25, 16, 15)}
WORLD = (0.6, 0.5)
WORKERS = int(os.environ.get('WORKERS', 2))
r = lambda x, k=5: np.round(np.asarray(x, float), k).tolist()
mean_se = lambda x: (x.mean(0), x.std(0, ddof=1) / len(x) ** 0.5)


# ---------------------------------------------------------------- exact, no random numbers
def tune():
    """Exact Bayesian regret after 100 pulls under the uniform prior, for 15 dials of each family."""
    out = {}
    for f in FAMILIES:
        val = [ex.bayes_regret(ex.paths(lambda t: ex.policy_layer(f, t, d), 100)[100]) for d in DIALS[f]]
        k = int(np.argmin(val))
        out[f] = dict(dial=r(DIALS[f], 6), regret=r(val, 6), best=float(DIALS[f][k]), at_edge=k in (0, 14))
        print(f, out[f]['best'], min(val), 'edge' if k in (0, 14) else '', flush=True)
    return out


def exact(tuned):
    """Regret in single worlds and in the worst world for T = 25, 50, 100, 200 (grid of 101 success rates per arm)."""
    marks, g, out = (25, 50, 100, 200), np.linspace(0, 1, 101), {}
    arms = [('greedy', 0.0), ('epsilon', 0.1)] + [(f, tuned[f]['best']) for f in FAMILIES] + [('thompson', 1.0), ('ucb', 2 ** 0.5)]
    coarse = np.linspace(0, 1, 21)
    for f, d in arms:
        X = ex.paths(lambda t: ex.policy_layer(f, t, d), 200, marks)
        out[f'{f} {d:.4g}'] = row = {}
        for T in marks:
            G = ex.regret(X[T], g, g)
            i, j = np.unravel_index(np.argmax(G), G.shape)
            row[T] = dict(bayes=float(ex.bayes_regret(X[T])), worst=float(G.max()), where=[float(g[i]), float(g[j])],
                          fixed=float(ex.regret(X[T], 0.7, 0.3)[0, 0]), close=float(ex.regret(X[T], *WORLD)[0, 0]))
            if T == 100:
                row['map'] = r(ex.regret(X[T], coarse, coarse), 4)
        print(f, d, {T: r([row[T]['bayes'], row[T]['worst'], row[T]['fixed'], row[T]['close']], 3) for T in marks}, flush=True)
    row = out['bayes-optimal'] = {}
    for T in marks:
        V, plan = ex.bayes_optimal(T)
        X = ex.paths(lambda t: plan[t], T)[T]
        G = ex.regret(X, g, g)
        i, j = np.unravel_index(np.argmax(G), G.shape)
        row[T] = dict(bayes=float(2 / 3 * T - V), worst=float(G.max()), where=[float(g[i]), float(g[j])],
                      fixed=float(ex.regret(X, 0.7, 0.3)[0, 0]), close=float(ex.regret(X, *WORLD)[0, 0]))
        if T == 100:
            row['map'] = r(ex.regret(X, coarse, coarse), 4)
        del plan
        print('bayes-optimal', T, r([row[T]['bayes'], row[T]['worst'], row[T]['fixed']], 3), flush=True)
    return out


def curves():
    """The same exact regrets on a fine grid of horizons, for the scene on growth."""
    marks, g = tuple([*range(1, 10), 10, 15, 20, 25, *range(30, 201, 10)]), np.linspace(0, 1, 101)
    out = dict(T=list(marks))
    for name, f, d in (('thompson', 'thompson', 1.0), ('greedy', 'greedy', 0.0), ('ucb1', 'ucb', 2 ** 0.5)):
        X = ex.paths(lambda t: ex.policy_layer(f, t, d), 200, marks)
        out[name] = dict(fixed=[float(ex.regret(X[T], 0.7, 0.3)[0, 0]) for T in marks], worst=[float(ex.regret(X[T], g, g).max()) for T in marks])
        print(name, r(out[name]['worst'], 3), flush=True)
    return out


def fine():
    """The best dial of each family by a continuous search between the neighbours of the best grid value."""
    out = {}
    for f in FAMILIES[1:]:
        k = int(np.argmin(tuned_values(f)))
        q = minimize_scalar(lambda z: ex.bayes_regret(ex.paths(lambda t: ex.policy_layer(f, t, math.exp(z)), 100)[100]), method='bounded',
                            bounds=np.log(DIALS[f][[k - 1, k + 1]]), options=dict(xatol=0.01))
        out[f] = [math.exp(q.x), float(q.fun)]
        print(f, out[f], flush=True)
    return out


def tuned_values(f):
    return json.loads(OUT.read_text())['tune'][f]['regret']


# ---------------------------------------------------------------- long bandit runs, vectorised over runs
def bandit_runs(kind, dial, T, runs, batch, marks, world=WORLD):
    """Cumulative expected regret (gap times pulls of the worse arm) at the marks, [runs, marks]. The rewards use one uniform
    number per run and step, the same for every method."""
    world_rng, own = np.random.default_rng([batch, 1]), np.random.default_rng([batch, 2])
    mu = np.array(world)
    w, n, bad, out, at = np.zeros((runs, 2)), np.zeros((runs, 2)), np.zeros(runs), [], set(marks)
    rows = np.arange(runs)
    for t in range(T):
        coin = own.random(runs) * 1e-9                      # settles equal scores
        if kind == 'thompson':
            s = own.beta(1 + dial * w, 1 + dial * (n - w))
        elif kind in ('greedy', 'epsilon', 'epsilon/t'):
            s = (w + 1) / (n + 2)
        else:
            with np.errstate(divide='ignore', invalid='ignore'):
                s = np.where(n > 0, w / n + dial * np.sqrt((np.log(t + 1) if kind == 'ucb' else 1.0) / n), 1e9)
        s[:, 0] += coin - 0.5e-9
        a = (s[:, 1] > s[:, 0]).astype(int)
        eps = {'epsilon': dial, 'epsilon/t': min(1, dial / (t + 1))}.get(kind, 0)
        if eps:
            a = np.where(own.random(runs) < eps, own.integers(2, size=runs), a)
        n[rows, a] += 1
        w[rows, a] += world_rng.random(runs) < mu[a]
        bad += a != np.argmax(mu)
        if t + 1 in at:
            out.append(bad.copy())
    return np.array(out).T * abs(mu[0] - mu[1])


MARKS = sorted({int(round(10 ** e)) for e in np.linspace(0, 5, 41)})


def bandit_job(a):
    f, d, batch = a
    X = bandit_runs(f, d, 100000, 1000, batch, MARKS)
    m, se = mean_se(X)
    last = (X[:, -1] - X[:, MARKS.index(10000)]) / (0.1 * 90000)       # share of pulls of the worse arm after step 10,000
    end = np.sort(X[:, -1])                                 # which runs make the mean: leave out the worst k of 1,000
    return dict(mean=r(m, 4), se=r(se, 4), median=r(np.median(X, 0), 4), stuck=float((last > 0.5).mean()),
                without={k: r(end[:1000 - k].mean(), 2) for k in (0, 2, 5, 10, 15, 20)}, over500=int((end > 500).sum()))


def bandit(tuned):
    arms = [('greedy', 0.0), ('epsilon', 0.1)] + [(f, tuned[f]['best']) for f in FAMILIES] + [('thompson', 1.0), ('ucb', 2 ** 0.5)]
    jobs = [(f, d, b) for f, d in arms for b in (0, 1)]
    with ProcessPoolExecutor(WORKERS) as pool:
        res = list(pool.map(bandit_job, jobs))
    out = dict(marks=MARKS)
    for (f, d, b), x in zip(jobs, res):
        out.setdefault(f'{f} {d:.4g}', []).append(x)
        print(f, round(d, 4), b, x['mean'][MARKS.index(100)], x['mean'][-1], x['se'][-1], 'median', x['median'][-1], 'stuck', x['stuck'], flush=True)
    return out


# ---------------------------------------------------------------- 7.1.2: two arms that swap
def change_runs(forget, runs, seed, T=200, reset=False):
    """Thompson sampling on arms (0.8, 0.2) that swap after T / 2 pulls. Old results lose a factor `forget` per pull.
    Returns the expected reward of the pulled arm, [runs, T]."""
    rng, w, l = np.random.default_rng(seed), np.zeros((runs, 2)), np.zeros((runs, 2))
    rows, got = np.arange(runs), np.zeros((runs, T))
    for t in range(T):
        if reset and t == T // 2:
            w[:], l[:] = 0, 0
        mu = np.array([0.8, 0.2]) if t < T // 2 else np.array([0.2, 0.8])
        u, s = rng.random(runs), rng.beta(1 + w, 1 + l)
        a = (s[:, 1] > s[:, 0]).astype(int)
        win = u < mu[a]
        w *= forget
        l *= forget
        w[rows, a] += win
        l[rows, a] += ~win
        got[:, t] = mu[a]
    return got


def change():
    dials = [1, 0.995, 0.99, 0.98, 0.96, 0.93, 0.9, 0.85, 0.8]
    out = dict(dials=dials, tune=[float(160 - change_runs(f, 4000, 90).sum(1).mean()) for f in dials])
    best = dials[int(np.argmin(out['tune']))]
    out['best'] = best
    for name, f, z in (('all', 1.0, False), ('forget', best, False), ('told', 1.0, True)):
        out[name] = []
        for b in (0, 1):
            got = change_runs(f, 4000, b, reset=z)
            tot = 160 - got.sum(1)                          # dynamic regret; the best single arm earns 100
            m, se = mean_se(tot)
            out[name].append(dict(dynamic=float(m), se=float(se), static=float(m - 60), curve=r((0.8 - got.mean(0)).cumsum(), 3)))
        print('change', name, f, [(x['dynamic'], x['se']) for x in out[name]], flush=True)
    return out


# ---------------------------------------------------------------- Figure 7.1
W_TRUE = np.array([[-5, 2, 0.5], [0, 0, 0], [5, -1.5, -1.0]])


def context_runs(runs, seed, T=500, end=4.0):
    """Thompson sampling for a linear-Gaussian contextual bandit, conjugate normal-gamma posterior per arm."""
    rng = np.random.default_rng(seed)
    ts = np.linspace(0, end, T)
    Lam = np.tile(0.25 * np.eye(3), (runs, 3, 1, 1))
    b, a0, yy = np.zeros((runs, 3, 3)), np.full((runs, 3), 6.0), np.zeros((runs, 3))
    reg, arm = np.zeros((runs, T)), np.zeros((runs, T), int)
    rows = np.arange(runs)
    for i, t in enumerate(ts):
        s = np.array([1, t, t * t])
        cov = np.linalg.inv(Lam)
        mean = np.einsum('raij,raj->rai', cov, b)
        rate = 6.0 + 0.5 * (yy - np.einsum('rai,rai->ra', mean, b))
        sig2 = rate / rng.gamma(a0)
        chol = np.linalg.cholesky(cov)
        draw = mean + np.sqrt(sig2)[..., None] * np.einsum('raij,raj->rai', chol, rng.normal(size=(runs, 3, 3)))
        a = np.argmax(draw @ s, 1)
        true = W_TRUE @ s
        y = true[a] + rng.normal(size=runs)
        Lam[rows, a] += np.outer(s, s)
        b[rows, a] += y[:, None] * s
        a0[rows, a] += 0.5
        yy[rows, a] += y ** 2
        reg[:, i], arm[:, i] = true.max() - true[a], a
    return ts, reg.cumsum(1), arm


def context():
    out = {}
    for b in (0, 1):
        ts, reg, arm = context_runs(400, b)
        q = np.quantile(reg, [0.1, 0.5, 0.9], axis=0)[:, ::5]
        m, se = mean_se(reg[:, -1:])
        fit = (reg * np.sqrt(np.arange(1, 501))).sum(1) / np.arange(1, 501).sum()      # least squares c for c sqrt(k), one per run
        out[b] = dict(q=r(q, 2), one=r(reg[0, ::5], 2), final=float(m[0]), se=float(se[0]), c=r(np.quantile(fit, [0.1, 0.5, 0.9]), 3),
                      share=r([(arm == k).mean() for k in range(3)], 4), arm1_in_window=float((arm[:, (ts > 1.608) & (ts < 1.742)] == 1).mean()))
        print('context', b, out[b]['final'], out[b]['se'], out[b]['share'], out[b]['c'], flush=True)
    out['t'] = r(ts[::5], 4)
    return out


# ---------------------------------------------------------------- the deep sea
SEA_DIALS = {'epsilon-greedy': [0.001, 0.003, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 1.0], 'bonus on the choice': [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10],
             'bonus in the reward': [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10], 'posterior sampling': [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]}
SEA_N = {'epsilon-greedy': [4, 6, 8, 10, 12], 'bonus on the choice': [4, 6, 8, 10, 12],
         'bonus in the reward': [4, 6, 8, 10, 12, 16, 20, 24], 'posterior sampling': [4, 6, 8, 10, 12, 16, 20, 24]}


def sea_first(a):
    kind, N, dial, seed, cap = a
    x = ex.dive(kind, N, dial, seed, cap)
    return len(x) if x[-1] > 0.5 else cap + 1


def sea_regret(a):
    kind, N, dial, seed, K = a
    return float(0.99 * K - ex.dive(kind, N, dial, seed, K, stop=False).sum())


def sea():
    out = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for kind, dials in SEA_DIALS.items():
            find = [np.mean(list(pool.map(sea_first, [(kind, 8, d, 1000 + s, 4000) for s in range(40)], chunksize=5))) for d in dials]
            best = dials[int(np.argmin(find))]
            row = out[kind] = dict(dials=dials, tune_find=r(find, 2), best=best, N=SEA_N[kind], batches=[])
            for b in (0, 1):
                E = np.array([list(pool.map(sea_first, [(kind, N, best, 100 * b + s, 40000) for s in range(40)], chunksize=2)) for N in SEA_N[kind]])
                row['batches'].append(dict(median=np.median(E, 1).tolist(), mean=E.mean(1).tolist(), se=r(E.std(1, ddof=1) / 40 ** 0.5, 2),
                                           lo=np.quantile(E, 0.1, 1).tolist(), hi=np.quantile(E, 0.9, 1).tolist(), missed=int((E > 40000).sum())))
            reg = [np.mean(list(pool.map(sea_regret, [(kind, 8, d, 1000 + s, 1000) for s in range(40)], chunksize=5))) for d in dials]
            rb = dials[int(np.argmin(reg))]
            row.update(tune_regret=r(reg, 2), best_regret=rb, regret=[])
            for b in (0, 1):
                m, se = mean_se(np.array(list(pool.map(sea_regret, [(kind, 8, rb, 100 * b + s, 1000) for s in range(40)], chunksize=5))))
                row['regret'].append([float(m), float(se)])
            print('sea', kind, 'find', best, r(find, 1), 'regret', rb, r(reg, 1), row['regret'], flush=True)
            for b in row['batches']:
                print('    ', r(b['mean'], 1), r(b['se'], 1), b['missed'], flush=True)
    return out


def sea_small():
    """Regret of epsilon-greedy over 1,000 episodes at N = 8 for small epsilon, 400 runs each: is there a value that works?"""
    out = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for d in (0.001, 0.01, 0.05, 0.1):
            x = np.array(list(pool.map(sea_regret, [('epsilon-greedy', 8, d, 5000 + s, 1000) for s in range(400)], chunksize=20)))
            out[str(d)] = dict(mean=float(x.mean()), se=float(x.std(ddof=1) / 20), good=int((x < 500).sum()))
            print('sea_small', d, out[str(d)], flush=True)
    return out


# ---------------------------------------------------------------- 7.4: a grid with a noisy screen
MAP = ['...#....', '...#....', '........', '.T.#....', '...#....']
CELLS = [(i, j) for i in range(5) for j in range(8) if MAP[i][j] != '#']
START, SCREEN, PICS = CELLS.index((4, 0)), CELLS.index((3, 1)), 8
MOVES = np.array([[CELLS.index((i + di, j + dj)) if (i + di, j + dj) in CELLS else CELLS.index((i, j))
                   for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1))] for i, j in CELLS])
XLOGX = lambda q: q * np.log(q)


def cell_bonus(kind, c):
    """What the agent expects from the next arrival in each cell. c [..., cell, picture]: how often each picture was seen there."""
    n = c.sum(-1)
    q = (c + 1) / (n[..., None] + PICS)
    if kind == 'count':
        return 1 / np.sqrt(n + 1)
    if kind in ('image', 'new image'):                      # the picture is part of the state that is counted
        b = 1 / np.sqrt(n + 1)                              # an ordinary cell has one picture
        b[..., SCREEN] = (1 / np.sqrt(c[..., SCREEN, :] + 1)).mean(-1) if kind == 'image' else 1.0      # 8 pictures, or always a new one
        return b
    if kind == 'surprise':
        return -XLOGX(q).sum(-1)
    return (q * (((c + 2) / (n[..., None] + PICS + 1)) * np.log((c + 2) / (c + 1)) + np.log((n[..., None] + PICS) / (n[..., None] + PICS + 1)))).sum(-1)


def grid_runs(kind, runs, seed, T=1000, gamma=0.9):
    """The agent knows the walls, plans on its expected bonus and moves greedily; equal moves are settled at random.
    Returns visits [runs, T, 1 of cells] as the cell index at each time, start included."""
    rng, c = np.random.default_rng(seed), np.zeros((runs, len(CELLS), PICS))
    s, rows, V = np.full(runs, START), np.arange(runs), np.zeros((runs, len(CELLS)))
    fixed, track = np.arange(len(CELLS)) % PICS, np.zeros((runs, T + 1), int)
    for t in range(T + 1):
        pic = np.where(s == SCREEN, rng.integers(PICS, size=runs), fixed[s])
        c[rows, s, pic] += 1
        track[:, t] = s
        if kind == 'random':
            s = MOVES[s, rng.integers(4, size=runs)]
            continue
        b = cell_bonus(kind, c)
        for _ in range(80):
            U = b + gamma * V
            V = U[:, MOVES].max(-1)
        q = (b + gamma * V)[rows[:, None], MOVES[s]]
        a = np.argmax(q + 1e-7 * rng.random(q.shape), 1)
        s = MOVES[s, a]
    return track


def grid():
    out = {}
    for kind in ('random', 'count', 'surprise', 'gain', 'image', 'new image'):
        out[kind] = []
        for b in (0, 1):
            tr = grid_runs(kind, 100, b)
            first = np.array([[np.argmax(x == c) if (x == c).any() else 1001 for c in range(len(CELLS))] for x in tr])
            seen = np.array([(first <= t).sum(1) for t in range(0, 201, 5)]).T
            full = first.max(1)
            visits = np.array([np.bincount(x, minlength=len(CELLS)) for x in tr])
            early = np.array([np.bincount(x[:201], minlength=len(CELLS)) for x in tr])
            m, se = mean_se(np.array([(tr[:, k:k + 100] == SCREEN).mean(1) for k in range(1, 1001, 100)]).T)
            sm, sse = mean_se(seen)
            out[kind].append(dict(visits=r(visits.mean(0), 2), first=visits[0].tolist(), early=r(early.mean(0), 2), seen=r(sm, 2), seen_se=r(sse, 3),
                                  screen=r(m, 4), screen_se=r(se, 4), full_median=float(np.median(full)), full_mean=float(full.mean()),
                                  full_se=float(full.std(ddof=1) / 10), not_full=int((full > 1000).sum())))
            print('grid', kind, b, out[kind][-1]['full_median'], out[kind][-1]['full_mean'], out[kind][-1]['not_full'], 'screen', out[kind][-1]['screen'][::3], 'seen', out[kind][-1]['seen'][-1], flush=True)
    return out


# ---------------------------------------------------------------- 7.4.1.2: random network distillation on a line
def rnd_run(seed, marks=(0, 10, 100, 1000), width=128, outputs=8, lr=0.05, seen=0.4):
    """States are points of [0, 1]; only [0, seen] is visited. Target: a fixed random network. Predictor: another random first
    layer with a trained last layer, one gradient step per batch of 32 visited states. Squared error on a grid at each mark."""
    rng = np.random.default_rng(seed)
    net = lambda: (rng.normal(0, 6, width), rng.uniform(-6, 6, width))
    (a, b), (a2, b2) = net(), net()
    f = lambda x, a, b: np.tanh(x[:, None] * a - b * 0.5) / width ** 0.5 * 2
    A, W, x = rng.normal(size=(width, outputs)), np.zeros((width, outputs)), np.linspace(0, 1, 51)
    out = []
    for k in range(max(marks) + 1):
        if k in marks:
            out.append(((f(x, a, b) @ A - f(x, a2, b2) @ W) ** 2).mean(1))
        z = rng.uniform(0, seen, 32)
        F = f(z, a2, b2)
        W -= lr * F.T @ (F @ W - f(z, a, b) @ A) / 32 * 10
    return np.array(out)


def rnd():
    out = dict(x=r(np.linspace(0, 1, 51), 2), marks=[0, 10, 100, 1000])
    for b in (0, 1):
        E = np.array([rnd_run([b, s]) for s in range(100)])
        E = E / E[:, :1].mean(-1, keepdims=True)            # in units of the error before training, averaged over the line
        m, se = mean_se(E)
        out[b] = dict(mean=r(m, 4), se=r(se, 4))
        print('rnd', b, r(m[-1][::10], 4), flush=True)
    return out


if __name__ == '__main__':
    parts = sys.argv[1:] or ['tune', 'exact', 'curves', 'fine', 'bandit', 'change', 'context', 'sea', 'sea_small', 'grid', 'rnd']
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name in parts:
        t0 = time.time()
        fn = globals()[name]
        data[name] = json.loads(json.dumps(fn(data['tune']) if name in ('exact', 'bandit') else fn()))
        data.setdefault('seconds', {})[name] = round(time.time() - t0, 1)
        OUT.write_text(json.dumps(data, separators=(',', ':')))
        print(name, data['seconds'][name], 's', flush=True)
