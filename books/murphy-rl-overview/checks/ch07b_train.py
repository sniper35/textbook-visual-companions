"""The runs behind the measured figures of Chapter 7b: imitation, offline RL and online fine-tuning. Saved once, read by ch07b_checks.py.

    for part in imitate offline fine online; do .venv/bin/python books/murphy-rl-overview/checks/ch07b_train.py $part; done

Each part takes one to five minutes on a laptop and writes its own entry of data/ch07b-runs-2026-12-22.json.
Batch 0 is used for tuning only. Batches 1 and 2 (3 and 4 in the part `fine`) are new data sets; every method sees the same ones.
"""
import json
import sys
import time
from pathlib import Path

import numba
import numpy as np

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / 'code'))
import ch07b_examples as ex  # noqa: E402

OUT = BOOK / 'data' / 'ch07b-runs-2026-12-22.json'
GAMMA, RUNS = 0.95, 100
W = ex.grid_world()
START = W['start']


def behaviours():
    Q = ex.solve(W['P'], W['R'], GAMMA)
    best, uniform = np.eye(4)[Q.argmax(1)], np.full((24, 4), 0.25)
    detour = np.array([np.eye(4)[3 if r == 0 and c < 5 else 1 if c == 5 else 0] for r, c in W['cells']])   # up, along the top, down
    return {'careful': 0.9 * best + 0.1 * uniform, 'detour': 0.7 * detour + 0.3 * uniform, 'random': uniform}


EPISODES = {'careful': 30, 'detour': 30, 'random': 100}
KNOBS = {'support': [0, 0.05, 0.1, 0.15, 0.2, 0.25], 'kl': [0.003, 0.01, 0.03, 0.1, 0.3, 1], 'cql': [0.01, 0.03, 0.1, 0.3, 1, 3],
         'iql': [(t, a) for t in (0.5, 0.9) for a in (0.01, 0.03, 0.1)], 'model': [0.03, 0.1, 0.2, 0.3, 0.6, 1]}


def value(pi):
    return float(ex.evaluate(W['P'], W['R'], pi, GAMMA)[START])


def dataset(name, batch, seed):
    rng = np.random.default_rng([7, batch, list(EPISODES).index(name), seed])
    D = ex.collect(W, behaviours()[name], EPISODES[name], rng)
    return D, rng.normal(0, 0.5, (24, 4)).clip(-1, 1)      # the second: simulated answers of a network for pairs without data


def supported_best(D):
    """The best true value of a policy that uses only actions in the data, and is uniform in states without data."""
    seen = D['N'] > 0
    has = seen.any(1)
    P, R = W['P'].copy(), W['R'].copy()
    for s in np.flatnonzero(~has):
        P[s], R[s] = P[s].mean(0), R[s].mean()
    ok = np.where(has[:, None], seen, True)
    return float(np.where(ok, ex.solve(P, R, GAMMA, ok), -9)[START].max())


def offline():
    out = {}
    for name in EPISODES:
        rec = out[name] = dict(tune={}, best={}, runs={})
        cache = [dataset(name, 0, k) for k in range(RUNS)]
        for m, knobs in KNOBS.items():
            means = [float(np.mean([value(ex.offline(D, m, k, GAMMA, g)[1]) for D, g in cache])) for k in knobs]
            rec['tune'][m] = means
            rec['best'][m] = knobs[int(np.argmax(means))]
            print(name, m, np.round(means, 3), rec['best'][m], flush=True)
        for batch in (1, 2):
            R = {}
            for k in range(RUNS):
                D, g = dataset(name, batch, k)
                N, has = D['N'], D['N'].any(1)
                add = lambda key, v: R.setdefault(key, []).append(round(v, 5))
                add('steps', float(N.sum()))
                add('pairs', float((N > 0).sum()))
                add('supported', supported_best(D))
                add('clone', value(np.where(has[:, None], N / np.maximum(N.sum(1, keepdims=True), 1), 0.25)))
                add('mode', value(np.where(has[:, None], np.eye(4)[N.argmax(1)], 0.25)))
                _, pi, V = ex.offline(D, 'naive', 0, GAMMA, g)
                add('naive', value(pi))
                add('claim', float(V[START]))
                _, _, V = ex.offline(D, 'support', 0, GAMMA, g)
                add('claim_support', float(V[START]))
                for m in KNOBS:
                    _, pi, V = ex.offline(D, m, rec['best'][m], GAMMA, g)
                    add(m, value(pi))
            rec['runs'][batch] = R
            print(name, batch, {k: round(float(np.mean(v)), 3) for k, v in R.items()}, flush=True)
    return out


FINE = {'support': [0.02, 0.035, 0.05, 0.07, 0.085, 0.12], 'kl': [0.004, 0.006, 0.01, 0.015, 0.02, 0.05], 'cql': [0.04, 0.055, 0.075, 0.1, 0.14, 0.2],
        'iql': [(t, a) for t in (0.8, 0.9, 0.95) for a in (0.003, 0.01)], 'model': [0.05, 0.075, 0.1, 0.14, 0.17, 0.25]}


def flipped(D, g):
    """The same data with the actions listed in reverse: every argmax then breaks ties the other way."""
    return dict(D, N=D['N'][:, ::-1], P=D['P'][:, ::-1], r=D['r'][:, ::-1]), g[:, ::-1]


def fine():
    """Uniform data only: six more settings per method around its best one, chosen on batch 0, then graded on the new batches 3 and 4."""
    out = dict(knobs={k: [list(x) if isinstance(x, tuple) else x for x in v] for k, v in FINE.items()}, tune={}, best={}, runs={}, flip={})
    cache = [dataset('random', 0, k) for k in range(RUNS)]
    for m, knobs in FINE.items():
        means = [float(np.mean([value(ex.offline(D, m, k, GAMMA, g)[1]) for D, g in cache])) for k in knobs]
        out['tune'][m], out['best'][m] = means, knobs[int(np.argmax(means))]
        print(m, np.round(means, 3), out['best'][m], flush=True)
    for batch in (3, 4):
        R, X = {m: [] for m in FINE}, {m: [] for m in FINE}
        for k in range(RUNS):
            D, g = dataset('random', batch, k)
            D2, g2 = flipped(D, g)
            for m in FINE:
                R[m].append(round(value(ex.offline(D, m, out['best'][m], GAMMA, g)[1]), 5))
                X[m].append(round(value(ex.offline(D2, m, out['best'][m], GAMMA, g2)[1][:, ::-1]), 5))
        out['runs'][batch], out['flip'][batch] = R, X
        print(batch, {m: (round(float(np.mean(R[m])), 3), round(float(np.mean(X[m])), 3)) for m in FINE}, flush=True)
    return out


def imitate():
    P, cost = ex.road()
    out = {}
    for batch in (1, 2):
        R = {'clone': [], 'dagger': [], 'noisy': []}
        for k in range(200):
            for arm in R:
                rng = np.random.default_rng([8, batch, k])
                if arm == 'noisy':                         # the expert drives with the learner's slips and labels every state
                    n, D, pols = 9, ([], []), []
                    drive = 0.9 * np.eye(3)[ex.EXPERT] + 0.1 / 3
                    for _ in range(16):
                        s = ex.WIDE
                        for _ in range(25):
                            D[0].append(s)
                            D[1].append(ex.EXPERT[s])
                            s = rng.choice(n, p=P[s, rng.choice(3, p=drive[s])])
                        pols.append(0.9 * ex.fit(*D, n, 3) + 0.1 / 3)
                else:
                    pols = ex.imitate(P, ex.EXPERT, 25, 16, rng, arm == 'dagger', ex.WIDE, 0.1)
                R[arm].append([round(ex.episode_cost(P, cost, pi, 100), 4) for pi in pols])
        out[batch] = R
        print(batch, {a: np.round(np.mean(v, 0), 2).tolist() for a, v in R.items()}, flush=True)
    return out


MARKS = [0, 10, 25, 50, 100, 200, 400, 800, 1200, 1600]
LRS = [0, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]             # 0: play on with the table as it is
ALPHAS = [0, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]           # 0: no push down, recorded actions only (the limit)
END = np.isin(np.arange(24), W['end'])
PAY = np.zeros(24)
PAY[W['goal']], PAY[W['water']] = 1, -1
CP = W['P'].cumsum(-1)


@numba.njit
def cql_table(C, alpha, floor, V, tol=1e-7, sweeps=2000):
    """The CQL fixed point for the counts C[s, a, s2], started from V. Per state it minimises
        alpha * (log sum_a exp max(Q[a], F) - pib @ Q) + pib @ (Q - y)^2,
    F = -infinity for CQL. With floor: Cal-QL, F[s] = value of the policy that made the data, in the model of the data.
    Pairs without data sink without limit in CQL (Q = -1e9 here) and to F in Cal-QL. For a given L = log sum exp the
    gradient condition is Q + alpha / (2 pib) exp(Q - L) = y + alpha / 2 above F; Newton's method finds Q, then L."""
    n, k = 24, 4
    N = np.zeros((n, k))
    for s in range(n):
        for a in range(k):
            N[s, a] = C[s, a].sum()
    has = N.sum(1) > 0
    P, r, F = np.zeros((n, k, n)), np.zeros((n, k)), np.full(n, -1e9)
    for s in range(n):
        for a in range(k):
            if N[s, a] > 0:
                P[s, a] = C[s, a] / N[s, a]
                r[s, a] = (P[s, a] * PAY).sum()
    if floor:
        A, b = np.eye(n), np.zeros(n)
        for s in range(n):
            if has[s]:
                for a in range(k):
                    A[s] -= GAMMA * N[s, a] / N[s].sum() * P[s, a]
                    b[s] += N[s, a] / N[s].sum() * r[s, a]
        F = np.linalg.solve(A, b)
    Q, V = np.zeros((n, k)), V.copy()
    L = V.copy()
    for _ in range(sweeps):
        gap = 0.0
        for s in range(n):
            if not has[s]:
                continue
            tot = N[s].sum()
            c = np.empty(k)
            for a in range(k):
                c[a] = r[s, a] + GAMMA * (P[s, a] * V).sum() + alpha / 2
            for _ in range(60):
                m, slope = np.empty(k), np.zeros(k)
                for a in range(k):
                    if N[s, a] == 0:
                        m[a] = F[s]
                        continue
                    h = alpha / 2 * tot / N[s, a]
                    if floor and c[a] - h * np.exp(F[s] - L[s]) <= F[s]:     # at or below the floor: no push down
                        Q[s, a] = min(c[a], F[s])
                        m[a] = F[s]
                        continue
                    q = Q[s, a]
                    for _ in range(100):
                        e = h * np.exp(q - L[s])
                        d = (q + e - c[a]) / (1 + e)
                        q -= min(max(d, -2.0), 2.0)
                        if abs(d) < 1e-12:
                            break
                    Q[s, a] = m[a] = q
                    slope[a] = e / (1 + e)
                top = m.max()
                w = np.exp(m - top)
                g = top + np.log(w.sum()) - L[s]
                L[s] += g / (1 - (w * slope).sum() / w.sum())
                if abs(g) < 1e-11:
                    break
            for a in range(k):
                if N[s, a] == 0:
                    Q[s, a] = F[s]
            v = Q[s].max()
            gap = max(gap, abs(v - V[s]))
            V[s] = v
        if gap < tol:
            break
    return Q, V


@numba.njit
def finetune(Q, seed, episodes, marks, C, refit, floor, knob, eps=0.1):
    """Online from a given table, eps-greedy, ties at random. Without refit: Q-learning with step size knob. With refit: the
    new transitions join the counts C, and cql_table is solved with alpha = knob every 10 episodes. Returns the tables at the marks and the mean return."""
    np.random.seed(seed)
    Q, C = Q.copy(), C.copy()
    V = np.zeros(24)
    out, j, total = np.zeros((len(marks), 24, 4)), 0, 0.0
    for e in range(episodes + 1):
        if refit and e % 10 == 0:
            Q, V = cql_table(C, knob, floor, V)
        if j < len(marks) and e == marks[j]:
            out[j] = Q
            j += 1
        if e == episodes:
            break
        s, d = START, 1.0
        for _ in range(60):
            u, x, y = np.random.random(), np.random.random(), np.random.random()
            if u < eps:
                a = int(4 * x)
            else:
                best = np.flatnonzero(Q[s] == Q[s].max())
                a = best[int(len(best) * x)]
            s2 = min((CP[s, a] < y).sum(), 23)
            if refit:
                C[s, a, s2] += 1
            else:
                Q[s, a] += knob * (PAY[s2] + (0.0 if END[s2] else GAMMA * Q[s2].max()) - Q[s, a])
            total += d * PAY[s2]
            d *= GAMMA
            s = s2
            if END[s]:
                break
    return out, total / episodes


def counts(D):
    return D['P'] * D['N'][..., None]


def starts(D, g):
    """The three starting tables for Q-learning. Returns lie in [-1, 1], so a pair that CQL pushed down without limit gets -1."""
    cql = np.maximum(cql_table(counts(D), 0.1, False, np.zeros(24))[0], -1)
    out = dict(scratch=np.zeros((24, 4)), naive=ex.offline(D, 'naive', 0, GAMMA, g)[0], cql=cql)
    for Q in out.values():
        Q[W['end']] = 0
    return out


def go_online(arm, knob, batch, k, D, Q0):
    refit = arm in ('refit', 'calql')
    tables, mean = finetune(Q0['cql' if refit else arm], 1000 * batch + k, MARKS[-1], np.array(MARKS),
                            counts(D), refit, arm == 'calql', float(knob))
    tie = lambda Q: (Q == Q.max(-1, keepdims=True)) / (Q == Q.max(-1, keepdims=True)).sum(-1, keepdims=True)
    return [round(value(tie(Q)), 4) for Q in tables], round(float(mean), 5)


def online():
    """Tuned on batch 0 by the mean return, tested on batches 1 and 2. refit and calql solve CQL and Cal-QL again on old and new data."""
    knobs = dict(scratch=LRS, naive=LRS, cql=LRS, refit=ALPHAS, calql=ALPHAS)
    out = dict(marks=MARKS, knobs=knobs, tune={}, sweep={}, best={}, runs={})
    cache = [(D, starts(D, g)) for D, g in (dataset('detour', 0, k) for k in range(RUNS))]
    for a in knobs:
        res = [[go_online(a, x, 0, k, *cache[k]) for k in range(RUNS)] for x in knobs[a]]
        out['tune'][a] = [float(np.mean([m for _, m in v])) for v in res]
        out['sweep'][a] = [np.mean([c for c, _ in v], 0).round(4).tolist() for v in res]
        out['best'][a] = knobs[a][int(np.argmax(out['tune'][a]))]
        print(a, np.round(out['tune'][a], 4), out['best'][a], flush=True)
        for x, c in zip(knobs[a], out['sweep'][a]):
            print('   ', x, np.round(c, 3), flush=True)
    for batch in (1, 2):
        R = {a: dict(curve=[], mean=[]) for a in knobs}
        for k in range(RUNS):
            D, g = dataset('detour', batch, k)
            Q0 = starts(D, g)
            for a in knobs:
                c, m = go_online(a, out['best'][a], batch, k, D, Q0)
                R[a]['curve'].append(c)
                R[a]['mean'].append(m)
        out['runs'][batch] = R
        for a, v in R.items():
            print(batch, a, np.round(np.mean(v['curve'], 0), 3), round(float(np.mean(v['mean'])), 4), flush=True)
    return out


if __name__ == '__main__':
    t0 = time.time()
    part = sys.argv[1]
    res = dict(imitate=imitate, offline=offline, fine=fine, online=online)[part]()
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data[part] = dict(res, seconds=round(time.time() - t0))
    OUT.write_text(json.dumps(data, separators=(',', ':')) + '\n')
    print('seconds', round(time.time() - t0))
