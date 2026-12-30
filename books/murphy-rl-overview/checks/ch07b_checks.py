"""Every number on the "Hierarchy, Imitation, Offline RL and General RL" page (Sections 7.5 to 7.8) of the Murphy RL companion.

    .venv/bin/python books/murphy-rl-overview/checks/ch07b_checks.py > books/murphy-rl-overview/data/ch07b-checks-2026-12-22.txt

Writes assets/ch07b-data.js (window.CH07B). Seeded and deterministic. The long runs are in ch07b_train.py; this script reads their
saved results and repeats a few of them.
"""
import itertools
import json
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / 'code'))
sys.path.insert(0, str(BOOK / 'checks'))
import ch07b_examples as ex  # noqa: E402
import ch07b_train as tr  # noqa: E402

DATA = {}
RUNS = json.loads(tr.OUT.read_text())
np.set_printoptions(precision=4, suppress=True, linewidth=150)


def section(t):
    print(f'\n== {t}')


def r(x, k=5):
    return np.round(np.asarray(x, float), k).tolist()


def mean_se(x):
    x = np.asarray(x, float)
    return x.mean(0), x.std(0, ddof=1) / len(x) ** 0.5


# ---------------------------------------------------------------- 7.5.1
def options():
    section('7.5.1 options on four rooms')
    P0, g = ex.moves(), 0.9
    n = len(ex.CELLS)
    opts, opts2 = ex.hallway_options(P0, g), ex.hallway_options(P0, g, last=True)
    DATA['rooms'] = dict(map=ex.ROOMS, cells=ex.CELLS, halls=ex.HALLS,
                         opts=[dict(room=o['room'], door=o['door'], pi=o['pi'].tolist(), start=np.flatnonzero(o['start']).tolist()) for o in opts])
    o = opts[0]
    s0 = ex.ID[0, 0]
    print(f'  {n} cells, option 0: room 0 to door {o["door"]}, may start in {int(o["start"].sum())} cells')
    ties = sum((a['pi'][a['start']] != b['pi'][b['start']]).any() for a, b in zip(opts, opts2))
    print(f'  {ties} of 8 options contain ties between equally good moves; both tie rules are run below')
    # one run, seed 0, and the exact distribution of the duration
    rng = np.random.default_rng(0)
    s, path = s0, [s0]
    while o['beta'][s] == 0:
        s = int(rng.choice(n, p=P0[s, o['pi'][s]]))
        path.append(s)
    M, inside = P0[np.arange(n), o['pi']], 1 - o['beta']
    d, dur, exits = np.eye(n)[s0], [], np.zeros(n)
    for _ in range(400):
        d = d @ M
        dur.append((d * o['beta']).sum())
        exits += d * o['beta']
        d = d * inside
    dur = np.array(dur)
    k = np.arange(1, 401)
    N, Wd = ex.ID[ex.HALLS['N']], ex.ID[ex.HALLS['W']]
    Rw, Tw = ex.option_model(P0, np.zeros((n, 4)), o['pi'], o['beta'], g)
    print(f'  one run (seed 0) from the corner: {len(path) - 1} steps, ends in {ex.CELLS[path[-1]]}')
    print(f'  duration: mean {dur @ k:.2f}, shortest {int(k[dur > 0][0])}, most likely {int(k[dur.argmax()])}, P(more than 20 steps) {dur[20:].sum():.3f}')
    print(f'  ends in N with {exits[N]:.4f}, in W with {exits[Wd]:.4f}; T_gamma to N {Tw[s0, N]:.4f}, to W {Tw[s0, Wd]:.4f}, sum {Tw[s0].sum():.4f}')
    assert abs(dur.sum() - 1) < 1e-9 and abs((dur * g ** k).sum() - Tw[s0].sum()) < 1e-10
    elm = g ** (dur @ k)
    print(f'  expected-length model of the same row: gamma^mean = {elm:.4f} against {Tw[s0].sum():.4f}, ratio {elm / Tw[s0].sum():.3f}')
    DATA['one'] = dict(path=path, dur=r(dur[:40]), mean=float(dur @ k), N=float(exits[N]), W=float(exits[Wd]), TN=float(Tw[s0, N]), TW=float(Tw[s0, Wd]),
                       elm=float(elm))
    # planning
    DATA['plan'] = {}
    for name, goal in (('hall', ex.HALLS['E']), ('room', (9, 8))):
        P, R = ex.task(P0, goal)
        gi = ex.ID[goal]
        sets = {'A': ex.primitive_models(P, R, g), 'H': ex.option_models(P, R, g, opts, goal)}
        sets['AH'] = sets['A'] + sets['H']
        sets['H2'] = ex.option_models(P, R, g, opts2, goal)
        rec = DATA['plan'][name] = dict(goal=gi)
        final = {}
        for key, m in sets.items():
            for V0 in (0, 1):
                h = ex.plan(m, n, 500, V0, [gi])
                final[key] = h[-1]
                err = abs(h - h[-1]).max(1)
                first = [int(np.argmax(err < e)) for e in (0.1, 0.01, 0.001)]
                rec[f'{key}{V0}'] = first
                if key in ('A', 'AH'):
                    rec[f'h{key}{V0}'] = [r(h[i], 4) for i in (0, 1, 2, 3, 4, 5, 10, 13, 20, 30, 40)]
                    rec[f'e{key}{V0}'] = r(err[:51], 5)
                print(f'  goal in the {name}: {key:3s} from V = {V0}: sweeps until the error is below 0.1, 0.01, 0.001: {first}; value at the corner {h[-1][s0]:.4f}, mean {np.delete(h[-1], gi).mean():.4f}')
        assert abs(final['A'] - final['AH']).max() < 1e-10 and (final['H'] <= final['A'] + 1e-10).all() and abs(final['H'] - final['H2']).max() < 1e-9
        rec.update(V=r(final['A'], 4), VH=r(final['H'], 4), corner=[float(final['A'][s0]), float(final['H'][s0])])
        ratio = np.delete(final['H'] / np.maximum(final['A'], 1e-12), gi)
        print(f'    options only: value divided by V*, smallest {ratio.min():.3f} at {[c for i, c in enumerate(ex.CELLS) if i != gi][int(ratio.argmin())]}, at the corner {final["H"][s0] / final["A"][s0]:.3f}, largest {ratio.max():.4f}')
        rec['ratio'] = [float(ratio.min()), float(final['H'][s0] / final['A'][s0])]
        cost = {key: sum(int((T[ok] > 0).sum()) for _, T, ok in m) for key, m in sets.items()}
        print(f'    products per sweep (nonzero entries of the models): {cost}')
        rec['cost'] = {k: v for k, v in cost.items() if k in ('A', 'H', 'AH')}
        # from above, an additional option can never help: T_AH V >= T_A V for every V
        hA, hB = ex.plan(sets['A'], n, 60, 1, [gi]), ex.plan(sets['AH'], n, 60, 1, [gi])
        assert (hB >= hA - 1e-12).all()
        hA, hB = ex.plan(sets['A'], n, 60, 0, [gi]), ex.plan(sets['AH'], n, 60, 0, [gi])
        assert (hB >= hA - 1e-12).all()
        assert (abs(hB - final['A']).max(1) <= abs(hA - final['A']).max(1) + 1e-12).all()
    # the whole bill, in products (one stored probability times one number), models included
    inside = [np.flatnonzero(o['start']) for o in opts]
    nz = P0 > 0
    build = 0
    for o, cells in zip(opts, inside):
        gate, room = ex.ID[ex.HALLS[o['door']]], 1 - o['beta']
        def sweeps_until(step, v, tol=1e-3):
            hist = [v]
            for _ in range(200):
                hist.append(step(hist[-1]))
            err = [abs(h - hist[-1]).max() for h in hist]
            return int(np.argmax(np.array(err) < tol))
        k1 = sweeps_until(lambda v: np.where(o['start'], (g * (P0 @ np.where(room > 0, v, 0) + P0[:, :, gate])).max(1), 0), np.zeros(n))
        M = P0[np.arange(n), o['pi']]
        k2 = sweeps_until(lambda v: np.where(o['start'], g * (M @ np.where(room > 0, v, 0) + M[:, gate]), 0), np.zeros(n))
        build += k1 * int(nz[cells].sum()) + 2 * k2 * int(nz[cells, o['pi'][cells]].sum())      # the policy, then two exits
    h = DATA['plan']['hall']
    a, b = h['A0'][1] * h['cost']['A'], h['AH0'][1] * h['cost']['AH']
    print(f'  products to an error of 0.01, hallway goal, V = 0: moves {a}, moves and options {b}; building policies and models to 0.001: {build}; with the build {b + build}; '
          f'goals of this kind until the build pays off: {build / (a - b):.2f}')
    DATA['bill'] = dict(A=a, AH=b, build=build)
    # how often one crossing of the lower right room meets the goal inside it
    goal = ex.ID[9, 8]
    for o in opts:
        if o['start'][goal]:
            b = o['beta'].copy()
            b[goal] = 1
            _, T = ex.option_model(P0, np.zeros((n, 4)), o['pi'], b, 1 - 1e-12)
            other = [ex.ID[ex.HALLS[d]] for d in ex.HALLS if o['start'][ex.ID[ex.HALLS[d]]] and d != o['door']][0]
            print(f'  one crossing of the lower right room to door {o["door"]} meets the cell (9, 8) with chance {T[other, goal]:.3f}')
    # all goals: is A + H ever worse from below, ever better from above?
    faster = []
    for goal in ex.CELLS:
        P, R = ex.task(P0, goal)
        A, H = ex.primitive_models(P, R, g), ex.option_models(P, R, g, opts, goal)
        a, b = (int(np.argmax(abs(h - h[-1]).max(1) < 0.01)) for h in (ex.plan(m, n, 120, 0, [ex.ID[goal]]) for m in (A, A + H)))
        loss = ex.plan(H, n, 300, 0, [ex.ID[goal]])[-1][s0 if goal != (0, 0) else ex.ID[10, 10]] / ex.plan(A, n, 300, 0, [ex.ID[goal]])[-1][s0 if goal != (0, 0) else ex.ID[10, 10]]
        faster.append((a, b, loss, goal in ex.HALLS.values()))
    f = np.array(faster, float)
    print(f'  all 104 goals, from V = 0: sweeps to 0.01 are {f[:, 0].min():.0f} to {f[:, 0].max():.0f} with moves, {f[:, 1].min():.0f} to {f[:, 1].max():.0f} with options added; medians {np.median(f[:, 0]):.0f} and {np.median(f[:, 1]):.0f}')
    print(f'  options only, value from the far corner over V*: hallway goals at least {f[f[:, 3] == 1, 2].min():.3f}; other goals median {np.median(f[f[:, 3] == 0, 2]):.3f}, smallest {f[f[:, 3] == 0, 2].min():.4f}, largest {f[f[:, 3] == 0, 2].max():.3f}')
    DATA['allgoals'] = dict(A=[f[:, 0].min(), f[:, 0].max(), float(np.median(f[:, 0]))], AH=[f[:, 1].min(), f[:, 1].max(), float(np.median(f[:, 1]))])


def corridor():
    section('7.5.1 the model of an option by hand')
    g, p = 0.9, 0.5
    one = g * p / (1 - g * (1 - p))
    print(f'  one cell: x = {one:.4f} = 9/11; three cells: {one ** 3:.4f}; expected-length model gamma^6 = {g ** 6:.4f}; ratio {g ** 6 / one ** 3:.3f}')
    P = np.zeros((4, 1, 4))
    for s in range(3):
        P[s, 0, s], P[s, 0, s + 1] = 0.5, 0.5
    P[3, 0, 3] = 1
    _, T = ex.option_model(P, np.zeros((4, 1)), np.zeros(4, int), np.array([0, 0, 0, 1.0]), g)
    assert abs(T[0, 3] - one ** 3) < 1e-12 and abs(T[1, 3] - one ** 2) < 1e-12
    DATA['corridor'] = dict(x=[one, one ** 2, one ** 3], elm=[g ** 2, g ** 4, g ** 6])


def feudal():
    section('7.5.2 manager and worker')
    rows, cols, mud = 3, 7, {(1, 2), (1, 3), (1, 4)}
    cells = [(a, b) for a in range(rows) for b in range(cols)]

    def dijkstra(goal, price):
        V = {c: -math.inf for c in cells}
        V[goal] = 0
        for _ in range(60):
            for c in cells:
                if c != goal:
                    V[c] = max(-1 - price * ((c[0] + d[0], c[1] + d[1]) in mud) + V[c[0] + d[0], c[1] + d[1]] for d in ex.MOVES.values() if (c[0] + d[0], c[1] + d[1]) in V)
        return V

    def paths(a, b):
        """All shortest paths, and the return that the task gives for each."""
        V, out = dijkstra(b, 0), []

        def walk(c, total):
            if c == b:
                out.append(total)
                return
            for d in ex.MOVES.values():
                e = (c[0] + d[0], c[1] + d[1])
                if e in V and V[e] == V[c] + 1:
                    walk(e, total - 1 - 5 * (e in mud))
        walk(a, 0)
        return out
    start, door = (1, 0), (1, 6)
    flat = dijkstra(door, 5)[start]
    straight = paths(start, door)
    print(f'  best flat return {flat}; worker sent to the door: {straight}; shortest paths {len(straight)}')
    legs = [paths((1, 0), (0, 0)), paths((0, 0), (0, 6)), paths((0, 6), door)]
    print(f'  with the subgoals (0, 0), (0, 6), door: {legs}, sum {sum(x[0] for x in legs)}; every leg has one shortest path: {[len(x) for x in legs]}')
    assert flat == -8 and straight == [-21] and sum(x[0] for x in legs) == -8 and all(len(x) == 1 for x in legs)
    # relabelling: the worker of today, mu(s, g) = clip(g - s, -2, 2); the old one moved 1, then 0, when asked for 4
    mu = lambda s, g: float(np.clip(g - s, -2, 2))
    s, acts = [0, 1], [1, 0]
    ll = {c: -0.5 * sum((a - mu(x, c)) ** 2 for x, a in zip(s, acts)) for c in range(5)}
    print(f'  log likelihood (7.5.2.4, HIRO) of the moves 1, 0 for the goals 0..4: {ll}')
    now = lambda g: (lambda x: x + mu(x, g))(0 + mu(0, g))
    print(f'  where the worker of today gets in two moves when asked for 1 and 4: {now(1)}, {now(4)}')
    assert max(ll, key=ll.get) == 1 and sorted(ll.values())[-2] < 0
    DATA['relabel'] = ll


def bottleneck():
    section('7.5.3 subgoals and skills')
    n = len(ex.CELLS)
    nb = [[ex.ID[r_ + dr, c + dc] for dr, dc in ex.MOVES.values() if (r_ + dr, c + dc) in ex.ID] for r_, c in ex.CELLS]
    B = np.zeros(n)
    for s in range(n):                                     # Brandes (2001)
        order, pred, sig, dist = [], [[] for _ in range(n)], np.zeros(n), np.full(n, -1)
        sig[s], dist[s], q = 1, 0, deque([s])
        while q:
            v = q.popleft()
            order.append(v)
            for w in nb[v]:
                if dist[w] < 0:
                    dist[w] = dist[v] + 1
                    q.append(w)
                if dist[w] == dist[v] + 1:
                    sig[w] += sig[v]
                    pred[w].append(v)
        dep = np.zeros(n)
        for w in reversed(order):
            for v in pred[w]:
                dep[v] += sig[v] / sig[w] * (1 + dep[w])
            if w != s:
                B[w] += dep[w]
    B /= (n - 1) * (n - 2)
    top = np.argsort(-B)
    print('  betweenness, largest:', [(ex.CELLS[i], round(B[i], 3)) for i in top[:10]], f'; median {np.median(B):.3f}')
    halls = {ex.ID[h] for h in ex.HALLS.values()}
    print('  ranks of the four hallways:', sorted(int(np.flatnonzero(top == h)[0]) + 1 for h in halls))
    DATA['between'] = r(B, 4)
    DATA['hallrank'] = sorted(int(np.flatnonzero(top == h)[0]) + 1 for h in halls)
    # mutual information between a skill and where it ends, from the corner cell
    P0 = ex.moves()
    opts = ex.hallway_options(P0, 0.9)
    s0 = ex.ID[0, 0]
    ends = []
    for o in opts[:2]:
        T = ex.option_model(P0, np.zeros((n, 4)), o['pi'], o['beta'], 1.0)[1][s0]
        ends.append(T[[ex.ID[ex.HALLS['N']], ex.ID[ex.HALLS['W']]]])
    E = np.array(ends)
    m = E.mean(0)
    I = sum(0.5 * E[i, j] * math.log2(E[i, j] / m[j]) for i in range(2) for j in range(2))
    print(f'  two skills from the corner end in N, W with {E.round(4).tolist()}: I(z; s_T) = {I:.3f} bits of at most 1')
    DATA['mi'] = dict(ends=r(E, 4), bits=I)


# ---------------------------------------------------------------- 7.6
def cloning():
    section('7.6.1 compounding error')
    eps = 0.01
    curves = {}
    for name, back in (('lost', 0.0), ('knows', 1 - eps)):
        curves[name] = [ex.chain_cost(T, eps, back) for T in range(0, 201)]
    for T in (10, 50, 100, 200):
        closed = T - (1 - eps) * (1 - (1 - eps) ** T) / eps
        assert abs(closed - curves['lost'][T]) < 1e-9
        print(f'  T = {T}: lost {curves["lost"][T]:.2f} (eps T^2/2 = {eps * T * T / 2:.1f}, theorem {eps * T * T:.0f}), knows the way back {curves["knows"][T]:.2f} (eps T = {eps * T:.1f})')
    print(f'  doubling T from 50 to 100 multiplies the cost by {curves["lost"][100] / curves["lost"][50]:.2f} and {curves["knows"][100] / curves["knows"][50]:.2f}; from 5 to 10 by {curves["lost"][10] / curves["lost"][5]:.2f}')
    DATA['chain'] = {k: r(v, 4) for k, v in curves.items()}

    section('7.6.1 and 7.7.4.2 cloning and DAgger on the road')
    P, cost = ex.road()
    E = np.eye(3)[ex.EXPERT]
    know = 0.9 * E + 0.1 / 3
    clone = np.full((9, 3), 1 / 3)
    clone[3:6] = know[3:6]
    d, seen = np.eye(9)[4], np.zeros(9)
    for _ in range(100):
        seen += d
        d = d @ np.einsum('xa,xay->xy', E, P)
    print(f'  the expert visits only {np.flatnonzero(seen > 0) - 4}; its cost in 100 steps {ex.episode_cost(P, cost, E, 100):.3f}')
    for name, pi in (('clone', clone), ('slipping expert', know)):
        occ, m = np.zeros(9), np.eye(9)[4]
        for _ in range(100):
            occ += m
            m = m @ np.einsum('xa,xay->xy', pi, P)
        print(f'  visits in 100 steps, {name}: at -3 and 3 {occ[1] + occ[7]:.3f}, at -4 and 4 {occ[0] + occ[8]:.4f}')
    rows = {}
    for T in (10, 25, 50, 100, 200, 400):
        rows[T] = [ex.episode_cost(P, cost, pi, T) for pi in (clone, know, np.full((9, 3), 1 / 3))]
        print(f'  T = {T}: clone with endless data {rows[T][0]:.3f}, the same learner with all labels {rows[T][1]:.3f}, uniform guess {rows[T][2]:.2f}')
    DATA['road'] = {str(k): r(v, 4) for k, v in rows.items()}
    lab = 0.0
    for name, pi in (('clone', clone), ('all labels', know)):  # training loss under the expert's states and under its own
        dE, dL, le, ll = np.eye(9)[4], np.eye(9)[4], 0, 0
        wrong = 1 - pi[np.arange(9), ex.EXPERT]
        for _ in range(100):
            le += dE @ wrong / 100
            ll += dL @ wrong / 100
            dE, dL = dE @ np.einsum('xa,xay->xy', E, P), dL @ np.einsum('xa,xay->xy', pi, P)
        print(f'  {name}: chance of a wrong action per step under the expert\'s states {le:.4f}, under its own states {ll:.4f}')
        DATA.setdefault('loss', {})[name] = [le, ll]
    # one run, shown in the scene: the first seed of batch 1
    rng = np.random.default_rng([8, 1, 0])
    n, D, driver, show = 9, ([], []), E, []
    for i in range(6):
        s, visits = 4, []
        for _ in range(25):
            visits.append(s)
            D[0].append(s)
            D[1].append(int(ex.EXPERT[s]))
            a = rng.choice(3, p=driver[s])
            s = int(rng.choice(n, p=P[s, a]))
        pi = 0.9 * ex.fit(*D, n, 3) + 0.1 / 3
        driver = pi
        show.append(dict(visits=visits, known=sorted(set(D[0])), cost=round(ex.episode_cost(P, cost, pi, 100), 4)))
    ref = ex.imitate(P, ex.EXPERT, 25, 6, np.random.default_rng([8, 1, 0]), True, 4, 0.1)
    assert abs(ex.episode_cost(P, cost, ref[-1], 100) - show[-1]['cost']) < 1e-3 and abs(show[-1]['cost'] - RUNS['imitate']['1']['dagger'][0][5]) < 2e-4
    print('  one DAgger run (first seed of batch 1):', [(x['known'], x['cost']) for x in show])
    DATA['dagger'] = show
    DATA['imitate'] = {}
    for b in '12':
        R = {k: np.array(v) for k, v in RUNS['imitate'][b].items()}
        DATA['imitate'][b] = {k: dict(m=r(mean_se(v)[0], 4), se=r(mean_se(v)[1], 4)) for k, v in R.items()}
        for i in (0, 1, 3, 7, 15):
            dd = mean_se(R['noisy'][:, i] - R['dagger'][:, i])
            print(f'  batch {b}, {25 * (i + 1)} labels: ' + ', '.join(f'{k} {v[:, i].mean():.2f} ± {mean_se(v)[1][i]:.2f}' for k, v in R.items()) + f'; noisy minus DAgger {dd[0]:+.2f} ± {dd[1]:.2f}')
        print(f'  batch {b}: share of DAgger runs with all nine positions labelled at the end: {(R["dagger"][:, -1] < rows[100][1] + 1e-3).mean():.2f}; clones at their limit after 2 rounds {(abs(R["clone"][:, 1] - rows[100][0]) < 1e-3).mean():.2f}')


def inverse():
    section('7.6.2 many rewards, one expert')
    g, n = 0.9, 5                                          # cells 0..4, cell 4 is the goal and ends the episode

    def optimal(Rfun, jump):
        """Optimal action sets, rewards given as R(s, a, s2). Actions: left, right, and jump from cell 1 to the goal."""
        acts = ['left', 'right'] + (['jump'] if jump else [])
        go = lambda s, a: {'left': max(s - 1, 0), 'right': s + 1, 'jump': 4 if s == 1 else s}[a]
        V = np.zeros(n)
        for _ in range(800):
            Q = [{a: Rfun(s, a, go(s, a)) + g * V[go(s, a)] for a in acts} for s in range(4)]
            V = np.array([max(q.values()) for q in Q] + [0])
        return [sorted(a for a in q if q[a] > max(q.values()) - 1e-9) for q in Q], [{a: round(v, 4) for a, v in q.items()} for q in Q]
    Phi = [0, 3, 1, 2, 0]
    R = {'goal': lambda s, a, t: float(t == 4), 'time': lambda s, a, t: -1.0,
         'shaped': lambda s, a, t: float(t == 4) + g * Phi[t] - Phi[s], 'copy': lambda s, a, t: 0.0 if a == 'right' else -1.0, 'zero': lambda s, a, t: 0.0}
    out = {}
    for name, f in R.items():
        a, qa = optimal(f, False)
        b, qb = optimal(f, True)
        out[name] = dict(old=a, new=b)
        table = [[round(f(s, x, max(s - 1, 0) if x == 'left' else s + 1), 3) for x in ('left', 'right')] for s in range(4)]
        out[name]['r'] = table
        print(f'  {name:7s} rewards (left, right) {table}; optimal {["/".join(x) for x in a]}; with a jump in cell 1: {b[1]}, Q there {qb[1]}')
        assert all('right' in x for x in a)
    assert out['goal']['new'][1] == ['jump'] == out['shaped']['new'][1] == out['time']['new'][1] and out['copy']['new'][1] == ['right'] and len(out['zero']['new'][1]) == 3
    DATA['irl'] = out

    section('7.6.2 maximum entropy on a road map')
    paths = ex.routes()
    toll = {('S', 'up'): 0, ('S', 'down'): 1, ('A', 'up'): 1, ('A', 'down'): 0, ('B', 'up'): 0, ('B', 'down'): 1, ('C', 'on'): 0}
    F = np.array([[len(p), sum(toll[x] for x in p)] for p in paths], float)
    demo = np.array([5, 3, 1, 1.0])
    pe = demo / demo.sum()
    print('  routes', [''.join(s for s, _ in p) + 'G' for p in paths], 'features (roads, tolls)', F.tolist(), 'expert average', pe @ F)
    trace = []
    for k in (0, 1, 10, 100, 20000):
        th, p = ex.maxent_irl(F, pe @ F, steps=max(k, 1), lr=0.5) if k else (np.zeros(2), np.full(4, 0.25))
        q = np.exp(F @ th)
        q /= q.sum()
        trace.append(dict(k=k, th=r(th, 4), p=r(q, 4), f=r(q @ F, 4)))
        print(f'  after {k} steps: theta {th.round(3)}, routes {q.round(3)}, features {(q @ F).round(3)}, loss {-(pe @ F) @ th + math.log(np.exp(F @ th).sum()):.4f}')
    assert abs(q @ F - pe @ F).max() < 1e-6
    DATA['maxent'] = dict(F=F.tolist(), pe=pe.tolist(), fe=r(pe @ F), trace=trace)
    # the sampled partition function
    e = np.exp(F @ th)
    Z = e.sum()
    print(f'  Z = {Z:.4f}, log Z = {math.log(Z):.4f}')
    DATA['Z'] = dict(logZ=math.log(Z), est=[])
    for qn, q0 in (('uniform', np.full(4, 0.25)), ('fitted', 0.8 * e / Z + 0.05)):
        for N in (1, 2, 4, 8):
            mz = ml = 0.0
            for combo in itertools.combinations_with_replacement(range(4), N):
                cnt = np.bincount(combo, minlength=4)
                prob = math.factorial(N) / math.prod(math.factorial(int(c)) for c in cnt) * np.prod(q0 ** cnt)
                est = (cnt * e / q0).sum() / N
                mz += prob * est
                ml += prob * math.log(est)
            assert abs(mz - Z) < 1e-9
            DATA['Z']['est'].append([qn, N, ml - math.log(Z)])
            print(f'  {qn} proposal, {N} samples: E[Z estimate] = {mz:.4f}, E[log of it] - log Z = {ml - math.log(Z):+.4f}')
    # with chance, (7.44) without the dynamics is not the model of an optimal soft agent
    p_luck = 0.1
    w = {'sure': math.exp(1), 'win': math.exp(3), 'lose': math.exp(0)}
    print(f'  a sure 1, or a bet that wins 3 with chance {p_luck}: (7.44) read as a distribution over outcomes gives the winning bet {w["win"] / sum(w.values()):.3f}; '
          f'with the chances inside, {p_luck * w["win"] / (w["sure"] + p_luck * w["win"] + 0.9):.3f}')


def divergence():
    section('7.6.3 directions of the divergence')
    x = np.arange(-1000, 1001) / 100
    bump = lambda m, s: np.exp(-0.5 * ((x - m) / s) ** 2) / np.exp(-0.5 * ((x - m) / s) ** 2).sum()
    p = 0.5 * bump(-2, 0.5) + 0.5 * bump(2, 0.5)
    tree = abs(x) < 0.7

    def kl(a, b):
        ok = a > 0
        return float((a[ok] * (np.log(a[ok]) - np.log(np.maximum(b[ok], 1e-300)))).sum())

    def js(a, b):
        m = (a + b) / 2
        return 0.5 * kl(a, m) + 0.5 * kl(b, m)
    best = {}
    for name, f in (('forward', lambda q: kl(p, q)), ('reverse', lambda q: kl(q, p)), ('js', lambda q: js(p, q))):
        grid = [(f(bump(m, s)), m, s) for m in np.arange(-3, 3.01, 0.1) for s in np.arange(0.2, 3.01, 0.1)]
        v, m, s = min(grid, key=lambda t: (round(t[0], 9), -t[1]))
        ties = [(round(a[1], 2), round(a[2], 2)) for a in grid if a[0] < v + 1e-9]
        v, m, s = min((f(bump(m2, s2)), m2, s2) for m2 in np.arange(m - 0.1, m + 0.101, 0.02) for s2 in np.arange(s - 0.1, s + 0.101, 0.02))
        q = bump(m, s)
        best[name] = dict(m=round(m, 2), s=round(s, 2), v=v, tree=float(q[tree].sum()), forward=kl(p, q), reverse=kl(q, p), js=js(p, q))
        print(f'  {name}: mean {m:.2f}, width {s:.2f}, divergence {v:.4f}, steers into the tree with {q[tree].sum():.4f}; best on the coarse grid {ties}')
    assert abs(best['forward']['s'] - math.sqrt(4.25)) < 0.02 and best['forward']['m'] == 0      # moment matching
    print(f'  the expert itself hits the tree with {p[tree].sum():.5f}; log 2 = {math.log(2):.4f}')
    for apart in (2.0, 1.0, 0.75, 0.5, 0.25):                                    # the two habits moved together
        p2 = 0.5 * bump(-apart, 0.5) + 0.5 * bump(apart, 0.5)
        v, m, s = min(((kl(bump(m, s), p2), abs(m), s) for m in np.arange(0, 3.01, 0.05) for s in np.arange(0.2, 1.5, 0.05)))
        print(f'  reverse KL, habits at ±{apart}: best mean ±{m:.2f}, width {s:.2f}')
    DATA['div'] = dict(best=best, expert=float(p[tree].sum()))
    # the variational form (7.46) for Jensen-Shannon in its GAN form and for forward KL
    q = bump(0.5, 1.2)
    f = lambda u: u * np.log(u)
    T = 1 + np.log(p / q)                                  # f'(p / q); f*(t) = exp(t - 1)
    tight = p @ T - q @ np.exp(T - 1)
    print(f'  (7.46) for f(u) = u log u: with the best critic {tight:.6f}, the divergence {kl(p, q):.6f}')
    assert abs(tight - kl(p, q)) < 1e-9
    rng = np.random.default_rng(0)
    worst = max(p @ t - q @ np.exp(t - 1) for t in (T + rng.normal(0, 0.3, len(x)) for _ in range(200)))
    assert worst < tight
    dstar = p / (p + q)
    gan = p @ np.log(dstar) + q @ np.log(1 - dstar)
    print(f'  GAN form with D = p / (p + q): {gan:.6f} = 2 JS - log 4 = {2 * js(p, q) - math.log(4):.6f}')
    assert abs(gan - 2 * js(p, q) + math.log(4)) < 1e-9


# ---------------------------------------------------------------- 7.7
def offline():
    section('7.7 offline RL on the river')
    W, g = tr.W, tr.GAMMA
    Q = ex.solve(W['P'], W['R'], g)
    V = Q.max(1)
    s0 = W['start']
    B = tr.behaviours()
    vals = {k: tr.value(b) for k, b in B.items()}
    gap = np.sort(Q, 1)
    print(f'  V*(start) = {V[s0]:.4f}; behaviours {({k: round(v, 4) for k, v in vals.items()})}; smallest gap between the two best actions {np.delete(gap[:, -1] - gap[:, -2], W["end"]).min():.4f}')
    DATA['river'] = dict(V=r(V, 4), pi=Q.argmax(1).tolist(), behaviour=vals, vstar=float(V[s0]))
    # one data set: the first of batch 1 for the detour
    D, guess = tr.dataset('detour', 1, 0)
    N, seen = D['N'], D['N'] > 0
    has = seen.any(1)
    Qn, pin, Vn = ex.offline(D, 'naive', 0, g, guess)
    Qs, pis, Vs = ex.offline(D, 'support', 0, g, guess)
    print(f'  first data set of batch 1, detour: {int(N.sum())} moves, {int(seen.sum())} of 76 pairs seen, {int((N == 1).sum())} of them once, cells without data {[W["cells"][s] for s in np.flatnonzero(~has) if s not in W["end"]]}')
    print(f'  naive: claims {Vn[s0]:.3f}, truth {tr.value(pin):.3f}; within the data: claims {Vs[s0]:.3f}, truth {tr.value(pis):.3f}; clone (most frequent) {tr.value(np.where(has[:, None], np.eye(4)[N.argmax(1)], 0.25)):.3f}')
    un = [s for s in range(24) if has[s] and not seen[s, Qn[s].argmax()]]
    print(f'  cells where the naive policy picks a pair without data: {[W["cells"][s] for s in un]}; at the start N = {N[s0]}, Q = {Qn[s0].round(3)}, seen {seen[s0]}')
    print(f'  largest guess among pairs without data {guess[~seen & has[:, None]].max():.3f}')
    DATA['set'] = dict(N=N.astype(int).tolist(), guess=r(guess, 3), Qn=r(Qn, 3), Vn=r(Vn, 3), pin=np.where(has, Qn.argmax(1), -1).tolist(), tn=tr.value(pin), Vs=r(Vs, 3),
                       ts=tr.value(pis), pis=np.where(has, Qs.argmax(1), -1).tolist(), un=un, has=has.tolist())
    out = DATA['offline'] = {}
    keys = ['supported', 'mode', 'clone', 'naive', 'support', 'kl', 'cql', 'iql', 'model']
    for name, rec in RUNS['offline'].items():
        if name == 'seconds':
            continue
        out[name] = dict(best=rec['best'], tune=rec['tune'], rows={})
        print(f'  {name}: tuned {rec["best"]}; tuning means {({k: np.round(v, 3).tolist() for k, v in rec["tune"].items()})}')
        for k in keys:
            row = []
            for b in '12':
                v = np.array(rec['runs'][b][k])
                m, se = mean_se(v)
                dm, ds = mean_se(v - np.array(rec['runs'][b]['mode']))
                row.append([r(m, 4), r(se, 4), r(dm, 4), r(ds, 4), float((v < 0).mean())])
            out[name]['rows'][k] = row
            print(f'    {k:9s} ' + '   '.join(f'{x[0]:+.3f} ± {x[1]:.3f} (minus most frequent {x[2]:+.3f} ± {x[3]:.3f}; share below zero {x[4]:.2f})' for x in row))
        for k in ('steps', 'pairs', 'claim', 'claim_support'):
            out[name][k] = [float(np.mean(rec['runs'][b][k])) for b in '12']
            print(f'    {k}: {np.round(out[name][k], 3)}')
        if name == 'random':
            for a, b2 in (('iql', 'cql'), ('iql', 'support'), ('iql', 'naive'), ('iql', 'kl'), ('iql', 'model'), ('cql', 'naive')):
                print(f'    paired {a} minus {b2}: ' + ', '.join('{:+.3f} ± {:.3f}'.format(*mean_se(np.array(rec['runs'][b][a]) - np.array(rec['runs'][b][b2]))) for b in '12'))
    F = RUNS['fine']
    print(f'  finer tuning on the uniform data: settings {F["knobs"]}, chosen {F["best"]}')
    print(f'    tuning means {({k: np.round(v, 3).tolist() for k, v in F["tune"].items()})}')
    DATA['fine'] = dict(best=F['best'], rows={})
    for m in tr.FINE:
        DATA['fine']['rows'][m] = [[*map(float, mean_se(F['runs'][b][m]))] for b in '34']
        print(f'    {m:8s} ' + '   '.join(f'batch {b}: {np.mean(F["runs"][b][m]):+.3f} ± {mean_se(F["runs"][b][m])[1]:.3f}, ties broken the other way {np.mean(F["flip"][b][m]):+.3f}' for b in '34'))
    for m in ('support', 'kl', 'cql', 'model'):
        print(f'    paired iql minus {m}: ' + ', '.join('{:+.3f} ± {:.3f}'.format(*mean_se(np.array(F['runs'][b]['iql']) - np.array(F['runs'][b][m]))) for b in '34'))
    # ties in the counts of the most frequent move, and in the values, on all three data sets
    for name in tr.EPISODES:
        first, last = {}, {}
        for k in range(tr.RUNS):
            D, gu = tr.dataset(name, 1, k)
            D2, g2 = tr.flipped(D, gu)
            N, h2 = D['N'], D['N'].any(1)
            first.setdefault('mode', []).append(tr.value(np.where(h2[:, None], np.eye(4)[N.argmax(1)], 0.25)))
            last.setdefault('mode', []).append(tr.value(np.where(h2[:, None], np.eye(4)[3 - N[:, ::-1].argmax(1)], 0.25)))
            for m in ('naive', 'support', 'cql', 'model'):
                kn = RUNS['offline'][name]['best'].get(m, 0)
                first.setdefault(m, []).append(tr.value(ex.offline(D, m, kn, g, gu)[1]))
                last.setdefault(m, []).append(tr.value(ex.offline(D2, m, kn, g, g2)[1][:, ::-1]))
        print(f'  ties, {name}, batch 1: first of equals, last of equals: ' + ', '.join(f'{m} {np.mean(first[m]):+.3f} {np.mean(last[m]):+.3f}' for m in first))
        DATA['offline'][name]['ties'] = {m: [float(np.mean(first[m])), float(np.mean(last[m]))] for m in first}
    D, gu = tr.dataset('random', 2, 3)                      # repeat a few saved runs
    for m in tr.KNOBS:
        k = RUNS['offline']['random']['best'][m]
        k = tuple(k) if isinstance(k, list) else k
        assert abs(tr.value(ex.offline(D, m, k, g, gu)[1]) - RUNS['offline']['random']['runs']['2'][m][3]) < 2e-5


def one_state():
    section('7.7.1 one state, every family')
    y, N, guess = np.array([0.40, 0.50, 0.70]), np.array([14, 5, 1]), 0.9
    b = N / N.sum()
    out = {}
    a = 0.1
    w = b * np.exp((y - y.max()) / a)
    out['kl'] = dict(V=float(y.max() + a * math.log(w.sum())), pi=r(w / w.sum(), 4))
    Q = ex.cql_state(y, b, a)
    mu = np.exp(Q) / np.exp(Q).sum()
    out['cql'] = dict(Q=r(Q, 4), mu=r(mu, 4))
    out['iql'] = {str(t): ex.expectile(y, b, t) for t in (0.5, 0.7, 0.9, 0.99)}
    out['model'] = r(y - 0.4 / np.sqrt(N), 4)
    out['mean'] = float(b @ y)
    for k, v in out.items():
        print(f'  {k}: {v}')
    v = out['iql']['0.9']
    print(f'  balance at 0.9: up {0.9 * (b * np.maximum(y - v, 0)).sum():.5f}, down {0.1 * (b * np.maximum(v - y, 0)).sum():.5f}')
    DATA['state'] = out
    # expectile of 0 and 1
    print('  expectiles of a fair 0 or 1:', [(t, round(ex.expectile([0, 1], [0.5, 0.5], t), 4)) for t in (0.5, 0.7, 0.9, 0.99)])
    # large tau tends to the largest value in the data
    print('  expectile at 0.999, 0.99999:', round(ex.expectile(y, b, 0.999), 4), round(ex.expectile(y, b, 0.99999), 4))
    # (7.58) with a prior that is not uniform
    Q3, rho = np.array([1.0, 0.0, 2.0]), np.array([0.6, 0.3, 0.1])
    right = rho * np.exp(Q3)
    right = right / right.sum()
    printed = (rho * np.exp(Q3) / np.exp(Q3).sum())
    print(f'  (7.58): E_mu[Q] with Z = sum rho exp Q: {right @ Q3:.4f}; as printed {printed @ Q3:.4f} (weights add up to {printed.sum():.4f}); uniform prior: {np.exp(Q3) @ Q3 / np.exp(Q3).sum():.4f} against {np.exp(Q3) @ Q3 / np.exp(Q3).sum() / 3:.4f}')
    m = np.exp(Q3) / np.exp(Q3).sum()
    ent = -(m * np.log(m)).sum()
    print(f'  (7.59): log sum exp {math.log(np.exp(Q3).sum()):.4f} = E_mu[Q] {m @ Q3:.4f} + entropy {ent:.4f}')
    assert abs(math.log(np.exp(Q3).sum()) - m @ Q3 - ent) < 1e-12


def pessimism():
    section('7.7.2 when the penalised model gives a lower bound')
    W, g = tr.W, tr.GAMMA
    rng = np.random.default_rng(5)
    D, _ = tr.dataset('random', 1, 0)
    N = D['N']
    Ph = np.where((N > 0)[..., None], D['P'], np.eye(24)[:, None, :])     # a pair without data: the model says "stay"
    u = abs(Ph - W['P']).sum(-1)                                          # the true error, known here only because we own the world
    c = 1 / (1 - g)                                                       # the largest |value| is at most r_max / (1 - gamma)
    bad = {}
    for scale in (1.0, 0.1, 0.01, 0.0):
        lam = g * c * scale
        viol, gaps = 0, []
        for _ in range(1000):
            pi = rng.dirichlet(np.full(4, 0.3), 24)
            truth = ex.evaluate(W['P'], W['R'], pi, g)[W['start']]
            model = ex.evaluate(Ph, W['R'] - lam * u, pi, g)[W['start']]
            viol += model > truth + 1e-9
            gaps.append(truth - model)
        bad[scale] = viol
        print(f'  lambda = {lam:.2f} ({scale} of gamma c): {viol} of 1,000 random policies are overrated; mean gap truth minus model {np.mean(gaps):.2f}')
    assert bad[1.0] == 0 and bad[0.0] > 0
    DATA['mopo'] = {str(k): int(v) for k, v in bad.items()}


def luck():
    section('7.7.3 conditioning on the return')
    # one decision: a sure 5, or a bet that pays 10 with chance 0.2
    p = 0.2
    paths = [(0.5, [('s', 'safe', 5)]), (0.5 * p, [('s', 'bet', 10)]), (0.5 * (1 - p), [('s', 'bet', 0)])]
    T = ex.clone_given_return(paths, lambda s, a, g: g)
    truth = {'safe': 5.0, 'bet': 10 * p}
    for goal in (10, 5, 0):
        pol = T['s', goal]
        print(f'  ask for {goal}: {pol}, earns {sum(q * truth[a] for a, q in pol.items()):.1f}')
    avg = {'safe': 5.0, 'bet': 10 * p}
    T2 = ex.clone_given_return(paths, lambda s, a, g: avg[a])
    print('  labels replaced by the average return of the action:', T2)
    # two steps, both with chance
    states = {}
    P2 = []
    for a1 in ('safe', 'bet'):
        for r1, q1 in ([(5, 1.0)] if a1 == 'safe' else [(10, p), (0, 1 - p)]):
            for a2 in ('safe', 'bet'):
                for r2, q2 in ([(5, 1.0)] if a2 == 'safe' else [(10, p), (0, 1 - p)]):
                    P2.append((0.25 * q1 * q2, [('one', a1, r1), ('two', a2, r2)]))
    T3 = ex.clone_given_return(P2, lambda s, a, g: g)

    def run(goal):
        tot = 0
        for a1, q in T3['one', goal].items():
            for r1, q1 in ([(5, 1.0)] if a1 == 'safe' else [(10, p), (0, 1 - p)]):
                pol = T3.get(('two', goal - r1))
                tot += q * q1 * (r1 + (sum(x * truth[a] for a, x in pol.items()) if pol else 0.5 * 5 + 0.5 * 2))
        return tot
    for goal in (20, 15, 10, 5):
        print(f'  two steps, ask for {goal}: first action {({a: round(float(x), 3) for a, x in T3["one", goal].items()})}, earns {run(goal):.2f} (safe twice earns 10); an unseen return to go is answered with even odds')
    DATA['luck2'] = {str(k): [T3['one', k].get('bet', 0), run(k)] for k in (20, 15, 10, 5)}
    # stitching: the data hold a good start with a bad end, and a bad start with a good end
    st = [(0.5, [('A', 'on', 0), ('M', 'low', 1)]), (0.5, [('B', 'on', 0), ('M', 'high', 5)])]
    T4 = ex.clone_given_return(st, lambda s, a, g: g)
    print('  stitching: return-conditioned table', T4, '; dynamic programming on the same data: V(M) = 5, V(A) = 5; from A the data hold only the return 1')
    assert T4['A', 1] == {'on': 1.0} and ('A', 5) not in T4 and T4['M', 5] == {'high': 1.0}


def online():
    section('7.7.4 from offline to online')
    O = RUNS['online']
    n = O['marks'][-1]
    DATA['online'] = dict(marks=O['marks'], best=O['best'], knobs=O['knobs'], tune={a: r(v, 4) for a, v in O['tune'].items()}, sweep=O['sweep']['cql'], runs={})
    for a, v in O['tune'].items():
        print(f'  tuning {a:8s} mean return over {n} episodes, 100 data sets: ' + ', '.join(f'{x}: {m:.4f}' for x, m in zip(O['knobs'][a], v)) + f'; chosen {O["best"][a]}')
    for a in ('cql', 'refit', 'calql'):
        for x, c in zip(O['knobs'][a], O['sweep'][a]):
            print(f'  {a:6s} {x:<7} greedy value at {O["marks"]}: {np.round(c, 3)}')
    print('  largest gap between Cal-QL and CQL at the same alpha, tuning:', max(abs(a - b) for a, b in zip(O['tune']['refit'], O['tune']['calql'])).__round__(4))
    for b in '12':
        rec = DATA['online']['runs'][b] = {}
        for a, v in O['runs'][b].items():
            m, se = mean_se(v['curve'])
            mm, ms = mean_se(v['mean'])
            rec[a] = dict(m=r(m, 4), se=r(se, 4), mean=[float(mm), float(ms)])
            print(f'  batch {b} {a:8s} greedy value: {m.round(3)}; largest se {se.max():.3f}, last {se[-1]:.4f}; mean return {mm:.3f} ± {ms:.3f}')
        for a, c in (('naive', 'scratch'), ('cql', 'naive'), ('refit', 'cql'), ('calql', 'cql'), ('calql', 'refit')):
            d = [mean_se(np.array(O['runs'][b][a][k]) - np.array(O['runs'][b][c][k])) for k in ('mean', 'curve')]
            print(f'    paired, {a} minus {c}: mean return {d[0][0]:+.4f} ± {d[0][1]:.4f}, last greedy value {d[1][0][-1]:+.4f} ± {d[1][1][-1]:.4f}')
    # repeat a few of the saved runs, and test the solver: CQL against the code on the page, Cal-QL against its loss at other tables
    rng = np.random.default_rng(0)
    for k in range(3):
        D, g = tr.dataset('detour', 1, k)
        Q0 = tr.starts(D, g)
        for a in O['best']:
            assert tr.go_online(a, O['best'][a], 1, k, D, Q0)[1] == O['runs']['1'][a]['mean'][k]
        seen, C, al, y = D['N'] > 0, tr.counts(D), 0.1, None
        Qc = tr.cql_table(C, al, False, np.zeros(24))[0]
        assert np.abs(Qc - ex.offline(D, 'cql', al, tr.GAMMA, g)[0])[seen].max() < 1e-4
        Q, V = tr.cql_table(C, al, True, np.zeros(24))
        pib = D['N'] / np.maximum(D['N'].sum(1, keepdims=True), 1)
        y = D['r'] + tr.GAMMA * D['P'] @ V
        F = np.linalg.solve(np.eye(24) - tr.GAMMA * np.einsum('sa,sat->st', pib, D['P']), (pib * D['r']).sum(1))[:, None]
        loss = lambda Q: al * (np.log(np.exp(np.maximum(Q, F)).sum(1)) - (pib * Q).sum(1)) + (pib * (Q - y) ** 2).sum(1)
        has = seen.any(1)
        low = min((loss(Q + e * rng.normal(size=Q.shape)) - loss(Q))[has].min() for e in (1e-3, 1e-2, 0.1, 1) for _ in range(200))
        assert low > -1e-12 and (Q >= F - 1e-12)[has].any(1).all()
        print(f'  data set {k}: saved runs repeated; solver agrees; no nearby or distant table has a lower Cal-QL loss (smallest rise {low:.1e}); pairs at the floor {int((Q <= F + 1e-9)[has].sum())} of {4 * int(has.sum())}')


# ---------------------------------------------------------------- 7.8
def general():
    section('7.8 expectimax over three programs')
    closed = lambda acts: ('light', 0.0 if acts[-1] == 'press' else 0.3)
    opened = lambda acts: ('light', 1.0 if acts[-1] == 'press' else 0.3)
    trap = lambda acts: ('dark', 0.0) if 'press' in acts else ('light', 0.3)
    A = ['stay', 'press']
    two = [(2.0 ** -3, closed), (2.0 ** -6, opened)]
    out = {'two': [], 'trap': []}
    for m in range(1, 9):
        v = ex.aixi(two, [], m, A)
        t = ex.aixi(two + [(2.0 ** -1, trap)], [], m, A)
        out['two'].append([v['stay'], v['press']])
        out['trap'].append([t['stay'], t['press']])
        print(f'  horizon {m}: closed and open: stay {v["stay"]:.4f}, press {v["press"]:.4f}   with the short trap: stay {t["stay"]:.4f}, press {t["press"]:.4f}')
    hand = lambda m: m / 9 + 8 / 9 * 0.3 * (m - 1)
    assert all(abs(out['two'][m - 1][1] - hand(m)) < 1e-12 for m in range(1, 9))
    after = ex.aixi(two, [('press', ('light', 0.0))], 5, A)
    good = ex.aixi(two, [('press', ('light', 1.0))], 5, A)
    print(f'  after a press that paid 0, horizon 5: {after}; after one that paid 1: {good}')
    z = 0.5 + 0.125 + 1 / 64
    print(f'  posterior of the trap {0.5 / z:.4f}, closed {0.125 / z:.4f}, open {1 / 64 / z:.4f}; after 100 steps of staying unchanged, since all three predict the same')
    h = [('stay', ('light', 0.3))] * 100
    late = ex.aixi(two + [(2.0 ** -1, trap)], h, 104, A)
    print(f'  after 100 steps of staying, 4 to go: {late}')
    x = {k: v for k, v in zip(('stay', 'press'), (0.3, 1 / 64 / z + 0))}
    print(f'  per step in the long run: stay 0.3; press at most {(1 / 64 + 0.125 * 0.3) / z:.4f}, so no horizon makes it press')
    assert all(t[0] > t[1] for t in out['trap'])
    DATA['aixi'] = dict(out, post=[0.5 / z, 0.125 / z, 1 / 64 / z])


# ---------------------------------------------------------------- boxes and self-checks
def boxes():
    section('slips: numbers for the boxes')
    g = 0.9
    # (7.40): an option started at t = 7 that lasts 5 steps, rewards 1, next value 2
    right = sum(g ** k for k in range(5)) + g ** 5 * 2
    printed = sum(g ** (tp - 7) for tp in range(7, 5 + 1)) + g ** (5 - 7) * 2
    end = sum(g ** (tp - 7) for tp in range(7, 12 + 1)) + g ** (12 - 7) * 2
    print(f'  (7.40) for t = 7, five steps paying 1, next value 2: right {right:.4f}; tau read as duration {printed:.4f}; tau read as the end time {end:.4f} (one reward too many)')
    # (7.39): the factor gamma^(t + i)
    print(f'  (7.39) with gamma^(t + i): the value of a constant reward 1 at t = 0 is {1 / (1 - g):.1f}, at t = 10 {g ** 10 / (1 - g):.2f}')


def self_checks():
    section('self-checks')
    g = 0.9
    fixed, rand = g ** 3, 0.5 * (g + g ** 5)
    print(f'  1: E[gamma^tau] {rand:.4f} for a duration of 1 or 5, gamma^3 = {fixed:.4f}; prize 1.01 after three sure steps {1.01 * fixed:.4f}')
    print(f'  1: value of a reward of 1 per step: duration 3: {1 + g + g ** 2:.4f}')
    e, T = 0.02, 50
    lost = ex.chain_cost(T, e, 0)
    print(f'  2: eps {e}, T {T}: lost {lost:.3f}, bound sum {e * T * (T + 1) / 2:.2f}, T^2 eps {T * T * e:.0f}, back at once {ex.chain_cost(T, e, 1 - e):.3f}, back in 4 steps {ex.chain_cost(T, e, 0.25):.3f} (4 eps T = {4 * e * T:.1f})')
    # 3: the bug
    def quick(rng): return [0.8], 2
    def slow(rng): return [0.0] * 5, 1
    def take(rng): return [1.0], 2
    Q = ex.learn_options_as_written([{'quick': quick, 'slow': slow}, {'take': take}, {}], 2, g, np.random.default_rng(0))
    print(f'  3: as written {({k: round(float(v), 4) for k, v in Q[0].items()})}; right: quick 0.8, slow {g ** 5:.4f}; loss {0.8 - g ** 5:.4f} per choice')
    # 3(c): from s, a and b take one step to x and y. x has one option of 5 steps to a state worth 1, y one of 1 step to a state worth 0.8 / 0.9
    # states 3 and 4 stand for the worths
    chain = [{'a': lambda rng: ([0.0], 1), 'b': lambda rng: ([0.0], 2)}, {'o': lambda rng: ([0.0] * 5, 3)}, {'o': lambda rng: ([0.0], 4)}, {'end': lambda rng: ([1.0], 5)}, {'end': lambda rng: ([0.8 / g], 5)}, {}]
    Q = ex.learn_options_as_written(chain, 5, g, np.random.default_rng(1))
    right = dict(a=g * g ** 5, b=g * g * 0.8 / g)
    print(f'  3(c): options from s take one step each: as written {({k: round(float(v), 3) for k, v in Q[0].items()})}, right {({k: round(v, 3) for k, v in right.items()})}')
    assert Q[0]['a'] > Q[0]['b'] and right['a'] < right['b']
    # every option takes 5 steps: one to a state worth 0.8, or two in a row to a state worth 1
    same = [{'near': lambda rng: ([0.0] * 5, 2), 'far': lambda rng: ([0.0] * 5, 1)}, {'o': lambda rng: ([0.0] * 5, 3)}, {'end': lambda rng: ([0.8], 4)}, {'end': lambda rng: ([1.0], 4)}, {}]
    Q = ex.learn_options_as_written(same, 4, g, np.random.default_rng(1))
    right = dict(near=g ** 5 * 0.8, far=g ** 10)
    print(f'  3(c): every option takes 5 steps: as written {({k: round(float(v), 3) for k, v in Q[0].items()})}, right {({k: round(v, 3) for k, v in right.items()})}')
    assert Q[0]['far'] > Q[0]['near'] and right['far'] < right['near']
    # 4: expectile over targets
    for tau in (0.5, 0.9, 0.99):
        lucky = ex.expectile([0, 1], [0.8, 0.2], tau)
        print(f'  4: tau {tau}: expectile over the targets of the bet {lucky:.4f} against its mean 0.2; over the two actions 0.5 and 0.2 (even data) {ex.expectile([0.5, 0.2], [0.5, 0.5], tau):.4f}')
        both = ex.expectile([0.5, 0, 1], [0.5, 0.4, 0.1], tau)
        print(f'      one network on all targets, both actions: {both:.4f}')
    et = 0.5 * g + 0.5 * g ** 5
    print(f'  1: reward of 1 per step, duration 1 or 5: {0.5 + 0.5 * sum(g ** k for k in range(5)):.3f} = (1 - E[gamma^tau]) / (1 - gamma) = {(1 - et) / (1 - g):.3f}')
    p10, safe, bet = 0.5 * 0.2 / (0.5 * 0.2 + 0.5 * 0.05), 0.05 * 10 + 0.95 * 5, 2.0
    print(f'  5: safe is worth {safe:.2f}; share 0.5: copying earns {0.5 * safe + 0.5 * bet:.3f}, asking for 10 earns {p10 * bet + (1 - p10) * safe:.3f}')
    # 5: the threshold
    for c in (0.5, 0.9, 0.99):
        p = 0.2
        print(f'  5: share of the bet in the data {1 - c:.2f}: asked for the top, the clone still bets always; top return noisy (safe pays 10 with chance 0.05): P(bet | 10) = {(1 - c) * p / ((1 - c) * p + c * 0.05):.4f}')


if __name__ == '__main__':
    options()
    corridor()
    feudal()
    bottleneck()
    cloning()
    inverse()
    divergence()
    offline()
    one_state()
    pessimism()
    luck()
    online()
    general()
    boxes()
    self_checks()
    out = BOOK / 'assets' / 'ch07b-data.js'
    out.write_text('/* Written by checks/ch07b_checks.py. Do not edit by hand. */\nwindow.CH07B = ' + json.dumps(DATA, separators=(',', ':')) + ';\n')
    print('\nall assertions passed')
