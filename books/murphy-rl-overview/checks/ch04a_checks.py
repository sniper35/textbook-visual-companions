"""Every number on the "Planning with a Model" page (Chapter 4, Sections 4.1 to 4.3) of the Murphy RL companion.

    .venv/bin/python books/murphy-rl-overview/checks/ch04a_checks.py > books/murphy-rl-overview/data/ch04a-checks-2026-12-22.txt

Writes assets/ch04a-data.js (window.CH04A) for the scenes and widgets. Seeded and deterministic; under a minute on a laptop.
The repeated random runs come from data/ch04a-runs-2026-12-22.json, written by checks/ch04a_train.py; a few are rerun here.
One model call = one next state, with its reward, obtained from a state and an action.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

BOOK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BOOK / 'code'), str(BOOK / 'checks')]
import ch04a_examples as ex  # noqa: E402
import ch04a_train as tr  # noqa: E402

DATA = {}
FILE = json.loads(tr.OUT.read_text())
RUNS = FILE['runs']


def section(title):
    print(f'\n== {title}')


def r(x, k=6):
    return np.round(np.asarray(x, float), k).tolist()


def se(x):
    x = np.asarray(x, float)
    return x.std(ddof=1) / len(x) ** 0.5


def runs(name, *args):
    """The two batches of one experiment as an array [batch, run, number]."""
    return np.array(RUNS[f'{name}|' + '|'.join(map(str, args))])


def ms(x):
    return f'{np.mean(x):.4g} (se {se(x):.2g})'


# ---------------------------------------------------------------- 4.1
def two_ways():
    section('4.1 background planning against decision-time planning: an open W x W grid, goal in the centre, no chance, model known')
    out = {}
    for W in (11, 21, 31, 41):
        g = (W // 2, W // 2)
        dist = np.abs(np.arange(W)[:, None] - g[0]) + np.abs(np.arange(W)[None] - g[1])
        V, sweeps = np.zeros((W, W)), 0
        while True:                                          # value iteration until nothing changes
            X = np.pad(V, 1, mode='edge')
            T = np.stack([X[:-2, 1:-1], X[2:, 1:-1], X[1:-1, :-2], X[1:-1, 2:]])
            D = np.pad(dist, 1, mode='edge')
            hit = np.stack([D[:-2, 1:-1], D[2:, 1:-1], D[1:-1, :-2], D[1:-1, 2:]]) == 0
            U = np.where(dist == 0, 0, (hit + 0.95 * T).max(0))
            sweeps += 1
            if np.array_equal(U, V):
                break
            V = U
        assert np.allclose(V[dist > 0], 0.95 ** (dist[dist > 0] - 1)) and sweeps == dist.max() + 1
        back = 4 * W * W * sweeps
        per = {}
        for D0 in range(1, W // 2 + 1):
            s, calls = (g[0], g[1] - D0), []                 # start D0 cells to the left of the goal
            while s != g:
                a, c = ex.local_search(W, g, s)
                calls.append(c)
                s = (s[0] + (-1, 1, 0, 0)[a], s[1] + (0, 0, -1, 1)[a])
            assert len(calls) == D0
            ask = set()                                      # the different questions of a whole episode
            for x in range(g[1] - D0, g[1]):
                ask |= {(i, j) for i in range(W) for j in range(W) if abs(i - g[0]) + abs(j - x) < g[1] - x}
            assert 4 * len(ask) == calls[0]                  # all of them belong to the first search
            per[D0] = calls
        out[W] = {'back': back, 'sweeps': sweeps, 'per': per}
        print(f'  W = {W}: value iteration {sweeps} sweeps, 4 x {W * W} x {sweeps} = {back} calls; decision time from distance {W // 2}: {per[W // 2]}, sum {sum(per[W // 2])}; ratio {back / sum(per[W // 2]):.1f} episodes')
    q = out[21]['per'][8]
    print(f'  W = 21, distance 8: calls per move {q}, sum {sum(q)}; value iteration {out[21]["back"]}; ratio {out[21]["back"] / sum(q):.2f} episodes')
    DATA['two'] = {str(W): {'back': v['back'], 'sweeps': v['sweeps'], 'store': 4 * W * W, 'per': [v['per'][d] for d in sorted(v['per'])]} for W, v in out.items()}
    print(f'  W = 21 with stored answers: the table asks {4 * 21 * 21} different questions, {4 * 21 * 21 / sum(q):.2f} episodes of a search without a store; a search with a store asks {q[0]} from this start')


def agent():
    section('Algorithm 12 with its switches: the maze with 30 % random moves, 3,000 real steps, 30 seeds, step size 0.1; loss = V* - V of the greedy policy at the start')
    env = ex.Maze(slip=0.3)
    P, R = ex.maze_mdp(env)
    Vs = ex.optimal(P, R, 0.95)[env.start]
    print(f'  V*(start) = {Vs:.4f}, shortest path without slips {ex.shortest(env)}, free cells {sum(not w for row in env.wall for w in row)}')
    DATA['agent'] = {'V': Vs, 'rows': []}
    for name, kw in (('real data only, no replay', {}), ('replay 4', dict(replay=4)), ('imagine 4 x 1 step', dict(imagine=4)), ('imagine 1 x 4 steps', dict(imagine=1, T=4)), ('replay 2, imagine 2 x 1', dict(replay=2, imagine=2))):
        two = []
        for batch in (1, 2):
            loss = []
            for k in range(30):
                Q, model, calls = ex.mbrl_agent(env, np.zeros((env.n, 4)), 3000, np.random.default_rng(10_000 * batch + k), eta=0.1, **kw)
                loss.append(Vs - ex.evaluate(P, R, 0.95, np.eye(4)[Q.argmax(1)])[env.start])
            two.append(loss)
        print(f'  {name:26s}: loss {ms(two[0])}, second batch {ms(two[1])}; both {ms(np.concatenate(two))}; model calls {calls}')
        DATA['agent']['rows'].append([name, float(np.mean(two)), se(np.concatenate(two)), calls])


# ---------------------------------------------------------------- 4.2.1
def tree():
    section('4.2.1.1 forward search on three states and two actions, depth 2, gamma = 1')
    P, R = ex.gamble()
    v, a, calls = ex.forward_search(P, R, 1.0, np.zeros(3), 0, 2)
    V1 = R.max(1)
    q = R[0] + P[0] @ V1
    path = R[0] + V1.max()
    print(f'  values at depth 1 {V1}; Q of the root {q.round(4)}; best path from each action {path}; model calls {calls}, by table 2 sweeps x 3 x 2 x 3 = 36')
    assert a == 1 and path.argmax() == 0 and np.isclose(v, q.max())
    print(f'  chance that the best path happens: {P[0, 0, 2]}')
    for d in (1, 2, 3, 4, 5, 6):
        n = sum(6 ** k for k in range(1, d + 1))
        if d < 6:
            assert ex.forward_search(P, R, 1.0, np.zeros(3), 0, d)[2] == n
        print(f'    depth {d}: tree {n} calls, table {18 * d}')
    DATA['tree'] = {'V1': r(V1), 'q': r(q), 'path': r(path)}

    section('4.2.1.2 and 4.2.1.3 cutting the tree: a random MDP with 8 states and 3 actions, gamma = 0.9, depth 4')
    rng = np.random.default_rng(3)
    P, R = rng.dirichlet(np.full(8, 0.5), (8, 3)), rng.random((8, 3))
    Vs = ex.optimal(P, R, 0.9)
    Qs = R + 0.9 * P @ Vs
    low = ex.evaluate(P, R, 0.9, np.eye(3)[R.argmax(1)])     # a true lower bound: the policy that takes the largest next reward
    v, a, calls = ex.forward_search(P, R, 0.9, low, 0, 4)
    print(f'  V* - lower bound: from {(Vs - low).min():.3f} to {(Vs - low).max():.3f}; V* at the root {Vs[0]:.4f}, Q* there {Qs[0].round(4)}')
    print(f'  forward search with the lower bound at the leaves: value {v:.4f}, action {a}, {calls} calls (sum of 24^k = {sum(24 ** k for k in range(1, 5))})')
    DATA['cut'] = {'full': calls, 'bb': []}
    for slack in (0.0, 0.1, 0.3, 1.0):
        bv, ba, bc = ex.branch_and_bound(P, R, 0.9, low, Qs + slack, 0, 4)
        assert np.isclose(bv, v) and ba == a
        DATA['cut']['bb'].append([slack, bc])
        print(f'  branch and bound, upper bound Q* + {slack}: same value and action, {bc} calls')
    for m in (1, 3):
        o = [[ex.sparse_sampling(P, R, 0.9, low, 0, 4, m, np.random.default_rng(b * 1000 + k)) for k in range(100)] for b in (1, 2)]
        val = np.array([[x[0] for x in z] for z in o])
        print(f'  sparse sampling, m = {m}: {o[0][0][2]} calls; right action in {np.mean([x[1] == a for x in o[0]]):.2f} and {np.mean([x[1] == a for x in o[1]]):.2f} of 100 runs each; value {ms(val.ravel())}, exact {v:.3f}')


def horizon():
    section('4.2.1 receding horizon control in a corridor: 10 cells, left door pays 1, right door 4, slip 0.1, gamma 0.9')
    P, R = ex.corridor()
    V = ex.optimal(P, R, 0.9)
    V0 = ex.evaluate(P, R, 0.9, np.full((11, 2), 0.5))
    print(f'  V* {V[:10].round(3)}')
    print(f'  value of the random policy {V0[:10].round(3)}; largest error {np.abs(V - V0).max():.4f}')
    one = np.full((11, 2), 0) + [1.0, 0]
    print(f'  always left {ex.evaluate(P, R, 0.9, one)[:10].round(3)}')
    DATA['rhc'] = {'V': r(V[:10]), 'V0': r(V0[:10]), 'leaf': {}}
    for name, leaf in (('zero', 0 * V), ('random', V0), ('star', V)):
        rows = []
        for d in range(1, 15):
            pi, _ = ex.receding_horizon_policy(P, R, 0.9, leaf, d)
            loss = np.maximum(0, V - ex.evaluate(P, R, 0.9, pi))[:10]
            assert loss.max() <= 2 * 0.9 ** d / 0.1 * np.abs(leaf - V).max() + 1e-9          # the bound of the text
            rows.append([''.join('L' if p[0] > 0.9 else 'R' if p[1] > 0.9 else '=' for p in pi[:10]), float(loss.max()), float(loss.mean())])
            print(f'  leaf {name:6s} d = {d:2d}: {rows[-1][0]}  largest loss {loss.max():.3f} (cell {loss.argmax() + 1}), mean loss {loss.mean():.3f}')
        DATA['rhc']['leaf'][name] = [[a, round(b, 5), round(c, 5)] for a, b, c in rows]
    worst = lambda pi: (V - ex.evaluate(P, R, 0.9, pi))[:10].max()
    for rule, p in (('a coin', [0.5, 0.5]), ('left', [1, 0]), ('right', [0, 1])):
        out = []
        for d in range(1, 8):
            pi, _ = ex.receding_horizon_policy(P, R, 0.9, 0 * V, d)
            pi[pi[:, 0] == 0.5] = p
            out.append(round(float(worst(pi)), 3))
        print(f'  zero leaves, ties go to {rule}: largest loss for d = 1 to 7 {out}')
    saw = 0.6 * np.array([1, -1] * 5 + [0])
    out = [ex.receding_horizon_policy(P, R, 0.9, V + saw, d)[0] for d in (1, 2, 3, 4)]
    assert not any((pi[:10, 0] == 0.5).any() for pi in out)
    print(f'  leaves V* + 0.6 in odd and - 0.6 in even cells, no ties: largest loss for d = 1 to 4 {[round(abs(float(worst(pi))), 3) for pi in out]}')
    eps = np.abs(V - V0).max()
    print(f'  bound 2 gamma^d / (1 - gamma) max|leaf - V*| for the random policy at d = 1: {2 * 0.9 / 0.1 * eps:.1f}; for zero leaves at d = 5: {2 * 0.9 ** 5 / 0.1 * V.max():.1f}')


# ---------------------------------------------------------------- 4.2.2
def trace(root, sims, seed):
    """mcts() once more, keeping the path, the playout and its result."""
    G, rng, N, Q, log = tr.GAME, np.random.default_rng(seed), {}, {}, []
    for _ in range(sims):
        s, path = root, []
        while G.result[s] is None and s in N:
            i = ex.uct(Q[s], N[s], None, 1.0)
            path.append((s, i))
            s = G.kids[s][i]
        new, u = s, None
        if G.result[s] is None:
            N[s], Q[s] = [0] * len(G.kids[s]), [0.0] * len(G.kids[s])
            sign, line = 1, []
            while G.result[s] is None:
                s, sign = G.kids[s][int(rng.random() * len(G.kids[s]))], -sign
                line.append(s)
            u = sign * G.result[s]
        else:
            u, line = G.result[s], []
        leaf = u
        for b, i in reversed(path):
            u = -u
            N[b][i] += 1
            Q[b][i] += (u - Q[b][i]) / N[b][i]
        log.append({'moves': [G.moves[b][i] for b, i in path], 'leaf': new, 'end': line[-1] if line else new, 'u': leaf, 'N': list(N[root]), 'Q': r(Q[root], 4)})
    return log


def search():
    section('4.2.2 Monte Carlo tree search on tic-tac-toe')
    G, val = tr.GAME, tr.MM

    def random_value(b, memo={}):
        if b not in memo:
            memo[b] = G.result[b] if G.result[b] is not None else -sum(random_value(k) for k in G.kids[b]) / len(G.kids[b])
        return memo[b]

    def nodes(b, memo={}):
        if b not in memo:
            memo[b] = sum(1 + nodes(k) for k in G.kids[b])
        return memo[b]

    def alphabeta(b, lo, hi, n):
        if G.result[b] is not None:
            return G.result[b]
        for k in G.kids[b]:
            n[0] += 1
            lo = max(lo, -alphabeta(k, -hi, -lo, n))
            if lo >= hi:
                break
        return lo
    print(f'  distinct positions {len(G.kids)}, moves in the full tree from the empty board {nodes("." * 9)}')
    DATA['game'] = {}
    for name, root in (('fork', tr.FORK), ('corner', tr.CORNER)):
        n = [0]
        assert alphabeta(root, -1, 1, n) == val[root]
        merged, stack = set(), [root]
        while stack:
            b = stack.pop()
            if b not in merged:
                merged.add(b)
                stack += G.kids[b]
        table = sum(len(G.kids[b]) for b in merged)
        ex_, rv = [-val[k] for k in G.kids[root]], [-random_value(k) for k in G.kids[root]]
        print(f'  {name} {root}: moves {G.moves[root]}, minimax {ex_}, mean result of random play {np.round(rv, 3).tolist()}')
        print(f'    full tree {nodes(root)} calls, alpha-beta {n[0]}, one table of {len(merged)} positions {table}')
        conv = []
        for k in tr.SIMS:
            q = runs('mcts', root, 'uct', k)
            conv.append([k, *[float(q[:, :, j].mean()) for j in (0, 1, 2, 3)], float(q[0, :, 0].mean()), float(q[1, :, 0].mean())])
            print(f'    UCT, {k:4d} simulations: most visited move is right (ties share the point) in {q[0, :, 0].mean():.3f} and {q[1, :, 0].mean():.3f} of 200 runs; share of its visits {ms(q[:, :, 1].ravel())}; Q of it {q[:, :, 3].mean():.3f}; model calls {q[:, :, 2].mean():.0f}')
        DATA['game'][name] = {'root': root, 'moves': G.moves[root], 'minimax': ex_, 'random': r(rv, 4), 'tree': nodes(root), 'ab': n[0], 'table': table, 'conv': r(conv, 4)}
    for arm in ('flat', 'good', 'bad'):
        out = []
        for k in tr.SIMS:
            q = runs('mcts', tr.FORK, arm, k)
            out.append([k, *[float(q[:, :, j].mean()) for j in (0, 1, 2, 3)], float(q[0, :, 0].mean()), float(q[1, :, 0].mean())])
            print(f'    PUCT, prior {arm:4s}, {k:4d} simulations: right in {q[0, :, 0].mean():.3f} and {q[1, :, 0].mean():.3f}; share {ms(q[:, :, 1].ravel())}; calls {q[:, :, 2].mean():.0f}')
        DATA['game'][arm] = r(out, 4)

    print('  the run of Scenes 5 and 6: seed 0')
    log = trace(tr.FORK, 3000, 0)
    N, Q, _ = ex.mcts(G, tr.FORK, 3000, np.random.default_rng(0))
    assert log[-1]['N'] == N and np.allclose(log[-1]['Q'], Q, atol=1e-4)
    for k in range(12):
        q = log[k]
        print(f'    simulation {k + 1:2d}: moves {q["moves"]}, new node {q["leaf"]}, result {q["u"]} for its player ({q["end"]}); root N {q["N"]}, Q {np.round(q["Q"], 3).tolist()}')
    marks = [10, 30, 100, 300, 1000, 3000]
    for k in marks:
        print(f'    after {k} simulations: N {log[k - 1]["N"]}, Q {np.round(log[k - 1]["Q"], 3).tolist()}')
    n7, q7 = log[6]['N'], log[6]['Q']
    s = [q + math.sqrt(math.log(sum(n7)) / n) for q, n in zip(q7, n7)]
    print(f'    UCT scores after 7 simulations: {np.round(s, 3).tolist()}')
    # the first time a move leads, by visits
    lead = [int(np.argmax(q['N'])) for q in log[7:]]
    last = max(i for i, a in enumerate(lead) if a != 2) + 8
    print(f'    the move 5 is the most visited one from simulation {last + 1} on')
    DATA['trace'] = {'log': log[:12], 'marks': [[k, log[k - 1]['N'], log[k - 1]['Q']] for k in marks], 'uct': r(s, 4), 'settled': last + 1}

    # (4.2) by hand, temperature
    p = np.array([3, 1])
    for t in (1, 0.5):
        print(f'  visits (3, 1), temperature {t}: as printed {((p / 4) ** (1 / t)).round(4)} (sum {((p / 4) ** (1 / t)).sum():.4f}), normalised {(p ** (1 / t) / (p ** (1 / t)).sum()).round(4)}')

    section('4.2.2.1 self-play with a table in place of the network, 25 simulations a move')
    q = runs('selfplay')
    DATA['selfplay'] = []
    for j, g in enumerate((0, 100, 300, 1000, 3000, 10000)):
        x, o = (q[:, :, j, i] >= 0 for i in (0, 1))
        print(f'  after {g:5d} games ({q[:, :, j, 2].mean():.0f} model calls): the greedy table, without search, cannot be beaten as X in {x[0].mean():.2f} and {x[1].mean():.2f}, as O in {o[0].mean():.2f} and {o[1].mean():.2f} of 30 runs')
        DATA['selfplay'].append([g, float(q[:, :, j, 2].mean()), *r([x.mean(), o.mean(), x[0].mean(), x[1].mean(), o[0].mean(), o[1].mean()], 3)])


    # one net, seen at the fork position: before, the search it is trained on, and after
    rng = np.random.default_rng(0)
    net, G = ex.TableNet(tr.GAME), tr.GAME
    look = lambda k: ex.mcts(G, tr.FORK, k + 1, rng, ex.puct, 1.5, net.value, net.policy)
    snap = []
    done = 0
    for g in (0, 1000, 3000):
        ex.self_play(G, net, g - done, 25, rng)
        done = g
        N, Q, calls = look(25)
        snap.append({'games': g, 'pi': r(net.policy(tr.FORK), 4), 'v': net.V[net.key[tr.FORK][0]], 'N': N, 'Q': r(Q, 4), 'calls': calls})
        print(f'  seed 0 after {g} games, position {tr.FORK}: policy {np.round(snap[-1]["pi"], 3).tolist()}, value {snap[-1]["v"]:.3f}; search of 25 with this net: N {N}, Q {np.round(Q, 3).tolist()}, {calls} calls')
    DATA['snap'] = snap
    nets = []
    for k in range(20):
        g = np.random.default_rng(500 + k)
        nets.append(ex.TableNet(G))
        ex.self_play(G, nets[-1], 1000, 25, g)
    DATA['netsearch'] = []
    for k in (10, 30, 100):
        o = [ex.mcts(G, tr.FORK, k, None, ex.puct, 1.0, n.value, n.policy) for n in nets]
        right, share, calls = np.mean([(x[0][2] == max(x[0])) / x[0].count(max(x[0])) for x in o]), np.mean([x[0][2] / sum(x[0]) for x in o]), np.mean([x[2] for x in o])
        DATA['netsearch'].append([k, float(right), float(share), float(calls)])
        print(f'  PUCT with prior and value from 20 nets after 1,000 games: {k} simulations, right in {right:.2f}, share {share:.3f}, calls {calls:.0f} ({calls / k:.2f} a simulation)')


def muzero():
    section('4.2.2.2 which parts of the MuZero loss (4.5), (4.6) train the latent dynamics M^z')
    import torch
    torch.manual_seed(0)
    lin = lambda a, b: torch.nn.Linear(a, b, dtype=torch.float64)
    e, Mz, Mr, v, pi = lin(4, 8), lin(10, 8), lin(10, 1), lin(8, 1), lin(8, 2)
    o, act = torch.randn(3, 32, 4, dtype=torch.float64), torch.nn.functional.one_hot(torch.randint(0, 2, (3, 32)), 2).double()
    tv, tr_, tp = torch.randn(3, 32, 1, dtype=torch.float64), torch.randn(3, 32, 1, dtype=torch.float64), torch.rand(3, 32, 1, dtype=torch.float64)
    norms = {}
    for K in (1, 2, 3):
        z, loss = torch.tanh(e(o[0])), 0
        for k in range(K):
            lp = torch.log_softmax(pi(z), -1)
            za = torch.cat([z, act[k]], -1)
            loss = loss + ((tv[k] - v(z)) ** 2).mean() - (torch.cat([tp[k], 1 - tp[k]], -1) * lp).sum(-1).mean() + ((tr_[k] - Mr(za)) ** 2).mean()
            z = torch.tanh(Mz(za))
        for m in (e, Mz, Mr, v, pi):
            m.zero_grad()
        loss.backward()
        g = lambda m: 0.0 if m.weight.grad is None else float(m.weight.grad.norm())
        norms[K] = [g(m) for m in (e, Mz, Mr, v, pi)]
        print(f'  loss summed over {K} step(s): gradient norms encoder {norms[K][0]:.3f}, M^z {norms[K][1]:.3f}, M^r {norms[K][2]:.3f}, value {norms[K][3]:.3f}, policy {norms[K][4]:.3f}')
    assert norms[1][1] == 0 and norms[2][1] > 0.01
    trunk, zh, rh = lin(10, 8), lin(8, 8), lin(8, 1)         # one step again, next vector and reward from one shared layer
    ((tr_[0] - rh(torch.tanh(trunk(torch.cat([torch.tanh(e(o[0])), act[0]], -1))))) ** 2).mean().backward()
    print(f'  one step, with a layer shared by next vector and reward: gradient norm of the shared layer {float(trunk.weight.grad.norm()):.3f}, of the part for the next vector {zh.weight.grad} (never used)')
    DATA['muzero'] = {str(k): r(v) for k, v in norms.items()}


# ---------------------------------------------------------------- 4.2.3 and 4.2.4
def cart():
    section('4.2.4 the cart: LQR, horizon, terminal value')
    S = ex.riccati(400, np.eye(2))[0][0]
    A, B = np.array([[1, ex.DT], [0, 1]]), np.array([0, ex.DT])
    J = tr.S0 @ S @ tr.S0
    K = ex.riccati(1, S)[1][0]
    print(f'  S = {S.round(4).tolist()}, gain K = {K.round(4)}, best cost from (2, 0) {J:.4f}, first action {-K @ tr.S0:.4f}')
    DATA['cart'] = {'S': r(S), 'K': r(K), 'J': J, 'runs': {}, 'loss': []}

    def follow(K, n=40):
        s, xs, acts = tr.S0, [tr.S0.tolist()], []
        for _ in range(n):
            a = -K @ s
            _, s = ex.cart(s, a)
            xs.append(s.tolist())
            acts.append(float(a))
        return xs, acts
    for d in list(range(1, 11)) + [16, 30]:
        row = [d]
        for name, T in (('zero', np.zeros((2, 2))), ('S', S)):
            Kd = ex.riccati(d, T)[1][0]
            M = A - np.outer(B, Kd)
            rho = max(abs(np.linalg.eigvals(M)))
            if rho < 1 - 1e-6:
                C = np.diag([ex.COST_Q, ex.COST_V]) + ex.COST_A * np.outer(Kd, Kd)
                X = np.linalg.solve(np.eye(4) - np.kron(M.T, M.T), C.ravel()).reshape(2, 2)
                loss = tr.S0 @ X @ tr.S0 - J
            else:
                loss = math.inf
            row += [None if math.isinf(loss) else float(loss)]
            print(f'  horizon {d:2d}, terminal value {name:4s}: gain {Kd.round(3)}, spectral radius {rho:.3f}, cost above the optimum {loss:.4f}')
            if name == 'zero' and d in (2, 3, 4, 6):
                xs, _ = follow(Kd)
                DATA['cart']['runs'][str(d)] = r(np.array(xs)[:, 0], 4)
        DATA['cart']['loss'].append(row)
        assert abs(row[2]) < 1e-6
    xs, acts = follow(K)
    DATA['cart']['runs']['best'], DATA['cart']['act'] = r(np.array(xs)[:, 0], 4), r(acts[:12], 4)

    section('4.2.3 sequential Monte Carlo for the cart: ten moves, policy N(0, 2^2), V = -s\'Ss')
    for eta in (100.0, 10.0, 1.0, 0.1, 0.01):
        m, C = ex.soft_plan(tr.S0, 2.0, 10, S, eta)
        print(f'  temperature {eta}: exact first action {m[0]:.4f}, standard deviation {C[0, 0] ** 0.5:.4f}')
    smc = {}
    for eta in (1.0, 0.1):
        m = ex.soft_plan(tr.S0, 2.0, 10, S, eta)[0][0]
        for N in (50, 200, 1000):
            cell = []
            for res in (0, 1):
                q = runs('smc', res, N, eta)
                e2 = (q[:, :, 0] - m) ** 2
                rms = np.sqrt(e2.mean(1))
                cell += [float(np.sqrt(e2.mean())), float(np.median(q[:, :, 1]))]
                print(f'  eta {eta}, N = {N:4d}, {"resampling" if res else "one weight per plan"}: RMS error of the first action {rms[0]:.3f} and {rms[1]:.3f} (400 runs each); mean {q[:, :, 0].mean():.3f}, exact {m:.3f}; median effective sample size at the end {np.median(q[:, :, 1]):.1f}')
            smc[f'{eta}|{N}'] = cell
    N, eta, sig = 60, 1.0, 2.0
    # one run for Scene 10: the same draws as smc_rhc with seed 0
    rng = np.random.default_rng(0)
    s, logw, first = np.tile(tr.S0, (N, 1)), np.zeros(N), None
    hist, speed = [[2.0] * N], [[0.0] * N]
    steps, Vf = [], lambda s: -np.einsum('ni,ij,nj->n', s, S, s)
    for j in range(10):
        a = sig * rng.normal(size=N)
        first = a if first is None else first
        rew, s2 = ex.cart(s, a)
        logw = logw + (rew + Vf(s2) - Vf(s)) / eta
        s = s2
        hist.append(s[:, 0].tolist())
        speed.append(s[:, 1].tolist())
        w = np.exp(logw - logw.max())
        w /= w.sum()
        ess = 1 / (w ** 2).sum()
        rec = {'x': r(hist, 3), 'v': r(speed, 3), 'w': r(w, 5), 'first': r(first, 3), 'ess': float(ess), 'mean': float(w @ first), 'res': bool(ess < N / 2)}
        steps.append(rec)
        if rec['res']:
            keep = rng.choice(N, N, p=w)
            s, first, logw = s[keep], first[keep], np.zeros(N)
            hist, speed = ([[h[i] for i in keep] for h in z] for z in (hist, speed))
            w = np.full(N, 1 / N)
            rec.update(x2=r(hist, 3), v2=r(speed, 3), first2=r(first, 3), left=len(set(np.round(first, 9))))
        print(f'    run of Scene 10, move {j + 1}: effective sample size {ess:.1f} of {N}{", resample, " + str(rec["left"]) + " different first actions left" if rec["res"] else ""}; mean first action {w @ first:.3f}')
    f, w2 = ex.smc_rhc(tr.S0, sig, N, 10, S, eta, np.random.default_rng(0))
    assert np.allclose(f, first) and np.allclose(w2, w)
    m, C = ex.soft_plan(tr.S0, sig, 10, S, eta)
    f0, w0 = ex.smc_rhc(tr.S0, sig, N, 10, S, eta, np.random.default_rng(0), resample=False)
    print(f'    the same number of plans weighted once at the end: effective sample size {1 / (w0 ** 2).sum():.2f}, mean {w0 @ f0:.3f}; exact {m[0]:.3f}')
    keep_steps = [0, 1, 2, 3, 9]
    DATA['smc'] = {'steps': [dict(steps[j], move=j + 1) for j in keep_steps], 'end': {'first': r(first, 3), 'mean': float(w @ first), 'x': r(hist, 3), 'v': r(speed, 3)}, 'm': m[0], 'sd': C[0, 0] ** 0.5, 'err': smc, 'ess0': float(1 / (w0 ** 2).sum()), 'mean0': float(w0 @ f0)}

    # Algorithm 16 as printed, with the repairs of the box: line numbers of the survey
    def algorithm16(t, d, N, rng, start=None, w0=None):
        n, st, wt, xs = range(N), {}, {}, [[] for _ in range(N)]
        st[t] = [tr.S0 for _ in n]                                                       # 2
        wt[t - 1 if w0 is None else w0] = [1.0] * N                                      # 3, repaired: w_{t-1}
        for j in range(t if start is None else start, t + d):                            # 4, repaired: t to t + d - 1
            act = {i: float(z) for i, z in zip(n, 2.0 * rng.normal(size=N))}             # 5
            st[j + 1] = [ex.cart(st[j][i], act[i])[1] for i in n]                        # 6
            rw = [ex.cart(st[j][i], act[i])[0] for i in n]                               # 7
            for i in n:
                xs[i] = xs[i] + [act[i]]                                                 # 8
            A = [rw[i] - st[j + 1][i] @ S @ st[j + 1][i] + st[j][i] @ S @ st[j][i] for i in n]   # 9, repaired: s_{j+1}
            wt[j] = [wt[j - 1][i] * math.exp(A[i] / 1.0) for i in n]                     # 10, repaired: A_j
            tot = sum(wt[j])
            if tot ** 2 / sum(v * v for v in wt[j]) < N / 2:                             # 11
                pick = rng.choice(N, N, p=np.array(wt[j]) / tot)                         # 12, repaired: w_j, and s_{j+1} goes along
                xs, st[j + 1] = [xs[i] for i in pick], [st[j + 1][i] for i in pick]
                wt[j] = [1.0] * N                                                        # 13
        last = np.array(wt[t + d - 1])
        return np.array([x[0] for x in xs]), last / last.sum()                           # 14 to 16, after the loop
    for seed in range(5):
        a1, w1 = algorithm16(3, 10, 60, np.random.default_rng(seed))
        a2, w2_ = ex.smc_rhc(tr.S0, 2.0, 60, 10, S, 1.0, np.random.default_rng(seed))
        assert np.allclose(a1, a2) and np.allclose(w1, w2_)
    for name, kw in (('loop from t + 1 as printed', dict(start=4)), ('line 3 as printed, w_t = 1', dict(w0=3))):
        try:
            algorithm16(3, 10, 60, np.random.default_rng(0), **kw)
            raise AssertionError(name)
        except KeyError as err:
            print(f'    Algorithm 16 with {name} (t = 3): index {err} is asked for and does not exist')
    print('    Algorithm 16 with all repairs, 5 seeds: the same first actions and weights as smc_rhc')

    section('4.2.4.4 to 4.2.4.6 the plan of two moves: shooting, CEM and MPPI')
    H2, f0 = ex.soft_plan(tr.S0, 1e6, 2, S, 1e-6)[0], None
    probe = lambda p: ex.score(tr.S0, np.atleast_2d(np.asarray(p, float)), S)
    best = H2
    hess = -np.array([[probe(best + np.eye(2)[i] + np.eye(2)[j])[0] - probe(best + np.eye(2)[i])[0] - probe(best + np.eye(2)[j])[0] + probe(best)[0] for j in (0, 1)] for i in (0, 1)])
    print(f'  best plan {best.round(4)}, cost {-probe(best)[0]:.4f}; cost above it = half (a - a*) H (a - a*), H = {hess.round(4).tolist()}')
    assert np.isclose(-probe(best)[0], J)
    above = lambda p: float(probe(best)[0] - probe(p)[0])
    N = 100
    rng = np.random.default_rng(0)
    plans = 2.0 * rng.normal(size=(N, 2))
    g = probe(plans)
    bst = plans[g.argmax()]
    print(f'  shooting, {N} plans, seed 0: best sample {bst.round(3)}, {above(bst):.3f} above the optimum; plan 0 costs {above([0, 0]):.3f} more than the optimum')
    lam, mp = 1.0, {}
    w = np.exp((g - g.max()) / lam)
    w /= w.sum()
    mp1 = w @ plans
    soft = ex.soft_plan(tr.S0, 2.0, 2, S, lam)[0]
    print(f'  MPPI on the same plans, lambda 1: weighted mean {mp1.round(3)}, {above(mp1):.3f} above; effective sample size {1 / (w ** 2).sum():.1f}; its limit for many samples {soft.round(3)}, {above(soft):.3f} above')
    mu, sd, rng, rounds = np.zeros(2), np.full(2, 2.0), np.random.default_rng(0), []
    for k in range(5):
        pl = mu + sd * rng.normal(size=(20, 2))
        top = np.argsort(-probe(pl))[:2]
        mu, sd = pl[top].mean(0), pl[top].std(0) + 1e-3
        rounds.append({'p': r(pl, 3), 'top': top.tolist(), 'mu': r(mu, 4), 'sd': r(sd, 4), 'above': above(mu)})
        print(f'  CEM round {k + 1}, 20 plans, best 2 kept: mean {mu.round(3)}, spread {sd.round(3)}, {above(mu):.3f} above')
    assert np.allclose(mu, ex.cem(tr.S0, np.zeros(2), 2.0, 100, S, np.random.default_rng(0)))
    DATA['plans'] = {'best': r(best), 'H': r(hess), 'p': r(plans, 3), 'w': r(w, 5), 'shoot': r(bst, 4), 'mppi': r(mp1, 4), 'soft': r(soft, 4), 'cem': rounds, 'above': r([above(bst), above(mp1), above(soft), above([0, 0])], 4), 'ess': float(1 / (w ** 2).sum())}
    many = {n: [[above(f(np.random.default_rng(b * 1000 + k))) for k in range(200)] for b in (1, 2)] for n, f in (
        ('shooting', lambda g: ex.shooting(tr.S0, np.zeros(2), 2.0, 100, S, g)), ('CEM', lambda g: ex.cem(tr.S0, np.zeros(2), 2.0, 100, S, g)), ('MPPI', lambda g: ex.mppi(tr.S0, np.zeros(2), 2.0, 100, S, g)))}
    for n, q in many.items():
        print(f'    200 seeds, two batches, {n}: mean {ms(q[0])} and {ms(q[1])}, median {np.median(q):.3f} above the optimum')
    DATA['plans']['many'] = {n: r([np.mean(q), se(np.ravel(q)), np.median(q)], 4) for n, q in many.items()}

    section('4.2.4 closed loop: 16 real steps, plans of 10 moves, sigma 2; cost above the optimum, mean of 100 runs, two batches')
    DATA['mpc'] = {}
    for arm, warm in (('cem', 1), ('cem', 0), ('mppi', 1), ('mppi', 0), ('mppi0.3', 1), ('mppi3', 1)):
        rows = []
        for N in (50, 100, 200, 500, 1000, 2000):
            q = runs('mpc', arm, N, warm)[:, :, 0]
            rows.append([N * 10, float(q.mean()), se(q.ravel()), float(q[0].mean()), float(q[1].mean())])
            print(f'  {arm:8s} {"shifted" if warm else "fresh  "} N = {N:4d} ({10 * N:5d} calls a decision): {ms(q[0])}, second batch {ms(q[1])}')
        DATA['mpc'][f'{arm}|{warm}'] = r(rows, 4)
    print('  45 settings for each planner and budget: noise (and elite share or temperature); the smallest mean on 60 seeds is chosen, then run on two batches of 100 other seeds')
    near, got = {}, {}
    for arm in tr.GRID:
        rows = []
        for N in (50, 100, 200, 500, 1000, 2000):
            q, tried = runs('tuned', arm, N)[:, :, 0], FILE['tried'][f'tuned|{arm}|{N}']
            assert [z[:2] for z in tried] == [list(c) for c in tr.GRID[arm]]
            sig, val, low = min(tried, key=lambda z: z[2])
            axes = [sorted({z[0] for z in tried})] + ([] if val is None else [sorted({z[1] for z in tried})])
            ends = [n for n, a, v in zip(('noise', 'second value'), axes, (sig, val)) if v in (a[0], a[-1])]
            step = lambda a, v, w: abs(a.index(v) - a.index(w))
            near[arm, N] = max(z[2] for z in tried if step(axes[0], sig, z[0]) + (0 if val is None else step(axes[1], val, z[1])) <= 1)
            got[arm, N] = (low, q[0].mean(), q[1].mean())
            rows.append([N * 10, *r([q.mean(), se(q.ravel()), q[0].mean(), q[1].mean()], 4), sig, val])
            best = {s: min(z[2] for z in tried if z[0] == s) for s in tr.NOISE}
            print(f'  {arm:7s} N = {N:4d}: noise {sig}, value {val}{" (end of the grid: " + ", ".join(ends) + ")" if ends else ""}: {ms(q[0])}, second batch {ms(q[1])}, both {q.mean():.3f}; tuning seeds: chosen {low:.3f}, worst neighbour {near[arm, N]:.3f}, best for each shared noise {best}')
        DATA['mpc'][arm] = rows
    print('  orders among the four planners with V at the end only: A < B if A is smaller in both batches; "firm" if also every neighbour of the setting of A beats the chosen B on the tuning seeds')
    four = ('shoot', 'cem', 'mppi', 'smcend')
    for N in (50, 100, 200, 500, 1000, 2000):
        out = [f'{a} < {b}{" firm" if near[a, N] < got[b, N][0] else ""}' for a in four for b in four if a != b and got[a, N][1] < got[b, N][1] and got[a, N][2] < got[b, N][2]]
        print(f'    {10 * N:5d} calls: {"; ".join(out)}')


def open_loop():
    section('4.2.4.1 Figure 4.3: open loop, replanned open loop, closed loop')
    pay = {'s5': 30, 's6': 0, 's7': 30}
    rows = []
    for safe in (20, 14):
        plans = {'up, up': 0.5 * pay['s5'] + 0.5 * pay['s6'], 'up, down': 0.5 * pay['s6'] + 0.5 * pay['s7'], 'down, up': safe, 'down, down': safe}
        best = max(plans.values())
        first = 'up' if max(plans['up, up'], plans['up, down']) > safe else 'down'
        got = 30 if first == 'up' else safe
        rows.append([safe, best, got, 30])
        print(f'  safe branch pays {safe}: plans {plans}; the best plan starts with {first} and expects {best}; with a new plan after one step it earns {got}; closed loop earns 30')
    DATA['open'] = rows


# ---------------------------------------------------------------- 4.3.1
def game():
    section('4.3.1 a Nash equilibrium with a wrong model: two roads, reward 1 for arriving in time')
    true, model = np.array([0.5, 0.9]), np.array([0.5, 0.2])
    print(f'  the policy takes road A; the model says {model}, the world {true}. Model loss on visited data 0, policy is a best response in the model. J = {true[0]}, best {true.max()}, lost {true.max() - true[0]:.1f}')
    klb = 0.9 * math.log(0.9 / 0.2) + 0.1 * math.log(0.1 / 0.8)
    print(f'  KL of the model on road B {klb:.4f}, total variation there {0.7:.1f}; with a share u of forced visits to B the model loss is {klb:.3f} u')

    section('4.3.1 a model that cannot be right about both actions: P(A) = 0.3, P(B) = 0.4, the model says theta and 1 - theta')
    pa, pb = 0.3, 0.4
    fit, real = (lambda q: q * pa + (1 - q) * (1 - pb)), (lambda q: q * pa + (1 - q) * pb)
    loss = lambda q, t: q * (pa * math.log(pa / t) + (1 - pa) * math.log((1 - pa) / (1 - t))) + (1 - q) * (pb * math.log(pb / (1 - t)) + (1 - pb) * math.log((1 - pb) / t))
    for q in (0, 0.25, 0.7, 1):
        ts = np.linspace(0.001, 0.999, 9981)
        assert abs(ts[np.argmin([loss(q, t) for t in ts])] - fit(q)) < 2e-4
    grad = lambda q, t: -(q * (pa / t - (1 - pa) / (1 - t)) + (1 - q) * ((1 - pb) / t - pb / (1 - t)))
    assert abs(grad(0.3, 0.45) - (loss(0.3, 0.45 + 1e-6) - loss(0.3, 0.45 - 1e-6)) / 2e-6) < 1e-6

    def play(kind, K, ep=0.0, em=0.0, q=0.5, t=0.8):
        f, out = math.log(q / (1 - q)), [[q, t]]
        best = lambda t, q: 1.0 if t > 0.5 else 0.0 if t < 0.5 else q
        for _ in range(K):
            if kind == 'both best':
                q, t = best(t, q), fit(q)
            elif kind == 'GDA':
                gq, gt = q * (1 - q) * (2 * t - 1), grad(q, t)
                f, t = f + ep * gq, min(0.99, max(0.01, t - em * gt))
                q = 1 / (1 + math.exp(-f))
            elif kind == 'PAL':
                t = fit(q)
                f += ep * q * (1 - q) * (2 * t - 1)
                q = 1 / (1 + math.exp(-f))
            elif kind == 'MAL':
                q = best(t, q)
                t = min(0.99, max(0.01, t - em * grad(q, t)))
            out.append([q, t])
        return np.array(out)
    print(f'  equilibrium: q = 1/3, theta = {fit(1 / 3):.3f}, real value {real(1 / 3):.4f}; always B {real(0):.2f}, always A {real(1):.2f}, coin {real(0.5):.2f}; model loss there {loss(1 / 3, 0.5):.4f}')
    DATA['cycle'] = {}
    for name, a in (('best', ('both best', 40)), ('gda', ('GDA', 200, 5.0, 0.1)), ('gdabig', ('GDA', 200, 5.0, 0.6)), ('pal', ('PAL', 200, 5.0)), ('palbig', ('PAL', 200, 200.0)), ('mal', ('MAL', 200, 0, 0.02))):
        o = play(*a)
        tail = o[-40:]
        print(f'  {name:7s} {a}: first policies {o[:9, 0].round(3).tolist()}; last q {o[-4:, 0].round(3).tolist()}, theta {o[-4:, 1].round(3).tolist()}; over the last 40 rounds mean q {tail[:, 0].mean():.3f}, theta from {tail[:, 1].min():.3f} to {tail[:, 1].max():.3f}, mean real value {np.mean([real(q) for q in tail[:, 0]]):.4f}')
        DATA['cycle'][name] = r(o[:41], 4)
    # a model with one number per action
    q, t = 1.0, np.array([0.8, 0.5])
    out = []
    for _ in range(6):
        q, t = (1.0 if t[0] > t[1] else 0.0), np.array([pa if q > 0 else t[0], pb if q < 1 else t[1]])
        out.append([q, *t])
    print(f'  one number per action, both best at once, unvisited entries kept, from (0.8, 0.5): {np.round(out, 2).tolist()}')


# ---------------------------------------------------------------- 4.3.2
def dyna():
    section('4.3.2 Algorithm 17 in the maze: 18 moves, reward 1 at the goal, gamma 0.95, eps 0.1, step size 0.5')
    DATA['dyna'] = []
    for N in tr.PLANS:
        q = runs('dyna', N)
        goal, done, calls = (q[:, :, j] for j in (0, 1, 2))
        rest = done - goal
        print(f'  N = {N:3d}: real steps until the greedy path is shortest {ms(done[0])}, second batch {ms(done[1])}; first arrival at the goal {ms(goal.ravel())}; steps after it {ms(rest.ravel())} (batches {rest[0].mean():.0f}, {rest[1].mean():.0f}); model calls {calls.mean():.0f}')
        DATA['dyna'].append([N, *r([done.mean(), se(done.ravel()), goal.mean(), rest.mean(), se(rest.ravel()), calls.mean(), done[0].mean(), done[1].mean()], 2)])
    d = np.array(DATA['dyna'])
    for price in (0, 0.001, 0.01, 0.1, 1, 10):
        cost = d[:, 1] + price * d[:, 6]
        print(f'    a model call costs {price} real steps: total {cost.round(0).tolist()}, best N = {int(d[cost.argmin(), 0])}')
    # Scene 16: one arrival at the goal, then the agent stands still and only plans
    env = ex.Maze()

    def arrive(seed):
        """Real steps without planning until the goal is reached for the first time. Q is 0 before, so every method walks like this."""
        rng, box = np.random.default_rng(seed), {}
        def look(k, Q, M, calls):
            if any(v > 0 for o in M.values() for v, _ in o):
                box['k'] = k
                return True
        Q, M, _ = ex.dyna_q(env, 100_000, 0, rng, on_step=look)
        return Q, M, box['k'], rng

    def think(Q, M, n, rng):
        seen = list(M)
        for _ in range(n):
            x, b = seen[int(rng.random() * len(seen))]
            v, x2 = M[x, b][0]
            Q[x][b] += 0.5 * (v + 0.95 * max(Q[x2]) - Q[x][b])

    Q, M, k, rng = arrive(0)
    shots, done = [], 0
    for n in (0, 100, 300, 1000, 3000):
        think(Q, M, n - done, rng)
        done = n
        shots.append({'n': n, 'V': r([max(x) for x in Q], 4), 'a': [int(np.argmax(x)) for x in Q], 'len': ex.greedy_length(env, Q), 'cells': sum(max(x) > 0 for x in Q)})
        print(f'    seed 0: goal reached after {k} real steps, {len(M)} pairs known; after {n} imagined updates {shots[-1]["cells"]} of 29 cells have a value, greedy path {shots[-1]["len"]}')
    DATA['think'] = {'k': k, 'pairs': len(M), 'shots': shots}
    for batch in (1, 2):
        need, plain = [], []
        for seed in range(100):
            Q, M, k, rng = arrive(10_000 * batch + seed)
            plain.append(k)
            n = 0
            while ex.greedy_length(env, Q) is None and n < 20_000:
                think(Q, M, 20, rng)
                n += 20
            need.append(n)
        print(f'    batch {batch}, 100 seeds: real steps to the first arrival {ms(plain)}; imagined updates until the greedy path reaches the goal: median {np.median(need):.0f}, largest {max(need)}')
        DATA['think'].setdefault('need', []).append(float(np.median(need)))
    P, R = ex.maze_mdp(env)
    DATA['maze'] = {'rows': list(env.ROWS), 'V': r(ex.optimal(P, R, 0.95), 4), 'next': env.next}
    # in a deterministic world every imagined transition is a stored one
    rng, stored = np.random.default_rng(5), set()
    Q, M, _ = ex.dyna_q(env, 5000, 0, rng)
    for (s, a), o in M.items():
        assert o == [(float(env.next[s][a] == env.goal), env.next[s][a])]
    print('    every entry of the model table equals the real transition: imagining one step and replaying it are the same update')

    section('4.3.2 the world changes after 10,000 steps')
    DATA['switch'] = {}
    for kind in ('closes', 'opens'):
        for N in (0, 1, 10, 100):
            q = runs('switch', kind, N)
            t = q[:, :, 1]
            miss = (t >= 40_000)
            print(f'  {kind:6s} N = {N:3d}: old path learned in {q[:, :, 0].mean():.2f}; median steps until the new shortest path {np.median(t[0]):.0f} and {np.median(t[1]):.0f}; not found within 40,000 steps: {miss[0].mean():.2f} and {miss[1].mean():.2f}')
            DATA['switch'][f'{kind}|{N}'] = r([np.median(t), miss.mean()], 3)

    section('4.3.2 the world slips: 30 % random moves, 10,000 real steps, step size 0.1')
    env = ex.Maze(slip=0.3)
    P, R = ex.maze_mdp(env)
    V = ex.optimal(P, R, 0.95)[env.start]
    DATA['slip'] = {'V': V, 'rows': {}}
    for c in (0, 1):
        rows = []
        for N in (0, 1, 3, 10, 30):
            q = runs('slip', c, N)
            loss, err = V - q[:, :, 0], q[:, :, 1] - V
            print(f'  model keeps {"all outcomes" if c else "the last outcome"}, N = {N:2d}: V* - V of the greedy policy {ms(loss[0])}, second batch {ms(loss[1])}; learned value minus V* at the start {ms(err.ravel())}')
            rows.append([N, *r([loss.mean(), se(loss.ravel()), loss[0].mean(), loss[1].mean(), err.mean(), se(err.ravel())], 5)])
        DATA['slip']['rows'][str(c)] = rows
    print(f'  V*(start) = {V:.4f}')


def rerun():
    section('the saved runs, repeated for a few seeds')
    for name, args, k in (('mcts', (tr.FORK, 'uct', 300), 7), ('mcts', (tr.FORK, 'bad', 100), 3), ('dyna', (3,), 11), ('slip', (0, 3), 2), ('mpc', ('cem', 200, 1), 5), ('mpc', ('mppi', 200, 0), 5), ('smc', (1, 200, 1.0), 9), ('switch', ('closes', 10), 4)):
        for batch in (1, 2):
            new = tr.RUN[name](*args, 10_000 * batch + k)
            assert np.allclose(new, runs(name, *args)[batch - 1, k], atol=6e-5), (name, args)
    print(f'  8 experiments, seeds of both batches: equal')
    arm, N = 'smcend', 200
    sig, val, _ = min(FILE['tried'][f'tuned|{arm}|{N}'], key=lambda z: z[2])
    assert np.isclose(tr.closed_loop(arm, N, sig, val, 20_003), runs('tuned', arm, N)[1, 3, 0], atol=6e-5)


def self_checks():
    section('self-checks')
    # 1: UCT and PUCT by hand
    N, Q = np.array([10, 5, 1]), np.array([0.2, 0.3, -0.5])
    u = Q + np.sqrt(np.log(16) / N)
    pr = np.array([0.1, 0.3, 0.6])
    p = Q + pr * 4 / (1 + N)
    print(f'  1: UCT scores {u.round(3)}; PUCT, prior {pr}: {p.round(3)}; after the visit with u = -1: Q = {(-0.5 - 1) / 2}, N = 2')
    n = np.array([10, 5, 2])
    print(f'     visits {n}: shares {(n / n.sum()).round(3)}, temperature 0.5 {(n ** 2 / (n ** 2).sum()).round(3)}; largest Q is action {int(np.argmax([0.2, 0.3, -0.75])) + 1}, most visited is action 1')
    m, q = DATA['trace']['marks'][4][1], DATA['trace']['marks'][4][2]
    tot = sum(m)
    print(f'     Scene 6 after 1,000 simulations: UCT scores {[round(q[i] + math.sqrt(math.log(tot) / m[i]), 3) for i in range(6)]}, visits {m}')
    # when does an arm that always loses get its next visit? c sqrt(log N / n) > gap
    for gap in (1, 2):
        print(f'     a move worse by {gap} gets about log N / gap^2 visits: N = 1000 -> {math.log(1000) / gap ** 2:.1f}')
    # 2: horizon bound
    print(f'  2: gamma = 0.9, error 2: d = 1 bound {2 * 0.9 * 2 / 0.1:.1f}; smallest d with bound below 0.5: {math.ceil(math.log(0.5 * 0.1 / 4) / math.log(0.9))}')
    print(f'     gamma = 0.99: {math.ceil(math.log(0.5 * 0.01 / 4) / math.log(0.99))}')
    # a constant error at the leaves: harmless without an end of the episode, harmful with one
    P, R = ex.corridor()
    V = ex.optimal(P, R, 0.9)
    leaf = np.where(np.arange(len(V)) < 10, V + 5, 0)
    pi, q1 = ex.receding_horizon_policy(P, R, 0.9, leaf, 1)
    print(f'     corridor, d = 1, leaves V* + 5: in cell 10 left is worth {q1[9, 0]:.3f} and right {q1[9, 1]:.3f}; largest loss {(V - ex.evaluate(P, R, 0.9, pi)).max():.3f}')
    print(f'     halving the error is worth {math.log(2) / -math.log(0.9):.2f} steps of depth; with 4 branches a step that is a factor {4 ** (math.log(2) / -math.log(0.9)):.0f} in calls')
    # 3: telescoping of the advantages, two particles, V(s0) = -8, eta = 1
    for name, rs, vs in (('A', (-4, -1), (-3, -1)), ('B', (-2, -5), (-7, -1))):
        logw = [rs[0] + vs[0] + 8, rs[1] + vs[1] - vs[0]]
        assert sum(logw) == sum(rs) + vs[1] + 8
        print(f'  3: particle {name}: log weights {logw}, sum {sum(logw)} = rewards {sum(rs)} + last value {vs[1]} - first value -8; rewards alone after one move {rs[0]}')
    w = np.exp([1, -1]) / np.exp([1, -1]).sum()
    w2 = np.exp([-4, -2]) / np.exp([-4, -2]).sum()
    print(f'     after one move: weights with V {w.round(3)}, effective size {1 / (w ** 2).sum():.2f}; by rewards alone {w2.round(3)}')
    # 4: Dyna with a last-outcome model on a one-state lottery: win 1 with p = 0.1
    rng = np.random.default_rng(0)
    for N in (0, 1, 10, 100):
        sq = []
        for _ in range(300):
            q, hist = 0.0, []
            for _ in range(400):
                x = float(rng.random() < 0.1)
                q += 0.1 * (x - q)
                q += (1 - 0.9 ** N) * (x - q)                # N updates toward the remembered outcome
                hist.append(q)
            sq.append(np.std(hist[100:]))
        k = 1 - 0.9 ** (N + 1)
        print(f'  4: N = {N:3d}: the estimate moves a share {k:.4f} toward the newest outcome; standard deviation measured {np.mean(sq):.4f}, formula {math.sqrt(0.09 * k / (2 - k)):.4f}')
    # 5: price
    print(f'  5: with stored answers {4 * 21 * 21} calls, {4 * 21 * 21 * 1e-5:.4f} s')
    two = DATA['two']['21']
    ep = sum(two['per'][7])
    print(f'  5: value iteration {two["back"]} calls against {ep} calls an episode: {two["back"] / ep:.2f} episodes; the longest wait {two["per"][7][0]} calls; at 10 microseconds a call {two["back"] * 1e-5:.3f} s and {two["per"][7][0] * 1e-2:.2f} ms')


if __name__ == '__main__':
    two_ways()
    agent()
    tree()
    horizon()
    search()
    muzero()
    cart()
    open_loop()
    game()
    dyna()
    rerun()
    self_checks()
    out = BOOK / 'assets' / 'ch04a-data.js'
    out.write_text('/* Written by checks/ch04a_checks.py. Do not edit by hand. */\nwindow.CH04A = ' + json.dumps(DATA, separators=(',', ':'), default=lambda x: x.item()) + ';\n')
    print('\nall assertions passed')
