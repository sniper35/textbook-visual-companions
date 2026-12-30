"""Every number of Chapter 2, second half (SARSA, Q-learning, deep Q-networks): exact answers first, then the runs.

    .venv/bin/python books/murphy-rl-overview/checks/ch02b_checks.py | tee books/murphy-rl-overview/data/ch02b-checks-2026-12-22.txt

Writes assets/ch02b-data.js. Deterministic for a given numpy and torch; about a minute on a laptop CPU.
With the argument `second` it only trains the maze ablation on 20 other seeds and saves the grades in
data/ch02b-dqn-second-2026-12-22.json, which the normal run reads.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'code'))
import ch02b_examples as ex  # noqa: E402

torch.set_num_threads(4)
OUT, T0 = {}, time.time()


def head(text):
    print(f'\n== {text}')


def se(x, axis=0):
    return np.std(x, axis=axis, ddof=1) / np.sqrt(np.shape(x)[axis])


def paths(env, Q):
    """Greedy path from the start, as cell indices; stops at the exit, after a fall, or after 60 moves."""
    s, out = env['start'], [env['start']]
    for _ in range(60):
        a = int(Q[s].argmax())
        out.append(int(env['nxt'][s, a]))
        if env['done'][s, a]:
            break
        s = env['nxt'][s, a]
    return [int(v) for v in out]


def policy_value(env, pi, eps, gamma):
    """Exact value of 'follow pi, but act at random with probability eps', from the start state. pi: one action per state."""
    S = len(env['nxt'])
    prob = np.full((S, 4), eps / 4)
    prob[np.arange(S), pi] += 1 - eps
    T = np.zeros((S, S))
    for a in range(4):
        np.add.at(T, (np.arange(S), env['nxt'][:, a]), prob[:, a] * ~env['done'][:, a])
    r = (prob * env['rew']).sum(1)
    live = env['live']
    v = np.zeros(S)
    v[live] = np.linalg.solve(np.eye(len(live)) - gamma * T[np.ix_(live, live)], r[live])
    return v


# ------------------------------------------------------------------ 1. the ledge
def check_ledge():
    head('1. The ledge: SARSA and Q-learning have different exact answers')
    env = ex.ledge()
    q_star, q_soft = ex.dp(env, 1.0), ex.dp(env, 1.0, eps=0.1)
    # second route to the soft answer: the values of its own greedy policy, slips included, solve a linear system
    v = policy_value(env, q_soft.argmax(1), 0.1, 1.0)
    back = (0.9 * q_soft.max(1) + 0.1 * q_soft.mean(1))
    assert np.allclose(v[env['live']], back[env['live']], atol=1e-8)
    edge, safe = paths(env, q_star), paths(env, q_soft)
    pi_e, pi_s = q_star.argmax(1), q_soft.argmax(1)
    grades = {f'{n}{e}': policy_value(env, p, e, 1.0)[env['start']] for n, p in (('edge', pi_e), ('safe', pi_s)) for e in (0, 0.1)}
    assert len(edge) == 8 and len(safe) == 10
    print(f'path of Q* ({len(edge) - 1} moves): {edge}\npath of the best 0.1-greedy policy ({len(safe) - 1} moves): {safe}')
    print('mean return from the start: ' + ', '.join(f'{k} {v:.3f}' for k, v in grades.items()))

    def gap(eps):                                            # best soft policy: value of going up again minus going right, one row above the start
        q = ex.dp(env, 1.0, eps=eps)
        return q[12, 0] - q[12, 3]
    flip = brentq(gap, 0.02, 0.15, xtol=1e-7)
    print(f'the best epsilon-greedy policy leaves the edge at epsilon = {flip:.4f}')

    s2 = 15                                                  # one row above the drop, fourth column
    slip = 0.925 * q_star[s2].max() + 0.025 * (q_star[s2].sum() - q_star[s2].max())
    assert np.allclose(sorted(q_star[s2]), [-30, -5, -5, -3]) and np.isclose(slip, -3.775)
    print(f'one update into cell {s2}: Q-learning target {-1 + q_star[s2].max():.3f}; SARSA after a slip down {-1 + q_star[s2, 1]:.0f}, on average {-1 + slip:.3f}')

    rows = {}
    for m, own, other in (('q', q_star, q_soft), ('sarsa', q_soft, q_star)):
        tables = {'final': [], 'avg': []}                    # the table after episode 6,000; the mean of 30 snapshots, one every 100 episodes
        for seed in range(20):
            rng, Q, tail = np.random.default_rng(seed), None, 0
            for k in range(60):
                Q = ex.td_control(env, m, 100, 1.0, 0.1, 0.1, rng, Q)
                tail = tail + (Q / 30 if k >= 30 else 0)
            tables['final'].append(Q)
            tables['avg'].append(tail)
        rows[m] = {}
        for kind, Qs in tables.items():
            rmse = lambda exact: [np.sqrt(((Q - exact)[env['live']] ** 2).mean()) for Q in Qs]
            near, far, same = rmse(own), rmse(other), sum(paths(env, Q) == paths(env, own) for Q in Qs)
            rows[m][kind] = dict(near=np.mean(near), nearSe=se(near), far=np.mean(far), farSe=se(far), same=int(same))
            print(f'{m:5s} 20 seeds, {"table after episode 6,000" if kind == "final" else "mean of 30 tables, episodes 3,100 to 6,000"}: gap to own exact table '
                  f'{np.mean(near):.3f} (se {se(near):.3f}), to the other {np.mean(far):.3f} (se {se(far):.3f}); greedy path equals the exact one in {same} of 20')
        assert all(r['near'] < 0.4 * r['far'] for r in rows[m].values())
    gaps, same = [], 0
    for seed in range(20):                                   # epsilon goes to 0: SARSA now heads for Q* as well
        rng, Q = np.random.default_rng(seed), None
        for k in range(80):
            Q = ex.td_control(env, 'sarsa', 100, 1.0, max(0.0, 0.1 * (1 - k / 40)), 0.1, rng, Q)
        gaps.append(np.sqrt(((Q - q_star)[env['live']] ** 2).mean()))
        same += paths(env, Q) == edge
    print(f'SARSA with epsilon falling from 0.1 to 0 over 4,000 episodes, then 4,000 more at 0: gap to Q* {np.mean(gaps):.3f} (se {se(gaps):.3f}); greedy path equals the edge path in {same} of 20')
    rows['glie'] = dict(near=np.mean(gaps), nearSe=se(gaps), same=same)
    OUT['ledge'] = dict(rows=4, cols=6, qStar=q_star.round(3).tolist(), qSoft=q_soft.round(3).tolist(), edge=edge, safe=safe, grades=grades,
                        flip=flip, runs=rows, episodes=6000)


# ------------------------------------------------------------------ 2. Figure 2.5
def check_column():
    head('2. Figure 2.5 replayed, with the misprinted rows corrected')
    log, ends = ex.replay_book_figure()
    print('end of each episode, rows s1..s3, columns up, down:', [e.round(3).tolist() for e in ends])
    exact = np.array([[0, 0.81], [0.729, 0.9], [0.81, 1.0]])
    assert np.allclose(ends[-1], exact)
    for e, s, a, r, s2, y in log:
        assert 0 <= s2 <= 4 and abs(s2 - s) == 1
    print(f'after episode 5 the table equals Q*; {len(log)} transitions')
    OUT['column'] = dict(log=[[int(e), int(s), int(a), r, int(s2), y] for e, s, a, r, s2, y in log], ends=[e.tolist() for e in ends])


# ------------------------------------------------------------------ 3. SARSA(lambda)
def check_trace():
    head('3. SARSA(lambda) on a corridor of 8 cells, reward 1 behind the last one, gamma = 0.9')
    n, g, lr = 8, 0.9, 0.5

    def run(lam, episodes, seed):
        rng, Q, first, solved = np.random.default_rng(seed), np.zeros((n + 1, 2)), None, None
        for e in range(1, episodes + 1):
            s, steps, end = 0, [], False
            a = ex.act(Q, s, 0.1, rng)
            N = np.zeros_like(Q)
            while not end:                                   # online: one update after every step
                s2 = max(s - 1, 0) if a == 0 else s + 1
                end = s2 == n
                a2 = ex.act(Q, s2, 0.1, rng)
                d = float(end) + g * (not end) * Q[s2, a2] - Q[s, a]
                N[s, a] += 1
                Q += lr * d * N
                N *= g * lam
                s, a = s2, a2
            if first is None:
                first = int((Q[:n, 1] > 0).sum())
            if solved is None and (Q[:n, 1] > Q[:n, 0]).all():
                solved = e
        return first, solved
    res = {}
    for lam in (0.0, 0.8):
        r = [run(lam, 60, seed) for seed in range(200)]
        first, solved = np.array([x[0] for x in r]), np.array([x[1] for x in r])
        res[str(lam)] = dict(first=first.mean(), solved=solved.mean(), solvedSe=se(solved))
        print(f'lambda = {lam}: cells whose "right" value is positive after the first episode {first.mean():.2f}; '
              f'episodes until right beats left in every cell {solved.mean():.2f} (se {se(solved):.2f}), 200 seeds')
    walk = [0, 1, 2, 1, 2, 3, 4]                             # the scene: five cells, one step back, exit after cell 4
    N, table = np.zeros((5, 2)), []
    for i, s in enumerate(walk):
        a = 1 if i == len(walk) - 1 or walk[i + 1] > s else 0
        N *= g * 0.8
        N[s, a] += 1
        table.append(N.copy().tolist())
    print('traces at the last step of the walk 0 1 2 1 2 3 4 exit, lambda = 0.8 (left, right):', np.round(table[-1], 4).tolist())
    OUT['trace'] = dict(walk=walk, N=table, runs=res, lr=lr)


# ------------------------------------------------------------------ 4. the deadly triad, one weight
GAM, STAY = 0.99, 0.9                                        # target policy: in B stay with probability 0.9, leave with 0.1


def two_state(q):
    """Share of the updates that start in A and in B when the data come from a policy that leaves B with probability q."""
    d = np.array([q, 1.0]) / (1 + q)
    return d, np.array([[0, 1.0], [0, STAY]])


def check_triad():
    head('4. The deadly triad with one weight: V(A) = w, V(B) = 2w, no rewards, gamma = 0.99')
    f, eta, out = np.array([1.0, 2.0]), 0.1, {}

    def drift(d, P, boot=True):
        return float((d * f) @ ((GAM * P @ f if boot else 0) - f))
    d_on, P = two_state(0.1)
    d_off, _ = two_state(0.8)
    push, pull = 2 * GAM - 1, 4 * (1 - GAM * STAY)
    assert np.isclose(drift(d_off, P), d_off[0] * push - d_off[1] * pull) and np.isclose(pull, 0.436)
    cases = {'all': drift(d_off, P), 'onpolicy': drift(d_on, P), 'mc': drift(d_off, P, boot=False)}
    A_tab = np.diag(d_off) @ (np.eye(2) - GAM * P)           # a table: one weight per state
    cases['table'] = -np.linalg.eigvals(A_tab).real.min()
    for k, v in cases.items():
        print(f'{k:9s} change of w per update {v:+.4f} * eta * w, factor {1 + eta * v:.5f}, after 200 updates {(1 + eta * v) ** 200:.4f}')
    assert cases['all'] > 0 and all(cases[k] < 0 for k in ('onpolicy', 'mc', 'table'))
    w = np.array([1.0, 2.0])                                 # the table starts from the same two values
    tab = [w[0]]
    for _ in range(200):
        w = w - eta * A_tab @ w
        tab.append(w[0])
    print(f'table, V(A) after 200 updates {tab[-1]:.4f}, V(B) {w[1]:.4f}')
    # sampled updates with importance weights: the mean must follow the exact factor
    rng, K, W = np.random.default_rng(0), 200_000, None
    W, state = np.ones(K), np.zeros(K, int)
    for t in range(40):
        inA = rng.random(K) < d_off[0]
        stay = rng.random(K) < 1 - 0.8
        rho = np.where(inA, 1.0, np.where(stay, STAY / 0.2, 0.1 / 0.8))
        nxt = np.where(inA, 2 * W, np.where(stay, 2 * W, 0.0))
        fs = np.where(inA, 1.0, 2.0)
        W = W + 0.01 * rho * fs * (GAM * nxt - fs * W)
    want = (1 + 0.01 * cases['all']) ** 40
    print(f'sampled with importance weights, eta = 0.01, 40 updates: mean w {W.mean():.4f} (se {se(W):.4f}), exact {want:.4f}')
    assert abs(W.mean() - want) < 4 * se(W)
    q_flip = brentq(lambda q: drift(two_state(q)[0], P), 0.1, 0.9)
    print(f'drift is zero when the data leave B with probability {q_flip:.4f} (= {pull / push:.4f} by hand): share of A {q_flip / (1 + q_flip):.4f}')
    ratio = float((d_off * f) @ (GAM * P @ f) / ((d_off * f) @ f))
    ratio_on = float((d_on * f) @ (GAM * P @ f) / ((d_on * f) @ f))
    print(f'fitting w to frozen targets to the end multiplies it by {ratio:.4f} off-policy, {ratio_on:.4f} on-policy')
    # self-check 2: V(B) = c w. The drift is a quadratic in c
    by_c = lambda c: d_off[0] * (GAM * c - 1) - d_off[1] * c * c * (1 - GAM * STAY)
    lo, hi = brentq(by_c, 1.01, 3), brentq(by_c, 3, 20)
    disc = 0.44 ** 2 - 4 * (0.109 * 5 / 9) * (4 / 9)
    assert np.allclose([lo, hi], [(0.44 - disc ** 0.5) / (2 * 0.109 * 5 / 9), (0.44 + disc ** 0.5) / (2 * 0.109 * 5 / 9)])
    print(f'with V(B) = c w the same data diverge for {lo:.3f} < c < {hi:.3f}')
    OUT['triad'] = dict(gamma=GAM, stay=STAY, eta=eta, dOff=d_off.tolist(), dOn=d_on.tolist(), push=push, pull=pull, cases=cases,
                        qFlip=q_flip, fitted=ratio, tableA=tab, curves={k: [(1 + eta * v) ** n for n in range(0, 201, 5)] for k, v in cases.items() if k != 'table'})

    # with a second weight, V(B) = 2w + u: every pair of values can be represented
    Phi, D = np.array([[1.0, 0], [2, 1]]), np.diag(d_off)
    M, N = Phi.T @ D @ Phi, Phi.T @ D @ (GAM * P) @ Phi
    lam = np.linalg.eigvals(M - N)
    B = np.linalg.solve(M, N)
    rad = lambda T: float(np.abs(np.linalg.eigvals(T)).max())
    sweep = {G: rad(B + np.linalg.matrix_power(np.eye(2) - eta * M, G) @ (np.eye(2) - B)) for G in range(1, 201)}
    crit = min(G for G in sweep if all(sweep[h] < 1 for h in sweep if h >= G))
    print(f'two weights: online updates have M - N eigenvalues {np.round(lam, 4)}, factor {sweep[1]:.4f} per update')
    print(f'target frozen for G steps: factor per round {[(G, round(sweep[G], 4)) for G in (1, 2, 5, crit - 1, crit, 20, 50, 100, 200)]}; below 1 from G = {crit} on; limit {rad(B):.4f}')
    assert lam.real.max() < 0 and rad(B) < 1 and np.isclose(rad(B), GAM * STAY)
    runs = {}
    for G in (1, 50):
        x, frozen, pts = np.array([1.0, 0.0]), np.array([1.0, 0.0]), []
        for t in range(601):
            if t % 5 == 0:
                pts.append([t, float(np.abs(Phi @ x).max())])
            if t % G == 0:
                frozen = x.copy()
            x = x - eta * (M @ x - N @ frozen)
        runs[G] = pts
        print(f'G = {G}: largest |V| after 600 gradient steps {pts[-1][1]:.4g}, at 200 {pts[40][1]:.4g}')
    OUT['target'] = dict(crit=crit, sweep=[[G, sweep[G]] for G in sorted(sweep)],
                         limit=rad(B), eig=[float(lam[0].real), float(abs(lam[0].imag))], g1=runs[1], g50=runs[50])


# ------------------------------------------------------------------ 5. Baird
def check_baird():
    head('5. Baird\'s counterexample (Figure 2.6), step size 0.01, w = (1, 1, 1, 1, 1, 1, 10, 1)')
    X = np.zeros((7, 8))
    X[np.arange(6), np.arange(6)], X[:6, 7], X[6, 6], X[6, 7] = 2, 1, 1, 2
    P = np.zeros((7, 7)); P[:, 6] = 1                        # target policy: always the solid action
    A = X.T @ np.diag(np.full(7, 1 / 7)) @ (np.eye(7) - 0.99 * P) @ X       # the behaviour visits all states equally often
    grow = -np.linalg.eigvals(A).real.min()
    print(f'exact: the fastest direction grows by the factor {1 + 0.01 * grow:.6f} per step, {(1 + 0.01 * grow) ** 1000:.2f} in 1000 steps')
    assert grow > 0
    w0 = np.array([1, 1, 1, 1, 1, 1, 10, 1.0])
    ends, trace = [], None
    for seed in range(20):
        rng, w, s, hist = np.random.default_rng(seed), w0.copy(), rng_state(seed), []
        for t in range(1001):
            if t % 20 == 0:
                hist.append(w.copy())
            solid = rng.random() < 1 / 7
            s2 = 6 if solid else rng.integers(6)
            w = w + 0.01 * (7.0 if solid else 0.0) * (0.99 * X[s2] @ w - X[s] @ w) * X[s]
            s = s2
        ends.append(hist[-1][7])
        if seed == 0:
            trace = np.array(hist)
    w, hist = w0.copy(), []
    for t in range(1001):
        if t % 20 == 0:
            hist.append(w.copy())
        w = w - 0.01 * A @ w
    exact = np.array(hist)
    print(f'w8 after 1000 steps: expected update {exact[-1][7]:.1f}; sampled runs, median of 20 seeds {np.median(ends):.1f}, range {min(ends):.1f} to {max(ends):.1f}; seed 0 {trace[-1][7]:.1f}')
    d = np.zeros(7); d[6] = 1                                # on-policy: always the bottom state, after the first step
    on = np.linalg.eigvals(X.T @ np.diag(d) @ (np.eye(7) - 0.99 * P) @ X).real
    print(f'on-policy data: eigenvalues of the update matrix between {on.min():.4f} and {on.max():.4f}, none negative')
    assert on.min() > -1e-12
    OUT['baird'] = dict(grow=1 + 0.01 * grow, exact=exact.round(3).tolist(), seed0=trace.round(3).tolist(), median=float(np.median(ends)), lo=min(ends), hi=max(ends))


def rng_state(seed):
    return int(np.random.default_rng(1000 + seed).integers(7))


# ------------------------------------------------------------------ 6. replay and target network, ablated
def ablation(seeds=20, steps=8000, mark=500, H=64, B=32, C=200, eps=0.2, cap=50, g=0.95, lr=1e-3, seed=0):
    """Algorithm 2 for 4 variants x `seeds` networks trained side by side. All four share initial weights and random numbers."""
    env = ex.maze()
    nxt, rew, done, live = env['nxt'], env['rew'], env['done'], env['live']
    exact, n = ex.dp(env, g), len(nxt)
    peak = np.full(4 * seeds, -np.inf)                       # largest Q over all cells and moves, looked at after every step
    variants = [(1, 1), (0, 1), (1, 0), (0, 0)]              # (replay, frozen target)
    V, K = len(variants), len(variants) * seeds
    rep = np.repeat([v[0] for v in variants], seeds).astype(bool)
    fro = torch.tensor(np.repeat([v[1] for v in variants], seeds).astype(bool))[:, None, None]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    init = lambda i, o, k=1.0: (torch.randn(seeds, i, o) * (2 / i) ** 0.5 * k).repeat(V, 1, 1)
    W = [init(2, H), torch.zeros(K, 1, H), init(H, H), torch.zeros(K, 1, H), init(H, 4, 0.1), torch.zeros(K, 1, 4)]
    for w in W:
        w.requires_grad_()
    net = lambda w, x: torch.relu(torch.relu(x @ w[0] + w[1]) @ w[2] + w[3]) @ w[4] + w[5]
    old, opt = [w.detach().clone() for w in W], torch.optim.Adam(W, lr=lr)
    x = torch.tensor(env['xy'], dtype=torch.float32)
    U = lambda *sh: np.tile(rng.random((seeds,) + sh), (V,) + (1,) * len(sh))
    s, t, buf, rows = live[(U() * len(live)).astype(int)], np.zeros(K, int), np.zeros((K, steps, 5)), np.arange(K)[:, None]
    rms, val, marks = [], [], []
    for k in range(steps):
        with torch.no_grad():
            q = net(W, x[torch.tensor(s)][:, None])[:, 0].numpy()
        a = np.where(U() < eps, (U() * 4).astype(int), q.argmax(1))
        s2, end = nxt[s, a], done[s, a]
        buf[:, k] = np.stack([s, a, rew[s, a], s2, end], 1)
        t += 1
        stop = end | (t >= cap)
        s, t = np.where(stop, live[(U() * len(live)).astype(int)], s2), np.where(stop, 0, t)
        if k >= B:
            i = np.where(rep[:, None], (U(B) * (k + 1)).astype(int), k - np.arange(B)[None])
            b = buf[rows, i]
            bs, ba, bs2 = (torch.tensor(b[..., j].astype(int)) for j in (0, 1, 3))
            br, be = (torch.tensor(b[..., j], dtype=torch.float32) for j in (2, 4))
            with torch.no_grad():
                y = br + g * (1 - be) * net([torch.where(fro, o, w) for o, w in zip(old, W)], x[bs2]).max(-1).values
            loss = (net(W, x[bs]).gather(-1, ba[..., None])[..., 0] - y).square().mean(1).sum()
            opt.zero_grad(); loss.backward(); opt.step()
            if k % C == 0:
                old = [w.detach().clone() for w in W]
        with torch.no_grad():
            Q = net(W, x.expand(K, -1, -1)).numpy()
        peak = np.maximum(peak, Q[:, live].max((1, 2)))
        if (k + 1) % mark == 0:
            pi = Q.argmax(-1)
            v = np.zeros((K, n))
            for _ in range(300):                             # exact value of each greedy policy; a loop earns 0
                v = rew[np.arange(n), pi] + g * ~done[np.arange(n), pi] * np.take_along_axis(v, nxt[np.arange(n), pi], 1)
            rms.append(np.sqrt(((Q - exact)[:, live] ** 2).mean((1, 2))).reshape(V, seeds))
            val.append((v[:, live].mean(1) / exact.max(1)[live].mean()).reshape(V, seeds))
            marks.append(k + 1)
    return env, exact, marks, np.array(rms), np.array(val), peak.reshape(V, seeds)


SECOND = HERE.parent / 'data' / 'ch02b-dqn-second-2026-12-22.json'


def second_run():
    sets = {}
    for seed in (1, 101):                                    # 101 is the seed the reviewer of this page used
        val, top = ablation(seed=seed)[4:]
        sets[seed] = dict(share_at_8000=val[-1].round(5).tolist(), largest_q_at_any_step=top.round(3).tolist())
    SECOND.write_text(json.dumps(dict(note='the maze ablation of ch02b_checks.py with other seeds; rows: both, target only, replay only, neither; columns: 20 networks', sets=sets)) + '\n')


def check_dqn():
    head('6. Algorithm 2 on the maze: replay and target network switched off one at a time (20 seeds, paired)')
    env, exact, marks, rms, val, top = ablation()
    names = ['both', 'target only', 'replay only', 'neither']
    print(f'known answer: V* between {exact.max(1)[env["live"]].min():.3f} and {exact.max(1)[env["live"]].max():.3f} on {len(env["live"])} cells')
    for i, nm in enumerate(names):
        print(f'{nm:12s} value of the greedy policy as a share of the best: ' + ' '.join(f'{m}:{val[j, i].mean():.2f}' for j, m in enumerate(marks) if m % 2000 == 0)
              + f' (se at the end {se(val[-1, i]):.3f}); rms error at the end, median {np.median(rms[-1, i]):.3f}, mean {rms[-1, i].mean():.3f}; largest Q at any step {top[i].max():.2f}, '
              f'seeds that exceeded 1.5 at any step: {(top[i] > 1.5).sum()}, 100: {(top[i] > 100).sum()}; seeds with the best policy everywhere at the end {(val[-1, i] > 0.999).sum()}')
    for i in (1, 2, 3):
        d = val[-1, 0] - val[-1, i]
        print(f'paired difference at 8,000 steps, both minus {names[i]}: {d.mean():.3f} (se {se(d):.3f})')
        assert d.mean() > 2 * se(d)
    assert val[-1, 0].mean() > 0.98
    sets = json.loads(SECOND.read_text())['sets']
    share = [val[-1]] + [np.array(v['share_at_8000']) for v in sets.values()]
    for sd, v in sets.items():
        v2, t2 = np.array(v['share_at_8000']), np.array(v['largest_q_at_any_step'])
        print(f'20 other seeds (seed={sd}), share of the best at 8,000 steps: ' + ', '.join(f'{nm} {v2[i].mean():.2f} (se {se(v2[i]):.3f})' for i, nm in enumerate(names))
              + '; above 1.5 at any step: ' + ', '.join(str(n) for n in (t2 > 1.5).sum(1)) + ' of 20')
    pooled = np.concatenate(share, 1)
    print(f'all {pooled.shape[1]} seeds: ' + ', '.join(f'{nm} {pooled[i].mean():.2f} (se {se(pooled[i]):.3f})' for i, nm in enumerate(names)))
    for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        d = [v[i] - v[j] for v in share + [pooled]]
        print(f'{names[i]} minus {names[j]}, paired: ' + ', '.join(f'{x.mean():+.3f} (se {se(x):.3f})' for x in d) + ' (the last one: all seeds)')
        assert i or all(x.mean() > 2 * se(x) for x in d)
    OUT['dqn'] = dict(marks=marks, val=val.mean(2).T.tolist(), valSe=(val.std(2, ddof=1) / np.sqrt(val.shape[2])).T.tolist(), rmsMed=np.median(rms, 2).T.tolist(),
                      top=top.max(1).tolist(), over=(top > 1.5).sum(1).tolist(), sets=[v.mean(1).tolist() for v in share], solved=[(val[-1, i] > 0.999).sum().item() for i in range(4)],
                      cells=[list(map(int, c)) for c in env['cells']], goal=env['goal'], v=exact.max(1).tolist(), pi=exact.argmax(1).tolist())


# ------------------------------------------------------------------ 7. maximization bias
def e_max(mu, sd):
    """Mean of the largest of independent normals N(mu_i, sd^2), by quadrature."""
    mu = np.asarray(mu, float)
    lo, hi = mu.min() - 9 * sd, mu.max() + 9 * sd
    return hi - quad(lambda x: np.prod(norm.cdf((x - mu) / sd)), lo, hi, limit=400)[0]


def p_best(mu, sd):
    mu = np.asarray(mu, float)
    f = lambda x, i: norm.pdf((x - mu[i]) / sd) / sd * np.prod(np.delete(norm.cdf((x - mu) / sd), i))
    return np.array([quad(f, mu.min() - 9 * sd, mu.max() + 9 * sd, args=(i,), limit=400)[0] for i in range(len(mu))])


def check_bias():
    head('7. Maximization bias')
    m10 = e_max(np.zeros(10), 1.0)
    rng = np.random.default_rng(0)
    x = rng.normal(-0.1, 1, (200_000, 10, 2, 10)).mean(3)     # 10 actions, two independent halves of 10 samples each
    full = x.mean(2).max(1)                                   # all 20 samples: maximum of the means
    dbl = np.take_along_axis(x[:, :, 1], x[:, :, 0].argmax(1)[:, None], 1)[:, 0]
    print(f'mean of the largest of 10 standard normals {m10:.4f}; with 20 samples per action the maximum of the means is biased by {m10 / np.sqrt(20):+.4f}')
    print(f'simulated, truth -0.1: single estimator {full.mean():.4f} (se {se(full):.4f}), double estimator {dbl.mean():.4f} (se {se(dbl):.4f})')
    assert abs(full.mean() - (-0.1 + m10 / np.sqrt(20))) < 4 * se(full) and abs(dbl.mean() + 0.1) < 4 * se(dbl)
    mu = np.array([0.5] + [0.0] * 9)                          # unequal means: now the double estimator is too low
    s1, s2 = np.sqrt(1 / 20), np.sqrt(1 / 10)
    print(f'one action better by 0.5: single {e_max(mu, s1) - 0.5:+.4f}, double {p_best(mu, s2) @ mu - 0.5:+.4f} (exact, 20 samples in all)')
    ex_draw = np.random.default_rng(3).normal(-0.1, 1, (10, 20))
    A, Bm = ex_draw[:, :10].mean(1), ex_draw[:, 10:].mean(1)
    OUT['bias'] = dict(m10=m10, single=full.mean(), double=dbl.mean(), n=20, uneq=[e_max(mu, s1) - 0.5, p_best(mu, s2) @ mu - 0.5],
                       A=A.tolist(), B=Bm.tolist(), all=ex_draw.mean(1).tolist())
    print(f'the scene\'s draw (seed 3): largest of the ten means {ex_draw.mean(1).max():.3f}; half A picks action {A.argmax() + 1} at {A.max():.3f}, half B says {Bm[A.argmax()]:.3f}')

    def figure(kind, runs=10_000, episodes=300, acts=10, lr=0.1, eps=0.1, seed=1):
        rng, k = np.random.default_rng(seed), np.arange(runs)
        QA, QB = np.zeros((2, runs, 2)), np.zeros((2, runs, acts))                 # A: 0 = left, 1 = right
        left, est = np.zeros(episodes), np.zeros(episodes)
        for e in range(episodes):
            q = QA.sum(0) + 1e-9 * rng.random((runs, 2))
            a = np.where(rng.random(runs) < eps, rng.integers(2, size=runs), q.argmax(1))
            go, coin = a == 0, rng.integers(2, size=runs)
            left[e] = go.mean()
            tie = 1e-9 * rng.random((runs, acts))
            if kind == 'q':
                QA[0, k, a] += lr * (np.where(go, QB[0].max(1), 0) - QA[0, k, a])
            elif kind == 'double':
                best = (QB[coin, k] + tie).argmax(1)
                QA[coin, k, a] += lr * (np.where(go, QB[1 - coin, k, best], 0) - QA[coin, k, a])
            else:                                            # as printed: both tables learn from every transition
                y = [QB[i, k, (QB[1 - i] + tie).argmax(1)] for i in (0, 1)]
                for i in (0, 1):
                    QA[i, k, a] += lr * (np.where(go, y[i], 0) - QA[i, k, a])
            b = np.where(rng.random(runs) < eps, rng.integers(acts, size=runs), (QB.sum(0) + tie).argmax(1))
            r = rng.normal(-0.1, 1, runs)
            for i in ((0,) if kind == 'q' else (0, 1)):
                use = go if kind != 'double' else go & (coin == i)
                QB[i, k, b] += np.where(use, lr * (r - QB[i, k, b]), 0)
            est[e] = (QA[0, :, 0] if kind == 'q' else QA.mean(0)[:, 0]).mean()
        return left, est
    rows = {}
    for kind in ('q', 'double', 'printed'):
        left, est = figure(kind)
        rows[kind] = dict(left=left.round(5).tolist(), est=est.round(5).tolist())
        peak = int(left.argmax())
        print(f'{kind:8s} 10,000 runs: left chosen at most {left.max():.3f} (episode {peak + 1}), {left[-1]:.3f} in episode 300; '
              f'mean estimate of Q(A, left) highest {est.max():+.3f}, at episode 300 {est[-1]:+.3f}; truth -0.100')
    a, b = np.array(rows['q']['left']), np.array(rows['printed']['left'])
    print(f'printed rule against Q-learning: largest difference over 300 episodes {np.abs(a - b).max():.1e}')
    assert np.abs(a - b).max() == 0 and max(rows['q']['left']) > 0.7 and max(rows['double']['est']) < 0.02
    keep = list(range(0, 300, 3)) + [299]
    OUT['fig28'] = dict(ep=[k + 1 for k in keep], **{k: dict(left=[v['left'][i] for i in keep], est=[v['est'][i] for i in keep]) for k, v in rows.items()},
                        peak={k: max(v['left']) for k, v in rows.items()}, last={k: v['left'][-1] for k, v in rows.items()},
                        estMax={k: max(v['est']) for k, v in rows.items()}, estLast={k: v['est'][-1] for k, v in rows.items()})


# ------------------------------------------------------------------ 8. prioritised replay
def check_per():
    head('8. Prioritised replay')
    n, g = 10, 0.9                                           # chain of n cells: the right action moves on, the wrong one ends with nothing; reward 1 at the end
    exact = np.zeros((n, 2)); exact[:, 1] = g ** (n - 1 - np.arange(n))
    data = []
    for m in range(2 ** n):                                  # every one of the 2^n action sequences once
        for s in range(n):
            a = (m >> s) & 1
            data.append((s, a, float(a == 1 and s == n - 1), s + 1, a == 0 or s == n - 1))
            if a == 0:
                break
    s, a, r, s2, end = (np.array(v) for v in zip(*data))
    print(f'chain of {n} cells: {len(data)} stored transitions, {int(r.sum())} of them with the reward')

    def run(alpha, seed, cap=60_000):
        rng, Q, N = np.random.default_rng(seed), np.zeros((n + 1, 2)), len(data)
        p, coarse = np.ones(N), None
        for t in range(1, cap + 1):
            if alpha == 0:
                i = rng.integers(N)
            else:
                c = p.cumsum()
                i = min(np.searchsorted(c, rng.random() * c[-1]), N - 1)
            d = r[i] + g * (not end[i]) * Q[s2[i]].max() - Q[s[i], a[i]]
            Q[s[i], a[i]] += 0.25 * d
            p[i] = (abs(d) + 1e-6) ** alpha
            if t % 10 == 0:
                mse = ((Q[:n] - exact) ** 2).mean()
                coarse = coarse or (t if mse < 1e-2 else None)
                if mse < 1e-3:
                    return coarse, t
        return coarse or cap, cap
    both = {al: np.array([run(al, seed) for seed in range(20)]) for al in (0.0, 0.6, 1.0)}
    res, loose = {al: v[:, 1] for al, v in both.items()}, {al: v[:, 0] for al, v in both.items()}
    print('step size 0.25, no correcting weights; median updates until the mean squared error is below 0.01: ' + ', '.join(f'alpha = {al}: {np.median(v):.0f}' for al, v in loose.items()))
    for al, v in res.items():
        print(f'alpha = {al}: updates until the mean squared error is below 0.001, median {np.median(v):.0f}, range {v.min()} to {v.max()} (20 seeds)')
    # the bias: one state, one action, reward 1 with probability 0.1; exact fixed points
    f = lambda q, al, be: 0.1 * (1 - q) ** (1 + al * (1 - be)) - 0.9 * q ** (1 + al * (1 - be))
    fixed = {k: brentq(f, 1e-6, 1 - 1e-6, args=v) for k, v in {'uniform': (0, 0), 'a06': (0.6, 0), 'a1': (1.0, 0), 'a1b1': (1.0, 1.0)}.items()}
    R = (np.arange(1000) < 100) * 1.0
    est = {}
    for beta in (0.0, 1.0):
        rng, q, tail = np.random.default_rng(0), 0.0, []
        for t in range(6000):
            i, w = ex.sample_prioritized(R - q, 32, 1.0, beta, rng)
            q += 0.02 * (w * (R[i] - q)).mean()
            tail.append(q)
        est[beta] = float(np.mean(tail[3000:]))
    print('a reward of 1 that comes one time in ten, value 0.1; exact resting points: ' + ', '.join(f'{k} {v:.4f}' for k, v in fixed.items())
          + f'; simulated alpha = 1: {est[0.0]:.4f} without weights, {est[1.0]:.4f} with beta = 1')
    assert np.isclose(fixed['a1'], 0.25) and np.isclose(fixed['a1b1'], 0.1) and abs(est[0.0] - 0.25) < 0.01 and abs(est[1.0] - 0.1) < 0.01
    OUT['per'] = dict(n=n, size=len(data), med={str(k): float(np.median(v)) for k, v in res.items()}, loose={str(k): float(np.median(v)) for k, v in loose.items()}, lo={str(k): int(v.min()) for k, v in res.items()},
                      hi={str(k): int(v.max()) for k, v in res.items()}, fixed=fixed, est=[est[0.0], est[1.0]])


# ------------------------------------------------------------------ 9. targets, dueling, n-step
def check_targets():
    head('9. One transition, several targets')
    qb, q = np.array([[1.0, 3.0, 2.0], [1.5, 2.6, 0.8]]), np.array([[1.2, 2.0, 2.4], [1.9, 1.7, 0.5]])
    y = {k: ex.target(k, torch.tensor([1.0]), torch.tensor([0.0]), 0.9, torch.tensor(qb)[:, None], torch.tensor(q)[:, None]).item() for k in ('dqn', 'double', 'clipped', 'redq')}
    hand = dict(dqn=1 + 0.9 * 3.0, double=1 + 0.9 * 2.0, clipped=1 + 0.9 * min(2.0, 1.5), redq=1 + 0.9 * 2.6)
    assert all(np.isclose(y[k], hand[k]) for k in y)
    print(y)
    OUT['targets'] = y
    # dueling: two head outputs with the same sum
    V, A = 2.0, np.array([1.0, 0.0, -1.0])
    assert np.allclose(V + A, (V + 5) + (A - 5)) and np.allclose((V + A - A.max()), (V + (A - 5) - (A - 5).max()))
    print(f'dueling: V = 2, Adv = (1, 0, -1) and V = 7, Adv = (-4, -5, -6) give the same sum {V + A}; minus the max {V + A - A.max()}, minus the mean {V + A - A.mean()}')


# ------------------------------------------------------------------ the self-checks that are not covered above
def check_self():
    head('Self-check 1: a fork with a detour (-1) and an edge (0, then a slip costs 10), two actions, gamma = 1')
    env = dict(nxt=np.array([[0, 1], [1, 1]]), rew=np.array([[-1.0, 0.0], [0.0, -10.0]]), done=np.array([[True, False], [True, True]]))
    q = lambda eps: ex.dp(env, 1.0, eps=eps)
    for eps in (0.0, 0.1, 0.2, 0.3):
        print(f'epsilon {eps}: Q(fork, detour) {q(eps)[0, 0]:.2f}, Q(fork, edge) {q(eps)[0, 1]:.2f}')
        assert np.isclose(q(eps)[0, 1], -5 * eps)
    edge, det = 0.85 * -1.5 + 0.15 * -1, 0.85 * -1 + 0.15 * -1.5
    print(f'mean return while acting with epsilon = 0.3: greedy in Q* {edge:.3f}, greedy in the SARSA values {det:.3f}')

    head('Self-check 4: a two-step target from someone else\'s data, gamma = 0.9')
    rng = np.random.default_rng(0)
    for share, name in ((0.5, 'half the time wrong'), (0.95, 'epsilon-greedy with epsilon = 0.1')):
        y = 0.9 * (rng.random(100_000) < share)
        print(f'{name}: mean two-step target {y.mean():.3f} (se {se(y):.3f}), exact {0.9 * share:.3f}; Q*(s0, a0) = 0.900')
        assert abs(y.mean() - 0.9 * share) < 4 * se(y)


# ------------------------------------------------------------------ 10. hindsight
def check_her():
    head('10. Hindsight relabelling on an open 9 x 9 grid, 16 moves per episode, reward 1 at the goal only')
    N, T, S, K, g, eps, lr = 9, 16, 81, 20, 0.95, 0.2, 0.5
    nxt = np.array([[min(max(s // N + dr, 0), N - 1) * N + min(max(s % N + dc, 0), N - 1) for dr, dc in ex.MOVES] for s in range(S)])
    dist = np.abs(np.arange(S)[:, None] // N - np.arange(S)[None] // N) + np.abs(np.arange(S)[:, None] % N - np.arange(S)[None] % N)
    assert dist.max() == T                                   # so the best policy reaches every goal in time
    pairs = [(s, h) for s in range(S) for h in range(S) if s != h]
    ps, pg = np.array(pairs).T

    def success(Q, rng):
        out = []
        for i in range(K):
            act, s, ok = (Q[i] + 1e-12 * rng.random(Q[i].shape)).argmax(-1), ps.copy(), np.zeros(len(ps), bool)
            for _ in range(T):
                s = np.where(ok, s, nxt[s, act[s, pg]])
                ok |= s == pg
            out.append(ok.mean())
        return np.array(out)

    def learn(mode, episodes=4000, marks=(0, 250, 500, 1000, 1500, 2000, 3000, 4000)):
        rng, Q, k, curve, seen = np.random.default_rng(0), np.zeros((K, S, S, 4)), np.arange(K), [], 0
        for e in range(episodes + 1):
            if e in marks:
                curve.append(success(Q, np.random.default_rng(9)))
            s = rng.integers(S, size=K)
            goal = (s + 1 + rng.integers(S - 1, size=K)) % S
            tr, L, alive = np.zeros((T, 3, K), int), np.zeros(K, int), np.ones(K, bool)
            for t in range(T):
                a = np.where(rng.random(K) < eps, rng.integers(4, size=K), (Q[k, s, goal] + 1e-9 * rng.random((K, 4))).argmax(1))
                tr[t] = s, a, nxt[s, a]
                L += alive
                s = tr[t, 2]
                alive &= s != goal
            seen += (e < episodes) * (~alive).mean() / episodes
            final = tr[L - 1, 2, k]
            for m, h in enumerate((goal,) if mode == 'off' else (goal, final)):
                hit = (tr[:, 2] == h) & (np.arange(T)[:, None] < L)
                last = np.where(hit.any(0), hit.argmax(0), L - 1)
                if mode == 'bug' and m == 1:
                    last = L - 1                             # self-check 5: every old row is copied, with its old reward and flag
                for t in reversed(range(T)):                 # newest transition first
                    s0, a0, s1 = tr[t]
                    end = s1 == (goal if mode == 'bug' else h)
                    y = np.where(end, 1.0, g * Q[k, s1, h].max(1))
                    Q[k, s0, h, a0] += np.where(t <= last, lr * (y - Q[k, s0, h, a0]), 0)
        return np.array(curve), seen, list(marks), Q
    res = {}
    for mode in ('off', 'on', 'bug'):
        c, seen, marks, Q = learn(mode)
        res[mode] = dict(mean=c.mean(1).tolist(), se=se(c, 1).tolist(), seen=seen)
        print(f'relabelling {mode:3s}: success over all start and goal pairs ' + ' '.join(f'{m}:{v:.3f}' for m, v in zip(marks, c.mean(1))) + f' (se at the end {se(c[-1]):.3f}); episodes that met a reward {seen:.3f}')
        if mode == 'on':
            tried = Q > 0
            exact = g ** (np.abs(nxt[:, None, :] // N - np.arange(S)[None, :, None] // N) + np.abs(nxt[:, None, :] % N - np.arange(S)[None, :, None] % N))
            assert (Q[:, dist > 0] <= exact[dist > 0] + 1e-9).all()          # no estimate exceeds the known answer
            print(f'  the learned values never exceed the exact ones; {tried[:, dist > 0].mean():.2f} of the entries are positive')
    assert res['on']['mean'][-1] > res['off']['mean'][-1] + 0.1 and abs(res['bug']['mean'][-1] - res['off']['mean'][-1]) < 0.03
    OUT['her'] = dict(marks=marks, **res)


# ------------------------------------------------------------------ 11. normalisation
def check_norm():
    head('11. LayerNorm and extrapolation (Section 2.5.2.9, Figure 2.7)')
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1000, 64)) * 3
    ln = torch.nn.functional.layer_norm(torch.tensor(x), (64,), eps=1e-12).numpy()
    print(f'norm of a LayerNorm output with 64 units: {np.linalg.norm(ln, axis=1).min():.4f} to {np.linalg.norm(ln, axis=1).max():.4f} (sqrt 64 = 8)')
    assert np.allclose(np.linalg.norm(ln, axis=1), 8)
    one = np.ones(4)
    good, printed = one / np.sqrt((one ** 2).mean()), one / (np.sqrt((one ** 2).sum()) / 4)
    t = torch.nn.functional.rms_norm(torch.tensor(one), (4,)).numpy()
    print(f'RMSNorm of (1, 1, 1, 1): {good[0]:.1f} by the definition and by torch ({t[0]:.1f}); the footnote as printed gives {printed[0]:.1f}')
    assert np.allclose(good, t) and np.isclose(printed[0], 2)

    def fit(use_ln, K=20, H=128, steps=1500):
        torch.manual_seed(0)
        gen = np.random.default_rng(0)
        r, th = 0.5 * np.sqrt(gen.random((K, 256))), 2 * np.pi * gen.random((K, 256))
        X = torch.tensor(np.stack([r * np.cos(th), r * np.sin(th)], -1), dtype=torch.float32)
        Y = torch.tensor(r, dtype=torch.float32)
        W = [torch.randn(K, 2, H), torch.randn(K, 1, H), torch.randn(K, H, H) * (2 / H) ** 0.5, torch.zeros(K, 1, H), torch.randn(K, H, 1) * H ** -0.5, torch.zeros(K, 1, 1)]
        for w in W:
            w.requires_grad_()
        nl = (lambda h: torch.relu(torch.nn.functional.layer_norm(h, (H,)))) if use_ln else torch.relu
        f = lambda x: (nl(nl(x @ W[0] + W[1]) @ W[2] + W[3]) @ W[4] + W[5])[..., 0]
        opt = torch.optim.Adam(W, lr=1e-3)
        for _ in range(steps):
            loss = (f(X) - Y).square().mean(1).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        radii = [0.0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5]
        ang = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        out = []
        with torch.no_grad():
            for rad in radii:
                p = torch.tensor(np.stack([rad * np.cos(ang), rad * np.sin(ang)], -1), dtype=torch.float32).expand(K, -1, -1)
                out.append(f(p).mean(1).numpy())
            rmse = (f(X) - Y).square().mean(1).sqrt().numpy()
        return radii, np.array(out), rmse
    rows = {}
    for nm, use in (('plain', False), ('ln', True)):
        radii, v, rmse = fit(use)
        rows[nm] = dict(mean=v.mean(1).tolist(), se=se(v, 1).tolist())
        print(f'{nm:5s} fit error on the data {rmse.mean():.4f}; mean output on the circle of radius ' + ', '.join(f'{r}: {m:.2f}' for r, m in zip(radii, v.mean(1))) + f' (20 seeds, se at radius 5 {se(v[-1]):.3f})')
    OUT['norm'] = dict(radii=radii, **rows)


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return float(f'{float(v):.6g}')


if __name__ == '__main__':
    if sys.argv[1:] == ['second']:
        sys.exit(second_run())
    print('Checks for Chapter 2, second half (books/murphy-rl-overview/checks/ch02b_checks.py)')
    for fn in (check_ledge, check_column, check_trace, check_triad, check_baird, check_dqn, check_bias, check_per, check_targets, check_self, check_her, check_norm):
        t = time.time()
        fn()
        print(f'({fn.__name__} took {time.time() - t:.1f} s)', file=sys.stderr)
    path = HERE.parent / 'assets' / 'ch02b-data.js'
    path.write_text('// Written by checks/ch02b_checks.py. Do not edit.\nwindow.CH02B = ' + json.dumps(clean(OUT), separators=(',', ':')) + ';\n')
    print('\nall assertions passed')
    print(f'{time.time() - T0:.0f} s in all', file=sys.stderr)
