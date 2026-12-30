"""Implementation examples for Chapter 7b of the Murphy RL companion (Sections 7.5 to 7.8).

    .venv/bin/python books/murphy-rl-overview/code/ch07b_examples.py > books/murphy-rl-overview/data/ch07b-examples-2026-12-22.txt

The regions between markers are copied into the page by tools/listings.py. main() tests every one of them against a known answer.
"""
import itertools
from fractions import Fraction

import numpy as np

# ---------------------------------------------------------------- four rooms (Sutton, Precup and Singh, 1999)
ROOMS = ['.....#.....',
         '.....#.....',
         '...........',
         '.....#.....',
         '.....#.....',
         '#.####.....',
         '.....###.##',
         '.....#.....',
         '.....#.....',
         '...........',
         '.....#.....']
CELLS = [(r, c) for r, row in enumerate(ROOMS) for c, x in enumerate(row) if x == '.']
ID = {rc: i for i, rc in enumerate(CELLS)}
MOVES = {'U': (-1, 0), 'D': (1, 0), 'L': (0, -1), 'R': (0, 1)}
HALLS = {'N': (2, 5), 'E': (6, 8), 'S': (9, 5), 'W': (5, 1)}


def room_of(rc):
    """0 upper left, 1 upper right, 2 lower left, 3 lower right, None for a hallway."""
    if rc in HALLS.values():
        return None
    r, c = rc
    return (0 if r < 5 else 2) if c < 5 else (1 if r < 6 else 3)


DOORS = {0: 'NW', 1: 'NE', 2: 'WS', 3: 'ES'}


def moves(success=2 / 3):
    """P[s, a, s2]: the chosen move happens with probability `success`, each other one with a third of the rest."""
    n = len(CELLS)
    P = np.zeros((n, 4, n))
    for s, (r, c) in enumerate(CELLS):
        go = [ID.get((r + dr, c + dc), s) for dr, dc in MOVES.values()]
        for a in range(4):
            for b in range(4):
                P[s, a, go[b]] += success if a == b else (1 - success) / 3
    return P


def task(P, goal):
    """Reward 1 for entering the goal; the episode ends there (an absorbing cell that pays nothing)."""
    P, g = P.copy(), ID[goal]
    R = P[:, :, g].copy()
    P[g], R[g] = 0, 0
    P[g, :, g] = 1
    return P, R


# [region: options]
def option_model(P, R, pi, beta, gamma):
    """The model of one option, exactly. P[s, a, s2], R[s, a], pi[s] = action,
    beta[s] = chance of stopping on arrival in s.
    R_w[s]     = E[discounted reward until the option stops | started in s]            (7.34)
    T_w[s, s2] = sum over k of gamma^k * P(it stops after k steps, in s2 | from s)     (7.35)"""
    n = len(pi)
    Ppi, Rpi = P[np.arange(n), pi], R[np.arange(n), pi]
    go_on = gamma * Ppi * (1 - beta)  # one more step, and the option has not stopped
    A = np.linalg.inv(np.eye(n) - go_on)                  # 1 + go_on + go_on^2 + ...
    return A @ Rpi, A @ (gamma * Ppi * beta)


def plan(models, n, sweeps, V0=0.0, fixed=()):
    """Value iteration in which a choice may last many steps. models = [(R_w, T_w, ok[s])]."""
    V, history = np.full(n, float(V0)), []
    V[list(fixed)] = 0                                    # cells where the episode is over
    for _ in range(sweeps):
        history.append(V)
        Q = np.array([np.where(ok, Rw + Tw @ V, -np.inf) for Rw, Tw, ok in models])
        V = Q.max(0)  # the maximum of (7.36) over the options
        V[list(fixed)] = 0
    return np.array(history + [V])
# [end]


def primitive_models(P, R, gamma):
    ok = np.ones(P.shape[0], bool)
    return [(R[:, a], gamma * P[:, a], ok) for a in range(P.shape[1])]


def hallway_options(P, gamma, last=False):
    """Eight options (pi, beta, start): in each room, walk to one of its two hallways. An option stops outside its room.
    `last` breaks ties between equally good moves towards the last move instead of the first."""
    n, out = len(CELLS), []
    for room, doors in DOORS.items():
        inside = np.array([room_of(rc) == room for rc in CELLS])
        for door, other in (doors, doors[::-1]):
            h, start = ID[HALLS[door]], inside.copy()
            start[ID[HALLS[other]]] = True
            V = np.zeros(n)
            for _ in range(400):                          # best discounted chance to leave by this door
                Q = gamma * (P @ np.where(inside, V, 0) + P[:, :, h])
                V = np.where(start, Q.max(1), 0)
            Q = np.round(Q, 10)
            pi = 3 - Q[:, ::-1].argmax(1) if last else Q.argmax(1)
            out.append(dict(room=room, door=door, pi=pi, beta=1.0 - inside, start=start))
    return out


def option_models(P, R, gamma, opts, goal):
    """The models of the hallway options in a task: they also stop in the goal, because the episode does."""
    out = []
    for o in opts:
        beta = o['beta'].copy()
        beta[ID[goal]] = 1
        out.append((*option_model(P, R, o['pi'], beta, gamma), o['start']))
    return out


# ---------------------------------------------------------------- imitation: a road with wind
WIDE = 4                                                  # lane positions -4 .. 4, index 0 .. 8


def road(wind=0.3):
    """P[x, a, x2] for a car at lane position x: the driver moves by a - 1, then the wind may push one step to a random side.
    Cost 1 for every step that starts off the road, |x| >= 3."""
    n = 2 * WIDE + 1
    P = np.zeros((n, 3, n))
    for x in range(n):
        for a in range(3):
            for w, p in ((-1, wind / 2), (0, 1 - wind), (1, wind / 2)):
                P[x, a, min(max(x + a - 1 + w, 0), n - 1)] += p
    return P, (np.abs(np.arange(n) - WIDE) >= 3).astype(float)


EXPERT = 1 - np.sign(np.arange(2 * WIDE + 1) - WIDE)       # steer to the middle: action 2 right, 1 straight, 0 left


def episode_cost(P, cost, pi, T, start=WIDE):
    """Exact expected cost of T steps. pi[x, a]."""
    d, total = np.eye(len(cost))[start], 0.0
    M = np.einsum('xa,xay->xy', pi, P)
    for _ in range(T):
        total += d @ cost
        d = d @ M
    return total


# [region: dagger]
def fit(states, labels, n, k):
    """The cloned policy: the expert's label in a state with data, elsewhere a uniform guess."""
    pi = np.full((n, k), 1 / k)
    for s in set(states):
        pi[s] = np.eye(k)[labels[states.index(s)]]
    return pi


def imitate(P, expert, T, rounds, rng, dagger, start, slip):
    """Each round drives one episode of T steps and stores the expert's action for every state.
    Cloning: the expert drives in every round. DAgger: from round two on the learner drives.
    The learner is imperfect: with chance `slip` it does something random, everywhere."""
    n, k, _ = P.shape
    D, policies = ([], []), []
    driver = np.eye(k)[expert]
    for _ in range(rounds):
        s = start
        for _ in range(T):
            D[0].append(s)
            D[1].append(expert[s])  # the question that DAgger needs answered
            a = rng.choice(k, p=driver[s])
            s = rng.choice(n, p=P[s, a])
        policies.append((1 - slip) * fit(*D, n, k) + slip / k)
        if dagger:
            driver = policies[-1]
    return policies
# [end]


def chain_cost(T, eps, back):
    """Expected number of steps off the road in T steps. On the road the learner errs with chance eps per step, off the road
    it finds back with chance `back` per step."""
    off, total = 0.0, 0.0
    for _ in range(T):
        off = off * (1 - back) + (1 - off) * eps
        total += off
    return total


# ---------------------------------------------------------------- inverse RL on a road map
MAP = {'S': {'up': 'A', 'down': 'B'}, 'A': {'up': 'G', 'down': 'C'}, 'B': {'up': 'C', 'down': 'G'}, 'C': {'on': 'G'}}
ROADS = [(s, a) for s in MAP for a in MAP[s]]


def routes():
    out = []

    def walk(s, path):
        if s == 'G':
            out.append(path)
        else:
            for a, s2 in MAP[s].items():
                walk(s2, path + [(s, a)])
    walk('S', [])
    return out


# [region: maxent]
def maxent_irl(counts, target, steps=4000, lr=0.5):
    """counts[tau, f] = how often route tau uses feature f; target[f] = the expert's average.
    Model (7.44): p(tau) proportional to exp(counts @ theta).
    Gradient steps on the loss (7.45) with the exact Z."""
    theta = np.zeros(counts.shape[1])
    for _ in range(steps):
        score = counts @ theta
        p = np.exp(score - score.max())
        p /= p.sum()
        theta += lr * (target - p @ counts)  # what the expert uses minus what the model uses
    return theta, p
# [end]


# ---------------------------------------------------------------- offline RL on tables
# [region: expectile]
def expectile(q, w, tau):
    """argmin over v of sum_i w_i |tau - 1(q_i < v)| (q_i - v)^2.
    The condition is a balance: tau times the weighted excess above v equals 1 - tau times
    the shortfall below. Between two neighbouring q it is linear in v."""
    pairs = sorted(zip(q, w))
    for i in range(len(pairs)):                            # suppose pairs 0 .. i lie below v
        g = [(1 - tau) * wi if j <= i else tau * wi for j, (_, wi) in enumerate(pairs)]
        v = sum(gj * qj for gj, (qj, _) in zip(g, pairs)) / sum(g)
        if pairs[i][0] - 1e-12 <= v and (i + 1 == len(pairs) or v <= pairs[i + 1][0] + 1e-12):
            return float(v)
    raise ValueError('no solution')
# [end]


def grid_world(success=0.8):
    """A river bank, 4 x 6 cells. Start lower left, goal lower right (+1). Four water cells between them (-1). Both end the episode."""
    rows, cols = 4, 6
    cells = [(r, c) for r in range(rows) for c in range(cols)]
    ids = {rc: i for i, rc in enumerate(cells)}
    start, goal, water = ids[3, 0], ids[3, 5], [ids[3, c] for c in range(1, 5)]
    n = len(cells)
    P, R = np.zeros((n, 4, n)), np.zeros((n, 4))
    for s, (r, c) in enumerate(cells):
        if s == goal or s in water:
            P[s, :, s] = 1
            continue
        go = [ids.get((r + dr, c + dc), s) for dr, dc in MOVES.values()]
        for a in range(4):
            for b in range(4):
                p = success if a == b else (1 - success) / 3
                P[s, a, go[b]] += p
                R[s, a] += p * ((go[b] == goal) - (go[b] in water))
    return dict(P=P, R=R, start=start, goal=goal, water=water, end=[goal, *water], rows=rows, cols=cols, cells=cells)


def solve(P, R, gamma, allowed=None, sweeps=400):
    """Q* of a table. allowed[s, a]: actions that may be used."""
    Q = np.zeros(R.shape)
    for _ in range(sweeps):
        V = (Q if allowed is None else np.where(allowed, Q, -np.inf)).max(1)
        Q = R + gamma * P @ V
    return Q


def evaluate(P, R, pi, gamma):
    M = np.einsum('sa,sat->st', pi, P)
    return np.linalg.solve(np.eye(len(R)) - gamma * M, (pi * R).sum(1))


# [region: offline]
def backup(D, V, gamma):
    """r + gamma * mean V(s2) over the data of each pair. D: mean rewards r, frequencies P."""
    return D['r'] + gamma * D['P'] @ V


def cql_state(y, pib, alpha):
    """The minimiser of alpha * (log sum exp Q - pib @ Q) + pib @ (Q - y)^2 in one state:
    (7.56) with the penalty (7.59). A gradient of zero means
    Q = y - alpha / 2 * (mu / pib - 1) with mu = softmax(Q). Newton's method finds it."""
    Q = y - 0.0
    for _ in range(100):
        mu = np.exp(Q - Q.max())
        mu /= mu.sum()
        grad = alpha * (mu - pib) + 2 * pib * (Q - y)
        if np.abs(grad).max() < 1e-10:
            break
        step = np.linalg.solve(alpha * (np.diag(mu) - np.outer(mu, mu)) + 2 * np.diag(pib), grad)
        Q = Q - step / max(1.0, np.abs(step).max())        # never more than 1 at a time
    return Q


def offline(D, method, knob, gamma, guess, sweeps=400, tol=1e-6):
    """Learn from the counts N[s, a] and D alone. Returns Q, a policy and V.
    guess[s, a] stands for what a network would say about a pair without data.
    Every method plays uniformly in states without data and knows which cells end the episode."""
    N, seen = D['N'], D['N'] > 0
    has = seen.any(1)
    pib = N / np.maximum(N.sum(1, keepdims=True), 1)
    n, k = N.shape
    V, no = np.zeros(n), -1e9
    pi = np.full((n, k), 1 / k)
    for _ in range(sweeps):
        V_old = V
        y = np.where(seen, backup(D, V, gamma), guess)
        if method == 'naive':  # the maximum over all actions, data or not
            Q = y
            V = Q.max(1)
        elif method == 'support':  # only actions with a share of at least `knob`
            Q = np.where(seen & (pib >= min(knob, 0.25)), y, no)
            V = Q.max(1)
        elif method == 'kl':  # (7.49), (7.50) with the KL divergence, solved exactly
            Q = np.where(seen, y, no)
            top = Q.max(1)
            w = pib * np.exp((Q - top[:, None]) / knob)
            V = top + knob * np.log(np.where(has, w.sum(1), 1))
        elif method == 'cql':  # pairs without data sink without limit
            Q = np.full((n, k), no)
            for s in np.flatnonzero(has):
                Q[s, seen[s]] = cql_state(y[s, seen[s]], pib[s, seen[s]], knob)
            V = Q.max(1)
        elif method == 'iql':  # V is an expectile over the actions in the data
            Q = np.where(seen, y, no)
            V = np.array([expectile(Q[s, seen[s]], pib[s, seen[s]], knob[0]) if has[s] else 0
                          for s in range(n)])
            w = pib * np.exp((Q - Q.max(1, keepdims=True)) / knob[1])    # the policy, as in AWR
        elif method == 'model':  # penalty for doubt, worst case if no data
            Q = np.where(seen, y - knob / np.sqrt(np.maximum(N, 1)), -1.0)
            V = np.maximum(Q.max(1), -1.0)
        V = np.where(has, V, D['blank'])
        V[D['end']] = 0
        if np.abs(V - V_old).max() < tol:
            break
    if method in ('kl', 'iql'):
        pi[has] = (w / w.sum(1, keepdims=True).clip(1e-300))[has]
    else:
        pi[has] = np.eye(k)[Q.argmax(1)][has]
    return Q, pi, V
# [end]


def collect(W, pib, episodes, rng, cap=60):
    """Run a behaviour policy and count. Data: N, mean reward, empirical transition frequencies."""
    P, R = W['P'], W['R']
    n, k, _ = P.shape
    C = np.zeros((n, k, n))
    cp, cpi = P.cumsum(-1), pib.cumsum(-1)
    for _ in range(episodes):
        s = W['start']
        for _ in range(cap):
            a = min(int((cpi[s] < rng.random()).sum()), k - 1)
            s2 = min(int((cp[s, a] < rng.random()).sum()), n - 1)
            C[s, a, s2] += 1
            s = s2
            if s in W['end']:
                break
    N = C.sum(-1)
    pay = np.zeros(n)
    pay[W['goal']], pay[W['water']] = 1, -1
    Ph = C / np.maximum(N, 1)[..., None]
    return dict(N=N, P=Ph, r=Ph @ pay, end=W['end'], blank=0.0)


# ---------------------------------------------------------------- sequence models on tables
# [region: rtg]
def clone_given_return(paths, given):
    """What a perfect return-conditioned model learns: P(a_t | s_t, return to go).
    paths = [(probability, [(s, a, r), ...])]. Returns policy[s, rtg] = {a: probability}."""
    table = {}
    for p, path in paths:
        togo = sum(r for _, _, r in path)
        for s, a, r in path:
            cell = table.setdefault((s, given(s, a, togo)), {})
            cell[a] = cell.get(a, 0) + p
            togo -= r
    return {k: {a: v / sum(c.values()) for a, v in c.items()} for k, c in table.items()}
# [end]


# ---------------------------------------------------------------- general RL
# [region: aixi]
def aixi(programs, history, m, actions):
    """(7.62) for a finite list of programs [(prior, step)], where
    step(actions so far) = (observation, reward). Returns {action: expected reward to time m}."""
    acts, seen = [a for a, _ in history], [x for _, x in history]
    alive = [(w, f) for w, f in programs
             if all(f(acts[:t + 1]) == seen[t] for t in range(len(seen)))]  # likelihood 1 or 0

    def value(acts, alive):
        if len(acts) == m or not alive:
            return 0.0
        return max(after(acts, alive, a) for a in actions)

    def after(acts, alive, a):
        groups = {}  # programs that agree on the next observation and reward
        for w, f in alive:
            groups.setdefault(f(acts + [a]), []).append((w, f))
        return sum(sum(w for w, _ in g) * x[1] + value(acts + [a], g) for x, g in groups.items())
    z = sum(w for w, _ in alive)
    return {a: after(acts, alive, a) / z for a in actions}
# [end]


def two_buttons(short=3, long=6):
    """Two programs for a machine with the actions 'stay' and 'press'. Both pay 0.3 for staying, for ever or until a press.
    'locked': after a press nothing is ever paid again. 'open': after a press every step pays 1."""
    def world(after):
        return lambda acts: ('dark' if 'press' in acts else 'light', after if 'press' in acts else 0.3)
    return [(2.0 ** -short, world(0.0)), (2.0 ** -long, world(1.0))]


# ---------------------------------------------------------------- self-check
# [region: bug]
def learn_options_as_written(models, n, gamma, rng, updates=200_000, lr=0.02):
    """Q-learning over options. models[s][w](rng) runs option w from s and returns its rewards
    r_0, r_1, ... and the state where it stopped."""
    Q = [{w: 0.0 for w in m} for m in models]
    for _ in range(updates):
        s = rng.integers(n)
        w = rng.choice(list(models[s]))
        rewards, s2 = models[s][w](rng)
        y = sum(gamma ** k * r for k, r in enumerate(rewards))
        y += gamma * max(Q[s2].values(), default=0.0)
        Q[s][w] += lr * (y - Q[s][w])
    return Q
# [end]


def main():
    P0 = moves()
    P, R = task(P0, HALLS['E'])
    assert len(CELLS) == 104 and np.allclose(P0.sum(-1), 1)
    opts = hallway_options(P0, 0.9)
    prim, macro = primitive_models(P, R, 0.9), option_models(P, R, 0.9, opts, HALLS['E'])
    g = ID[HALLS['E']]
    star = plan(prim, 104, 400, fixed=[g])[-1]
    both = plan(prim + macro, 104, 400, fixed=[g])[-1]
    # the model against simulation
    rng = np.random.default_rng(0)
    o, s0 = opts[0], ID[0, 0]
    Rw, Tw, _ = macro[0]
    tot = np.zeros(104)
    for _ in range(20000):
        s, k = s0, 0
        while True:
            s, k = rng.choice(104, p=P[s, o['pi'][s]]), k + 1
            if o['beta'][s] == 1 or s == g:
                break
        tot[s] += 0.9 ** k / 20000
    print(f'options: V* and the value with options added agree to {abs(star - both).max():.1e}')
    print(f'options: T_w(N hallway | corner) = {Tw[s0, ID[HALLS["N"]]]:.4f}, 20,000 simulated runs {tot[ID[HALLS["N"]]]:.4f}')
    assert abs(star - both).max() < 1e-10 and abs(tot - Tw[s0]).max() < 0.01

    Pr, cost = road()
    a = imitate(Pr, EXPERT, 25, 6, np.random.default_rng(1), True, WIDE, 0.1)
    full = episode_cost(Pr, cost, np.eye(3)[EXPERT], 100)
    print(f'imitation: expert {full:.4f}, DAgger after 6 rounds of one run {episode_cost(Pr, cost, a[-1], 100):.4f}, uniform guess '
          f'{episode_cost(Pr, cost, np.full((9, 3), 1 / 3), 100):.2f} steps off the road in 100')

    paths = routes()
    C = np.array([[p.count(f) for f in ROADS] for p in paths], float)
    true = np.array([0.5, 0.2, 0.3, 1.0, 0.1, 0.9, 0.4])
    pt = np.exp(C @ true)
    pt /= pt.sum()
    th, p = maxent_irl(C, pt @ C)
    print(f'maximum entropy IRL: largest error of the route probabilities {abs(p - pt).max():.1e}; largest error of the rewards {abs(th - true).max():.2f}')
    assert abs(p - pt).max() < 1e-8

    v = expectile([0, 1], [0.5, 0.5], 0.9)
    print(f'expectile of 0 and 1 at 0.9: {v:.4f}')
    grid = np.linspace(-1, 3, 400001)
    for tau in (0.3, 0.7, 0.95):
        q, w = np.array([0.2, 1.4, 2.0, 0.9]), np.array([0.4, 0.3, 0.1, 0.2])
        L = sum(wi * np.where(qi < grid, 1 - tau, tau) * (qi - grid) ** 2 for qi, wi in zip(q, w))
        assert abs(grid[L.argmin()] - expectile(q, w, tau)) < 2e-5
    assert abs(v - 0.9) < 1e-12

    y, pib = np.array([0.5, 0.6, 0.2]), np.array([0.7, 0.1, 0.2])
    Q = cql_state(y, pib, 0.5)
    mu = np.exp(Q) / np.exp(Q).sum()
    print(f'CQL in one state: {Q.round(4)}, closed form off by {abs(Q - (y - 0.25 * (mu / pib - 1))).max():.1e}')
    assert abs(Q - (y - 0.25 * (mu / pib - 1))).max() < 1e-9
    W = grid_world()
    D = dict(N=np.full((24, 4), 1e6), P=W['P'], r=W['R'], end=W['end'], blank=0.0)     # all data one could wish for
    Qs = solve(W['P'], W['R'], 0.95)
    for m, k in (('naive', 0), ('support', 0.0), ('kl', 1e-3), ('cql', 1e-9), ('iql', (1 - 1e-9, 0.01)), ('model', 0.0)):
        _, pi, V = offline(D, m, k, 0.95, np.zeros((24, 4)), 400)
        print(f'offline {m}: with perfect data and a weak setting the values differ from V* by at most {abs(V - Qs.max(1)).max():.4f}')
        assert abs(V - Qs.max(1)).max() < (0.02 if m == 'kl' else 1e-4)

    paths = [(0.5, [('s', 'safe', 5)]), (0.1, [('s', 'bet', 10)]), (0.4, [('s', 'bet', 0)])]
    print('return-conditioned clone:', {k: v for k, v in clone_given_return(paths, lambda s, a, g: g).items()})
    A = aixi(two_buttons(), [], 5, ['stay', 'press'])
    print('expectimax with two programs, 5 steps:', {k: round(v, 4) for k, v in A.items()})
    assert abs(A['press'] - 5 / 9) < 1e-12 and abs(A['stay'] - 1.5) < 1e-12
    print('all assertions passed')


if __name__ == '__main__':
    main()
