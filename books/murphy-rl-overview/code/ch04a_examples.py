"""Implementation examples for "Model-Based RL: Planning with a Model" (Murphy RL overview, Chapter 4, Sections 4.1 to 4.3).

    .venv/bin/python books/murphy-rl-overview/code/ch04a_examples.py

Each region between `# [region: name]` and `# [end]` is shown on the page. main() runs every one of them against a known
answer: a Bellman equation solved exactly, minimax, the Riccati recursion, a Gaussian integral or the counts of the data.
Unit of work on the whole page: one model call = one next state (with its reward) obtained from a state and an action.
"""
import math

import numpy as np


# ---------------------------------------------------------------- Section 4.1: Algorithms 12, 13, 14
# [region: rollout]
def rollout(s, policy, T, model, rng):
    """Algorithm 13. model(s, a, rng) returns (reward, next state), so it is the real world or a guess."""
    path = []
    for _ in range(T):
        a = policy(s, rng)
        r, s2 = model(s, a, rng)
        path.append((s, a, r, s2))
        s = s2
    return path


class CountModel:
    """Algorithm 14 for tables. The model that minimises the negative log-likelihood is the share of
    each outcome in the data, so an update is a count and needs no gradient."""

    def __init__(self):
        self.seen = {}                                       # (s, a) -> list of (r, s2)

    def update(self, path):
        for s, a, r, s2 in path:
            self.seen.setdefault((s, a), []).append((r, s2))

    def __call__(self, s, a, rng):
        outcomes = self.seen[s, a]
        return outcomes[rng.integers(len(outcomes))]
# [end]


# [region: agent]
def mbrl_agent(env, Q, steps, rng, T=1, replay=0, imagine=0, eta=0.5, gamma=0.95, eps=0.1):
    """Algorithm 12 with Q-learning as the off-policy update. Two of its switches are numbers here:
    replay  = stored real transitions replayed after every real step (lines 22 to 24),
    imagine = imagined trajectories of length T after every real step (lines 25 to 27)."""
    model, data, s = CountModel(), [], env.start

    def act(s, rng):
        if rng.random() < eps:
            return int(rng.integers(Q.shape[1]))
        return int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))

    def known(s, rng):                                       # inside the model: only actions it has seen
        a = act(s, rng)
        while (s, a) not in model.seen:
            a = int(rng.integers(Q.shape[1]))
        return a

    def learn(path):
        for s, a, r, s2 in path:
            Q[s, a] += eta * (r + gamma * Q[s2].max() - Q[s, a])

    calls = 0
    for _ in range(steps):
        real = rollout(s, act, 1, env, rng)                  # line 7: one real step
        s = env.start if real[-1][-1] == env.goal else real[-1][-1]
        data += real
        model.update(real)                                   # line 12
        learn(real)                                          # the newest real transition
        for _ in range(replay):
            learn([data[rng.integers(len(data))]])           # lines 23, 24
        for _ in range(imagine):
            x = data[rng.integers(len(data))][0]             # line 26: start from a stored state
            for _ in range(T):
                if not any((x, a) in model.seen for a in range(Q.shape[1])):
                    break                                    # the goal, or a state never left
                dream = rollout(x, known, 1, model, rng)
                learn(dream)                                 # line 27
                calls += 1
                x = dream[-1][-1]
    return Q, model, calls
# [end]


# ---------------------------------------------------------------- Section 4.2.1: receding horizon control
# [region: search]
def forward_search(P, R, gamma, leaf, s, d):
    """Section 4.2.1.1. Look at every action and every next state down to depth d.
    P[s, a, s2], R[s, a]; leaf[s] is the value function at the leaves.
    Returns the value of the best action, that action, and the number of model calls."""
    if d == 0:
        return leaf[s], None, 0
    best, arg, calls = -math.inf, None, 0
    for a in range(R.shape[1]):
        q = R[s, a]
        for s2 in np.flatnonzero(P[s, a]):
            v, _, c = forward_search(P, R, gamma, leaf, s2, d - 1)
            q += gamma * P[s, a, s2] * v                     # average over next states
            calls += 1 + c
        if q > best + 1e-12:                                 # best over actions
            best, arg = q, a
    return best, arg, calls


def receding_horizon_policy(P, R, gamma, leaf, d):
    """The same plan for all states at once, with a table: d sweeps. Q_d[s, a] is the value of
    starting with a. Actions that tie share the probability equally."""
    V = np.array(leaf, float)
    for _ in range(d):
        Q = R + gamma * P @ V
        V = Q.max(axis=1)
    best = np.isclose(Q, V[:, None], atol=1e-12)
    return best / best.sum(axis=1, keepdims=True), Q


def evaluate(P, R, gamma, pi):
    """The exact value of a policy pi[s, a]: solve V = R_pi + gamma P_pi V."""
    return np.linalg.solve(np.eye(len(P)) - gamma * np.einsum('sa,sax->sx', pi, P), (pi * R).sum(1))
# [end]


def branch_and_bound(P, R, gamma, low, high, s, d):
    """Section 4.2.1.2. low[s] <= V(s) and high[s, a] >= Q(s, a) at every depth."""
    if d == 0:
        return low[s], None, 0
    best, arg, calls = -math.inf, None, 0
    for a in np.argsort(-high[s]):
        if high[s, a] < best:
            break                                            # no later action can win either
        q = R[s, a]
        for s2 in np.flatnonzero(P[s, a]):
            v, _, c = branch_and_bound(P, R, gamma, low, high, s2, d - 1)
            q, calls = q + gamma * P[s, a, s2] * v, calls + 1 + c
        if q > best:
            best, arg = q, int(a)
    return best, arg, calls


def sparse_sampling(P, R, gamma, leaf, s, d, m, rng):
    """Section 4.2.1.3: m sampled next states in place of all of them."""
    if d == 0:
        return leaf[s], None, 0
    qs, calls = [], 0
    for a in range(R.shape[1]):
        total = 0.0
        for s2 in rng.choice(len(P), m, p=P[s, a]):
            v, _, c = sparse_sampling(P, R, gamma, leaf, s2, d - 1, m, rng)
            total, calls = total + v, calls + 1 + c
        qs.append(R[s, a] + gamma * total / m)
    return max(qs), int(np.argmax(qs)), calls


def local_search(width, goal, s):
    """Decision-time planning in an open width x width grid without chance: look ahead in all directions, one step
    deeper at a time and each cell once, until the goal appears. Returns the first move and the model calls."""
    first, front, calls = {s: None}, [s], 0
    while True:
        nxt = []
        for y, x in front:
            for a, (dy, dx) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
                c = min(max(y + dy, 0), width - 1), min(max(x + dx, 0), width - 1)
                calls += 1
                if c not in first:
                    first[c] = a if first[y, x] is None else first[y, x]
                    nxt.append(c)
        if goal in first:
            return first[goal], calls
        front = nxt


def optimal(P, R, gamma):
    V = np.zeros(len(P))
    for _ in range(100_000):
        V, old = (R + gamma * P @ V).max(axis=1), V
        if np.abs(V - old).max() < 1e-13:
            break
    return V


def corridor(n=10, left=1.0, right=4.0, slip=0.1):
    """n cells in a row. Leaving on the left pays `left`, on the right `right`; both end the episode (state n).
    A move goes the wrong way with probability `slip`. Actions: 0 = left, 1 = right."""
    P, R = np.zeros((n + 1, 2, n + 1)), np.zeros((n + 1, 2))
    P[n, :, n] = 1
    for s in range(n):
        for a in (0, 1):
            for go, p in ((a, 1 - slip), (1 - a, slip)):
                x = s + (1 if go else -1)
                if x < 0 or x >= n:
                    R[s, a] += p * (left if x < 0 else right)
                    x = n
                P[s, a, x] += p
    return P, R


def gamble():
    """Three states, two actions, after Figure 4.1. Action 0 gambles, action 1 costs 1 and is steady."""
    P = np.zeros((3, 2, 3))
    P[:, 0], P[:, 1] = (0.7, 0.1, 0.2), (0.1, 0.85, 0.05)
    return P, np.array([[0.0, -1], [4, 3], [10, 9]])


# ---------------------------------------------------------------- Section 4.2.2: Monte Carlo tree search
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


class TicTacToe:
    """States are strings of 9 characters, read row by row. X moves first. Values are for the player to move."""

    def __init__(self):
        self.kids, self.result, self.moves = {}, {}, {}
        stack = ['.' * 9]
        while stack:
            b = stack.pop()
            if b in self.result:
                continue
            won = any(b[i] != '.' and b[i] == b[j] == b[k] for i, j, k in LINES)
            self.result[b] = -1 if won else None if '.' in b else 0      # the player to move has just been beaten
            who = 'X' if b.count('X') == b.count('O') else 'O'
            self.moves[b] = [i for i in range(9) if b[i] == '.'] if self.result[b] is None else []
            self.kids[b] = [b[:i] + who + b[i + 1:] for i in self.moves[b]]
            stack += self.kids[b]


# [region: mcts]
def uct(Q, N, prior, c):                                     # (4.1), after one try of each action
    if 0 in N:
        return N.index(0)
    log_n = math.log(sum(N))
    return max(range(len(N)), key=lambda i: Q[i] + c * math.sqrt(log_n / N[i]))


def puct(Q, N, prior, c):                                    # (4.2)
    root = math.sqrt(sum(N))
    return max(range(len(N)), key=lambda i: Q[i] + c * prior[i] * root / (1 + N[i]))


def random_playout(game, s, rng):
    """Play random moves to the end. The result is for the player to move in s."""
    sign, calls = 1, 0
    while game.result[s] is None:
        kids = game.kids[s]
        s, sign, calls = kids[int(rng.random() * len(kids))], -sign, calls + 1
    return sign * game.result[s], calls


def mcts(game, root, sims, rng, select=uct, c=1.0, leaf=random_playout, prior=None):
    """Algorithm 15 for a two-player game. Q[s][i] is the value of move i for the player who moves in s."""
    N, Q, calls = {}, {}, 0
    for _ in range(sims):
        s, path = root, []
        while game.result[s] is None and s in N:             # 1. select, down to a new node
            i = select(Q[s], N[s], prior and prior(s), c)
            path.append((s, i))
            s = game.kids[s][i]
            calls += 1
        if game.result[s] is None:
            N[s], Q[s] = [0] * len(game.kids[s]), [0.0] * len(game.kids[s])     # 2. expand
            u, used = leaf(game, s, rng)                     # 3. evaluate the new node
            calls += used
        else:
            u = game.result[s]                               # the game is over: no estimate needed
        for s, i in reversed(path):                          # 4. back up
            u = -u                                           # the other player's view
            N[s][i] += 1
            Q[s][i] += (u - Q[s][i]) / N[s][i]               # (4.3), after counting the visit
    return N[root], Q[root], calls
# [end]


def minimax(game):
    """Exact value of every state for the player to move."""
    val = {}

    def go(s):
        if s not in val:
            val[s] = game.result[s] if game.result[s] is not None else max(-go(k) for k in game.kids[s])
        return val[s]
    for s in game.kids:
        go(s)
    return val


SYMMETRIES = [list(range(9))]                                # the eight ways to turn and mirror the board
for _s in SYMMETRIES:
    for _r in ([6, 3, 0, 7, 4, 1, 8, 5, 2], [2, 1, 0, 5, 4, 3, 8, 7, 6]):
        if [_s[i] for i in _r] not in SYMMETRIES:
            SYMMETRIES.append([_s[i] for i in _r])


# [region: selfplay]
class TableNet:
    """Stands in for the network (v, pi) = f(s; theta): one entry per position up to symmetry."""

    def __init__(self, game):
        self.key, self.P, self.V = {}, {}, {}
        for b in game.kids:
            k, s = min((''.join(b[i] for i in s), s) for s in SYMMETRIES)
            self.key[b] = k, [game.moves[k].index(s.index(m)) for m in game.moves[b]]
            self.P[k], self.V[k] = [1 / max(1, len(game.moves[k]))] * len(game.moves[k]), 0.0

    def policy(self, b):
        k, index = self.key[b]
        return [self.P[k][i] for i in index]

    def value(self, game, b, rng):                           # used at new nodes in place of a playout
        return self.V[self.key[b][0]], 0

    def learn(self, b, target_pi, target_v, rate):
        """A step on (4.4). For a table and its softmax the minimiser is the mean of the targets."""
        k, index = self.key[b]
        for i, x in zip(index, target_pi):
            self.P[k][i] += rate * (x - self.P[k][i])
        self.V[k] += rate * (target_v - self.V[k])


def self_play(game, net, games, sims, rng, c=1.5, noise=0.25, rate=0.2):
    """AlphaZero in small: search with the net, play from the visit counts, fit the net to the search."""
    calls = 0
    for _ in range(games):
        b, data = '.' * 9, []
        while game.result[b] is None:
            n, root = len(game.kids[b]), b
            explore = lambda s: ([(1 - noise) * p + noise / n for p in net.policy(s)] if s == root
                                 else net.policy(s))         # a little uniform noise at the root
            N, Q, used = mcts(game, b, sims + 1, rng, puct, c, net.value, explore)
            pi = [k / sum(N) for k in N]                     # visit counts, temperature 1
            data.append((b, pi, max(q for q, k in zip(Q, N) if k)))
            b, calls = game.kids[b][rng.choice(n, p=pi)], calls + used
        for row in data:
            net.learn(*row, rate)
    return calls
# [end]


def worst_case(game, pick):
    """Exact result of a fixed policy, pick(b) = one probability per move, against the best opponent: (as X, as O)."""
    out = []
    for me in 'XO':
        v = {}
        for b in sorted(game.kids, key=lambda b: b.count('.')):
            if game.result[b] is not None:
                v[b] = game.result[b]
            elif ('X' if b.count('X') == b.count('O') else 'O') == me:
                v[b] = -sum(p * v[k] for p, k in zip(pick(b), game.kids[b]))
            else:
                v[b] = max(-v[k] for k in game.kids[b])
        out.append(v['.' * 9] * (1 if me == 'X' else -1))
    return out


def greedy(pick):
    return lambda b: [float(i == int(np.argmax(pick(b)))) for i in range(len(pick(b)))]


# ---------------------------------------------------------------- Sections 4.2.3 and 4.2.4: a cart, SMC, CEM, MPPI
DT = 0.25
COST_Q, COST_V, COST_A = 1.0, 0.1, 0.1


# [region: cart]
def cart(s, a):
    """(4.18) with f(s, a) = a. s[..., 0] is the position and s[..., 1] the velocity.
    Returns the reward (minus a cost) and the next state."""
    q, v = s[..., 0], s[..., 1]
    reward = -(COST_Q * q ** 2 + COST_V * v ** 2 + COST_A * a ** 2)
    return reward, np.stack([q + v * DT, v + a * DT], axis=-1)


def riccati(d, S):
    """LQR by dynamic programming: the best cost-to-go is the quadratic s' S s at every depth.
    Returns the matrices S_0 .. S_d and the gains K, with best action a = -K[h] @ s, for h moves done."""
    A, B = np.array([[1, DT], [0, 1]]), np.array([[0], [DT]])
    Ss, Ks = [S], []
    for _ in range(d):
        K = np.linalg.solve(COST_A + B.T @ S @ B, B.T @ S @ A)
        S = np.diag([COST_Q, COST_V]) + COST_A * K.T @ K + (A - B @ K).T @ S @ (A - B @ K)
        Ss.insert(0, S)
        Ks.insert(0, K[0])
    return Ss, Ks
# [end]


# [region: mpc]
def score(s0, plans, S_end):
    """The return of every open-loop plan (a row of plans), plus the value of the last state."""
    s, total = np.broadcast_to(s0, (len(plans), 2)), 0.0
    for a in plans.T:
        r, s = cart(s, a)
        total = total + r
    return total - np.einsum('ni,ij,nj->n', s, S_end, s)


def shooting(s0, mu, sigma, N, S_end, rng):
    plans = mu + sigma * rng.normal(size=(N, len(mu)))
    return plans[np.argmax(score(s0, plans, S_end))]         # the best sample


def cem(s0, mu, sigma, N, S_end, rng, rounds=5, keep=0.1):
    sd = np.full(len(mu), sigma)
    for _ in range(rounds):                                  # N samples in total
        plans = mu + sd * rng.normal(size=(N // rounds, len(mu)))
        top = plans[np.argsort(-score(s0, plans, S_end))[:max(2, int(keep * N / rounds))]]
        mu, sd = top.mean(axis=0), top.std(axis=0) + 1e-3    # refit the Gaussian to the best
    return mu


def mppi(s0, mu, sigma, N, S_end, rng, lam=1.0):
    plans = mu + sigma * rng.normal(size=(N, len(mu)))
    g = score(s0, plans, S_end)
    w = np.exp((g - g.max()) / lam)                          # every sample counts, by exp(return)
    return w @ plans / w.sum()


def mpc(planner, s0, d, steps, S_end, warm=True, **kw):
    """Plan, take the first action, look at the new state, plan again."""
    s, mu, total = np.array(s0, float), np.zeros(d), 0.0
    for _ in range(steps):
        plan = planner(s, mu, S_end=S_end, **kw)
        r, s = cart(s, plan[0])
        total += r
        mu = np.append(plan[1:], 0.0) if warm else np.zeros(d)   # shift by one step, or start afresh
    return total, s
# [end]


# [region: smc]
def smc_rhc(s0, sigma, N, d, S_end, eta, rng, resample=True, inner=True):
    """Algorithm 16 with the policy N(0, sigma^2) and V(s) = -s' S_end s.
    Returns the first action of every particle and its normalised weight.
    inner=False: V is known after the last move only, as for the planners above."""
    V = lambda s: -np.einsum('ni,ij,nj->n', s, S_end, s)
    s, logw, first = np.tile(np.asarray(s0, float), (N, 1)), np.zeros(N), None
    for j in range(d):
        a = sigma * rng.normal(size=N)                       # propose with the policy
        first = a if first is None else first
        r, s2 = cart(s, a)                                   # move with the model
        A = r + V(s2) - V(s) if inner else r + (j == d - 1) * V(s2)
        logw = logw + A / eta                                # (4.14) with the advantage (4.8)
        s = s2
        w = np.exp(logw - logw.max())
        w /= w.sum()
        if resample and 1 / (w ** 2).sum() < N / 2:          # too few effective particles
            keep = rng.choice(N, N, p=w)
            s, first, logw = s[keep], first[keep], np.zeros(N)
            w = np.full(N, 1 / N)
    return first, w
# [end]


def soft_plan(s0, sigma, d, S_end, eta):
    """Exact mean and covariance of q(plan), proportional to N(plan; 0, sigma^2 I) exp(return(plan) / eta), for the cart.
    The return is quadratic in the plan: return = c + g'a - a'Ha / 2."""
    probe = np.vstack([np.zeros(d), np.eye(d), [np.eye(d)[i] + np.eye(d)[j] for i in range(d) for j in range(d)]])
    y = score(s0, probe, S_end)
    f0, f1, f2 = y[0], y[1:d + 1], y[d + 1:].reshape(d, d)
    H = -(f2 - f1[:, None] - f1[None] + f0)
    g = f1 - f0 + np.diag(H) / 2
    cov = np.linalg.inv(H / eta + np.eye(d) / sigma ** 2)
    return cov @ g / eta, cov


# ---------------------------------------------------------------- Section 4.3.2: Dyna
class Maze:
    """A deterministic maze of our own. Moves U, D, L, R; walls and borders leave the agent in place. Entering the goal
    pays 1 and ends the episode; the next one begins at the start. slip: chance that a random move replaces the chosen one."""
    ROWS = ('S......', '.......', '#####.#', '.......', '.######', '...G...')

    def __init__(self, rows=None, slip=0.0):
        rows = rows or self.ROWS
        self.h, self.w, self.slip = len(rows), len(rows[0]), slip
        self.wall = [[ch == '#' for ch in r] for r in rows]
        find = lambda ch: next((y * self.w + x) for y, r in enumerate(rows) for x, c in enumerate(r) if c == ch)
        self.start, self.goal, self.n = find('S'), find('G'), self.h * self.w
        self.next = [[self._move(s, a) for a in range(4)] for s in range(self.n)]

    def _move(self, s, a):
        y, x = divmod(s, self.w)
        y2, x2 = y + (-1, 1, 0, 0)[a], x + (0, 0, -1, 1)[a]
        if 0 <= y2 < self.h and 0 <= x2 < self.w and not self.wall[y2][x2]:
            return y2 * self.w + x2
        return s

    def __call__(self, s, a, rng):
        if self.slip and rng.random() < self.slip:
            a = int(rng.random() * 4)
        s2 = self.next[s][a]
        return float(s2 == self.goal), s2


# [region: dyna]
def dyna_q(env, steps, N, rng, eta=0.5, gamma=0.95, eps=0.1, on_step=None, counts=False):
    """Algorithm 17. env(s, a, rng) returns (r, s2). Q[env.goal] is never updated and stays 0.
    counts=True keeps every outcome seen, and imagines one of them at random (Algorithm 14)."""
    Q = [[0.0] * 4 for _ in range(env.n)]
    M, seen, s, calls = {}, [], env.start, 0
    for t in range(steps):
        if rng.random() < eps:
            a = int(rng.random() * 4)
        else:                                                # greedy; ties are broken at random
            top = max(Q[s])
            best = [b for b in range(4) if Q[s][b] == top]
            a = best[int(rng.random() * len(best))]
        r, s2 = env(s, a, rng)                               # one real step
        Q[s][a] += eta * (r + gamma * max(Q[s2]) - Q[s][a])  # line 9: learn from it
        if (s, a) not in M:
            seen.append((s, a))
        old = M.get((s, a), []) if counts else []
        M[s, a] = old + [(r, s2)]                            # line 11 keeps the last outcome only
        s = env.start if s2 == env.goal else s2
        for _ in range(N):                                   # lines 14 to 17: N imagined steps
            x, b = seen[int(rng.random() * len(seen))]
            r, x2 = M[x, b][int(rng.random() * len(M[x, b]))]
            Q[x][b] += eta * (r + gamma * max(Q[x2]) - Q[x][b])
            calls += 1
        if on_step and on_step(t + 1, Q, M, calls):
            break
    return Q, M, calls
# [end]


def greedy_length(env, Q, limit=60):
    """Length of the greedy path from the start in the real maze, or None if it does not arrive. The first best action wins a tie."""
    s, k = env.start, 0
    while s != env.goal and k < limit:
        s, k = env.next[s][Q[s].index(max(Q[s]))], k + 1
    return k if s == env.goal else None


def shortest(env):
    dist, front, k = {env.start: 0}, [env.start], 0
    while front:
        k += 1
        front = [x for s in front for x in env.next[s] if x not in dist and not dist.update({x: k})]
    return dist[env.goal]


def main():
    rng = np.random.default_rng(0)
    # Algorithms 13 and 14
    P, R = corridor()
    world = lambda s, a, rng: (R[s, a], int(rng.choice(len(P), p=P[s, a])))
    pi = np.full((11, 2), 0.5)
    V = evaluate(P, R, 0.9, pi)
    ret = [sum(0.9 ** t * r for t, (_, _, r, _) in enumerate(rollout(4, lambda s, g: int(g.integers(2)), 100, world, rng))) for _ in range(4000)]
    se = np.std(ret) / 4000 ** 0.5
    assert abs(np.mean(ret) - V[4]) < 4 * se
    print(f'Algorithm 13: mean return of 4,000 rollouts {np.mean(ret):.4f} (se {se:.4f}), exact {V[4]:.4f}')
    model = CountModel()
    model.update([(0, 0, 0.0, int(x)) for x in rng.choice(3, 50, p=[0.6, 0.3, 0.1])])
    share = np.bincount([s2 for _, s2 in model.seen[0, 0]], minlength=3) / 50
    logits = np.zeros(3)                                     # gradient descent on the loss of Algorithm 14
    for _ in range(4000):
        p = np.exp(logits) / np.exp(logits).sum()
        logits -= 0.5 * (p - share)
    assert np.allclose(p, share, atol=1e-6)
    print(f'Algorithm 14: gradient descent on the NLL {p.round(4)}, shares in the data {share}')

    # Algorithm 12 on the maze with slips, against dynamic programming
    env = Maze(slip=0.2)
    Pm, Rm = maze_mdp(env)
    Vs = optimal(Pm, Rm, 0.95)
    Q, model, calls = mbrl_agent(env, np.zeros((env.n, 4)), 6000, rng, imagine=5, T=2, eta=0.1)
    Vq = evaluate(Pm, Rm, 0.95, np.eye(4)[Q.argmax(1)])
    assert Vs[env.start] - Vq[env.start] < 0.1
    print(f'Algorithm 12: 6,000 real steps and {calls} model calls; greedy policy worth {Vq[env.start]:.4f} at the start, optimum {Vs[env.start]:.4f}')

    # forward search = d sweeps of value iteration; the expectation matters
    Vstar = optimal(P, R, 0.9)
    for d in (1, 3, 6):
        q = receding_horizon_policy(P, R, 0.9, Vstar * 0, d)[1]
        for s in range(10):
            assert np.isclose(forward_search(P, R, 0.9, Vstar * 0, s, d)[0], q[s].max())
    v, a, calls = forward_search(*gamble(), 1.0, np.zeros(3), 0, 2)
    assert a == 1 and calls == 42
    print(f'forward search, depth 2: value {v:.2f}, action {a}, {calls} model calls')
    assert np.allclose(evaluate(P, R, 0.9, receding_horizon_policy(P, R, 0.9, Vstar, 1)[0]), Vstar)
    print('receding horizon with V* at the leaves: optimal at depth 1')

    # Algorithm 15 against minimax
    game = TicTacToe()
    val = minimax(game)
    root = 'O..XX....'
    exact = [-val[k] for k in game.kids[root]]
    N, Qr, calls = mcts(game, root, 2000, rng)
    assert exact.count(max(exact)) == 1 and int(np.argmax(N)) == exact.index(max(exact))
    print(f'Algorithm 15: visits {N} of moves {game.moves[root]}, minimax values {exact}, {calls} model calls')

    net = TableNet(game)
    before = worst_case(game, greedy(net.policy))
    self_play(game, net, 3000, 25, rng)
    print(f'self-play: worst case of the greedy table policy as X and as O before {before}, after 3,000 games {worst_case(game, greedy(net.policy))}')
    assert worst_case(game, greedy(net.policy))[0] == 0

    # Algorithm 16 against the exact Gaussian; LQR against brute force
    S_inf = riccati(400, np.eye(2))[0][0]
    s0 = np.array([2.0, 0.0])
    m, cov = soft_plan(s0, 2.0, 10, S_inf, 1.0)
    first, w = smc_rhc(s0, 2.0, 200_000, 10, S_inf, 1.0, rng)
    assert abs(w @ first - m[0]) < 0.05
    print(f'Algorithm 16: mean first action {w @ first:.3f}, exact {m[0]:.3f}')
    plan = soft_plan(s0, 1e4, 10, S_inf, 1e-3)[0]            # no prior, no temperature: the optimum
    s, Ks = s0, riccati(10, S_inf)[1]
    for h in range(10):
        a = -Ks[h] @ s
        assert abs(a - plan[h]) < 1e-3
        s = cart(s, a)[1]
    print(f'LQR: Riccati gains and the quadratic program agree; first action {plan[0]:.3f}, cost {s0 @ S_inf @ s0:.3f}')

    # Algorithm 17 against breadth-first search
    env = Maze()
    Q, M, calls = dyna_q(env, 3000, 20, rng)
    assert greedy_length(env, Q) == shortest(env)
    print(f'Algorithm 17: greedy path {greedy_length(env, Q)} moves after 3,000 real steps and {calls} model calls, shortest {shortest(env)}')
    print('all assertions passed')


def maze_mdp(env):
    """The maze as arrays, with the goal as an absorbing state of value 0."""
    P, R = np.zeros((env.n, 4, env.n)), np.zeros((env.n, 4))
    for s in range(env.n):
        for a in range(4):
            if s == env.goal:
                P[s, a, s] = 1
                continue
            for b in range(4):
                p = (1 - env.slip) * (a == b) + env.slip / 4
                P[s, a, env.next[s][b]] += p
                R[s, a] += p * (env.next[s][b] == env.goal)
    return P, R


if __name__ == '__main__':
    main()
