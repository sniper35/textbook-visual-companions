"""Chapter 5, Section 5.3, of the Murphy RL companion: multi-agent learning algorithms on games small enough to solve.

    .venv/bin/python books/murphy-rl-overview/code/ch05b_examples.py

runs every example and checks it against enumeration, exact fractions or a closed form. The page shows the regions
between the markers. kuhn, expected, best_response and info_sets are copied from code/ch05a_examples.py (the page
before this one explains them), so that this file does not depend on it.
"""
import itertools
from fractions import Fraction

import numpy as np
import torch
from scipy.optimize import linprog

# ---------------------------------------------------------------- the games
PENNIES = np.array([[1.0, -1.0], [-1.0, 1.0]])     # what player 1 wins; player 2 wins the negative
SKEWED = np.array([[2.0, -1.0], [-1.0, 1.0]])      # its equilibrium is not uniform: heads with 2/5
RPS = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])      # rock, paper, scissors


def penalty_game(p=12.0, good=8.0):
    """A team game: both on A pays `good`, one alone on A costs p, anything else pays 0. p = 12: Son and others, 2019."""
    M = np.zeros((3, 3))
    M[0, :] = M[:, 0] = -p
    M[0, 0] = good
    return M


# The two-step team game of Rashid and others, 2018. In state 0 only agent 1's action counts: it leads to state 1 or 2.
TWO_STEP = np.array([[[0, 0], [0, 0]], [[7, 7], [7, 7]], [[0, 1], [1, 8]]], float)  # reward[state, a1, a2]


def two_step(s, a1, a2):
    """Returns reward, next state, terminal?"""
    return (0.0, 1 + a1, False) if s == 0 else (TWO_STEP[s, a1, a2], 0, True)


# ---------------------------------------------------------------- 5.3.2 independent learning
# [region: iql]
def independent_q(eps, steps, rng, lr=0.01, batch=16, copy_every=50, capacity=2000, gamma=1.0):
    """Algorithm 18 with tables for networks. Q[i][s, a]: agent i's values, blind to the other."""
    Q = [np.zeros((3, 2)) for _ in range(2)]
    target = [q.copy() for q in Q]
    D = [[], []]                                              # one replay buffer per agent
    s = 0
    for t in range(steps):
        a = [rng.integers(2) if rng.random() < eps else int(np.argmax(Q[i][s])) for i in range(2)]
        r, s2, done = two_step(s, *a)
        for i in range(2):
            D[i].append((s, a[i], r, s2, done))               # the other action is not even stored
            oldest = max(0, len(D[i]) - capacity)
            for k in rng.integers(oldest, len(D[i]), size=batch):
                sk, ak, rk, nk, dk = D[i][k]
                y = rk if dk else rk + gamma * target[i][nk].max()
                Q[i][sk, ak] += lr * (y - Q[i][sk, ak])
            if t % copy_every == 0:
                target[i] = Q[i].copy()
        s = 0 if done else s2
    return Q
# [end]


def greedy_return(Q):
    a = int(np.argmax(Q[0][0]))
    s = 1 + a
    return TWO_STEP[s, int(np.argmax(Q[0][s])), int(np.argmax(Q[1][s]))]


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


# [region: maa2c]
def maa2c(updates, rng, K=32, lr_actor=0.2, lr_critic=0.2, gamma=1.0):
    """Algorithm 19 on the two-step game. theta[i, s, a]: logits of agent i; w[i, s]: its critic."""
    theta, w = np.zeros((2, 3, 2)), np.zeros((2, 3))
    s = np.zeros(K, int)                                      # K environments in parallel
    for _ in range(updates):
        pi = softmax(theta)
        a = np.array([(rng.random(K) < pi[i, s, 1]).astype(int) for i in range(2)])
        done = s > 0
        r = np.where(done, TWO_STEP[s, a[0], a[1]], 0.0)
        s2 = np.where(done, 0, 1 + a[0])
        for i in range(2):
            y = r + gamma * np.where(done, 0.0, w[i, s2])     # critic target, lines 15 and 18
            adv = y - w[i, s]                                 # lines 14 and 17
            grad = np.zeros((3, 2))
            np.add.at(grad, (s, a[i]), adv)               # adv * d log pi / d theta, summed over K
            np.add.at(grad, s, -adv[:, None] * pi[i, s])
            theta[i] += lr_actor * grad / K                   # up the gradient of E[adv * log pi]
            np.add.at(w[i], s, lr_critic * adv / K)          # adv equals y - V, the critic's error
        s = np.where(done, 0, s2)
    return softmax(theta), w
# [end]


# [region: dynamics]
def learn(A, x, y, steps, kappa, rule='gradient', slow=0.5, xe=None, ye=None):
    """Both players climb their own expected reward at once, (5.44). x, y = P(first action)."""
    path = [(x, y)]
    value = lambda x, y: np.array([x, 1 - x]) @ A @ np.array([y, 1 - y])
    for _ in range(steps):
        dx = (A[0] - A[1]) @ [y, 1 - y]                  # dU1/dx, depends only on the other player
        dy = -np.array([x, 1 - x]) @ (A[:, 0] - A[:, 1])      # dU2/dy with U2 = -U1
        k1 = k2 = kappa
        if rule == 'wolf':                                    # learn slowly when winning
            k1 = kappa * (slow if value(x, y) > value(xe, y) else 1)
            k2 = kappa * (slow if -value(x, y) > -value(x, ye) else 1)
        x, y = np.clip(x + k1 * dx, 0, 1), np.clip(y + k2 * dy, 0, 1)
        path.append((x, y))
    return np.array(path)
# [end]


# ---------------------------------------------------------------- 5.3.4 value decomposition
# [region: decompose]
def additive_fit(M, W):
    """VDN: the least-squares fit of M[a1, a2] by q1[a1] + q2[a2]. W: weight of each cell."""
    m, n = M.shape
    X = np.array([[i == k for k in range(m)] + [j == k for k in range(n)]
                  for i in range(m) for j in range(n)], float)
    root = np.sqrt(W.ravel())
    q = np.linalg.lstsq(X * root[:, None], M.ravel() * root, rcond=None)[0]
    return (X @ q).reshape(m, n)


def upper_sets(m, n):
    """All sets of cells that contain, with a cell, everything to its right and below."""
    for cut in itertools.product(range(n + 1), repeat=m):
        if all(cut[i] >= cut[i + 1] for i in range(m - 1)):
            yield np.arange(n)[None] >= np.array(cut)[:, None]


def isotonic(M, W):
    """The best fit that increases (weakly) along every row and column: the max-min formula."""
    fit, sets = np.full(M.shape, -np.inf), list(upper_sets(*M.shape))
    for U in sets:
        low = np.full(M.shape, np.inf)
        for V in sets:
            block = U & ~V
            if block.any():
                low[~V] = np.minimum(low[~V], (W * M)[block].sum() / W[block].sum())
        fit[U] = np.maximum(fit[U], low[U])
    return fit


def monotone_fit(M, W):
    """QMIX at its best: try every ranking of the two agents' actions, keep the best fit."""
    best = (np.inf, None, None)
    for r in itertools.permutations(range(M.shape[0])):
        for c in itertools.permutations(range(M.shape[1])):
            F = np.empty(M.shape)
            F[np.ix_(r, c)] = isotonic(M[np.ix_(r, c)], W[np.ix_(r, c)])
            loss = (W * (M - F) ** 2).sum()
            if loss < best[0] - 1e-9:
                best = (loss, (r[-1], c[-1]), F)       # the top-ranked actions are the greedy ones
    return best
# [end]


# [region: qmix]
class Mixer(torch.nn.Module):
    """Agent values and a monotone mixing network for a table of games [state, a1, a2]."""
    def __init__(self, states, actions, hidden=32, scale=0.3):
        super().__init__()
        p = lambda *shape: torch.nn.Parameter(scale * torch.randn(*shape))
        self.q1, self.q2 = p(states, actions), p(states, actions)
        # The hypernetwork maps the state to weights. With a one-hot state it is a table.
        self.w1, self.b1 = p(states, 2, hidden), p(states, hidden)
        self.w2, self.b2 = p(states, hidden), p(states)

    def forward(self):
        S, A = self.q1.shape
        pair = torch.stack([self.q1[:, :, None].expand(S, A, A),
                            self.q2[:, None, :].expand(S, A, A)], -1)
        # weights through abs(), so never negative; biases are free
        h = torch.einsum('sabi,sih->sabh', pair, self.w1.abs()) + self.b1[:, None, None]
        h = torch.nn.functional.elu(h)
        return torch.einsum('sabh,sh->sab', h, self.w2.abs()) + self.b2[:, None, None]
# [end]


def train_mixer(M, seed, runs=1, steps=3000, lr=0.02, hidden=32, scale=0.3):
    """Fit one matrix with `runs` separate mixing networks (one row of the tables each), all cells weighted equally."""
    torch.manual_seed(seed)
    net, M = Mixer(runs, M.shape[0], hidden, scale), torch.tensor(M, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(steps):
        loss = ((net() - M) ** 2).sum((1, 2))
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
    pairs = [(int(a), int(b)) for a, b in zip(net.q1.argmax(1), net.q2.argmax(1))]
    return net().detach().numpy(), pairs, loss.detach().numpy()


def train_two_step(seed, additive=False, runs=1, steps=4000, lr=0.02, copy_every=100, hidden=32, scale=0.3):
    """(5.49) on the two-step game under full exploration, with a target network. Returns Q[run, state, a1, a2]."""
    torch.manual_seed(seed)
    net, R = Mixer(3 * runs, 2, hidden, scale), torch.tensor(TWO_STEP, dtype=torch.float32).repeat(runs, 1, 1)
    q = (lambda: net.q1[:, :, None] + net.q2[:, None, :]) if additive else net
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for t in range(steps):
        if t % copy_every == 0:
            old = q().detach().amax((1, 2)).view(runs, 3)  # the maximum of Q in each state, (5.48)
        y = R.clone()
        y[0::3] = old[:, 1:, None]                 # state 0 pays nothing and leads to state 1 or 2
        loss = ((q() - y) ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return q().detach().numpy().reshape(runs, 3, 2, 2)


# ---------------------------------------------------------------- a baseline for each agent
# [region: credit]
def gradient_moments(R, policies, i, baseline):
    """Exact mean and total variance of agent i's one-sample gradient for its softmax logits.
    R[a1, ..., an]: team reward. policies: one vector per agent. baseline: none, V or COMA."""
    n, pi = R.ndim, policies[i]
    V = R
    for p in reversed(policies):
        V = V @ p
    others = np.tensordot(R, pi, axes=(i, 0))           # E over a_i alone: a table over the others
    mean, second = np.zeros(len(pi)), 0.0
    for a in np.ndindex(R.shape):
        prob = np.prod([policies[j][a[j]] for j in range(n)])
        rest = a[:i] + a[i + 1:]
        b = {'none': 0.0, 'V': V, 'COMA': others[rest]}[baseline]
        g = (R[a] - b) * (np.eye(len(pi))[a[i]] - pi)   # (reward - baseline) * d log pi / d logits
        mean += prob * g
        second += prob * g @ g
    return mean, second - mean @ mean
# [end]


# ---------------------------------------------------------------- 5.3.7 and 5.3.8 best responses, populations
# [region: psro]
def solve(A):
    """A maximin policy for the rows and a minimax policy for the columns of a zero-sum game."""
    m, n = A.shape
    r = linprog([0] * m + [-1], np.c_[-A.T, np.ones(n)], np.zeros(n), [[1] * m + [0]], [1],
                [(0, 1)] * m + [(None, None)])
    c = linprog([0] * n + [1], np.c_[A, -np.ones(m)], np.zeros(m), [[1] * n + [0]], [1],
                [(0, 1)] * n + [(None, None)])
    return r.x[:m], c.x[:n], -r.fun


def reply(values, rng):
    """A best action; ties are broken at random."""
    return int(rng.choice(np.flatnonzero(values > values.max() - 1e-9)))


def exploitability(A, x, y):
    return ((A @ y).max() - (x @ A).min()) / 2                # (5.21)


def respond(A, method, start, rounds, rng):
    """start: one pure policy each. Every round both add a best response to the other's mixture:
    self: the newest policy. fp: the average of all so far. psro: an equilibrium among them."""
    pop, out = [[start[0]], [start[1]]], []
    for k in range(rounds):
        x, y = np.zeros(A.shape[0]), np.zeros(A.shape[1])
        if method == 'self':
            x[pop[0][-1]] = y[pop[1][-1]] = 1
        elif method == 'fp':
            np.add.at(x, pop[0], 1 / len(pop[0]))
            np.add.at(y, pop[1], 1 / len(pop[1]))
        else:
            rows, cols = sorted(set(pop[0])), sorted(set(pop[1]))
            x[rows], y[cols] = solve(A[np.ix_(rows, cols)])[:2]
        out.append(exploitability(A, x, y))
        pop[0].append(reply(A @ y, rng))
        pop[1].append(reply(-(x @ A), rng))
    return np.array(out), pop
# [end]


# ---------------------------------------------------------------- extensive form, copied from ch05a_examples.py
# A tree is ('leaf', (u1, u2)), ('chance', [(probability, child), ...]) or ('move', player, info, {action: child}).
def expected(tree, pi):
    if tree[0] == 'leaf':
        return np.array(tree[1], float)
    if tree[0] == 'chance':
        return sum(p * expected(child, pi) for p, child in tree[1])
    _, _, info, children = tree
    return sum(pi[info][a] * expected(child, pi) for a, child in children.items())


def best_response(tree, i, pi):
    """Player i's best response to the others in pi: one action for each information set, and its value."""
    nodes, choice = {}, {}

    def collect(node, w):
        if node[0] == 'chance':
            for p, child in node[1]:
                collect(child, w * p)
        elif node[0] == 'move':
            _, player, info, children = node
            if player == i:
                nodes.setdefault(info, []).append((w, node))
            for a, child in children.items():
                collect(child, w if player == i else w * pi[info][a])

    def value(node):
        if node[0] == 'leaf':
            return node[1][i]
        if node[0] == 'chance':
            return sum(p * value(child) for p, child in node[1])
        _, player, info, children = node
        if player != i:
            return sum(pi[info][a] * value(child) for a, child in children.items())
        if info not in choice:
            score = {a: sum(w * value(n[3][a]) for w, n in nodes[info]) for a in children}
            choice[info] = max(score, key=score.get)
        return value(children[choice[info]])
    collect(tree, 1.0)
    return choice, value(tree)


def info_sets(tree, out=None):
    out = {0: {}, 1: {}} if out is None else out
    if tree[0] == 'chance':
        for _, child in tree[1]:
            info_sets(child, out)
    elif tree[0] == 'move':
        out[tree[1]].setdefault(tree[2], list(tree[3]))
        for child in tree[3].values():
            info_sets(child, out)
    return out


def kuhn(rank='JQK'):
    """Kuhn poker. Sets are named card + betting: 'Q', 'Qb', 'Jcb'. c = check or call, b = bet, f = fold.
    A longer `rank`, lowest card first, gives the same game with more cards."""

    def show(x, y, chips):
        s = chips if rank.index(x) > rank.index(y) else -chips
        return ('leaf', (s, -s))

    def deal(x, y):
        fold1, fold2 = ('leaf', (-1, 1)), ('leaf', (1, -1))
        after_check = ('move', 1, y + 'c', {'c': show(x, y, 1), 'b': ('move', 0, x + 'cb', {'f': fold1, 'c': show(x, y, 2)})})
        after_bet = ('move', 1, y + 'b', {'f': fold2, 'c': show(x, y, 2)})
        return ('move', 0, x, {'c': after_check, 'b': after_bet})
    deals = [(x, y) for x in rank for y in rank if x != y]
    return ('chance', [(1 / len(deals), deal(x, y)) for x, y in deals])


def pure_policies(tree, i):
    sets = info_sets(tree)[i]
    return [{s: {a: float(a == c) for a in sets[s]} for s, c in zip(sets, combo)} for combo in itertools.product(*sets.values())]


def normal_form(tree):
    P1, P2 = pure_policies(tree, 0), pure_policies(tree, 1)
    return np.array([[expected(tree, {**p, **q})[0] for q in P2] for p in P1])


def tree_exploitability(tree, pi):
    """(5.21): half the sum of what the two best responses win. In a zero-sum game that is NashConv / 2."""
    return (best_response(tree, 0, pi)[1] + best_response(tree, 1, pi)[1]) / 2


def uniform(tree):
    return {s: dict.fromkeys(acts, 1 / len(acts)) for d in info_sets(tree).values() for s, acts in d.items()}


# ---------------------------------------------------------------- 5.3.9 counterfactual regret minimisation
# [region: cfr_walk]
def counterfactual_values(tree, pi, rng=None):
    """One walk through the tree. q[info][a]: equation (5.58). own[info], others[info]: the two
    reach probabilities of the set. With rng, one deal is sampled in place of the sum over deals."""
    q, own, others = {}, {}, {}

    def walk(node, reach):                             # reach = [player 1's, player 2's, chance's]
        if node[0] == 'leaf':
            return np.array(node[1], float)
        if node[0] == 'chance' and rng is not None:
            return walk(node[1][rng.choice(len(node[1]), p=[p for p, _ in node[1]])][1], reach)
        if node[0] == 'chance':
            return sum(p * walk(child, reach * [1, 1, p]) for p, child in node[1])
        _, i, info, children = node
        below = {}
        for a, child in children.items():
            step = np.ones(3)
            step[i] = pi[info][a]
            below[a] = walk(child, reach * step)       # both returns, everybody on pi from here on
        w = reach[1 - i] * reach[2]
        table = q.setdefault(info, dict.fromkeys(children, 0.0))
        for a in children:
            table[a] += w * below[a][i]                       # summed over the nodes of the set
        others[info] = others.get(info, 0.0) + w
        own[info] = reach[i]                               # the same at every node: perfect recall
        return sum(pi[info][a] * below[a] for a in children)
    walk(tree, np.ones(3))
    return q, own, others
# [end]


# [region: cfr]
def regret_matching(R):
    """(5.62): play in proportion to positive regret."""
    pos = {a: max(r, 0.0) for a, r in R.items()}
    z = sum(pos.values())
    return {a: p / z if z > 0 else 1 / len(R) for a, p in pos.items()}


def cfr(tree, iterations, marks=(), rng=None):
    R = {s: dict.fromkeys(p, 0.0) for s, p in uniform(tree).items()}     # cumulative regret (5.61)
    S = {s: dict.fromkeys(p, 0.0) for s, p in R.items()}              # sums for the average policy
    log = {}
    for k in range(1, iterations + 1):
        pi = {s: regret_matching(R[s]) for s in R}
        q, own, _ = counterfactual_values(tree, pi, rng)
        for s in q:
            v = sum(pi[s][a] * q[s][a] for a in R[s])                     # (5.59)
            for a in R[s]:
                R[s][a] += q[s][a] - v                                    # (5.60)
                S[s][a] += own[s] * pi[s][a]                            # weighted by the own reach
        if k in marks:
            log[k] = (average(S), pi)
    return average(S), R, log


def average(S):
    z = {s: sum(d.values()) for s, d in S.items()}
    return {s: {a: x / z[s] if z[s] > 0 else 1 / len(d) for a, x in d.items()}
            for s, d in S.items()}
# [end]


# [region: bug]
def average_as_written(policies):
    """The average policy after a run of CFR. policies: the list pi^1, ..., pi^K."""
    K = len(policies)
    return {s: {a: sum(pi[s][a] for pi in policies) / K for a in acts}
            for s, acts in policies[0].items()}
# [end]


# ---------------------------------------------------------------- 5.3.10 magnetic mirror descent
# [region: mmd]
def mmd_update(pi, q, alpha, eta, magnet=None):
    """(5.64) for one state. pi, q and the magnet are vectors over actions. alpha = 0: (5.65)."""
    rho = np.full(len(pi), 1 / len(pi)) if magnet is None else magnet
    z = (np.log(np.maximum(pi, 1e-300)) + eta * (alpha * np.log(rho) + q)) / (1 + alpha * eta)
    p = np.exp(z - z.max())
    return p / p.sum()


def action_values(tree, pi):
    """q(h, a) for every information set: (5.58) divided by the reach probability of the others."""
    q, _, others = counterfactual_values(tree, pi)
    return {s: {a: v / others[s] for a, v in q[s].items()} for s in q}


def mmd(tree, iterations, alpha, eta, marks=()):
    """The update at every information set of both players at once. alpha, eta: functions of k."""
    pi, log = uniform(tree), {}
    for k in range(1, iterations + 1):
        q = action_values(tree, pi)
        for s in pi:
            acts = list(pi[s])
            old, val = np.array([pi[s][a] for a in acts]), np.array([q[s][a] for a in acts])
            new = mmd_update(old, val, alpha(k), eta(k))
            pi[s] = dict(zip(acts, new))
        if k in marks:
            log[k] = {s: dict(p) for s, p in pi.items()}
    return pi, log
# [end]


def matrix_mmd(A, x, y, steps, alpha, eta):
    """The same update for both players of a zero-sum matrix game. Returns the path of P(first action)."""
    x, y = np.array([x, 1 - x]), np.array([y, 1 - y])
    path = [(x[0], y[0])]
    for k in range(1, steps + 1):
        q1, q2 = A @ y, -(x @ A)
        x, y = mmd_update(x, q1, alpha(k), eta(k)), mmd_update(y, q2, alpha(k), eta(k))
        path.append((x[0], y[0]))
    return np.array(path)


# ---------------------------------------------------------------- 5.3.11 decision-time planning
# [region: mmds]
def belief(tree, info, pi):
    """P(node | information set) when everybody follows pi. The searcher's own past moves cancel."""
    found = []

    def walk(node, w):
        if node[0] == 'chance':
            for p, child in node[1]:
                walk(child, w * p)
        elif node[0] == 'move':
            if node[2] == info:
                found.append((w, node))
            for a, child in node[3].items():
                walk(child, w * pi[node[2]][a])
    walk(tree, 1.0)
    w = np.array([f[0] for f in found])
    return w / w.sum(), [f[1] for f in found]


def rollout(node, pi, rng):
    while node[0] != 'leaf':
        acts = list(node[3])                                  # no more deals after the first one
        node = node[3][acts[rng.choice(len(acts), p=[pi[node[2]][a] for a in acts])]]
    return node[1]


def mmds(tree, info, pi, budget, alpha, eta, rng):
    """Algorithm 20, with the division and the return after the loop, where they belong."""
    probs, nodes = belief(tree, info, pi)
    i, acts = nodes[0][1], list(nodes[0][3])
    q, N = np.zeros(len(acts)), np.zeros(len(acts))
    for _ in range(budget):
        node = nodes[rng.choice(len(nodes), p=probs)]       # line 4: a world state from the belief
        for j, a in enumerate(acts):
            q[j] += rollout(node[3][a], pi, rng)[i]           # lines 6 and 7
            N[j] += 1
    q = q / N
    return mmd_update(np.array([pi[info][a] for a in acts]), q, alpha, eta), q
# [end]


def main():
    rng = np.random.default_rng(0)
    print('Algorithm 18 on the two-step game: value that agent 1 learns for entering game B, against 1 + 7 (1 - eps/2)')
    for eps in (1.0, 0.5, 0.1):
        Q = independent_q(eps, 20000, rng)
        exact = 1 + 7 * (1 - eps / 2)
        print(f'  eps = {eps}: Q1(start, B) = {Q[0][0, 1]:.2f}, exact {exact:.2f}, Q1(start, A) = {Q[0][0, 0]:.2f}; greedy team earns {greedy_return(Q):.0f}')
    pi, w = maa2c(3000, rng)
    print(f'Algorithm 19, one run: P(game B) = {pi[0, 0, 1]:.3f}, critic at the start {w[0, 0]:.2f}')

    path = learn(PENNIES, 0.7, 0.5, 40, 0.05)
    r = np.hypot(*(path - 0.5).T)
    assert np.allclose(r[1:] / r[:-1], np.sqrt(1 + 16 * 0.05 ** 2))
    print(f'pennies, step 0.05: the distance from the equilibrium grows by {r[1] / r[0]:.4f} a step')

    M, W = penalty_game(), np.full((3, 3), 1 / 9)
    add = additive_fit(M, W)
    loss, top, F = monotone_fit(M, W)
    print('penalty game, additive fit', add.round(2).tolist(), 'best cell', np.unravel_index(add.argmax(), (3, 3)))
    print(f'penalty game, best monotone fit: error {9 * loss:.1f}, greedy pair {top}, fit {F.round(2).tolist()}')
    assert np.isclose(9 * loss, 288) and top == (0, 0)
    fit, pair, loss = train_mixer(TWO_STEP[2], 0)
    print('mixing network on game B:', fit[0].round(2).tolist(), pair[0])
    assert np.abs(fit[0] - TWO_STEP[2]).max() < 0.05

    team = sum(np.indices((2,) * 4)).astype(float)  # reward = how many of four agents chose action 1
    for b in ('none', 'V', 'COMA'):
        m, v = gradient_moments(team, [np.array([0.5, 0.5])] * 4, 0, b)
        print(f'four agents, baseline {b}: mean gradient {m.round(3).tolist()}, variance {v:.4f}')

    out, pop = respond(RPS, 'psro', (0, 1), 6, rng)
    print('PSRO on rock, paper, scissors from (R, P): exploitability', out.round(3).tolist())
    assert out[-1] < 1e-9

    tree = kuhn()
    q, own, _ = counterfactual_values(tree, uniform(tree))
    print('uniform policies, queen facing a bet:', {a: str(Fraction(v).limit_denominator(100)) for a, v in q['Qb'].items()})
    avg, R, log = cfr(tree, 1000, marks=(1000,))
    print(f'CFR, 1000 iterations: value {expected(tree, avg)[0]:.5f} (exact {-1 / 18:.5f}), exploitability of the average '
          f'{tree_exploitability(tree, avg):.5f}, of the last policy {tree_exploitability(tree, log[1000][1]):.3f}')
    assert tree_exploitability(tree, avg) < 0.01

    x = np.array([0.5, 0.3, 0.2])
    vals, a, e = np.array([1.0, 0.0, 2.0]), 0.5, 0.4
    new = mmd_update(x, vals, a, e)
    obj = lambda p: p @ vals - a * (p * np.log(3 * p)).sum() - (p * np.log(p / x)).sum() / e
    assert all(obj(new) >= obj(p) for p in rng.dirichlet(np.ones(3), 20000))
    pi, _ = mmd(tree, 1000, lambda k: 0.1, lambda k: 0.1)
    print(f'MMD, alpha 0.1, eta 0.1, 1000 iterations: exploitability of the last policy {tree_exploitability(tree, pi):.4f}')
    u = uniform(tree)
    new, est = mmds(tree, 'Qb', u, 20000, 0.1, 1.0, rng)
    exact = action_values(tree, u)['Qb']
    print(f'Algorithm 20 at Qb: values {est.round(3).tolist()}, exact {[round(v, 3) for v in exact.values()]}, new policy {new.round(3).tolist()}')
    assert np.abs(est - list(exact.values())).max() < 0.06
    print('all examples pass')


if __name__ == '__main__':
    main()
