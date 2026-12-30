"""Chapter 7, Sections 7.1 to 7.4, of the Murphy RL companion: exploration, return distributions, intrinsic rewards.

    .venv/bin/python books/murphy-rl-overview/code/ch07a_examples.py

runs every example and checks it against dynamic programming, enumeration, a closed form or a published value. The page shows
the regions between the markers. The two-armed bandit is evaluated without simulation: a policy that looks only at the counts
(wins and losses of both arms) is pushed forward once, and its expected regret in every world follows from matrix products.
"""
import math
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq, linprog
from scipy.sparse import lil_matrix
from scipy.special import betainc, betaln

TIE = 1e-12


# [region: bayes]
@lru_cache(None)
def V(belief, h):
    """(7.14): best expected number of wins in h more pulls. belief = ((w1, l1), (w2, l2), ...)."""
    return max(Q(belief, a, h) for a in range(len(belief))) if h else 0.0


def Q(belief, a, h):
    """(7.15) and (7.16), with a uniform prior on every arm."""
    w, l = belief[a]
    p = (w + 1) / (w + l + 2)                               # chance that arm a wins now
    after = lambda arm: belief[:a] + (arm,) + belief[a + 1:]
    return p * (1 + V(after((w + 1, l)), h - 1)) + (1 - p) * V(after((w, l + 1)), h - 1)
# [end]


# ---------------------------------------------------------------- the two-armed bandit, exactly
# A layer t holds one number for every (n1, w1, w2): arm 1 was pulled n1 times and won w1, arm 2 was pulled n2 = t - n1 times.
def layer(t):
    n1, w1, w2 = np.meshgrid(np.arange(t + 1), np.arange(t + 1), np.arange(t + 1), indexing='ij', sparse=True)
    return n1, w1, w2, (w1 <= n1) & (w2 <= t - n1)


def choose(i1, i2):
    """Probability of arm 1 when the larger index wins and equal indices are settled by a fair coin."""
    d = i1 - i2
    return np.where(np.abs(d) < TIE, 0.5, (d > 0).astype(float))


# [region: optimal]
def bayes_optimal(T, keep=True):
    """The same recursion for two arms, one whole layer of beliefs at a time, from t = T back to 0.
    Returns the expected reward and, for each t, the probability of pulling arm 1 in every belief."""
    V, plan = np.zeros((T + 1,) * 3), [None] * T
    for t in reversed(range(T)):
        n1, w1, w2, ok = layer(t)
        p1, p2 = (w1 + 1) / (n1 + 2), (w2 + 1) / (t - n1 + 2)
        cut = slice(0, t + 1)
        q1 = p1 * (1 + V[1:, 1:, cut]) + (1 - p1) * V[1:, cut, cut]      # (7.15) + (7.16)
        q2 = p2 * (1 + V[cut, cut, 1:]) + (1 - p2) * V[cut, cut, cut]
        V = np.where(ok, np.maximum(q1, q2), 0.0)
        if keep:
            plan[t] = choose(q1, q2).astype(np.float32)
    return V[0, 0, 0], plan
# [end]


# [region: thompson]
def nodes(m):
    x, g = np.polynomial.legendre.leggauss(m)
    return (x + 1) / 2, g / 2                               # a quadrature rule on [0, 1]


def thompson_prob(t, sharp=1.0):
    """(7.20): the probability that arm 1 is the better one, for every count of layer t.
    The posterior of an arm is Beta(1 + sharp * wins, 1 + sharp * losses); sharp = 1 is Bayes' rule.
    For sharp = 1 the integrand is a polynomial of degree t + 1, so the sum below is exact."""
    x, g = nodes(t // 2 + 2 if sharp == 1 else 160)
    n, w = np.meshgrid(np.arange(t + 1), np.arange(t + 1), indexing='ij')
    a, b = 1 + sharp * w, 1 + sharp * np.maximum(n - w, 0)
    logpdf = (a - 1)[..., None] * np.log(x) + (b - 1)[..., None] * np.log1p(-x)
    pdf = np.exp(logpdf - betaln(a, b)[..., None])          # [n, w, node]
    cdf = betainc(a[..., None], b[..., None], x)
    return np.stack([(pdf[k] * g) @ cdf[t - k].T for k in range(t + 1)])      # [n1, w1, w2]
# [end]


# [region: ucb]
def thompson(wins, losses, rng):
    """(7.21): what one runs in practice. Draw one value per arm, act greedily on the draws."""
    return int(np.argmax(rng.beta(1 + wins, 1 + losses)))


def ucb(wins, pulls, t, c=2 ** 0.5, bonus='log'):
    """(7.26): mean plus c * sqrt(log t / N), or c / sqrt(N). Untried arms first."""
    if pulls.min() == 0:
        return int(np.argmin(pulls))
    width = np.sqrt((np.log(t) if bonus == 'log' else 1.0) / pulls)
    return int(np.argmax(wins / pulls + c * width))
# [end]


def policy_layer(kind, t, dial=1.0):
    """Probability of arm 1 in every belief of layer t (0-based: t pulls have been made)."""
    if kind == 'thompson':
        return thompson_prob(t, dial)
    n1, w1, w2, ok = layer(t)
    n2 = t - n1
    if kind in ('greedy', 'epsilon', 'epsilon/t'):          # greedy on the posterior mean, uniform prior
        eps = {'greedy': 0.0, 'epsilon': dial, 'epsilon/t': min(1.0, dial / (t + 1))}[kind]
        return eps / 2 + (1 - eps) * choose((w1 + 1) / (n1 + 2), (w2 + 1) / (n2 + 2))
    if kind in ('mle', 'mle-epsilon'):                      # greedy on the observed mean, each arm once first
        eps = dial if kind == 'mle-epsilon' else 0.0
        with np.errstate(divide='ignore', invalid='ignore'):
            i1, i2 = np.where(n1 > 0, w1 / n1, np.inf), np.where(n2 > 0, w2 / n2, np.inf)
            d = np.where((n1 == 0) & (n2 == 0), 0.0, i1 - i2)
        return eps / 2 + (1 - eps) * np.where(np.abs(d) < TIE, 0.5, (d > 0).astype(float))
    size = {'ucb': np.log(t + 1), 'ucb constant': 1.0}[kind]
    with np.errstate(divide='ignore', invalid='ignore'):
        i1 = np.where(n1 > 0, w1 / n1 + dial * np.sqrt(size / n1), np.inf)
        i2 = np.where(n2 > 0, w2 / n2 + dial * np.sqrt(size / n2), np.inf)
        d = np.where((n1 == 0) & (n2 == 0), 0.0, i1 - i2)
    return np.where(np.abs(d) < TIE, 0.5, (d > 0).astype(float))


# [region: exact]
def paths(policy, T, marks=()):
    """Push a policy forward once. X[n1, w1, w2] = sum, over all orders of results that lead
    to these counts, of the product of the policy's probabilities. The world does not
    enter: every such order has the same likelihood m1^w1 (1-m1)^l1 m2^w2 (1-m2)^l2, so it can
    be multiplied in afterwards."""
    X, out = np.ones((1, 1, 1)), {}
    for t in range(T):
        p = policy(t)
        A, B = X * p, X * (1 - p)
        X = np.zeros((t + 2,) * 3)
        X[1:, 1:, :-1] += A                                 # arm 1 wins
        X[1:, :-1, :-1] += A                                # arm 1 loses
        X[:-1, :-1, 1:] += B                                # arm 2 wins
        X[:-1, :-1, :-1] += B                               # arm 2 loses
        if t + 1 in marks or t + 1 == T:
            out[t + 1] = X
    return out


def pulls_of_arm1(X, mu1, mu2):
    """Expected pulls of arm 1 after T steps, for every pair of a grid mu1 x mu2."""
    T, total = len(X) - 1, 0.0
    like = lambda mu, n: np.array([mu ** w * (1 - mu) ** (n - w) if w <= n else 0 * mu
                                   for w in range(T + 1)]).T
    for n1 in range(T + 1):
        total = total + n1 * like(mu1, n1) @ X[n1] @ like(mu2, T - n1).T
    return total


def regret(X, mu1, mu2):
    """(7.13) for the two-armed bandit: gap times the expected pulls of the worse arm."""
    mu1, mu2 = np.atleast_1d(mu1).astype(float), np.atleast_1d(mu2).astype(float)
    N1, gap = pulls_of_arm1(X, mu1, mu2), mu1[:, None] - mu2[None]
    return np.where(gap > 0, gap * (len(X) - 1 - N1), -gap * N1)
# [end]


def bayes_reward(X):
    """Expected number of wins when both success rates are drawn from the uniform prior (exact, no grid)."""
    T, total = len(X) - 1, 0.0
    w = np.arange(T + 1)
    for n1 in range(T + 1):
        n2 = T - n1
        a, b = w[:n1 + 1], w[:n2 + 1]
        pa, pb = np.exp(betaln(a + 1, n1 - a + 1)), np.exp(betaln(b + 1, n2 - b + 1))
        M = X[n1, :n1 + 1, :n2 + 1]
        total += (pa * a) @ M @ pb + pa @ M @ (pb * b)
    return total


def bayes_regret(X):
    return (len(X) - 1) * 2 / 3 - bayes_reward(X)           # E[max of two uniform numbers] = 2/3


# [region: minimax]
def minimax(T, grid):
    """(7.12) for the two-armed bandit as a linear program. The unknowns are x[belief, arm], the summed
    weight of the paths that reach a belief and then pull that arm, and z, the largest regret on the grid.
    Returns z, the policy, and the weight that the dual solution puts on every world."""
    L = np.array([(t, n1, w1, w2) for t in range(T) for n1 in range(t + 1)
                  for w1 in range(n1 + 1) for w2 in range(t - n1 + 1)])
    at = {tuple(b): i for i, b in enumerate(L.tolist())}
    flow, start = lil_matrix((len(L), 2 * len(L) + 1)), np.zeros(len(L))
    start[0] = 1.0
    for (t, n1, w1, w2), i in at.items():                   # weight out = weight in
        flow[i, 2 * i] = flow[i, 2 * i + 1] = 1.0
        for arm, prev in ((0, (n1 - 1, w1 - 1, w2)), (0, (n1 - 1, w1, w2)), (1, (n1, w1, w2 - 1)), (1, (n1, w1, w2))):
            if (t - 1, *prev) in at:
                flow[i, 2 * at[(t - 1, *prev)] + arm] = -1.0
    t, n1, w1, w2 = L.T
    worlds, rows = [(a, b) for a in grid for b in grid if a != b], []
    for a, b in worlds:                                     # regret(world) <= z
        like = a ** w1 * (1 - a) ** (n1 - w1) * b ** w2 * (1 - b) ** (t - n1 - w2)
        rows.append(np.append(np.stack([like * max(b - a, 0), like * max(a - b, 0)], 1).ravel(), -1.0))
    cost = np.append(np.zeros(2 * len(L)), 1.0)
    res = linprog(cost, A_ub=np.array(rows), b_ub=np.zeros(len(rows)), A_eq=flow.tocsr(), b_eq=start, method='highs')
    x = res.x[:-1].reshape(-1, 2)
    plan = [np.full((s + 1,) * 3, 0.5) for s in range(T)]
    for (s, a, b, c), i in at.items():
        if x[i].sum() > 1e-12:
            plan[s][a, b, c] = x[i, 0] / x[i].sum()
    return res.fun, plan, dict(zip(worlds, -res.ineqlin.marginals))
# [end]


# [region: gittins]
def arm_value(w, l, pay, gamma, depth=600):
    """Best expected discounted sum of (reward - pay); the arm may be dropped at any time."""
    v = np.zeros(depth + 1)
    for d in reversed(range(depth)):                        # d more pulls seen, k of them wins
        k = np.arange(d + 1)
        p = (w + k + 1) / (w + l + d + 2)
        gain = p - pay + gamma * (p * v[1:d + 2] + (1 - p) * v[:d + 1])
        v = np.maximum(0, gain)
    return gain[0]


def gittins(w, l, gamma):
    """The index: the pay per pull at which playing this arm and refusing it are equally good."""
    return brentq(lambda pay: arm_value(w, l, pay, gamma), 0, 1, xtol=1e-9)
# [end]


def gittins_table(gamma, size, depth=400, fine=4000):
    """Indices of all beliefs with w + l < size, table[n, w], from one backward pass for a whole grid of pays."""
    pay = (np.arange(fine) + 0.5)[:, None] / fine
    v, table = np.zeros((fine, depth + 1)), np.full((size, size), np.nan)
    for n in reversed(range(depth)):
        p = (np.arange(n + 1) + 1) / (n + 2)
        gain = p - pay + gamma * (p * v[:, 1:n + 2] + (1 - p) * v[:, :n + 1])
        if n < size:                                        # gain falls with the pay: interpolate its zero
            for w in range(n + 1):
                j = int(np.argmax(gain[:, w] <= 0))
                g0, g1 = gain[j - 1, w], gain[j, w]
                table[n, w] = pay[j - 1, 0] + g0 / (g0 - g1) / fine
        v = np.maximum(0, gain)
    return table


def discounted_value(policy, T, gamma):
    """Expected discounted wins of a policy under the uniform prior, T pulls (the rest is below gamma^T / (1 - gamma))."""
    V = np.zeros((T + 1,) * 3)
    for t in reversed(range(T)):
        n1, w1, w2, ok = layer(t)
        p1, p2, cut = (w1 + 1) / (n1 + 2), (w2 + 1) / (t - n1 + 2), slice(0, t + 1)
        q1 = p1 * (1 + gamma * V[1:, 1:, cut]) + (1 - p1) * gamma * V[1:, cut, cut]
        q2 = p2 * (1 + gamma * V[cut, cut, 1:]) + (1 - p2) * gamma * V[cut, cut, cut]
        V = np.where(ok, np.maximum(q1, q2) if policy is None else policy(t) * q1 + (1 - policy(t)) * q2, 0.0)
    return V[0, 0, 0]


# [region: bamdp]
@lru_cache(None)
def door_value(state, won, lost, h, pay):
    """(7.19) with a belief in place of a model. In the hall: take `pay`, or try a door that opens
    with unknown chance p ~ Beta(1 + won, 1 + lost). In the room: collect 1 and go back."""
    if h == 0:
        return 0.0
    if state == 'room':
        return 1 + door_value('hall', won, lost, h - 1, pay)
    return max(door_choices(won, lost, h, pay))


def door_choices(won, lost, h, pay):
    p = (won + 1) / (won + lost + 2)                        # (7.18): p averaged over the belief
    take = pay + door_value('hall', won, lost, h - 1, pay)
    opened = door_value('room', won + 1, lost, h - 1, pay)
    shut = door_value('hall', won, lost + 1, h - 1, pay)
    return take, p * opened + (1 - p) * shut
# [end]


# [region: sea]
class DeepSea:
    """A square of N rows. The diver starts top left, sinks one row per step and drifts one column left or
    right. A step to the right costs 0.01 / N. The last step pays 1 more if every step went right.
    In each cell a fair coin decides which of the two buttons means right."""
    def __init__(self, N, rng):
        self.N, self.right = N, rng.integers(2, size=(N, N))

    def step(self, row, col, a):
        go = a == self.right[row, col]
        prize = float(go and row == col == self.N - 1)
        return min(col + 1, self.N - 1) if go else max(col - 1, 0), prize - 0.01 / self.N * go


def plan(P, R):
    """Backward induction. P[row, col, a] = probability of moving right, R = expected reward."""
    N, Q = len(R), np.zeros_like(R)
    V, c = np.zeros(N), np.arange(N)
    for row in reversed(range(N)):
        right, left = V[np.minimum(c + 1, N - 1)], V[np.maximum(c - 1, 0)]
        Q[row] = R[row] + P[row] * right[:, None] + (1 - P[row]) * left[:, None]
        V = Q[row].max(1)
    return Q
# [end]


# [region: agents]
class Counts:
    """What the diver has seen: for each (row, col, a) the visits, the moves to the right, the rewards."""
    def __init__(self, N):
        self.n, self.r, self.g = (np.zeros((N, N, 2)) for _ in range(3))
        self.steps = 1

    def add(self, row, col, a, reward, went_right):
        self.n[row, col, a] += 1
        self.r[row, col, a] += went_right
        self.g[row, col, a] += reward
        self.steps += 1
# [end]


# [region: scores]
def scores(kind, D, dial, rng):
    """One table of scores per episode; the diver takes the button with the larger score."""
    P = (D.r + 0.5) / (D.n + 1)                             # posterior mean, prior Beta(1/2, 1/2)
    R = D.g / np.maximum(D.n, 1)
    bonus = dial * np.sqrt(np.log(1 + D.steps) / (D.n + 1))
    if kind == 'bonus on the choice':                       # (7.29): plan, then add the bonus
        return plan(P, R) + bonus
    if kind == 'bonus in the reward':                       # add the bonus, then plan
        return plan(P, R + bonus)
    if kind == 'posterior sampling':                        # Algorithm 21, lines 4 and 5
        P = rng.beta(D.r + 0.5, D.n - D.r + 0.5)
        return plan(P, rng.normal(D.g / (D.n + 1), dial / np.sqrt(D.n + 1)))
    return plan(P, R)                                       # greedy, used by epsilon-greedy
# [end]


# [region: dive]
def dive(kind, N, dial, seed, episodes, stop=True):
    """Total reward of each episode. With stop, end after the first episode that takes the prize."""
    rng = np.random.default_rng([seed, N])
    sea, D, totals = DeepSea(N, np.random.default_rng([seed, N, 7])), Counts(N), []
    for _ in range(episodes):
        S, col, total = scores(kind, D, dial, rng), 0, 0.0
        for row in range(N):
            tie = abs(S[row, col, 0] - S[row, col, 1]) < 1e-9
            if tie or (kind == 'epsilon-greedy' and rng.random() < dial):
                a = rng.integers(2)
            else:
                a = int(np.argmax(S[row, col]))
            nxt, reward = sea.step(row, col, a)
            D.add(row, col, a, reward, a == sea.right[row, col])
            col, total = nxt, total + reward
        totals.append(total)
        if stop and total > 0.5:
            break
    return np.array(totals)
# [end]


# [region: dist]
def bellman(dist, transitions, gamma):
    """The distributional Bellman equation for one state. dist[s] is a list of (value, probability);
    transitions is a list of (probability, reward, next state), next state None at the end."""
    out = {}
    for p, r, s2 in transitions:
        for z, q in (dist[s2] if s2 is not None else [(0.0, 1.0)]):
            x = r + gamma * z                               # shrink by gamma, shift by r
            out[x] = out.get(x, 0.0) + p * q                # and mix
    return sorted(out.items())
# [end]


# [region: c51]
def project(values, probs, atoms):
    """C51: share the mass of each value between the two nearest atoms, more to the nearer one."""
    step, p = atoms[1] - atoms[0], np.zeros(len(atoms))
    b = (np.clip(values, atoms[0], atoms[-1]) - atoms[0]) / step
    low = np.minimum(np.floor(b).astype(int), len(atoms) - 2)
    np.add.at(p, low, probs * (low + 1 - b))
    np.add.at(p, low + 1, probs * (b - low))
    return p
# [end]


# [region: quantile]
def quantile_step(q, target, lr):
    """Quantile regression, one sampled target. q[i] aims at the level tau_i = (i + 1/2) / N. It
    moves up by lr * tau_i if the target is above it, and down by lr * (1 - tau_i) if it is below."""
    tau = (np.arange(len(q)) + 0.5) / len(q)
    return q + lr * (tau - (target < q))


def quantiles(values, probs, N):
    """The N midpoint quantiles of a list of atoms: the best N equal atoms in Wasserstein-1."""
    order = np.argsort(values)
    v, c = np.asarray(values, float)[order], np.cumsum(np.asarray(probs, float)[order])
    tau = (np.arange(N) + 0.5) / N
    lo, hi = np.searchsorted(c, tau - 1e-12), np.searchsorted(c, tau + 1e-12)
    return (v[lo] + v[np.minimum(hi, len(v) - 1)]) / 2  # middle of a flat piece
# [end]


def cdf_distance(v1, p1, v2, p2, power):
    """Integral of |F1 - F2|^power, to the 1/power: power 1 is the Wasserstein-1 distance, power 2 the Cramer distance."""
    x = np.union1d(v1, v2)
    F = lambda v, p: np.concatenate([[0], np.cumsum(np.asarray(p)[np.argsort(v)])])[np.searchsorted(np.sort(v), x[:-1], side='right')]
    return float((np.abs(F(v1, p1) - F(v2, p2)) ** power * np.diff(x)).sum() ** (1 / power))


# [region: encode]
def two_hot(y, atoms):
    return project(np.array([y]), np.array([1.0]), atoms)


def hl_gauss(y, atoms, sigma):
    """Mass of N(y, sigma^2) in the bin around each atom, renormalised to the range of the bins."""
    half = (atoms[1] - atoms[0]) / 2
    edges = np.append(atoms - half, atoms[-1] + half)
    F = np.array([math.erf((e - y) / (sigma * 2 ** 0.5)) for e in edges])
    return np.diff(F) / (F[-1] - F[0])
# [end]


# [region: bonuses]
def bonuses(counts, k):
    """What one visit pays under three intrinsic rewards. counts[j]: how often outcome j was seen
    before, k: what is seen now. Dirichlet model: q = (counts + 1) / (total + outcomes)."""
    q = (counts + 1) / (counts + 1).sum()
    after = counts + np.eye(len(counts))[k]
    q2 = (after + 1) / (after + 1).sum()
    count = 1 / np.sqrt(after.sum())                        # 1 / sqrt(N), this visit included
    surprise = -np.log(q[k])                                # (7.30)
    gain = (q2 * np.log(q2 / q)).sum()                      # information gain, p. 182
    return count, surprise, gain


def model_error(counts, p):
    """KL(p || q): needs the true distribution p, which the agent does not have."""
    q, on = (counts + 1) / (counts + 1).sum(), p > 0
    return float((p[on] * np.log(p[on] / q[on])).sum())
# [end]


# [region: empowerment]
def empowerment(P, iters=2000):
    """Largest mutual information, in bits, between an input a and an outcome s with P[a, s] = p(s | a).
    The Blahut-Arimoto iteration: raise the inputs whose outcomes stand out from the average outcome."""
    w = np.full(len(P), 1 / len(P))
    for _ in range(iters):
        with np.errstate(divide='ignore', invalid='ignore'):
            d = np.where(P > 0, P * np.log2(P / (w @ P)), 0).sum(1)
        w = w * 2 ** d
        w /= w.sum()
    return float(w @ d)
# [end]


def main():
    rng = np.random.default_rng(0)
    # planning over beliefs: the recursion, the layered version and a policy pushed forward must agree
    v, plan = bayes_optimal(12)
    X = paths(lambda t: plan[t], 12)[12]
    assert abs(V(((0, 0), (0, 0)), 12) - v) < 1e-12 and abs(bayes_reward(X) - v) < 1e-12
    print(f'Bayes-optimal, two arms, 12 pulls: {v:.6f} wins by recursion, by layers and by pushing the policy forward')
    # the exact regret against brute force over all sequences of rewards and choices
    def brute(policy, T, mu):
        total, stack = 0.0, [(0, 0, 0, 0, 1.0)]
        while stack:
            t, n1, w1, w2, w = stack.pop()
            if t == T:
                total += w * (T - n1 if mu[0] > mu[1] else n1) * abs(mu[0] - mu[1])
                continue
            p = np.broadcast_to(policy(t), (t + 1,) * 3)[n1, w1, w2]
            for q, m, d in ((p, mu[0], (1, 1, 0)), (p, 1 - mu[0], (1, 0, 0)), (1 - p, mu[1], (0, 0, 1)), (1 - p, 1 - mu[1], (0, 0, 0))):
                if q * m > 0:
                    stack.append((t + 1, n1 + d[0], w1 + d[1], w2 + d[2], w * q * m))
        return total
    for kind, dial in (('thompson', 1.0), ('ucb', 0.4), ('epsilon', 0.1), ('ucb constant', 0.7)):
        f = lambda t: policy_layer(kind, t, dial)
        a, b = regret(paths(f, 7)[7], 0.7, 0.3)[0, 0], brute(f, 7, (0.7, 0.3))
        assert abs(a - b) < 1e-12
        print(f'{kind}: exact regret after 7 pulls in the world (0.7, 0.3) {a:.6f}, by listing every history {b:.6f}')
    # Thompson sampling: the probability of (7.20) against the frequency of (7.21) and a fine quadrature
    p = thompson_prob(12)[3, 2, 4]                          # arm 1: 2 wins, 1 loss; arm 2: 4 wins, 5 losses
    f = np.mean([thompson(np.array([2, 4]), np.array([1, 5]), rng) == 0 for _ in range(40000)])
    x = (np.arange(200000) + 0.5) / 200000
    pdf = np.exp(2 * np.log(x) + np.log1p(-x) - betaln(3, 2))
    assert abs(p - (pdf * betainc(5, 6, x)).mean()) < 1e-9 and abs(p - f) < 4 * (p * (1 - p) / 40000) ** 0.5
    print(f'Thompson sampling, arm 1 with 2 wins and 1 loss, arm 2 with 4 and 5: P(arm 1 better) = {p:.4f}, drawn in {f:.4f} of 40,000 trials')
    a, n = ucb(np.array([2.0, 4.0]), np.array([3, 9]), 12), 9
    print(f'UCB1 on the same counts pulls arm {a + 1}')
    # minimax
    grid = np.linspace(0, 1, 11)
    z, mm, weight = minimax(6, grid)
    G = regret(paths(lambda t: mm[t], 6)[6], grid, grid)
    assert abs(G.max() - z) < 1e-8 and abs(sum(weight.values()) - 1) < 1e-8
    print(f'minimax, 6 pulls: the linear program says {z:.6f}, its policy has largest regret {G.max():.6f} on the grid')
    # Gittins: published values for gamma = 0.9 and 0.95, uniform prior, and optimality for two arms
    g = gittins(0, 0, 0.9)
    assert abs(g - 0.7029) < 5e-5 and abs(gittins(0, 0, 0.95) - 0.7614) < 5e-5
    T, tab = 80, gittins_table(0.9, 80)
    index = lambda t: (lambda n1, w1, w2, ok: choose(tab[n1, np.minimum(w1, n1)], tab[t - n1, np.minimum(w2, t - n1)]))(*layer(t))
    best, by_index = discounted_value(None, T, 0.9), discounted_value(index, T, 0.9)
    assert 0 <= best - by_index < 0.9 ** T / 0.1
    print(f'Gittins index of an untried arm: {g:.4f} at gamma = 0.9; two arms, 80 pulls: planning {best:.6f}, larger index {by_index:.6f}')
    # a Bayes-adaptive MDP: pay 0.45, four steps left
    take, attempt = door_choices(0, 0, 4, 0.45)
    print(f'door, 4 steps left, pay 0.45: take {take:.4f}, try {attempt:.4f}')
    # deep sea: random play finds the prize with chance 2^-N per episode
    e = np.array([len(dive('epsilon-greedy', 5, 1.0, s, 5000)) for s in range(400)])
    assert abs(e.mean() - 32) < 4 * e.std() / 20
    print(f'deep sea, N = 5: random play needs {e.mean():.1f} episodes on average (2^5 = 32, standard error {e.std() / 20:.1f}); '
          f'posterior sampling {np.mean([len(dive("posterior sampling", 5, 0.1, s, 5000)) for s in range(100)]):.1f}')
    # return distributions
    d = [(0.0, 1.0)]
    for _ in range(10):
        d = bellman({0: d}, [(0.5, 0, 0), (0.5, 1, 0)], 0.5)
    v, q = np.array(d).T
    fine = (np.arange(2 ** 14) + 0.5) / 2 ** 13             # the uniform distribution on [0, 2], as fine atoms
    w1 = cdf_distance(v, q, fine, np.full(2 ** 14, 0.5 ** 14), 1)
    assert abs(w1 - 2.0 ** -10) < 2e-6
    print(f'coin with gamma = 1/2: after 10 backups {len(d)} atoms, Wasserstein distance to the uniform law on [0, 2] {w1:.6f} = 2^-10')
    atoms = np.linspace(0, 2, 5)
    t = 0.5 * project(0.5 * atoms, np.full(5, 0.2), atoms) + 0.5 * project(1 + 0.5 * atoms, np.full(5, 0.2), atoms)
    assert abs(t @ atoms - 1) < 1e-12
    assert np.allclose(quantiles([-4, 5], [0.2, 0.8], 4), [-4, 5, 5, 5])
    qs = np.zeros(4)
    for k in range(200000):
        qs = quantile_step(qs, -4.0 if rng.random() < 0.2 else 5.0, 5 / (1 + k) ** 0.7)
    print(f'quantile regression on -4 (0.2) and 5 (0.8), N = 4: {qs.round(2)}, mean {qs.mean():.2f}; the true mean is 3.2')
    assert np.abs(qs - [-4, 5, 5, 5]).max() < 0.1
    y, a = 0.8, np.linspace(-2, 2, 5)
    print(f'encodings of {y} on atoms -2..2: two-hot {two_hot(y, a).round(3)}, HL-Gauss (sigma 0.75) {hl_gauss(y, a, 0.75).round(3)} with mean {hl_gauss(y, a, 0.75) @ a:.3f}')
    # intrinsic rewards
    c = np.array([3.0, 0, 0, 0])
    print('a cell seen 3 times with the same picture of 4: count, surprise, gain =', np.round(bonuses(c, 0), 4), ', KL', round(model_error(c, np.eye(4)[0]), 4))
    noisy = np.array([[0.9, 0.1], [0.1, 0.9]])              # binary symmetric channel: capacity 1 - H(0.1)
    cap = 1 + 0.1 * math.log2(0.1) + 0.9 * math.log2(0.9)
    assert abs(empowerment(noisy) - cap) < 1e-9 and abs(empowerment(np.eye(4)) - 2) < 1e-9
    print(f'empowerment of a button that fails one time in ten: {empowerment(noisy):.4f} bits, closed form {cap:.4f}')
    print('all assertions passed')


if __name__ == '__main__':
    main()
