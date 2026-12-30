"""Chapter 5, Sections 5.1 and 5.2, of the Murphy RL companion: small games and their exact solutions.

    .venv/bin/python books/murphy-rl-overview/code/ch05a_examples.py

runs every example and checks it against enumeration, exact fractions or a hand calculation. The page shows the regions
between the markers. For reuse (Chapter 5b): GAMES holds the matrix games as payoff matrices A (row player) and B (column
player); kuhn(), icy_chicken() and chicken_tree() are extensive-form games in one tree format (see `expected`);
to_normal_form turns any of them into matrices; solve_zero_sum, all_nash, correlated, qre and commit solve matrix games.
"""
import itertools
from fractions import Fraction

import numpy as np
from scipy.optimize import fsolve, linprog


def game(rows, cols, cells):
    """cells[i][j] = (reward of the row player, reward of the column player)."""
    c = np.array(cells, float)
    return {'rows': rows, 'cols': cols, 'A': c[:, :, 0], 'B': c[:, :, 1]}


def zero_sum(rows, cols, A):
    A = np.array(A, float)
    return {'rows': rows, 'cols': cols, 'A': A, 'B': -A}


GAMES = {
    'chicken': game('SL', 'SL', [[(0, 0), (7, 2)], [(2, 7), (6, 6)]]),              # (5.29): Stay, Leave
    'dilemma': game('CD', 'CD', [[(-1, -1), (-5, 0)], [(0, -5), (-3, -3)]]),        # Table 5.1(c), corrected
    'sexes': game('OF', 'OF', [[(2, 1), (0, 0)], [(0, 0), (1, 2)]]),                # Table 5.1(b), corrected
    'epsilon': game('AB', 'CD', [[(100, 100), (0, 0)], [(1, 2), (1, 1)]]),          # (5.24)
    'commit': game('UD', 'LR', [[(2, 1), (4, 0)], [(1, 0), (3, 1)]]),               # ours: leading helps
    'rps': zero_sum('RPS', 'RPS', [[0, -1, 1], [1, 0, -1], [-1, 1, 0]]),            # Table 5.1(a)
    'rps2': zero_sum('RPS', 'RPS', [[0, -1, 2], [1, 0, -1], [-2, 1, 0]]),           # ours: rock's win pays 2
    'duel': zero_sum('AB', 'XYZ', [[3, -1, 1], [-2, 2, 1]]),                        # ours: two rows, three columns
    'cycle': game('RPS', 'RPS', [[(0, 0), (0, 1), (1, 0)], [(1, 0), (0, 0), (0, 1)], [(0, 1), (1, 0), (0, 0)]]),
}


# [region: nashconv]
def returns(A, B, x, y):
    return x @ A @ y, x @ B @ y


def gains(A, B, x, y):
    """delta_i of (5.26): what each player would gain by switching to a best response, alone."""
    u1, u2 = returns(A, B, x, y)
    return (A @ y).max() - u1, (x @ B).max() - u2


def nash_conv(A, B, x, y):
    return sum(gains(A, B, x, y))


def exploitability(A, x, y):
    """(5.21), for a zero-sum game with rewards A for player 1."""
    return ((A @ y).max() - (x @ A).min()) / 2
# [end]


# [region: minimax]
def solve_zero_sum(A):
    """Player 1's half of (5.18): choose x and a floor v, and push the floor up.
    Constraints: (x @ A)[j] >= v for every pure reply j. Returns x, y, v."""
    def best_floor(M):
        m, n = M.shape
        res = linprog(c=np.r_[np.zeros(m), -1.0],                    # maximise v
                      A_ub=np.c_[-M.T, np.ones(n)], b_ub=np.zeros(n),
                      A_eq=[np.r_[np.ones(m), 0.0]], b_eq=[1.0],
                      bounds=[(0, None)] * m + [(None, None)])
        return res.x[:m], res.x[m]
    x, v = best_floor(A)
    y, w = best_floor(-A.T)                                          # player 2 earns -A
    assert abs(v + w) < 1e-8                                         # max min = min max
    return x, y, v
# [end]


def exact(x, limit=1000):
    return [Fraction(float(v)).limit_denominator(limit) for v in x]


def _solve(M, b):
    """Solve M z = b in fractions; None if singular."""
    n = len(M)
    T = [list(row) + [b[i]] for i, row in enumerate(M)]
    for c in range(n):
        p = next((r for r in range(c, n) if T[r][c] != 0), None)
        if p is None:
            return None
        T[c], T[p] = T[p], T[c]
        T[c] = [v / T[c][c] for v in T[c]]
        for r in range(n):
            if r != c and T[r][c] != 0:
                T[r] = [a - T[r][c] * d for a, d in zip(T[r], T[c])]
    return [row[-1] for row in T]


# [region: nash]
def all_nash(A, B):
    """Every equilibrium with equally large supports, as fractions (that is all, without ties)."""
    A, B = ([[Fraction(int(v)) for v in row] for row in M.tolist()] for M in (A, B))
    m, n, found = len(A), len(A[0]), []

    def indifferent(M, mine, theirs):
        """Their mix z on `theirs`, and my value v, such that all my actions in `mine` earn v."""
        rows = [[M[i][j] for j in theirs] + [Fraction(-1)] for i in mine]
        rows.append([Fraction(1)] * len(theirs) + [Fraction(0)])
        return _solve(rows, [Fraction(0)] * len(mine) + [Fraction(1)])
    Bt = [list(col) for col in zip(*B)]
    for k in range(1, min(m, n) + 1):
        for I in itertools.combinations(range(m), k):
            for J in itertools.combinations(range(n), k):
                y, x = indifferent(A, I, J), indifferent(Bt, J, I)
                if y is None or x is None or min(x[:-1] + y[:-1]) <= 0:
                    continue
                X = [x[I.index(i)] if i in I else Fraction(0) for i in range(m)]
                Y = [y[J.index(j)] if j in J else Fraction(0) for j in range(n)]
                if (all(sum(A[i][j] * Y[j] for j in range(n)) <= y[-1] for i in range(m))
                        and all(sum(B[i][j] * X[i] for i in range(m)) <= x[-1] for j in range(n))):
                    found.append((X, Y))
    return found
# [end]


# [region: ce]
def obedience(A, B, coarse=False):
    """Rows g with g @ pi_c.ravel() <= 0, one per possible deviation.
    CE:  told a, play b instead (the deviator has seen its recommendation).
    CCE: play b whatever would have been told (it decides before the draw)."""
    m, n = A.shape
    G = []
    for U, k in ((A, m), (B.T, n)):                    # U[own action, other's action]
        for b in range(k):
            swap = [np.where(np.arange(k)[:, None] == a, U[b] - U, 0.0) for a in range(k)]
            swap = [sum(swap)] if coarse else [s for a, s in enumerate(swap) if a != b]
            G += [(s if U is A else s.T).ravel() for s in swap]
    return np.array(G)


def correlated(A, B, w1=1.0, w2=1.0, coarse=False):
    """The (coarse) correlated equilibrium with the largest w1 * U1 + w2 * U2."""
    G = obedience(A, B, coarse)
    res = linprog(-(w1 * A + w2 * B).ravel(), A_ub=G, b_ub=np.zeros(len(G)),
                  A_eq=np.ones((1, A.size)), b_eq=[1.0], bounds=(0, None))
    return res.x.reshape(A.shape)
# [end]


# [region: qre]
def soft_response(q, alpha):
    """The maximiser of (5.27): expected value plus alpha times entropy."""
    e = np.exp((q - q.max()) / alpha)
    return e / e.sum()


def qre(A, B, alphas):
    """Follow the quantal response equilibrium from a warm alpha down to a cold one. The first guess
    is uniform play; each solution starts the search at the next alpha. alphas: decreasing."""
    m, n = A.shape
    z, path = np.r_[np.full(m, 1 / m), np.full(n, 1 / n)], []
    for alpha in alphas:
        def residual(z):
            x, y = z[:m], z[m:]
            return np.r_[x - soft_response(A @ y, alpha), y - soft_response(x @ B, alpha)]
        z = fsolve(residual, z, xtol=1e-11)
        assert np.abs(residual(z)).max() < 1e-9
        path.append((z[:m], z[m:]))
    return path
# [end]


# [region: regret]
def regret_matching(A, B, T, R1, R2, average_from=0):
    """Both players play each action in proportion to its positive regret. R1, R2: starting regrets.
    Expected rewards, so nothing is random. Returns policies xs, ys [T, actions]."""
    def policy(R):
        pos = np.maximum(R, 0)
        return pos / pos.sum() if pos.sum() > 0 else np.full(len(R), 1 / len(R))
    R1, R2, xs, ys = np.array(R1, float), np.array(R2, float), [], []
    for _ in range(T):
        x, y = policy(R1), policy(R2)
        q1, q2 = A @ y, x @ B                          # what each action would have earned
        R1 += q1 - x @ q1                              # (5.35), one term per action
        R2 += q2 - y @ q2
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)
# [end]


def hedge(A, B, T, x0, y0, rate):
    """Exponential weights with learning rate rate(t), the other classic no-regret rule. x0, y0: starting policies."""
    S1, S2, xs, ys = np.zeros(A.shape[0]), np.zeros(A.shape[1]), [], []
    for t in range(1, T + 1):
        z1, z2 = np.log(x0) + rate(t) * S1, np.log(y0) + rate(t) * S2
        x, y = np.exp(z1 - z1.max()), np.exp(z2 - z2.max())
        x, y = x / x.sum(), y / y.sum()
        S1 += A @ y
        S2 += x @ B
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)


# [region: shapley]
def shapley_orders(v, players):
    """Average marginal contribution over all orders of arrival. v maps a frozenset to a value."""
    phi, orders = dict.fromkeys(players, 0.0), list(itertools.permutations(players))
    for order in orders:
        team = frozenset()
        for i in order:
            phi[i] += (v[team | {i}] - v[team]) / len(orders)
            team |= {i}
    return phi
# [end]


def shapley_weights(v, players):
    """(5.37) with the weights of (5.38)."""
    from math import factorial
    n, phi = len(players), {}
    for i in players:
        rest = [j for j in players if j != i]
        phi[i] = sum(factorial(len(S)) * factorial(n - len(S) - 1) / factorial(n) * (v[frozenset(S) | {i}] - v[frozenset(S)])
                     for k in range(n) for S in itertools.combinations(rest, k))
    return phi


TEAM = {frozenset(k): v for k, v in {'': 0, 'A': 6, 'B': 3, 'C': 0, 'AB': 6, 'AC': 12, 'BC': 9, 'ABC': 12}.items()}


# [region: commit]
def commit(A, B, mixed=True):
    """Stackelberg: player 1 commits, player 2 sees it and replies. Ties go to the leader.
    One linear program per reply j: the best x for which j is a best reply. Returns x, j, value."""
    m, n = A.shape
    best = None
    if not mixed:                                      # backward induction over the rows
        for i in range(m):
            replies = np.flatnonzero(np.isclose(B[i], B[i].max()))
            j = max(replies, key=lambda j: A[i, j])
            if best is None or A[i, j] > best[2]:
                best = (np.eye(m)[i], int(j), float(A[i, j]))
        return best
    for j in range(n):
        res = linprog(-A[:, j], A_ub=(B - B[:, [j]]).T, b_ub=np.zeros(n),
                      A_eq=np.ones((1, m)), b_eq=[1.0], bounds=(0, None))
        if res.success and (best is None or -res.fun > best[2] + 1e-12):
            best = (res.x, j, float(-res.fun))
    return best
# [end]


# ---------------------------------------------------------------- extensive form
# A tree is ('leaf', (u1, u2)), ('chance', [(probability, child), ...]) or ('move', player, info, {action: child}).
# Nodes with the same `info` label are one information set. A policy is {info: {action: probability}}.
# [region: efg]
def expected(tree, pi):
    """(U1, U2) when both players follow pi."""
    if tree[0] == 'leaf':
        return np.array(tree[1], float)
    if tree[0] == 'chance':
        return sum(p * expected(child, pi) for p, child in tree[1])
    _, _, info, children = tree
    return sum(pi[info][a] * expected(child, pi) for a, child in children.items())


def best_response(tree, i, pi):
    """Player i's best response to the others in pi: one action for each information set."""
    nodes, choice = {}, {}                             # info -> [(weight, node)], info -> action

    def collect(node, w):                              # w: chance times the others' probabilities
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
        if info not in choice:                         # decide once for the whole set
            score = {a: sum(w * value(n[3][a]) for w, n in nodes[info]) for a in children}
            choice[info] = max(score, key=score.get)
        return value(children[choice[info]])
    collect(tree, 1.0)
    v = value(tree)
    for info in nodes:                                 # sets that this policy itself never reaches
        value(nodes[info][0][1])
    return choice, v
# [end]


# [region: bug]
def best_value_as_written(node, i, pi):
    """What player i earns with a best response to the policies in pi."""
    if node[0] == 'leaf':
        return node[1][i]
    if node[0] == 'chance':
        return sum(p * best_value_as_written(child, i, pi) for p, child in node[1])
    _, player, info, children = node
    values = {a: best_value_as_written(child, i, pi) for a, child in children.items()}
    if player == i:
        return max(values.values())
    return sum(pi[info][a] * v for a, v in values.items())
# [end]


def info_sets(tree, out=None):
    """{player: {info: list of actions}} in order of appearance."""
    out = {0: {}, 1: {}} if out is None else out
    if tree[0] == 'chance':
        for _, child in tree[1]:
            info_sets(child, out)
    elif tree[0] == 'move':
        out[tree[1]].setdefault(tree[2], list(tree[3]))
        for child in tree[3].values():
            info_sets(child, out)
    return out


def pure_policies(tree, i):
    sets = info_sets(tree)[i]
    return [{s: {a: float(a == c) for a in sets[s]} for s, c in zip(sets, combo)} for combo in itertools.product(*sets.values())]


def to_normal_form(tree):
    """Section 5.1.4: one action of the matrix game per deterministic policy. Returns policies of both players, A, B."""
    P1, P2 = pure_policies(tree, 0), pure_policies(tree, 1)
    U = np.array([[expected(tree, {**p, **q}) for q in P2] for p in P1])
    return P1, P2, U[:, :, 0], U[:, :, 1]


def behaviour(tree, i, policies, x):
    """The behaviour policy of a mixture x over deterministic policies: weigh each by whether its own moves reach the set."""
    sets = info_sets(tree)[i]
    num = {s: dict.fromkeys(a, 0.0) for s, a in sets.items()}

    def walk(node, w):
        if node[0] == 'chance':
            for _, child in node[1]:
                walk(child, w)
        elif node[0] == 'move':
            _, player, info, children = node
            for a, child in children.items():
                if player == i:
                    wa = w * np.array([p[info][a] for p in policies])
                    num[info][a] = float((x * wa).sum())
                    walk(child, wa)
                else:
                    walk(child, w)
    walk(tree, np.ones(len(policies)))
    return {s: {a: (v / sum(d.values()) if sum(d.values()) > 1e-12 else 1 / len(d)) for a, v in d.items()} for s, d in num.items()}


def tree_nash_conv(tree, pi):
    u = expected(tree, pi)
    return sum(best_response(tree, i, pi)[1] - u[i] for i in (0, 1))


def kuhn(open_cards=False):
    """Kuhn poker, p. 126 (open_cards=True: a different game, in which both cards are visible).
    Information sets are called card + betting so far: 'Q', 'Qb', 'Jcb'. c = check, b = bet, f = fold; a call is written
    c after a bet, as in Figure 5.3. The first player owns the sets without a move or with 'cb'."""
    rank = 'JQK'
    me = (lambda own, other: own + other) if open_cards else (lambda own, other: own)

    def show(x, y, chips):
        s = chips if rank.index(x) > rank.index(y) else -chips
        return ('leaf', (s, -s))

    def deal(x, y):
        fold1, fold2 = ('leaf', (-1, 1)), ('leaf', (1, -1))
        after_check = ('move', 1, me(y, x) + 'c', {'c': show(x, y, 1), 'b': ('move', 0, me(x, y) + 'cb', {'f': fold1, 'c': show(x, y, 2)})})
        after_bet = ('move', 1, me(y, x) + 'b', {'f': fold2, 'c': show(x, y, 2)})
        return ('move', 0, me(x, y), {'c': after_check, 'b': after_bet})
    return ('chance', [(1 / 6, deal(x, y)) for x in rank for y in rank if x != y])


def kuhn_nash(t):
    """The equilibria of Kuhn poker: player 1 may bluff with the jack with any probability t in [0, 1/3]."""
    b = lambda p: {'c': 1 - p, 'b': p}
    c = lambda p: {'f': 1 - p, 'c': p}
    return {'J': b(t), 'Q': b(0.0), 'K': b(3 * t), 'Jcb': c(0.0), 'Qcb': c(t + 1 / 3), 'Kcb': c(1.0),
            'Jc': b(1 / 3), 'Qc': b(0.0), 'Kc': b(1.0), 'Jb': c(0.0), 'Qb': c(1 / 3), 'Kb': c(1.0)}


def uniform_policy(tree):
    return {s: {a: 1 / len(acts) for a in acts} for d in info_sets(tree).values() for s, acts in d.items()}


CHICKEN = {('S', 'S'): (0, 0), ('S', 'L'): (7, 2), ('L', 'S'): (2, 7), ('L', 'L'): (6, 6)}


def chicken_tree(follower_sees=False):
    """Chicken as a tree. If the second driver does not see the first move, its two nodes are one information set."""
    return ('move', 0, 'row', {a: ('move', 1, 'col after ' + a if follower_sees else 'col', {b: ('leaf', CHICKEN[a, b]) for b in 'SL'}) for a in 'SL'})


def icy_chicken(row_sees=True, col_sees=False, crash=-6):
    """Chicken on a road that is dry or icy with even odds. A crash on ice pays `crash` instead of 0."""
    def road(w):
        pay = lambda a, b: (crash, crash) if w == 'icy' and a == b == 'S' else CHICKEN[a, b]
        col = 'col ' + w if col_sees else 'col'
        return ('move', 0, 'row ' + w if row_sees else 'row', {a: ('move', 1, col, {b: ('leaf', pay(a, b)) for b in 'SL'}) for a in 'SL'})
    return ('chance', [(0.5, road('dry')), (0.5, road('icy'))])


def two_rounds(wreck=False):
    """Chicken played twice, both drivers seeing the first round. wreck=True: a crash in round 1 ends the game."""
    def second(a, b):
        u = CHICKEN[a, b]
        if wreck and a == b == 'S':
            return ('leaf', u)
        return ('move', 0, 'row ' + a + b, {c: ('move', 1, 'col ' + a + b, {d: ('leaf', (u[0] + CHICKEN[c, d][0], u[1] + CHICKEN[c, d][1])) for d in 'SL'}) for c in 'SL'})
    return ('move', 0, 'row', {a: ('move', 1, 'col', {b: second(a, b) for b in 'SL'}) for a in 'SL'})


def main():
    f = lambda X: '(' + ', '.join(str(v) for v in X) + ')'
    for name in ('chicken', 'dilemma', 'sexes', 'epsilon', 'commit', 'rps', 'rps2', 'duel', 'cycle'):
        g = GAMES[name]
        for X, Y in all_nash(g['A'], g['B']):
            x, y = np.array(X, float), np.array(Y, float)
            assert nash_conv(g['A'], g['B'], x, y) < 1e-12
            print(f'{name}: equilibrium {f(X)} against {f(Y)}, returns ({returns(g["A"], g["B"], x, y)[0]:.4f}, {returns(g["A"], g["B"], x, y)[1]:.4f})')
    for name in ('rps', 'rps2', 'duel'):
        A = GAMES[name]['A']
        x, y, v = solve_zero_sum(A)
        X, Y, F = exact(x), exact(y), [[Fraction(int(a)) for a in r] for r in A.tolist()]
        low = min(sum(X[i] * F[i][j] for i in range(len(X))) for j in range(len(Y)))
        high = max(sum(F[i][j] * Y[j] for j in range(len(Y))) for i in range(len(X)))
        assert sum(X) == sum(Y) == 1 and low == high
        print(f'{name}: linear program {f(X)} against {f(Y)}; exact floor = exact ceiling = {low}')
    c = GAMES['chicken']
    p = correlated(c['A'], c['B'])
    assert np.allclose(p, [[0, .25], [.25, .5]], atol=1e-9)
    print(f'chicken: best correlated equilibrium {p.round(4).tolist()}, returns {(p * c["A"]).sum():.4f} and {(p * c["B"]).sum():.4f}')
    A, B = GAMES['rps2']['A'], GAMES['rps2']['B']
    alphas = np.geomspace(10, 0.01, 121)
    path = qre(A, B, alphas)
    assert all(nash_conv(A, B, x, y) <= al * 2 * np.log(3) for al, (x, y) in zip(alphas, path))
    for k in (40, 80, 120):
        al, (x, y) = round(alphas[k], 6), path[k]
        print(f'rps2: quantal response at alpha = {al}: {x.round(4)}, exploitability {exploitability(A, x, y):.4f}')
    xs, ys = regret_matching(A, B, 10000, [1, 0, 0], [0, 0, 0])
    print(f'rps2: regret matching, 10,000 rounds: average {xs.mean(0).round(4)}, NashConv {nash_conv(A, B, xs.mean(0), ys.mean(0)):.4f}; last {xs[-1].round(4)}, NashConv {nash_conv(A, B, xs[-1], ys[-1]):.4f}')
    a, b = shapley_orders(TEAM, 'ABC'), shapley_weights(TEAM, 'ABC')
    assert all(abs(a[i] - b[i]) < 1e-12 for i in 'ABC') and abs(sum(a.values()) - 12) < 1e-12
    print(f'team: Shapley values {({k: round(v, 4) for k, v in a.items()})}, by orders and by (5.38)')
    g = GAMES['commit']
    print(f'commit: pure {commit(g["A"], g["B"], False)}, mixed {commit(g["A"], g["B"])}')
    T = kuhn()
    P1, P2, A, B = to_normal_form(T)
    x, y, v = solve_zero_sum(A)
    pi = {**behaviour(T, 0, P1, x), **behaviour(T, 1, P2, y)}
    assert abs(v + 1 / 18) < 1e-9 and tree_nash_conv(T, pi) < 1e-8 and np.allclose(A, -B)
    print(f'Kuhn poker: {A.shape[0]} by {A.shape[1]} matrix, value {v:.6f} = -1/18; NashConv of the solution, played in the tree: {abs(tree_nash_conv(T, pi)):.1e}')
    for t in (0, 1 / 6, 1 / 3):
        assert tree_nash_conv(T, kuhn_nash(t)) < 1e-12
    w = uniform_policy(T)
    print(f'Kuhn poker: uniform policies earn {expected(T, w)[0]:.4f}, NashConv {tree_nash_conv(T, w):.4f}')
    bet = {**w, **{s: {'c': 0.0, 'b': 1.0} for s in 'JQK'}}
    wrong, right = best_value_as_written(T, 1, bet), best_response(T, 1, bet)
    assert abs(wrong - 1 / 2) < 1e-12 and abs(right[1] - 1 / 3) < 1e-12
    print(f'Kuhn poker, player 1 always bets: player 2 earns {right[1]:.4f} with {right[0]}; the function with the bug says {wrong:.4f}')
    print('all assertions passed')


if __name__ == '__main__':
    main()
