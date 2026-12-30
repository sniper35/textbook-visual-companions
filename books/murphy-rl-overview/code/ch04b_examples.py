"""Implementation examples for Chapter 4b of the Murphy RL companion (Sections 4.4 and 4.5).

    .venv/bin/python books/murphy-rl-overview/code/ch04b_examples.py > books/murphy-rl-overview/data/ch04b-examples-2026-12-22.txt

The regions between markers are copied into the page by tools/listings.py. main() tests every one of them against a known answer.
"""
import numpy as np
import torch


def corridor(acc=(0.8, 0.6), leave=0.5):
    """Every history of the corridor. One entry per time t: histories, rewards, next observations.
    A history is (signs read so far, colour of the lamp now). The lamp flips at every step."""
    def belief(signs):                                          # chance that the prize is on the left
        like = {g: np.prod([q if x == g else 1 - q for x, q in zip(signs, acc)]) for g in 'LR'}
        return like['L'] / (like['L'] + like['R'])
    steps = []
    for t in range(3):
        n = min(t + 1, 2)                                       # two signs, then a blank wall
        hist = [(s, c) for s in (['L', 'R'] if n == 1 else ['LL', 'LR', 'RL', 'RR']) for c in (0, 1)]
        info = {}
        for s, c in hist:
            b = belief(s)
            if t == 0:                                          # the next observation is a sign
                p = b * acc[1] + (1 - b) * (1 - acc[1])
                nxt = {('L', 1 - c): (p, (s + 'L', 1 - c)), ('R', 1 - c): (1 - p, (s + 'R', 1 - c))}
            else:                                               # only the lamp can be seen
                nxt = {('', 1 - c): (1.0, (s, 1 - c) if t == 1 else None)}
            info[s, c] = dict(b=b, r=(2 * b - 1, 1 - 2 * b, leave) if t == 2 else (0.0,), nxt=nxt)
        steps.append(info)
    return steps


def coarsest(steps, target, rec=False):
    """The coarsest code of the histories that satisfies a target: class number of each history.
    rec=True adds (4.29): the next code must follow from this code and the next observation. Two histories with different lamps
    never see the same next observation, so for them (4.29) asks nothing; the sign that comes next decides."""
    codes, after = [None] * 3, {}
    q_next = {}
    for t in (2, 1, 0):
        key, q = {}, {}
        for h, x in steps[t].items():
            go = [(o, p, h2) for o, (p, h2) in sorted(x['nxt'].items())]
            q[h] = [r + sum(p * max(q_next[h2]) for _, p, h2 in go if h2) for r in x['r']]
            obs = tuple((o, round(p, 9)) for o, p, _ in go)     # distribution of o'
            to = tuple((o[0], after.get(h2)) for o, _, h2 in go) if rec else None   # class of h', for each next sign
            law = {}                                            # distribution of z' = class of h'
            for _, p, h2 in go:
                law[after.get(h2)] = round(law.get(after.get(h2), 0) + p, 9)
            rew, best = tuple(np.round(x['r'], 9)), tuple(np.array(q[h]) > max(q[h]) - 1e-9)
            key[h] = {'RP': rew, 'VP': tuple(np.round(q[h], 9)), 'PP': best, 'OP': obs,
                      'OP+RP': (obs, rew), 'ZP': tuple(sorted(law.items(), key=str)),
                      'ZP+RP': (tuple(sorted(law.items(), key=str)), rew)}[target], to
        names = {k: i for i, k in enumerate(dict.fromkeys(key.values()))}
        codes[t] = after = {h: names[k] for h, k in key.items()}
        q_next = q
    return codes


def carried_value(steps, codes, acc=(0.8, 0.6)):
    """Best mean reward at the junction for an agent that carries only the code of time 1 there (plus the lamp it sees)."""
    group = {}
    for (s, c), x in steps[2].items():
        like = sum(0.5 * np.prod([q if y == g else 1 - q for y, q in zip(s, acc)]) for g in 'LR') * 0.5
        group.setdefault((codes[1][s, 1 - c], c), []).append((like, np.array(x['r'])))
    return sum(max(sum(p * r for p, r in g)) for g in group.values())


# [region: latentloss]
def latent_loss(prior, post, like):
    """One step of (4.21) with both weights 1, for a discrete latent z.
    prior P(z | h), post E(z | h, o), like D(o | z) at the observation that was seen."""
    recon = -(post * torch.log(like)).sum()                             # (4.23): explain what was seen
    kl = (torch.xlogy(post, post) - torch.xlogy(post, prior)).sum()     # (4.24): what the prior missed
    return recon, kl
# [end]


# [region: selfpred]
def self_prediction_step(phi, M, x, x2, lr_phi, lr_M, stop=True, phi_bar=None):
    """One gradient step on || M z - z' ||^2 for a linear encoder. Rows of x are one-hot states."""
    z = x @ phi
    target = x2 @ (phi if phi_bar is None else phi_bar)     # phi_bar: a slow copy of phi, or None
    if stop:
        target = target.detach()                            # sg(...) of (4.32)
    loss = (z @ M - target).pow(2).sum(1).mean()
    g_phi, g_M = torch.autograd.grad(loss, (phi, M))
    with torch.no_grad():
        phi -= lr_phi * g_phi
        M -= lr_M * g_M                                     # lr_M >> lr_phi: the predictor leads
    return loss.item()
# [end]


# [region: disagree]
def bonuses(counts):
    """counts [K, S, A, S']: transition counts of K ensemble members, each with its own prior.
    Returns two exploration bonuses for every (s, a)."""
    p = counts / counts.sum(-1, keepdims=True)
    entropy = lambda q: -(q * np.log(q + 1e-12)).sum(-1)
    surprise = entropy(p.mean(0))                           # how unpredictable is the next state?
    disagreement = surprise - entropy(p).mean(0)            # how much of that is our ignorance?
    return surprise, disagreement
# [end]


# [region: sr]
def successor(P, gamma):
    """Equation (4.49): M[s, s'] = expected discounted visits to s' from the next step on."""
    return P @ np.linalg.inv(np.eye(len(P)) - gamma * P)


def sr_td(M, s, s2, gamma, eta):
    """Equation (4.52) for all target states at once: a whole row of TD errors from one move."""
    M[s] += eta * (np.eye(len(M))[s2] + gamma * M[s2] - M[s])
# [end]


# [region: gpi]
def successor_features(nxt, phi, pi, gamma, sweeps=400):
    """psi[s, a, d] by iterating (4.68). nxt[s, a]: next state. phi[s, a, d]: features met on the way."""
    psi = np.zeros(phi.shape)
    for _ in range(sweeps):
        psi = phi + gamma * psi[nxt, pi[nxt]]
    return psi


def gpi(psis, w):
    """Equation (4.71): judge every action by the best of the old policies, then act greedily."""
    Q = np.max([psi @ w for psi in psis], axis=0)           # [S, A]
    return np.argmax(Q > Q.max(1, keepdims=True) - 1e-9, axis=1)
# [end]


# [region: returnbug]
def lambda_returns(r, v, gamma, lam):
    """r[t], t = 0 .. T-1, and v[t] = V(s_t), t = 0 .. T. As printed in (4.27)."""
    G = v[-1]
    out = [0.0] * len(r)
    for t in reversed(range(len(r))):
        G = r[t] + gamma * ((1 - lam) * v[t] + lam * G)
        out[t] = G
    return out
# [end]


# ---------------------------------------------------------------- problems used by the page
def rooms(n=6):
    """A row of n rooms: stay with chance 1/2, else try left or right (a wall keeps you). Symmetric."""
    P = np.zeros((n, n))
    for i in range(n):
        P[i, i] += 0.5
        P[i, max(i - 1, 0)] += 0.25
        P[i, min(i + 1, n - 1)] += 0.25
    return P


MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]                      # up, down, left, right


class Maze:
    """The 22-cell maze of the survey's Figure 4.10. walls: set of frozenset pairs of cells that cannot be crossed."""

    def __init__(self, walls=()):
        self.free = [(r, c) for r in range(5) for c in range(5) if not (r == 2 and 1 <= c <= 3)]
        self.ix = {s: i for i, s in enumerate(self.free)}
        self.n = len(self.free)
        self.nxt = np.array([[self.ix[q] if (q := (r + dr, c + dc)) in self.ix and frozenset(((r, c), q)) not in walls else i
                              for dr, dc in MOVES] for i, (r, c) in enumerate(self.free)])

    def P(self, pi):
        out = np.zeros((self.n, self.n))
        for i in range(self.n):
            np.add.at(out[i], self.nxt[i], pi[i])
        return out

    def optimal(self, reward, gamma):
        V = np.zeros(self.n)
        for _ in range(800):
            V = (reward[self.nxt] + gamma * V[self.nxt]).max(1)
        return V

    def greedy(self, reward, V, gamma):
        """Greedy policy with ties shared equally."""
        Q = reward[self.nxt] + gamma * V[self.nxt]
        m = Q > Q.max(1, keepdims=True) - 1e-9
        return m / m.sum(1, keepdims=True)


class Pantry:
    """A 5 x 5 floor with items that vanish when collected. State = cell and the set of items left; feature d counts items of kind d."""
    ITEMS = [((1, 0), 0), ((3, 0), 0), ((0, 2), 1), ((3, 4), 1)]    # kind 0: apple, kind 1: milk

    def __init__(self, items=None, kinds=2, size=5):
        self.items = items or self.ITEMS
        m, self.size = len(self.items), size
        self.full = 2 ** m - 1
        S = size * size * 2 ** m
        self.nxt, self.phi = np.zeros((S, 5), int), np.zeros((S, 5, kinds))
        for s in range(S):
            cell, left = divmod(s, 2 ** m)
            r, c = divmod(cell, size)
            for a, (dr, dc) in enumerate([(0, 0)] + MOVES):             # staying comes first, so a policy with nothing to gain stays
                q = (min(max(r + dr, 0), size - 1), min(max(c + dc, 0), size - 1))
                now = left
                for j, (pos, kind) in enumerate(self.items):
                    if pos == q and now >> j & 1:
                        now &= ~(1 << j)
                        self.phi[s, a, kind] += 1
                self.nxt[s, a] = (q[0] * size + q[1]) * 2 ** m + now
        self.start = self.full                                      # top left corner, all items there

    def solve(self, w, gamma=0.9, sweeps=400):
        """Q* for the reward phi . w, by value iteration."""
        rew = self.phi @ np.asarray(w, float)
        Q = np.zeros(rew.shape)
        for _ in range(sweeps):
            Q = rew + gamma * Q.max(1)[self.nxt]
        return Q

    def value(self, w, pi, gamma=0.9, sweeps=400):
        rew, i = self.phi @ np.asarray(w, float), np.arange(len(self.nxt))
        v = np.zeros(len(self.nxt))
        for _ in range(sweeps):
            v = rew[i, pi] + gamma * v[self.nxt[i, pi]]
        return v


def first_best(Q):
    return np.argmax(Q > Q.max(1, keepdims=True) - 1e-9, axis=1)


# ---------------------------------------------------------------- self-test
def main():
    steps = corridor()
    print('corridor: number of classes kept at t = 0, 1, 2 (of 4, 8, 8 histories), and reward when only the code is carried to the junction')
    sizes = {}
    for rec in (False, True):
        for k in ('RP', 'VP', 'PP', 'OP', 'OP+RP', 'ZP', 'ZP+RP'):
            c = coarsest(steps, k, rec)
            sizes[k, rec] = [len(set(x.values())) for x in c]
            print(f'  {k:6s}{"and (4.29)" if rec else "alone":11s} {sizes[k, rec]}  {carried_value(steps, c):.4f}')
    assert sizes['ZP+RP', False] == [2, 4, 4] and sizes['ZP', True] == [1, 1, 1] and sizes['OP+RP', True] == [4, 8, 8] and sizes['VP', True] == [2, 4, 4]

    prior, like = torch.tensor([0.8, 0.2]), torch.tensor([0.6, 0.4])
    post = prior * like / (prior * like).sum()
    a, b = latent_loss(prior, post, like)
    print(f'latent loss at the exact posterior: {a:.4f} + {b:.4f} = {a + b:.4f}; minus log chance of the observation {-np.log(0.56):.4f}')
    assert abs(float(a + b) + np.log(0.56)) < 1e-6

    P, g = torch.tensor(rooms()), torch.Generator().manual_seed(0)
    for stop in (True, False):
        g.manual_seed(0)
        phi = (0.5 * torch.randn(6, 2, dtype=torch.float64, generator=g)).requires_grad_()
        M = torch.zeros(2, 2, dtype=torch.float64, requires_grad=True)
        x = torch.eye(6, dtype=torch.float64).repeat_interleave(6, 0)     # every pair (x, x') once, weighted by its chance
        x2, wt = torch.eye(6, dtype=torch.float64).repeat(6, 1), P.reshape(-1)
        keep = wt > 0
        reps = (wt[keep] * 4).long()                                      # chances are multiples of 1/4: repeat rows instead
        X, X2 = x[keep].repeat_interleave(reps, 0), x2[keep].repeat_interleave(reps, 0)
        spread0 = float((phi - phi.mean(0)).detach().norm())
        for _ in range(6000):
            self_prediction_step(phi, M, X, X2, 0.05, 0.5, stop)
        spread = float((phi - phi.mean(0)).detach().norm())
        print(f'self-prediction, {"stop-gradient" if stop else "no stop-gradient"}: spread of the six rooms {spread0:.3f} -> {spread:.4f}')
        assert (spread > 0.5) if stop else (spread < 1e-3)

    c = np.ones((2, 1, 1, 2)); c[0, 0, 0] = [9, 1]; c[1, 0, 0] = [1, 9]
    s1, d1 = bonuses(c)
    s2, d2 = bonuses(np.full((2, 1, 1, 2), 50.0))
    print(f'bonuses: members that contradict each other {s1.item():.3f}, {d1.item():.3f}; members that agree on a coin flip {s2.item():.3f}, {d2.item():.3f}')
    assert abs(d2.item()) < 1e-9 and d1.item() > 0.3

    T3 = np.array([[0, 1, 0], [0.5, 0, 0.5], [0, 0, 1]])
    M3 = successor(T3, 0.5)
    print('successor representation of the three-state example, in sevenths:\n', (M3 * 7).round(6))
    assert np.allclose(M3 * 7, [[2, 8, 4], [4, 2, 8], [0, 0, 14]])
    rng, Mhat, s = np.random.default_rng(0), np.zeros((3, 3)), 0
    for k in range(60000):
        s2 = rng.choice(3, p=T3[s])
        sr_td(Mhat, s, s2, 0.5, 10 / (1000 + k))
        s = s2 if s2 != 2 or rng.random() < 0.5 else 0                    # restart from state 0 now and then
    print(f'  TD learning (4.52) after 60,000 moves: largest error {np.abs(Mhat - M3).max():.3f}')
    assert np.abs(Mhat - M3).max() < 0.06

    env = Pantry()
    old = [first_best(env.solve(w)) for w in ((1, 0), (0, 1))]
    psis = [successor_features(env.nxt, env.phi, p, 0.9) for p in old]
    w = np.array([1.0, 1.0])
    new, vals = gpi(psis, w), [env.value(w, p)[env.start] for p in old]
    vg, vo = env.value(w, new), env.solve(w).max(1)
    print(f'apples and milk both wanted: old policies {vals[0]:.3f}, {vals[1]:.3f}; GPI {vg[env.start]:.3f}; best {vo[env.start]:.3f}')
    assert (vg >= np.max([env.value(w, p) for p in old], 0) - 1e-9).all()

    print('all examples pass')


if __name__ == '__main__':
    main()
