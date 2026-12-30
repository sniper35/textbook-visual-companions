"""Chapter 3, Section 3.6, of the Murphy RL companion: RL as inference.

    .venv/bin/python books/murphy-rl-overview/code/ch03c_examples.py

runs every example and checks it against enumeration, a closed form or dynamic programming. The page shows the regions
between the markers.
"""
import math

import numpy as np
import torch


# [region: messages]
def backward(P, R, prior, eta, T, optimistic):
    """Condition a T-step MDP on O = 1. P[s, a, s2], R[s, a], prior[s, a] = pi_p(a | s).
    optimistic=True : exact posterior. The next state is averaged in exp space, so luck counts.
    optimistic=False: the answer of (3.129). The next state is averaged with the true dynamics.
    Returns the action distribution of every step, pi[t][s, a], and the value of the first step."""
    V, pi = np.zeros(len(P)), []
    for _ in range(T):
        nxt = eta * np.log(P @ np.exp(V / eta)) if optimistic else P @ V
        Q = R + nxt                                          # [S, A]
        V = eta * np.log((prior * np.exp(Q / eta)).sum(axis=1))
        pi.insert(0, prior * np.exp((Q - V[:, None]) / eta))
    return pi, V
# [end]


def enumerate_paths(P, R, prior, T, s0):
    """All trajectories with positive probability: (states, actions, prior, total reward)."""
    out = [((s0,), (), 1.0, 0.0)]
    for t in range(T):
        out = [(ss + (s2,), aa + (a,), p * prior[ss[-1], a] * P[ss[-1], a, s2], g + R[ss[-1], a])
               for ss, aa, p, g in out for a in range(P.shape[1]) for s2 in range(P.shape[2])
               if P[ss[-1], a, s2] * prior[ss[-1], a] > 0]
    return out


def lottery(p=0.1, prize=5.0, wage=1.0):
    """States: 0 start, 1 wage, 2 win, 3 lose. In the start: action 0 = work, 1 = ticket."""
    P, R = np.zeros((4, 2, 4)), np.zeros((4, 2))
    P[0, 0, 1], P[0, 1, 2], P[0, 1, 3] = 1, p, 1 - p
    P[1:, :, 3] = 1
    R[1], R[2] = wage, prize
    return P, R


# The road map of Scene 2: A to F = 0..5; two moves in every node; the cost of each move.
ROADS = {0: [(1, 1), (2, 2)], 1: [(3, 3), (4, 1)], 2: [(3, 2), (4, 3)], 3: [(5, 1), (5, 2)], 4: [(5, 4), (5, 2)], 5: [(5, 0), (5, 0)]}


def road_map():
    P, R = np.zeros((6, 2, 6)), np.zeros((6, 2))
    for s, moves in ROADS.items():
        for a, (s2, cost) in enumerate(moves):
            P[s, a, s2], R[s, a] = 1, -cost
    return P, R


# [region: mpo]
def temperature(q_values, eps):
    """E step, part 1: the eta that makes KL(q || pi_old) = eps, averaged over states.
    It minimises the convex dual g(eta) = eta * eps + eta * mean_s log mean_a exp(Q(s, a) / eta).
    q_values[s, j] = Q(s, a_j) with a_j drawn from pi_old."""
    top = q_values.max(axis=1, keepdims=True)

    def g(log_eta):
        eta = np.exp(log_eta)
        log_mean = np.log(np.exp((q_values - top) / eta).mean(axis=1))
        return eta * eps + np.mean(top[:, 0] + eta * log_mean)
    lo, hi = np.log(1e-4), np.log(1e4)
    for _ in range(100):  # ternary search on one convex function of log eta
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        lo, hi = (lo, b) if g(a) < g(b) else (a, hi)
    return np.exp((lo + hi) / 2)


def e_step(q_values, eta):
    """E step, part 2: one normalised weight per sampled action. They sum to 1 in each state."""
    w = np.exp((q_values - q_values.max(axis=1, keepdims=True)) / eta)
    return w / w.sum(axis=1, keepdims=True)


def ess(w):
    return 1 / (w ** 2).sum(axis=1)  # effective sample size: M if all equal, 1 if one has it all


def m_step(actions, w):
    """Weighted maximum likelihood for a Gaussian in one state: weighted mean and variance."""
    mu = (w * actions).sum(axis=-1)
    return mu, (w * (actions - mu[..., None]) ** 2).sum(axis=-1)
# [end]


def limited_m_step(mu0, var0, mu, var, eps_m):
    """(3.149) for a scalar Gaussian: maximise the weighted likelihood subject to
    KL(old || new) <= eps_m. The Lagrangian solution is the weighted fit to a mixture of q and the
    old policy, so one search over the multiplier is enough."""
    kl = lambda m, v: 0.5 * (var0 / v + (m - mu0) ** 2 / v - 1 + np.log(v / var0))

    def mix(c):  # c = lambda / (1 + lambda): the share of the old policy
        m = (1 - c) * mu + c * mu0
        return m, (1 - c) * (var + (mu - m) ** 2) + c * (var0 + (mu0 - m) ** 2)
    if kl(mu, var) <= eps_m:
        return mu, var
    lo, hi = 0.0, 1.0
    for _ in range(60):
        c = (lo + hi) / 2
        lo, hi = (c, hi) if kl(*mix(c)) > eps_m else (lo, c)
    return mix(hi)


# [region: smc]
def smc_first_action(P, R, prior, eta, T, s0, N, rng):
    """Sequential Monte Carlo: N particles walk through the model.
    Each step weights them by exp(r / eta) and resamples. The share of survivors that began with
    action a estimates the posterior of the first action, q(a | s0)."""
    s, first = np.full(N, s0), None
    for _ in range(T):
        # propose with the policy
        a = (rng.random(N)[:, None] > prior[s].cumsum(axis=1)[:, :-1]).sum(axis=1)
        first = a if first is None else first
        logw = R[s, a] / eta
        # move with the model
        s = (rng.random(N)[:, None] > P[s, a].cumsum(axis=1)[:, :-1]).sum(axis=1)
        w = np.exp(logw - logw.max())
        keep = rng.choice(N, N, p=w / w.sum())  # resample
        s, first = s[keep], first[keep]
    return np.bincount(first, minlength=P.shape[1]) / N
# [end]


# ------------------------------------------------------------------ the grid of Scenes 10 and 11
ROWS = ['...+', '.#.-', '....']                              # +1 and -1 end the episode


def grid_world(slip=0.1, gamma=0.9):
    """The textbook 3 x 4 grid. Actions up, down, left, right; with probability `slip` each the
    move goes to one side. The last state is 'over'. Entering + or - pays at once.
    Returns P, R and the list of free cells."""
    cells = [(r, c) for r in range(3) for c in range(4) if ROWS[r][c] == '.']
    n, idx = len(cells), {rc: i for i, rc in enumerate(cells)}
    D = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    side = {0: (2, 3), 1: (2, 3), 2: (0, 1), 3: (0, 1)}
    P, R = np.zeros((n + 1, 4, n + 1)), np.zeros((n + 1, 4))
    P[n, :, n] = 1
    for i, (r, c) in enumerate(cells):
        for a in range(4):
            for b, p in ((a, 1 - 2 * slip), (side[a][0], slip), (side[a][1], slip)):
                r2, c2 = r + D[b][0], c + D[b][1]
                ch = ROWS[r2][c2] if 0 <= r2 < 3 and 0 <= c2 < 4 else '#'
                if ch in '+-':
                    P[i, a, n] += p
                    R[i, a] += p * (1 if ch == '+' else -1)
                else:
                    P[i, a, i if ch == '#' else idx[(r2, c2)]] += p
    return P, R, cells


# [region: soft]
def soft_backup(P, R, gamma, V):
    return R + gamma * P @ V  # (3.151): the next state is averaged with the true dynamics


def soft_max(Q, alpha):
    """(3.161) and (3.157): V = alpha log sum_a exp(Q / alpha), and softmax(Q / alpha)."""
    top = Q.max(axis=1, keepdims=True)  # subtract the maximum, or exp overflows for small alpha
    e = np.exp((Q - top) / alpha)
    return top[:, 0] + alpha * np.log(e.sum(axis=1)), e / e.sum(axis=1, keepdims=True)


def soft_evaluate(P, R, gamma, pi, alpha):
    """The fixed point of (3.151) and (3.152) for a fixed policy pi[s, a], solved as a linear
    system. The last state is 'over': no more reward and no more entropy."""
    ent = -(pi * np.log(np.where(pi > 0, pi, 1))).sum(axis=1)
    ent[-1] = 0
    T = np.einsum('sa,sax->sx', pi, P)
    V = np.linalg.solve(np.eye(len(P)) - gamma * T, (pi * R).sum(axis=1) + alpha * ent)
    return V, soft_backup(P, R, gamma, V)


def soft_policy_iteration(P, R, gamma, alpha, rounds):
    pi, history = np.full(R.shape, 1 / R.shape[1]), []
    for _ in range(rounds):
        V, Q = soft_evaluate(P, R, gamma, pi, alpha)         # policy evaluation
        history.append((pi, V, Q))
        pi = soft_max(Q, alpha)[1]  # policy improvement, (3.166) with every policy allowed
    return history
# [end]


# [region: squash]
def sample_action(mu, log_std, eps):
    """Reparameterised sample from a squashed Gaussian and its log-density, one dimension."""
    u = mu + log_std.exp() * eps                             # standard deviation, not variance
    a = torch.tanh(u)
    log_normal = -0.5 * eps ** 2 - log_std - 0.5 * math.log(2 * math.pi)       # log-density of u
    # log(1 - tanh(u)^2), safe for large |u|
    log_slope = 2 * (math.log(2) - u - torch.nn.functional.softplus(-2 * u))
    return a, log_normal - log_slope                         # log-density of a
# [end]


class Nets(torch.nn.Module):
    """`copies` independent two-layer networks evaluated at once: inputs [copies, batch, d_in]."""

    def __init__(self, copies, d_in, d_out, hidden, gen):
        super().__init__()
        dims = [(d_in, hidden), (hidden, hidden), (hidden, d_out)]
        self.W = torch.nn.ParameterList([torch.randn(copies, i, o, generator=gen) / math.sqrt(i) for i, o in dims])
        self.b = torch.nn.ParameterList([torch.zeros(copies, 1, o) for _, o in dims])

    def forward(self, x):
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = torch.baddbmm(b, x, W)
            x = torch.nn.functional.silu(x) if i < 2 else x
        return x


# [region: sac]
def update_critics(critics, targets, actor, opt, batch, alpha, gamma, rho, eps):
    """Algorithm 11, lines 14 to 21. critics and targets are lists of N networks Q(s, a)."""
    s, a, r, s2 = batch
    with torch.no_grad():                                    # sg(y): the target is a constant
        mu, log_std = actor(s2).chunk(2, -1)
        # a fresh action from the current policy, not from the buffer
        a2, logp2 = sample_action(mu, log_std, eps)
        q2 = torch.stack([t(torch.cat([s2, a2], -1)) for t in targets]).amin(0)
        y = r + gamma * (q2 - alpha * logp2)                 # (3.165)
    loss = sum(((q(torch.cat([s, a], -1)) - y) ** 2).mean(1).sum() for q in critics)
    opt.zero_grad()
    loss.backward()
    opt.step()
    with torch.no_grad():
        for q, t in zip(critics, targets):
            for w, w_bar in zip(q.parameters(), t.parameters()):
                w_bar.lerp_(w, 1 - rho)                      # line 20


def update_actor(critics, actor, opt, s, alpha, eps):
    """Lines 23 to 27, as descent on (3.167). The gradient reaches theta through the action."""
    mu, log_std = actor(s).chunk(2, -1)
    a, logp = sample_action(mu, log_std, eps)
    # line 24: the average critic
    q = torch.stack([c(torch.cat([s, a], -1)) for c in critics]).mean(0)
    loss = (alpha * logp - q).mean(1).sum()
    opt.zero_grad()
    loss.backward()  # also fills the critics' .grad, which their optimiser clears
    opt.step()
    return -logp.detach().mean(1)  # an estimate of the entropy, for the temperature loss
# [end]


# [region: replay]
def one_round_as_written(policy, buffer_actions, q, eta):
    """MPO for one state with a few discrete actions: E step on samples, tabular M step."""
    w = np.exp(q[buffer_actions] / eta)
    w /= w.sum()
    return np.bincount(buffer_actions, weights=w, minlength=len(policy))
# [end]


# [region: replay_fixed]
def one_round(policy, M, q, eta, rng):
    # the current policy proposes; the buffer supplies states only
    actions = rng.choice(len(policy), M, p=policy)
    w = np.exp(q[actions] / eta)
    w /= w.sum()
    return np.bincount(actions, weights=w, minlength=len(policy))
# [end]


def main():
    P, R = lottery()
    prior = np.full((4, 2), 0.5)
    paths = enumerate_paths(P, R, prior, 2, 0)
    w = np.array([p * math.exp(g) for _, _, p, g in paths])
    ticket = sum(wi for wi, (_, aa, _, _) in zip(w, paths) if aa[0] == 1) / w.sum()
    pi, V = backward(P, R, prior, 1.0, 2, True)
    piq, Vq = backward(P, R, prior, 1.0, 2, False)
    assert np.isclose(pi[0][0, 1], ticket) and np.isclose(V[0], np.log(w.sum()))
    assert np.isclose(piq[0][0, 1], math.exp(.5) / (math.exp(.5) + math.e))
    print(f'lottery: posterior of the ticket {ticket:.4f} (enumeration and messages), variational policy {piq[0][0, 1]:.4f}')
    print(f'  log evidence {V[0]:.4f}, best evidence lower bound {Vq[0]:.4f}')

    P, R = road_map()
    pr = np.full((6, 2), 0.5)
    paths = enumerate_paths(P, R, pr, 3, 0)
    w = np.array([p * math.exp(g) for _, _, p, g in paths])
    pi, V = backward(P, R, pr, 1.0, 3, True)
    first = sum(wi for wi, q in zip(w, paths) if q[1][0] == 0) / w.sum()
    assert np.isclose(pi[0][0, 0], first)
    est = np.array([smc_first_action(P, R, pr, 1.0, 3, 0, 1000, np.random.default_rng(k))[0] for k in range(40)])
    assert abs(est.mean() - first) < 5 * est.std(ddof=1) / 40 ** .5
    print(f'road map: posterior of the first move up {first:.4f}; 40 runs of SMC, 1,000 particles: {est.mean():.4f} (se {est.std(ddof=1) / 40 ** .5:.4f})')

    rng = np.random.default_rng(0)
    a = rng.normal(size=(1, 200_000))
    q = -0.5 * (a - 2) ** 2
    eta = temperature(q, 0.5)
    w = e_step(q, eta)
    mu, var = m_step(a, w)
    kl = (w * np.log(w * a.size)).sum()
    # closed form: q is N(2 / (1 + eta), eta / (1 + eta)); find by bisection the eta at which its KL is 0.5
    lo, hi = 0.05, 50.0
    for _ in range(100):
        h = (lo + hi) / 2
        m, v = 2 / (1 + h), h / (1 + h)
        lo, hi = (h, hi) if 0.5 * (v + m * m - 1 - math.log(v)) > 0.5 else (lo, h)
    assert abs(kl - 0.5) < 1e-6 and abs(eta - h) < 0.01 and abs(var[0] - v) < 0.01 and abs(mu[0] - m) < 0.01
    print(f'MPO, one state: eta = {eta:.4f}, KL(q || pi) = {kl:.6f}, fit N({mu[0]:.3f}, {var[0]:.3f}); closed form eta = {h:.4f}, N({m:.3f}, {v:.3f}); ESS/M = {ess(w)[0] / a.size:.3f}')

    P, R, cells = grid_world()
    V = np.zeros(len(P))
    for _ in range(2000):
        V = soft_max(soft_backup(P, R, 0.9, V), 0.02)[0]
        V[-1] = 0
    hist = soft_policy_iteration(P, R, 0.9, 0.02, 12)
    assert np.allclose(hist[-1][1], V, atol=1e-9) and all((b[2] >= a[2] - 1e-12).all() for a, b in zip(hist, hist[1:]))
    print(f'grid, alpha = 0.02: soft value iteration and 12 rounds of soft policy iteration agree, largest gap {np.abs(hist[-1][1] - V).max():.1e}; no Q-value ever fell')

    mu, ls = torch.tensor(0.4), torch.tensor(-0.3)
    x = torch.linspace(-8, 8, 200_001, dtype=torch.float64)
    a, lp = sample_action(mu.double(), ls.double(), x)
    mass = torch.trapezoid(lp.exp(), a).item()
    assert abs(mass - 1) < 1e-6
    print(f'squashed Gaussian: the corrected density integrates to {mass:.6f}')

    q, buffer = np.array([1, 0.5, 0]), rng.integers(0, 3, 100_000)
    p1 = p2 = np.full(3, 1 / 3)
    for _ in range(5):
        p1, p2 = one_round_as_written(p1, buffer, q, 1.0), one_round(p2, 100_000, q, 1.0, rng)
    s1, s5 = np.exp(q) / np.exp(q).sum(), np.exp(5 * q) / np.exp(5 * q).sum()
    assert np.allclose(p1, s1, atol=0.01) and np.allclose(p2, s5, atol=0.01)
    print(f'five rounds of MPO: actions from the buffer {p1.round(3)}, exact {s1.round(3)}; from the current policy {p2.round(3)}, exact {s5.round(3)}')
    print('all assertions passed')


if __name__ == '__main__':
    main()
