"""Chapter 2, first half, of the Murphy RL companion: planning with a known model, then learning values from samples.

    .venv/bin/python books/murphy-rl-overview/code/ch02a_examples.py

runs every example and checks it against exact answers. The page shows the regions between the markers.
"""
import numpy as np
import torch


# [region: column]
def column(n=3, slip=0.0):
    """Figure 2.1: n cells in a column, an exit at each end. States 0..n-1, then n = top exit, n+1 = bottom exit.
    P[s, a, s2] = p(s2 | s, a) for a = 0 (up), 1 (down); R[s, a] = expected reward. Only the bottom exit pays 1."""
    P = np.zeros((n + 2, 2, n + 2))
    for s in range(n):
        above = s - 1 if s > 0 else n
        below = s + 1 if s < n - 1 else n + 1
        P[s, 0, above], P[s, 0, below] = 1 - slip, slip      # with slip > 0 a move sometimes goes the other way
        P[s, 1, below], P[s, 1, above] = 1 - slip, slip
    P[n, :, n] = P[n + 1, :, n + 1] = 1.0                    # the exits are absorbing and pay nothing more
    R = P[:, :, n + 1].copy()                                # reward 1 on entering the bottom exit
    R[n + 1] = 0.0
    return P, R
# [end]


# [region: planners]
def backup(P, R, gamma, V):
    """One-step lookahead for every state and action: R(s, a) + gamma * sum_s2 p(s2 | s, a) V(s2)."""
    return R + gamma * P @ V                                 # shape [S, A]


def value_iteration(P, R, gamma, eps=1e-8):
    """Equation (2.9). Stops when the answer is within eps of V* in every state, and returns the greedy policy."""
    V, sweeps = np.zeros(len(P)), 0
    while True:
        new = backup(P, R, gamma, V).max(axis=1)
        change, V, sweeps = np.abs(new - V).max(), new, sweeps + 1
        if change * gamma / (1 - gamma) <= eps:              # then |V - V*| <= eps, by the contraction (2.10)
            return V, backup(P, R, gamma, V).argmax(axis=1), sweeps


def evaluate(P, R, gamma, pi):
    """Equation (2.11): solve (I - gamma T) v = r for a deterministic policy pi[s]."""
    s = np.arange(len(P))
    return np.linalg.solve(np.eye(len(P)) - gamma * P[s, pi], R[s, pi])


def policy_iteration(P, R, gamma, pi):
    """Evaluate, then act greedily; keep the old action on a tie, so the loop ends when nothing is strictly better."""
    s, history = np.arange(len(P)), []
    while True:
        v = evaluate(P, R, gamma, pi)
        history.append((pi, v))
        q = backup(P, R, gamma, v)
        better = q.max(axis=1) > q[s, pi] + 1e-12
        if not better.any():
            return v, pi, history
        pi = np.where(better, q.argmax(axis=1), pi)
# [end]


# [region: rtdp]
def rtdp_trial(succ, goal, start, V, max_steps=10_000):
    """One walk of real-time dynamic programming on a graph where every move costs 1 (gamma = 1).
    succ[s] lists the neighbours of s. Only the states on the walk are backed up. Returns (walk, largest change)."""
    s, walk, change = start, [start], 0.0
    while s != goal and len(walk) <= max_steps:
        q = [-1 + V[s2] for s2 in succ[s]]                   # one-step lookahead at the current state only
        best = int(np.argmax(q))
        change = max(change, abs(q[best] - V[s]))
        V[s] = q[best]                                       # the Bellman backup
        s = succ[s][best]                                    # act greedily
        walk.append(s)
    return walk, change
# [end]


# [region: lambda_returns]
def lambda_returns(r, v_next, terminal, gamma, lam):
    """Equation (2.25), from the last step to the first.
    r[t], v_next[t] = V(s_{t+1}) and terminal[t] (did s_{t+1} end the episode?), all of length T."""
    G, out = v_next[-1], np.zeros(len(r))                    # start from V(s_T); the mask removes it if s_T is terminal
    for t in reversed(range(len(r))):
        G = r[t] + gamma * (1 - terminal[t]) * ((1 - lam) * v_next[t] + lam * G)
        out[t] = G
    return out
# [end]


# [region: td_lambda]
def td_lambda(episode, V, gamma, lam, lr):
    """Online TD(lambda) for a table: equations (2.26) and (2.27). episode = [(s, r, s2, terminal), ...]."""
    z = np.zeros_like(V)                                     # the trace is reset at the start of each episode
    for s, r, s2, terminal in episode:
        delta = r + gamma * V[s2] * (1 - terminal) - V[s]
        z *= gamma * lam                                     # every state's trace fades
        z[s] += 1.0                                          # the gradient of V(s) for a table: 1 at s, 0 elsewhere
        V += lr * delta * z                                  # one error, credited to all recent states
    return V
# [end]


# [region: torch_td]
def td_loss(net, x, r, x2, terminal, gamma):
    """Semi-gradient TD, equation (2.18). x, x2: [B, features]; r, terminal: [B]."""
    with torch.no_grad():                                    # the target is a constant: this is the "semi" in semi-gradient
        target = r + gamma * (1 - terminal) * net(x2).squeeze(-1)
    v = net(x).squeeze(-1)
    return 0.5 * ((target - v) ** 2).mean()                  # its gradient is -(delta * grad V).mean()
# [end]


# [region: torch_bug]
def td_loss_as_written(net, x, r, x2, terminal, gamma):
    target = r + gamma * (1 - terminal) * net(x2).squeeze(-1)
    v = net(x).squeeze(-1)
    return 0.5 * ((target - v) ** 2).mean()
# [end]


# [region: td_vs_mc]
def every_visit_mc(episode, V, gamma, lr):
    """Equation (2.16). Nothing can be updated before the episode has ended."""
    G = 0.0
    for s, r, _, _ in reversed(episode):
        G = r + gamma * G
        V[s] += lr * (G - V[s])
    return V


def td0(episode, V, gamma, lr):
    """Equation (2.17). Every update could be made while the agent is still walking."""
    for s, r, s2, terminal in episode:
        V[s] += lr * (r + gamma * V[s2] * (1 - terminal) - V[s])
    return V
# [end]


def fit_column(loss_fn, steps=4000, lr=0.5):
    """Full-batch gradient descent on all six (state, random move) transitions of the column, gamma = 0.9."""
    P, R = column()
    x, r, x2, end = [], [], [], []
    for s in range(3):
        for a in (0, 1):
            s2 = int(P[s, a].argmax())
            x.append(np.eye(3)[s]); r.append(R[s, a]); end.append(float(s2 >= 3))
            x2.append(np.eye(3)[s2] if s2 < 3 else np.zeros(3))
    x, r, x2, end = (torch.tensor(np.array(v), dtype=torch.float64) for v in (x, r, x2, end))
    net = torch.nn.Linear(3, 1, bias=False, dtype=torch.float64)      # one weight per state: a table
    torch.nn.init.zeros_(net.weight)
    opt = torch.optim.SGD(net.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss_fn(net, x, r, x2, end, 0.9).backward()
        opt.step()
    return net.weight.detach().numpy().ravel()


WALK = [(1, 0.0, 2, 0), (2, 0.0, 1, 0), (1, 0.0, 2, 0), (2, 1.0, 4, 1)]   # s2, s3, s2, s3, bottom exit


def main():
    P, R = column()
    V, pi, sweeps = value_iteration(P, R, 0.9)
    assert np.allclose(V[:3], [0.81, 0.9, 1.0]) and list(pi[:3]) == [1, 1, 1]
    v, pi2, history = policy_iteration(P, R, 0.9, np.zeros(5, int))
    assert np.allclose(v, V, atol=1e-8)
    print(f'column: V* = {V[:3].round(4)} after {sweeps} sweeps; policy iteration from "always up" evaluated {len(history)} policies')

    succ = {0: [1, 3], 1: [0, 2], 2: [1, 4], 3: [0, 4], 4: []}
    v_graph = np.zeros(5)
    trials = 0
    while True:
        walk, change = rtdp_trial(succ, 4, 0, v_graph)
        trials += 1
        if change == 0:
            break
    assert v_graph[0] == -2 and len(walk) == 3
    print(f'RTDP on a five-node graph: V(start) = {v_graph[0]:.0f} after {trials} walks, last walk {walk}')

    v_table = np.array([0.1, 0.3, 0.6, 0, 0])
    s2 = [s2 for _, _, s2, _ in WALK]
    G = lambda_returns([0, 0, 0, 1], v_table[s2], [0, 0, 0, 1], 0.9, 0.5)
    assert np.isclose(G[0], 0.47655)
    print(f'lambda-returns of the walk, lambda = 0.5: {G.round(5)}')

    V0 = td_lambda(WALK, np.zeros(5), 0.9, 0.8, 0.5)
    assert np.allclose(V0[1:3], 0.5 * np.array([1.093248, 1.5184]))
    print(f'TD(0.8) after one walk from V = 0: V(s2) = {V0[1]:.4f}, V(s3) = {V0[2]:.4f}')
    print(f'MC after the same walk: {every_visit_mc(WALK, np.zeros(5), 0.9, 0.5)[1:3].round(4)}; TD(0): {td0(WALK, np.zeros(5), 0.9, 0.5)[1:3].round(4)}')

    exact = np.linalg.solve(np.eye(3) - 0.9 * P.mean(axis=1)[:3, :3], R.mean(axis=1)[:3])
    good, bad = fit_column(td_loss), fit_column(td_loss_as_written)
    assert np.allclose(good, exact, atol=1e-8) and np.abs(bad - exact).max() > 0.02
    print(f'exact V of the random policy {exact.round(4)}; torch with no_grad {good.round(4)}; without {bad.round(4)}')
    print('all assertions passed')


if __name__ == '__main__':
    main()
