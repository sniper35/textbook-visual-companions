"""Chapter 2, second half, of the Murphy RL companion: SARSA, Q-learning and deep Q-networks.

    .venv/bin/python books/murphy-rl-overview/code/ch02b_examples.py

runs every example and compares it with a known answer (dynamic programming or a closed form).
The page shows the regions between the markers. The environments (ledge, maze, open grid) are ours.
"""
import numpy as np
import torch

MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]                   # up, down, left, right


# ------------------------------------------------------------------ environments: tables nxt[s, a], rew[s, a], done[s, a]
def ledge(rows=4, cols=6, fall=-30.0):
    """Start bottom left, exit bottom right, a drop between them. A move costs 1, falling costs 30 and ends the episode."""
    start, goal = (rows - 1) * cols, rows * cols - 1
    nxt, rew, done = np.zeros((goal + 1, 4), int), np.full((goal + 1, 4), -1.0), np.zeros((goal + 1, 4), bool)
    for s in range(goal + 1):
        for a, (dr, dc) in enumerate(MOVES):
            r, c = min(max(s // cols + dr, 0), rows - 1), min(max(s % cols + dc, 0), cols - 1)
            nxt[s, a] = r * cols + c
            if start < nxt[s, a] < goal:
                rew[s, a], done[s, a] = fall, True
            done[s, a] |= nxt[s, a] == goal
    live = [s for s in range(goal + 1) if not start < s <= goal]                # states an agent can stand in
    return dict(nxt=nxt, rew=rew, done=done, start=start, goal=goal, live=np.array(live), shape=(rows, cols))


MAZE = ['......', '.####.', '....#.', '.##.#.', '.#....', '.#.##G']


def maze(rows=MAZE):
    """Free cells of a small maze; entering G pays 1 and ends the episode. xy holds the network's input, scaled to [-1, 1]."""
    free = [(r, c) for r, row in enumerate(rows) for c, ch in enumerate(row) if ch != '#']
    index = {cell: i for i, cell in enumerate(free)}
    goal = [i for i, (r, c) in enumerate(free) if rows[r][c] == 'G'][0]
    nxt = np.array([[index.get((r + dr, c + dc), i) for dr, dc in MOVES] for i, (r, c) in enumerate(free)])
    live = np.array([i for i in range(len(free)) if i != goal])
    xy = 2 * np.array(free) / (len(rows) - 1) - 1
    return dict(nxt=nxt, rew=(nxt == goal) * 1.0, done=nxt == goal, goal=goal, live=live, cells=free, xy=xy)


def dp(env, gamma, eps=0.0, tol=1e-12):
    """The known answer. eps = 0: Q*. eps > 0: the best Q among policies that act at random with probability eps."""
    Q = np.zeros(env['nxt'].shape)
    while True:
        V = (1 - eps) * Q.max(1) + eps * Q.mean(1)
        new = env['rew'] + gamma * ~env['done'] * V[env['nxt']]
        if np.abs(new - Q).max() < tol:
            return new
        Q = new


# [region: control]
def act(Q, s, eps, rng):
    """Epsilon-greedy, ties broken at random."""
    if rng.random() < eps:
        return rng.integers(Q.shape[1])
    return rng.choice(np.flatnonzero(Q[s] == Q[s].max()))


def td_control(env, method, episodes, gamma, eps, lr, rng, Q=None):
    """Tabular SARSA (2.28) or Q-learning (Algorithm 1). env holds tables nxt, rew, done [S, A]."""
    Q = np.zeros(env['nxt'].shape) if Q is None else Q
    for _ in range(episodes):
        s, a, end = rng.choice(env['live']), rng.integers(4), False  # random first pair
        while not end:
            s2, r, end = env['nxt'][s, a], env['rew'][s, a], env['done'][s, a]
            if method == 'sarsa':
                a2 = act(Q, s2, eps, rng)  # the action the agent really takes next, slips included
                after = Q[s2, a2]
            else:
                after = Q[s2].max()  # the best action, whatever the agent does next
            delta = r + gamma * (not end) * after - Q[s, a]  # equation (2.33): nothing follows the end
            Q[s, a] += lr * delta
            s, a = s2, a2 if method == 'sarsa' else act(Q, s2, eps, rng)
    return Q
# [end]


# [region: sarsa_lambda]
def sarsa_lambda_episode(steps, Q, gamma, lam, lr):
    """Equations (2.29) to (2.31) on one recorded episode [(s, a, r, s2, a2, end), ...]."""
    N = np.zeros_like(Q)                                     # traces start at zero in every episode
    for s, a, r, s2, a2, end in steps:
        delta = r + gamma * (not end) * Q[s2, a2] - Q[s, a]
        N[s, a] += 1  # the visit itself: without this line N stays 0
        Q += lr * delta * N  # (2.29): every pair with a trace shares the error
        N *= gamma * lam                                     # (2.31)
    return Q
# [end]


# [region: double]
def double_q_update(Q, s, a, r, s2, end, gamma, lr, rng):
    """Double Q-learning (Hasselt, 2010). Q: [2, S, A]. A coin decides which table learns."""
    i = rng.integers(2)
    best = Q[i, s2].argmax()                                 # one table chooses ...
    target = r + gamma * (not end) * Q[1 - i, s2, best]  # ... and the other evaluates
    Q[i, s, a] += lr * (target - Q[i, s, a])
# [end]


# [region: targets]
def target(kind, r, end, gamma, q_bar, q=None, gn=None):
    """Regression targets for one minibatch. q_bar: frozen networks at s', shape [N, B, A]; q: online.
    gn = gamma ** n for n-step targets; r is then the sum of n discounted rewards, s' the state after."""
    disc = (gamma if gn is None else gn) * (1 - end)                              # [B]
    if kind == 'dqn':                                                             # (2.39)
        after = q_bar[0].max(-1).values
    elif kind == 'double':  # (2.44): online chooses, frozen evaluates
        after = q_bar[0].gather(-1, q[0].argmax(-1, keepdim=True))[:, 0]
    elif kind == 'clipped':                                                       # (2.45)
        after = q_bar.gather(-1, q.argmax(-1, keepdim=True))[..., 0].min(0).values
    elif kind == 'redq':  # (2.46); pass a random subset of the ensemble
        after = q_bar.min(0).values.max(-1).values
    return r + disc * after
# [end]


# [region: dqn]
def dqn(env, steps, gamma=0.95, eps=0.2, lr=1e-3, batch=32, sync=200, cap=50, hidden=64,
        seed=0, replay=True, frozen=True):
    """Algorithm 2: one environment step and one gradient step per iteration, with a target network."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = torch.nn.Sequential(torch.nn.Linear(2, hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, 4))
    old = [p.detach().clone() for p in net.parameters()]                          # the frozen copy
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    x = torch.tensor(env['xy'], dtype=torch.float32)
    names, D, s, t = [n for n, _ in net.named_parameters()], [], rng.choice(env['live']), 0
    for k in range(steps):
        with torch.no_grad():
            a = rng.integers(4) if rng.random() < eps else int(net(x[s]).argmax())
        s2, r, end = env['nxt'][s, a], env['rew'][s, a], env['done'][s, a]
        D.append((s, a, r, s2, end))  # end is True only for a real terminal state
        t += 1
        s, t = (rng.choice(env['live']), 0) if end or t == cap else (s2, t)  # a time limit is no end
        if len(D) <= batch:
            continue
        rows = rng.integers(len(D), size=batch) if replay else range(len(D) - batch, len(D))
        bs, ba, br, bs2, be = (torch.tensor(np.array(v)) for v in zip(*(D[i] for i in rows)))
        with torch.no_grad():  # the target is a constant
            weights = dict(zip(names, old)) if frozen else dict(net.named_parameters())
            q_bar = torch.func.functional_call(net, weights, x[bs2])
            y = target('dqn', br.float(), be.float(), gamma, q_bar[None])
        loss = (net(x[bs]).gather(1, ba[:, None])[:, 0] - y).square().mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if k % sync == 0:
            old = [p.detach().clone() for p in net.parameters()]
    with torch.no_grad():
        return net(x).numpy()
# [end]


# [region: dueling]
class DuelingHead(torch.nn.Module):
    def __init__(self, width, actions):
        super().__init__()
        self.v, self.adv = torch.nn.Linear(width, 1), torch.nn.Linear(width, actions)

    def forward(self, h):                                    # h: [B, width] -> Q: [B, actions]
        adv = self.adv(h)
        return self.v(h) + adv - adv.mean(-1, keepdim=True)  # mean version; (2.54) uses the max
# [end]


# [region: per]
def sample_prioritized(delta, batch, alpha, beta, rng, eps=1e-6):
    """Prioritised replay. delta: last TD error of every stored row. Returns indices, loss weights."""
    p = (np.abs(delta) + eps) ** alpha  # equation (2.37), with the absolute value
    prob = p / p.sum()                                       # equation (2.38)
    i = rng.choice(len(delta), size=batch, p=prob)
    w = (len(delta) * prob[i]) ** -beta  # undoes the changed frequencies when beta = 1
    return i, w / w.max()
# [end]


# [region: her]
def relabel(episode, goal):
    """Hindsight relabelling. episode: [(s, a, s2), ...]. Returns rows (s, a, r, s2, goal, end)."""
    out = []
    for s, a, s2 in episode:
        end = s2 == goal
        out.append((s, a, float(end), s2, goal, end))  # both recomputed for this goal
        if end:
            break
    return out


def store_episode(buffer, episode, goal):
    buffer += relabel(episode, goal)                         # what the agent was asked to do
    buffer += relabel(episode, episode[-1][2])  # what it did: the goal becomes the last state reached
# [end]


# [region: her_bug]
def store_episode_as_written(buffer, episode, goal):
    original = relabel(episode, goal)
    buffer += original
    final = episode[-1][2]
    buffer += [(s, a, r, s2, final, end)
               for s, a, r, s2, _, end in original]
# [end]


def replay_book_figure(gamma=0.9):
    """Figure 2.5: Q-learning with step size 1 on the three-cell column, along the figure's five walks (rows corrected)."""
    U, D = 0, 1
    walks = [[(1, D), (2, U), (1, D), (2, D), (3, D)], [(1, D), (2, D), (3, D)], [(1, D), (2, D), (3, U), (2, D), (3, D)],
             [(1, D), (2, U), (1, D), (2, U), (1, D), (2, D), (3, D)], [(1, U)]]
    Q, log, ends = np.zeros((5, 2)), [], []
    for e, walk in enumerate(walks):
        for s, a in walk:
            s2 = s + (1 if a == D else -1)
            r = float(s2 == 4)
            Q[s, a] = r + gamma * (0 < s2 < 4) * Q[s2].max()
            log.append((e + 1, s, a, r, s2, Q[s, a]))
        ends.append(Q[1:4].copy())
    return log, ends


def main():
    env = ledge()
    q_star, q_soft = dp(env, 1.0), dp(env, 1.0, eps=0.1)
    live = env['live']
    for method, exact, other in (('q', q_star, q_soft), ('sarsa', q_soft, q_star)):
        rng, Q, tail = np.random.default_rng(1), None, 0
        for k in range(200):                                 # average the table over the second half of the run
            Q = td_control(env, method, 100, 1.0, 0.1, 0.1, rng, Q)
            tail = tail + (Q / 100 if k >= 100 else 0)
        near, far = (np.sqrt(((tail - q)[live] ** 2).mean()) for q in (exact, other))
        assert far > 5 * near, (method, near, far)
        print(f'{method:5s} on the ledge, 20,000 episodes: root mean squared gap {near:.3f} to its own exact table, {far:.3f} to the other')

    log, ends = replay_book_figure()
    assert np.allclose(ends[-1], [[0, 0.81], [0.729, 0.9], [0.81, 1]])
    print('Figure 2.5 replayed:', [e.round(3).tolist() for e in ends])

    walk = [(0, 1, 0.0, 1, 1, False), (1, 1, 0.0, 2, 1, False), (2, 1, 1.0, 3, 0, True)]
    Q = sarsa_lambda_episode(walk, np.zeros((4, 2)), 0.9, 0.8, 0.5)
    assert np.allclose(Q[:3, 1], 0.5 * np.array([0.72 ** 2, 0.72, 1]))
    print('SARSA(0.8) after one success:', Q[:3, 1].round(4))

    grid = maze()
    exact = dp(grid, 0.95)
    err = np.sqrt(((dqn(grid, 6000) - exact)[grid['live']] ** 2).mean())
    assert err < 0.05
    print(f'DQN on the maze, 6,000 steps, seed 0: root mean squared error {err:.4f} against dynamic programming')

    q_bar, q = torch.tensor([[[1.0, 3.0, 2.0]], [[1.5, 2.6, 0.8]]]), torch.tensor([[[1.2, 2.0, 2.4]], [[1.9, 1.7, 0.5]]])
    r, end = torch.tensor([1.0]), torch.tensor([0.0])
    y = {k: target(k, r, end, 0.9, q_bar, q).item() for k in ('dqn', 'double', 'clipped', 'redq')}
    assert np.allclose(list(y.values()), [3.7, 2.8, 2.35, 3.34])
    print('targets for one transition:', {k: round(v, 3) for k, v in y.items()})

    head = DuelingHead(8, 4)
    h = torch.randn(5, 8)
    assert torch.allclose(head(h).mean(-1, keepdim=True), head.v(h), atol=1e-5)
    print('dueling head: the mean of Q over actions equals the V output')
    print('all assertions passed')


if __name__ == '__main__':
    main()
