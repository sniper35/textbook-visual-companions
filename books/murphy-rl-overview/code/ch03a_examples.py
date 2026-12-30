"""Murphy, Reinforcement Learning: An Overview, Sections 3.1 and 3.2: the listings of the companion page, runnable.

    .venv/bin/python books/murphy-rl-overview/code/ch03a_examples.py

The three-state MDP and the one-dimensional controller are ours. Time starts at t = 0 and the reward of step t is r_t.
"""
import numpy as np
import torch
import torch.nn.functional as nnf

# [region: mdp]
GAMMA, END = 0.8, 3
# STEP[s][a] lists what can happen: (probability, reward, next state). Episodes start in state 0.
STEP = {0: {0: [(0.7, 3.0, 1), (0.3, 3.0, 2)], 1: [(0.3, 2.0, 1), (0.7, 2.0, 2)]},
        1: {0: [(1.0, 4.0, END)], 1: [(1.0, 0.0, 2)]},
        2: {0: [(1.0, 2.0, END)], 1: [(0.5, 6.0, END), (0.5, 0.0, END)]}}


def policy(theta):
    """pi[s, a] of a softmax. theta[s] is the log-odds of action 1 over action 0 in state s."""
    p1 = 1 / (1 + np.exp(-theta))
    return np.stack([1 - p1, p1], axis=1)


def score(theta, s, a):
    """Gradient of log pi(a | s) with respect to theta. Only the entry of state s is not 0."""
    g = np.zeros(3)
    g[s] = a - policy(theta)[s, 1]
    return g


def trajectories(theta, s=0):
    """Every trajectory from s to the end: (probability, [(s, a, r), ...])."""
    if s == END:
        return [(1.0, [])]
    pi = policy(theta)
    return [(pi[s, a] * p * q, [(s, a, r)] + rest)
            for a in (0, 1) for p, r, s2 in STEP[s][a] for q, rest in trajectories(theta, s2)]
# [end]


# [region: theorem]
def values(theta):
    """V[s] and Q[s, a] by dynamic programming from the end; V[END] = 0."""
    pi, V, Q = policy(theta), np.zeros(4), np.zeros((3, 2))
    for s in (2, 1, 0):
        for a in (0, 1):
            Q[s, a] = sum(p * (r + GAMMA * V[s2]) for p, r, s2 in STEP[s][a])
        V[s] = pi[s] @ Q[s]
    return V, Q


def visitation(theta):
    """rho[s], equation (3.20): the discounted number of visits, pushed forward from the start."""
    pi, rho = policy(theta), np.array([1.0, 0.0, 0.0, 0.0])
    for s in (0, 1, 2):
        for a in (0, 1):
            for p, _, s2 in STEP[s][a]:
                rho[s2] += GAMMA * rho[s] * pi[s, a] * p
    return rho[:3]


def policy_gradient(theta):
    """The policy gradient theorem (3.24): the sum over s and a of rho(s) pi(a|s) Q(s, a) score."""
    pi, rho, (_, Q) = policy(theta), visitation(theta), values(theta)
    return sum(rho[s] * pi[s, a] * Q[s, a] * score(theta, s, a) for s in range(3) for a in (0, 1))
# [end]


# [region: estimators]
def estimate(theta, episode, kind, w=None):
    """One episode's estimate of the gradient. w[s] is the critic, with w[END] = 0."""
    states, actions, rewards = zip(*episode)
    T, g = len(episode), np.zeros(3)
    after = list(states[1:]) + [END]
    for t in range(T):
        go = sum(GAMMA ** (k - t) * rewards[k] for k in range(t, T))  # reward-to-go G_t
        if kind == 'total':                                          # (3.6), the whole return
            psi = sum(GAMMA ** k * rewards[k] for k in range(T))
        elif kind == 'to go':                                        # (3.16)
            psi = GAMMA ** t * go
        elif kind == 'baseline':                                     # (3.30)
            psi = GAMMA ** t * (go - w[states[t]])
        elif kind == 'td':                                           # (3.33)
            psi = GAMMA ** t * (rewards[t] + GAMMA * w[after[t]] - w[states[t]])
        g += psi * score(theta, states[t], actions[t])
    return g
# [end]


# [region: reinforce]
def act_and_step(theta, s, rng):
    a = int(rng.random() < policy(theta)[s, 1])
    u, options = rng.random(), STEP[s][a]
    _, r, s2 = options[0] if u < options[0][0] else options[-1]
    return a, r, s2


def reinforce(episodes, lr, lr_w, rng):
    """Algorithm 4, with the sign of its line 7 corrected. With lr_w = 0 it is Algorithm 3."""
    theta, w = np.zeros(3), np.zeros(4)
    for _ in range(episodes):
        s, episode = 0, []
        while s != END:                                   # play one episode with a fixed policy
            a, r, s2 = act_and_step(theta, s, rng)
            episode.append((s, a, r))
            s = s2
        G, returns = 0.0, []
        for _, _, r in reversed(episode):                 # reward-to-go in one backward pass
            G = r + GAMMA * G
            returns.append(G)
        for t, ((s, a, _), G) in enumerate(zip(episode, returns[::-1])):
            delta = G - w[s]
            w[s] += lr_w * delta                          # the survey prints a minus here
            theta += lr * GAMMA ** t * delta * score(theta, s, a)
    return theta, w
# [end]


# [region: a2c]
def a2c(episodes, lr, lr_w, rng):
    """Algorithm 5. Nothing waits for the end of the episode: every transition updates both."""
    theta, w = np.zeros(3), np.zeros(4)                   # w[END] is never updated, so it stays 0
    for _ in range(episodes):
        s, t = 0, 0
        while s != END:
            a, r, s2 = act_and_step(theta, s, rng)
            delta = r + GAMMA * w[s2] - w[s]              # critic's surprise
            w[s] += lr_w * delta                          # critic
            theta += lr * GAMMA ** t * delta * score(theta, s, a)   # actor
            s, t = s2, t + 1
    return theta, w
# [end]


# [region: gae]
def gae(rewards, v, gamma, lam):
    """Algorithm 6. rewards has T entries and v has T + 1: v[T] is the value after the last reward,
    0 if the episode ended there, the critic's estimate if it was only cut."""
    T, adv, last = len(rewards), np.zeros(len(rewards)), 0.0
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * v[t + 1] - v[t]
        last = delta + gamma * lam * last                 # A_t = delta_t + gamma lam A_{t+1}
        adv[t] = last
    return adv, adv + v[:-1]                              # advantages, and targets for the critic
# [end]


# [region: loss]
def actor_critic_loss(net, states, actions, adv, targets, c_td=0.5, c_pg=1.0, c_ent=0.01):
    """Line 6 of Algorithm 7 for one batch of steps. net(states) returns (logits, value).
    adv and targets are plain data: no gradient flows through them, the stop-gradient sg."""
    logits, value = net(states)                           # [T, actions], [T]
    logp = nnf.log_softmax(logits, dim=-1)
    td = (value - targets.detach()).pow(2).mean()
    pg = (adv.detach() * logp.gather(1, actions[:, None])[:, 0]).mean()
    entropy = -(logp.exp() * logp).sum(-1).mean()
    return c_td * td - c_pg * pg - c_ent * entropy     # minimise: error down, reward and entropy up
# [end]


class TableNet(torch.nn.Module):
    """A shared table in place of a shared network: two logits and one value per state."""
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(3, 2, dtype=torch.float64))
        self.value = torch.nn.Parameter(torch.zeros(3, dtype=torch.float64))

    def forward(self, s):
        return self.logits[s], self.value[s]


# [region: loop]
def actor_critic_gae(net, opt, iterations, episodes, gamma, lam, rng, **weights):
    """Algorithm 7: play a batch, compute advantages, take one step on the loss."""
    for _ in range(iterations):
        S, A, ADV, Y = [], [], [], []
        with torch.no_grad():                             # playing needs no gradients
            logits, v = net(torch.arange(3))
        theta, v = (logits[:, 1] - logits[:, 0]).numpy(), np.append(v.numpy(), 0.0)  # 0: the end
        for _ in range(episodes):
            s, path = 0, []
            while s != END:
                a, r, s2 = act_and_step(theta, s, rng)
                path.append((s, a, r))
                s = s2
            states, actions, rewards = zip(*path)
            adv, y = gae(rewards, v[list(states) + [END]], gamma, lam)
            S += states; A += actions; ADV += adv.tolist(); Y += y.tolist()
        ADV, Y = torch.tensor(np.array([ADV, Y]))
        loss = actor_critic_loss(net, torch.tensor(S), torch.tensor(A), ADV, Y, **weights)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return theta
# [end]


# [region: bug]
def critic_step(net, s, a, r, v_next, done, gamma=0.8, c_td=0.5):
    """One batch of transitions, written from memory in a hurry."""
    logits, value = net(s)
    logp = nnf.log_softmax(logits, dim=-1).gather(1, a[:, None])[:, 0]
    y = (r + gamma * (1 - done) * v_next).detach()
    adv = y - value
    return c_td * adv.pow(2).mean() - (adv * logp).mean()
# [end]


# [region: natural]
def fisher(theta):
    """F = sum over s of rho(s) E_pi[score score^T], over the states the policy visits."""
    pi, rho = policy(theta), visitation(theta)
    return sum(rho[s] * pi[s, a] * np.outer(score(theta, s, a), score(theta, s, a))
               for s in range(3) for a in (0, 1))


def step_of_size(direction, F, eps):
    """Scale a direction so that d^T F d = eps. For d = F^-1 g this is the step size (3.63)."""
    return direction * np.sqrt(eps / (direction @ F @ direction))


def natural_step(theta, eps):
    F = fisher(theta)
    return step_of_size(np.linalg.solve(F, policy_gradient(theta)), F, eps)
# [end]


# [region: td3]
def td3_target(r, s2, actor_bar, critics_bar, gamma, noise, clip, limit):
    """Lines 17 and 18 of Algorithm 8. actor_bar and critics_bar are the slow target copies."""
    with torch.no_grad():
        a2 = actor_bar(s2)
        a2 = a2 + (noise * torch.randn_like(a2)).clamp(-clip, clip)       # target policy smoothing
        a2 = a2.clamp(-limit, limit)
        return r + gamma * torch.min(critics_bar[0](s2, a2), critics_bar[1](s2, a2))  # clipped


def actor_loss(s, actor, critic):
    """Line 26 without the printed square: maximise Q(s, mu(s)), so minimise its negative."""
    return -critic(s, actor(s)).mean()


def ema(target, source, rho):
    """Lines 22 and 28: move the target copy a little toward the trained parameters."""
    with torch.no_grad():
        for p, q in zip(target, source):
            p.mul_(rho).add_((1 - rho) * q)
# [end]


# [region: dpg]
def cost_to_go(k, gamma=0.9):
    """World s' = s + a, reward -(s^2 + a^2), controller a = -k s. Then V(s) = -P s^2."""
    return (1 + k ** 2) / (1 - gamma * (1 - k) ** 2)


def dpg(k, starts, gamma=0.9, steps=400):
    """Equation (3.71): the sum over visited states of grad_k mu(s) grad_a Q(s, a) at a = mu(s)."""
    P, s, g = cost_to_go(k, gamma), np.array(starts, float), 0.0
    for t in range(steps):
        a = -k * s
        dq_da = -2 * a - 2 * gamma * P * (s + a)        # Q(s, a) = -(s^2 + a^2) - gamma P (s + a)^2
        dmu_dk = -s
        g += gamma ** t * np.mean(dmu_dk * dq_da)
        s = s + a
    return g
# [end]


def main():
    theta = np.zeros(3)
    V, Q = values(theta)
    tr = trajectories(theta)
    assert len(tr) == 14 and np.isclose(sum(p for p, _ in tr), 1)
    assert np.allclose(V[:3], [4.70, 3.0, 2.5]) and np.allclose(Q, [[5.28, 4.12], [4, 2], [2, 3]])                 # by hand on the page
    print('V =', V[:3].round(4).tolist(), ' Q =', Q.round(4).tolist(), ' rho =', visitation(theta).round(4).tolist())
    g = policy_gradient(theta)
    assert np.allclose(g, [-0.29, -0.20, 0.14], atol=1e-12)
    print('policy gradient =', g.round(4).tolist())
    for kind in ('total', 'to go', 'baseline', 'td'):
        X = np.array([estimate(theta, e, kind, V) for _, e in tr])
        P = np.array([p for p, _ in tr])
        mean = P @ X
        assert np.allclose(mean, g, atol=1e-12)
        print(f'  {kind:9s} mean {mean.round(4).tolist()}  total variance {float((P @ (X - mean) ** 2).sum()):.3f}')
    rng = np.random.default_rng(0)
    for name, run in (('REINFORCE', lambda: reinforce(2000, 0.1, 0.0, rng)), ('with baseline', lambda: reinforce(2000, 0.3, 0.1, rng)), ('A2C', lambda: a2c(2000, 0.3, 0.1, rng))):
        th, w = run()
        J = values(th)[0][0]
        print(f'  {name:14s} one run of 2,000 episodes: J = {J:.3f} of 5.96, w = {w[:3].round(2).tolist()}')
        assert J > 5.5
    adv, y = gae([3.0, 0.0, 6.0], np.array([4.7, 3.0, 2.5, 0.0]), 0.8, 1.0)
    assert np.allclose(adv, [6.84 - 4.7, 4.8 - 3.0, 6 - 2.5]) and np.allclose(y, [6.84, 4.8, 6])                    # lambda = 1 is reward-to-go minus V
    print('GAE with lambda = 1:', adv.round(4).tolist())
    net = TableNet()
    s, a = torch.tensor([0, 1, 2]), torch.tensor([0, 1, 1])
    actor_critic_loss(net, s, a, torch.tensor(adv), torch.tensor(y), c_ent=0.0).backward()
    want = -np.array([[0.5, -0.5], [-0.5, 0.5], [-0.5, 0.5]]) * adv[:, None] / 3
    assert np.allclose(net.logits.grad.numpy(), want)                                                                # -A_t (onehot - pi) / T
    print('gradient of the loss with respect to the logits =', net.logits.grad.numpy().round(4).tolist())
    net = TableNet()
    th = actor_critic_gae(net, torch.optim.SGD(net.parameters(), lr=1.0), 200, 16, 0.8, 0.9, rng)
    print(f'Algorithm 7, one run of 200 batches of 16 episodes: J = {values(th)[0][0]:.3f}, critic {net.value.detach().numpy().round(2).tolist()}')
    assert values(th)[0][0] > 5.8
    F = fisher(theta)
    assert np.allclose(np.linalg.solve(F, g), Q[:, 1] - Q[:, 0])
    d = natural_step(theta, 0.01)
    assert np.isclose(d @ F @ d, 0.01)
    print('natural gradient =', np.linalg.solve(F, g).round(4).tolist(), '= Q(s, 1) - Q(s, 0)')
    h = 1e-5
    starts = np.array([-1.0, 0.5, 2.0])
    fd = -(cost_to_go(0.2 + h) - cost_to_go(0.2 - h)) / (2 * h) * np.mean(starts ** 2)
    assert np.isclose(dpg(0.2, starts), fd, rtol=1e-6)
    print(f'deterministic policy gradient at k = 0.2: {dpg(0.2, starts):.5f}, finite difference {fd:.5f}')
    print('all examples pass')


if __name__ == '__main__':
    main()
