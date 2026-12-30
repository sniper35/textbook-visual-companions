"""Murphy, Reinforcement Learning: An Overview, Chapter 1: the listings of the companion page, runnable.

    .venv/bin/python books/murphy-rl-overview/code/ch01_examples.py

Everything is tabular numpy. The small worlds (corridor, chain) are ours; the three-state MDP is Figure 1.3 of the survey.
"""
import numpy as np


# [region: mdp]
# Figure 1.3: P[s, a, s2] = p(s2 | s, a) and R[s, a, s2] = expected reward of that transition.
P = np.zeros((3, 2, 3))
R = np.zeros((3, 2, 3))
P[0, 0] = [0.5, 0.0, 0.5]
P[0, 1] = [0.0, 0.0, 1.0]
P[1, 0] = [0.7, 0.1, 0.2]
P[1, 1] = [0.0, 0.95, 0.05]
P[2, 0] = [0.4, 0.0, 0.6]
P[2, 1] = [0.3, 0.3, 0.4]
R[1, 0, 0] = 5.0
R[2, 1, 0] = -1.0


def rollout(policy, start, steps, rng):
    """Let an agent and the MDP take turns. Returns the transitions (s, a, r, s2)."""
    s, out = start, []
    for _ in range(steps):
        a = rng.choice(2, p=policy[s])        # agent: a ~ pi(. | s)
        s2 = rng.choice(3, p=P[s, a])         # environment: s2 ~ p(. | s, a)
        out.append((s, a, R[s, a, s2], s2))
        s = s2
    return out


def returns(rewards, gamma):
    """G_t for every t, computed backwards with G_t = r_t + gamma * G_{t+1}."""
    G, out = 0.0, []
    for r in reversed(rewards):
        G = r + gamma * G
        out.append(G)
    return out[::-1]
# [end]


# [region: solve]
def optimal_q(P, R, gamma, tol=1e-12):
    """Bellman's equation (1.34) used as an update, for a known model."""
    r_sa = (P * R).sum(axis=2)                # (1.20): average the reward over the next state
    Q = np.zeros(r_sa.shape)
    while True:
        new = r_sa + gamma * P @ Q.max(axis=1)
        if np.abs(new - Q).max() < tol:
            return new
        Q = new


def policy_value(P, R, policy, gamma):
    """V_pi exactly: solve the linear system V = r_pi + gamma * P_pi V."""
    P_pi = np.einsum('sa,sat->st', policy, P)
    r_pi = np.einsum('sa,sat,sat->s', policy, P, R)
    return np.linalg.solve(np.eye(len(P)) - gamma * P_pi, r_pi)
# [end]


# [region: belief]
def predict(belief, T_a):
    """P in (1.11): push the belief through the dynamics of the action taken. T_a[w, w2] = p(w2 | w, a)."""
    return belief @ T_a


def update(predicted, likelihood):
    """U in (1.11): weigh each world state by p(o | w), then normalise (Bayes' rule)."""
    joint = predicted * likelihood
    return joint / joint.sum()


CELLS = 6
DOOR = np.array([0, 1, 1, 0, 0, 1], bool)     # three cells look alike: perceptual aliasing
P_DOOR = np.where(DOOR, 0.9, 0.1)             # p(o = door | w); the sensor errs one time in ten
RIGHT = np.zeros((CELLS, CELLS))              # the action "right" succeeds with probability 0.8
for w in range(CELLS):
    RIGHT[w, min(w + 1, CELLS - 1)] += 0.8
    RIGHT[w, w] += 0.2
# [end]


# [region: explore]
def epsilon_greedy(estimates, eps):
    """With probability 1 - eps the best estimate, otherwise any action, the best one included."""
    p = np.full(len(estimates), eps / len(estimates))
    p[np.argmax(estimates)] += 1 - eps
    return p


def boltzmann(estimates, tau):
    """Equation (1.38). Subtracting the maximum first keeps exp() from overflowing."""
    z = (np.asarray(estimates, float) - np.max(estimates)) / tau
    p = np.exp(z)
    return p / p.sum()
# [end]


# [region: iqm]
def iqm(x):
    """Interquartile mean: sort, drop the lowest and the highest quarter, average the rest."""
    x = np.sort(x)
    cut = len(x) // 4
    return x[cut:len(x) - cut].mean()


def iqm_standard_error(x):
    """Tukey and McLaughlin: winsorise (pull the dropped runs in to the nearest kept one), then rescale."""
    x = np.sort(x)
    n, cut = len(x), len(x) // 4
    w = np.clip(x, x[cut], x[n - cut - 1])
    return w.std(ddof=1) / ((1 - 2 * cut / n) * np.sqrt(n))


def bootstrap_interval(x, rng, draws=2000, level=0.95):
    """Resample the runs with replacement and take the middle `level` of the recomputed IQMs."""
    stats = [iqm(rng.choice(x, len(x))) for _ in range(draws)]
    return np.quantile(stats, [(1 - level) / 2, (1 + level) / 2])
# [end]


# [region: chain_as_written]
def learn_chain(gamma=0.9, lr=0.1, steps=20000):
    """TD learning on the episode s0 -> s1 -> end, with reward 1 on the last step.
    The environment restarts itself: after the end it returns the first state of the next episode."""
    V = np.zeros(2)
    s = 0
    for _ in range(steps):
        done = s == 1
        r = 1.0 if done else 0.0
        s2 = 0 if done else 1
        V[s] += lr * (r + gamma * V[s2] - V[s])
        s = s2
    return V
# [end]


# [region: chain_fixed]
def learn_chain_fixed(gamma=0.9, lr=0.1, steps=20000):
    V = np.zeros(2)
    s = 0
    for _ in range(steps):
        done = s == 1
        r = 1.0 if done else 0.0
        s2 = 0 if done else 1
        after = 0.0 if done else V[s2]      # nothing follows the end
        V[s] += lr * (r + gamma * after - V[s])
        s = s2
    return V
# [end]


def main():
    rng = np.random.default_rng(0)
    assert np.allclose(P.sum(axis=2), 1)
    assert returns([2, 0, 1, 4], 0.5) == [2.75, 1.5, 3.0, 4.0]                       # hand calculation on the page
    print('returns([2, 0, 1, 4], 0.5) =', returns([2, 0, 1, 4], 0.5))

    Q = optimal_q(P, R, 0.9)
    greedy = np.eye(2)[Q.argmax(axis=1)]
    V = policy_value(P, R, greedy, 0.9)
    assert np.allclose(V, Q.max(axis=1), atol=1e-9)                                  # two routes to V*
    print('optimal policy (state: action) =', Q.argmax(axis=1).tolist(), ' V* =', V.round(4).tolist())
    ret = [returns([r for _, _, r, _ in rollout(greedy, 0, 150, rng)], 0.9)[0] for _ in range(4000)]
    se = np.std(ret, ddof=1) / np.sqrt(len(ret))
    print(f'V*(s0) from 4,000 rollouts = {np.mean(ret):.4f} (standard error {se:.4f}), exact {V[0]:.4f}')
    assert abs(np.mean(ret) - V[0]) < 4 * se

    b = update(np.full(CELLS, 1 / CELLS), P_DOOR)
    print('belief after door              =', b.round(4).tolist())
    b = update(predict(b, RIGHT), P_DOOR)
    print('belief after right, door       =', b.round(4).tolist())
    b = update(predict(b, RIGHT), 1 - P_DOOR)
    print('belief after right, wall       =', b.round(4).tolist())
    assert b.argmax() == 3

    print('epsilon_greedy([4.9, 5.1], 0.1) =', epsilon_greedy([4.9, 5.1], 0.1).round(4).tolist())
    print('boltzmann([4.9, 5.1], 1)        =', boltzmann([4.9, 5.1], 1).round(4).tolist())
    assert np.allclose(epsilon_greedy([4.9, 5.1], 0.1), [0.05, 0.95])
    assert np.isclose(boltzmann([4.9, 5.1], 1)[0], 1 / (1 + np.exp(0.2)))

    x = np.array([1, 2, 3, 4, 5, 6, 7, 100.0])
    assert iqm(x) == 4.5
    print('iqm([1, ..., 7, 100]) =', iqm(x), ' mean =', x.mean())

    ok, bad = learn_chain_fixed(), learn_chain()
    print('auto-reset chain: masked V =', ok.round(4).tolist(), ' unmasked V =', bad.round(4).tolist())
    assert np.allclose(ok, [0.9, 1.0], atol=1e-6)
    assert np.allclose(bad, [0.9 / 0.19, 1 / 0.19], atol=1e-6)
    print('all examples pass')


if __name__ == '__main__':
    main()
