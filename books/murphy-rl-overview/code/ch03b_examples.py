"""Murphy, Reinforcement Learning: An Overview, Sections 3.3 to 3.5: the listings of the companion page, runnable.

    .venv/bin/python books/murphy-rl-overview/code/ch03b_examples.py

The three-state loop and the shop are ours. Time starts at t = 0 and the reward of step t is r_t.
"""
import numpy as np
import torch

# [region: world]
GAMMA = 0.9
GO, STAY = 0, 1
P = np.zeros((3, 2, 3))                        # P[s, a, s2] = p(s2 | s, a); every move is certain
P[0, GO, 1] = P[0, STAY, 0] = 1                # s1: go leads to s2, stay wastes a step
P[1, GO, 2] = P[1, STAY, 1] = 1                # s2: go leaves for s3, stay remains
P[2, :, 0] = 1                                 # s3: no choice, back to s1
R = np.zeros((3, 2))
R[1, STAY] = 1.0                               # the only reward: staying in s2


def policy(x1, x2):
    """pi[s, a] from the two probabilities of stay, in s1 and in s2."""
    return np.array([[1 - x1, x1], [1 - x2, x2], [1.0, 0.0]])


def evaluate(pi, gamma=GAMMA):
    """Exact V, advantage and normalised discounted visitation p(s) of (3.22), from s1 = state 0."""
    T, r = np.einsum('sa,sat->st', pi, P), (pi * R).sum(1)
    V = np.linalg.solve(np.eye(3) - gamma * T, r)
    adv = R + gamma * P @ V - V[:, None]
    p = (1 - gamma) * np.linalg.solve(np.eye(3) - gamma * T.T, np.eye(3)[0])
    return V, adv, p
# [end]


# [region: bound]
def lower_bound(pi, pi_k, gamma=GAMMA):
    """Equation (3.85), every expectation computed exactly: (true gain, surrogate, penalty)."""
    V_k, adv, p = evaluate(pi_k, gamma)
    gain = evaluate(pi, gamma)[0][0] - V_k[0]
    mean_adv = (pi * adv).sum(1)                              # E_{a ~ pi}[Adv(s, a)] for each s
    surrogate = p @ mean_adv / (1 - gamma)                    # L / (1 - gamma)
    tv = 0.5 * np.abs(pi - pi_k).sum(1)
    penalty = 2 * gamma * np.abs(mean_adv).max() / (1 - gamma) ** 2 * (p @ tv)
    return gain, surrogate, penalty                           # gain >= surrogate - penalty
# [end]


# [region: trpo]
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def trpo_step(theta, delta, shrink=0.8, tries=20):
    """One TRPO update. theta holds the log-odds of stay in s1 and in s2; expectations are exact."""
    x = sigmoid(theta)
    _, adv, p = evaluate(policy(*x))
    g = p[:2] * x * (1 - x) * (adv[:2, STAY] - adv[:2, GO])  # gradient of L
    F = np.diag(p[:2] * x * (1 - x))                 # mean of score score^T, not g g^T
    v = np.linalg.solve(F, g)                        # conjugate gradients in a large problem
    eta = np.sqrt(2 * delta / (v @ F @ v))           # lands on the boundary of the quadratic model
    for j in range(tries):                           # backtracking on the true KL and the true L
        y = sigmoid(theta + eta * shrink ** j * v)
        kl = p[:2] @ (x * np.log(x / y) + (1 - x) * np.log((1 - x) / (1 - y)))
        L = p @ (policy(*y) * adv).sum(1)
        if kl <= delta and L > 0:
            return theta + eta * shrink ** j * v, kl, j
    return theta, 0.0, tries
# [end]


# [region: ppo_loss]
def ppo_loss(logp, logp_old, adv, value, target, entropy, eps=0.2, c_td=0.5, c_pg=1.0, c_ent=0.0):
    """Line 10 of Algorithm 9 without the value clip. All arguments have shape [T]."""
    ratio = (logp - logp_old).exp()                      # rho_t; logp_old carries no gradient
    clipped = ratio.clamp(1 - eps, 1 + eps)
    policy_term = torch.min(ratio * adv, clipped * adv)  # multiply by adv first, then take the min
    return (c_td * (value - target) ** 2 - c_pg * policy_term - c_ent * entropy).mean()
# [end]


# [region: ppo]
def rollout(x, T, rng, s=0):
    """T steps, from s1 unless told otherwise. After each step the walk returns to s1 with
    probability 1 - gamma, so that states follow the visitation of (3.22). cut[t]: a restart."""
    out = []
    for _ in range(T):
        a = int(rng.random() < x[s]) if s < 2 else GO
        s2, cut = int(P[s, a].argmax()), rng.random() > GAMMA
        out.append((s, a, R[s, a], s2, cut))
        s = 0 if cut else s2
    return [np.array(c) for c in zip(*out)]


def gae(r, v, v_next, cut, lam):
    adv, last = np.zeros(len(r)), 0.0
    for t in reversed(range(len(r))):         # a restart stops the sum, not the bootstrap
        last = r[t] + GAMMA * v_next[t] - v[t] + GAMMA * lam * last * (not cut[t])
        adv[t] = last
    return adv, adv + v


def ppo(iterations, T, M, lr, rng, eps=0.2, lam=0.95, shared=False):
    """Algorithm 9 with a table for the critic. shared=True uses one log-odds for s1 and s2."""
    theta = torch.zeros(1 if shared else 2, dtype=torch.float64, requires_grad=True)
    w = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.SGD([theta, w], lr=lr)

    def log_prob(s, a):                       # s3 has one action, so its log-probability is 0
        z = torch.cat([theta.expand(2), torch.zeros(1, dtype=torch.float64)])[s]
        sign = torch.where(a == STAY, 1.0, -1.0)
        return torch.where(s < 2, torch.nn.functional.logsigmoid(sign * z), 0.0 * z)

    J = []
    for _ in range(iterations):
        x = torch.sigmoid(theta.detach()).expand(2).numpy()
        J.append(evaluate(policy(*x))[0][0])  # exact, for grading only
        s, a, r, s2, cut = rollout(x, T, rng)
        v = w.detach().numpy()
        adv, target = gae(r, v[s], v[s2], cut, lam)
        s, a, adv, target = map(torch.as_tensor, (s, a, adv, target))
        logp_old = log_prob(s, a).detach()
        for _ in range(M):                    # M passes over the same batch
            loss = ppo_loss(log_prob(s, a), logp_old, adv, w[s], target, torch.zeros(T), eps)
            opt.zero_grad()
            loss.backward()
            opt.step()
    x = torch.sigmoid(theta.detach()).expand(2).numpy()
    return J + [evaluate(policy(*x))[0][0]], x
# [end]


# [region: clip_bug]
def policy_term_as_written(ratio, adv, eps=0.2):
    return torch.min(ratio, ratio.clamp(1 - eps, 1 + eps)) * adv
# [end]


# [region: vmpo]
def e_step(adv, prob, delta):
    """(3.99) to (3.102): weights w that maximise E[w Adv] with KL(psi || psi_k) <= delta."""
    lo, hi = 1e-3, 1e3  # KL falls as lam grows, so bisect on log(lam)
    for _ in range(200):
        lam = np.sqrt(lo * hi)
        w = np.exp((adv - adv.max()) / lam)
        w /= prob @ w
        kl = prob @ (w * np.log(np.maximum(w, 1e-300)))
        lo, hi = (lam, hi) if kl > delta else (lo, lam)
    return w, lam
# [end]


# [region: ope]
def off_policy_estimates(r, ratio, gamma=GAMMA):
    """r and ratio have shape [n, T]: rewards and pi(a|s) / pi_b(a|s) along n trajectories."""
    disc = gamma ** np.arange(r.shape[1])
    weight = np.cumprod(ratio, axis=1)     # product of the ratios up to and including t
    ordinary = weight[:, -1] * (r @ disc)  # (3.105): one weight for the whole return
    per_decision = (weight * r) @ disc     # (3.108): r_t gets the ratios up to t
    return ordinary, per_decision          # one number per trajectory; average them
# [end]


# [region: vtrace]
def vtrace(r, v, v_next, ratio, cut, rho_bar=1.0, c_bar=1.0, gamma=GAMMA):
    """Targets (3.112) for one stretch of data, computed backwards with (3.113). cut[t]: the walk
    was interrupted after step t. All inputs have shape [T]; v_next[t] is V of the next state."""
    rho, c = np.minimum(rho_bar, ratio), np.minimum(c_bar, ratio)
    out, carry = np.zeros(len(r)), 0.0  # carry = target - V at the next step
    for t in reversed(range(len(r))):
        delta = r[t] + gamma * v_next[t] - v[t]
        carry = rho[t] * delta + gamma * c[t] * carry * (not cut[t])
        out[t] = v[t] + carry
    return out
# [end]


def truncated_policy(pi, pi_b, rho_bar):
    """The policy whose value V-trace finds: min(rho_bar pi_b, pi), normalised."""
    m = np.minimum(rho_bar * pi_b, pi)
    return m / m.sum(1, keepdims=True)


# [region: offpolicy]
def off_policy_ac(x_b, episodes, rng, correct_critic, T=50, lam=0.0, lr=0.02, lr_w=0.05,
                  rho_bar=2.0, polyak=0.1):
    """Algorithm 10 with a fixed behaviour policy and one shared log-odds. The printed critic
    (line 19) has no importance weight; correct_critic=True multiplies its TD error by rho_t."""
    z, w, w_bar, buffer, here = 0.0, np.zeros(3), np.zeros(3), [], 0
    for _ in range(episodes):
        buffer.append(rollout([x_b, x_b], T, rng, here))        # the next stretch of one long walk
        here = 0 if buffer[-1][4][-1] else buffer[-1][3][-1]
        s, a, r, s2, _ = buffer[rng.integers(len(buffer))]      # replay a stored stretch
        x = sigmoid(z)
        ratio = np.where(s == 2, 1.0, np.where(a == STAY, x / x_b, (1 - x) / (1 - x_b)))
        rho = np.minimum(rho_bar, ratio)
        delta = r + GAMMA * w_bar[s2] - w[s]                    # line 16
        adv, last = np.zeros(T), 0.0
        for t in reversed(range(T)):                            # line 17
            last = delta[t] + GAMMA * lam * last
            adv[t] = last
        np.add.at(w, s, lr_w * (rho if correct_critic else 1.0) * delta)  # lines 19 and 20
        z += lr * np.sum(np.where(s == 2, 0.0, rho * (a - x) * adv))  # lines 21 to 23
        w_bar += polyak * (w - w_bar)                           # line 25
    return sigmoid(z), w
# [end]


# [region: shop]
DEMAND = np.array([0.1, 0.2, 0.3, 0.2, 0.1, 0.1])    # p(0 .. 5 customers per day)
CAP, PRICE, UNIT, ORDER, HOLD = 14, 4.0, 2.0, 5.0, 0.3


def order_up_to(stock, low, high):
    """The policy is a program: if stock <= low, order up to high. It has no useful derivative."""
    return high - stock if stock <= low and high > stock else 0


def shop_return(low, high, days, rng):
    stock, total = 0, 0.0
    for d in rng.choice(6, size=days, p=DEMAND):
        q = order_up_to(stock, low, high)
        sold = min(d, stock + q)
        total += PRICE * sold - UNIT * q - ORDER * (q > 0) - HOLD * (stock + q - sold)
        stock += q - sold
    return total / days


def cross_entropy(rng, rounds=8, pop=20, elite=5, days=200):
    """Sample policies, keep the best few, refit the sampler. Only returns are used."""
    mean, std = np.array([7.0, 7.0]), np.array([4.0, 4.0])
    for _ in range(rounds):
        z = rng.normal(mean, std, size=(pop, 2))
        trial = np.clip(np.rint(z), 0, CAP).astype(int)  # to whole numbers of goods
        score = [shop_return(lo, hi, days, rng) for lo, hi in trial]
        best = z[np.argsort(score)[-elite:]]
        mean, std = best.mean(0), best.std(0) + 0.3  # the 0.3 keeps the search from freezing early
    return np.clip(np.rint(mean), 0, CAP).astype(int)
# [end]


def shop_exact(low, high):
    """Long-run profit per day of an order-up-to policy, from the stationary distribution of the stock."""
    T, r = np.zeros((CAP + 1, CAP + 1)), np.zeros(CAP + 1)
    for s in range(CAP + 1):
        q = order_up_to(s, low, high)
        for d, pr in enumerate(DEMAND):
            sold = min(d, s + q)
            T[s, s + q - sold] += pr
            r[s] += pr * (PRICE * sold - UNIT * q - ORDER * (q > 0) - HOLD * (s + q - sold))
    mu = np.zeros(CAP + 1)
    mu[0] = 1.0
    A = 0.5 * (T + np.eye(CAP + 1))                          # the half step removes any periodicity
    mu = mu @ np.linalg.matrix_power(A, 2 ** 14)
    return mu @ r


def main():
    V, adv, p = evaluate(policy(0.5, 0.5))
    print('coin policy: V =', V.round(4).tolist(), ' Adv(go, stay) =', adv[:2].round(4).tolist(), ' p =', p.round(4).tolist())
    assert np.isclose(V[0], 900 / 481)
    gain, sur, pen = lower_bound(policy(0.6, 0.6), policy(0.5, 0.5))
    print(f'to 0.6: gain {gain:.4f}, surrogate {sur:.4f}, penalty {pen:.4f}, bound {sur - pen:.4f}')
    assert gain >= sur - pen
    theta, n = np.log(np.array([0.2, 0.2]) / 0.8), 0
    while evaluate(policy(*sigmoid(theta)))[0][0] < 0.99 * 9 and n < 500:
        theta, kl, j = trpo_step(theta, 0.05)
        assert kl <= 0.05
        n += 1
    print(f'TRPO, delta = 0.05, from 0.2: within 1 % of J* = 9 after {n} updates, x = {sigmoid(theta).round(4).tolist()}')
    assert n < 500

    lr = torch.log(torch.tensor([1.5, 0.5, 1.5, 0.5], dtype=torch.float64)).requires_grad_()
    A = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)
    z = torch.zeros(4, dtype=torch.float64)
    ppo_loss(lr, z, A, z, z, z).backward()
    print('gradient of 4 x loss for (ratio, Adv) = (1.5, +), (0.5, +), (1.5, -), (0.5, -):', (4 * lr.grad).tolist())
    assert torch.allclose(4 * lr.grad, torch.tensor([0, -0.5, 1.5, 0], dtype=torch.float64))
    J, x = ppo(150, 256, 10, 1.0, np.random.default_rng(0), shared=True)
    print(f'PPO, one shared number, seed 0: J from {J[0]:.3f} to {J[-1]:.3f} (best shared policy 2.9594), x = {x.round(3).tolist()}')
    assert J[-1] > 2.8
    J, x = ppo(150, 256, 10, 1.0, np.random.default_rng(0))
    print(f'PPO, two numbers, seed 0: J from {J[0]:.3f} to {J[-1]:.3f} (best policy 9), x = {x.round(3).tolist()}')
    assert J[-1] > 8

    w, lam = e_step(adv[:2].ravel(), np.outer(p[:2], [0.5, 0.5]).ravel() / p[:2].sum(), 0.1)
    print('E step, delta = 0.1: weights', w.round(4).tolist(), f'lambda = {lam:.4f}')
    rng = np.random.default_rng(0)
    # by hand: two steps, ratios 1.8 and 0.2, rewards 1 and 1
    o, d = off_policy_estimates(np.array([[1.0, 1.0]]), np.array([[1.8, 0.2]]))
    assert np.isclose(o[0], 0.36 * 1.9) and np.isclose(d[0], 1.8 + 0.36 * 0.9)
    print(f'by hand: ordinary {o[0]:.4f}, per decision {d[0]:.4f}')
    r, v, vn = np.array([0.0, 1.0, 1.0]), np.array([1.0, 2.0, 2.0]), np.array([2.0, 2.0, 2.0])
    ratio = np.array([1.8, 1.8, 0.2])
    got = vtrace(r, v, vn, ratio, np.zeros(3, bool))
    direct = [v[i] + sum(0.9 ** (t - i) * np.prod(np.minimum(1, ratio[i:t])) * min(1, ratio[t]) * (r[t] + 0.9 * vn[t] - v[t]) for t in range(i, 3)) for i in range(3)]
    assert np.allclose(got, direct)
    print('V-trace targets', got.round(4).tolist())
    one = off_policy_ac(0.5, 3000, rng, False)
    two = off_policy_ac(0.5, 3000, rng, True)
    print(f'Algorithm 10, coin data, seed 0: printed critic x = {one[0]:.3f}, V(s1) = {one[1][0]:.3f}; weighted critic x = {two[0]:.3f}, V(s1) = {two[1][0]:.3f}')
    grid = {(lo, hi): shop_exact(lo, hi) for lo in range(CAP + 1) for hi in range(CAP + 1)}
    best = max(grid, key=grid.get)
    lo, hi = cross_entropy(rng)
    print(f'shop: best program {best} earns {grid[best]:.4f} a day; cross-entropy method found ({lo}, {hi}), {grid[lo, hi]:.4f}')
    print('all examples pass')


if __name__ == '__main__':
    main()
