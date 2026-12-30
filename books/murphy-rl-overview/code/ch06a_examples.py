"""Implementation examples for Chapter 6, Sections 6.1 and 6.2, of the Murphy RL companion.

    .venv/bin/python books/murphy-rl-overview/code/ch06a_examples.py > books/murphy-rl-overview/data/ch06a-examples-2026-12-22.txt

A language model small enough to list: three tokens, at most three digits, fifteen responses. The self-test
compares every function with a sum over all responses or with a closed form.
"""
import itertools

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import brentq

# [region: toy]
TOKENS = ['1', '2', 'eos']
# 15 responses, '' is eos at once; 7 prefixes with a choice, because after 3 digits eos is forced
RESPONSES = [''.join(t) for n in range(4) for t in itertools.product('12', repeat=n)]
PREFIXES = [y for y in RESPONSES if len(y) < 3]
REF = np.tile(np.log([0.5, 0.3, 0.2]), (7, 1))       # logits theta[prefix, token], reference policy


def steps(y):
    """The (state, action) pairs of response y, token by token."""
    pairs = [(PREFIXES.index(y[:t]), TOKENS.index(c)) for t, c in enumerate(y)]
    return pairs + ([(PREFIXES.index(y), 2)] if len(y) < 3 else [])


def token_policy(theta):
    e = np.exp(theta - theta.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def response_probs(theta):
    """(6.9): the probability of a response is the product over its tokens."""
    pi = token_policy(theta)
    return np.array([np.prod([pi[s, a] for s, a in steps(y)]) for y in RESPONSES])


def scores(theta):
    """score[y] = gradient of log pi(y) in all 21 logits, a sum over the tokens of y."""
    pi, out = token_policy(theta), np.zeros((15, 7, 3))
    for i, y in enumerate(RESPONSES):
        for s, a in steps(y):
            out[i, s] -= pi[s]
            out[i, s, a] += 1
    return out.reshape(15, 21)


def correct(target):
    """The verifier: 1 if the digits add up to the target."""
    return np.array([float(sum(map(int, y)) == target) for y in RESPONSES])
# [end]


# [region: views]
def gradient_as_bandit(theta, R):
    """Action = whole response: one state, fifteen actions."""
    return (response_probs(theta) * R) @ scores(theta)


def values(theta, R):
    """V[prefix], backed up from the ends (the reward comes with the last token)."""
    V = {y: R[i] for i, y in enumerate(RESPONSES) if len(y) == 3}
    pi = token_policy(theta)
    for y in sorted(PREFIXES, key=len, reverse=True):
        q = [V[y + '1'], V[y + '2'], R[RESPONSES.index(y)]]
        V[y] = pi[PREFIXES.index(y)] @ q
    return V


def gradient_as_mdp(theta, R):
    """Action = token: the policy gradient theorem, a sum over states and tokens."""
    V, pi, g = values(theta, R), token_policy(theta), np.zeros((7, 3))
    for s, y in enumerate(PREFIXES):
        reach = np.prod([pi[u, a] for u, a in steps(y)[:len(y)]])
        q = np.array([V[y + '1'], V[y + '2'], R[RESPONSES.index(y)]])
        g[s] = reach * pi[s] * (q - V[y])
    return g.ravel()
# [end]


# [region: bt]
def fit_bradley_terry(i, j, wins, losses, n_items, ridge=0.0, X=None):
    """Scores r that maximise sum of wins * log sigma(r_i - r_j) + losses * log sigma(r_j - r_i).
    X: optional features, then r = X w. The likelihood sees only differences: the mean is 0."""
    X = np.eye(n_items) if X is None else X
    d, w = X[i] - X[j], np.zeros(X.shape[1])                    # d: one row for each compared pair
    for _ in range(100):                                        # Newton steps
        p = 1 / (1 + np.exp(-d @ w))
        slope = d.T @ (wins - (wins + losses) * p) - ridge * w
        curve = (d * ((wins + losses) * p * (1 - p))[:, None]).T @ d + ridge * np.eye(len(w))
        step = np.linalg.lstsq(curve, slope, rcond=None)[0]     # lstsq: flat along (1, ..., 1)
        w = w + step
        if np.abs(step).max() < 1e-11:
            break
    r = X @ w
    return r - r.mean()
# [end]


# [region: tilt]
def kl(p, q):
    on = p > 0
    return float((p[on] * np.log(p[on] / q[on])).sum())


def tilted(ref, R, beta):
    """(6.41): the policy with the largest E[R] - beta KL(pi || ref), and that value, beta log Z."""
    top = R.max()
    w = ref * np.exp((R - top) / beta)
    return w / w.sum(), top + beta * np.log(w.sum())


def best_of_n(ref, R, N):
    """The exact distribution of the best of N draws; ties are broken by the first draw."""
    q, below = np.zeros_like(ref), 0.0
    for level in np.unique(R):
        on = R == level
        p = ref[on].sum()
        q[on] = ref[on] / p * ((below + p) ** N - below ** N)
        below += p
    return q
# [end]


# [region: kl_estimators]
def kl_estimates(logq, logp):
    """Schulman's estimators of KL(q || p), samples y ~ q. With the survey's r = q/p, k3 has 1/r."""
    log_r = logq - logp
    k1 = log_r
    k2 = 0.5 * log_r ** 2
    k3 = torch.expm1(-log_r) + log_r                            # (1/r - 1) + log r, never negative
    return k1, k2, k3
# [end]


# [region: advantages]
def advantages(R, how, V=None):
    """R has shape [prompts, J]: J responses to each prompt. One number per whole response."""
    mean = R.mean(1, keepdims=True)
    J = R.shape[1]
    if how == 'reinforce':
        return R
    if how == 'critic':                                         # PPO as a bandit, V = V(prompt)
        return R - V
    if how == 'dr_grpo':
        return R - mean
    if how == 'rloo':
        return R - (R.sum(1, keepdims=True) - R) / (J - 1)      # = (R - mean) J / (J - 1)
    if how == 'grpo':
        return (R - mean) / (R.std(1, keepdims=True) + 1e-8)    # all equal: 0 / 1e-8 = 0
# [end]


# [region: exact_update]
def exact_update(theta, R, how, J=4, per_length=False):
    """Mean and total variance of (1/J) sum_j A_j grad log pi(y_j), by listing all 15^J groups."""
    p, S = response_probs(theta), scores(theta)
    if per_length:                                              # 1/|a| of (6.21), eos included
        S = S / np.array([[len(y) + 1] for y in RESPONSES])
    group = np.array(list(itertools.product(range(15), repeat=J)))
    weight = p[group].prod(1)
    A = advantages(R[group], how, V=p @ R)
    g = (A[:, :, None] * S[group]).mean(1)                      # one estimate per possible group
    mean = weight @ g
    return mean, float(weight @ ((g - mean) ** 2).sum(1))
# [end]


# [region: grpo_loss]
def grpo_loss(logp, logp_old, mask, R, eps=0.2):
    """(6.19) to (6.21) for one prompt. logp, logp_old, mask: [J, T] for sampled tokens; R: [J]."""
    A = (R - R.mean()) / (R.std(correction=0) + 1e-8)           # one number per response ...
    A = A[:, None]                                              # ... shared by all its tokens
    ratio = (logp - logp_old).exp()                             # one ratio per token
    term = torch.min(ratio * A, ratio.clamp(1 - eps, 1 + eps) * A)
    per_response = (term * mask).sum(1) / mask.sum(1)           # Dr. GRPO: divide by a constant
    return -per_response.mean()
# [end]


# [region: dpo_loss]
def dpo_loss(logp_w, logp_l, ref_w, ref_l, beta):
    """(6.45). Each argument is a log-probability of a whole response, summed over its tokens."""
    margin = beta * ((logp_w - ref_w) - (logp_l - ref_l))       # beta log Z(x) has cancelled
    return -F.logsigmoid(margin).mean()
# [end]


# [region: loop]
S_AT = np.array([[(steps(y) + [(0, 0)] * 3)[t][0] for t in range(3)] for y in RESPONSES])
A_AT = np.array([[(steps(y) + [(0, 0)] * 3)[t][1] for t in range(3)] for y in RESPONSES])
MASK = np.array([[float(t < len(steps(y))) for t in range(3)] for y in RESPONSES])
GOLD = np.array([correct(t) for t in range(1, 7)])              # six prompts: make 1, ..., make 6


def train(how, lr, seeds, batches=60, J=4, passes=1, eps=0.2, flip=0.1, shift=0.0):
    """Policy gradient on six prompts, clipped token-level loss; only the advantage differs.
    The verifier errs with probability flip. Returns P(correct), exact, [batch, seed, prompt]."""
    n, rng = len(seeds), np.random.default_rng(seeds)
    theta = np.tile(REF, (n, 6, 1, 1))                          # [seed, prompt, prefix, token]
    V, curve = None, []
    run, prompt = np.arange(n)[:, None, None], np.arange(6)[None, :, None]
    at = (run[..., None], prompt[..., None])

    def success(pi):
        probs = np.where(MASK > 0, pi[..., S_AT, A_AT], 1).prod(-1)
        return probs, (probs * GOLD).sum(-1)

    for _ in range(batches):
        pi_old = token_policy(theta)
        probs, good = success(pi_old)
        curve.append(good)
        u = rng.random((n, 6, J, 1))
        y = np.minimum((probs.cumsum(-1)[:, :, None] < u).sum(-1), 14)      # whole responses
        R = GOLD[prompt, y]
        R = np.where(rng.random(R.shape) < flip, 1 - R, R) + shift
        flat = R.reshape(-1, J)
        A = advantages(flat, how, V=0 if V is None else V.reshape(-1, 1))
        A = A.reshape(R.shape)[..., None]
        V = R.mean(-1) if V is None else V + 0.2 * (R.mean(-1) - V)         # the critic, a table
        s, a = S_AT[y], A_AT[y]
        for _ in range(passes):
            pi = token_policy(theta)
            ratio = pi[(*at, s, a)] / pi_old[(*at, s, a)]
            live = np.where(A > 0, ratio < 1 + eps, ratio > 1 - eps)        # not clipped
            push = A * ratio * live * MASK[y] / J
            g = np.zeros_like(theta)
            np.add.at(g, (*at, s, a), push)
            theta += lr * (g - g.sum(-1, keepdims=True) * pi)               # d log pi = e_a - pi
    curve.append(success(token_policy(theta))[1])
    return np.array(curve)
# [end]


# [region: bug]
def policy_loss_as_written(model, prompt_and_answer, answer_mask, logp, R):
    """One response per prompt. prompt_and_answer: [B, T] token ids; R: [B]."""
    hidden = model.body(prompt_and_answer)                      # [B, T, d]
    V = model.value_head(hidden[:, -1]).squeeze(-1)             # [B], the baseline
    A = (R - V).detach()
    value_loss = (V - R).pow(2).mean()
    policy_loss = -(A * (logp * answer_mask).sum(1)).mean()
    return policy_loss + 0.5 * value_loss
# [end]


def dpo_fit(theta, pairs, prob_first, beta, lr=4.0, updates=4000):
    """Gradient descent on the expected DPO loss; prob_first[k] = P(first of pair k is preferred)."""
    ref, (i, j) = np.log(response_probs(REF)), np.array(pairs).T
    theta = theta.copy()
    for _ in range(updates):
        gap = np.log(response_probs(theta)) - ref
        p = 1 / (1 + np.exp(-beta * (gap[i] - gap[j])))
        S = scores(theta)
        theta += lr * ((beta * (prob_first - p) / len(i)) @ (S[i] - S[j])).reshape(7, 3)
    return theta


def main():
    p, S, R = response_probs(REF), scores(REF), correct(3)
    assert abs(p.sum() - 1) < 1e-12 and len(RESPONSES) == 15
    print(f'toy: 15 responses, P("12") = {p[RESPONSES.index("12")]:.4f}, P(correct | make 3) = {p @ R:.4f}')
    a, b = gradient_as_bandit(REF, R), gradient_as_mdp(REF, R)
    h, num = 1e-5, np.zeros(21)
    for k in range(21):
        e = np.zeros(21)
        e[k] = h
        num[k] = (response_probs(REF + e.reshape(7, 3)) @ R - response_probs(REF - e.reshape(7, 3)) @ R) / (2 * h)
    assert np.abs(a - b).max() < 1e-14 and np.abs(a - num).max() < 1e-9
    print(f'two views: largest difference in 21 components {np.abs(a - b).max():.1e}, from differences of J {np.abs(a - num).max():.1e}; at the first token {a[:3].round(4)}')

    truth = np.array([1.0, 0.5, 0.0, -1.0])
    i, j = np.array([0, 0, 0, 1, 1, 2]), np.array([1, 2, 3, 2, 3, 3])
    q = 1 / (1 + np.exp(-(truth[i] - truth[j])))
    r = fit_bradley_terry(i, j, q, 1 - q, 4)
    assert np.allclose(r, truth - truth.mean(), atol=1e-9)
    print(f'Bradley-Terry from exact win rates: {r.round(4)} = truth minus its mean')

    G = 2 * correct(3) - 0.5 * np.array([len(y) for y in RESPONSES])
    star, val = tilted(p, G, 0.5)
    assert abs(star @ G - 0.5 * kl(star, p) - val) < 1e-12
    rng = np.random.default_rng(0)
    for _ in range(2000):
        x = rng.dirichlet(np.full(15, 0.3)) + 1e-300
        assert x @ G - 0.5 * kl(x, p) <= val + 1e-12
    print(f'tilt: beta = 0.5 gives E[R] = {star @ G:.4f}, KL = {kl(star, p):.4f}, objective {val:.4f} = beta log Z; none of 2,000 random policies is better')
    draws = rng.choice(15, (200000, 4), p=p)
    best = draws[np.arange(200000), G[draws].argmax(1)]
    err = np.abs(np.bincount(best, minlength=15) / 200000 - best_of_n(p, G, 4)).max()
    assert err < 5 * 0.5 / 200000 ** 0.5
    print(f'best of 4: formula against 200,000 simulated draws, largest difference {err:.4f}')

    th = torch.tensor(np.log(star), requires_grad=True)
    k = kl_estimates(torch.log_softmax(th, 0), torch.tensor(np.log(p)))
    means = [float((torch.tensor(star) * v).sum().detach()) for v in k]
    assert abs(means[0] - kl(star, p)) < 1e-12 and abs(means[2] - kl(star, p)) < 1e-12
    print(f'KL estimators: means {np.round(means, 4)}, KL = {kl(star, p):.4f}')

    A = {h: advantages(np.array([[1.0, 0, 0, 0]]), h, V=p @ R)[0].round(3).tolist() for h in ('reinforce', 'critic', 'dr_grpo', 'rloo', 'grpo')}
    print(f'group with rewards 1, 0, 0, 0: {A}')
    for h, scale in (('reinforce', 1), ('critic', 1), ('dr_grpo', 0.75), ('rloo', 1)):
        assert np.allclose(exact_update(REF, R, h)[0], scale * a, atol=1e-12)
    g, _ = exact_update(REF, R, 'grpo')
    print(f'expected GRPO update / gradient = {np.linalg.norm(g) / np.linalg.norm(a):.4f}, cosine {g @ a / np.linalg.norm(g) / np.linalg.norm(a):.6f}')

    # the torch loss against the enumerated GRPO update: average the autograd gradient over all groups of two
    theta = torch.tensor(REF, requires_grad=True)
    total = np.zeros(21)
    for u, v in itertools.product(range(15), repeat=2):
        y = [u, v]
        lp = torch.log_softmax(theta, 1)[S_AT[y], A_AT[y]]
        mask = torch.tensor(np.concatenate([MASK[y], np.zeros((2, 1))], 1))
        for row, c in enumerate(y):                             # a forced eos counts in the length, log-prob 0
            if len(RESPONSES[c]) == 3:
                mask[row, 3] = 1
        lp = torch.cat([lp, torch.zeros(2, 1, dtype=lp.dtype)], 1)
        grad, = torch.autograd.grad(grpo_loss(lp, lp.detach(), mask, torch.tensor(R[y])), theta)
        total -= p[u] * p[v] * grad.numpy().ravel()
    assert np.allclose(total, exact_update(REF, R, 'grpo', J=2, per_length=True)[0], atol=1e-7)
    print('grpo_loss: its gradient, averaged over all groups of two, equals the enumerated update with 1/|a|')

    lw, ll = torch.tensor([-1.0, -2.0]), torch.tensor([-1.5, -1.0])
    loss = dpo_loss(lw, ll, torch.tensor([-1.2, -1.8]), torch.tensor([-1.2, -1.2]), 0.5)
    hand = np.mean([np.log(1 + np.exp(-0.25)), np.log(1 + np.exp(0.2))])
    assert abs(float(loss) - hand) < 1e-6
    print(f'dpo_loss: {float(loss):.5f}, by hand {hand:.5f}')
    pairs = [(x, y) for x in range(15) for y in range(x)]
    pw = np.array([1 / (1 + np.exp(-(G[x] - G[y]))) for x, y in pairs])
    fit = response_probs(dpo_fit(REF, pairs, pw, 0.5))
    assert np.abs(fit - star).max() < 1e-6
    print(f'DPO on all 105 pairs: largest difference from the closed-form optimum {np.abs(fit - star).max():.1e}')
    c = train('rloo', 2.0, range(100))
    print(f'loop: RLOO, step size 2, 100 seeds: mean P(correct) {c[0].mean():.3f} before and {c[-1].mean():.3f} after 60 batches')
    assert c[-1].mean() > 0.9
    print('all assertions passed')


if __name__ == '__main__':
    main()
