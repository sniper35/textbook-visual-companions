#!/usr/bin/env python3
"""Chapter 10 implementation examples: what the chapter's ideas look like in a practitioner's code.

    uv run --no-project --with numpy --with torch python books/lambert-rlhf/code/ch10_examples.py

Chapter 10 has no listings. Its claims touch code in five places, and each gets a short example:
returns and the discount (10.3), the Bellman/TD update of Q-learning (10.4), learning a reward from
behaviour (inverse RL) against learning it from comparisons (10.4), and, for 10.5, auditing a
preference dataset for majority cycles, fitting one scalar to a population, a reward model that knows
which group a rater belongs to, and the order-swap check for presentation bias.

The page's listings are the regions marked `# [region: name]` below, copied in by tools/listings.py,
so what you read on the page is what this file runs. main() checks every example against numbers
worked by hand on the page or measured by checks/ch10_preferences.py.
"""
import itertools
import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F


# [region: reward_to_go]
def reward_to_go(rewards, mask, gamma=1.0):
    """G_t = r_t + gamma * G_{t+1}, computed backwards over each sequence.

    rewards: (B, L) per-step rewards (in RLHF usually zero except the last completion token)
    mask:    (B, L) 1 on real steps, 0 on padding
    """
    B, L = rewards.shape
    G = torch.zeros(B)                                   # (B,) running return from the step after t
    out = torch.zeros(B, L)
    for t in reversed(range(L)):
        G = rewards[:, t] + gamma * G * mask[:, t]       # padding contributes nothing and passes nothing back
        out[:, t] = G * mask[:, t]
    return out                                           # (B, L)
# [end]


# [region: q_learning]
def q_learning_step(Q, s, a, r, s_next, done, alpha=0.5, gamma=0.9):
    """One tabular Q-learning (TD) update. Q: (n_states, n_actions) array, changed in place."""
    target = r if done else r + gamma * Q[s_next].max()  # Bellman target: reward now + discounted best value next
    delta = target - Q[s, a]                             # TD error
    Q[s, a] += alpha * delta
    return delta


def run_chain(episodes=3, n=4, alpha=0.5, gamma=0.9):
    """The page's chain: states 0..n-1, action 1 moves right, leaving state n-1 pays 1 and ends."""
    Q = np.zeros((n, 2))
    for _ in range(episodes):
        for s in range(n):
            done = s == n - 1
            q_learning_step(Q, s, 1, 1.0 if done else 0.0, None if done else s + 1, done, alpha, gamma)
    return Q
# [end]


# [region: reward_from_behaviour]
def reward_from_demonstrations(counts, smooth=0.5):
    """One-step maximum-entropy inverse RL: if the person picks y with probability exp(r(y)) / Z,
    then r(y) = log pi(y) + const. counts: (K,) how often each completion was demonstrated."""
    r = torch.log(counts + smooth)                       # (K,) add-1/2 so unseen completions stay finite
    return r - r.mean()                                  # a reward is only defined up to a constant


def reward_from_comparisons(winners, losers, K, steps=500, prior=0.5):
    """Bradley-Terry: P(i beats j) = sigmoid(r_i - r_j). winners, losers: (N,) completion indices."""
    r = torch.zeros(K, requires_grad=True)
    opt = torch.optim.LBFGS([r], lr=1.0, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        nll = -F.logsigmoid(r[winners] - r[losers]).sum()   # the reward-model loss of Chapter 5
        loss = nll + 0.5 * prior * (r ** 2).sum()           # weak N(0, 1/prior) prior: scores stay finite
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return r - r.mean()
# [end]


# [region: audit_cycles]
def majority_cycles(labels):
    """Audit a preference dataset for intransitive majorities.

    labels: iterable of (prompt_id, a, b, winner) with winner in {a, b}.
    Returns, per prompt, every triple of completions whose pairwise majorities form a cycle.
    """
    wins = defaultdict(lambda: defaultdict(int))         # wins[prompt][(i, j)] = times i beat j
    for prompt, a, b, w in labels:
        wins[prompt][(w, b if w == a else a)] += 1
    found = {}
    for prompt, W in wins.items():
        items = sorted({i for pair in W for i in pair})
        beats = lambda i, j: W[(i, j)] > W[(j, i)]       # strict majority of the labels on this pair
        cyc = [t for t in itertools.combinations(items, 3)
               if (beats(t[0], t[1]) and beats(t[1], t[2]) and beats(t[2], t[0]))
               or (beats(t[1], t[0]) and beats(t[2], t[1]) and beats(t[0], t[2]))]
        if cyc:
            found[prompt] = cyc
    return found
# [end]


# [region: pooled_scores]
def pooled_bt_scores(P, steps=200):
    """Fit one scalar score per answer to pooled preference shares (the reward-model loss, in expectation).

    P: (K, K) P[i, j] = share of raters who prefer i to j (P[i, j] + P[j, i] = 1, every pair asked equally).
    """
    K = P.shape[0]
    r = torch.zeros(K, requires_grad=True)
    off = ~torch.eye(K, dtype=torch.bool)
    opt = torch.optim.LBFGS([r], lr=1.0, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = r[:, None] - r[None, :]                 # (K, K) r_i - r_j
        loss = -(P * F.logsigmoid(logits))[off].sum()    # cross-entropy against the pooled shares
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return r - r.mean()
# [end]


# [region: group_reward]
class GroupConditionedReward(torch.nn.Module):
    """A reward model that is told which group a rater belongs to.

    The shared head scores what everyone agrees on; each group adds its own correction.
    With n_groups = 1 this is an ordinary (pooled) linear reward model.
    """

    def __init__(self, d_features, n_groups):
        super().__init__()
        self.shared = torch.nn.Linear(d_features, 1, bias=False)
        self.per_group = torch.nn.Embedding(n_groups, d_features)
        torch.nn.init.zeros_(self.per_group.weight)

    def forward(self, phi, group):                       # phi: (B, d) answer features, group: (B,) ints
        w = self.shared.weight[0] + self.per_group(group)    # (B, d) this rater group's weights
        return (phi * w).sum(-1)                         # (B,) r(x, y | group)


def bt_loss(model, phi_chosen, phi_rejected, group):
    return -F.logsigmoid(model(phi_chosen, group) - model(phi_rejected, group)).mean()
# [end]


# [region: order_swap]
def position_bias(judge, pairs):
    """Ask for every comparison in both orders.

    judge(first, second) -> 0 if it prefers the first shown, 1 if the second.
    Returns the share of verdicts that went to whichever answer was shown first, and the share of
    pairs whose winner did not change when the order was swapped.
    """
    first = consistent = 0
    for a, b in pairs:
        w_ab = judge(a, b)                               # 0 means a won
        w_ba = judge(b, a)                               # 0 means b won
        first += (w_ab == 0) + (w_ba == 0)
        consistent += (w_ab == 0) == (w_ba == 1)         # the same answer won both times
    return first / (2 * len(pairs)), consistent / len(pairs)
# [end]


def main():
    torch.manual_seed(0)
    print("# Chapter 10 examples: hand-worked numbers from the page and checks/ch10_preferences.py, recomputed")

    # 10.3: returns. Scene 3 uses rewards [0, 1, 0, 2].
    rw = torch.tensor([[0.0, 1.0, 0.0, 2.0], [0.0, 0.0, 1.0, 0.0]])
    mk = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0]])
    g09, g1 = reward_to_go(rw, mk, 0.9), reward_to_go(rw, mk, 1.0)
    print(f"reward_to_go, gamma 0.9: {[round(v, 4) for v in g09[0].tolist()]}; gamma 1: {g1[0].tolist()}; "
          f"padded row, gamma 0.9: {[round(v, 4) for v in g09[1].tolist()]}")
    assert torch.allclose(g09[0], torch.tensor([2.358, 2.62, 1.8, 2.0]), atol=1e-5)
    assert torch.allclose(g1[0], torch.tensor([3.0, 3.0, 2.0, 2.0]))
    assert torch.allclose(g09[1], torch.tensor([0.81, 0.9, 1.0, 0.0]), atol=1e-6)
    end_only = torch.zeros(1, 100); end_only[0, -1] = 1.0
    first = reward_to_go(end_only, torch.ones(1, 100), 0.99)[0, 0].item()
    print(f"reward 1 on token 100, gamma 0.99: the first token sees {first:.4f} (= 0.99^99)")
    assert abs(first - 0.99 ** 99) < 1e-6

    # 10.4: Q-learning on the chain (Scene 4): three episodes moving right.
    Q = run_chain()
    print(f"Q-learning, alpha 0.5, gamma 0.9, after 3 episodes: Q(s, right) = {Q[:, 1].round(5).tolist()}")
    assert np.allclose(Q[:, 1], [0.0, 0.10125, 0.45, 0.875])
    Qinf = run_chain(episodes=200)
    print(f"  after 200 episodes: {Qinf[:, 1].round(4).tolist()} (the value-iteration answer is 0.729, 0.81, 0.9, 1)")
    assert np.allclose(Qinf[:, 1], [0.729, 0.81, 0.9, 1.0], atol=1e-4)

    # 10.4: reward from behaviour or from comparisons, on the check script's eight completions.
    r_star = torch.tensor([2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5])
    K, n = 8, 3200
    pi = torch.softmax(r_star, 0)
    g = torch.Generator().manual_seed(1)
    counts = torch.bincount(torch.multinomial(pi, n, replacement=True, generator=g), minlength=K).float()
    i = torch.randint(0, K, (n,), generator=g)
    j = (i + torch.randint(1, K, (n,), generator=g)) % K
    i_won = torch.rand(n, generator=g) < torch.sigmoid(r_star[i] - r_star[j])
    winners, losers = torch.where(i_won, i, j), torch.where(i_won, j, i)
    r_d, r_c = reward_from_demonstrations(counts), reward_from_comparisons(winners, losers, K)
    rc = r_star - r_star.mean()
    e_d, e_c = ((r_d - rc) ** 2).mean().sqrt().item(), ((r_c - rc) ** 2).mean().sqrt().item()
    print(f"{n} demonstrations: RMSE {e_d:.3f}; {n} comparisons: RMSE {e_c:.3f} "
          f"(checks/ch10_preferences.py over 1,000 seeds: 0.078 and 0.077)")
    print(f"  demonstrations seen per completion: {counts.int().tolist()}")
    assert e_d < 0.2 and e_c < 0.2

    # 10.5: pooled scores. The Condorcet cycle and the 3:2 profile of Scene 8.
    cyc = torch.tensor([[0, 2 / 3, 1 / 3], [1 / 3, 0, 2 / 3], [2 / 3, 1 / 3, 0]])
    s_cyc = pooled_bt_scores(cyc)
    tt = torch.tensor([[0, 0.6, 0.6], [0.4, 0, 1.0], [0.4, 0.0, 0]])
    s_32 = pooled_bt_scores(tt)
    print(f"pooled BT scores, Condorcet cycle: {[round(v, 6) + 0.0 for v in s_cyc.tolist()]}; "
          f"3:2 profile: {[round(v, 4) for v in s_32.tolist()]} (check script: 0.3119, 0.617, -0.9288)")
    assert s_cyc.abs().max() < 1e-5
    assert torch.allclose(s_32, torch.tensor([0.3119, 0.6170, -0.9288]), atol=2e-3)

    # 10.5: the audit, on 30 labels per prompt from the cycle profile and from the 3:2 profile.
    labels = []
    for prompt, (profile, shares) in {"p-cycle": ([("A", "B", "C"), ("B", "C", "A"), ("C", "A", "B")], [10, 10, 10]),
                                      "p-32": ([("A", "B", "C"), ("B", "C", "A")], [18, 12])}.items():
        for rk, m in zip(profile, shares):
            for _ in range(m):
                for a, b in itertools.combinations("ABC", 2):
                    labels.append((prompt, a, b, a if rk.index(a) < rk.index(b) else b))
    cycles = majority_cycles(labels)
    print(f"majority_cycles on {len(labels)} labels: {cycles}")
    assert cycles == {"p-cycle": [("A", "B", "C")]}

    # 10.5: pooled against group-aware, rho = 0.3 (check script: 0.759 and 0.871 expected accuracy).
    kappa, rho, N = 2.0, 0.3, 4000
    w = torch.tensor([[1.0, 1.0], [1.0, -1.0]])
    pa, pb = torch.randn(N, 2, generator=g), torch.randn(N, 2, generator=g)
    grp = (torch.rand(N, generator=g) < rho).long()
    a_won = torch.rand(N, generator=g) < torch.sigmoid(kappa * ((pa - pb) * w[grp]).sum(-1))
    ch, rj = torch.where(a_won[:, None], pa, pb), torch.where(a_won[:, None], pb, pa)
    acc = {}
    for name, n_groups, gid in (("pooled", 1, torch.zeros_like(grp)), ("group-aware", 2, grp)):
        model = GroupConditionedReward(2, n_groups)
        opt = torch.optim.LBFGS(model.parameters(), max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = bt_loss(model, ch, rj, gid)
            loss.backward()
            return loss

        opt.step(closure)
        ta, tb = torch.randn(20000, 2, generator=g), torch.randn(20000, 2, generator=g)
        tg = (torch.rand(20000, generator=g) < rho).long()
        p_true = torch.sigmoid(kappa * ((ta - tb) * w[tg]).sum(-1))           # chance a fresh rater picks ta
        with torch.no_grad():
            pick_a = model(ta, tg if n_groups == 2 else torch.zeros_like(tg)) > model(tb, tg if n_groups == 2 else torch.zeros_like(tg))
        acc[name] = torch.where(pick_a, p_true, 1 - p_true).mean().item()
    print(f"rho 0.3, {N} labels: expected accuracy pooled {acc['pooled']:.3f}, group-aware {acc['group-aware']:.3f} "
          f"(check script: 0.759 and 0.871)")
    assert abs(acc["pooled"] - 0.759) < 0.02 and abs(acc["group-aware"] - 0.871) < 0.02

    # 10.5: order swap. A judge that, 20% of the time, just picks the first answer shown.
    rng = np.random.default_rng(3)
    util = rng.normal(0, 1, 400)

    def judge(x, y):
        if rng.random() < 0.2:
            return 0
        return int(rng.random() >= 1 / (1 + math.exp(-2 * (util[x] - util[y]))))

    pairs = [tuple(rng.choice(400, 2, replace=False)) for _ in range(5000)]
    fr, cons = position_bias(judge, pairs)
    print(f"order swap, judge with a 20% first-position habit: first shown wins {fr:.3f} (by hand: 0.5 + 0.2/2 = 0.600); "
          f"winner unchanged by the swap {cons:.3f}")
    assert abs(fr - 0.6) < 0.02


if __name__ == "__main__":
    main()
