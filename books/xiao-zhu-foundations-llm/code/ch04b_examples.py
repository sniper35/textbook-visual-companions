#!/usr/bin/env python3
"""Xiao & Zhu, Sections 4.4-4.5: the implementation examples on the ch04b companion page, runnable.

    uv run --no-project --with numpy --with torch python books/xiao-zhu-foundations-llm/code/ch04b_examples.py

The page's listings are the regions marked `# [region: name]` below, copied in by tools/listings.py, so what you
read on the page is what this file runs. `main()` runs every example and checks it against a number from
checks/ch04b_identities.py (data/ch04b-identities-2026-11-29.txt) or a hand calculation.

Shapes follow PyTorch: a batch of B sequences of length T is (B, T); logits are (B, T, V). The book writes
vectors as rows; nothing here depends on that choice.
"""
import math

import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)


# [region: listwise]
def pairwise_listwise_loss(r, order):
    """(4.57), with the sum over the pairs the human ranked a above b.

    r: (N,) rewards r(x, y_1..y_N) for one prompt; order: (N,) indices, best first.
    """
    z = r[order]                                         # rewards in the human order
    N = len(z)
    i, j = torch.triu_indices(N, N, offset=1)            # i ranked above j: N(N-1)/2 pairs
    return -F.logsigmoid(z[i] - z[j]).mean()             # Bradley-Terry on every such pair


def plackett_luce_loss(r, order):
    """(4.59)-(4.61): pick the best, then the best of the rest, ... each pick a soft-max
    over the remaining.
    """
    z = r[order]
    # log-sum-exp over the suffix z[k:], for every k at once: (N,)
    suffix_lse = torch.logcumsumexp(z.flip(0), dim=0).flip(0)
    return -(z - suffix_lse).sum()                       # -log Pr(ranking | x)
# [end]


# [region: bt_reg]
def reward_losses(r_a, r_b, ratings=None, r_rated=None, eta=0.01):
    """Pairwise loss (4.36) with the centring term of (4.63), and the pointwise loss (4.62).

    r_a, r_b: (B,) rewards of the preferred and the other output. The squared sum is
    added with a + sign: the Bradley-Terry loss cannot see a shift common to r_a and
    r_b, and this term pins it near 0.
    """
    pair = -F.logsigmoid(r_a - r_b).mean()
    centre = ((r_a + r_b) ** 2).mean()
    out = {"pair": pair, "pair_centred": pair + eta * centre}
    # pointwise: regress the reward on a human score
    if ratings is not None:
        out["point"] = ((ratings - r_rated) ** 2).mean()
    return out
# [end]


# [region: shaping]
def shaped_rewards(rewards, values, gamma=1.0):
    """(4.66): r'_t = r_t + gamma V(s_{t+1}) - V(s_t), the temporal-difference error.

    rewards: (B, T), usually zero except the reward model's score at the last token.
    values:  (B, T) value-model estimates V(s_t) for each prefix;
             V after the last token is 0.
    """
    next_v = torch.cat([values[:, 1:], torch.zeros_like(values[:, :1])], dim=1)
    return rewards + gamma * next_v - values             # dense: a signal at every token
# [end]


# [region: segments]
def segment_rewards(prefix_scores):
    """(4.69): a segment's score is how much it changed the score of the text so far.

    prefix_scores: (n_s + 1,) s(empty), s(y1), s(y1 y2), ...
                   from a strong LLM or a reward model.
    """
    # telescopes: the segments sum to s(all) - s(empty)
    return prefix_scores[1:] - prefix_scores[:-1]


def hinge_loss(r_seg, label):
    """(4.71): label in {+1, -1} (unethical / ethical in the book's example); r_seg the
    model's score.
    """
    return torch.clamp(1 - r_seg * label, min=0).mean()
# [end]


# [region: ensemble]
def combine_rewards(R, w=None, penalty=0.0):
    """(4.72): R is (K, B), K reward models scoring B outputs.

    penalty > 0 gives the conservative 'mean minus spread' combination (Coste et al., 2024):
    outputs the models disagree about are trusted less.
    """
    K = R.shape[0]
    w = torch.ones(K) if w is None else w
    mean = (w[:, None] * R).sum(0) / K                   # the book's 1/K sum_k w_k r_k
    return mean - penalty * R.std(0, unbiased=False)
# [end]


# [region: seq_logps]
def sequence_logps(model, input_ids, response_mask):
    """log pi(y | x) for each sequence: the sum of the log-probabilities of the response
    tokens.

    input_ids: (B, T) prompt and response concatenated; response_mask: (B, T), 1 on
    response tokens.
    """
    # position t predicts token t+1: (B, T-1, V)
    logits = model(input_ids)[:, :-1, :]
    targets = input_ids[:, 1:]                           # (B, T-1)
    logp = torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    # (B,): prompt tokens contribute nothing
    return (logp * response_mask[:, 1:]).sum(-1)
# [end]


# [region: dpo_loss]
def dpo_loss(pi_a, pi_b, ref_a, ref_b, beta=0.1):
    """(4.81)-(4.82). Arguments are (B,) sequence log-probs: policy and frozen
    reference, on y_a (preferred) and y_b.

    No reward model and no Z(x): the implicit reward is beta * log(pi / pi_ref), and Z
    cancels in the difference.
    """
    # implicit rewards, up to + beta log Z(x)
    reward_a = beta * (pi_a - ref_a)
    reward_b = beta * (pi_b - ref_b)
    margin = reward_a - reward_b
    # Bradley-Terry with the implicit rewards
    loss = -F.logsigmoid(margin).mean()
    return loss, reward_a.detach(), reward_b.detach()
# [end]


class TinyLM(torch.nn.Module):
    """A bigram language model: the logits for the next token depend on the current token
    only.
    """

    def __init__(self, V=6, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.table = torch.nn.Parameter(0.5 * torch.randn(V, V, generator=g))

    def forward(self, ids):                              # (B, T) -> (B, T, V)
        return self.table[ids]


# [region: dpo_step]
def dpo_train(policy, reference, batches, beta=0.1, lr=0.05, steps=200):
    """Offline DPO: a fixed set of preference pairs, a trainable policy and a frozen copy
    of it.
    """
    reference.requires_grad_(False)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    history = []
    for step in range(steps):
        ids_a, ids_b, mask_a, mask_b = batches[step % len(batches)]
        with torch.no_grad():                            # the reference never changes
            ref_a = sequence_logps(reference, ids_a, mask_a)
            ref_b = sequence_logps(reference, ids_b, mask_b)
        pi_a = sequence_logps(policy, ids_a, mask_a)
        pi_b = sequence_logps(policy, ids_b, mask_b)
        loss, ra, rb = dpo_loss(pi_a, pi_b, ref_a, ref_b, beta)
        opt.zero_grad()
        loss.backward()
        opt.step()
        margin, right = (ra - rb).mean().item(), (ra > rb).double().mean().item()
        history.append((loss.item(), margin, right))
    return history
# [end]


# [region: judge]
def judge_soft_label(logit_A, logit_B):
    """4.4.3: an LLM labels a pair; its next-token logits for "A" and "B", renormalised
    over the two labels.
    """
    return torch.softmax(torch.stack([logit_A, logit_B], -1), -1)[..., 0]   # P(A preferred)


def soft_bt_loss(r_a, r_b, p):
    """Bradley-Terry with a soft target p = P(a preferred): cross-entropy, not a hard 0/1
    label.
    """
    m = r_a - r_b
    return -(p * F.logsigmoid(m) + (1 - p) * F.logsigmoid(-m)).mean()
# [end]


# [region: prm]
def path_reward(step_probs, how="count"):
    """4.4.4. step_probs: (n_s, labels) the process reward model's distribution per step,
    column 0 = correct.
    """
    p_correct = step_probs[:, 0]
    # (4.83): number of steps whose top label is 'correct'
    if how == "count":
        return (step_probs.argmax(-1) == 0).sum().double()
    # (4.84): log of the probability that every step is correct
    if how == "logprob":
        return torch.log(p_correct).sum()
    # common in practice: the path is as good as its worst step
    if how == "min":
        return p_correct.min()
    raise ValueError(how)
# [end]


# [region: best_of_n]
def best_of_n(sample, reward, x, n):
    """(4.85)-(4.86): draw n outputs, score each, keep the one with the highest reward (an
    arg max, not a max).
    """
    ys = [sample(x) for _ in range(n)]
    scores = torch.tensor([reward(x, y) for y in ys])
    best = int(scores.argmax())
    return ys[best], scores


def rejection_sampling_data(prompts, sample, reward, n):
    """4.4.5: best-of-n outputs become fine-tuning targets (the 'rejection sampling' of
    Llama 2 and WebGPT).
    """
    return [(x, best_of_n(sample, reward, x, n)[0]) for x in prompts]
# [end]


# [region: dpo_variants]
def ipo_loss(pi_a, pi_b, ref_a, ref_b, tau=0.1):
    """IPO (Azar et al., 2024): regress the log-ratio margin to 1/(2 tau) instead of
    pushing it to infinity.
    """
    h = (pi_a - ref_a) - (pi_b - ref_b)
    return ((h - 1 / (2 * tau)) ** 2).mean()


def simpo_loss(pi_a, pi_b, len_a, len_b, beta=2.0, gamma=1.0):
    """SimPO (Meng et al., 2024): no reference model; length-normalised log-probs and a
    target margin gamma.
    """
    m = beta * (pi_a / len_a - pi_b / len_b) - gamma
    return -F.logsigmoid(m).mean()
# [end]


def main():
    torch.manual_seed(0)
    print("# Chapter 4b examples (float64, CPU)")

    # Listwise losses on the book's ranking y2 > y3 > y1 > y4, rewards from checks/ch04b_identities.py part A.
    r = torch.tensor([0.5, 2.0, 1.0, -0.5])
    order = torch.tensor([1, 2, 0, 3])
    L_pair, L_pl = pairwise_listwise_loss(r, order).item(), plackett_luce_loss(r, order).item()
    print(f"listwise: mean pairwise loss {L_pair:.4f} (check: 0.2637); Plackett-Luce loss {L_pl:.4f} (check: 1.4321)")
    assert abs(L_pair - 0.2637) < 5e-5 and abs(L_pl - 1.4321) < 5e-5
    # Plackett-Luce with two items is Bradley-Terry.
    assert abs(plackett_luce_loss(r[:2], torch.tensor([1, 0])).item() + math.log(1 / (1 + math.exp(-1.5)))) < 1e-12

    # Centring term: the pairwise loss ignores a common shift, the centred loss does not.
    ra, rb = torch.tensor([1.3]), torch.tensor([0.4])
    l0, l1 = reward_losses(ra, rb), reward_losses(ra + 3, rb + 3)
    print(f"bt_reg: pair loss {l0['pair'].item():.6f} before and {l1['pair'].item():.6f} after shifting both by 3; "
          f"centred {l0['pair_centred'].item():.4f} -> {l1['pair_centred'].item():.4f}")
    assert abs(l0["pair"] - l1["pair"]) < 1e-12 and l1["pair_centred"] > l0["pair_centred"]
    pt = reward_losses(ra, rb, ratings=torch.tensor([4.0, 2.0]), r_rated=torch.tensor([3.5, 2.5]))["point"].item()
    assert abs(pt - 0.25) < 1e-12

    # Shaping on the scene's five-token sequence: V = 0.40, 0.55, 0.50, 0.80, 0.90; reward 1 at the end.
    rew = torch.tensor([[0, 0, 0, 0, 1.0]])
    val = torch.tensor([[0.40, 0.55, 0.50, 0.80, 0.90]])
    sh = shaped_rewards(rew, val)
    print(f"shaping: {[round(v, 2) for v in sh[0].tolist()]} sum {sh.sum().item():.2f} = 1 - V(s_1) (check: 0.15 -0.05 0.30 0.10 0.10)")
    assert torch.allclose(sh, torch.tensor([[0.15, -0.05, 0.30, 0.10, 0.10]])) and abs(sh.sum().item() - 0.6) < 1e-12

    # Segments: the scene's prefix scores for the three-segment Apollo 11 answer (segment 2 is wrong).
    seg = segment_rewards(torch.tensor([0.0, 0.8, 0.3, 0.4]))
    h = hinge_loss(torch.tensor([0.7, -0.2]), torch.tensor([1.0, -1.0])).item()
    print(f"segments: {[round(v, 2) for v in seg.tolist()]} sum {seg.sum().item():.1f} = s(all) - s(empty); "
          f"hinge on (0.7, label +1) and (-0.2, label -1): mean {h:.2f}")
    assert torch.allclose(seg, torch.tensor([0.8, -0.5, 0.1])) and abs(h - 0.55) < 1e-12

    # Ensemble: three reward models on two outputs.
    Rk = torch.tensor([[1.0, 2.0], [1.2, -1.0], [0.8, 2.6]])
    c0, c1 = combine_rewards(Rk), combine_rewards(Rk, penalty=1.0)
    print(f"ensemble: mean {[round(v, 3) for v in c0.tolist()]}; mean - 1 x spread {[round(v, 3) for v in c1.tolist()]}")
    assert c0[1] > c0[0] and c1[0] > c1[1]               # the conservative score flips the choice

    # DPO: the loss is Bradley-Terry on the implicit rewards, and adding beta log Z to both changes nothing.
    pa, pb, qa, qb = torch.tensor([-12.0, -30.5]), torch.tensor([-14.0, -29.0]), torch.tensor([-13.0, -31.0]), torch.tensor([-13.5, -30.0])
    loss, ra_, rb_ = dpo_loss(pa, pb, qa, qb, beta=0.1)
    logZ = torch.tensor([3.7, -1.2])
    bt = -F.logsigmoid((ra_ + 0.1 * logZ) - (rb_ + 0.1 * logZ)).mean()
    print(f"dpo_loss: {loss.item():.6f}; Bradley-Terry on implicit rewards plus beta log Z: {bt.item():.6f}")
    assert abs(loss.item() - bt.item()) < 1e-12
    # The gradient weight on one pair, on checks part E's toy: six outputs, beta = 0.5, policy uniform, pair (y4, y3).
    pi_ref = torch.tensor([0.0732, 0.1861, 0.2185, 0.0278, 0.4598, 0.0346])
    th = torch.zeros(6, requires_grad=True)
    lp = torch.log_softmax(th, 0)
    l, _, _ = dpo_loss(lp[3:4], lp[2:3], torch.log(pi_ref[3:4]), torch.log(pi_ref[2:3]), beta=0.5)
    w = torch.sigmoid(-0.5 * ((lp[3] - math.log(pi_ref[3])) - (lp[2] - math.log(pi_ref[2])))).item()
    print(f"dpo weight Sigmoid(-margin) on (y4, y3) at a uniform policy: {w:.4f} (check: 0.2630); loss {l.item():.4f} (check: 0.3051)")
    assert abs(w - 0.2630) < 2e-4 and abs(l.item() - 0.3051) < 2e-4

    # DPO training on a tiny bigram model: preferred sequences use token 1 more often.
    V, T, B = 6, 8, 16
    policy, reference = TinyLM(V, seed=1), TinyLM(V, seed=1)
    g = torch.Generator().manual_seed(2)
    batches = []
    for _ in range(10):
        a = torch.randint(0, V, (B, T), generator=g)
        b = torch.randint(0, V, (B, T), generator=g)
        swap = ((a[:, 2:] == 1).sum(1) < (b[:, 2:] == 1).sum(1))
        ya, yb = torch.where(swap[:, None], b, a), torch.where(swap[:, None], a, b)
        mask = torch.zeros(B, T); mask[:, 2:] = 1         # first two tokens are the prompt
        batches.append((ya, yb, mask, mask))
    hist = dpo_train(policy, reference, batches, beta=0.1, lr=0.05, steps=200)
    print(f"dpo_train: loss {hist[0][0]:.4f} -> {hist[-1][0]:.4f}; implicit-reward margin {hist[0][1]:.3f} -> {hist[-1][1]:.3f}; "
          f"pairs ranked right {100 * hist[-1][2]:.0f}%")
    with torch.no_grad():
        p1_pol = torch.softmax(policy.table, -1)[:, 1].mean().item()
        p1_ref = torch.softmax(reference.table, -1)[:, 1].mean().item()
    print(f"           average Pr(next token = 1): reference {p1_ref:.3f}, policy {p1_pol:.3f}")
    assert hist[-1][0] < hist[0][0] - 0.1 and p1_pol > p1_ref + 0.1

    # Judge labels: logits 2.1 for "A" and -0.4 for "B".
    p = judge_soft_label(torch.tensor(2.1), torch.tensor(-0.4))
    print(f"judge: P(A) = {p.item():.4f} (check: 1 / (1 + e^-2.5) = {1 / (1 + math.exp(-2.5)):.4f})")
    assert abs(p.item() - 1 / (1 + math.exp(-2.5))) < 1e-12
    sb = soft_bt_loss(torch.tensor([1.0]), torch.tensor([0.0]), p)
    hb = -F.logsigmoid(torch.tensor(1.0))
    assert sb > hb                                       # a soft label never rewards certainty as much as a hard one

    # Process rewards on Fig. 4.11: response 1 all steps correct, response 2 steps 3 and 4 wrong.
    r1 = torch.tensor([[0.95, 0.05]] * 5)
    r2 = torch.tensor([[0.95, 0.05], [0.9, 0.1], [0.2, 0.8], [0.3, 0.7], [0.9, 0.1]])
    out = {h: (path_reward(r1, h).item(), path_reward(r2, h).item()) for h in ("count", "logprob", "min")}
    print("prm: " + "; ".join(f"{h} {a:.3f} vs {b:.3f}" for h, (a, b) in out.items()))
    assert out["count"] == (5.0, 3.0) and all(a > b for a, b in out.values())

    # Best-of-n on a toy policy: rewards 0..9 equally likely; E[max of n] = sum_k P(max >= k) = sum_k (1 - (k/10)^n), k = 1..9.
    gen = torch.Generator().manual_seed(5)
    sample = lambda x: int(torch.randint(0, 10, (1,), generator=gen))
    reward = lambda x, y: float(y)
    for n in (1, 4, 16):
        est = sum(best_of_n(sample, reward, None, n)[1].max().item() for _ in range(4000)) / 4000
        exact = sum(1 - (k / 10) ** n for k in range(1, 10))
        print(f"best_of_n: n = {n:2d}, mean reward of the kept output {est:.3f}, exact {exact:.3f}")
        assert abs(est - exact) < 0.12
    data = rejection_sampling_data(["p1", "p2"], sample, reward, 8)
    assert len(data) == 2

    # Variants at zero margin: IPO pays (1 / (2 tau))^2, SimPO pays -log Sigmoid(-gamma).
    z = torch.zeros(1)
    ip = ipo_loss(z, z, z, z, tau=0.1).item()
    sp = simpo_loss(torch.tensor([-20.0]), torch.tensor([-20.0]), torch.tensor([10.0]), torch.tensor([10.0])).item()
    print(f"variants at zero margin: IPO {ip:.1f} (check: 25.0); SimPO {sp:.4f} (check: {-math.log(1 / (1 + math.exp(1))):.4f})")
    assert abs(ip - 25.0) < 1e-12 and abs(sp + math.log(1 / (1 + math.exp(1)))) < 1e-12
    print("all examples ok")


if __name__ == "__main__":
    main()
