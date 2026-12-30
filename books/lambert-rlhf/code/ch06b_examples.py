#!/usr/bin/env python3
"""Chapter 6b (RL implementation, Lambert pp. 79-100): the code shown on the companion page, runnable.

    uv run --no-project --with numpy --with torch python books/lambert-rlhf/code/ch06b_examples.py

The page's listings are the regions marked `# [region: name]` below, copied in by tools/listings.py, so
what you read on the page is what this file runs. Shapes follow the book: B prompts, G completions per
prompt, L tokens per completion; per-token tensors are (B*G, L). `main()` runs every example on tiny
tensors and asserts the numbers the page quotes (several are the book's own printed outputs, p. 83).
"""
import torch
import torch.nn.functional as F


# [region: aggregate]
def masked_mean(values, mask, axis=None):
    """Mean over the positions where mask == 1 (completion tokens), per row or over everything."""
    if axis is not None:
        return (values * mask).sum(axis) / mask.sum(axis)
    return (values * mask).sum() / mask.sum()


def masked_sum(values, mask, axis=None, constant_normalizer=1.0):
    """Sum over the masked positions, divided by a fixed constant (Dr. GRPO uses L_max)."""
    if axis is not None:
        return (values * mask).sum(axis) / constant_normalizer
    return (values * mask).sum() / constant_normalizer


def aggregate(per_token_loss, completion_mask, how, L_max=None):
    """Three ways to turn (B, L) per-token losses into one scalar: eq. 69, 70, 71."""
    if how == "sequence":      # (69) every sequence counts the same: standard GRPO
        return masked_mean(per_token_loss, completion_mask, axis=1).mean()
    if how == "token":         # (70) every token counts the same: DAPO
        return masked_mean(per_token_loss, completion_mask)
    if how == "fixed":         # (71) divide by a constant L_max: Dr. GRPO
        return masked_sum(per_token_loss, completion_mask, axis=1, constant_normalizer=L_max).mean()
    raise ValueError(how)
# [end]


# [region: bandit_vs_mdp]
def bandit_advantages(reward, seq_len):
    """Sequence-level ("bandit") view: one advantage per completion, copied to every token."""
    baseline = reward.mean()                               # simple baseline; RLOO would leave one out
    advantage_seq = reward - baseline                      # (B,)
    return advantage_seq[:, None].expand(-1, seq_len)      # (B, L): the same number on every token


def mdp_advantages(per_token_rewards, values, done_mask, gamma=1.0, lam=0.95):
    """Token-level ("MDP") view: every token gets its own advantage from a value function V(s_t)."""
    return gae(per_token_rewards, values, done_mask, gamma, lam)
# [end]


# [region: gae]
def gae(rewards, values, done_mask, gamma=1.0, lam=0.95):
    """Generalized advantage estimation, eq. (92), as a backward loop over tokens.

    rewards:   (B, L) per-token rewards after any KL shaping (often only the last token is non-zero)
    values:    (B, L) V(s_t) from the value network
    done_mask: (B, L) 1.0 at the terminal token (EOS or truncation), else 0.0
    """
    B, L = rewards.shape
    advantages = torch.zeros_like(rewards)
    next_v = torch.zeros(B, dtype=rewards.dtype)           # V(s_{t+1}); 0 past the end
    running = torch.zeros(B, dtype=rewards.dtype)          # the GAE accumulator
    for t in reversed(range(L)):
        not_done = 1.0 - done_mask[:, t]                   # 0 at the terminal token: no bootstrapping
        delta = rewards[:, t] + gamma * not_done * next_v - values[:, t]    # TD error (91)
        running = delta + gamma * lam * not_done * running # sum_l (gamma*lam)^l delta_{t+l}
        advantages[:, t] = running
        next_v = values[:, t]
    targets = advantages + values                          # regression targets for the value head
    return advantages.detach(), targets.detach()
# [end]


# [region: tis]
def tis_weight(learner_logprobs, sampler_logprobs, C=2.0):
    """Truncated importance sampling (eq. 72): learner/sampler ratio per token, capped above at C."""
    logratio = learner_logprobs - sampler_logprobs          # (B*G, L)
    logratio = logratio.clamp(-10.0, 10.0)                  # numerical safety only
    return torch.exp(logratio).clamp(max=C).detach()        # one-sided: small ratios pass through


def pg_loss_with_tis(per_token_pg_loss, learner_logprobs, sampler_logprobs, C=2.0):
    return per_token_pg_loss * tis_weight(learner_logprobs, sampler_logprobs, C)   # a fixed weight
# [end]


# [region: centering]
def centered_pg_loss(learner_vocab_logprobs, tokens, sampler_topk_ids, sampler_topk_logprobs, advantages):
    """Score-centred policy-gradient loss with the sampler's top-k head (eq. 85-87, p. 91).

    learner_vocab_logprobs: (N, L, V) log-softmax of the learner's logits (N = B*G)
    tokens:                 (N, L)    the sampled tokens
    sampler_topk_ids/_logprobs: (N, L, k) logged by the inference engine during generation
    advantages:             (N, 1) or (N, L)
    """
    learner_logprobs = learner_vocab_logprobs.gather(-1, tokens[..., None])[..., 0]      # (N, L)
    head_logprobs = learner_vocab_logprobs.gather(-1, sampler_topk_ids)                   # (N, L, k)
    learner_head = head_logprobs.exp()
    sampler_head = sampler_topk_logprobs.exp()
    # Outside the head, model the sampler as the learner's tail rescaled to the sampler's tail mass (86).
    sampler_tail = (1 - sampler_head.sum(-1)).clamp_min(1e-6)
    learner_tail = (1 - learner_head.sum(-1)).clamp_min(1e-6)
    kappa = sampler_tail / learner_tail                                                   # (N, L)
    coef = (sampler_head - kappa[..., None] * learner_head).detach()                     # (N, L, k)
    centering = (coef * head_logprobs).sum(-1)              # its gradient is xi-bar, eq. (87)
    return -advantages * (learner_logprobs - centering)    # -grad = A (xi_a - xi-bar)
# [end]


# [region: ppo]
def ppo_loss(new_per_token_logps, per_token_logps, rewards, values, completion_mask,
             beta=0.05, per_token_kl=None, gamma=1.0, eps=0.2, vf_coef=0.1):
    """The PPO loss of pp. 92-93. Every tensor is (B*G, L); `values` keeps its graph for the value loss."""
    if per_token_kl is not None:
        rewards = rewards - beta * per_token_kl            # KL penalty folded into the reward
    returns = torch.zeros_like(rewards)                    # Monte Carlo returns, backward over tokens
    running = torch.zeros(rewards.shape[0])
    for t in reversed(range(rewards.shape[1])):
        running = (rewards[:, t] + gamma * running) * completion_mask[:, t]
        returns[:, t] = running
    advantages = returns - values.detach()                 # A_t = G_t - V(s_t); no gradient into V here
    advantages = masked_whiten(advantages, completion_mask)   # the book whitens over every position
    ratio = torch.exp(new_per_token_logps - per_token_logps)  # pi_theta / pi_theta_old, per token
    pg_losses1 = -advantages * ratio
    pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
    pg_loss_max = torch.max(pg_losses1, pg_losses2)        # the pessimistic one of the two
    vf_loss = 0.5 * (returns - values) ** 2
    per_token_loss = pg_loss_max + vf_coef * vf_loss
    loss = ((per_token_loss * completion_mask).sum(1) / completion_mask.sum(1)).mean()
    with torch.no_grad():
        clip_frac = ((pg_losses2 > pg_losses1).float() * completion_mask).sum() / completion_mask.sum()
        approx_kl = (0.5 * (new_per_token_logps - per_token_logps) ** 2 * completion_mask).sum() / completion_mask.sum()
    return loss, clip_frac, approx_kl


def masked_whiten(x, mask, eps=1e-8):
    """Zero mean, unit variance over the completion tokens only (padding excluded)."""
    mean = (x * mask).sum() / mask.sum()
    var = (((x - mean) * mask) ** 2).sum() / mask.sum()
    return (x - mean) / (var.sqrt() + eps)
# [end]


# [region: grpo]
def grpo_advantages(rewards, num_generations, eps=1e-4):
    """rewards: (B*G,) with each prompt's G completions next to each other -> advantages (B*G, 1)."""
    grouped = rewards.view(-1, num_generations)            # (B, G)
    mean = grouped.mean(dim=1).repeat_interleave(num_generations)   # (B*G,)
    std = grouped.std(dim=1).repeat_interleave(num_generations)     # unbiased std, as torch defaults
    return ((rewards - mean) / (std + eps)).unsqueeze(1)   # (B*G, 1): broadcasts over tokens


def grpo_loss(new_per_token_logps, per_token_logps, advantages, per_token_kl, completion_mask,
              beta=0.04, eps=0.2):
    ratio = torch.exp(new_per_token_logps - per_token_logps)           # (B*G, L)
    pg_losses1 = -advantages * ratio
    pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
    per_token_loss = torch.max(pg_losses1, pg_losses2) + beta * per_token_kl   # KL in the loss, not the reward
    return ((per_token_loss * completion_mask).sum(1) / completion_mask.sum(1)).mean()
# [end]


# [region: rloo]
def rloo_advantages(rlhf_reward, rloo_k):
    """rlhf_reward: flat (k*N,) laid out as k blocks of N prompts (TRL's order) -> (k*N,)."""
    r = rlhf_reward.reshape(rloo_k, -1)                    # (k, N): column j = the k rewards of prompt j
    baseline = (r.sum(0) - r) / (rloo_k - 1)               # mean of the other k-1 samples of the same prompt
    return (r - baseline).flatten()
# [end]


# [region: one_step]
def one_step_objective(logps, advantages):
    """Eq. (88): with one gradient step per batch pi_theta = pi_theta_old, so ratio = pi / [pi]_stopgrad."""
    ratio = torch.exp(logps - logps.detach())              # == 1 in value, d ratio / d logp == 1
    return -(ratio * advantages).mean()                    # same gradient as -(logps * advantages).mean()
# [end]


def check_aggregation():
    # The book's script, p. 82-83: two completions of 4 and 7 tokens, advantage 2 everywhere.
    ratio = torch.ones(2, 7, requires_grad=True)
    advs = torch.full((2, 7), 2.0)
    masks = torch.tensor([[1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.float)
    out = {}
    for how in ("sequence", "fixed", "token"):
        ratio.grad = None
        aggregate(ratio * advs, masks, how, L_max=7).backward()
        out[how] = ratio.grad.clone()
    print("aggregation, book p. 83: per-token gradient of ratio")
    for how, g in out.items():
        print(f"  {how:8s} short {g[0, 0]:.4f}  long {g[1, 0]:.4f}  padding {g[0, 6]:.4f}")
    assert abs(out["sequence"][0, 0] - 0.25) < 1e-6 and abs(out["sequence"][1, 0] - 1 / 7) < 1e-6
    assert abs(out["fixed"][0, 0] - 1 / 7) < 1e-6 and abs(out["fixed"][1, 0] - 1 / 7) < 1e-6
    assert abs(out["token"][0, 0] - 2 / 11) < 1e-6 and abs(out["token"][1, 0] - 2 / 11) < 1e-6
    assert float(out["sequence"][0, 6]) == 0.0
    per_seq = masked_sum(ratio.detach() * advs, masks, axis=1, constant_normalizer=7)
    print(f"  masked_sum per sequence {[round(float(v), 4) for v in per_seq]}  (book: 1.1429, 2.0000)")
    assert torch.allclose(per_seq, torch.tensor([8 / 7, 2.0]))
    # The worked example on p. 82: losses [1,1,1,1,10] and [1]*9 + [10].
    losses = torch.zeros(2, 10)
    losses[0, :5] = torch.tensor([1.0, 1, 1, 1, 10])
    losses[1] = torch.tensor([1.0] * 9 + [10])
    mask = torch.zeros(2, 10)
    mask[0, :5] = 1
    mask[1] = 1
    s1, s2 = float(aggregate(losses, mask, "sequence")), float(aggregate(losses, mask, "token"))
    s3 = masked_sum(losses, mask, axis=1, constant_normalizer=10)
    print(f"  p. 82 example: strategy 1 {s1:.3f}  strategy 2 {s2:.3f}  strategy 3 per sequence {[round(float(v), 3) for v in s3]}, batch {float(s3.mean()):.3f}")
    assert abs(s1 - 2.35) < 1e-6 and abs(s2 - 2.2) < 1e-6 and torch.allclose(s3, torch.tensor([1.4, 1.9]))


def check_bandit_vs_mdp():
    reward = torch.tensor([3.0, 1.0])
    adv_b = bandit_advantages(reward, seq_len=4)
    print(f"bandit view (p. 84): {adv_b.tolist()}")
    assert torch.equal(adv_b, torch.tensor([[1.0] * 4, [-1.0] * 4]))
    # Token-level view on the same two completions: reward on the last token, a value function that
    # predicts the reward a little better at each step (V rises toward 3 for the first, falls toward 1).
    r = torch.zeros(2, 4)
    r[:, -1] = reward
    V = torch.tensor([[2.0, 2.4, 2.7, 2.9], [2.0, 1.6, 1.3, 1.1]])
    done = torch.zeros(2, 4)
    done[:, -1] = 1
    adv_m, targets = mdp_advantages(r, V, done, gamma=1.0, lam=0.95)
    print(f"MDP view, gamma 1, lambda 0.95: {[[round(v, 4) for v in row] for row in adv_m.tolist()]}")
    # lambda = 1 gives returns minus V; lambda = 0 gives one-step TD errors.
    a1, _ = gae(r, V, done, 1.0, 1.0)
    a0, _ = gae(r, V, done, 1.0, 0.0)
    assert torch.allclose(a1, reward[:, None] - V)
    td = torch.cat([V[:, 1:], torch.zeros(2, 1)], 1) * (1 - done) + r - V
    assert torch.allclose(a0, td)
    # The closed form sum_l (gamma lam)^l delta_{t+l}.
    lam = 0.95
    closed = torch.stack([sum(lam ** (l - t) * td[:, l] for l in range(t, 4)) for t in range(4)], 1)
    err = float((closed - adv_m).abs().max())
    print(f"  GAE loop against sum (gamma*lam)^l delta: max diff {err:.1e}; lambda=1 is G - V, lambda=0 is the TD error")
    assert err < 1e-6
    assert torch.allclose(targets, adv_m + V)
    return adv_m


def check_tis():
    torch.manual_seed(0)
    learner = torch.log_softmax(torch.randn(3, 5), -1)
    sampler = learner + 0.3 * torch.randn(3, 5)
    w = tis_weight(learner, sampler, C=2.0)
    raw = torch.exp(learner - sampler)
    assert torch.all(w <= 2.0 + 1e-7) and torch.allclose(w[raw < 2], raw[raw < 2])
    print(f"TIS: {int((raw > 2).sum())} of {raw.numel()} ratios above C = 2 were capped; the others pass unchanged, including small ones (min {float(raw.min()):.3f})")


def check_centering():
    """Autograd on the p. 91 loss equals A (xi_a - xi_bar), with xi_bar from the approximate sampler (86)."""
    torch.manual_seed(1)
    V, k = 12, 4
    logits = torch.randn(1, 1, V, requires_grad=True)          # one position; the logits are the parameters
    learner_lp = torch.log_softmax(logits, -1)
    sampler_lp = torch.log_softmax(logits.detach() + 0.5 * torch.randn(1, 1, V), -1)
    top = sampler_lp.topk(k, -1)
    tok = torch.tensor([[int(top.indices[0, 0, 1])]])
    A = torch.tensor([[1.7]])
    loss = centered_pg_loss(learner_lp, tok, top.indices, top.values, A).sum()
    loss.backward()
    # By hand: with logits as parameters, xi_v = d log pi_v / d logits = e_v - pi_learner.
    pl, ps = learner_lp.detach().exp()[0, 0], sampler_lp.exp()[0, 0]
    head = torch.zeros(V, dtype=torch.bool)
    head[top.indices[0, 0]] = True
    kappa = (1 - ps[head].sum()) / (1 - pl[head].sum())
    ps_hat = torch.where(head, ps, kappa * pl)                 # eq. (86)
    xi_bar = ps_hat - pl                                       # sum_v ps_hat_v (e_v - pl) = ps_hat - pl
    e_a = F.one_hot(tok[0, 0], V).float()
    want = -(A[0, 0] * ((e_a - pl) - xi_bar))                  # gradient of the loss = -A (xi_a - xi_bar)
    err = float((logits.grad[0, 0] - want).abs().max())
    print(f"score centering: autograd of the p. 91 loss vs A(xi_a - xi_bar) by hand: max diff {err:.1e}; sum of pi_hat = {float(ps_hat.sum()):.6f}")
    assert err < 1e-6 and abs(float(ps_hat.sum()) - 1) < 1e-6
    return err


def check_ppo_grpo_rloo():
    torch.manual_seed(2)
    N, L = 4, 6
    mask = torch.ones(N, L)
    mask[0, 4:] = 0
    mask[2, 3:] = 0
    old = torch.log_softmax(torch.randn(N, L, 9), -1)[..., 0]
    new = (old + 0.3 * torch.randn(N, L)).requires_grad_()
    rewards = torch.zeros(N, L)
    last = mask.sum(1).long() - 1
    rewards[torch.arange(N), last] = torch.tensor([1.0, 0.0, 1.0, 0.0])
    values = (0.5 + 0.1 * torch.randn(N, L)).requires_grad_()
    loss, clip_frac, approx_kl = ppo_loss(new, old, rewards, values, mask, per_token_kl=None)
    loss.backward()
    assert torch.isfinite(loss) and float(new.grad[mask == 0].abs().max()) == 0.0
    print(f"PPO: loss {float(loss):.4f}  clip fraction {float(clip_frac):.3f}  approx KL {float(approx_kl):.4f}; padding gets no gradient")

    r = torch.tensor([1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0])          # B = 2 prompts, G = 4 each
    adv = grpo_advantages(r, 4)
    print(f"GRPO advantages, groups [1,0,0,1] and [1,1,1,0]: {[round(float(a), 4) for a in adv[:, 0]]}")
    assert abs(float(adv[0, 0]) - 0.866) < 1e-3 and abs(float(adv[4, 0]) - 0.5) < 1e-3

    # RLOO in TRL's layout: k blocks of N prompts. Its advantage is K/(K-1) times the group-mean one.
    k, Np = 4, 2
    by_prompt = r.view(Np, k)                                           # prompt-major, as GRPO lays it out
    trl = by_prompt.t().reshape(-1)                                     # sample-major, as RLOO expects
    a_rloo = rloo_advantages(trl, k).view(k, Np).t()
    a_mean = by_prompt - by_prompt.mean(1, keepdim=True)
    assert torch.allclose(a_rloo, k / (k - 1) * a_mean)
    wrong = rloo_advantages(r, k).view(Np, k)                           # prompt-major data, sample-major code
    print(f"RLOO = K/(K-1) x (r - group mean): {a_rloo.flatten().tolist()}; with the layouts mixed up: {[round(v, 3) for v in wrong.flatten().tolist()]}")

    # Eq. 88: one step, ratio = pi/[pi]_stopgrad, gives the vanilla policy-gradient gradient.
    lp = torch.randn(5, requires_grad=True)
    a = torch.randn(5)
    g1 = torch.autograd.grad(one_step_objective(lp, a), lp)[0]
    g2 = torch.autograd.grad(-(lp * a).mean(), lp)[0]
    err = float((g1 - g2).abs().max())
    print(f"eq. 88: one-step clipped-ratio gradient vs plain REINFORCE gradient: max diff {err:.1e}")
    assert err < 1e-7
    return a_rloo, wrong


def main():
    print("# Chapter 6b implementation examples: self-test")
    print(f"torch {torch.__version__}")
    check_aggregation()
    check_bandit_vs_mdp()
    check_tis()
    check_centering()
    check_ppo_grpo_rloo()
    print("all checks passed")


if __name__ == "__main__":
    main()
