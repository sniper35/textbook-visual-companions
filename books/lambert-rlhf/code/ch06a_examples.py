#!/usr/bin/env python3
"""Chapter 6, sections 6.1-6.2 (policy-gradient algorithms): the code shown on the companion page, runnable.

    uv run --no-project --with numpy --with torch python books/lambert-rlhf/code/ch06a_examples.py

The page's listings are the regions marked `# [region: name]` below, copied in by tools/listings.py, so what you
read on the page is what this file runs. Every loss takes per-token log-probabilities of shape (B, L) or (B*G, L),
as a trainer gets them from `log_softmax(logits).gather(...)`, and a `completion_mask` that is 1 on completion
tokens and 0 on prompt and padding tokens. The self-test (`main`) runs each example on tiny tensors and checks it
against a hand calculation or against data/ch06a-results.json, written by checks/ch06a_pg.py.
Its log is data/ch06a-examples-2026-11-29.txt.
"""
import json
import math
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent.parent
CHECK = json.loads((HERE / "data/ch06a-results.json").read_text())


# [region: snippet]
# The three lines on p. 61, on a batch of B = 2 completions to one prompt, L = 6 positions.
# Positions 0-1 are the prompt; row 1 is one token shorter and padded at the end.
token_log_probs = torch.tensor([[-1.2, -0.8, -0.5, -1.1, -0.3, -0.6],
                                [-1.2, -0.8, -2.1, -0.9, -1.4, -3.0]], requires_grad=True)   # (B, L)
completion_mask = torch.tensor([[0., 0., 1., 1., 1., 1.],
                                [0., 0., 1., 1., 1., 0.]])                                    # (B, L)
advantages = torch.tensor([0.5, -0.5])                     # (B,): row 0 was better than average

seq_log_probs = (token_log_probs * completion_mask).sum(dim=-1)    # (B,)  log pi(a | s) of each completion
loss = -(seq_log_probs * advantages).mean()                        # scalar
loss.backward()                                                    # token_log_probs.grad: (B, L)
# [end]


# [region: reinforce]
def reinforce_loss(per_token_logps, rewards, completion_mask):
    """REINFORCE (eq. 47) with the batch-mean reward as baseline b, one reward per completion.

    per_token_logps: (B, L) log pi_theta(a_t | s_t), with gradient
    rewards:         (B,)   R(s, a), e.g. the reward-model score minus beta * KL
    completion_mask: (B, L) 1 on completion tokens
    """
    advantages = (rewards - rewards.mean()).detach()                 # (B,)  G - b; no gradient through b
    seq_logps = (per_token_logps * completion_mask).sum(-1)          # (B,)
    return -(advantages * seq_logps).mean()                          # minimise -A log pi  =  ascend J
# [end]


# [region: rloo]
def rloo_advantages(rewards):
    """eq. 49-50: each completion's baseline is the mean reward of the other K - 1 completions of its prompt.

    rewards: (num_prompts, K) -> advantages: (num_prompts, K)
    """
    K = rewards.shape[-1]
    baseline = (rewards.sum(-1, keepdim=True) - rewards) / (K - 1)  # leave-one-out mean
    return rewards - baseline                                        # = K/(K-1) * (r - mean), eq. 51
# [end]


# [region: grpo_adv]
def group_advantages(rewards, scale="std", eps=1e-4):
    """rewards: (num_prompts, G) -> advantages: (num_prompts, G), the same for every token of a completion.

    scale="std":  GRPO, eq. 59, (r - mean) / std.   torch.std is the sample std (divides by G - 1).
    scale=None:   Dr. GRPO, eq. 60, r - mean.       Times G/(G-1) this is RLOO (eq. 62).
    """
    centred = rewards - rewards.mean(-1, keepdim=True)
    if scale == "std":
        return centred / (rewards.std(-1, keepdim=True) + eps)      # all-equal group: std 0, advantages 0
    return centred
# [end]


# [region: ppo]
def ppo_loss(per_token_logps, old_per_token_logps, advantages, completion_mask, eps=0.2):
    """Clipped surrogate, per token (eq. 55), averaged over each completion's tokens, then over the batch.

    per_token_logps:     (B, L) under pi_theta, with gradient
    old_per_token_logps: (B, L) under pi_theta_old (the sampler), no gradient
    advantages:          (B, L) per token (PPO with GAE), or (B, 1) one per completion (GRPO, RLOO)
    """
    ratio = torch.exp(per_token_logps - old_per_token_logps)                  # (B, L)  rho_t
    pg_losses1 = -advantages * ratio                                           # (B, L)
    pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - eps, 1.0 + eps)        # (B, L)
    pg_loss_max = torch.max(pg_losses1, pg_losses2)                            # = -min(rho A, clip(rho) A)
    per_seq = (pg_loss_max * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1)   # (B,) 1/|a| sum_t
    return per_seq.mean()
# [end]


# [region: value]
def value_loss_and_advantages(rewards, done_mask, completion_mask, values, old_values, gamma=1.0, epsilon_v=0.2):
    """The book's critic listing (pp. 71-72): Monte Carlo returns, clipped value loss, advantages A_t = G_t - V(s_t).

    rewards:     (B, L) per-token rewards after the KL penalty; the EOS position also holds the outcome score
    done_mask:   (B, L) 1.0 at the terminal token
    values:      (B, L) the critic's current predictions V_theta(s_t), with gradient
    old_values:  (B, L) its predictions when the batch was sampled
    """
    B, L = rewards.shape
    returns = torch.zeros_like(rewards)
    running = torch.zeros(B, dtype=rewards.dtype)
    for t in reversed(range(L)):                                   # 1) returns, from the last token back
        running = rewards[:, t] + gamma * (1.0 - done_mask[:, t]) * running
        returns[:, t] = running
    targets = returns                                              # y_t = G_t

    v_clip = torch.clamp(values, old_values - epsilon_v, old_values + epsilon_v)   # 2) value clipping
    vf_unclipped = 0.5 * (values - targets) ** 2
    vf_clipped = 0.5 * (v_clip - targets) ** 2
    vf_loss_tok = torch.max(vf_unclipped, vf_clipped)              # (B, L)

    denom = completion_mask.sum(dim=1).clamp_min(1)                # 3) completion tokens only
    value_loss = ((vf_loss_tok * completion_mask).sum(dim=1) / denom).mean()
    advantages = (targets - values).detach()                       # 4) for the policy loss
    return value_loss, advantages
# [end]


# [region: gspo]
def gspo_loss(per_token_logps, old_per_token_logps, advantages, completion_mask, eps=0.2):
    """GSPO (eq. 65-66): one length-normalised ratio per completion, clipped like PPO.

    advantages: (B,) one per completion, from group_advantages
    """
    n = completion_mask.sum(-1).clamp(min=1)                                           # (B,) |a_i|
    log_ratio = ((per_token_logps - old_per_token_logps) * completion_mask).sum(-1) / n  # (B,) mean log ratio
    ratio = torch.exp(log_ratio)                                                       # geometric mean of rho_t
    return -torch.min(ratio * advantages, torch.clamp(ratio, 1 - eps, 1 + eps) * advantages).mean()
# [end]


# [region: cispo]
def cispo_loss(per_token_logps, old_per_token_logps, advantages, completion_mask, eps_low=0.2, eps_high=0.28):
    """CISPO (eq. 67-68): clip the importance weight, stop its gradient, keep REINFORCE's log pi.

    advantages: (B, 1) or (B, L). Every token keeps a gradient; the weight only scales it.
    """
    ratio = torch.exp(per_token_logps - old_per_token_logps)                       # (B, L)
    weight = torch.clamp(ratio, 1 - eps_low, 1 + eps_high).detach()                # sg(clip(rho))
    per_token = -weight * advantages * per_token_logps                             # (B, L)
    return (per_token * completion_mask).sum() / completion_mask.sum()             # 1 / sum_i |a_i|
# [end]


def close(a, b, tol=1e-6):
    return torch.allclose(torch.as_tensor(a, dtype=torch.float64), torch.as_tensor(b, dtype=torch.float64), atol=tol)


def main():
    torch.set_printoptions(precision=4, sci_mode=False)
    print("# Chapter 6a examples, self-test")

    # 1. the p. 61 snippet: every completion token of row 0 gets d loss / d logp = -A/B = -0.25, row 1 +0.25
    expect = -advantages[:, None] * completion_mask / 2
    assert close(token_log_probs.grad, expect) and abs(loss.item() - (-0.475)) < 1e-6
    print(f"snippet: seq_log_probs {seq_log_probs.detach().tolist()}, loss {loss.item():.4f} (hand: -0.475)")
    print("snippet: d loss / d token_log_probs =", token_log_probs.grad.tolist())

    # 2. REINFORCE: the loss gradient is -(R - mean) * mask / B on each token
    lp = torch.zeros(3, 4, requires_grad=True)
    m = torch.ones(3, 4)
    r = torch.tensor([1.0, 0.0, 0.5])
    reinforce_loss(lp, r, m).backward()
    assert close(lp.grad, -(r - r.mean())[:, None] * m / 3)
    print("reinforce: gradient on each token = -(R - mean R)/B:", lp.grad[:, 0].tolist())

    # 3. RLOO against checks/ch06a_pg.py (Scene 5) and eq. 51
    R = torch.tensor([[0.8, 0.2, 0.5, 0.9]])
    A = rloo_advantages(R)
    assert close(A[0], CHECK["rloo_scene"]["adv"]) and close(A, 4 / 3 * (R - R.mean()))
    print(f"rloo: advantages {A[0].tolist()} (checks: {[round(x, 4) for x in CHECK['rloo_scene']['adv']]})")

    # 4. GRPO and Dr. GRPO (Scene 8) and eq. 62
    for name, s in CHECK["grpo_scene"].items():
        r = torch.tensor([s["r"]])
        assert close(group_advantages(r, eps=0)[0], s["grpo"], 1e-5) and close(group_advantages(r, None)[0], s["dr"])
        G = r.shape[1]
        assert close(G / (G - 1) * group_advantages(r, None), rloo_advantages(r))
        print(f"grpo ({name}): GRPO {group_advantages(r, eps=0)[0].tolist()}  Dr. GRPO x G/(G-1) == RLOO: yes")
    flat = group_advantages(torch.ones(1, 6))
    assert close(flat, torch.zeros(1, 6))
    print("grpo: a group whose rewards are all equal gets advantage 0 everywhere")

    # 5. PPO: the six regions of Fig. 23, one token, by autograd
    rows = []
    for adv in (1.0, -1.0):
        for rho in (0.6, 1.0, 1.4):
            new = torch.tensor([[math.log(rho)]], requires_grad=True)
            ppo_loss(new, torch.zeros(1, 1), torch.tensor([[adv]]), torch.ones(1, 1)).backward()
            g = new.grad.item()                     # d loss / d log pi = -A * rho when unclipped, 0 when clipped
            rows.append((adv, rho, g))
            clipped = (adv > 0 and rho > 1.2) or (adv < 0 and rho < 0.8)
            assert (abs(g) < 1e-12) if clipped else abs(g + adv * rho) < 1e-6
    print("ppo: d loss / d log pi at (A, rho):", ", ".join(f"({a:+.0f}, {p}) -> {g:+.2f}" for a, p, g in rows))

    # 6. the critic listing on Scene 7's example, against checks/ch06a_pg.py
    v = CHECK["value_scene"]
    T = lambda k: torch.tensor([v[k]], dtype=torch.float64)
    values = T("values").requires_grad_(True)
    vl, adv = value_loss_and_advantages(T("rewards"), T("done"), T("mask"), values, T("old_values"), 1.0, v["eps_v"])
    assert abs(vl.item() - v["value_loss"]) < 1e-12 and close(adv[0], v["advantages"], 1e-12)
    vl.backward()
    won = [i for i in range(8) if v["vf_clipped"][i] > v["vf_unclipped"][i] + 1e-12]
    assert all(abs(values.grad[0, i].item()) < 1e-12 for i in won + [0, 1]) and won
    print(f"value: value_loss {vl.item():.6f} (checks: {v['value_loss']:.6f}); advantages {[round(x, 3) for x in adv[0].tolist()]}")
    print("value: d value_loss / d values =", [round(x, 4) for x in values.grad[0].tolist()],
          f"(0 on the prompt positions 0-1, and 0 at position {won} where the clipped term is larger)")

    # 7. GSPO: the ratio is the geometric mean of the token ratios (Scene 9); every token gets the same weight
    rho = torch.tensor([CHECK["gspo_scene"]["ratios"]], dtype=torch.float64)
    new = torch.log(rho).clone().requires_grad_(True)
    gspo_loss(new, torch.zeros_like(new), torch.tensor([1.0], dtype=torch.float64), torch.ones_like(new)).backward()
    geo = CHECK["gspo_scene"]["geo"]
    assert close(new.grad, -geo / 6 * torch.ones_like(new), 1e-9)
    print(f"gspo: sequence ratio {geo:.4f}; d loss / d log pi_t = {new.grad[0, 0].item():.4f} on every token (= -ratio / |a|)")

    # 8. CISPO keeps a gradient on the token that PPO clips (rho = 1.31 > 1 + eps with A > 0)
    new = torch.log(rho).clone().requires_grad_(True)
    cispo_loss(new, torch.zeros_like(new), torch.ones(1, 1, dtype=torch.float64), torch.ones_like(new)).backward()
    g_cispo = new.grad[0].tolist()
    new2 = torch.log(rho).clone().requires_grad_(True)
    ppo_loss(new2, torch.zeros_like(new2), torch.ones(1, 1, dtype=torch.float64), torch.ones_like(new2)).backward()
    g_ppo = new2.grad[0].tolist()
    assert abs(g_ppo[2]) < 1e-12 and abs(g_cispo[2] + 1.28 / 6) < 1e-9
    print("cispo vs ppo, d loss / d log pi_t on Scene 9's tokens:")
    print("   ppo  ", [round(x, 4) for x in g_ppo])
    print("   cispo", [round(x, 4) for x in g_cispo])

    # 9. the policy-gradient theorem in autograd: d/dtheta of -E[R log p] (R held fixed) equals -dJ/dtheta
    torch.manual_seed(0)
    th = torch.randn(3, requires_grad=True)
    Rv = torch.tensor([1.0, -0.5, 2.0])
    J = (torch.softmax(th, 0) * Rv).sum()
    gJ, = torch.autograd.grad(J, th)
    surrogate = (torch.softmax(th, 0).detach() * Rv * torch.log_softmax(th, 0)).sum()   # E_a[R(a) log pi(a)], expectation weights frozen
    gS, = torch.autograd.grad(surrogate, th)
    assert close(gJ, gS, 1e-6)
    print(f"pg theorem: grad J {gJ.tolist()} == grad of E[R log pi] {gS.tolist()}")
    print("all checks passed")


if __name__ == "__main__":
    main()
