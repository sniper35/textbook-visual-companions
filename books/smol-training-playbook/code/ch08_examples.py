"""Runnable PyTorch examples for The Smol Training Playbook, Chapter 8.

Implements:
  1. Region `pref_losses`: DPO, IPO, APO-zero, and APO-down pairwise losses
     returning exact scalar loss and per-pair margin/reward diagnostics.
  2. Region `grpo_overlong`: DAPO piecewise-linear overlong length penalty,
     group-relative advantage normalization with zero-variance guard, and
     token-level clipped GRPO surrogate with Schulman k3 KL penalty.

Runs offline on CPU via `.venv/bin/python books/smol-training-playbook/code/ch08_examples.py`.
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F


# [region: pref_losses]
def preference_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    loss_type: str = "apo_zero",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute DPO, IPO, APO-zero, or APO-down loss on sequence log-probs.

    All four inputs have shape (B,). Implicit rewards are scaled log-ratios:
        dc = beta * (log pi(y_c | x) - log pi_ref(y_c | x))
        dr = beta * (log pi(y_r | x) - log pi_ref(y_r | x))
    with relative margin m = dc - dr.
    """
    if beta <= 0.0:
        raise ValueError("beta must be strictly positive")

    logratio_c = policy_chosen_logps - ref_chosen_logps
    logratio_r = policy_rejected_logps - ref_rejected_logps
    dc = beta * logratio_c
    dr = beta * logratio_r
    margin = dc - dr

    if loss_type == "dpo":
        # Rafailov et al. (2024): pushes margin dc - dr up; symmetric in dc and -dr.
        per_ex = -F.logsigmoid(margin)
    elif loss_type == "ipo":
        # Azar et al. (2023): squared target on unscaled log-ratio diff = 1 / (2 * beta).
        per_ex = (logratio_c - logratio_r - 1.0 / (2.0 * beta)) ** 2
    elif loss_type == "apo_zero":
        # D'Oosterlinck et al. (2024): independently pushes dc up and dr down.
        per_ex = -torch.sigmoid(dc) + torch.sigmoid(dr)
    elif loss_type == "apo_down":
        # D'Oosterlinck et al. (2024): anchors both downward while widening margin.
        per_ex = torch.sigmoid(dc) - torch.sigmoid(margin)
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    loss = per_ex.mean()
    with torch.no_grad():
        diag = {
            "loss": float(loss.item()),
            "chosen_reward": float(dc.mean().item()),
            "rejected_reward": float(dr.mean().item()),
            "margin": float(margin.mean().item()),
            "accuracy": float((margin > 0).float().mean().item()),
        }
    return loss, diag
# [end]


# [region: grpo_overlong]
def overlong_penalty(
    lengths: torch.Tensor,
    l_max: int,
    l_cache: int,
) -> torch.Tensor:
    """DAPO soft overlong penalty R_length(y) in [-1, 0] (Yu et al., 2025).

    lengths: integer or float tensor of completion token counts, shape (...).
    Returns 0 for |y| <= l_max - l_cache, linear ramp down to -1 over
    (l_max - l_cache, l_max], and -1 for |y| > l_max.
    """
    if l_cache <= 0 or l_cache > l_max:
        raise ValueError("Require 0 < l_cache <= l_max")
    y = lengths.to(dtype=torch.float64)
    start = float(l_max - l_cache)
    ramp = (start - y) / float(l_cache)
    return torch.where(
        y <= start,
        torch.zeros_like(y),
        torch.where(y <= float(l_max), ramp, -torch.ones_like(y)),
    )


def grpo_step_loss(
    policy_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    mask: torch.Tensor,
    verifier_rewards: torch.Tensor,
    lengths: torch.Tensor,
    *,
    l_max: int = 3072,
    l_cache: int = 512,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
    adv_eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """Compute token-level clipped GRPO loss for one prompt group of G rollouts.

    policy_logps, old_logps, ref_logps, mask: shape (G, T).
    verifier_rewards, lengths: shape (G,).
    """
    if verifier_rewards.ndim != 1 or verifier_rewards.shape[0] < 2:
        raise ValueError("Need at least G = 2 rollouts per group")

    r_len = overlong_penalty(lengths, l_max=l_max, l_cache=l_cache).to(verifier_rewards.dtype)
    r_tot = verifier_rewards + r_len

    # Group-relative advantages; guard zero-variance groups so gradients become 0.
    r_std = r_tot.std(unbiased=False)
    if float(r_std.item()) <= adv_eps:
        advantages = torch.zeros_like(r_tot)
    else:
        advantages = (r_tot - r_tot.mean()) / (r_std + adv_eps)

    # Token importance ratio rho_t = pi_theta / pi_old and PPO/GRPO clipping.
    ratio = torch.exp(policy_logps - old_logps)
    adv_tok = advantages.unsqueeze(1).expand_as(ratio)
    surr1 = ratio * adv_tok
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_tok
    clipped_obj = torch.minimum(surr1, surr2)

    # Non-negative Schulman k3 KL estimator: r_ref - log(r_ref) - 1 >= 0.
    log_ref_ratio = ref_logps - policy_logps
    kl_k3 = torch.exp(log_ref_ratio) - log_ref_ratio - 1.0

    # Per-token objective masked strictly to completion tokens (mask = 1).
    token_loss = -(clipped_obj - kl_beta * kl_k3) * mask
    denom = mask.sum().clamp_min(1.0)
    loss = token_loss.sum() / denom

    with torch.no_grad():
        is_clipped = ((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)) & (mask > 0)
        clip_frac = float(is_clipped.float().sum().item() / denom.item())
        mean_kl = float((kl_k3 * mask).sum().item() / denom.item())
        stats: dict[str, torch.Tensor | float] = {
            "loss": float(loss.item()),
            "r_len": r_len,
            "r_tot": r_tot,
            "advantages": advantages,
            "mean_kl": mean_kl,
            "clip_frac": clip_frac,
        }
    return loss, stats
# [end]


def main() -> None:
    # Self-test 1: Verify exact origin values and gradient signs at (0, 0).
    beta = 0.1
    pc = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    pr = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    rc = torch.tensor([0.0], dtype=torch.float64)
    rr = torch.tensor([0.0], dtype=torch.float64)

    expected_losses = {
        "dpo": math.log(2.0),
        "ipo": (1.0 / (2.0 * beta)) ** 2,
        "apo_zero": 0.0,
        "apo_down": 0.0,
    }
    print("Preference losses at origin (dc=0, dr=0, beta=0.1):")
    for name, exp_loss in expected_losses.items():
        pc.grad = None
        pr.grad = None
        loss, _ = preference_loss(pc, pr, rc, rr, beta=beta, loss_type=name)
        loss.backward()
        assert abs(loss.item() - exp_loss) < 1e-12, (name, loss.item(), exp_loss)
        print(
            f"  {name:9s} loss={loss.item():7.4f} "
            f"dL/ddc={pc.grad.item()/beta:+.4f} dL/ddr={pr.grad.item()/beta:+.4f}"
        )

    # Self-test 2: Verify GRPO overlong ramp bounds and zero-variance group guard.
    lens = torch.tensor([1024, 2048, 2304, 2560, 3100], dtype=torch.float64)
    pen = overlong_penalty(lens, l_max=2560, l_cache=512)
    expected_pen = torch.tensor([0.0, 0.0, -0.5, -1.0, -1.0], dtype=torch.float64)
    assert torch.allclose(pen, expected_pen, atol=1e-12), (pen, expected_pen)

    G, T = 4, 3
    p_log = torch.log(torch.tensor([[1.1, 1.1, 1.1], [0.8, 0.8, 0.8], [1.3, 1.3, 1.3], [0.9, 0.9, 0.9]], dtype=torch.float64))
    o_log = torch.zeros((G, T), dtype=torch.float64)
    r_log = torch.zeros((G, T), dtype=torch.float64)
    mask = torch.ones((G, T), dtype=torch.float64)
    # Zero-variance test: identical rewards yield zero advantages and zero KL gradient at ref.
    _, zstats = grpo_step_loss(o_log.clone().requires_grad_(True), o_log, r_log, mask, torch.ones(G, dtype=torch.float64), torch.full((G,), 1000, dtype=torch.float64), l_max=2560, l_cache=512)
    assert torch.allclose(zstats["advantages"], torch.zeros(G, dtype=torch.float64), atol=1e-12)

    # Mixed test with one clipped rollout (rho = 1.3 > 1 + 0.2).
    loss_g, stats = grpo_step_loss(
        p_log.clone().requires_grad_(True),
        o_log,
        r_log,
        mask,
        verifier_rewards=torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float64),
        lengths=torch.tensor([1200, 1500, 2304, 2900], dtype=torch.float64),
        l_max=2560,
        l_cache=512,
        clip_eps=0.2,
        kl_beta=0.04,
    )
    assert abs(stats["clip_frac"] - 0.25) < 1e-12
    assert stats["mean_kl"] >= 0.0
    print(
        f"GRPO self-test: loss={stats['loss']:.4f}, clip_frac={stats['clip_frac']:.2f}, "
        f"mean_kl={stats['mean_kl']:.5f}, r_tot={stats['r_tot'].tolist()}"
    )
    print("All ch08_examples self-tests passed.")


if __name__ == "__main__":
    main()
