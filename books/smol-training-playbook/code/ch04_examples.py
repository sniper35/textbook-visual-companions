#!/usr/bin/env python3
"""Runnable implementation examples for The Smol Training Playbook, Ch 4 (pp. 80-94).

Covers:
  1. AdamW (decoupled weight decay, zero on embeddings) vs Muon (5-step quintic Newton-Schulz).
  2. Learning rate schedules: Cosine, Multi-Step, DeepSeek-V3 hybrid, and reusable WSD branches.
  3. Mini-batch gradient covariance Cov(g_B) = Sigma / B and sqrt(k) LR scaling.
  4. Compute budget C = 6ND, Hoffmann et al. (2022) loss, and lifecycle FLOPs 6ND + 2NI.

Runs locally on CPU via `.venv/bin/python books/smol-training-playbook/code/ch04_examples.py`.
No GPU or remote box required.
"""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn


# [region: adamw_muon]
def newton_schulz_5(
    G: torch.Tensor,
    steps: int = 5,
    a: float = 3.4445,
    b: float = -4.7750,
    c: float = 2.0315,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Approximate the polar factor UV^T of a 2D matrix G via 5 quintic iterations.

    Coefficients (a, b, c) are Keller Jordan's Muon tuning, which push singular values
    into a band around 1 instead of iterating to machine-precision orthogonality.
    """
    assert G.ndim == 2, f"expected 2D matrix, got shape {tuple(G.shape)}"
    X = G.to(torch.float32)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    # Frobenius norm upper-bounds the spectral norm so every singular value lies in [0, 1].
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T          # (r, r) where r = min(rows, cols)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transposed else X


@torch.no_grad()
def adamw_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    step: int,
    lr: float = 2e-4,
    beta1: float = 0.9,
    beta2: float = 0.95,
    wd: float = 0.1,
    eps: float = 1e-8,
) -> None:
    """In-place decoupled AdamW update (set wd=0.0 on embeddings and RMSNorm gains)."""
    if wd != 0.0:
        param.mul_(1.0 - lr * wd)
    m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
    m_hat = m / (1.0 - beta1 ** step)
    v_hat = v / (1.0 - beta2 ** step)
    param.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)


@torch.no_grad()
def muon_step(
    weight: torch.Tensor,
    grad: torch.Tensor,
    buf: torch.Tensor,
    lr: float = 0.02,
    momentum: float = 0.95,
    nesterov: bool = True,
    wd: float = 0.0,
) -> torch.Tensor:
    """In-place Muon update for a 2D hidden weight matrix, returning its orthogonal step.

    Adds practical Nesterov momentum (`nesterov=True`) and aspect-ratio scaling
    `sqrt(max(1, rows / cols))` beyond the simplified four-line equation on p. 81.
    """
    if wd != 0.0:
        weight.mul_(1.0 - lr * wd)
    buf.mul_(momentum).add_(grad)
    update_in = grad + momentum * buf if nesterov else buf
    ortho = newton_schulz_5(update_in, steps=5)
    scale = math.sqrt(max(1.0, weight.shape[0] / weight.shape[1]))
    weight.add_(ortho, alpha=-lr * scale)
    return ortho
# [end]


# [region: lr_schedules]
def lr_at_step(
    step: int,
    total_steps: int,
    peak_lr: float,
    kind: str,
    warmup_steps: int = 2000,
    min_ratio: float = 0.1,
    decay_frac: float = 0.1,
) -> float:
    """Return learning rate at 0-indexed `step` for LLM pretraining schedules (pp. 82-86)."""
    if step < warmup_steps:
        return peak_lr * (step / max(1, warmup_steps))
    if kind == "cosine":
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        prog = min(1.0, max(0.0, prog))
        return peak_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog)))
    if kind == "multistep_80_10_10":
        # DeepSeek-LLM baseline: 80% stable, drop x0.316 at 80%, x0.10 at 90%.
        frac = step / total_steps
        if frac < 0.80:
            return peak_lr
        return peak_lr * (0.316 if frac < 0.90 else 0.10)
    if kind == "deepseek_v2":
        frac = step / total_steps
        if frac < 0.60:
            return peak_lr
        return peak_lr * (0.316 if frac < 0.90 else 0.10)
    if kind == "deepseek_v3":
        # Constant to 67%, cosine to 0.10 at 97%, flat until 99%, then a sharp drop to 0.033.
        frac = step / total_steps
        if frac < 0.67:
            return peak_lr
        if frac < 0.97:
            u = (frac - 0.67) / 0.30
            return peak_lr * (0.10 + 0.5 * 0.90 * (1.0 + math.cos(math.pi * u)))
        return peak_lr * (0.10 if frac < 0.99 else 0.033)
    if kind == "wsd":
        decay_start = total_steps * (1.0 - decay_frac)
        if step < decay_start:
            return peak_lr
        u = min(1.0, max(0.0, (step - decay_start) / max(1.0, total_steps - decay_start)))
        return peak_lr * (1.0 - u)
    raise ValueError(f"unknown schedule kind: {kind}")


def wsd_branch_tokens(targets_b: list[float], decay_frac: float) -> dict[str, float]:
    """Compare token cost of WSD decay branches from one trunk vs separate Cosine runs."""
    sorted_t = sorted(targets_b)
    trunk = sorted_t[-1] * (1.0 - decay_frac)
    decays = sum(t * decay_frac for t in sorted_t)
    wsd_total = trunk + decays
    cosine_total = sum(sorted_t)
    return {
        "trunk_b": trunk,
        "decays_b": decays,
        "wsd_total_b": wsd_total,
        "cosine_total_b": cosine_total,
        "saved_pct": 100.0 * (1.0 - wsd_total / cosine_total),
    }
# [end]


# [region: batch_variance]
def simulate_batch_variance(
    batch_sizes: tuple[int, ...] = (1, 4, 16, 64),
    n_draws: int = 8000,
    lr0: float = 0.01,
    seed: int = 42,
) -> list[dict[str, float]]:
    """Verify Cov(g_B) = Sigma / B and constant update variance under eta = sqrt(k) * eta0."""
    rng = np.random.default_rng(seed)
    true_g = np.array([1.2, -0.6])
    cov = np.array([[2.5, 0.9], [0.9, 1.5]])
    chol = np.linalg.cholesky(cov)
    b0 = batch_sizes[0]
    rows = []
    for B in batch_sizes:
        # Draw n_draws independent mini-batch means of size B.
        z = rng.standard_normal((n_draws, B, 2))
        grads = true_g + (z @ chol.T)
        g_bar = grads.mean(axis=1)               # (n_draws, 2)
        k = B / b0
        lr_sqrt = lr0 * math.sqrt(k)
        lr_lin = lr0 * k
        rows.append({
            "B": B,
            "k": k,
            "grad_trace_emp": float(np.trace(np.cov(g_bar.T))),
            "grad_trace_th": float(np.trace(cov) / B),
            "dw_trace_const": float(np.trace(np.cov((-lr0 * g_bar).T))),
            "dw_trace_sqrt": float(np.trace(np.cov((-lr_sqrt * g_bar).T))),
            "dw_trace_lin": float(np.trace(np.cov((-lr_lin * g_bar).T))),
            "mean_step_sqrt": float(np.linalg.norm(-lr_sqrt * g_bar.mean(axis=0))),
        })
    return rows
# [end]


# [region: scaling_lifecycle]
# Hoffmann et al. (2022) Approach 3 parametric loss coefficients (rounded published fit).
CHIN_E, CHIN_A, CHIN_ALPHA, CHIN_B, CHIN_BETA = 1.69, 406.4, 0.34, 410.7, 0.28


def chinchilla_loss(N: float, D: float) -> float:
    """Predicted pretraining cross-entropy loss L(N, D) = E + A/N^alpha + B/D^beta."""
    return CHIN_E + CHIN_A / (N ** CHIN_ALPHA) + CHIN_B / (D ** CHIN_BETA)


def training_flops(N: float, D: float) -> float:
    """Standard Transformer pretraining compute estimate C = 6ND (p. 91)."""
    return 6.0 * N * D


def lifecycle_flops(N: float, D: float, I: float) -> float:
    """Total training + inference FLOPs: 6ND + 2NI (Sardana et al., 2023/2024)."""
    return 6.0 * N * D + 2.0 * N * I


def solve_chinchilla_for_loss(target_loss: float, ratio: float = 20.0) -> tuple[float, float]:
    """Find (N, D) with D = ratio * N achieving target_loss via bisection on log10(N)."""
    lo, hi = 6.0, 14.0  # 1e6 to 1e14 parameters
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        n_val = 10.0 ** mid
        if chinchilla_loss(n_val, ratio * n_val) > target_loss:
            lo = mid
        else:
            hi = mid
    n_opt = 10.0 ** (0.5 * (lo + hi))
    return n_opt, ratio * n_opt


def optimal_overtraining_for_loss(target_loss: float, I: float) -> dict[str, float]:
    """Minimize 6ND + 2NI subject to L(N, D) = target_loss over excess-loss share f in [0.02, 0.98]."""
    gap = target_loss - CHIN_E
    best = None
    # Parameterize fraction f in (0, 1) of excess loss assigned to N: A/N^a = f*gap, B/D^b = (1-f)*gap.
    # Matches the exact 4,000-point grid used in assets/ch04-widgets.js.
    for f in np.linspace(0.02, 0.98, 4000):
        N = (CHIN_A / (f * gap)) ** (1.0 / CHIN_ALPHA)
        D = (CHIN_B / ((1.0 - f) * gap)) ** (1.0 / CHIN_BETA)
        tot = lifecycle_flops(N, D, I)
        if best is None or tot < best["total_flops"]:
            best = {
                "N": float(N),
                "D": float(D),
                "ratio": float(D / N),
                "train_flops": float(training_flops(N, D)),
                "inf_flops": float(2.0 * N * I),
                "total_flops": float(tot),
            }
    return best
# [end]


def main() -> None:
    torch.manual_seed(0)
    # 1. Verify Newton-Schulz singular-value compression on a 64x48 matrix with sharp decay.
    u, _ = torch.linalg.qr(torch.randn(64, 48))
    v, _ = torch.linalg.qr(torch.randn(48, 48))
    spec = torch.logspace(0.0, -2.0, 48)
    G = u @ torch.diag(spec) @ v.T
    O = newton_schulz_5(G, steps=5)
    sv_out = torch.linalg.svdvals(O)
    assert 0.60 < sv_out.min().item() and sv_out.max().item() < 1.25

    # Compare AdamW (wd=0 on embedding) vs Muon step on a tiny linear layer.
    layer = nn.Linear(48, 64, bias=False)
    m = torch.zeros_like(layer.weight)
    vv = torch.zeros_like(layer.weight)
    adamw_step(layer.weight, G, m, vv, step=1, lr=2e-4, wd=0.1)
    buf = torch.zeros_like(layer.weight)
    ortho = muon_step(layer.weight, G, buf, lr=0.02)
    assert torch.isfinite(ortho).all()

    print(f"[adamw_muon] NS5 sv_in=[{spec.min():.4f}, {spec.max():.4f}] -> "
          f"sv_out=[{sv_out.min():.4f}, {sv_out.max():.4f}] (ratio {spec.max()/spec.min():.0f}x -> "
          f"{sv_out.max()/sv_out.min():.2f}x)")

    # 2. Schedule averages on 30k steps (warmup=2k) and WSD branch savings.
    T = 30000
    for kind, df in [("cosine", 0.0), ("multistep_80_10_10", 0.0), ("deepseek_v2", 0.0),
                     ("deepseek_v3", 0.0), ("wsd", 0.10), ("wsd", 0.20)]:
        mean_r = sum(lr_at_step(s, T, 1.0, kind, warmup_steps=2000, decay_frac=df) for s in range(T)) / T
        print(f"[schedule] {kind:18s} decay={df:.2f} mean_lr/peak={mean_r:.4f}")
    br = wsd_branch_tokens([100.0, 200.0, 300.0], 0.10)
    print(f"[wsd_branch] 100/200/300B (10% decay): WSD={br['wsd_total_b']:.1f}B vs "
          f"Cosine={br['cosine_total_b']:.1f}B (saved {br['saved_pct']:.1f}%)")

    # 3. Batch-size variance simulation.
    rows = simulate_batch_variance()
    base_var = rows[0]["dw_trace_sqrt"]
    for r in rows:
        rel_err = abs(r["grad_trace_emp"] - r["grad_trace_th"]) / r["grad_trace_th"]
        assert rel_err < 0.06, f"variance mismatch at B={r['B']}: {rel_err}"
    print(f"[batch_var] B=64 grad_trace emp={rows[-1]['grad_trace_emp']:.5f} vs th={rows[-1]['grad_trace_th']:.5f}; "
          f"dw_trace sqrt={rows[-1]['dw_trace_sqrt']:.5f} vs base={base_var:.5f} "
          f"(ratio={rows[-1]['dw_trace_sqrt']/base_var:.3f})")

    # 4. Compute and SmolLM3 sizing + lifecycle check.
    c_smol = training_flops(3e9, 11e12)
    assert abs(c_smol - 1.98e23) < 1e18
    l_smol = chinchilla_loss(3e9, 11e12)
    n_ch, d_ch = solve_chinchilla_for_loss(l_smol, ratio=20.0)
    opt_100t = optimal_overtraining_for_loss(l_smol, I=100e12)
    print(f"[scaling] SmolLM3 3B x 11T: C={c_smol:.3e} FLOPs, L_pred={l_smol:.4f}; "
          f"Chinchilla eq-loss: {n_ch/1e9:.2f}B x {d_ch/1e9:.1f}B; "
          f"opt at I=100T: ratio={opt_100t['ratio']:.0f} tok/param")
    print("ALL CH04 EXAMPLES SELF-TESTS PASSED")


if __name__ == "__main__":
    main()
