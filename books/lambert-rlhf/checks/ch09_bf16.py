#!/usr/bin/env python3
"""Chapter 9: does plain Adam at lr 5e-6 move bfloat16 weights? (the SFT step of the book's rejection_sampling/train.py)

    uv run --no-project --with torch python books/lambert-rlhf/checks/ch09_bf16.py > books/lambert-rlhf/data/ch09-bf16-2026-11-29.txt

A 1,000 x 1,000 weight matrix drawn at the scale of a transformer's weights (standard deviation 0.02), ten Adam steps
on random gradients, in bfloat16 and in float32. Prediction before running: Adam's first steps move each weight by
about lr = 5e-6; the spacing of bfloat16 numbers near 0.02 is 2^-6 * 2^-7 = 1.2e-4, so an update rounds away unless
the weight is small enough that its half-spacing is below lr: |w| under about lr * 2^8 to lr * 2^9 (1.3e-3 to 2.6e-3),
which is 5% to 10% of N(0, 0.02^2) draws.
The measurement on the real Qwen3-0.6B run is in data/ch09-rs-2026-11-29.txt (Experiment 2).
"""
import math

import torch

torch.manual_seed(0)
print(f"# checks/ch09_bf16.py (torch {torch.__version__})")
lo, hi = (math.erf(5e-6 * 2 ** e / (0.02 * math.sqrt(2))) for e in (8, 9))
print(f"predicted share of bf16 weights that can move at lr 5e-6: between {lo:.3f} and {hi:.3f}")
for lr in (5e-6, 5e-5):
    for dt in (torch.bfloat16, torch.float32):
        w = (torch.randn(1000, 1000) * 0.02).to(dt).requires_grad_()
        w0 = w.detach().clone()
        opt = torch.optim.Adam([w], lr=lr)
        for _ in range(10):
            opt.zero_grad()
            (w.float() * torch.randn(1000, 1000)).sum().backward()
            opt.step()
        changed = (w.detach() != w0).float().mean().item()
        moved = (w.detach().float() - w0.float()).abs().mean().item()
        print(f"lr {lr:.0e}  {str(dt):15s}: entries changed after 10 Adam steps {changed:.4f}, mean |dw| {moved:.2e}")
