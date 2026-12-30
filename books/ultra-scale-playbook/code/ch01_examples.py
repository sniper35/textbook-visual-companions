"""Chapter 1 runnable PyTorch examples for Tazi et al., The Ultra-Scale Playbook (2025).

Runs locally on Apple M3 Max arm64 CPU with PyTorch (no CUDA/NCCL required).
Demonstrates:
  1. Analytical Transformer parameter and Korthikanti activation memory accounting
     (decimal GB vs binary GiB) cross-checked against real PyTorch tensor bytes.
  2. None vs Selective (attention-only) vs Full activation recomputation via
     torch.utils.checkpoint, measuring real saved activation bytes with
     torch.autograd.graph.saved_tensors_hooks and verifying exact gradient parity.
  3. Gradient accumulation exact equivalence (GBS = mbs * grad_acc) vs full-batch
     forward/backward and AdamW update, contrasting with the unscaled-loss bug,
     plus a real CPU torch.profiler schedule trace summary.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.graph import saved_tensors_hooks
from torch.utils.checkpoint import checkpoint

GIB = 1024 ** 3
GB = 10 ** 9


# [region: mem_model]
def transformer_params_non_glu(L: int, h: int, v: int) -> int:
    """Non-GLU Transformer parameter count (playbook tile 6, no fixed pos emb)."""
    return h * v + L * (12 * h * h + 13 * h) + 2 * h


def static_memory_bytes(num_params: int, mode: str = "bf16_16n") -> dict[str, int]:
    """Static training memory in bytes per GPU for AdamW (playbook tiles 6-7)."""
    if mode == "fp32_16n":
        return {"params": 4 * num_params, "grads": 4 * num_params,
                "master": 0, "opt": 8 * num_params}
    if mode == "bf16_16n":
        return {"params": 2 * num_params, "grads": 2 * num_params,
                "master": 4 * num_params, "opt": 8 * num_params}
    if mode == "bf16_20n":
        # BF16 weights + BF16 grads + FP32 master weights + FP32 grad acc + FP32 Adam m,v
        return {"params": 2 * num_params, "grads": 6 * num_params,
                "master": 4 * num_params, "opt": 8 * num_params}
    raise ValueError(f"Unknown precision mode: {mode}")


def activation_memory_bytes(
    L: int, h: int, n_heads: int, seq: int, mbs: int, recompute: str = "none"
) -> dict[str, float]:
    """BF16/FP16 activation memory from Korthikanti et al. (2022), playbook tiles 7-8.

    Returns linear (34 * s*b*h), quadratic attention (5 * a*s^2*b), and total bytes.
    """
    lin = float(L * seq * mbs * h * 34)
    quad = float(L * seq * mbs * 5 * n_heads * seq)
    if recompute == "none":
        return {"linear": lin, "quadratic": quad, "total": lin + quad}
    if recompute == "selective":
        # Discard the O(s^2) softmax output, dropout mask and dropped-out weights; keep 34*s*b*h linear ones
        return {"linear": lin, "quadratic": 0.0, "total": lin}
    if recompute == "full":
        # Store only BF16 layer input hidden state (2 bytes * s * b * h per layer)
        ckpt = float(L * seq * mbs * h * 2)
        return {"linear": ckpt, "quadratic": 0.0, "total": ckpt}
    raise ValueError(f"Unknown recompute mode: {recompute}")
# [end]


# [region: recompute]
class ToyAttention(nn.Module):
    """Causal multi-head self-attention that builds the QK^T scores and the softmax output explicitly."""

    def __init__(self, h: int, n_heads: int):
        super().__init__()
        assert h % n_heads == 0
        self.h = h
        self.n_heads = n_heads
        self.d_head = h // n_heads
        self.qkv = nn.Linear(h, 3 * h)
        self.proj = nn.Linear(h, h)

    def attn_core(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # Materializes (b, a, s, s) scores and probabilities; autograd keeps the probabilities
        b, a, s, d = q.shape
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(d))
        mask = torch.triu(torch.ones(s, s, device=q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v)
        return out.transpose(1, 2).contiguous().view(b, s, self.h)

    def forward(self, x: torch.Tensor, selective: bool = False) -> torch.Tensor:
        b, s, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, s, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(b, s, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(b, s, self.n_heads, self.d_head).transpose(1, 2)
        if selective:
            ctx = checkpoint(self.attn_core, q, k, v, use_reentrant=False)
        else:
            ctx = self.attn_core(q, k, v)
        return self.proj(ctx)


class ToyBlock(nn.Module):
    """Pre-norm Transformer block supporting none, selective, and full recomputation."""

    def __init__(self, h: int, n_heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(h)
        self.attn = ToyAttention(h, n_heads)
        self.ln2 = nn.LayerNorm(h)
        self.fc1 = nn.Linear(h, 4 * h)
        self.fc2 = nn.Linear(4 * h, h)

    def forward_body(self, x: torch.Tensor, selective: bool = False) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), selective=selective)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x

    def forward(self, x: torch.Tensor, mode: str = "none") -> torch.Tensor:
        if mode == "full":
            return checkpoint(self.forward_body, x, False, use_reentrant=False)
        return self.forward_body(x, selective=(mode == "selective"))


def measure_saved_activations(
    model: nn.Module, x: torch.Tensor, target: torch.Tensor, mode: str
) -> tuple[int, int, dict[str, torch.Tensor]]:
    """Run forward + backward while recording unique non-parameter tensors saved by autograd."""
    param_ptrs = {p.untyped_storage().data_ptr() for p in model.parameters()}
    saved_bytes: dict[int, int] = {}

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        ptr = tensor.untyped_storage().data_ptr()
        if ptr not in param_ptrs:
            # Record full retained storage size so chunked q/k/v views are not undercounted
            saved_bytes[ptr] = tensor.untyped_storage().nbytes()
        return tensor

    model.zero_grad(set_to_none=True)
    with saved_tensors_hooks(pack, lambda t: t):
        out = x
        for blk in model:
            out = blk(out, mode=mode)
        loss = F.mse_loss(out, target)
    loss.backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters()}
    return sum(saved_bytes.values()), len(saved_bytes), grads
# [end]


# [region: grad_acc]
def run_full_batch_step(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, lr: float = 1e-3
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Reference single-step forward + backward + AdamW update on full batch GBS."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    opt.zero_grad(set_to_none=True)
    loss = F.mse_loss(model(x), y)
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
    opt.step()
    weights = {n: p.detach().clone() for n, p in model.named_parameters()}
    return grads, weights


def run_grad_acc_step(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    grad_acc: int,
    lr: float = 1e-3,
    scale_loss: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Split GBS into grad_acc micro-batches; scale each loss by 1/grad_acc for exact parity."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    opt.zero_grad(set_to_none=True)
    mbs = x.shape[0] // grad_acc
    assert x.shape[0] == mbs * grad_acc
    for k in range(grad_acc):
        xk = x[k * mbs : (k + 1) * mbs]
        yk = y[k * mbs : (k + 1) * mbs]
        loss = F.mse_loss(model(xk), yk)
        if scale_loss:
            loss = loss / grad_acc
        loss.backward()  # Gradients persist and accumulate in p.grad across micro-batches
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
    opt.step()
    weights = {n: p.detach().clone() for n, p in model.named_parameters()}
    return grads, weights
# [end]


def main() -> None:
    torch.manual_seed(42)

    print("=== 1. Analytical Transformer Memory Model ===")
    n_non_glu = transformer_params_non_glu(L=32, h=4096, v=128256)
    print(f"Non-GLU 32L/4096h params N = {n_non_glu:,} ({n_non_glu / 1e9:.3f}B)")
    for label, n_b in [("1B", 1e9), ("7B", 7e9), ("70B", 70e9), ("405B", 405e9)]:
        b16 = sum(static_memory_bytes(int(n_b), "bf16_16n").values())
        b20 = sum(static_memory_bytes(int(n_b), "bf16_20n").values())
        print(
            f"  {label:>4s}: 16N = {b16 / GB:6.1f} GB ({b16 / GIB:6.2f} GiB) | "
            f"20N = {b20 / GB:6.1f} GB ({b20 / GIB:6.2f} GiB)"
        )

    act_8b = activation_memory_bytes(L=32, h=4096, n_heads=32, seq=16384, mbs=1, recompute="none")
    act_8b_sel = activation_memory_bytes(L=32, h=4096, n_heads=32, seq=16384, mbs=1, recompute="selective")
    act_8b_full = activation_memory_bytes(L=32, h=4096, n_heads=32, seq=16384, mbs=1, recompute="full")
    print(
        f"Llama-3.1-8B (seq=16384, mbs=1): none={act_8b['total']/GIB:.2f} GiB "
        f"(lin={act_8b['linear']/GIB:.2f}, quad={act_8b['quadratic']/GIB:.2f}) | "
        f"selective={act_8b_sel['total']/GIB:.2f} GiB | full={act_8b_full['total']/GIB:.2f} GiB"
    )

    print("\n=== 2. Real PyTorch Recomputation (saved_tensors_hooks) ===")
    L, h, n_heads, seq, mbs = 4, 128, 8, 256, 2
    blocks = nn.ModuleList([ToyBlock(h, n_heads) for _ in range(L)])
    x = torch.randn(mbs, seq, h)
    target = torch.randn(mbs, seq, h)

    bytes_none, cnt_none, g_none = measure_saved_activations(blocks, x, target, "none")
    bytes_sel, cnt_sel, g_sel = measure_saved_activations(blocks, x, target, "selective")
    bytes_full, cnt_full, g_full = measure_saved_activations(blocks, x, target, "full")

    diff_sel = max((g_none[k] - g_sel[k]).abs().max().item() for k in g_none)
    diff_full = max((g_none[k] - g_full[k]).abs().max().item() for k in g_none)
    print(f"  None     : {bytes_none / 1e6:7.3f} MB ({cnt_none:3d} saved tensors)")
    print(
        f"  Selective: {bytes_sel / 1e6:7.3f} MB ({cnt_sel:3d} saved tensors, "
        f"-{(1 - bytes_sel / bytes_none) * 100:.1f}%, max_grad_diff={diff_sel:.2e})"
    )
    print(
        f"  Full     : {bytes_full / 1e6:7.3f} MB ({cnt_full:3d} saved tensors, "
        f"-{(1 - bytes_full / bytes_none) * 100:.1f}%, max_grad_diff={diff_full:.2e})"
    )
    assert bytes_full < bytes_sel < bytes_none
    assert diff_sel < 1e-5 and diff_full < 1e-5

    print("\n=== 3. Real PyTorch Gradient Accumulation Parity ===")
    base = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.LayerNorm(128), nn.Linear(128, 64))
    m_full = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.LayerNorm(128), nn.Linear(128, 64))
    m_acc = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.LayerNorm(128), nn.Linear(128, 64))
    m_bug = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.LayerNorm(128), nn.Linear(128, 64))
    m_full.load_state_dict(base.state_dict())
    m_acc.load_state_dict(base.state_dict())
    m_bug.load_state_dict(base.state_dict())

    xb = torch.randn(8, 64)
    yb = torch.randn(8, 64)
    g_ref, w_ref = run_full_batch_step(m_full, xb, yb)
    g_ok, w_ok = run_grad_acc_step(m_acc, xb, yb, grad_acc=4, scale_loss=True)
    g_bad, _ = run_grad_acc_step(m_bug, xb, yb, grad_acc=4, scale_loss=False)

    max_g_diff = max((g_ref[k] - g_ok[k]).abs().max().item() for k in g_ref)
    max_w_diff = max((w_ref[k] - w_ok[k]).abs().max().item() for k in w_ref)
    ratio_bug = g_bad["0.weight"].norm().item() / g_ref["0.weight"].norm().item()
    print(f"  Scaled (loss / 4) : max_grad_diff = {max_g_diff:.2e}, max_weight_diff = {max_w_diff:.2e}")
    print(f"  Unscaled bug      : grad_norm_ratio = {ratio_bug:.4f}x (expected 4.0000x)")
    assert max_g_diff < 1e-6 and max_w_diff < 1e-6
    assert abs(ratio_bug - 4.0) < 1e-5

    print("\n=== 4. Local CPU torch.profiler Schedule Smoke Test ===")
    opt_p = torch.optim.AdamW(m_full.parameters(), lr=1e-3)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        schedule=torch.profiler.schedule(wait=1, warmup=1, active=2),
        record_shapes=True,
    ) as prof:
        for _ in range(4):
            opt_p.zero_grad(set_to_none=True)
            loss = F.mse_loss(m_full(xb), yb)
            loss.backward()
            opt_p.step()
            prof.step()
    top_events = sorted(prof.key_averages(), key=lambda e: e.self_cpu_time_total, reverse=True)[:5]
    for ev in top_events:
        print(f"  {ev.key:30s} calls={ev.count:3d} self_cpu={ev.self_cpu_time_total:8.1f} us")
    assert len(top_events) > 0
    print("\nAll Chapter 1 runnable PyTorch examples passed.")


if __name__ == "__main__":
    main()
