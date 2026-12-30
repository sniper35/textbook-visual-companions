"""Runnable PyTorch and NumPy examples for The Smol Training Playbook, Chapter 2.

Covers dense architecture primitives from Allal et al. (Hugging Face, Oct. 2025), pp. 21-54:
  1. kv_cache:  Exact MHA, MQA, GQA, and MLA per-token and total KV-cache sizing plus GQA module
  2. doc_mask:  Intra-document block-diagonal causal mask and leakage invariance test
  3. rope_mla:  RoPE rotation, shift invariance, YaRN frequency ramp, and MLA projection absorption
  4. stability: Auxiliary Z-loss gradient, logit-shift invariance, and RMSNorm Jacobian scaling

Runs on CPU in `.venv/bin/python` (Apple M3 Max arm64 disclosed; SmolLM3 used 384 H100 GPUs).
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# [region: kv_cache]
def kv_cache_params_per_token(kind: str, n_layers: int, d_head: int,
                              n_q_heads: int, n_kv_heads: int | None = None,
                              mla_factor: float = 4.5) -> float:
    """Per-token KV-cache parameter count (keys plus values, or latent) across all layers."""
    if n_layers <= 0 or d_head <= 0 or n_q_heads <= 0:
        raise ValueError("n_layers, d_head, and n_q_heads must be positive.")
    if kind == "mha":
        return 2.0 * n_q_heads * n_layers * d_head
    if kind == "mqa":
        return 2.0 * 1.0 * n_layers * d_head
    if kind == "gqa":
        g = n_kv_heads if n_kv_heads is not None else 4
        if g <= 0 or g > n_q_heads or n_q_heads % g != 0:
            raise ValueError("n_kv_heads must be in [1, n_q_heads] and divide n_q_heads.")
        return 2.0 * g * n_layers * d_head
    if kind == "mla":
        if mla_factor <= 0:
            raise ValueError("mla_factor must be positive.")
        # DeepSeek-V2: d_c = 4 * d_head latent + d_rope = 0.5 * d_head decoupled key.
        return mla_factor * n_layers * d_head
    raise ValueError(f"Unknown attention kind: {kind}")


def kv_cache_gib(kind: str, batch: int, seq_len: int, bytes_per_elem: float,
                 n_layers: int, d_head: int, n_q_heads: int,
                 n_kv_heads: int | None = None, mla_factor: float = 4.5) -> float:
    """Total KV-cache memory in binary GiB (2**30 bytes)."""
    if batch <= 0 or seq_len <= 0 or bytes_per_elem <= 0:
        raise ValueError("batch, seq_len, and bytes_per_elem must be positive.")
    per_tok = kv_cache_params_per_token(
        kind, n_layers, d_head, n_q_heads, n_kv_heads=n_kv_heads, mla_factor=mla_factor
    )
    return batch * seq_len * bytes_per_elem * per_tok / (1024 ** 3)


class GroupedQueryAttention(nn.Module):
    """Minimal GQA projection block illustrating KV-head parameter and cache reduction."""

    def __init__(self, d_model: int, n_q_heads: int, n_kv_heads: int):
        super().__init__()
        if d_model <= 0 or n_q_heads <= 0 or n_kv_heads <= 0:
            raise ValueError("d_model, n_q_heads, and n_kv_heads must be positive.")
        if n_kv_heads > n_q_heads or d_model % n_q_heads != 0 or n_q_heads % n_kv_heads != 0:
            raise ValueError("Incompatible head counts for d_model.")
        self.n_q = n_q_heads
        self.n_kv = n_kv_heads
        self.group = n_q_heads // n_kv_heads
        self.d_head = d_model // n_q_heads
        self.wq = nn.Linear(d_model, n_q_heads * self.d_head, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.wo = nn.Linear(n_q_heads * self.d_head, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [B, S, d_model] -> returns (out, k_cache, v_cache) with cache [B, n_kv, S, d_head]
        bsz, seq, _ = x.shape
        q = self.wq(x).view(bsz, seq, self.n_q, self.d_head).transpose(1, 2)
        k_cache = self.wk(x).view(bsz, seq, self.n_kv, self.d_head).transpose(1, 2)
        v_cache = self.wv(x).view(bsz, seq, self.n_kv, self.d_head).transpose(1, 2)
        # Expand only during matmul; only k_cache and v_cache stay stored in memory.
        k = k_cache.repeat_interleave(self.group, dim=1)
        v = v_cache.repeat_interleave(self.group, dim=1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        mask = torch.triu(torch.ones(seq, seq, device=x.device, dtype=torch.bool), 1)
        scores = scores.masked_fill(mask, float("-inf"))
        out = (F.softmax(scores, dim=-1) @ v).transpose(1, 2).contiguous()
        return self.wo(out.view(bsz, seq, self.n_q * self.d_head)), k_cache, v_cache
# [end]


# [region: doc_mask]
def build_intra_doc_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """Boolean mask [S, S] where True means query i may attend to key j (same doc, j <= i).

    Assumes doc_ids assigns a unique ID per contiguous document in the packed sequence.
    """
    seq = doc_ids.shape[0]
    causal = torch.tril(torch.ones(seq, seq, dtype=torch.bool, device=doc_ids.device))
    same_doc = doc_ids[:, None] == doc_ids[None, :]
    return causal & same_doc


def masked_attention_output(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                            allow_mask: torch.Tensor) -> torch.Tensor:
    """Single-head scaled dot-product attention with boolean allow mask [S, S]."""
    d_head = q.shape[-1]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_head)
    scores = scores.masked_fill(~allow_mask, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    return weights @ v


def doc_leakage_experiment(doc_lengths: list[int], d_head: int = 32,
                           seed: int = 7) -> dict[str, float]:
    """Compare naive causal masking vs intra-document masking under Doc 0 perturbation."""
    if len(doc_lengths) < 2 or any(ln <= 0 for ln in doc_lengths):
        raise ValueError("Provide at least two positive document lengths.")
    torch.manual_seed(seed)
    doc_ids = torch.cat([
        torch.full((ln,), idx, dtype=torch.long) for idx, ln in enumerate(doc_lengths)
    ])
    seq = doc_ids.shape[0]
    causal = torch.tril(torch.ones(seq, seq, dtype=torch.bool))
    intra = build_intra_doc_mask(doc_ids)

    q = torch.randn(seq, d_head, dtype=torch.float64)
    k = torch.randn(seq, d_head, dtype=torch.float64)
    v = torch.randn(seq, d_head, dtype=torch.float64)
    q_alt, k_alt, v_alt = q.clone(), k.clone(), v.clone()
    d0 = doc_lengths[0]
    k_alt[:d0] += 3.0 * torch.randn(d0, d_head, dtype=torch.float64)
    v_alt[:d0] += 3.0 * torch.randn(d0, d_head, dtype=torch.float64)

    out_c0 = masked_attention_output(q, k, v, causal)
    out_c1 = masked_attention_output(q_alt, k_alt, v_alt, causal)
    out_i0 = masked_attention_output(q, k, v, intra)
    out_i1 = masked_attention_output(q_alt, k_alt, v_alt, intra)

    cross_pairs = int((causal & ~intra).sum().item())
    total_causal = int(causal.sum().item())
    later = doc_ids > 0
    return {
        "total_causal": float(total_causal),
        "intra_pairs": float(intra.sum().item()),
        "cross_pairs": float(cross_pairs),
        "cross_frac": cross_pairs / total_causal,
        "causal_later_diff": float((out_c1[later] - out_c0[later]).abs().max().item()),
        "intra_later_diff": float((out_i1[later] - out_i0[later]).abs().max().item()),
    }
# [end]


# [region: rope_mla]
def rope_inv_freqs(d_head: int, base: float = 10000.0) -> np.ndarray:
    """Inverse angular frequencies omega_k = base**(-k / (d_head / 2)), k = 0..d_head/2-1."""
    half = d_head // 2
    k = np.arange(half, dtype=np.float64)
    return base ** (-k / half)


def apply_rope(x: np.ndarray, pos: int, base: float = 10000.0) -> np.ndarray:
    """Rotate adjacent coordinate pairs (x[2k], x[2k+1]) by angle pos * omega_k."""
    d_head = x.shape[-1]
    omega = rope_inv_freqs(d_head, base)
    theta = pos * omega
    c, s = np.cos(theta), np.sin(theta)
    out = np.empty_like(x, dtype=np.float64)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out[..., 0::2] = x0 * c - x1 * s
    out[..., 1::2] = x0 * s + x1 * c
    return out


def rope_pair_dot_exact(x: np.ndarray, y: np.ndarray, m: int, n: int,
                        base: float = 10000.0) -> tuple[float, float]:
    """Compare full inner product (with sine cross-term) vs cosine-only truncation."""
    omega = rope_inv_freqs(x.shape[-1], base)
    dtheta = (m - n) * omega
    x0, x1 = x[0::2], x[1::2]
    y0, y1 = y[0::2], y[1::2]
    cos_part = float(np.sum((x0 * y0 + x1 * y1) * np.cos(dtheta)))
    # Sign follows <R(m w) x, R(n w) y> = <x, R((n - m) w) y>.
    sin_part = float(np.sum((x0 * y1 - x1 * y0) * np.sin(dtheta)))
    return cos_part + sin_part, cos_part


def yarn_effective_freqs(d_head: int, base: float, scale: float,
                         orig_ctx: int, beta_low: float = 1.0,
                         beta_high: float = 32.0) -> np.ndarray:
    """YaRN ramp blending linear interpolation (low freq) and extrapolation (high freq)."""
    omega = rope_inv_freqs(d_head, base)
    wavelength = 2.0 * math.pi / omega
    rotations = orig_ctx / wavelength  # number of full turns inside orig_ctx
    gamma = np.clip((rotations - beta_low) / (beta_high - beta_low), 0.0, 1.0)
    # gamma = 1 (high freq) keeps omega; gamma = 0 (low freq) divides by scale.
    return gamma * omega + (1.0 - gamma) * (omega / scale)


def mla_absorption_residual(seed: int = 11, d_model: int = 64, d_c: int = 16,
                            d_nope: int = 24, d_rope: int = 8) -> dict[str, float]:
    """Verify exact MLA query absorption on the NoPE slice vs failure under full RoPE."""
    rng = np.random.default_rng(seed)
    x_t = rng.normal(size=(d_model,))
    x_i = rng.normal(size=(d_model,))
    w_c = rng.normal(size=(d_model, d_c)) / math.sqrt(d_model)
    w_q_nope = rng.normal(size=(d_model, d_nope)) / math.sqrt(d_model)
    e_nope = rng.normal(size=(d_c, d_nope)) / math.sqrt(d_c)
    w_q_rope = rng.normal(size=(d_model, d_rope)) / math.sqrt(d_model)
    w_k_rope = rng.normal(size=(d_model, d_rope)) / math.sqrt(d_model)

    c_i = x_i @ w_c
    # Row-vector form: q_t = x_t W_q, k_i = c_i E, so q_t . k_i = x_t (W_q E^T) c_i^T.
    s_full_nope = float((x_t @ w_q_nope) @ (c_i @ e_nope))
    u_abs = w_q_nope @ e_nope.T  # shape [d_model, d_c]
    s_abs_nope = float((x_t @ u_abs) @ c_i)

    t_pos, i_pos = 19, 4
    q_r = apply_rope(x_t @ w_q_rope, t_pos, base=10000.0)
    k_r = apply_rope(x_i @ w_k_rope, i_pos, base=10000.0)
    s_rope = float(q_r @ k_r)
    s_rope_naive = float((x_t @ w_q_rope) @ (x_i @ w_k_rope))

    scale = 1.0 / math.sqrt(d_nope + d_rope)
    return {
        "nope_score": s_full_nope * scale,
        "abs_diff": abs(s_full_nope - s_abs_nope) * scale,
        "rope_vs_unrotated": abs(s_rope - s_rope_naive) * scale,
        "partial_total": (s_full_nope + s_rope) * scale,
    }
# [end]


# [region: stability]
def z_loss_and_grad(logits: torch.Tensor, lam: float = 1e-4) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute L_z = lam * (log Z)^2 and its exact analytic gradient 2 * lam * (log Z) * p."""
    log_z = torch.logsumexp(logits, dim=-1, keepdim=True)
    loss = lam * (log_z.squeeze(-1) ** 2)
    probs = torch.softmax(logits, dim=-1)
    grad_analytic = 2.0 * lam * log_z * probs
    return loss, grad_analytic


def rmsnorm_jacobian_norm(x: torch.Tensor, eps: float = 1e-12) -> float:
    """Exact spectral norm of the RMSNorm Jacobian J(x) = d(RMSNorm(x))/dx (gamma = 1)."""
    n = x.shape[0]
    x_d = x.to(torch.float64)
    rms = torch.sqrt(torch.mean(x_d * x_d) + eps)
    # J = (1/rms) * (I - (x x^T) / (n * rms^2))
    jac = (torch.eye(n, dtype=torch.float64) - torch.outer(x_d, x_d) / (n * rms * rms)) / rms
    return float(torch.linalg.matrix_norm(jac, ord=2).item())


def z_loss_toy_drift(steps: int = 80, vocab: int = 64, d_model: int = 32,
                     lam: float = 0.0, lr: float = 0.35, init_shift: float = 6.0,
                     seed: int = 19) -> list[float]:
    """Train a tiny softmax head from identical shifted logits to compare |log Z| under Z-loss."""
    torch.manual_seed(seed)
    w = nn.Parameter(torch.randn(d_model, vocab) * 0.4)
    b = nn.Parameter(torch.full((vocab,), init_shift))
    x = torch.randn(32, d_model)
    targets = torch.randint(0, vocab, (32,))
    opt = torch.optim.SGD([w, b], lr=lr, momentum=0.9)
    hist: list[float] = []
    for _ in range(steps):
        opt.zero_grad()
        logits = x @ w + b
        ce = F.cross_entropy(logits, targets)
        log_z = torch.logsumexp(logits, dim=-1)
        loss = ce + lam * (log_z ** 2).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            hist.append(float(torch.logsumexp(x @ w + b, dim=-1).abs().mean().item()))
    return hist
# [end]


def main() -> None:
    print("ch02_examples self-test (Apple M3 Max arm64 CPU, torch " + torch.__version__ + ")")

    # 1. KV-cache sanity checks (Llama 3 8B hypothetical MHA at S=8192, BF16).
    l8_mha = kv_cache_gib("mha", 1, 8192, 2, 32, 128, 32)
    l8_gqa = kv_cache_gib("gqa", 1, 8192, 2, 32, 128, 32, n_kv_heads=8)
    l70_mha = kv_cache_gib("mha", 1, 8192, 2, 80, 128, 64)
    assert abs(l8_mha - 4.0) < 1e-12
    assert abs(l8_gqa - 1.0) < 1e-12
    assert abs(l70_mha - 20.0) < 1e-12
    gqa = GroupedQueryAttention(d_model=256, n_q_heads=8, n_kv_heads=2)
    out, kc, vc = gqa(torch.randn(2, 12, 256))
    assert out.shape == (2, 12, 256) and kc.shape == (2, 2, 12, 32) and vc.shape == (2, 2, 12, 32)
    print(f"  kv_cache: Llama3-8B MHA={l8_mha:.2f} GiB, GQA8={l8_gqa:.2f} GiB, "
          f"Llama3-70B MHA={l70_mha:.2f} GiB, module cache={tuple(kc.shape)}")

    # 2. Intra-document masking on the p. 31 [5, 4, 6] sequence.
    dm = doc_leakage_experiment([5, 4, 6])
    assert dm["total_causal"] == 120 and dm["intra_pairs"] == 46 and dm["cross_pairs"] == 74
    assert dm["causal_later_diff"] > 0.1 and dm["intra_later_diff"] < 1e-12
    print(f"  doc_mask: [5,4,6] causal={int(dm['total_causal'])}, intra={int(dm['intra_pairs'])}, "
          f"cross={int(dm['cross_pairs'])} ({dm['cross_frac']*100:.1f}%), "
          f"leak_causal={dm['causal_later_diff']:.3f}, leak_intra={dm['intra_later_diff']:.2e}")

    # 3. RoPE exact dot product and MLA absorption.
    rng = np.random.default_rng(3)
    x = rng.normal(size=(64,))
    y = rng.normal(size=(64,))
    exact_d, cos_only = rope_pair_dot_exact(x, y, 5, 2, base=10000.0)
    direct_d = float(apply_rope(x, 5) @ apply_rope(y, 2))
    shifted_d = float(apply_rope(x, 105) @ apply_rope(y, 102))
    eps = np.finfo(np.float64).eps
    prod_norm = float(np.linalg.norm(x) * np.linalg.norm(y))
    assert abs(exact_d - direct_d) < 50 * eps * prod_norm
    assert abs(direct_d - shifted_d) < 5000 * eps * prod_norm
    assert abs(exact_d - cos_only) > 0.1
    mla = mla_absorption_residual()
    assert mla["abs_diff"] < 100 * eps * max(abs(mla["nope_score"]), eps)
    print(f"  rope_mla: exact_vs_direct={abs(exact_d-direct_d):.2e}, "
          f"shift_err={abs(direct_d-shifted_d):.2e}, "
          f"missing_sin={abs(exact_d-cos_only):.3f}, mla_abs_err={mla['abs_diff']:.2e}")

    # 4. Z-loss analytic gradient vs autograd and RMSNorm Jacobian norm scaling.
    logits = torch.tensor([4.0, 2.0, 1.5, -0.5], dtype=torch.float64, requires_grad=True)
    loss, g_ana = z_loss_and_grad(logits, lam=1e-3)
    loss.backward()
    g_err = float((logits.grad - g_ana).abs().max().item())
    assert g_err < 1e-12
    x_norm = torch.tensor([1.0, -2.0, 3.0, 0.5], dtype=torch.float64)
    j1 = rmsnorm_jacobian_norm(x_norm)
    j_half = rmsnorm_jacobian_norm(0.5 * x_norm)
    assert abs(j_half / j1 - 2.0) < 1e-8
    print(f"  stability: z_loss_grad_err={g_err:.2e}, rmsnorm_J(0.5x)/J(x)={j_half/j1:.6f}")
    print("ALL EXAMPLES PASSED")


if __name__ == "__main__":
    main()
