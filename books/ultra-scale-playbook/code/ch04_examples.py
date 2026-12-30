"""Chapter 4 runnable PyTorch examples: Context Parallelism, Ring Attention, and Zig-Zag.

Runs locally on Apple M3 Max arm64 CPU with PyTorch (no CUDA/NCCL cluster required).
Simulates CP ranks explicitly over a logical ring of tensors so every forward output,
online-softmax log-sum-exp state, and backward gradient (dQ, dK, dV) is checked against
single-device PyTorch scaled dot-product attention to machine precision.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F


# [region: online_softmax_merge]
def online_softmax_update(
    acc_out: torch.Tensor,
    m_prev: torch.Tensor,
    l_prev: torch.Tensor,
    q_blk: torch.Tensor,
    k_blk: torch.Tensor,
    v_blk: torch.Tensor,
    scale: float,
    attn_mask: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge one (K, V) block into running online-softmax statistics (acc_out, m, l).

    Shapes:
      q_blk:     (B, H, Sq, D)
      k_blk:     (B, H, Sk, D)   (expanded across GQA groups if needed)
      v_blk:     (B, H, Sk, D)
      acc_out:   (B, H, Sq, D)   unnormalized weighted sum of V so far
      m_prev:    (B, H, Sq, 1)   running row-wise max logit
      l_prev:    (B, H, Sq, 1)   running row-wise sum of exp(logit - m_prev)
      attn_mask: optional boolean mask of shape (Sq, Sk), True where attention is allowed
    """
    # Compute local attention logits: (B, H, Sq, Sk)
    scores = torch.matmul(q_blk, k_blk.transpose(-2, -1)) * scale
    if attn_mask is not None:
        scores = scores.masked_fill(~attn_mask, float("-inf"))

    # Block row max, handling fully masked rows safely via -inf -> 0 weight.
    m_blk = scores.max(dim=-1, keepdim=True).values
    m_new = torch.maximum(m_prev, m_blk)

    # Guard (-inf) - (-inf) = NaN when a query row has seen only masked keys so far.
    valid_prev = torch.isfinite(m_prev)
    valid_blk = torch.isfinite(m_blk)

    alpha = torch.where(
        valid_prev,
        torch.exp(torch.where(valid_prev, m_prev - m_new, torch.zeros_like(m_new))),
        torch.zeros_like(m_new),
    )
    shifted = torch.where(
        valid_blk,
        scores - torch.where(valid_blk, m_new, torch.zeros_like(m_new)),
        torch.full_like(scores, float("-inf")),
    )
    p_blk = torch.exp(shifted)  # exp(-inf) == 0.0 exactly

    l_new = l_prev * alpha + p_blk.sum(dim=-1, keepdim=True)
    acc_new = acc_out * alpha + torch.matmul(p_blk, v_blk)
    return acc_new, m_new, l_new
# [end]


def _expand_kv_for_gqa(
    k: torch.Tensor, v: torch.Tensor, n_heads: int
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Repeat K, V along head dim when n_kv_heads < n_heads (GQA/MQA)."""
    n_kv = k.shape[1]
    if n_heads % n_kv != 0:
        raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv})")
    g = n_heads // n_kv
    if g == 1:
        return k, v, 1
    return k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1), g


def _reduce_dkv_for_gqa(dk: torch.Tensor, dv: torch.Tensor, g: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sum gradients over GQA head groups back to n_kv_heads."""
    if g == 1:
        return dk, dv
    b, h, s, d = dk.shape
    dk_red = dk.view(b, h // g, g, s, d).sum(dim=2)
    dv_red = dv.view(b, h // g, g, s, d).sum(dim=2)
    return dk_red, dv_red


# [region: ring_attention_fwd_bwd]
def ring_attention_forward(
    q_shards: List[torch.Tensor],
    k_shards: List[torch.Tensor],
    v_shards: List[torch.Tensor],
    pos_shards: List[torch.Tensor],
    causal: bool = True,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[int]]:
    """Run CP-rank Ring Attention forward with exact online-softmax LSE tracking.

    Each rank r holds stationary q_shards[r] of shape (B, H, S_local, D) and
    circulates (K, V, positions) clockwise across CP - 1 P2P ring steps.
    Returns per-rank outputs O_r, log-sum-exp scalars L_r = m_r + log(l_r) needed
    for backward, and exact valid query-key pair counts computed on each rank.
    """
    cp = len(q_shards)
    b, h, s_loc, d = q_shards[0].shape
    scale = 1.0 / math.sqrt(d)
    dtype = q_shards[0].dtype

    acc = [torch.zeros((b, h, s_loc, d), dtype=dtype) for _ in range(cp)]
    m_run = [torch.full((b, h, s_loc, 1), float("-inf"), dtype=dtype) for _ in range(cp)]
    l_run = [torch.zeros((b, h, s_loc, 1), dtype=dtype) for _ in range(cp)]
    pair_counts = [0 for _ in range(cp)]

    # Resident KV buffers currently held by each rank (rotated each step).
    cur_k = [t.clone() for t in k_shards]
    cur_v = [t.clone() for t in v_shards]
    cur_pos = [p.clone() for p in pos_shards]

    for step in range(cp):
        # Stage async send to (r + 1) % cp while local compute runs on cur_k/cur_v.
        next_k = [cur_k[(r - 1) % cp] for r in range(cp)] if step < cp - 1 else None
        next_v = [cur_v[(r - 1) % cp] for r in range(cp)] if step < cp - 1 else None
        next_pos = [cur_pos[(r - 1) % cp] for r in range(cp)] if step < cp - 1 else None

        for r in range(cp):
            q_pos = pos_shards[r].unsqueeze(1)   # (S_local, 1)
            k_pos = cur_pos[r].unsqueeze(0)      # (1, S_local)
            if causal:
                mask = k_pos <= q_pos
                valid_pairs = int(mask.sum().item())
                if valid_pairs == 0:
                    # Whole block is strictly above the causal diagonal: skip compute.
                    continue
                pair_counts[r] += valid_pairs
            else:
                mask = None
                pair_counts[r] += s_loc * s_loc

            k_exp, v_exp, _ = _expand_kv_for_gqa(cur_k[r], cur_v[r], h)
            acc[r], m_run[r], l_run[r] = online_softmax_update(
                acc[r], m_run[r], l_run[r], q_shards[r], k_exp, v_exp, scale, mask
            )

        if step < cp - 1:
            # Wait for P2P receive from (r - 1) % cp before next ring step.
            cur_k, cur_v, cur_pos = next_k, next_v, next_pos

    out_shards = [acc[r] / l_run[r] for r in range(cp)]
    lse_shards = [m_run[r] + torch.log(l_run[r]) for r in range(cp)]
    return out_shards, lse_shards, pair_counts


def ring_attention_backward(
    q_shards: List[torch.Tensor],
    k_shards: List[torch.Tensor],
    v_shards: List[torch.Tensor],
    out_shards: List[torch.Tensor],
    lse_shards: List[torch.Tensor],
    do_shards: List[torch.Tensor],
    pos_shards: List[torch.Tensor],
    causal: bool = True,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    """Run CP-rank Ring Attention backward circulating (K, V, dK, dV) around the ring.

    Each rank keeps (Q_r, O_r, dO_r, LSE_r) stationary and accumulates dQ_r locally,
    while passing (K_j, V_j, dK_j, dV_j) clockwise so every KV shard returns home
    with its exact summed gradient after CP ring steps.
    """
    cp = len(q_shards)
    _, h, _, d = q_shards[0].shape
    scale = 1.0 / math.sqrt(d)

    # Row-wise scalar D_r = sum_d (dO_r * O_r) from FlashAttention backward identity.
    delta_shards = [(do_shards[r] * out_shards[r]).sum(dim=-1, keepdim=True) for r in range(cp)]
    dq_shards = [torch.zeros_like(q_shards[r]) for r in range(cp)]

    cur_k = [t.clone() for t in k_shards]
    cur_v = [t.clone() for t in v_shards]
    cur_dk = [torch.zeros_like(t) for t in k_shards]
    cur_dv = [torch.zeros_like(t) for t in v_shards]
    cur_pos = [p.clone() for p in pos_shards]

    for step in range(cp):
        for r in range(cp):
            q_pos = pos_shards[r].unsqueeze(1)
            k_pos = cur_pos[r].unsqueeze(0)
            if causal:
                mask = k_pos <= q_pos
                if not bool(mask.any().item()):
                    continue
            else:
                mask = None

            k_exp, v_exp, g = _expand_kv_for_gqa(cur_k[r], cur_v[r], h)
            scores = torch.matmul(q_shards[r], k_exp.transpose(-2, -1)) * scale
            if mask is not None:
                scores = scores.masked_fill(~mask, float("-inf"))
            # Reconstruct exact attention probabilities from saved LSE_r.
            p_blk = torch.exp(scores - lse_shards[r])

            dv_exp = torch.matmul(p_blk.transpose(-2, -1), do_shards[r])
            dp_blk = torch.matmul(do_shards[r], v_exp.transpose(-2, -1))
            ds_blk = p_blk * (dp_blk - delta_shards[r]) * scale

            dq_shards[r] = dq_shards[r] + torch.matmul(ds_blk, k_exp)
            dk_exp = torch.matmul(ds_blk.transpose(-2, -1), q_shards[r])

            dk_add, dv_add = _reduce_dkv_for_gqa(dk_exp, dv_exp, g)
            cur_dk[r] = cur_dk[r] + dk_add
            cur_dv[r] = cur_dv[r] + dv_add

        # Rotate (K, V, dK, dV) one hop clockwise; after CP rotations each returns home.
        cur_k = [cur_k[(r - 1) % cp] for r in range(cp)]
        cur_v = [cur_v[(r - 1) % cp] for r in range(cp)]
        cur_dk = [cur_dk[(r - 1) % cp] for r in range(cp)]
        cur_dv = [cur_dv[(r - 1) % cp] for r in range(cp)]
        cur_pos = [cur_pos[(r - 1) % cp] for r in range(cp)]

    return dq_shards, cur_dk, cur_dv
# [end]


# [region: zigzag_ring_attention]
def zigzag_scatter(x: torch.Tensor, cp: int) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Split sequence dim (dim=2) into 2*CP chunks and pair (r, 2*CP - 1 - r) on rank r.

    Input x has shape (B, H, S, D) with S divisible by 2 * CP.
    Returns (shards, pos_shards) where each rank r owns two symmetric half-chunks.
    """
    seq = x.shape[2]
    if seq % (2 * cp) != 0:
        raise ValueError(f"Sequence length {seq} must be divisible by 2*CP ({2 * cp})")
    chunks = list(torch.chunk(x, 2 * cp, dim=2))
    pos_chunks = list(torch.chunk(torch.arange(seq, dtype=torch.long), 2 * cp))

    shards = [torch.cat([chunks[r], chunks[2 * cp - 1 - r]], dim=2) for r in range(cp)]
    pos_shards = [torch.cat([pos_chunks[r], pos_chunks[2 * cp - 1 - r]], dim=0) for r in range(cp)]
    return shards, pos_shards


def zigzag_gather(shards: List[torch.Tensor]) -> torch.Tensor:
    """Invert zigzag_scatter to restore natural sequence order (B, H, S, D)."""
    cp = len(shards)
    ordered: List[torch.Tensor | None] = [None] * (2 * cp)
    for r, sh in enumerate(shards):
        early, late = torch.chunk(sh, 2, dim=2)
        ordered[r] = early
        ordered[2 * cp - 1 - r] = late
    return torch.cat(ordered, dim=2)  # type: ignore[arg-type]


def contiguous_scatter(x: torch.Tensor, cp: int) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Baseline contiguous sequence sharding across CP ranks."""
    seq = x.shape[2]
    if seq % cp != 0:
        raise ValueError(f"Sequence length {seq} must be divisible by CP ({cp})")
    shards = list(torch.chunk(x, cp, dim=2))
    pos_shards = list(torch.chunk(torch.arange(seq, dtype=torch.long), cp))
    return shards, pos_shards
# [end]


def reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    causal: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact single-device PyTorch reference forward and autograd backward."""
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)

    k_exp, v_exp, _ = _expand_kv_for_gqa(k_ref, v_ref, q_ref.shape[1])
    out = F.scaled_dot_product_attention(q_ref, k_exp, v_exp, is_causal=causal)
    out.backward(do)
    return out.detach(), q_ref.grad.detach(), k_ref.grad.detach(), v_ref.grad.detach()


def run_case(
    name: str,
    b: int,
    h: int,
    h_kv: int,
    seq: int,
    d: int,
    cp: int,
    causal: bool,
    mode: str,
    dtype: torch.dtype,
    seed: int,
) -> Dict[str, float | List[int]]:
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn((b, h, seq, d), generator=gen, dtype=dtype)
    k = torch.randn((b, h_kv, seq, d), generator=gen, dtype=dtype)
    v = torch.randn((b, h_kv, seq, d), generator=gen, dtype=dtype)
    do = torch.randn((b, h, seq, d), generator=gen, dtype=dtype)

    out_ref, dq_ref, dk_ref, dv_ref = reference_attention(q, k, v, do, causal=causal)

    if mode == "contiguous":
        q_sh, pos_sh = contiguous_scatter(q, cp)
        k_sh, _ = contiguous_scatter(k, cp)
        v_sh, _ = contiguous_scatter(v, cp)
        do_sh, _ = contiguous_scatter(do, cp)
        gather_fn = lambda xs: torch.cat(xs, dim=2)
    elif mode == "zigzag":
        q_sh, pos_sh = zigzag_scatter(q, cp)
        k_sh, _ = zigzag_scatter(k, cp)
        v_sh, _ = zigzag_scatter(v, cp)
        do_sh, _ = zigzag_scatter(do, cp)
        gather_fn = zigzag_gather
    else:
        raise ValueError(f"Unknown mode: {mode}")

    out_sh, lse_sh, pair_counts = ring_attention_forward(q_sh, k_sh, v_sh, pos_sh, causal=causal)
    dq_sh, dk_sh, dv_sh = ring_attention_backward(
        q_sh, k_sh, v_sh, out_sh, lse_sh, do_sh, pos_sh, causal=causal
    )

    out_ring = gather_fn(out_sh)
    dq_ring = gather_fn(dq_sh)
    dk_ring = gather_fn(dk_sh)
    dv_ring = gather_fn(dv_sh)

    out_err = float((out_ring - out_ref).abs().max().item())
    dq_err = float((dq_ring - dq_ref).abs().max().item())
    dk_err = float((dk_ring - dk_ref).abs().max().item())
    dv_err = float((dv_ring - dv_ref).abs().max().item())

    tol = 1e-12 if dtype == torch.float64 else 1e-5
    assert out_err < tol, f"{name}: out_err={out_err} >= {tol}"
    assert dq_err < tol, f"{name}: dq_err={dq_err} >= {tol}"
    assert dk_err < tol, f"{name}: dk_err={dk_err} >= {tol}"
    assert dv_err < tol, f"{name}: dv_err={dv_err} >= {tol}"

    mean_pairs = sum(pair_counts) / len(pair_counts)
    imbalance = max(pair_counts) / mean_pairs
    max_min = max(pair_counts) / min(pair_counts)

    print(
        f"[{name}] dtype={str(dtype).split('.')[-1]} CP={cp} seq={seq} H={h} Hkv={h_kv} | "
        f"max|dO|={out_err:.2e} max|ddQ|={dq_err:.2e} max|ddK|={dk_err:.2e} max|ddV|={dv_err:.2e} | "
        f"pairs/rank={pair_counts} max/mean={imbalance:.4f}x max/min={max_min:.4f}x"
    )
    return {
        "out_err": out_err,
        "dq_err": dq_err,
        "dk_err": dk_err,
        "dv_err": dv_err,
        "pair_counts": pair_counts,
        "imbalance": imbalance,
        "max_min": max_min,
    }


def main() -> None:
    print("Chapter 4 runnable PyTorch examples (Apple M3 Max arm64 CPU, PyTorch", torch.__version__, ")")
    print("=" * 96)

    # 1. Non-causal Ring Attention forward + backward (FP64 and FP32)
    run_case("Ring-NonCausal-FP64", b=2, h=4, h_kv=4, seq=64, d=16, cp=4, causal=False, mode="contiguous", dtype=torch.float64, seed=401)
    run_case("Ring-NonCausal-FP32", b=2, h=4, h_kv=4, seq=64, d=16, cp=4, causal=False, mode="contiguous", dtype=torch.float32, seed=401)

    # 2. Causal Contiguous Ring Attention (shows severe rank imbalance)
    c_res = run_case("Ring-Causal-Contig-FP64", b=2, h=4, h_kv=4, seq=64, d=16, cp=4, causal=True, mode="contiguous", dtype=torch.float64, seed=402)
    run_case("Ring-Causal-Contig-FP32", b=2, h=4, h_kv=4, seq=64, d=16, cp=4, causal=True, mode="contiguous", dtype=torch.float32, seed=402)

    # 3. Causal Zig-Zag Ring Attention (MHA and GQA-4, exact 1.0000x load balance)
    z_res = run_case("Ring-Causal-ZigZag-FP64", b=2, h=4, h_kv=4, seq=64, d=16, cp=4, causal=True, mode="zigzag", dtype=torch.float64, seed=402)
    run_case("Ring-Causal-ZigZag-FP32", b=2, h=4, h_kv=4, seq=64, d=16, cp=4, causal=True, mode="zigzag", dtype=torch.float32, seed=402)
    z_gqa = run_case("Ring-ZigZag-GQA4-FP64", b=2, h=8, h_kv=2, seq=64, d=16, cp=4, causal=True, mode="zigzag", dtype=torch.float64, seed=403)
    run_case("Ring-ZigZag-GQA4-FP32", b=2, h=8, h_kv=2, seq=64, d=16, cp=4, causal=True, mode="zigzag", dtype=torch.float32, seed=403)

    # Verify exact total causal pairs match N*(N+1)/2 and Zig-Zag achieves exact 1.000x balance
    expected_total = 64 * 65 // 2
    assert sum(c_res["pair_counts"]) == expected_total
    assert sum(z_res["pair_counts"]) == expected_total
    assert z_res["imbalance"] == 1.0 and z_res["max_min"] == 1.0
    assert z_gqa["imbalance"] == 1.0 and z_gqa["max_min"] == 1.0
    print("=" * 96)
    print(f"All 8 forward+backward Ring Attention checks passed (total causal pairs = {expected_total}, Zig-Zag balance = 1.0000x).")


if __name__ == "__main__":
    main()
