"""Runnable PyTorch examples for Chapter 3: Tensor Parallelism and Sequence Parallelism.

Source: Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025), tiles 19-25.
Runs locally on Apple M3 Max arm64 CPU using .venv/bin/python (PyTorch + NumPy).
All multi-rank collectives (AllReduce, AllGather, ReduceScatter) are simulated
explicitly across per-rank tensor lists so forward outputs, backward gradients,
and saved activation byte counts can be verified deterministically without a
multi-GPU CUDA cluster.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# [region: col_row_mlp]
class _CopyToTP(torch.autograd.Function):
    """Conjugate operator f: identity in forward, AllReduce sum in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, tp: int) -> tuple[torch.Tensor, ...]:
        ctx.tp = tp
        return tuple(x.clone() for _ in range(tp))

    @staticmethod
    def backward(ctx, *grad_outputs: torch.Tensor):
        grad_sum = torch.stack(grad_outputs, dim=0).sum(dim=0)
        return grad_sum, None


class _ReduceFromTP(torch.autograd.Function):
    """Conjugate operator f*: AllReduce sum in forward, identity in backward."""

    @staticmethod
    def forward(ctx, *partials: torch.Tensor) -> torch.Tensor:
        ctx.tp = len(partials)
        return torch.stack(partials, dim=0).sum(dim=0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return tuple(grad_output.clone() for _ in range(ctx.tp))


def tp_mlp_forward(
    x: torch.Tensor,
    w1_shards: list[torch.Tensor],
    b1_shards: list[torch.Tensor],
    w2_shards: list[torch.Tensor],
    b2: torch.Tensor,
) -> torch.Tensor:
    """Megatron-LM MLP: ColumnLinear -> GeLU -> RowLinear with 1 fwd + 1 bwd AllReduce.

    Shapes (with intermediate width d_ff = 4h split across tp ranks):
      x:         (b, s, h)
      w1_shards: tp tensors of shape (d_ff // tp, h)   [column-parallel]
      b1_shards: tp tensors of shape (d_ff // tp,)
      w2_shards: tp tensors of shape (h, d_ff // tp)   [row-parallel]
      b2:        (h,) added once after the RowLinear AllReduce
    """
    tp = len(w1_shards)
    x_ranks = _CopyToTP.apply(x, tp)  # f: fwd no-op, bwd AllReduce
    partials = []
    for r in range(tp):
        # ColumnLinear produces (b, s, d_ff // tp); GeLU runs locally with zero comm.
        h_local = F.gelu(F.linear(x_ranks[r], w1_shards[r], b1_shards[r]))
        # RowLinear contracts the sharded inner dim to produce partial (b, s, h).
        partials.append(F.linear(h_local, w2_shards[r], None))
    # f*: single forward AllReduce sums partial outputs; b2 added once post-reduction.
    return _ReduceFromTP.apply(*partials) + b2
# [end]


# [region: tp_gqa]
def tp_gqa_attention_forward(
    x: torch.Tensor,
    wq_shards: list[torch.Tensor],
    wk_shards: list[torch.Tensor],
    wv_shards: list[torch.Tensor],
    wo_shards: list[torch.Tensor],
    n_heads: int,
    n_kv_heads: int,
) -> torch.Tensor:
    """Tensor-parallel MHA/GQA attention supporting both tp <= n_kv_heads and KV replication.

    When tp <= n_kv_heads, each rank holds n_kv_heads // tp unique KV heads.
    When tp > n_kv_heads, each KV head is replicated across rep = tp // n_kv_heads
    ranks; in backward, gradients on replica groups must be summed (AllReduced)
    so duplicated KV weights remain identical across ranks.
    """
    tp = len(wq_shards)
    b, s, h = x.shape
    head_dim = h // n_heads
    q_per_rank = n_heads // tp
    kv_per_rank = max(1, n_kv_heads // tp)

    x_ranks = _CopyToTP.apply(x, tp)  # f: fwd identity, bwd AllReduce
    partials = []
    for r in range(tp):
        q = F.linear(x_ranks[r], wq_shards[r]).view(b, s, q_per_rank, head_dim).transpose(1, 2)
        k = F.linear(x_ranks[r], wk_shards[r]).view(b, s, kv_per_rank, head_dim).transpose(1, 2)
        v = F.linear(x_ranks[r], wv_shards[r]).view(b, s, kv_per_rank, head_dim).transpose(1, 2)

        # Broadcast each local KV head across its assigned local Q heads.
        q_per_kv = q_per_rank // kv_per_rank
        if q_per_kv > 1:
            k_exp = k.repeat_interleave(q_per_kv, dim=1)
            v_exp = v.repeat_interleave(q_per_kv, dim=1)
        else:
            k_exp, v_exp = k, v

        # Independent causal self-attention on this rank's intact heads (zero comm).
        attn = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        attn_flat = attn.transpose(1, 2).contiguous().view(b, s, q_per_rank * head_dim)
        # Row-parallel output projection contracts local head channels.
        partials.append(F.linear(attn_flat, wo_shards[r]))

    return _ReduceFromTP.apply(*partials)  # f*: single forward AllReduce
# [end]


# [region: tp_sp_block]
class _ColumnLinearSP(torch.autograd.Function):
    """Fused SP -> TP operator g (AllGather) + ColumnLinear.

    Saves only the sequence-sharded input (b, s/tp, h) per rank rather than the
    full gathered (b, s, h) tensor, re-gathering on demand during backward.
    This mirrors Megatron-LM and eliminates the replicated input activation copy.
    """

    @staticmethod
    def forward(ctx, tp: int, *tensors: torch.Tensor):
        x_shards = tensors[:tp]
        w_shards = tensors[tp : 2 * tp]
        b_shards = tensors[2 * tp : 3 * tp]
        ctx.tp = tp
        ctx.save_for_backward(*x_shards, *w_shards)
        # g in forward: AllGather sequence chunks (b, s/tp, h) -> full (b, s, h).
        x_full = torch.cat(x_shards, dim=1)
        return tuple(F.linear(x_full, w_shards[r], b_shards[r]) for r in range(tp))

    @staticmethod
    def backward(ctx, *grad_outs: torch.Tensor):
        tp = ctx.tp
        saved = ctx.saved_tensors
        x_shards = saved[:tp]
        w_shards = saved[tp : 2 * tp]
        # Re-AllGather input shard for dW; never stored full (b, s, h) across forward.
        x_full = torch.cat(x_shards, dim=1)
        # Partial dX on each rank: (b, s, h), then g in backward = ReduceScatter along seq.
        dx_partials = [torch.matmul(grad_outs[r], w_shards[r]) for r in range(tp)]
        dx_full = torch.stack(dx_partials, dim=0).sum(dim=0)
        dx_shards = torch.chunk(dx_full, tp, dim=1)

        dw_shards = []
        db_shards = []
        x_2d = x_full.reshape(-1, x_full.shape[-1])
        for r in range(tp):
            g_2d = grad_outs[r].reshape(-1, grad_outs[r].shape[-1])
            dw_shards.append(g_2d.transpose(0, 1) @ x_2d)
            db_shards.append(g_2d.sum(dim=0))
        return (None, *dx_shards, *dw_shards, *db_shards)


class _ReduceScatterSeq(torch.autograd.Function):
    """Conjugate operator g*: ReduceScatter along seq in fwd, AllGather in bwd."""

    @staticmethod
    def forward(ctx, *partials: torch.Tensor) -> tuple[torch.Tensor, ...]:
        tp = len(partials)
        ctx.tp = tp
        summed = torch.stack(partials, dim=0).sum(dim=0)
        return tuple(torch.chunk(summed, tp, dim=1))

    @staticmethod
    def backward(ctx, *grad_shards: torch.Tensor):
        grad_full = torch.cat(grad_shards, dim=1)
        return tuple(grad_full.clone() for _ in range(ctx.tp))


def tp_sp_mlp_block(
    x_shards: tuple[torch.Tensor, ...],
    ln_weights: list[torch.Tensor],
    ln_biases: list[torch.Tensor],
    w1_shards: list[torch.Tensor],
    b1_shards: list[torch.Tensor],
    w2_shards: list[torch.Tensor],
    b2_shards: list[torch.Tensor],
    drop_masks: list[torch.Tensor],
    drop_p: float = 0.1,
) -> tuple[torch.Tensor, ...]:
    """Full SP -> TP -> SP Transformer MLP residual sub-block across tp ranks.

    SP region 1: LayerNorm runs on local (b, s/tp, h) chunks.
    g + ColumnLinear: AllGather -> (b, s, h) -> local (b, s, d_ff/tp) -> GeLU.
    RowLinear + g*: local partial (b, s, h) -> ReduceScatter -> (b, s/tp, h).
    SP region 2: Dropout + residual add on local (b, s/tp, h) chunks.
    """
    tp = len(x_shards)
    h = x_shards[0].shape[-1]
    scale = 1.0 / (1.0 - drop_p)

    # SP region 1: sequence-sharded LayerNorm on each rank.
    ln_outs = tuple(
        F.layer_norm(x_shards[r], (h,), ln_weights[r], ln_biases[r], eps=1e-5)
        for r in range(tp)
    )
    # Transition g (AllGather) fused with ColumnLinear -> local GeLU -> RowLinear.
    fc1_outs = _ColumnLinearSP.apply(tp, *ln_outs, *w1_shards, *b1_shards)
    partials = [F.linear(F.gelu(fc1_outs[r]), w2_shards[r], None) for r in range(tp)]
    # Transition g* (ReduceScatter along seq dim) returns (b, s/tp, h) per rank.
    rs_outs = _ReduceScatterSeq.apply(*partials)
    # SP region 2: bias, sequence-sharded dropout, and residual add.
    return tuple(
        x_shards[r] + (rs_outs[r] + b2_shards[r]) * drop_masks[r] * scale
        for r in range(tp)
    )
# [end]


def _dense_gqa_reference(
    x: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wo: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
) -> torch.Tensor:
    b, s, h = x.shape
    head_dim = h // n_heads
    q = F.linear(x, wq).view(b, s, n_heads, head_dim).transpose(1, 2)
    k = F.linear(x, wk).view(b, s, n_kv_heads, head_dim).transpose(1, 2)
    v = F.linear(x, wv).view(b, s, n_kv_heads, head_dim).transpose(1, 2)
    rep = n_heads // n_kv_heads
    if rep > 1:
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    attn_flat = attn.transpose(1, 2).contiguous().view(b, s, h)
    return F.linear(attn_flat, wo)


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = max(1.0, float(b.abs().max().item()))
    return float((a - b).abs().max().item()) / denom


def verify_mlp_parity(dtype: torch.dtype, tp: int = 4) -> dict[str, float]:
    torch.manual_seed(301)
    b, s, h, d_ff = 2, 16, 64, 256
    x_ref = torch.randn(b, s, h, dtype=dtype, requires_grad=True)
    w1_ref = torch.randn(d_ff, h, dtype=dtype) * (1.0 / math.sqrt(h))
    b1_ref = torch.randn(d_ff, dtype=dtype) * 0.05
    w2_ref = torch.randn(h, d_ff, dtype=dtype) * (1.0 / math.sqrt(d_ff))
    b2_ref = torch.randn(h, dtype=dtype) * 0.05
    w1_ref.requires_grad_(True)
    b1_ref.requires_grad_(True)
    w2_ref.requires_grad_(True)
    b2_ref.requires_grad_(True)

    y_ref = F.linear(F.gelu(F.linear(x_ref, w1_ref, b1_ref)), w2_ref, b2_ref)
    g_out = torch.randn_like(y_ref)
    y_ref.backward(g_out)

    x_tp = x_ref.detach().clone().requires_grad_(True)
    w1_shards = [t.detach().clone().requires_grad_(True) for t in torch.chunk(w1_ref, tp, dim=0)]
    b1_shards = [t.detach().clone().requires_grad_(True) for t in torch.chunk(b1_ref, tp, dim=0)]
    w2_shards = [t.detach().clone().requires_grad_(True) for t in torch.chunk(w2_ref, tp, dim=1)]
    b2_tp = b2_ref.detach().clone().requires_grad_(True)

    y_tp = tp_mlp_forward(x_tp, w1_shards, b1_shards, w2_shards, b2_tp)
    y_tp.backward(g_out)

    dw1_tp = torch.cat([w.grad for w in w1_shards], dim=0)
    db1_tp = torch.cat([bi.grad for bi in b1_shards], dim=0)
    dw2_tp = torch.cat([w.grad for w in w2_shards], dim=1)

    return {
        "fwd_rel_err": _rel_err(y_tp, y_ref),
        "dx_rel_err": _rel_err(x_tp.grad, x_ref.grad),
        "dw1_rel_err": _rel_err(dw1_tp, w1_ref.grad),
        "db1_rel_err": _rel_err(db1_tp, b1_ref.grad),
        "dw2_rel_err": _rel_err(dw2_tp, w2_ref.grad),
        "db2_rel_err": _rel_err(b2_tp.grad, b2_ref.grad),
    }


def verify_gqa_parity(
    dtype: torch.dtype, tp: int, n_heads: int, n_kv_heads: int
) -> dict[str, float]:
    torch.manual_seed(302 + tp * 10 + n_kv_heads)
    b, s, h = 2, 16, 64
    head_dim = h // n_heads
    kv_dim = n_kv_heads * head_dim

    x_ref = torch.randn(b, s, h, dtype=dtype, requires_grad=True)
    wq_ref = (torch.randn(h, h, dtype=dtype) / math.sqrt(h)).requires_grad_(True)
    wk_ref = (torch.randn(kv_dim, h, dtype=dtype) / math.sqrt(h)).requires_grad_(True)
    wv_ref = (torch.randn(kv_dim, h, dtype=dtype) / math.sqrt(h)).requires_grad_(True)
    wo_ref = (torch.randn(h, h, dtype=dtype) / math.sqrt(h)).requires_grad_(True)

    y_ref = _dense_gqa_reference(x_ref, wq_ref, wk_ref, wv_ref, wo_ref, n_heads, n_kv_heads)
    g_out = torch.randn_like(y_ref)
    y_ref.backward(g_out)

    x_tp = x_ref.detach().clone().requires_grad_(True)
    wq_shards = [t.detach().clone().requires_grad_(True) for t in torch.chunk(wq_ref, tp, dim=0)]
    wo_shards = [t.detach().clone().requires_grad_(True) for t in torch.chunk(wo_ref, tp, dim=1)]

    if tp <= n_kv_heads:
        wk_shards = [t.detach().clone().requires_grad_(True) for t in torch.chunk(wk_ref, tp, dim=0)]
        wv_shards = [t.detach().clone().requires_grad_(True) for t in torch.chunk(wv_ref, tp, dim=0)]
    else:
        # Replicate each KV head across rep = tp // n_kv_heads ranks.
        rep = tp // n_kv_heads
        wk_heads = torch.chunk(wk_ref, n_kv_heads, dim=0)
        wv_heads = torch.chunk(wv_ref, n_kv_heads, dim=0)
        wk_shards = [wk_heads[r // rep].detach().clone().requires_grad_(True) for r in range(tp)]
        wv_shards = [wv_heads[r // rep].detach().clone().requires_grad_(True) for r in range(tp)]

    y_tp = tp_gqa_attention_forward(
        x_tp, wq_shards, wk_shards, wv_shards, wo_shards, n_heads, n_kv_heads
    )
    y_tp.backward(g_out)

    dwq_tp = torch.cat([w.grad for w in wq_shards], dim=0)
    dwo_tp = torch.cat([w.grad for w in wo_shards], dim=1)
    if tp <= n_kv_heads:
        dwk_tp = torch.cat([w.grad for w in wk_shards], dim=0)
        dwv_tp = torch.cat([w.grad for w in wv_shards], dim=0)
    else:
        # AllReduce (sum) KV gradients within each replica group to sync duplicated KV weights.
        rep = tp // n_kv_heads
        dwk_groups = [
            sum(wk_shards[g * rep + k].grad for k in range(rep)) for g in range(n_kv_heads)
        ]
        dwv_groups = [
            sum(wv_shards[g * rep + k].grad for k in range(rep)) for g in range(n_kv_heads)
        ]
        dwk_tp = torch.cat(dwk_groups, dim=0)
        dwv_tp = torch.cat(dwv_groups, dim=0)

    return {
        "fwd_rel_err": _rel_err(y_tp, y_ref),
        "dx_rel_err": _rel_err(x_tp.grad, x_ref.grad),
        "dwq_rel_err": _rel_err(dwq_tp, wq_ref.grad),
        "dwk_rel_err": _rel_err(dwk_tp, wk_ref.grad),
        "dwv_rel_err": _rel_err(dwv_tp, wv_ref.grad),
        "dwo_rel_err": _rel_err(dwo_tp, wo_ref.grad),
    }


def verify_tp_sp_parity(dtype: torch.dtype, tp: int = 4) -> dict[str, float]:
    torch.manual_seed(303)
    b, s, h, d_ff = 2, 32, 64, 256
    drop_p = 0.1
    scale = 1.0 / (1.0 - drop_p)

    x_ref = torch.randn(b, s, h, dtype=dtype, requires_grad=True)
    ln_w_ref = (torch.ones(h, dtype=dtype) + 0.05 * torch.randn(h, dtype=dtype)).requires_grad_(True)
    ln_b_ref = (0.05 * torch.randn(h, dtype=dtype)).requires_grad_(True)
    w1_ref = (torch.randn(d_ff, h, dtype=dtype) / math.sqrt(h)).requires_grad_(True)
    b1_ref = (0.05 * torch.randn(d_ff, dtype=dtype)).requires_grad_(True)
    w2_ref = (torch.randn(h, d_ff, dtype=dtype) / math.sqrt(d_ff)).requires_grad_(True)
    b2_ref = (0.05 * torch.randn(h, dtype=dtype)).requires_grad_(True)
    mask_ref = (torch.rand(b, s, h) >= drop_p).to(dtype)

    # Dense reference forward + backward.
    ln_out = F.layer_norm(x_ref, (h,), ln_w_ref, ln_b_ref, eps=1e-5)
    mlp_out = F.linear(F.gelu(F.linear(ln_out, w1_ref, b1_ref)), w2_ref, b2_ref)
    y_ref = x_ref + mlp_out * mask_ref * scale
    g_out = torch.randn_like(y_ref)
    y_ref.backward(g_out)

    # TP+SP forward + backward.
    x_shards = tuple(t.detach().clone().requires_grad_(True) for t in torch.chunk(x_ref, tp, dim=1))
    ln_ws = [ln_w_ref.detach().clone().requires_grad_(True) for _ in range(tp)]
    ln_bs = [ln_b_ref.detach().clone().requires_grad_(True) for _ in range(tp)]
    w1_shards = [t.detach().clone().requires_grad_(True) for t in torch.chunk(w1_ref, tp, dim=0)]
    b1_shards = [t.detach().clone().requires_grad_(True) for t in torch.chunk(b1_ref, tp, dim=0)]
    w2_shards = [t.detach().clone().requires_grad_(True) for t in torch.chunk(w2_ref, tp, dim=1)]
    b2_shards = [b2_ref.detach().clone().requires_grad_(True) for _ in range(tp)]
    mask_shards = list(torch.chunk(mask_ref, tp, dim=1))
    g_shards = tuple(torch.chunk(g_out, tp, dim=1))

    y_shards = tp_sp_mlp_block(
        x_shards, ln_ws, ln_bs, w1_shards, b1_shards, w2_shards, b2_shards, mask_shards, drop_p
    )
    torch.autograd.backward(y_shards, g_shards)

    y_sp = torch.cat(y_shards, dim=1)
    dx_sp = torch.cat([t.grad for t in x_shards], dim=1)
    # Crucial SP rule: LayerNorm weight/bias grads differ per rank and must be AllReduced.
    dln_w_rank0_unsynced = ln_ws[0].grad
    dln_w_sp = sum(w.grad for w in ln_ws)
    dln_b_sp = sum(bi.grad for bi in ln_bs)
    dw1_sp = torch.cat([w.grad for w in w1_shards], dim=0)
    db1_sp = torch.cat([bi.grad for bi in b1_shards], dim=0)
    dw2_sp = torch.cat([w.grad for w in w2_shards], dim=1)
    db2_sp = sum(bi.grad for bi in b2_shards)

    return {
        "fwd_rel_err": _rel_err(y_sp, y_ref),
        "dx_rel_err": _rel_err(dx_sp, x_ref.grad),
        "dln_w_synced_err": _rel_err(dln_w_sp, ln_w_ref.grad),
        "dln_b_synced_err": _rel_err(dln_b_sp, ln_b_ref.grad),
        "dln_w_unsynced_err": _rel_err(dln_w_rank0_unsynced, ln_w_ref.grad),
        "dw1_rel_err": _rel_err(dw1_sp, w1_ref.grad),
        "db1_rel_err": _rel_err(db1_sp, b1_ref.grad),
        "dw2_rel_err": _rel_err(dw2_sp, w2_ref.grad),
        "db2_rel_err": _rel_err(db2_sp, b2_ref.grad),
    }


def measure_saved_activation_bytes_rank0(
    b: int = 2, s: int = 256, h: int = 512, d_ff: int = 2048, tp: int = 4
) -> dict[str, int | float]:
    """Measure real PyTorch saved activation bytes on rank 0 via saved_tensors_hooks.

    Compares a single-rank slice of a Vanilla TP MLP sub-block (LN + FC1 + GeLU + FC2 + Dropout)
    against a single-rank slice of a TP+SP MLP sub-block in BF16 (2 bytes/elem, 1 byte/mask).
    Excludes parameter tensors (weights/biases) by data_ptr so only activation tensors count.
    """
    torch.manual_seed(304)
    dtype = torch.bfloat16

    ln_w = torch.ones(h, dtype=dtype, requires_grad=True)
    ln_b = torch.zeros(h, dtype=dtype, requires_grad=True)
    w1_r0 = (torch.randn(d_ff // tp, h, dtype=dtype) / math.sqrt(h)).requires_grad_(True)
    b1_r0 = torch.zeros(d_ff // tp, dtype=dtype, requires_grad=True)
    w2_r0 = (torch.randn(h, d_ff // tp, dtype=dtype) / math.sqrt(d_ff)).requires_grad_(True)
    param_ptrs = {t.data_ptr() for t in (ln_w, ln_b, w1_r0, b1_r0, w2_r0)}

    def run_and_measure(fn) -> tuple[int, list[tuple[tuple[int, ...], int]]]:
        seen: dict[int, tuple[tuple[int, ...], int]] = {}

        def pack(t: torch.Tensor):
            if t.data_ptr() not in param_ptrs and t.data_ptr() not in seen:
                seen[t.data_ptr()] = (tuple(t.shape), t.numel() * t.element_size())
            return t

        def unpack(t: torch.Tensor):
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            out = fn()
        # Keep out alive until hooks finish recording.
        _ = out.sum()
        total = sum(nbytes for _, nbytes in seen.values())
        return total, list(seen.values())

    # 1. Vanilla TP rank 0: LN and Dropout run on full (b, s, h).
    x_full = torch.randn(b, s, h, dtype=dtype, requires_grad=True)
    drop_mask_full = (torch.rand(b, s, h) >= 0.1).to(torch.uint8)

    class _MaskDropout(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, mask: torch.Tensor):
            ctx.save_for_backward(mask)
            return x * mask.to(x.dtype) * (1.0 / 0.9)

        @staticmethod
        def backward(ctx, g: torch.Tensor):
            (mask,) = ctx.saved_tensors
            return g * mask.to(g.dtype) * (1.0 / 0.9), None

    def vanilla_tp_rank0():
        y_ln = F.layer_norm(x_full, (h,), ln_w, ln_b, eps=1e-5)
        h1 = F.linear(y_ln, w1_r0, b1_r0)
        h2 = F.gelu(h1)
        y_part = F.linear(h2, w2_r0, None)
        return x_full + _MaskDropout.apply(y_part, drop_mask_full)

    tp_bytes, tp_tensors = run_and_measure(vanilla_tp_rank0)

    # 2. TP+SP rank 0: LN and Dropout run on (b, s/tp, h), and fused ColumnLinearSP saves only shard.
    x_shard = torch.randn(b, s // tp, h, dtype=dtype, requires_grad=True)
    drop_mask_shard = (torch.rand(b, s // tp, h) >= 0.1).to(torch.uint8)
    other_shards = [torch.randn(b, s // tp, h, dtype=dtype) for _ in range(tp - 1)]

    class _Rank0ColLinearSP(torch.autograd.Function):
        @staticmethod
        def forward(ctx, xs: torch.Tensor, w: torch.Tensor, bi: torch.Tensor):
            ctx.save_for_backward(xs, w)
            x_gathered = torch.cat([xs] + other_shards, dim=1)
            return F.linear(x_gathered, w, bi)

        @staticmethod
        def backward(ctx, g: torch.Tensor):
            xs, w = ctx.saved_tensors
            x_gathered = torch.cat([xs] + other_shards, dim=1)
            dx_shard = torch.chunk(g @ w, tp, dim=1)[0]
            dw = g.reshape(-1, g.shape[-1]).t() @ x_gathered.reshape(-1, x_gathered.shape[-1])
            db = g.reshape(-1, g.shape[-1]).sum(dim=0)
            return dx_shard, dw, db

    class _Rank0ReduceScatter(torch.autograd.Function):
        @staticmethod
        def forward(ctx, y_part: torch.Tensor):
            return torch.chunk(y_part, tp, dim=1)[0]

        @staticmethod
        def backward(ctx, g_shard: torch.Tensor):
            return g_shard.repeat(1, tp, 1)

    def tp_sp_rank0():
        y_ln_s = F.layer_norm(x_shard, (h,), ln_w, ln_b, eps=1e-5)
        h1 = _Rank0ColLinearSP.apply(y_ln_s, w1_r0, b1_r0)
        h2 = F.gelu(h1)
        y_part = F.linear(h2, w2_r0, None)
        y_rs = _Rank0ReduceScatter.apply(y_part)
        return x_shard + _MaskDropout.apply(y_rs, drop_mask_shard)

    tpsp_bytes, tpsp_tensors = run_and_measure(tp_sp_rank0)

    # Theoretical SP-region saving for this single MLP sub-block in BF16:
    # LN input (2 s b h) + LN output/FC1 input (2 s b h) + Dropout mask (1 s b h) = 5 s b h
    # Plus BF16 LN mean/rstd stats (2 s b + 2 s b = 4 s b bytes).
    sbh = s * b * h
    expected_sp_bytes_full = 5 * sbh + 4 * s * b
    expected_sp_bytes_sharded = expected_sp_bytes_full // tp
    expected_delta = expected_sp_bytes_full - expected_sp_bytes_sharded
    measured_delta = tp_bytes - tpsp_bytes

    return {
        "b": b,
        "s": s,
        "h": h,
        "d_ff": d_ff,
        "tp": tp,
        "sbh": sbh,
        "tp_saved_bytes": tp_bytes,
        "tpsp_saved_bytes": tpsp_bytes,
        "measured_delta_bytes": measured_delta,
        "expected_delta_bytes": expected_delta,
        "saving_pct": (measured_delta / tp_bytes) * 100.0,
        "ratio_tp_over_tpsp": tp_bytes / tpsp_bytes,
        "tp_tensor_count": len(tp_tensors),
        "tpsp_tensor_count": len(tpsp_tensors),
    }


def main() -> None:
    print("Chapter 3 runnable PyTorch examples (Apple M3 Max arm64 CPU)")
    print(f"PyTorch {torch.__version__}, device=cpu")
    print("-" * 72)

    # 1. ColumnLinear + RowLinear MLP (TP=4)
    for label, dt, tol in [("fp32", torch.float32, 1e-5), ("fp64", torch.float64, 1e-12)]:
        res = verify_mlp_parity(dt, tp=4)
        max_e = max(res.values())
        assert max_e <= tol, f"MLP {label} parity failed: {res}"
        print(f"[PASS] TP=4 MLP ({label}): max_rel_err={max_e:.3e} <= {tol:.0e} "
              f"(fwd={res['fwd_rel_err']:.2e}, dx={res['dx_rel_err']:.2e}, "
              f"dw1={res['dw1_rel_err']:.2e}, dw2={res['dw2_rel_err']:.2e})")

    # 2. TP GQA Attention: both tp <= n_kv_heads and tp > n_kv_heads (KV replication)
    configs = [
        ("TP=4, n_heads=8, n_kv=4 (unique KV)", 4, 8, 4),
        ("TP=8, n_heads=8, n_kv=2 (4x KV replication)", 8, 8, 2),
    ]
    for desc, tp, nh, nkv in configs:
        for label, dt, tol in [("fp32", torch.float32, 1e-5), ("fp64", torch.float64, 1e-12)]:
            res = verify_gqa_parity(dt, tp=tp, n_heads=nh, n_kv_heads=nkv)
            max_e = max(res.values())
            assert max_e <= tol, f"GQA {desc} {label} failed: {res}"
            print(f"[PASS] GQA {desc} ({label}): max_rel_err={max_e:.3e} <= {tol:.0e} "
                  f"(fwd={res['fwd_rel_err']:.2e}, dwk={res['dwk_rel_err']:.2e}, "
                  f"dwv={res['dwv_rel_err']:.2e})")

    # 3. TP+SP MLP residual block (TP=4) with explicit g / g* and LayerNorm grad sync
    for label, dt, tol in [("fp32", torch.float32, 1e-5), ("fp64", torch.float64, 1e-12)]:
        res = verify_tp_sp_parity(dt, tp=4)
        synced_max = max(
            res["fwd_rel_err"], res["dx_rel_err"],
            res["dln_w_synced_err"], res["dln_b_synced_err"],
            res["dw1_rel_err"], res["db1_rel_err"],
            res["dw2_rel_err"], res["db2_rel_err"],
        )
        assert synced_max <= tol, f"TP+SP {label} failed: {res}"
        # Unsynced rank-0 LN gradient MUST disagree substantially with full gradient.
        assert res["dln_w_unsynced_err"] > 1e-1, "Expected unsynced LN grad mismatch"
        print(f"[PASS] TP+SP=4 MLP block ({label}): synced max_rel_err={synced_max:.3e} <= {tol:.0e}; "
              f"unsynced rank-0 dLN_w rel_err={res['dln_w_unsynced_err']:.3f} (proves AllReduce needed)")

    # 4. Real saved_tensors_hooks BF16 activation byte measurement on rank 0
    mem = measure_saved_activation_bytes_rank0(b=2, s=256, h=512, d_ff=2048, tp=4)
    assert mem["measured_delta_bytes"] == mem["expected_delta_bytes"], (
        f"Saved activation delta mismatch: {mem}"
    )
    print(f"[PASS] BF16 saved_tensors_hooks (rank 0, b=2, s=256, h=512, d_ff=2048, tp=4):")
    print(f"       Vanilla TP saved = {mem['tp_saved_bytes']:,} B "
          f"({mem['tp_saved_bytes'] / mem['sbh']:.4f} sbh)")
    print(f"       TP + SP    saved = {mem['tpsp_saved_bytes']:,} B "
          f"({mem['tpsp_saved_bytes'] / mem['sbh']:.4f} sbh)")
    print(f"       Exact reduction  = {mem['measured_delta_bytes']:,} B "
          f"({mem['saving_pct']:.2f}%, {mem['ratio_tp_over_tpsp']:.2f}x smaller), "
          f"matches analytical 5*(1-1/tp)*sbh + LN stats identically")
    print("-" * 72)
    print("All Chapter 3 PyTorch implementation self-tests passed.")


if __name__ == "__main__":
    main()
