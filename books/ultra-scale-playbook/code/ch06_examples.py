"""Executable Chapter 6 examples for Tazi et al., The Ultra-Scale Playbook (2025).

Covers:
  1. PyTorch Expert Parallelism (EP) MoE layer: Top-k router, All-to-All token
     dispatch, local SwiGLU expert FFN compute, All-to-All combine, and exact
     forward + backward gradient parity against an unsharded reference MoE.
  2. DeepSeek-V3 style node-bounded routing (at most M nodes per token) and
     capacity-factor token-dropping analysis under uniform vs Zipf-skewed loads.
  3. 5D Parallelism 3-step configuration solver (memory fit, target GBS, and
     analytical throughput/MFU ranking across 1.34B to 80B models on 8..512 H100s).

Runs locally on Apple M3 Max arm64 CPU using PyTorch + NumPy; cluster H100
timings in the analytical solver model 8xH100 nodes mathematically rather than
executing on an H100 cluster.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# [region: moe_ep_alltoall]
class SwiGLUExpert(nn.Module):
    """Single SwiGLU feed-forward expert: down(silu(gate(x)) * up(x))."""

    def __init__(self, d_model: int, d_ff: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False, dtype=dtype)
        self.w_up = nn.Linear(d_model, d_ff, bias=False, dtype=dtype)
        self.w_down = nn.Linear(d_ff, d_model, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


def ep_moe_forward(
    x_shards: List[torch.Tensor],
    w_gate: torch.Tensor,
    rank_experts: List[List[SwiGLUExpert]],
    top_k: int = 2,
) -> Tuple[List[torch.Tensor], Dict[str, object]]:
    """Simulate EP+DP Mixture-of-Experts forward with explicit All-to-All dispatch/combine.

    Shapes:
      x_shards[r]:       (T_r, H) local token batch on rank r (DP+EP combined)
      w_gate:            (E, H) replicated router weight matrix
      rank_experts[r]:   list of E_local = E // EP SwiGLUExpert modules owned by rank r
    Returns:
      y_shards[r]:       (T_r, H) output hidden states per rank (autograd-differentiable)
      stats:             exact token routing and cross-rank All-to-All counters
    """
    ep = len(x_shards)
    e_local = len(rank_experts[0])
    num_experts = ep * e_local

    # Step 1: Each rank routes its local DP batch independently via top-k softmax.
    dispatch_bufs: List[List[torch.Tensor]] = [[None] * ep for _ in range(ep)]  # type: ignore
    dispatch_meta: List[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = [
        [None] * ep for _ in range(ep)  # type: ignore
    ]
    total_assignments = 0
    remote_assignments = 0

    for src in range(ep):
        x = x_shards[src]                                      # (T_src, H)
        logits = F.linear(x, w_gate)                           # (T_src, E)
        top_vals, top_idx = torch.topk(logits, top_k, dim=-1)  # (T_src, k)
        gates = F.softmax(top_vals, dim=-1)                    # (T_src, k)

        tok_ids = torch.arange(x.shape[0], device=x.device).unsqueeze(1).expand_as(top_idx)
        flat_tok = tok_ids.reshape(-1)                         # (T_src * k,)
        flat_exp = top_idx.reshape(-1)                         # (T_src * k,)
        flat_gate = gates.reshape(-1)                          # (T_src * k,)
        flat_dst = torch.div(flat_exp, e_local, rounding_mode="floor")

        total_assignments += int(flat_tok.numel())
        remote_assignments += int((flat_dst != src).sum().item())

        # Pack outgoing payloads grouped by destination EP rank (All-to-All dispatch).
        for dst in range(ep):
            mask = flat_dst == dst
            sel_tok = flat_tok[mask]
            sel_local_exp = flat_exp[mask] - dst * e_local
            sel_gate = flat_gate[mask]
            dispatch_bufs[src][dst] = x.index_select(0, sel_tok)
            dispatch_meta[src][dst] = (sel_tok, sel_local_exp, sel_gate)

    # Step 2: All-to-All dispatch delivers rank src -> dst payloads; dst runs local experts.
    combine_bufs: List[List[torch.Tensor]] = [[None] * ep for _ in range(ep)]  # type: ignore
    for dst in range(ep):
        for src in range(ep):
            recv_x = dispatch_bufs[src][dst]
            _, sel_local_exp, _ = dispatch_meta[src][dst]
            if recv_x.shape[0] == 0:
                combine_bufs[dst][src] = recv_x
                continue
            out_chunk = torch.zeros_like(recv_x)
            for le in range(e_local):
                emask = sel_local_exp == le
                if emask.any():
                    out_chunk[emask] = rank_experts[dst][le](recv_x[emask])
            combine_bufs[dst][src] = out_chunk

    # Step 3: All-to-All combine returns expert outputs to originating ranks and weighted-sums.
    y_shards: List[torch.Tensor] = []
    for src in range(ep):
        y = torch.zeros_like(x_shards[src])
        for dst in range(ep):
            ret_out = combine_bufs[dst][src]
            if ret_out.shape[0] == 0:
                continue
            sel_tok, _, sel_gate = dispatch_meta[src][dst]
            weighted = ret_out * sel_gate.unsqueeze(-1)
            y = y.index_add(0, sel_tok, weighted)
        y_shards.append(y)

    dispatch_matrix = [
        [int(dispatch_bufs[src][dst].shape[0]) for dst in range(ep)]
        for src in range(ep)
    ]
    stats = {
        "ep": ep,
        "num_experts": num_experts,
        "total_assignments": total_assignments,
        "remote_assignments": remote_assignments,
        "dispatch_matrix": dispatch_matrix,
    }
    return y_shards, stats
# [end]


def reference_moe_forward(
    x_full: torch.Tensor,
    w_gate: torch.Tensor,
    experts: List[SwiGLUExpert],
    top_k: int = 2,
) -> torch.Tensor:
    """Single-device unsharded MoE reference for exact forward and gradient parity."""
    logits = F.linear(x_full, w_gate)
    top_vals, top_idx = torch.topk(logits, top_k, dim=-1)
    gates = F.softmax(top_vals, dim=-1)
    y = torch.zeros_like(x_full)
    for e_id, expert in enumerate(experts):
        tok_pos, slot = torch.where(top_idx == e_id)
        if tok_pos.numel() == 0:
            continue
        out = expert(x_full.index_select(0, tok_pos))
        y = y.index_add(0, tok_pos, out * gates[tok_pos, slot].unsqueeze(-1))
    return y


def verify_ep_parity(
    dtype: torch.dtype = torch.float64,
    ep: int = 4,
    num_experts: int = 8,
    top_k: int = 2,
    t_per_rank: int = 16,
    d_model: int = 32,
    d_ff: int = 64,
    seed: int = 2026,
) -> Dict[str, float]:
    """Compare EP+DP MoE forward outputs and all backward gradients vs unsharded MoE."""
    torch.manual_seed(seed)
    e_local = num_experts // ep

    x_full_ref = torch.randn(ep * t_per_rank, d_model, dtype=dtype, requires_grad=True)
    w_gate_ref = torch.randn(num_experts, d_model, dtype=dtype, requires_grad=True)
    experts_ref = [SwiGLUExpert(d_model, d_ff, dtype) for _ in range(num_experts)]

    # Clone parameters into EP rank shards.
    x_shards = [
        x_full_ref.detach()[r * t_per_rank : (r + 1) * t_per_rank].clone().requires_grad_(True)
        for r in range(ep)
    ]
    w_gate_ep = w_gate_ref.detach().clone().requires_grad_(True)
    rank_experts: List[List[SwiGLUExpert]] = []
    for r in range(ep):
        local_list = []
        for le in range(e_local):
            src_exp = experts_ref[r * e_local + le]
            dup = SwiGLUExpert(d_model, d_ff, dtype)
            dup.load_state_dict(src_exp.state_dict())
            local_list.append(dup)
        rank_experts.append(local_list)

    # Random upstream loss weights to exercise every gradient path non-trivially.
    grad_out = torch.randn(ep * t_per_rank, d_model, dtype=dtype)

    y_ref = reference_moe_forward(x_full_ref, w_gate_ref, experts_ref, top_k=top_k)
    (y_ref * grad_out).sum().backward()

    y_shards, stats = ep_moe_forward(x_shards, w_gate_ep, rank_experts, top_k=top_k)
    y_ep = torch.cat(y_shards, dim=0)
    (y_ep * grad_out).sum().backward()

    dx_ep = torch.cat([xs.grad for xs in x_shards], dim=0)
    max_y = float((y_ep - y_ref).abs().max().item())
    max_dx = float((dx_ep - x_full_ref.grad).abs().max().item())
    max_dw_gate = float((w_gate_ep.grad - w_gate_ref.grad).abs().max().item())

    max_dw_exp = 0.0
    for r in range(ep):
        for le in range(e_local):
            e_ref = experts_ref[r * e_local + le]
            e_ep = rank_experts[r][le]
            for p_ref, p_ep in zip(e_ref.parameters(), e_ep.parameters()):
                if p_ref.grad is None and p_ep.grad is None:
                    continue
                g_ref = torch.zeros_like(p_ref) if p_ref.grad is None else p_ref.grad
                g_ep = torch.zeros_like(p_ep) if p_ep.grad is None else p_ep.grad
                diff = float((g_ep - g_ref).abs().max().item())
                if diff > max_dw_exp:
                    max_dw_exp = diff

    return {
        "max_y_err": max_y,
        "max_dx_err": max_dx,
        "max_dw_gate_err": max_dw_gate,
        "max_dw_expert_err": max_dw_exp,
        "y_norm": float(y_ref.abs().max().item()),
        "dx_norm": float(x_full_ref.grad.abs().max().item()),
        "dw_gate_norm": float(w_gate_ref.grad.abs().max().item()),
        "remote_frac": stats["remote_assignments"] / stats["total_assignments"],
        "total_assignments": float(stats["total_assignments"]),
        "remote_assignments": float(stats["remote_assignments"]),
        "dispatch_matrix": stats["dispatch_matrix"],
    }


# [region: node_bounded_routing]
def simulate_node_bounded_routing(
    num_tokens: int = 8192,
    num_experts: int = 256,
    num_nodes: int = 32,
    top_k: int = 8,
    max_nodes_per_token: int | None = 4,
    zipf_alpha: float = 0.0,
    capacity_factor: float = 1.25,
    hidden_dim: int = 7168,
    dtype_bytes: int = 2,
    seed: int = 42,
    return_loads: bool = False,
) -> Dict[str, float | List[float]]:
    """DeepSeek-V3 style node-bounded routing and inter-node All-to-All byte accounting.

    Places E / num_nodes experts on each node. When max_nodes_per_token = M is set,
    each token first selects the top M nodes (by highest expert logit sum inside
    each node) and then chooses its top_k experts exclusively within those M nodes.
    """
    if num_nodes < 1 or num_experts % num_nodes != 0:
        raise ValueError("num_experts must be a positive multiple of num_nodes")
    e_per_node = num_experts // num_nodes
    if top_k < 1 or top_k > num_experts:
        raise ValueError("top_k must satisfy 1 <= top_k <= num_experts")
    if max_nodes_per_token is not None:
        if max_nodes_per_token < 1:
            raise ValueError("max_nodes_per_token must be >= 1")
        eff_m = min(max_nodes_per_token, num_nodes)
        if eff_m * e_per_node < top_k:
            raise ValueError(
                f"Infeasible node bound: M={eff_m} nodes * {e_per_node} experts/node < top_k={top_k}"
            )

    rng = np.random.default_rng(seed)
    src_nodes = rng.integers(0, num_nodes, size=num_tokens)

    # Router logits: standard Gaussian + optional Zipf popularity bias across experts.
    logits = rng.standard_normal((num_tokens, num_experts))
    if zipf_alpha > 0.0:
        ranks = np.arange(1, num_experts + 1, dtype=np.float64)
        bias = np.log(ranks ** (-zipf_alpha))
        logits = logits + bias[None, :]

    if max_nodes_per_token is not None and max_nodes_per_token < num_nodes:
        # Score each node by the sum of its top-min(2, e_per_node) expert logits.
        grouped = logits.reshape(num_tokens, num_nodes, e_per_node)
        if e_per_node <= 2:
            node_scores = grouped.sum(axis=2)
        else:
            node_scores = np.partition(grouped, -2, axis=2)[:, :, -2:].sum(axis=2)
        keep_nodes = np.argpartition(node_scores, -max_nodes_per_token, axis=1)[
            :, -max_nodes_per_token:
        ]
        node_mask = np.zeros((num_tokens, num_nodes), dtype=bool)
        node_mask[np.arange(num_tokens)[:, None], keep_nodes] = True
        expert_mask = np.repeat(node_mask, e_per_node, axis=1)
        masked_logits = np.where(expert_mask, logits, -1e9)
    else:
        masked_logits = logits

    if top_k == num_experts:
        top_experts = np.broadcast_to(np.arange(num_experts), (num_tokens, num_experts))
    else:
        top_experts = np.argpartition(masked_logits, -top_k, axis=1)[:, -top_k:]
    dst_nodes = top_experts // e_per_node

    # Count distinct remote nodes contacted per token (inter-node deduplicated send).
    remote_distinct = np.empty(num_tokens, dtype=np.int32)
    remote_slots = 0
    for i in range(num_tokens):
        dn = dst_nodes[i]
        rem = dn[dn != src_nodes[i]]
        remote_slots += int(rem.size)
        remote_distinct[i] = int(np.unique(rem).size)

    # Per-expert load & capacity-factor token dropping.
    counts = np.bincount(top_experts.reshape(-1), minlength=num_experts)
    ideal_load = (num_tokens * top_k) / num_experts
    cap = math.ceil(capacity_factor * ideal_load)
    dropped = int(np.maximum(0, counts - cap).sum())
    drop_rate = dropped / (num_tokens * top_k)

    # Inter-node All-to-All bytes (dispatch + combine = 2x) per token on IB fabric:
    # Naive sends per remote slot; deduplicated sends once per distinct remote node.
    bytes_per_tok_dedup = 2.0 * float(remote_distinct.mean()) * hidden_dim * dtype_bytes
    bytes_per_tok_naive = 2.0 * (remote_slots / num_tokens) * hidden_dim * dtype_bytes

    out: Dict[str, float | List[float]] = {
        "mean_distinct_remote_nodes": float(remote_distinct.mean()),
        "max_distinct_remote_nodes": float(remote_distinct.max()),
        "mean_remote_slots": remote_slots / num_tokens,
        "bytes_per_tok_dedup": bytes_per_tok_dedup,
        "bytes_per_tok_naive": bytes_per_tok_naive,
        "max_to_mean_load": float(counts.max() / ideal_load),
        "capacity_limit": float(cap),
        "drop_rate_pct": 100.0 * drop_rate,
    }
    if return_loads:
        sorted_norm = np.sort(counts.astype(np.float64) / ideal_load)[::-1]
        out["sorted_norm_loads"] = [round(float(v), 4) for v in sorted_norm]
    return out
# [end]


# [region: search_5d_config]
@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float     # total parameters in billions
    active_b: float     # active parameters per token (equals params_b for dense)
    layers: int
    hidden: int
    n_heads: int
    n_kv_heads: int
    num_experts: int = 1
    top_k: int = 1
    shared_frac: float = 1.0  # fraction of params outside MoE experts (1.0 for dense)


def estimate_5d_config(
    spec: ModelSpec,
    n_nodes: int,
    tp: int,
    pp: int,
    cp: int,
    zero: int,
    mbs: int,
    seq_len: int = 4096,
    gbs_tokens: int = 1_048_576,
    recompute: str = "selective",
    ep: int = 1,
    gpus_per_node: int = 8,
    hbm_gb: float = 80.0,
) -> Dict[str, float | bool | str]:
    """Evaluate memory fit (decimal GB), exact GBS feasibility, and analytical H100 MFU.

    Uses the playbook's mixed-precision Adam states (16*Psi bytes: 2*Psi BF16 params,
    2*Psi BF16 grads, 12*Psi FP32 master+moments), Korthikanti activation formula,
    1F1B pipeline bubble (PP-1)/GAS, the playbook's measured AllReduce bandwidth for TP,
    and 50 GB/s of IB per GPU for the other axes. The efficiency factors are hand-set guesses.
    For MoE models, non-expert (shared) parameters shard across full DP under ZeRO,
    while routed expert parameters shard by EP and across DP // EP under ZeRO.
    """
    if seq_len <= 0 or gbs_tokens <= 0 or gbs_tokens % seq_len != 0:
        raise ValueError("gbs_tokens must be a positive multiple of seq_len")
    n_gpus = n_nodes * gpus_per_node
    model_group = tp * pp * cp
    if n_gpus % model_group != 0:
        return {"valid": False, "reason": "N_gpus not divisible by TP*PP*CP"}
    dp = n_gpus // model_group
    if ep > 1 and (spec.num_experts % ep != 0 or dp % ep != 0):
        return {"valid": False, "reason": "EP must divide both num_experts and DP"}

    gbs_seqs = gbs_tokens // seq_len
    if gbs_seqs % (dp * mbs) != 0:
        return {"valid": False, "reason": "GBS not divisible by DP*MBS*seq_len"}
    gas = gbs_seqs // (dp * mbs)

    # Static memory per GPU in decimal GB (10^9 B).
    psi = spec.params_b * 1e9
    if spec.num_experts > 1:
        shared_psi = psi * spec.shared_frac
        expert_psi = psi * (1.0 - spec.shared_frac)
        dp_exp = dp // ep
    else:
        shared_psi = psi
        expert_psi = 0.0
        dp_exp = dp

    shared_base = shared_psi / (tp * pp)
    expert_base = expert_psi / (tp * pp * ep)
    base_sharded = shared_base + expert_base

    p_gb = (
        2.0 * shared_base / (dp if zero >= 3 else 1)
        + 2.0 * expert_base / (dp_exp if zero >= 3 else 1)
    ) / 1e9
    g_gb = (
        2.0 * shared_base / (dp if zero >= 2 else 1)
        + 2.0 * expert_base / (dp_exp if zero >= 2 else 1)
    ) / 1e9
    o_gb = (
        12.0 * shared_base / (dp if zero >= 1 else 1)
        + 12.0 * expert_base / (dp_exp if zero >= 1 else 1)
    ) / 1e9

    # Activations per GPU (FlashAttention removes quadratic score term).
    l_local = spec.layers / pp
    if recompute == "full":
        bytes_per_layer = 2.0 * seq_len * mbs * spec.hidden
    else:
        bytes_per_layer = 34.0 * seq_len * mbs * spec.hidden
    # TP+SP shards activations by TP; CP shards by CP; 1F1B holds min(PP, GAS) micro-batches.
    in_flight = min(pp, gas) if pp > 1 else 1
    act_gb = (l_local * bytes_per_layer * in_flight / (tp * cp)) / 1e9
    total_gb = p_gb + g_gb + o_gb + act_gb
    fits = total_gb <= hbm_gb

    # Analytical H100 step time (s) for 1 global batch of gbs_tokens.
    # Peak BF16 H100 Tensor Core = 989 TFLOP/s; realistic dense GEMM ceiling ~47%.
    peak_flops = 989e12
    # Larger hidden width h and micro-batch mbs saturate Tensor Core wave quantization better.
    h_eff = 0.45 + 0.04 * min(1.0, (spec.hidden - 2048.0) / 6144.0)
    mbs_eff = 1.0 - 0.04 * (1.0 / math.sqrt(max(1, mbs)))
    eff_gemm_flops = h_eff * mbs_eff * peak_flops
    recomp_mult = 1.30 if recompute == "full" else 1.0
    total_flops_step = 6.0 * (spec.active_b * 1e9) * gbs_tokens
    t_compute_ideal = (total_flops_step * recomp_mult) / (n_gpus * eff_gemm_flops)
    t_mb = t_compute_ideal / gas

    # Pipeline bubble overhead: 1F1B bubble fraction = (PP - 1) / GAS.
    bubble_ratio = (pp - 1) / gas if pp > 1 else 0.0
    t_bubble = t_compute_ideal * bubble_ratio

    # TP: the playbook's median AllReduce bandwidth on 1 node and on 2 nodes (tiles 28-29).
    # Other axes: one 50 GB/s IB card per GPU, or 300 GB/s NVLink inside a single node.
    bw_tp = 436e9 if tp <= gpus_per_node else 361.7e9
    bw_ib = 50e9
    bw_dp = 300e9 if (n_nodes == 1) else 50e9

    # TP critical-path exposed comms: 4 collectives/layer (fwd+bwd), 2*(TP-1)/TP ring factor.
    tp_bytes_mb = (
        4.0 * l_local * (2.0 * (tp - 1) / tp) * mbs * (seq_len / cp) * spec.hidden * 2.0
        if tp > 1 else 0.0
    )
    t_tp_lat = (4.0 * l_local * gas * (15e-6 if tp <= gpus_per_node else 65e-6)) if tp > 1 else 0.0
    t_tp = (tp_bytes_mb * gas / bw_tp) * 0.70 + t_tp_lat

    # DP/ZeRO gradient sync overlaps ONLY with the final micro-batch backward (2/3 * t_mb).
    # ZeRO-3 prefetches weights per layer (3*Psi volume; cached across GAS if keep_weights).
    dp_ring = (dp - 1) / dp if dp > 1 else 0.0
    if zero == 3:
        dp_bytes_step = 3.0 * (2.0 * base_sharded) * dp_ring * (1.0 + 0.15 * (gas - 1))
        t_dp_raw = dp_bytes_step / bw_dp + (2.0 * l_local * 45e-6 if dp > 1 else 0.0)
        t_dp_exposed = max(0.0, t_dp_raw - 0.65 * t_compute_ideal) + 0.08 * t_dp_raw
    else:
        dp_bytes_step = 2.0 * (2.0 * base_sharded) * dp_ring
        t_dp_raw = dp_bytes_step / bw_dp + (120e-6 * math.log2(max(2, dp)) if dp > 1 else 0.0)
        t_dp_exposed = max(0.0, t_dp_raw - (2.0 / 3.0) * t_mb) + 0.06 * t_dp_raw

    # PP P2P activation transfer across stage boundaries (mostly overlapped in 1F1B steady state).
    pp_bytes = (2.0 * mbs * (seq_len / cp) * spec.hidden * 2.0 * gas) if pp > 1 else 0.0
    t_pp_comm = (pp_bytes / bw_ib) * 0.25 + (2.0 * gas * 35e-6 if pp > 1 else 0.0)

    # CP Ring Attention P2P KV transfer (for CP > 1).
    kv_ratio = spec.n_kv_heads / spec.n_heads
    cp_bytes = (
        l_local * 3.0 * (cp - 1) * 4.0 * mbs * (seq_len / cp) * (spec.hidden * kv_ratio) * gas
        if cp > 1 else 0.0
    )
    t_cp_comm = max(0.0, (cp_bytes / bw_ib) - 0.25 * t_compute_ideal)

    # Inter-node NCCL SM contention overhead (~4% when inter-node collectives are active).
    inter_node = n_nodes > 1 and (dp > 1 or pp > 1 or tp > gpus_per_node or cp > 1)
    sm_contention = 1.04 if inter_node else 1.0

    t_step = (t_compute_ideal * sm_contention) + t_bubble + t_tp + t_dp_exposed + t_pp_comm + t_cp_comm
    mfu = (total_flops_step / (n_gpus * peak_flops * t_step)) * 100.0

    return {
        "valid": True,
        "fits": fits,
        "tp": tp,
        "pp": pp,
        "cp": cp,
        "dp": dp,
        "ep": ep,
        "zero": zero,
        "mbs": mbs,
        "gas": gas,
        "recompute": recompute,
        "param_gb": round(p_gb, 3),
        "grad_gb": round(g_gb, 3),
        "opt_gb": round(o_gb, 3),
        "act_gb": round(act_gb, 3),
        "total_gb": round(total_gb, 3),
        "bubble_pct": round(100.0 * bubble_ratio / (1.0 + bubble_ratio), 2),
        "t_compute_ms": round(1e3 * t_compute_ideal * sm_contention, 2),
        "t_bubble_ms": round(1e3 * t_bubble, 2),
        "t_tp_ms": round(1e3 * t_tp, 2),
        "t_dp_ms": round(1e3 * t_dp_exposed, 2),
        "t_pp_ms": round(1e3 * t_pp_comm, 2),
        "t_cp_ms": round(1e3 * t_cp_comm, 2),
        "t_step_ms": round(1e3 * t_step, 2),
        "mfu_pct": round(mfu, 2),
    }


def find_best_5d_config(
    spec: ModelSpec,
    n_nodes: int,
    seq_len: int = 4096,
    gbs_tokens: int = 1_048_576,
    hbm_gb: float = 80.0,
) -> Dict[str, float | bool | str] | None:
    """Search valid (TP, PP, CP, ZeRO, MBS, Recompute) tuples following the 3-step recipe."""
    best: Dict[str, float | bool | str] | None = None
    for tp in (1, 2, 4, 8, 16):
        for pp in (1, 2, 4, 8, 16, 32):
            for cp in (1, 2):
                for zero in (0, 1, 2, 3):
                    for mbs in (1, 2, 4, 8):
                        for rec in ("selective", "full"):
                            res = estimate_5d_config(
                                spec, n_nodes, tp, pp, cp, zero, mbs,
                                seq_len=seq_len, gbs_tokens=gbs_tokens,
                                recompute=rec, hbm_gb=hbm_gb,
                            )
                            if not res.get("valid") or not res.get("fits"):
                                continue
                            if best is None or float(res["mfu_pct"]) > float(best["mfu_pct"]):
                                best = res
    return best
# [end]


def main() -> None:
    print("=== Chapter 6 Executable Examples (Apple M3 Max arm64 CPU, PyTorch) ===")
    print("Note: Multi-GPU cluster H100 numbers are modeled analytically; all MoE EP")
    print("      forward/backward parity and routing simulations execute locally on CPU.\n")

    # 1. Exact PyTorch EP+DP MoE forward + backward parity (FP64 and FP32).
    for dt_name, dt in (("FP64", torch.float64), ("FP32", torch.float32)):
        res = verify_ep_parity(dtype=dt, ep=4, num_experts=8, top_k=2, t_per_rank=16)
        eps = torch.finfo(dt).eps
        tol = 500.0 * eps * max(res["y_norm"], res["dx_norm"], res["dw_gate_norm"])
        assert res["max_y_err"] <= tol, f"{dt_name} forward error {res['max_y_err']} > {tol}"
        assert res["max_dx_err"] <= tol, f"{dt_name} dX error {res['max_dx_err']} > {tol}"
        assert res["max_dw_gate_err"] <= tol, f"{dt_name} dW_gate error {res['max_dw_gate_err']} > {tol}"
        assert res["max_dw_expert_err"] <= tol, f"{dt_name} dW_exp error {res['max_dw_expert_err']} > {tol}"
        print(
            f"[EP MoE Parity {dt_name}] E=8, EP=4, top-2: "
            f"max|dY|={res['max_y_err']:.2e}, max|dX|={res['max_dx_err']:.2e}, "
            f"max|dW_gate|={res['max_dw_gate_err']:.2e}, max|dW_exp|={res['max_dw_expert_err']:.2e}, "
            f"remote={100*res['remote_frac']:.1f}% (tol={tol:.2e}) PASS"
        )

    # 2. DeepSeek-V3 style node-bounded routing vs unconstrained & Zipf skew.
    print("\n[Node-Bounded Routing: E=256 experts, 32 nodes, top-8, h=7168 BF16]")
    for label, m_cap, alpha, cf in [
        ("Unconstrained Uniform", None, 0.0, 1.25),
        ("DeepSeek-V3 M=4 Uniform", 4, 0.0, 1.25),
        ("Tight M=2 Uniform", 2, 0.0, 1.25),
        ("Single-node M=1 Uniform", 1, 0.0, 1.25),
        ("Moderate Zipf (a=0.35) CF=1.25", 4, 0.35, 1.25),
        ("Moderate Zipf (a=0.35) CF=2.00", 4, 0.35, 2.00),
        ("Severe Zipf (a=0.80) CF=1.25", 4, 0.80, 1.25),
    ]:
        r = simulate_node_bounded_routing(
            num_tokens=8192, num_experts=256, num_nodes=32, top_k=8,
            max_nodes_per_token=m_cap, zipf_alpha=alpha, capacity_factor=cf,
        )
        print(
            f"  {label:30s} | mean_rem_nodes={r['mean_distinct_remote_nodes']:.2f} "
            f"(max={int(r['max_distinct_remote_nodes'])}) | "
            f"IB={r['bytes_per_tok_dedup']/1e3:6.1f} KB/tok | "
            f"max/mean={r['max_to_mean_load']:.2f}x | drop={r['drop_rate_pct']:5.2f}%"
        )

    # 3. 3-Step 5D Configuration Solver across cluster sizes.
    print("\n[5D Analytical Config Solver: GBS=1M tokens, seq_len=4096, 80 GB H100]")
    models = [
        ModelSpec("1.34B", 1.34, 1.34, 24, 2048, 16, 16),
        ModelSpec("8.86B", 8.86, 8.86, 32, 4096, 32, 8),
        ModelSpec("80.0B", 80.0, 80.0, 80, 8192, 64, 8),
    ]
    for spec in models:
        for nodes in (1, 4, 16, 64):
            best = find_best_5d_config(spec, nodes)
            if best is None:
                print(f"  {spec.name:5s} @ {nodes:2d} nodes ({nodes*8:3d} GPUs): OOM (no valid config fits 80 GB)")
            else:
                print(
                    f"  {spec.name:5s} @ {nodes:2d} nodes ({nodes*8:3d} GPUs): "
                    f"DP={best['dp']} TP={best['tp']} PP={best['pp']} CP={best['cp']} "
                    f"ZeRO-{best['zero']} MBS={best['mbs']} GAS={best['gas']} ({best['recompute']}) "
                    f"| mem={best['total_gb']:5.1f} GB | est MFU={best['mfu_pct']:5.2f}%"
                )


if __name__ == "__main__":
    main()
