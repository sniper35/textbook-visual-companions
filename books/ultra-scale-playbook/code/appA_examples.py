"""Executable companion examples for Appendices A0-A3 of The Ultra-Scale Playbook.

Runs locally on Apple M3 Max arm64 CPU with PyTorch and NumPy (no CUDA/NCCL cluster
required). Implements and verifies:
  1. Simulated multi-rank collective communication library (Broadcast, Reduce, Gather,
     AllGather, Scatter, ReduceScatter, Ring AllReduce = ReduceScatter + AllGather,
     Binary Tree AllReduce, and All-to-All) with exact per-rank byte accounting and
     Ring-vs-Tree alpha-beta latency crossover.
  2. Local PyTorch CPU profiler (torch.profiler) on F.layer_norm plus an asynchronous
     dispatch worker-queue demonstration of why unsynchronized host timers under-report
     true execution latency.
  3. Unified Appendix A2 LLM scaling calculator and Appendix A3 compute/communication
     overlap inequality solver for DP, ZeRO-3/FSDP, TP, and PP.
"""
from __future__ import annotations

import concurrent.futures
import math
import statistics
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, schedule


# [region: ring_collectives]
@dataclass
class CommStats:
    """Exact per-rank communication accounting for simulated collectives."""

    n_ranks: int
    sent_bytes_per_rank: List[int]
    recv_bytes_per_rank: List[int]
    steps: int

    @property
    def max_sent_bytes(self) -> int:
        return max(self.sent_bytes_per_rank)

    @property
    def max_recv_bytes(self) -> int:
        return max(self.recv_bytes_per_rank)


def sim_broadcast(tensors: List[torch.Tensor], src: int = 0) -> Tuple[List[torch.Tensor], CommStats]:
    """Broadcast tensor from src to all ranks (star topology accounting)."""
    n = len(tensors)
    nbytes = tensors[src].numel() * tensors[src].element_size()
    out = [tensors[src].clone() for _ in range(n)]
    sent = [0] * n
    recv = [0] * n
    if n > 1:
        sent[src] = (n - 1) * nbytes
        for r in range(n):
            if r != src:
                recv[r] = nbytes
    return out, CommStats(n, sent, recv, steps=0 if n <= 1 else 1)


def sim_reduce(tensors: List[torch.Tensor], dst: int = 0) -> Tuple[List[torch.Tensor], CommStats]:
    """Sum tensors from all ranks onto dst; non-dst ranks keep their local tensors."""
    n = len(tensors)
    nbytes = tensors[0].numel() * tensors[0].element_size()
    out = [t.clone() for t in tensors]
    total = torch.stack(tensors, dim=0).sum(dim=0)
    out[dst] = total
    sent = [0] * n
    recv = [0] * n
    if n > 1:
        recv[dst] = (n - 1) * nbytes
        for r in range(n):
            if r != dst:
                sent[r] = nbytes
    return out, CommStats(n, sent, recv, steps=0 if n <= 1 else 1)


def sim_gather(tensors: List[torch.Tensor], dst: int = 0) -> Tuple[List[List[torch.Tensor] | None], CommStats]:
    """Gather one chunk from each rank into a list on dst."""
    n = len(tensors)
    nbytes = tensors[0].numel() * tensors[0].element_size()
    out: List[List[torch.Tensor] | None] = [None] * n
    out[dst] = [t.clone() for t in tensors]
    sent = [0] * n
    recv = [0] * n
    if n > 1:
        recv[dst] = (n - 1) * nbytes
        for r in range(n):
            if r != dst:
                sent[r] = nbytes
    return out, CommStats(n, sent, recv, steps=0 if n <= 1 else 1)


def sim_scatter(src_list: List[torch.Tensor], src: int = 0) -> Tuple[List[torch.Tensor], CommStats]:
    """Scatter chunk i from src_list on rank src to rank i."""
    n = len(src_list)
    nbytes = src_list[0].numel() * src_list[0].element_size()
    out = [src_list[r].clone() for r in range(n)]
    sent = [0] * n
    recv = [0] * n
    if n > 1:
        sent[src] = (n - 1) * nbytes
        for r in range(n):
            if r != src:
                recv[r] = nbytes
    return out, CommStats(n, sent, recv, steps=0 if n <= 1 else 1)


def ring_reduce_scatter(tensors: List[torch.Tensor]) -> Tuple[List[torch.Tensor], CommStats]:
    """Bandwidth-optimal Ring ReduceScatter across N ranks in N - 1 steps.

    Each rank r starts with a 1D tensor of length K (divisible by N) split into N chunks
    of length K / N. After N - 1 ring hops, rank r owns the globally summed chunk r.
    Exact bytes sent and received per rank: ((N - 1) / N) * M.
    """
    n = len(tensors)
    if n == 0:
        raise ValueError("ring_reduce_scatter requires at least one rank tensor")
    for r, t in enumerate(tensors):
        if t.numel() % n != 0:
            raise ValueError(f"rank {r} tensor length {t.numel()} must be divisible by world size {n}")
    elem_bytes = tensors[0].element_size()
    chunks = [list(t.clone().chunk(n)) for t in tensors]
    sent = [0] * n
    recv = [0] * n
    if n == 1:
        return [chunks[0][0]], CommStats(1, sent, recv, steps=0)

    chunk_bytes = chunks[0][0].numel() * elem_bytes
    for step in range(n - 1):
        # Stage all outgoing sends simultaneously before applying additions.
        in_flight: Dict[int, Tuple[int, torch.Tensor]] = {}
        for r in range(n):
            send_idx = (r - step) % n
            nxt = (r + 1) % n
            in_flight[nxt] = (send_idx, chunks[r][send_idx].clone())
            sent[r] += chunk_bytes
            recv[nxt] += chunk_bytes
        for r in range(n):
            recv_idx, payload = in_flight[r]
            chunks[r][recv_idx] = chunks[r][recv_idx] + payload

    # After N - 1 hops, rank r holds the full sum at index (r + 1) % n.
    # Re-index so rank r returns its owned reduced chunk (r + 1) % n along with index.
    owned = [chunks[r][(r + 1) % n].clone() for r in range(n)]
    return owned, CommStats(n, sent, recv, steps=n - 1)


def ring_all_gather(owned_chunks: List[torch.Tensor], start_offsets: List[int] | None = None) -> Tuple[List[torch.Tensor], CommStats]:
    """Bandwidth-optimal Ring AllGather across N ranks in N - 1 steps.

    Each rank starts with 1 chunk of size M / N (at slot start_offsets[r], defaulting to r)
    and circulates chunks clockwise until every rank holds the concatenated length-K tensor.
    Exact bytes sent and received per rank: ((N - 1) / N) * M.
    """
    n = len(owned_chunks)
    elem_bytes = owned_chunks[0].element_size()
    chunk_bytes = owned_chunks[0].numel() * elem_bytes
    offsets = start_offsets if start_offsets is not None else list(range(n))
    slots: List[List[torch.Tensor | None]] = [[None] * n for _ in range(n)]
    for r in range(n):
        slots[r][offsets[r]] = owned_chunks[r].clone()

    sent = [0] * n
    recv = [0] * n
    for step in range(n - 1):
        in_flight: Dict[int, Tuple[int, torch.Tensor]] = {}
        for r in range(n):
            send_idx = (offsets[r] - step) % n
            nxt = (r + 1) % n
            buf = slots[r][send_idx]
            assert buf is not None
            in_flight[nxt] = (send_idx, buf.clone())
            sent[r] += chunk_bytes
            recv[nxt] += chunk_bytes
        for r in range(n):
            recv_idx, payload = in_flight[r]
            slots[r][recv_idx] = payload

    out = [torch.cat([c for c in slots[r] if c is not None], dim=0) for r in range(n)]
    return out, CommStats(n, sent, recv, steps=max(0, n - 1))


def ring_all_reduce(tensors: List[torch.Tensor]) -> Tuple[List[torch.Tensor], CommStats]:
    """Ring AllReduce = Ring ReduceScatter + Ring AllGather in 2 * (N - 1) steps.

    Total bytes sent and received per rank: 2 * ((N - 1) / N) * M.
    """
    n = len(tensors)
    rs_chunks, rs_stats = ring_reduce_scatter(tensors)
    offsets = [(r + 1) % n for r in range(n)]
    ag_full, ag_stats = ring_all_gather(rs_chunks, start_offsets=offsets)
    total_sent = [a + b for a, b in zip(rs_stats.sent_bytes_per_rank, ag_stats.sent_bytes_per_rank)]
    total_recv = [a + b for a, b in zip(rs_stats.recv_bytes_per_rank, ag_stats.recv_bytes_per_rank)]
    return ag_full, CommStats(n, total_sent, total_recv, steps=rs_stats.steps + ag_stats.steps)


def tree_all_reduce(tensors: List[torch.Tensor]) -> Tuple[List[torch.Tensor], CommStats]:
    """Binomial-tree AllReduce (log2 N reduce up + log2 N broadcast down) for power-of-2 N."""
    n = len(tensors)
    assert n >= 1 and (n & (n - 1)) == 0, "tree_all_reduce expects power-of-two N"
    nbytes = tensors[0].numel() * tensors[0].element_size()
    buf = [t.clone() for t in tensors]
    sent = [0] * n
    recv = [0] * n
    if n == 1:
        return buf, CommStats(1, sent, recv, steps=0)

    levels = int(math.log2(n))
    # Upward tree reduction to rank 0.
    for lvl in range(levels):
        stride = 1 << lvl
        for r in range(0, n, 2 * stride):
            partner = r + stride
            buf[r] = buf[r] + buf[partner]
            sent[partner] += nbytes
            recv[r] += nbytes
    # Downward tree broadcast from rank 0.
    for lvl in reversed(range(levels)):
        stride = 1 << lvl
        for r in range(0, n, 2 * stride):
            partner = r + stride
            buf[partner] = buf[r].clone()
            sent[r] += nbytes
            recv[partner] += nbytes
    return buf, CommStats(n, sent, recv, steps=2 * levels)


def sim_all_to_all(send_chunks: List[List[torch.Tensor]]) -> Tuple[List[List[torch.Tensor]], CommStats]:
    """All-to-All personalized exchange: rank r sends chunk j to rank j (j != r)."""
    n = len(send_chunks)
    chunk_bytes = send_chunks[0][0].numel() * send_chunks[0][0].element_size()
    recv_chunks: List[List[torch.Tensor]] = [[torch.empty(0)] * n for _ in range(n)]
    sent = [0] * n
    recv = [0] * n
    for r in range(n):
        for j in range(n):
            recv_chunks[j][r] = send_chunks[r][j].clone()
            if r != j:
                sent[r] += chunk_bytes
                recv[j] += chunk_bytes
    return recv_chunks, CommStats(n, sent, recv, steps=0 if n <= 1 else 1)


def ring_vs_tree_latency(
    n_ranks: int,
    msg_bytes: float,
    alpha_s: float,
    bw_Bps: float,
) -> Dict[str, float]:
    """Alpha-beta latency model comparing Ring and unpipelined Binary Tree AllReduce.

    Ring:         T_ring = 2 * (N - 1) * alpha + 2 * ((N - 1) / N) * (M / BW)
    Binary Tree:  T_tree = 2 * log2(N) * alpha + 2 * log2(N) * (M / BW)   (unpipelined)
    """
    logn = math.log2(n_ranks) if n_ranks > 1 else 0.0
    ring_factor = (n_ranks - 1) / n_ranks if n_ranks > 1 else 0.0
    t_ring = 2.0 * (n_ranks - 1) * alpha_s + 2.0 * ring_factor * (msg_bytes / bw_Bps)
    t_tree = 2.0 * logn * alpha_s + 2.0 * logn * (msg_bytes / bw_Bps)
    # Closed-form crossover where T_ring == T_tree (valid for N >= 4 where N - 1 > log2 N):
    if n_ranks >= 4:
        m_cross_tree = alpha_s * bw_Bps * ((n_ranks - 1) - logn) / (logn - ring_factor)
    else:
        m_cross_tree = 0.0
    return {
        "t_ring_s": t_ring,
        "t_tree_s": t_tree,
        "m_cross_bytes": m_cross_tree,
        "latency_ratio_ring_over_tree": (n_ranks - 1) / logn if logn > 0 else 1.0,
    }
# [end]


# [region: profiler_async_trap]
def run_cpu_profiler_and_async_trap(
    rows: int = 2048,
    cols: int = 2048,
    trials: int = 20,
    ops_per_trial: int = 4,
) -> Dict[str, float]:
    """Run real PyTorch CPU profiler on F.layer_norm and demonstrate the async timing trap.

    On CUDA GPUs, Python launches kernels asynchronously onto a GPU stream, so time.time()
    around a kernel call measures only host launch overhead unless torch.cuda.synchronize()
    or torch.cuda.Event is used. On Apple M3 Max CPU (where PyTorch CPU ops execute
    synchronously), we profile real F.layer_norm with torch.profiler and reproduce the
    exact host-vs-device async queue mechanism with a dedicated worker thread stream.
    """
    torch.manual_seed(42)
    x = torch.randn(rows, cols, dtype=torch.float32)

    # 1. Real PyTorch Profiler trace on F.layer_norm (schedule matching Appendix A1).
    with profile(
        activities=[ProfilerActivity.CPU],
        schedule=schedule(wait=1, warmup=3, active=2, repeat=1),
        record_shapes=True,
    ) as prof:
        for _ in range(6):
            _ = F.layer_norm(x, (cols,))
            prof.step()

    events = prof.key_averages()
    ln_total_us = 0.0
    self_cpu_total_us = 0.0
    for evt in events:
        self_cpu_total_us += float(evt.self_cpu_time_total)
        if "layer_norm" in evt.key:
            ln_total_us = max(ln_total_us, float(evt.cpu_time_total))

    # 2. Asynchronous stream dispatch trap: host thread enqueues kernels onto a worker
    #    stream without waiting (unsynced) versus waiting on the stream barrier (synced).
    def _device_kernel(tensor: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(tensor, (cols,))

    unsynced_ms: List[float] = []
    synced_ms: List[float] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as stream:
        # Warmup stream.
        stream.submit(_device_kernel, x).result()
        for _ in range(trials):
            t0 = time.perf_counter()
            futs = [stream.submit(_device_kernel, x) for _ in range(ops_per_trial)]
            t_dispatch = time.perf_counter()
            for f in futs:
                f.result()
            t_sync = time.perf_counter()
            unsynced_ms.append((t_dispatch - t0) * 1e3)
            synced_ms.append((t_sync - t0) * 1e3)

    def _med_iqr(vals: List[float]) -> Tuple[float, float]:
        s = sorted(vals)
        q1 = s[len(s) // 4]
        q3 = s[(3 * len(s)) // 4]
        return statistics.median(s), q3 - q1

    med_u, iqr_u = _med_iqr(unsynced_ms)
    med_s, iqr_s = _med_iqr(synced_ms)
    return {
        "rows": rows,
        "cols": cols,
        "profiler_self_cpu_total_us": self_cpu_total_us,
        "profiler_layer_norm_us": ln_total_us,
        "unsynced_median_ms": med_u,
        "unsynced_iqr_ms": iqr_u,
        "synced_median_ms": med_s,
        "synced_iqr_ms": iqr_s,
        "underreport_factor": med_s / max(med_u, 1e-9),
    }
# [end]


# [region: overlap_solver]
def llm_scale_metrics(
    num_params: float,
    num_tokens: float,
    mfu: float = 0.45,
    peak_tflops: float = 989.0,
    storage_bw_gbps: float = 100.0,
) -> Dict[str, float]:
    """Appendix A2 LLM training scale calculator (C = 6 N D, GPU-hours, Adam checkpoint)."""
    total_flops = 6.0 * num_params * num_tokens
    achieved_flops_s = mfu * peak_tflops * 1e12
    gpu_hours = total_flops / (achieved_flops_s * 3600.0)
    # Mixed-precision Adam checkpoint: 2N BF16 weights + 12N FP32 (master + m + v) = 14N bytes
    # (or 16N bytes if BF16 gradients are included in live static memory).
    ckpt_weights_opt_gb = (14.0 * num_params) / 1e9
    static_mem_gb = (16.0 * num_params) / 1e9
    ckpt_write_s = ckpt_weights_opt_gb / storage_bw_gbps
    return {
        "total_flops": total_flops,
        "gpu_hours": gpu_hours,
        "ckpt_weights_opt_gb": ckpt_weights_opt_gb,
        "static_mem_gb": static_mem_gb,
        "ckpt_write_s": ckpt_write_s,
    }


def appendix_a3_overlap(
    h: int,
    num_layers: int,
    seq_len: int,
    mbs: int,
    gas: int,
    dp: int,
    tp: int,
    pp: int,
    peak_flops: float,
    bw_dp: float,
    bw_tp: float,
    bw_pp: float,
    bytes_per_elem: int = 2,
) -> Dict[str, float]:
    """Unified Appendix A3 compute/communication overlap inequality solver.

    Computes exact T_comm / T_comp ratios for DP, ZeRO-3/FSDP, TP, and PP using the
    GLU 16 * h^2 Transformer block convention from tiles 65-67, keeping element byte
    width b explicit (b = 2 for BF16 physical bytes/s; b = 1 reproduces the playbook's
    element-form ratios when bandwidth is stated in elements/s).
    """
    b = float(bytes_per_elem)
    local_tokens_micro = float(seq_len * mbs)
    layers_per_pp = max(1.0, num_layers / float(pp))

    # 1. Data Parallelism (DP): with no_sync() the AllReduce runs only during the LAST
    #    micro-batch's backward pass (4 * N * seq * mbs FLOPs), so gas is not in the ratio.
    #    N cancels. What sticks out is one stall per step, shared by gas micro-batches (6 N T each).
    dp_ring = (dp - 1.0) / dp if dp > 1 else 0.0
    ratio_dp = (b / (2.0 * local_tokens_micro)) * dp_ring * (peak_flops / bw_dp)
    dp_stall_frac = max(0.0, ratio_dp - 1.0) * 4.0 / (6.0 * gas)
    dp_min_tokens = (b / 2.0) * dp_ring * (peak_flops / bw_dp)

    # 2. ZeRO-3 / FSDP: per-layer AllGather (16 h^2 params) vs forward compute (32 h^2 * seq * mbs).
    ratio_zero3 = (b / (2.0 * local_tokens_micro)) * dp_ring * (peak_flops / bw_dp)
    zero3_min_tokens = (b / 2.0) * dp_ring * (peak_flops / bw_dp)

    # 3. Tensor Parallelism (TP): AllGather (seq * mbs * h) vs h^2 linear compute (2 * seq * mbs * h^2 / TP).
    ratio_tp = (b * (tp - 1.0) / (2.0 * h)) * (peak_flops / bw_tp)
    tp_max = math.floor(1.0 + (2.0 * h / b) * (bw_tp / peak_flops))

    # 4. Pipeline Parallelism (PP): P2P activation hop (seq * mbs * h) vs next stage compute.
    ratio_pp = (b * peak_flops) / (32.0 * h * layers_per_pp * bw_pp)
    pp_min_layers = (b * peak_flops) / (32.0 * h * bw_pp)

    return {
        "ratio_dp": ratio_dp,
        "dp_min_tokens": dp_min_tokens,
        "dp_stall_frac": dp_stall_frac,
        "ratio_zero3": ratio_zero3,
        "zero3_min_tokens": zero3_min_tokens,
        "ratio_tp": ratio_tp,
        "tp_max": float(tp_max),
        "ratio_pp": ratio_pp,
        "pp_min_layers": pp_min_layers,
    }
# [end]


def main() -> None:
    print("=== Appendix A0-A3 Executable Verification (Apple M3 Max arm64 CPU) ===")
    print(f"PyTorch {torch.__version__}, NumPy {np.__version__}\n")

    # 1. Verify exact playbook 3-rank examples (tiles 57-61) and N = 1, 2, 4, 8 Ring/Tree/A2A.
    print("[1] Collectives: numerical parity & exact byte accounting")
    rs_inputs = [
        torch.cat([
            torch.tensor([(r + 1) * i for i in range(1, 3)], dtype=torch.float64) ** (j + 1)
            for j in range(3)
        ])
        for r in range(3)
    ]
    rs_out, rs_st = ring_reduce_scatter(rs_inputs)
    # Note: ring_reduce_scatter assigns chunk (r + 1) % 3 to rank r; collect by chunk index.
    by_chunk = {(r + 1) % 3: rs_out[r].tolist() for r in range(3)}
    assert by_chunk[0] == [6.0, 12.0], by_chunk
    assert by_chunk[1] == [14.0, 56.0], by_chunk
    assert by_chunk[2] == [36.0, 288.0], by_chunk
    print(f"  Playbook 3-rank ReduceScatter verified: chunk0={by_chunk[0]}, chunk1={by_chunk[1]}, chunk2={by_chunk[2]}")

    torch.manual_seed(7)
    for n in [1, 2, 4, 8]:
        k = 64  # divisible by 1, 2, 4, 8
        xs = [torch.randn(k, dtype=torch.float64) for _ in range(n)]
        msg_bytes = k * 8
        ref_sum = torch.stack(xs, dim=0).sum(dim=0)

        # Broadcast
        b_out, b_st = sim_broadcast(xs, src=0)
        assert all(torch.equal(t, xs[0]) for t in b_out)
        # Reduce
        r_out, r_st = sim_reduce(xs, dst=0)
        assert torch.allclose(r_out[0], ref_sum, atol=1e-13, rtol=0)
        # Ring ReduceScatter + AllGather = Ring AllReduce
        ar_out, ar_st = ring_all_reduce(xs)
        max_err = max((t - ref_sum).abs().max().item() for t in ar_out)
        expected_ar_bytes = 2 * (n - 1) * (msg_bytes // n)
        assert max_err < 1e-13, max_err
        assert all(s == expected_ar_bytes for s in ar_st.sent_bytes_per_rank)
        assert all(r == expected_ar_bytes for r in ar_st.recv_bytes_per_rank)
        assert ar_st.steps == 2 * (n - 1)
        # Tree AllReduce
        tr_out, tr_st = tree_all_reduce(xs)
        max_tr_err = max((t - ref_sum).abs().max().item() for t in tr_out)
        assert max_tr_err < 1e-13, max_tr_err
        # All-to-All
        a2a_in = [list(x.chunk(n)) for x in xs]
        a2a_out, a2a_st = sim_all_to_all(a2a_in)
        expected_a2a_bytes = (n - 1) * (msg_bytes // n)
        assert all(s == expected_a2a_bytes for s in a2a_st.sent_bytes_per_rank)
        for j in range(n):
            for r in range(n):
                assert torch.equal(a2a_out[j][r], a2a_in[r][j])
        print(
            f"  N={n}: RingAR steps={ar_st.steps:2d}, bytes/rank={ar_st.max_sent_bytes:4d} "
            f"(2(N-1)/N*M={expected_ar_bytes:4d}), err={max_err:.2e}; "
            f"TreeAR steps={tr_st.steps:2d}; A2A bytes/rank={a2a_st.max_sent_bytes:3d}"
        )

    # Ring vs Tree crossover on 64-GPU IB (50 GB/s, alpha=10 us) and 8-GPU NVLink (450 GB/s, alpha=5 us)
    ib_x = ring_vs_tree_latency(64, 1e6, alpha_s=10e-6, bw_Bps=50e9)
    nv_x = ring_vs_tree_latency(8, 1e6, alpha_s=5e-6, bw_Bps=450e9)
    print(
        f"  Ring vs Binary-Tree crossover: N=64 IB(50GB/s, 10us) M*={ib_x['m_cross_bytes']/1e6:.3f} MB "
        f"(lat ratio {ib_x['latency_ratio_ring_over_tree']:.2f}x); "
        f"N=8 NVLink(450GB/s, 5us) M*={nv_x['m_cross_bytes']/1e6:.3f} MB\n"
    )

    # 2. Local PyTorch CPU profiler + async dispatch trap.
    print("[2] PyTorch CPU Profiler & Async Launch Timing Trap (Apple M3 Max CPU)")
    prof_res = run_cpu_profiler_and_async_trap()
    print(
        f"  F.layer_norm ({prof_res['rows']}x{prof_res['cols']} FP32): "
        f"profiler self_cpu_total={prof_res['profiler_self_cpu_total_us']:.1f} us, "
        f"layer_norm_total={prof_res['profiler_layer_norm_us']:.1f} us"
    )
    print(
        f"  Async stream trap (20 trials x 4 ops): unsynced median={prof_res['unsynced_median_ms']:.4f} ms "
        f"(IQR {prof_res['unsynced_iqr_ms']:.4f} ms) vs synced median={prof_res['synced_median_ms']:.3f} ms "
        f"(IQR {prof_res['synced_iqr_ms']:.3f} ms) -> {prof_res['underreport_factor']:.1f}x under-report\n"
    )

    # 3. Appendix A2 LLM Scales & Appendix A3 Overlap Inequalities.
    print("[3] Appendix A2 Scales & Appendix A3 Overlap Solver (H100 989 TFLOP/s BF16)")
    models = [
        ("Llama-8B", 8e9, 15e12, 4096, 32),
        ("Llama-70B", 70e9, 15e12, 8192, 80),
        ("Llama-405B", 405e9, 15.6e12, 16384, 126),
    ]
    for name, n_p, n_t, h, layers in models:
        sc = llm_scale_metrics(n_p, n_t, mfu=0.45, peak_tflops=989.0)
        ov_nv = appendix_a3_overlap(
            h=h, num_layers=layers, seq_len=4096, mbs=1, gas=8, dp=64, tp=8, pp=8,
            peak_flops=989e12, bw_dp=50e9, bw_tp=450e9, bw_pp=50e9, bytes_per_elem=2,
        )
        ov_ib = appendix_a3_overlap(
            h=h, num_layers=layers, seq_len=4096, mbs=1, gas=8, dp=64, tp=8, pp=8,
            peak_flops=989e12, bw_dp=50e9, bw_tp=50e9, bw_pp=50e9, bytes_per_elem=2,
        )
        print(
            f"  {name:10s}: C={sc['total_flops']:.2e} FLOPs, GPU-hrs(45% MFU)={sc['gpu_hours']/1e6:.2f}M, "
            f"ckpt(14N)={sc['ckpt_weights_opt_gb']:.0f} GB | "
            f"A3(BF16 b=2): DP={ov_nv['ratio_dp']:.3f} (stall {100 * ov_nv['dp_stall_frac']:.1f}% of step at gas=8), ZeRO3={ov_nv['ratio_zero3']:.3f}, "
            f"TP8(NVLink)={ov_nv['ratio_tp']:.3f} (TP_max={int(ov_nv['tp_max'])}), "
            f"TP8(IB)={ov_ib['ratio_tp']:.3f}, PP8(IB)={ov_nv['ratio_pp']:.4f}"
        )


if __name__ == "__main__":
    main()
