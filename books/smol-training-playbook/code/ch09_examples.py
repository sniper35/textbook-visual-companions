"""Runnable examples for Allal et al., The Smol Training Playbook, Ch 9 (pp. 158-186).

GPU Architecture, Roofline and Interconnects.
Runs locally on Apple M3 Max arm64 CPU via .venv/bin/python.
Multi-GPU H100 / NVLink / EFA / nvbandwidth / NCCL cluster benchmarks are modeled
analytically rather than executed on cluster hardware.
"""
from __future__ import annotations

import math
import time
import numpy as np
import torch


# [region: roofline_calc]
def gemm_roofline(
    m: int,
    n: int,
    k: int,
    dtype_bytes: int,
    peak_tflops: float,
    hbm_bw_tbps: float,
    out_bytes: int | None = None,
) -> dict[str, float | str]:
    """Compute Roofline metrics for C[M, N] = A[M, K] @ B[K, N].

    dtype_bytes: input element width (2 for FP16/BF16, 1 for FP8, 4 for FP32).
    out_bytes: output element width (defaults to dtype_bytes).
    peak_tflops: compute ceiling in 10^12 FLOPs/s (decimal SI units).
    hbm_bw_tbps: memory bandwidth in 10^12 bytes/s (decimal SI units).
    """
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"Matrix dims must be positive, got ({m}, {n}, {k})")
    if dtype_bytes <= 0 or peak_tflops <= 0 or hbm_bw_tbps <= 0:
        raise ValueError("Element width, peak TFLOPS, and HBM bandwidth must be positive")
    ob = dtype_bytes if out_bytes is None else out_bytes
    flops = 2.0 * m * n * k
    bytes_moved = (m * k + k * n) * dtype_bytes + (m * n) * ob
    ai = flops / bytes_moved
    ridge = peak_tflops / hbm_bw_tbps  # (10^12 FLOP/s) / (10^12 B/s) = FLOP/B
    attainable_tflops = min(peak_tflops, hbm_bw_tbps * ai)
    regime = "compute-bound" if ai >= ridge else "memory-bound"
    ideal_ms = (flops / (attainable_tflops * 1e12)) * 1e3
    return {
        "flops": flops,
        "bytes": bytes_moved,
        "ai": ai,
        "ridge": ridge,
        "attainable_tflops": attainable_tflops,
        "regime": regime,
        "ideal_ms": ideal_ms,
    }
# [end]


# [region: online_softmax_flash]
def standard_attention_hbm_bytes(
    batch_heads: int, seq_len: int, head_dim: int, elem_bytes: int = 2
) -> int:
    """Approximate HBM traffic for unfused attention: Q@K^T -> softmax -> P@V.

    Reads Q, K, V once and writes O once (4 * BH * S * d), plus writes and reads
    the S x S score/probability matrices twice (4 * BH * S^2).
    """
    return elem_bytes * batch_heads * (4 * seq_len * head_dim + 4 * seq_len * seq_len)


def flash_attention_hbm_bytes(
    batch_heads: int,
    seq_len: int,
    head_dim: int,
    block_r: int = 64,
    elem_bytes: int = 2,
) -> int:
    """Approximate HBM traffic for tiled Flash Attention (Dao et al., 2022).

    Reads Q and writes O once (2 * BH * S * d); reads K and V once per Q-row tile
    (2 * ceil(S / B_r) * BH * S * d); writes softmax log-sum-exp stats (BH * S in FP32).
    """
    n_q_tiles = math.ceil(seq_len / block_r)
    q_o_bytes = 2 * batch_heads * seq_len * head_dim * elem_bytes
    kv_bytes = 2 * n_q_tiles * batch_heads * seq_len * head_dim * elem_bytes
    lse_bytes = batch_heads * seq_len * 4
    return q_o_bytes + kv_bytes + lse_bytes


def tiled_online_softmax_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_r: int = 32, block_c: int = 32
) -> torch.Tensor:
    """Forward Flash Attention-2 style tiled online softmax on CPU tensors.

    q, k, v: shape [S, d] (float64 or float32). Keeps S_ij of shape [B_r, B_c]
    strictly inside the inner tile loop without materializing the full [S, S] matrix.
    """
    seq_len, d = q.shape
    scale = 1.0 / math.sqrt(d)
    out = torch.zeros_like(q)

    for i0 in range(0, seq_len, block_r):
        i1 = min(i0 + block_r, seq_len)
        qi = q[i0:i1]  # [b_r, d]
        m_i = torch.full((i1 - i0, 1), -float("inf"), dtype=q.dtype)
        l_i = torch.zeros((i1 - i0, 1), dtype=q.dtype)
        o_i = torch.zeros((i1 - i0, d), dtype=q.dtype)

        for j0 in range(0, seq_len, block_c):
            j1 = min(j0 + block_c, seq_len)
            s_ij = (qi @ k[j0:j1].T) * scale  # [b_r, b_c], stays in tile
            m_ij = s_ij.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m_i, m_ij)
            alpha = torch.exp(m_i - m_new)
            p_ij = torch.exp(s_ij - m_new)
            l_i = alpha * l_i + p_ij.sum(dim=-1, keepdim=True)
            o_i = alpha * o_i + p_ij @ v[j0:j1]
            m_i = m_new

        out[i0:i1] = o_i / l_i
    return out
# [end]


# [region: launch_overhead]
def benchmark_dispatch_vs_batched(
    n_ops: int = 128, dim: int = 32, repeats: int = 25, warmup: int = 5
) -> dict[str, float]:
    """Local CPU analogue of CUDA Graph batching vs eager kernel launches.

    Compares n_ops separate [dim, dim] matmuls against one batched [n_ops, dim, dim]
    matmul performing identical total FLOPs (2 * n_ops * dim^3). Measures ATen/Python
    CPU dispatch overhead on Apple M3 Max rather than GPU PCIe launch latency.
    """
    torch.manual_seed(0)
    a_b = torch.randn(n_ops, dim, dim, dtype=torch.float32)
    b_b = torch.randn(n_ops, dim, dim, dtype=torch.float32)
    a_list = [a_b[i] for i in range(n_ops)]
    b_list = [b_b[i] for i in range(n_ops)]

    for _ in range(warmup):
        _ = [torch.mm(a_list[i], b_list[i]) for i in range(n_ops)]
        _ = torch.bmm(a_b, b_b)

    eager_ms, batch_ms = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out_e = [torch.mm(a_list[i], b_list[i]) for i in range(n_ops)]
        t1 = time.perf_counter()
        out_b = torch.bmm(a_b, b_b)
        t2 = time.perf_counter()
        eager_ms.append((t1 - t0) * 1e3)
        batch_ms.append((t2 - t1) * 1e3)

    # Check numerical parity on the last iteration.
    diff = max((out_e[i] - out_b[i]).abs().max().item() for i in range(n_ops))
    e_arr, b_arr = np.array(eager_ms), np.array(batch_ms)
    med_e, med_b = float(np.median(e_arr)), float(np.median(b_arr))
    return {
        "n_ops": float(n_ops),
        "dim": float(dim),
        "eager_med_ms": med_e,
        "eager_q25_ms": float(np.percentile(e_arr, 25)),
        "eager_q75_ms": float(np.percentile(e_arr, 75)),
        "batch_med_ms": med_b,
        "batch_q25_ms": float(np.percentile(b_arr, 25)),
        "batch_q75_ms": float(np.percentile(b_arr, 75)),
        "speedup": med_e / med_b,
        "max_abs_diff": diff,
    }
# [end]


# [region: ring_allreduce_sim]
def ring_allreduce_sim(rank_tensors: list[np.ndarray]) -> tuple[list[np.ndarray], int]:
    """Explicit Reduce-Scatter + All-Gather ring All-Reduce on N equal-length arrays.

    Returns (reduced_copies, bytes_sent_per_rank). Assumes array length is divisible by N.
    """
    n = len(rank_tensors)
    assert n >= 2, "Need at least 2 ranks"
    length = rank_tensors[0].size
    assert length % n == 0, "Tensor length must divide evenly by N"
    chunk = length // n
    bufs = [arr.copy() for arr in rank_tensors]
    bytes_per_chunk = chunk * bufs[0].itemsize
    sent_per_rank = 0

    # Phase 1: Reduce-Scatter (N - 1 steps).
    for step in range(n - 1):
        incoming = [None] * n
        for r in range(n):
            send_idx = (r - step) % n
            s0 = send_idx * chunk
            nxt = (r + 1) % n
            incoming[nxt] = (send_idx, bufs[r][s0 : s0 + chunk].copy())
        for r in range(n):
            idx, data = incoming[r]
            s0 = idx * chunk
            bufs[r][s0 : s0 + chunk] += data
        sent_per_rank += bytes_per_chunk

    # Phase 2: All-Gather (N - 1 steps).
    for step in range(n - 1):
        incoming = [None] * n
        for r in range(n):
            send_idx = (r - step + 1) % n
            s0 = send_idx * chunk
            nxt = (r + 1) % n
            incoming[nxt] = (send_idx, bufs[r][s0 : s0 + chunk].copy())
        for r in range(n):
            idx, data = incoming[r]
            s0 = idx * chunk
            bufs[r][s0 : s0 + chunk] = data
        sent_per_rank += bytes_per_chunk

    return bufs, sent_per_rank


def nccl_allreduce_model(
    msg_bytes: float, n_gpus: int, alpha_s: float, bw_gbps: float, algo: str = "ring"
) -> dict[str, float]:
    """Alpha-beta latency/bandwidth model for Ring vs Tree All-Reduce.

    bw_gbps: per-GPU unidirectional link bandwidth in GB/s (10^9 B/s).
    For Ring: T = 2*(N-1)*alpha + 2*((N-1)/N)*S / B.
    For Binary Tree: at N=2 it is one direct pair exchange (1*S/B, matching Ring);
    for N>=3, T = 2*ceil(log2(N))*alpha + 2*S / B (pipelined double binary tree: every rank sends 2S).
    """
    if n_gpus < 2:
        raise ValueError(f"n_gpus must be >= 2, got {n_gpus}")
    if msg_bytes <= 0 or alpha_s < 0 or bw_gbps <= 0:
        raise ValueError("msg_bytes and bw_gbps must be > 0, alpha_s must be >= 0")
    bw_bps = bw_gbps * 1e9
    factor = 2.0 * (n_gpus - 1) / n_gpus
    if algo == "ring":
        t_s = 2.0 * (n_gpus - 1) * alpha_s + factor * msg_bytes / bw_bps
    elif algo == "tree":
        steps = math.ceil(math.log2(n_gpus))
        tree_bw_factor = factor if n_gpus == 2 else 2.0
        t_s = 2.0 * steps * alpha_s + tree_bw_factor * msg_bytes / bw_bps
    else:
        raise ValueError(f"Unknown algo: {algo}")
    algbw_gbps = (msg_bytes / t_s) / 1e9
    busbw_gbps = algbw_gbps * factor
    return {"time_us": t_s * 1e6, "algbw_gbps": algbw_gbps, "busbw_gbps": busbw_gbps}
# [end]


def main() -> None:
    print("=== ch09_examples.py self-test (Apple M3 Max arm64 CPU) ===")
    # 1. Roofline on Llama 70B BF16 GEMM (8192, 8192, 8192) vs H100 dense FP16/BF16 (989 TF, 3.35 TB/s)
    r_bf16 = gemm_roofline(8192, 8192, 8192, dtype_bytes=2, peak_tflops=989.0, hbm_bw_tbps=3.35)
    r_fp8 = gemm_roofline(8192, 8192, 8192, dtype_bytes=1, peak_tflops=1979.0, hbm_bw_tbps=3.35)
    assert r_bf16["regime"] == "compute-bound"
    assert abs(r_bf16["ai"] - 2730.6666666666665) < 1e-9
    assert abs(r_fp8["ai"] - 5461.333333333333) < 1e-9
    print(f"[1] Roofline BF16 (8192^3): AI={r_bf16['ai']:.1f} FLOP/B, ridge={r_bf16['ridge']:.1f}, ideal={r_bf16['ideal_ms']:.3f} ms ({r_bf16['regime']})")
    print(f"    Roofline FP8 dense (8192^3): AI={r_fp8['ai']:.1f} FLOP/B, ridge={r_fp8['ridge']:.1f}, ideal={r_fp8['ideal_ms']:.3f} ms ({r_fp8['regime']})")

    # 2. Tiled online softmax equivalence in float64
    torch.manual_seed(42)
    seq_len, d = 192, 32
    q = torch.randn(seq_len, d, dtype=torch.float64)
    k = torch.randn(seq_len, d, dtype=torch.float64)
    v = torch.randn(seq_len, d, dtype=torch.float64)
    ref = torch.softmax((q @ k.T) / math.sqrt(d), dim=-1) @ v
    tiled = tiled_online_softmax_attention(q, k, v, block_r=29, block_c=37)
    eps = torch.finfo(torch.float64).eps
    rel_err = float((tiled - ref).norm() / ref.norm())
    tol = 200.0 * eps * math.sqrt(seq_len * d)
    assert rel_err < tol, f"Online softmax rel_err {rel_err} >= tol {tol}"
    b_std = standard_attention_hbm_bytes(32, 4096, 128, elem_bytes=2)
    b_fl = flash_attention_hbm_bytes(32, 4096, 128, block_r=64, elem_bytes=2)
    print(f"[2] Flash online softmax (S={seq_len}, d={d}, B_r=29, B_c=37): rel_err={rel_err:.2e} < tol={tol:.2e}")
    print(f"    HBM traffic (BH=32, S=4096, d=128, BF16): std={b_std/1e9:.3f} GB vs Flash={b_fl/1e9:.3f} GB ({b_std/b_fl:.2f}x reduction)")

    # 3. CPU dispatch vs batched matmul micro-benchmark
    bench = benchmark_dispatch_vs_batched(n_ops=128, dim=32, repeats=25, warmup=5)
    assert bench["max_abs_diff"] < 1e-4
    print(
        f"[3] CPU dispatch vs bmm (128x 32x32 FP32, 25 runs): "
        f"eager={bench['eager_med_ms']:.3f} ms [IQR {bench['eager_q25_ms']:.3f}-{bench['eager_q75_ms']:.3f}], "
        f"bmm={bench['batch_med_ms']:.3f} ms [IQR {bench['batch_q25_ms']:.3f}-{bench['batch_q75_ms']:.3f}], "
        f"speedup={bench['speedup']:.2f}x, max_diff={bench['max_abs_diff']:.2e}"
    )

    # 4. Ring All-Reduce simulation across 8 ranks
    rng = np.random.default_rng(7)
    ranks = [rng.standard_normal(1024).astype(np.float64) for _ in range(8)]
    expected = sum(ranks)
    reduced, sent_b = ring_allreduce_sim(ranks)
    expected_bytes = 2 * (8 - 1) * (ranks[0].nbytes // 8)
    assert sent_b == expected_bytes
    max_r_err = max(float(np.linalg.norm(arr - expected) / np.linalg.norm(expected)) for arr in reduced)
    r_tol = 200.0 * np.finfo(np.float64).eps * math.sqrt(8)
    assert max_r_err < r_tol
    # 12.9 us is the whole 8-GPU All-Reduce latency on p. 184; per ring step it is 12.9 / 14.
    m_ring = nccl_allreduce_model(1e9, 8, alpha_s=12.9e-6 / 14, bw_gbps=450.0, algo="ring")
    print(f"[4] Ring All-Reduce (N=8, 1024 f64): sent/rank={sent_b} B (exact 2(N-1)S/N), max_rel_err={max_r_err:.2e}")
    print(f"    1 GB 8-GPU NVLink model: T={m_ring['time_us']:.1f} us, algbw={m_ring['algbw_gbps']:.1f} GB/s, busbw={m_ring['busbw_gbps']:.1f} GB/s")
    print("ALL EXAMPLES PASSED")


if __name__ == "__main__":
    main()
