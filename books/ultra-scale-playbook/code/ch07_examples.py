"""Runnable Chapter 7 implementation examples for The Ultra-Scale Playbook (Tazi et al., 2025).

Executed on Apple M3 Max (arm64, macOS) CPU with Python 3.13 + PyTorch 2.15 + NumPy + Apple clang.
Note: GPU hardware specs (H100 SXM5 989 TFLOP/s BF16, 3.35 TB/s HBM3, 132 SMs, 32-thread warps)
are analytical models (partly quoted from the playbook, partly from memory); all algorithms, byte-transfer counters, and
host C cache-line/fusion microbenchmarks below execute locally on Apple M3 Max arm64 CPU.
"""
from __future__ import annotations

import math
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class HbmStats:
    """Exact HBM element and byte transfer counter for a single attention head."""
    tensor_elems_read: int = 0
    tensor_elems_written: int = 0
    stat_scalars_read: int = 0
    stat_scalars_written: int = 0
    active_blocks: int = 0
    total_blocks: int = 0
    peak_sram_elems: int = 0

    def tensor_bytes(self, elem_bytes: int = 2) -> int:
        return (self.tensor_elems_read + self.tensor_elems_written) * elem_bytes

    def stat_bytes(self, stat_bytes: int = 4) -> int:
        return (self.stat_scalars_read + self.stat_scalars_written) * stat_bytes

    def total_bytes(self, elem_bytes: int = 2, stat_bytes: int = 4) -> int:
        return self.tensor_bytes(elem_bytes) + self.stat_bytes(stat_bytes)


# [region: flash_attention_v1]
def flash_attention_v1(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_r: int,
    block_c: int,
    causal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, HbmStats]:
    """FlashAttention-1 (Dao et al., 2022): outer loop over K,V blocks, inner loop over Q blocks.

    Shapes: q, k, v each (N, d) for a single attention head.
    Because the outer loop iterates over (K_j, V_j), every inner iteration must read Q_i and O_i
    from HBM, rescale O_i in SRAM, and write O_i (plus m_i, l_i) back to HBM.
    """
    n_q, d_head = q.shape
    n_k = k.shape[0]
    scale = 1.0 / math.sqrt(d_head)
    out = torch.zeros_like(q)
    m_buf = torch.full((n_q,), float("-inf"), dtype=torch.float64)
    l_buf = torch.zeros((n_q,), dtype=torch.float64)
    stats = HbmStats()

    t_r = math.ceil(n_q / block_r)
    t_c = math.ceil(n_k / block_c)
    stats.total_blocks = t_r * t_c

    for j in range(t_c):
        c0 = j * block_c
        c1 = min(c0 + block_c, n_k)
        nc = c1 - c0
        # Load K_j, V_j from HBM to SRAM once per outer step
        k_j = k[c0:c1]
        v_j = v[c0:c1]
        stats.tensor_elems_read += 2 * nc * d_head

        for i in range(t_r):
            r0 = i * block_r
            r1 = min(r0 + block_r, n_q)
            nr = r1 - r0
            if causal and c0 > r1 - 1:
                continue  # Entire tile lies strictly above the causal diagonal
            stats.active_blocks += 1

            # Load Q_i, O_i, m_i, l_i from HBM into SRAM
            q_i = q[r0:r1]
            o_i = out[r0:r1].clone()
            m_old = m_buf[r0:r1].clone()
            l_old = l_buf[r0:r1].clone()
            stats.tensor_elems_read += 2 * nr * d_head
            stats.stat_scalars_read += 2 * nr

            # Peak SRAM footprint holds Q_i, K_j, V_j, O_i, and S_ij (or P_ij)
            sram_elems = (nr + 2 * nc + nr) * d_head + nr * nc
            stats.peak_sram_elems = max(stats.peak_sram_elems, sram_elems)

            # Compute local scores S_ij in SRAM without materializing N x N in HBM
            scores = (q_i @ k_j.T) * scale
            if causal and c1 - 1 > r0:
                rows = torch.arange(r0, r1, device=q.device)[:, None]
                cols = torch.arange(c0, c1, device=q.device)[None, :]
                scores = scores.masked_fill(cols > rows, float("-inf"))

            m_blk = scores.max(dim=-1).values
            m_new = torch.maximum(m_old, m_blk)
            alpha = torch.where(
                torch.isinf(m_old) & (m_old < 0),
                torch.zeros_like(m_new),
                torch.exp(m_old - m_new),
            )
            p_tilde = torch.where(
                torch.isinf(scores) & (scores < 0),
                torch.zeros_like(scores),
                torch.exp(scores - m_new[:, None]),
            )
            l_new = alpha * l_old + p_tilde.sum(dim=-1)
            # FA-1 normalizes O_i in-place on every outer K,V step
            inv_l_new = torch.where(l_new > 0, 1.0 / l_new, torch.zeros_like(l_new))
            o_new = (
                (alpha * l_old * inv_l_new)[:, None] * o_i
                + inv_l_new[:, None] * (p_tilde.to(v.dtype) @ v_j)
            )

            # Write updated O_i, m_i, l_i back to HBM
            out[r0:r1] = o_new
            m_buf[r0:r1] = m_new
            l_buf[r0:r1] = l_new
            stats.tensor_elems_written += nr * d_head
            stats.stat_scalars_written += 2 * nr

    lse = m_buf + torch.log(l_buf)
    return out, lse, stats
# [end]


# [region: flash_attention_v2]
def flash_attention_v2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_r: int,
    block_c: int,
    causal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, HbmStats]:
    """FlashAttention-2 (Dao, 2023): outer loop over Q blocks, inner loop over K,V blocks.

    Shapes: q, k, v each (N, d) for a single attention head.
    Q_i is loaded once; unnormalized O_i, m_i, l_i stay strictly in SRAM/registers across all
    inner (K_j, V_j) iterations; final 1/l_i division and HBM write happen once per Q block.
    """
    n_q, d_head = q.shape
    n_k = k.shape[0]
    scale = 1.0 / math.sqrt(d_head)
    out = torch.empty_like(q)
    lse = torch.empty((n_q,), dtype=torch.float64)
    stats = HbmStats()

    t_r = math.ceil(n_q / block_r)
    t_c = math.ceil(n_k / block_c)
    stats.total_blocks = t_r * t_c

    for i in range(t_r):
        r0 = i * block_r
        r1 = min(r0 + block_r, n_q)
        nr = r1 - r0
        # Load Q_i once; initialize O_i, m_i, l_i in on-chip registers/SRAM (0 HBM traffic)
        q_i = q[r0:r1]
        stats.tensor_elems_read += nr * d_head
        o_acc = torch.zeros((nr, d_head), dtype=torch.float64)
        m_i = torch.full((nr,), float("-inf"), dtype=torch.float64)
        l_i = torch.zeros((nr,), dtype=torch.float64)

        for j in range(t_c):
            c0 = j * block_c
            c1 = min(c0 + block_c, n_k)
            nc = c1 - c0
            if causal and c0 > r1 - 1:
                break  # All remaining K,V blocks lie strictly above the diagonal
            stats.active_blocks += 1

            # Load K_j, V_j from HBM into SRAM
            k_j = k[c0:c1]
            v_j = v[c0:c1]
            stats.tensor_elems_read += 2 * nc * d_head
            sram_elems = (nr + 2 * nc + nr) * d_head + nr * nc
            stats.peak_sram_elems = max(stats.peak_sram_elems, sram_elems)

            scores = (q_i @ k_j.T) * scale
            if causal and c1 - 1 > r0:
                rows = torch.arange(r0, r1, device=q.device)[:, None]
                cols = torch.arange(c0, c1, device=q.device)[None, :]
                scores = scores.masked_fill(cols > rows, float("-inf"))

            m_blk = scores.max(dim=-1).values
            m_new = torch.maximum(m_i, m_blk)
            alpha = torch.where(
                torch.isinf(m_i) & (m_i < 0),
                torch.zeros_like(m_new),
                torch.exp(m_i - m_new),
            )
            p_tilde = torch.where(
                torch.isinf(scores) & (scores < 0),
                torch.zeros_like(scores),
                torch.exp(scores - m_new[:, None]),
            )
            # Defer 1/l_i division until after the inner loop ends (fewer non-matmul FLOPs)
            l_i = alpha * l_i + p_tilde.sum(dim=-1)
            o_acc = alpha[:, None] * o_acc + p_tilde @ v_j.to(torch.float64)
            m_i = m_new

        # Single final normalization and single HBM write of O_i and logsumexp L_i
        out[r0:r1] = (o_acc / l_i[:, None]).to(q.dtype)
        lse[r0:r1] = m_i + torch.log(l_i)
        stats.tensor_elems_written += nr * d_head
        stats.stat_scalars_written += nr

    return out, lse, stats
# [end]


# [region: fused_rmsnorm_swiglu]
def rmsnorm_swiglu_unfused(
    x: torch.Tensor,
    w_norm: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, int]:
    """Unfused pointwise chain: RMSNorm + SiLU(gate) * up + residual add.

    Each intermediate tensor materializes a full read/write round-trip to global memory (HBM).
    Returns (output, analytical_hbm_elements_moved).
    """
    n_elems = x.numel()
    # Kernel 1: x^2 -> mean -> rsqrt (reads x, writes rsqrt) + Kernel 2: x * rsqrt * w_norm
    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    x_norm = x * rms * w_norm
    # Kernel 3: sigmoid(gate) -> writes sig; Kernel 4: gate * sig -> writes silu
    silu = gate * torch.sigmoid(gate)
    # Kernel 5: silu * up -> writes swiglu
    swiglu = silu * up
    # Kernel 6: x_norm + swiglu -> writes out
    out = x_norm + swiglu
    # Element traffic (ignoring tiny row-wise scalar rms & 1D w_norm):
    # (1) read x, write x_norm (2N); (2) read gate, write silu (2N);
    # (3) read silu, read up, write swiglu (3N); (4) read x_norm, read swiglu, write out (3N)
    # Plus extra read of x for variance pass in 2-pass unfused RMSNorm: +1N -> 11N total
    hbm_elems = 11 * n_elems
    return out, hbm_elems


def rmsnorm_swiglu_fused_ref(
    x: torch.Tensor,
    w_norm: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, int]:
    """Fused single-pass model: reads (x, gate, up) once, writes final output once (4N elements)."""
    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = (x * rms * w_norm) + (F.silu(gate) * up)
    # Fused kernel loads x, gate, up once into registers/SRAM and stores out once: 4N elements
    hbm_elems = 4 * x.numel()
    return out, hbm_elems
# [end]


# [region: coalescing_c_bench]
C_BENCH_SOURCE = r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

int main(void) {
    /* Part 1: walk the same 268 MB buffer reading every float, or 1 float per 128-byte line */
    const size_t n_lines = 1u << 21;  /* 2,097,152 cache lines, touched by both walks */
    const size_t stride = 32;         /* 32 * 4B = 128B cache-line stride */
    const size_t buf_len = n_lines * stride;
    float *buf = (float *)malloc(buf_len * sizeof(float));
    if (!buf) return 1;
    for (size_t i = 0; i < buf_len; i++) buf[i] = (float)((i % 97) * 0.01f);

    const int trials = 9;
    double t_s1[9], t_s32[9];
    volatile float sink = 0.0f;

    for (int t = 0; t < trials; t++) {
        /* let clang vectorize the sum: otherwise the serial adds, not memory, set the time */
        #pragma clang fp reassociate(on)
        double a = now_sec();
        float acc = 0.0f;
        for (size_t i = 0; i < buf_len; i++) acc += buf[i];
        double b = now_sec();
        sink += acc;
        t_s1[t] = b - a;
    }
    for (int t = 0; t < trials; t++) {
        #pragma clang fp reassociate(on)
        double a = now_sec();
        float acc = 0.0f;
        for (size_t i = 0; i < buf_len; i += stride) acc += buf[i];
        double b = now_sec();
        sink += acc;
        t_s32[t] = b - a;
    }
    free(buf);

    /* Part 2: Unfused 4-pass vs Fused 1-pass RMSNorm + Squared-ReLU Gate + Residual (clang -O3) */
    const size_t rows = 2048, cols = 4096;
    const size_t n = rows * cols; /* 8,388,608 floats (~33.55 MB per tensor, exceeds L2 cache) */
    float *x = (float *)malloc(n * sizeof(float));
    float *gate = (float *)malloc(n * sizeof(float));
    float *up = (float *)malloc(n * sizeof(float));
    float *w = (float *)malloc(cols * sizeof(float));
    float *tmp_norm = (float *)malloc(n * sizeof(float));
    float *tmp_act = (float *)malloc(n * sizeof(float));
    float *tmp_mul = (float *)malloc(n * sizeof(float));
    float *out_u = (float *)malloc(n * sizeof(float));
    float *out_f = (float *)malloc(n * sizeof(float));
    if (!x || !gate || !up || !w || !tmp_norm || !tmp_act || !tmp_mul || !out_u || !out_f) return 2;

    for (size_t c = 0; c < cols; c++) w[c] = 1.0f + 0.0001f * (float)(c % 17);
    for (size_t i = 0; i < n; i++) {
        x[i] = 0.01f * (float)((int)(i % 53) - 26);
        gate[i] = 0.02f * (float)((int)(i % 41) - 20);
        up[i] = 0.015f * (float)((int)(i % 37) - 18);
    }

    double t_unfused[9], t_fused[9];
    const float eps = 1e-6f;
    for (int t = 0; t < trials; t++) {
        double a = now_sec();
        /* Pass 1: RMSNorm -> tmp_norm (writes 33.55 MB) */
        for (size_t r = 0; r < rows; r++) {
            float ss = 0.0f;
            const float *xr = x + r * cols;
            float *nr = tmp_norm + r * cols;
            for (size_t c = 0; c < cols; c++) ss += xr[c] * xr[c];
            float inv = 1.0f / sqrtf(ss / (float)cols + eps);
            for (size_t c = 0; c < cols; c++) nr[c] = xr[c] * inv * w[c];
        }
        /* Pass 2: ReLU(gate)^2 -> tmp_act (reads 33.55 MB, writes 33.55 MB) */
        for (size_t i = 0; i < n; i++) {
            float g = gate[i] > 0.0f ? gate[i] : 0.0f;
            tmp_act[i] = g * g;
        }
        /* Pass 3: tmp_act * up -> tmp_mul (reads 67.11 MB, writes 33.55 MB) */
        for (size_t i = 0; i < n; i++) tmp_mul[i] = tmp_act[i] * up[i];
        /* Pass 4: tmp_norm + tmp_mul -> out_u (reads 67.11 MB, writes 33.55 MB) */
        for (size_t i = 0; i < n; i++) out_u[i] = tmp_norm[i] + tmp_mul[i];
        double b = now_sec();
        t_unfused[t] = b - a;
        sink += out_u[t];
    }

    for (int t = 0; t < trials; t++) {
        double a = now_sec();
        /* Single fused row pass: computes RMS then fuses norm + ReLU^2 + mul + add in registers */
        for (size_t r = 0; r < rows; r++) {
            const float *xr = x + r * cols;
            const float *gr = gate + r * cols;
            const float *ur = up + r * cols;
            float *orow = out_f + r * cols;
            float ss = 0.0f;
            for (size_t c = 0; c < cols; c++) ss += xr[c] * xr[c];
            float inv = 1.0f / sqrtf(ss / (float)cols + eps);
            for (size_t c = 0; c < cols; c++) {
                float g = gr[c] > 0.0f ? gr[c] : 0.0f;
                orow[c] = xr[c] * inv * w[c] + (g * g) * ur[c];
            }
        }
        double b = now_sec();
        t_fused[t] = b - a;
        sink += out_f[t];
    }

    float max_diff = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(out_u[i] - out_f[i]);
        if (d > max_diff) max_diff = d;
    }

    qsort(t_s1, trials, sizeof(double), cmp_double);
    qsort(t_s32, trials, sizeof(double), cmp_double);
    qsort(t_unfused, trials, sizeof(double), cmp_double);
    qsort(t_fused, trials, sizeof(double), cmp_double);

    double gbps1 = (double)buf_len * 4.0 / t_s1[4] / 1e9;
    double gbps32 = (double)n_lines * 4.0 / t_s32[4] / 1e9;
    printf("STRIDE1_MS=%.4f STRIDE1_IQR=%.4f STRIDE1_GBPS=%.2f\n",
           t_s1[4] * 1e3, (t_s1[6] - t_s1[2]) * 1e3, gbps1);
    printf("STRIDE32_MS=%.4f STRIDE32_IQR=%.4f STRIDE32_GBPS=%.2f USEFUL_RATIO=%.1f\n",
           t_s32[4] * 1e3, (t_s32[6] - t_s32[2]) * 1e3, gbps32, gbps1 / gbps32);
    printf("UNFUSED_MS=%.4f UNFUSED_IQR=%.4f\n",
           t_unfused[4] * 1e3, (t_unfused[6] - t_unfused[2]) * 1e3);
    printf("FUSED_MS=%.4f FUSED_IQR=%.4f FUSION_SPEEDUP=%.2f FUSION_MAX_DIFF=%.2e\n",
           t_fused[4] * 1e3, (t_fused[6] - t_fused[2]) * 1e3,
           t_unfused[4] / t_fused[4], max_diff);
    if (sink == 1e30f) printf("sink=%f\n", sink);

    free(x); free(gate); free(up); free(w);
    free(tmp_norm); free(tmp_act); free(tmp_mul); free(out_u); free(out_f);
    return 0;
}
"""


def run_c_microbenchmarks() -> dict:
    """Compile and execute C_BENCH_SOURCE with clang -O3 on Apple M3 Max arm64."""
    cc = shutil.which("clang") or shutil.which("cc")
    if cc is None:
        raise RuntimeError("clang not found in PATH")
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "bench.c")
        exe = os.path.join(td, "bench")
        with open(src, "w", encoding="utf-8") as f:
            f.write(C_BENCH_SOURCE)
        subprocess.run([cc, "-O3", "-lm", src, "-o", exe], check=True)
        proc = subprocess.run([exe], check=True, capture_output=True, text=True)
    parsed = {}
    for line in proc.stdout.strip().splitlines():
        for tok in line.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                parsed[k] = float(v)
    return parsed
# [end]


def standard_attention_ref(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False
) -> Tuple[torch.Tensor, HbmStats]:
    """Reference dense attention + exact HBM transfer count (4Nd + 4N^2 main-tensor elements)."""
    n_q, d_head = q.shape
    n_k = k.shape[0]
    scores = (q @ k.T) / math.sqrt(d_head)
    if causal:
        mask = torch.triu(torch.ones((n_q, n_k), dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = probs @ v
    stats = HbmStats(
        tensor_elems_read=(n_q + 2 * n_k) * d_head + 2 * n_q * n_k,
        tensor_elems_written=n_q * d_head + 2 * n_q * n_k,
        active_blocks=1,
        total_blocks=1,
        peak_sram_elems=0,
    )
    return out, stats


def main() -> None:
    torch.manual_seed(42)
    print(f"Environment: Python {platform.python_version()}, {platform.machine()}, "
          f"PyTorch {torch.__version__}, NumPy {np.__version__} (CPU execution)")
    print("Note: H100 GPU hardware specs are analytical playbook models; benchmarks run on Apple M3 Max CPU.\n")

    # 1. FlashAttention-1 and FlashAttention-2 exact parity across regular, non-dividing, causal, and N=1
    configs = [
        ("non-causal regular", 128, 64, 32, 32, False),
        ("non-causal asym Br>Bc", 128, 64, 64, 32, False),
        ("non-causal non-dividing", 137, 64, 32, 24, False),
        ("causal asym Br>Bc", 128, 64, 64, 32, True),
        ("causal non-dividing", 137, 64, 32, 24, True),
        ("boundary N=1", 1, 64, 32, 32, True),
    ]
    print("=== 1. FlashAttention-1 & FlashAttention-2 Exact Parity & HBM Traffic (FP64 & FP32) ===")
    for label, n_seq, d_head, br, bc, causal in configs:
        q64 = torch.randn(n_seq, d_head, dtype=torch.float64)
        k64 = torch.randn(n_seq, d_head, dtype=torch.float64)
        v64 = torch.randn(n_seq, d_head, dtype=torch.float64)
        ref64, st_std = standard_attention_ref(q64, k64, v64, causal=causal)
        o1_64, _, st_fa1 = flash_attention_v1(q64, k64, v64, br, bc, causal=causal)
        o2_64, _, st_fa2 = flash_attention_v2(q64, k64, v64, br, bc, causal=causal)
        err1_64 = (o1_64 - ref64).abs().max().item()
        err2_64 = (o2_64 - ref64).abs().max().item()

        q32, k32, v32 = q64.float(), k64.float(), v64.float()
        ref32, _ = standard_attention_ref(q32, k32, v32, causal=causal)
        o1_32, _, _ = flash_attention_v1(q32, k32, v32, br, bc, causal=causal)
        o2_32, _, _ = flash_attention_v2(q32, k32, v32, br, bc, causal=causal)
        err1_32 = (o1_32 - ref32).abs().max().item()
        err2_32 = (o2_32 - ref32).abs().max().item()

        scale64 = max(1.0, ref64.abs().max().item())
        assert err1_64 < 500 * np.finfo(np.float64).eps * scale64 * math.sqrt(max(1, n_seq)), f"FA1 FP64 err {err1_64}"
        assert err2_64 < 500 * np.finfo(np.float64).eps * scale64 * math.sqrt(max(1, n_seq)), f"FA2 FP64 err {err2_64}"
        assert err1_32 < 200 * np.finfo(np.float32).eps * scale64 * math.sqrt(max(1, n_seq)), f"FA1 FP32 err {err1_32}"
        assert err2_32 < 200 * np.finfo(np.float32).eps * scale64 * math.sqrt(max(1, n_seq)), f"FA2 FP32 err {err2_32}"

        print(
            f"  {label:24s} N={n_seq:3d} d={d_head} Br={br:2d} Bc={bc:2d} | "
            f"FP64 err FA1={err1_64:.2e} FA2={err2_64:.2e} | "
            f"FP32 err FA1={err1_32:.2e} FA2={err2_32:.2e} | "
            f"BF16 HBM B: Std={st_std.tensor_bytes(2):7d} FA1={st_fa1.tensor_bytes(2):7d} FA2={st_fa2.tensor_bytes(2):7d}"
        )

    # 2. PyTorch RMSNorm + SwiGLU fusion equivalence & analytical HBM byte savings
    print("\n=== 2. RMSNorm + SwiGLU Unfused vs Fused Equivalence ===")
    x = torch.randn(64, 1024, dtype=torch.float64)
    w_norm = torch.randn(1024, dtype=torch.float64)
    gate = torch.randn(64, 1024, dtype=torch.float64)
    up = torch.randn(64, 1024, dtype=torch.float64)
    out_u, elems_u = rmsnorm_swiglu_unfused(x, w_norm, gate, up)
    out_f, elems_f = rmsnorm_swiglu_fused_ref(x, w_norm, gate, up)
    max_err = (out_u - out_f).abs().max().item()
    assert max_err < 100 * np.finfo(np.float64).eps * out_u.abs().max().item()
    print(f"  Max abs diff (FP64): {max_err:.2e}")
    print(f"  HBM elements moved: unfused={elems_u:,} (11N) vs fused={elems_f:,} (4N) -> {elems_u / elems_f:.2f}x traffic reduction")

    # 3. Compiled C (clang -O3) Apple M3 Max cache-line coalescing & fusion microbenchmarks
    print("\n=== 3. Compiled C (clang -O3) Microbenchmarks on Apple M3 Max arm64 CPU ===")
    bench = run_c_microbenchmarks()
    assert bench["FUSION_MAX_DIFF"] < 1e-5
    assert bench["USEFUL_RATIO"] > 10, f"Expected useful bandwidth to collapse, got {bench['USEFUL_RATIO']}"
    assert bench["FUSION_SPEEDUP"] > 1.1, f"Expected fusion speedup, got {bench['FUSION_SPEEDUP']}"
    print(f"  Cache lines (same 268 MB buffer, 2,097,152 lines of 128 B, 9 trials):")
    print(f"    Every float      (stride 1):  median {bench['STRIDE1_MS']:.4f} ms (IQR {bench['STRIDE1_IQR']:.4f} ms), "
          f"useful BW = {bench['STRIDE1_GBPS']:.2f} GB/s")
    print(f"    1 float per line (stride 32): median {bench['STRIDE32_MS']:.4f} ms (IQR {bench['STRIDE32_IQR']:.4f} ms), "
          f"useful BW = {bench['STRIDE32_GBPS']:.2f} GB/s, {bench['USEFUL_RATIO']:.1f}x less")
    print(f"  RMSNorm + ReLU^2 Gate + Residual (2048x4096 FP32, 33.55 MB/tensor > L2, 9 trials):")
    print(f"    Unfused 4-pass (10N DRAM elems w/ row-L1 reuse; 11N if 2-kernel HBM): median {bench['UNFUSED_MS']:.4f} ms (IQR {bench['UNFUSED_IQR']:.4f} ms)")
    print(f"    Fused 1-pass   (4N DRAM elems):                                       median {bench['FUSED_MS']:.4f} ms (IQR {bench['FUSED_IQR']:.4f} ms) -> "
          f"speedup = {bench['FUSION_SPEEDUP']:.2f}x (max diff {bench['FUSION_MAX_DIFF']:.2e})")
    print("\nALL CH07 EXAMPLES PASSED.")


if __name__ == "__main__":
    main()
