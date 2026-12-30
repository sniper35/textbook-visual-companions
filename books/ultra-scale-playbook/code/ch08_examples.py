"""Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Chapter 8 code examples.

Executable Python/PyTorch/NumPy implementations covering tiles 50 to 54:
  1. Exact IEEE-754 / OCP FP8 bit-level encoder & decoder (FP32, FP16, BF16, E4M3FN, E5M2)
  2. Mixed-precision weight-update swamping (BF16 vs FP32 master weights) and FP16 dynamic loss scaling
  3. Per-tensor vs DeepSeek-V3 blockwise (1x128 / 128x128) FP8 E4M3FN GEMM and WGMMA FP32 promotion
  4. Llama-3 4D parallelism mesh [TP, CP, PP, DP] rank mapping and 8K -> 128K context transition

Executed locally on Apple M3 Max (arm64, macOS) CPU using .venv/bin/python.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch


# [region: fp_formats_codec]
@dataclass(frozen=True)
class FloatFormat:
    """Exact bit-field specification for IEEE-754 and OCP FP8 binary floats."""
    name: str
    ebits: int
    mbits: int
    has_inf: bool = True  # False for OCP float8_e4m3fn (only all-1s is NaN)

    @property
    def total_bits(self) -> int:
        return 1 + self.ebits + self.mbits

    @property
    def bias(self) -> int:
        return (1 << (self.ebits - 1)) - 1

    @property
    def eps(self) -> float:
        return 2.0 ** (-self.mbits)

    @property
    def min_normal(self) -> float:
        return 2.0 ** (1 - self.bias)

    @property
    def min_subnormal(self) -> float:
        return 2.0 ** (1 - self.bias - self.mbits)

    @property
    def max_finite(self) -> float:
        if self.has_inf:
            max_exp = (1 << self.ebits) - 2 - self.bias
            max_frac = 2.0 - 2.0 ** (-self.mbits)
        else:
            # OCP E4M3FN: E=15, M=0..6 are finite; only E=15, M=7 is NaN.
            max_exp = (1 << self.ebits) - 1 - self.bias
            max_frac = 2.0 - 2.0 ** (1 - self.mbits)
        return max_frac * (2.0 ** max_exp)


def decode_float_bits(code: int, fmt: FloatFormat) -> float:
    """Decode an unsigned integer bit pattern into its exact IEEE/OCP float value."""
    sign_bit = (code >> (fmt.ebits + fmt.mbits)) & 1
    exp_mask = (1 << fmt.ebits) - 1
    man_mask = (1 << fmt.mbits) - 1
    exp_bits = (code >> fmt.mbits) & exp_mask
    man_bits = code & man_mask
    sign = -1.0 if sign_bit else 1.0

    if exp_bits == exp_mask:
        if fmt.has_inf:
            return sign * math.inf if man_bits == 0 else math.nan
        if man_bits == man_mask:
            return math.nan
        # E4M3FN finite top binade: E = 15, M = 0..6 -> (1 + M/8) * 2^(15 - 7)
        return sign * (1.0 + man_bits * (2.0 ** -fmt.mbits)) * (2.0 ** (exp_bits - fmt.bias))
    if exp_bits == 0:
        return sign * (man_bits * (2.0 ** -fmt.mbits)) * (2.0 ** (1 - fmt.bias))
    return sign * (1.0 + man_bits * (2.0 ** -fmt.mbits)) * (2.0 ** (exp_bits - fmt.bias))


FORMATS: Dict[str, FloatFormat] = {
    "FP32": FloatFormat("FP32", ebits=8, mbits=23, has_inf=True),
    "FP16": FloatFormat("FP16", ebits=5, mbits=10, has_inf=True),
    "BF16": FloatFormat("BF16", ebits=8, mbits=7, has_inf=True),
    "E4M3": FloatFormat("FP8 E4M3FN", ebits=4, mbits=3, has_inf=False),
    "E5M2": FloatFormat("FP8 E5M2", ebits=5, mbits=2, has_inf=True),
}
# [end]


# [region: mixed_precision_step]
def run_swamping_demo(
    steps: int = 200,
    w_init: float = 1.5,
    lr: float = 1e-3,
    grad_val: float = 1.0,
) -> Dict[str, float]:
    """Compare pure BF16 SGD against BF16 compute with FP32 master weights.

    At interior weight w = 1.5 (binade [1, 2)), both upward and downward neighbors lie
    exactly ulp_bf16(1.5) = 2^-7 = 0.0078125 away, so any update |lr * g| < 0.00390625
    rounds straight back to 1.5 under round-to-nearest-even. (At an exact power-of-two
    boundary like w = 1.0 or 2.0, the downward neighbor is half as far, so the downward
    swamping cutoff is ulp_+(w) / 4 rather than ulp_+(w) / 2.)
    """
    w_bf16 = torch.tensor([w_init], dtype=torch.bfloat16)
    w_master = torch.tensor([w_init], dtype=torch.float32)
    step_delta = lr * grad_val

    for _ in range(steps):
        # Naive pure-BF16 update: w - (lr * grad) rounded immediately in BF16.
        g_bf16 = torch.tensor([grad_val], dtype=torch.bfloat16)
        w_bf16 = (w_bf16 - torch.tensor([lr], dtype=torch.bfloat16) * g_bf16).to(torch.bfloat16)

        # Mixed precision: compute grad from BF16 copy, apply update to FP32 master.
        w_copy = w_master.to(torch.bfloat16)
        _ = w_copy  # used in forward/backward pass
        w_master = w_master - lr * float(g_bf16.item())

    exact_target = w_init - steps * step_delta
    return {
        "w_init": w_init,
        "step_delta": step_delta,
        "bf16_half_ulp": 0.5 * (2.0 ** -7),
        "bf16_final": float(w_bf16.item()),
        "master_final": float(w_master.item()),
        "master_bf16_cast": float(w_master.to(torch.bfloat16).item()),
        "exact_target": exact_target,
    }


def run_fp16_loss_scaling_demo(
    loss_scale: float = 1024.0,
    true_grad: float = 2.0e-8,
    spike_grad: float = 100.0,
) -> Dict[str, float]:
    """Demonstrate FP16 gradient underflow at S=1, rescue at S=1024, and overflow backoff."""
    # Unscaled FP16: 2.0e-8 < 0.5 * min_subnormal(FP16) = 2.98e-8 -> flushes to 0.0.
    g_unscaled_fp16 = torch.tensor([true_grad], dtype=torch.float16).item()

    # Scaled FP16: S * true_grad = 2.048e-5 (rescued from zero into FP16 subnormal band;
    # enters full FP16 normal range >= 6.1035e-5 once S >= 4,096).
    g_scaled_fp16 = torch.tensor([true_grad * loss_scale], dtype=torch.float16)
    is_finite_nonzero = bool(
        torch.isfinite(g_scaled_fp16).all().item() and (g_scaled_fp16 != 0).all().item()
    )
    is_normal = bool((g_scaled_fp16.abs().to(torch.float32) >= FORMATS["FP16"].min_normal).all().item())
    g_recovered = float(g_scaled_fp16.to(torch.float32).item()) / loss_scale

    # Overflow event: spike_grad * S = 102,400 > 65,504 -> Inf in FP16 -> skip & halve S.
    g_spike_fp16 = torch.tensor([spike_grad * loss_scale], dtype=torch.float16)
    spike_overflow = not bool(torch.isfinite(g_spike_fp16).all().item())
    next_scale = loss_scale * 0.5 if spike_overflow else loss_scale

    # BF16 at S = 1: 8 exponent bits (min normal 1.18e-38) preserve 2.0e-8 with zero scaling.
    g_bf16_unscaled = float(torch.tensor([true_grad], dtype=torch.bfloat16).item())

    return {
        "true_grad": true_grad,
        "fp16_unscaled": g_unscaled_fp16,
        "fp16_scaled_recovered": g_recovered,
        "fp16_scaled_rel_err": abs(g_recovered - true_grad) / true_grad,
        "fp16_scaled_nonzero": float(is_finite_nonzero),
        "fp16_scaled_is_normal": float(is_normal),
        "spike_overflow": float(spike_overflow),
        "backoff_scale": next_scale,
        "bf16_unscaled": g_bf16_unscaled,
        "bf16_rel_err": abs(g_bf16_unscaled - true_grad) / true_grad,
    }
# [end]


# [region: fp8_blockwise_gemm]
E4M3_MAX = 448.0


def quantize_e4m3_tensor(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-tensor FP8 E4M3FN quantization (Transformer Engine style)."""
    amax = x.abs().amax().clamp(min=1e-12)
    scale = amax / E4M3_MAX
    q = (x / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return q, scale


def quantize_e4m3_blockwise(
    x: torch.Tensor, block_m: int, block_n: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """DeepSeek-V3 fine-grained tile quantization (1x128 activations, 128x128 weights).

    Shapes:
      x:      (M, N) FP32 input tensor with M % block_m == 0 and N % block_n == 0
      q:      (M, N) float8_e4m3fn quantized tensor
      scales: (M // block_m, N // block_n) FP32 per-tile scale factors
    """
    m, n = x.shape
    bm, bn = m // block_m, n // block_n
    tiles = x.reshape(bm, block_m, bn, block_n)
    amax = tiles.abs().amax(dim=(1, 3)).clamp(min=1e-12)   # (bm, bn)
    scales = amax / E4M3_MAX
    q_tiles = (tiles / scales[:, None, :, None]).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return q_tiles.reshape(m, n), scales


def fp8_gemm_compare(
    x: torch.Tensor,
    w: torch.Tensor,
    delayed_x_scale: float | None = None,
    tile_k: int = 128,
) -> Dict[str, float]:
    """Compare FP8 E4M3FN GEMM Y = X @ W^T across per-tensor, delayed, and DeepSeek-V3 tile scaling.

    Shapes: x is (M, K), w is (N, K), output Y is (M, N).
    When delayed_x_scale is provided, models Transformer Engine delayed scaling using
    a previous step's amax (clipping sudden spikes at 448 * delayed_x_scale).
    """
    y_ref = x @ w.t()
    ref_norm = float(torch.linalg.norm(y_ref).item())

    # 1. Online per-tensor scaling (current step's global amax for all of X and all of W).
    qx_t, sx_t = quantize_e4m3_tensor(x)
    qw_t, sw_t = quantize_e4m3_tensor(w)
    w_deq_t = qw_t.to(torch.float32) * sw_t
    y_tensor = (qx_t.to(torch.float32) * sx_t) @ w_deq_t.t()
    err_tensor = float(torch.linalg.norm(y_tensor - y_ref).item()) / ref_norm
    zero_frac_tensor = float((qx_t.to(torch.float32) == 0.0).float().mean().item())

    # Normal-row error (rows 1..M-1) reveals per-tensor underflow even when row 0 has an outlier.
    norm_rows_ref = float(torch.linalg.norm(y_ref[1:]).item())
    err_tensor_normal = float(torch.linalg.norm(y_tensor[1:] - y_ref[1:]).item()) / norm_rows_ref
    zero_frac_normal = float((qx_t[1:].to(torch.float32) == 0.0).float().mean().item())

    # 2. Delayed per-tensor scaling (uses previous step's scale, clipping new spikes).
    sx_del = delayed_x_scale if delayed_x_scale is not None else float(sx_t.item())
    qx_del = (x / sx_del).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    y_delayed = (qx_del.to(torch.float32) * sx_del) @ w_deq_t.t()
    err_delayed = float(torch.linalg.norm(y_delayed - y_ref).item()) / ref_norm

    # 3. DeepSeek-V3 online blockwise scaling: 1x128 for X, 128x128 for W, FP32 accumulation.
    qx_b, sx_b = quantize_e4m3_blockwise(x, 1, tile_k)
    qw_b, sw_b = quantize_e4m3_blockwise(w, tile_k, tile_k)
    x_deq = (qx_b.to(torch.float32).reshape(x.shape[0], -1, tile_k) * sx_b[:, :, None]).reshape_as(x)
    w_deq = (
        qw_b.to(torch.float32).reshape(w.shape[0] // tile_k, tile_k, w.shape[1] // tile_k, tile_k)
        * sw_b[:, None, :, None]
    ).reshape_as(w)
    y_block = x_deq @ w_deq.t()
    err_block = float(torch.linalg.norm(y_block - y_ref).item()) / ref_norm
    err_block_normal = float(torch.linalg.norm(y_block[1:] - y_ref[1:]).item()) / norm_rows_ref
    zero_frac_block = float((qx_b.to(torch.float32) == 0.0).float().mean().item())

    return {
        "rel_err_tensor": err_tensor,
        "rel_err_tensor_normal": err_tensor_normal,
        "rel_err_delayed": err_delayed,
        "rel_err_block": err_block,
        "rel_err_block_normal": err_block_normal,
        "delayed_vs_block": err_delayed / max(err_block, 1e-12),
        "tensor_normal_vs_block": err_tensor_normal / max(err_block_normal, 1e-12),
        "zero_frac_tensor": zero_frac_tensor,
        "zero_frac_normal": zero_frac_normal,
        "zero_frac_block": zero_frac_block,
    }


def simulate_wgmma_promotion(
    a: np.ndarray, b: np.ndarray, accum_mbits: int = 13, promote_nc: int = 128
) -> Dict[str, float]:
    """Model Hopper FP8 WGMMA truncated-mantissa accumulation vs periodic FP32 promotion.

    Hopper FP8 Tensor Core WGMMA accumulates internally with ~13 to 14 mantissa bits
    (plus 8 exponent bits). Promoting partial sums into FP32 CUDA-core registers every
    N_C = 128 elements (4 WGMMA chunks of 32) prevents systematic drift over large K.
    """
    k_dim = a.shape[1]
    ref = (a.astype(np.float64) @ b.astype(np.float64).T).astype(np.float32)
    ref_norm = float(np.linalg.norm(ref))

    def trunc_mantissa(val: np.ndarray, keep_mbits: int) -> np.ndarray:
        """Truncate FP32 array to keep_mbits mantissa bits (23 - keep_mbits LSBs zeroed)."""
        bits = val.astype(np.float32).view(np.uint32)
        shift = 23 - keep_mbits
        mask = np.uint32((0xFFFFFFFF << shift) & 0xFFFFFFFF)
        return (bits & mask).view(np.float32)

    # Naive WGMMA: accumulate every chunk of 32 in truncated mantissa across entire K.
    acc_naive = np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    for k0 in range(0, k_dim, 32):
        partial = a[:, k0:k0 + 32] @ b[:, k0:k0 + 32].T
        acc_naive = trunc_mantissa(acc_naive + partial, accum_mbits)

    # DeepSeek-V3 promotion: reset TC accumulator and add into full FP32 register every N_C.
    acc_fp32 = np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    for k0 in range(0, k_dim, promote_nc):
        tc_acc = np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
        for j in range(k0, min(k0 + promote_nc, k_dim), 32):
            partial = a[:, j:j + 32] @ b[:, j:j + 32].T
            tc_acc = trunc_mantissa(tc_acc + partial, accum_mbits)
        acc_fp32 = (acc_fp32 + tc_acc).astype(np.float32)

    err_naive = float(np.linalg.norm(acc_naive - ref)) / ref_norm
    err_promoted = float(np.linalg.norm(acc_fp32 - ref)) / ref_norm
    return {
        "rel_err_naive": err_naive,
        "rel_err_promoted": err_promoted,
        "drift_reduction": err_naive / max(err_promoted, 1e-12),
    }
# [end]


# [region: llama3_4d_mesh]
def rank_to_4d_coords(
    rank: int, tp: int, cp: int, pp: int, dp: int
) -> Tuple[int, int, int, int]:
    """Decode global GPU rank into Llama-3 4D mesh coordinates [TP, CP, PP, DP].

    Axis order from innermost (fastest interconnect) to outermost: TP -> CP -> PP -> DP.
    """
    assert 0 <= rank < tp * cp * pp * dp
    tp_i = rank % tp
    rem = rank // tp
    cp_i = rem % cp
    rem //= cp
    pp_i = rem % pp
    dp_i = rem // pp
    return (tp_i, cp_i, pp_i, dp_i)


def coords_to_rank(
    tp_i: int, cp_i: int, pp_i: int, dp_i: int, tp: int, cp: int, pp: int
) -> int:
    """Encode 4D coordinates [TP, CP, PP, DP] back into a global GPU rank."""
    return (((dp_i * pp + pp_i) * cp + cp_i) * tp) + tp_i


def peer_groups_4d(
    rank: int, tp: int, cp: int, pp: int, dp: int
) -> Dict[str, List[int]]:
    """Return the TP, CP, PP, and DP process-group peer ranks for a given GPU."""
    ti, ci, pi, di = rank_to_4d_coords(rank, tp, cp, pp, dp)
    return {
        "TP": [coords_to_rank(t, ci, pi, di, tp, cp, pp) for t in range(tp)],
        "CP": [coords_to_rank(ti, c, pi, di, tp, cp, pp) for c in range(cp)],
        "PP": [coords_to_rank(ti, ci, p, di, tp, cp, pp) for p in range(pp)],
        "DP": [coords_to_rank(ti, ci, pi, d, tp, cp, pp) for d in range(dp)],
    }
# [end]


def main() -> None:
    print("=== Chapter 8 Runnable Examples (Apple M3 Max arm64 CPU, PyTorch 2.15.0) ===")
    print()

    # 1. Floating-point formats table verified against bit decoder & torch.finfo
    print("[1] Exact IEEE-754 / OCP FP8 Bit-Level Specifications")
    torch_map = {
        "FP32": torch.float32,
        "FP16": torch.float16,
        "BF16": torch.bfloat16,
        "E4M3": torch.float8_e4m3fn,
        "E5M2": torch.float8_e5m2,
    }
    for key, fmt in FORMATS.items():
        fi = torch.finfo(torch_map[key])
        assert math.isclose(fmt.max_finite, fi.max, rel_tol=1e-6)
        assert math.isclose(fmt.min_normal, fi.tiny, rel_tol=1e-6)
        assert math.isclose(fmt.eps, fi.eps, rel_tol=1e-6)
        n_open_1_2 = (1 << fmt.mbits) - 1
        print(
            f"  {fmt.name:<10s} (1/{fmt.ebits}/{fmt.mbits}, bias={fmt.bias:3d}): "
            f"max={fmt.max_finite:.4e}, min_norm={fmt.min_normal:.4e}, "
            f"min_sub={fmt.min_subnormal:.4e}, eps={fmt.eps:.4e}, |(1,2)|={n_open_1_2}"
        )
    print()

    # 2. Weight-update swamping & FP16 loss scaling
    print("[2] Mixed Precision: BF16 Swamping vs FP32 Master Weights & FP16 Loss Scaling")
    sw = run_swamping_demo(steps=200, w_init=1.5, lr=1e-3, grad_val=1.0)
    assert sw["bf16_final"] == 1.5, "Pure BF16 must stall at 1.5 under half-ULP swamping"
    assert abs(sw["master_final"] - sw["exact_target"]) < 1e-5
    print(
        f"  Swamping (w0={sw['w_init']}, lr*g={sw['step_delta']:.4f} < half_ulp={sw['bf16_half_ulp']:.6f}, 200 steps): "
        f"pure BF16={sw['bf16_final']:.6f} (stalled), FP32 master={sw['master_final']:.6f} "
        f"(cast BF16={sw['master_bf16_cast']:.6f}, exact={sw['exact_target']:.6f})"
    )

    ls = run_fp16_loss_scaling_demo(loss_scale=1024.0, true_grad=2.0e-8, spike_grad=100.0)
    assert ls["fp16_unscaled"] == 0.0
    assert ls["fp16_scaled_nonzero"] == 1.0 and ls["fp16_scaled_is_normal"] == 0.0
    assert ls["fp16_scaled_rel_err"] < 2e-3
    assert ls["spike_overflow"] == 1.0 and ls["backoff_scale"] == 512.0
    assert ls["bf16_rel_err"] < 5e-3
    print(
        f"  FP16 loss scaling (g={ls['true_grad']:.2e}): S=1 -> {ls['fp16_unscaled']:.2e} (underflow), "
        f"S=1024 -> {ls['fp16_scaled_recovered']:.4e} (subnormal rescue, rel err {ls['fp16_scaled_rel_err']*100:.3f}%), "
        f"spike 100*1024 overflows -> backoff S={ls['backoff_scale']:.0f}; "
        f"BF16 S=1 -> {ls['bf16_unscaled']:.4e} (rel err {ls['bf16_rel_err']*100:.3f}%)"
    )
    print()

    # 3. Per-tensor vs delayed vs DeepSeek-V3 blockwise FP8 GEMM + WGMMA promotion
    print("[3] FP8 E4M3FN GEMM: Delayed / Per-Tensor vs DeepSeek-V3 (1x128 / 128x128) & WGMMA")
    torch.manual_seed(2025)
    m, k, n = 128, 1024, 256
    w = torch.randn(n, k) * (1.0 / math.sqrt(k))

    # Regime A: Sudden 25x channel spike under delayed scaling (previous step had normal scale).
    x_prev = torch.randn(m, k)
    delayed_scale = float(x_prev.abs().amax().item()) / E4M3_MAX
    x_spike = torch.randn(m, k)
    x_spike[:, [7, 19]] *= 25.0
    res_spike = fp8_gemm_compare(x_spike, w, delayed_x_scale=delayed_scale, tile_k=128)
    assert res_spike["delayed_vs_block"] > 10.0
    print(
        f"  25x channel spike ({m}x{k} @ {k}x{n}): delayed per-tensor err={res_spike['rel_err_delayed']*100:.2f}%, "
        f"online 1x128/128x128 err={res_spike['rel_err_block']*100:.2f}% "
        f"({res_spike['delayed_vs_block']:.2f}x lower)"
    )

    # Regime B: Extreme dynamic-range outlier (250,000x > E4M3 28,672x normal span) crushing normal rows.
    x_wide = torch.randn(m, k)
    x_wide[0, 0] = 250000.0
    res_wide = fp8_gemm_compare(x_wide, w, tile_k=128)
    assert res_wide["tensor_normal_vs_block"] > 5.0
    print(
        f"  250,000x dynamic-range outlier (normal rows): per-tensor err={res_wide['rel_err_tensor_normal']*100:.2f}% "
        f"(zeroed={res_wide['zero_frac_normal']*100:.1f}%), "
        f"blockwise 1x128/128x128 err={res_wide['rel_err_block_normal']*100:.2f}% "
        f"(zeroed={res_wide['zero_frac_block']*100:.1f}%), {res_wide['tensor_normal_vs_block']:.2f}x lower"
    )

    rng = np.random.default_rng(2025)
    a_np = (rng.normal(0.0, 1.0, size=(32, 4096)) + 0.12).astype(np.float32)
    b_np = (rng.normal(0.0, 1.0, size=(32, 4096)) + 0.12).astype(np.float32)
    res_wgmma = simulate_wgmma_promotion(a_np, b_np, accum_mbits=13, promote_nc=128)
    assert res_wgmma["drift_reduction"] > 5.0
    print(
        f"  Hopper WGMMA 13-bit mantissa drift (K=4096): naive rel err={res_wgmma['rel_err_naive']*100:.3f}%, "
        f"FP32 promotion every N_C=128 rel err={res_wgmma['rel_err_promoted']*100:.4f}%, "
        f"drift reduction={res_wgmma['drift_reduction']:.1f}x"
    )
    print()

    # 4. Llama-3 4D parallelism mesh verification (16-GPU Fig 5 + 16,384-GPU 405B)
    print("[4] Llama-3 4D Parallelism Mesh [TP, CP, PP, DP]")
    peers_16 = peer_groups_4d(0, tp=2, cp=2, pp=2, dp=2)
    assert peers_16 == {"TP": [0, 1], "CP": [0, 2], "PP": [0, 4], "DP": [0, 8]}
    print(f"  Figure 5 16-GPU [2,2,2,2] GPU 0 peers: {peers_16}")
    for phase, tp, cp, pp, dp in [("8K pretrain", 8, 1, 16, 128), ("128K extend", 8, 16, 16, 8)]:
        total = tp * cp * pp * dp
        assert total == 16384
        sample_coords = rank_to_4d_coords(135, tp, cp, pp, dp)
        assert coords_to_rank(*sample_coords, tp, cp, pp) == 135
        print(f"  Llama-3 405B {phase}: TP={tp} x CP={cp:2d} x PP={pp} x DP={dp:3d} = {total:,} H100s (rank 135 -> {sample_coords})")

    print()
    print("ALL CH08 EXAMPLE SELF-TESTS PASSED.")


if __name__ == "__main__":
    main()
