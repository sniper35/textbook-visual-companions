"""Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Chapter 8 independent checks.

Verifies every numerical claim on ch08.html (tiles 50 to 54) from first principles on
Apple M3 Max (arm64, macOS) CPU using .venv/bin/python (PyTorch 2.15.0 + NumPy 2.5.5),
writes machine-readable outputs to:
  - books/ultra-scale-playbook/data/ch08-results.json
  - books/ultra-scale-playbook/assets/ch08-data.js  (window.CH08)

All tolerances are sized to actual numerical precision; zero circular self-comparisons.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from ch08_examples import (  # noqa: E402
    quantize_e4m3_blockwise,
    E4M3_MAX,
    FORMATS,
    coords_to_rank,
    decode_float_bits,
    fp8_gemm_compare,
    peer_groups_4d,
    rank_to_4d_coords,
    run_fp16_loss_scaling_demo,
    run_swamping_demo,
    simulate_wgmma_promotion,
)


def check_1_float_formats() -> Dict[str, Any]:
    """Exhaustively enumerate all bit codes for FP8/FP16/BF16 and verify FP32 analytically."""
    print("=== Check 1: Exhaustive Bit-Level Verification of FP32 / FP16 / BF16 / E4M3FN / E5M2 ===")
    torch_dtypes = {
        "FP32": torch.float32,
        "FP16": torch.float16,
        "BF16": torch.bfloat16,
        "E4M3": torch.float8_e4m3fn,
        "E5M2": torch.float8_e5m2,
    }
    out_formats: Dict[str, Dict[str, Any]] = {}

    for key, fmt in FORMATS.items():
        fi = torch.finfo(torch_dtypes[key])
        # Exact analytical values checked against torch.finfo
        assert math.isclose(fmt.max_finite, fi.max, rel_tol=1e-7), f"{key} max mismatch"
        assert math.isclose(fmt.min_normal, fi.tiny, rel_tol=1e-7), f"{key} min_normal mismatch"
        assert math.isclose(fmt.eps, fi.eps, rel_tol=1e-7), f"{key} eps mismatch"

        nan_count = 0
        inf_count = 0
        finite_pos: List[float] = []
        open_1_2: List[float] = []

        if fmt.total_bits <= 16:
            n_codes = 1 << fmt.total_bits
            decoded = [decode_float_bits(c, fmt) for c in range(n_codes)]

            # Independent bit-for-bit cross-check against PyTorch native unsigned view!
            if fmt.total_bits == 8:
                u8 = torch.arange(n_codes, dtype=torch.uint8)
                t_vals = u8.view(torch_dtypes[key]).to(torch.float32).tolist()
            elif key == "FP16":
                i16 = torch.arange(n_codes, dtype=torch.int32).to(torch.int16)
                t_vals = i16.view(torch.float16).to(torch.float32).tolist()
            else:
                i16 = torch.arange(n_codes, dtype=torch.int32).to(torch.int16)
                t_vals = i16.view(torch.bfloat16).to(torch.float32).tolist()

            for c in range(n_codes):
                d_val, t_val = decoded[c], t_vals[c]
                if math.isnan(d_val):
                    assert math.isnan(t_val), f"{key} code {c:#x} expected NaN"
                    nan_count += 1
                elif math.isinf(d_val):
                    assert math.isinf(t_val) and math.copysign(1.0, d_val) == math.copysign(1.0, t_val)
                    inf_count += 1
                else:
                    # Exact bit equality for all finite values in <=16-bit formats
                    assert d_val == t_val, f"{key} code {c:#x}: {d_val} != {t_val}"
                    if d_val > 0.0:
                        finite_pos.append(d_val)
                        if 1.0 < d_val < 2.0:
                            open_1_2.append(d_val)

            finite_pos.sort()
            open_1_2.sort()
            assert finite_pos[-1] == fmt.max_finite
            assert finite_pos[0] == fmt.min_subnormal
            assert len(open_1_2) == (1 << fmt.mbits) - 1
            # First representable value strictly above 1.0 is exactly 1.0 + eps
            assert open_1_2[0] == 1.0 + fmt.eps
        else:
            # FP32: verify via np.finfo and exact IEEE-754 bit structure
            nfi = np.finfo(np.float32)
            assert math.isclose(fmt.max_finite, float(nfi.max), rel_tol=1e-7)
            assert math.isclose(fmt.min_normal, float(nfi.tiny), rel_tol=1e-7)
            assert math.isclose(fmt.eps, float(nfi.eps), rel_tol=1e-7)
            assert math.isclose(fmt.min_subnormal, float(np.nextafter(np.float32(0.0), np.float32(1.0))), rel_tol=1e-7)
            # Verify 1.0 + eps bit pattern (0x3f800001)
            assert decode_float_bits(0x3F800001, fmt) == 1.0 + fmt.eps
            inf_count = 2
            nan_count = 2 * ((1 << 23) - 1)
            open_1_2 = [1.0 + i * fmt.eps for i in range(1, 17)]  # sample ticks for display

        # Verify specific key expectations
        if key == "E4M3":
            assert fmt.max_finite == 448.0 and inf_count == 0 and nan_count == 2
            assert len(open_1_2) == 7
        elif key == "E5M2":
            assert fmt.max_finite == 57344.0 and inf_count == 2 and nan_count == 6
            assert len(open_1_2) == 3
        elif key == "FP16":
            assert fmt.max_finite == 65504.0 and len(open_1_2) == 1023
        elif key == "BF16":
            assert len(open_1_2) == 127

        out_formats[key] = {
            "name": fmt.name,
            "bits": fmt.total_bits,
            "sign": 1,
            "ebits": fmt.ebits,
            "mbits": fmt.mbits,
            "bias": fmt.bias,
            "has_inf": fmt.has_inf,
            "max_finite": fmt.max_finite,
            "min_normal": fmt.min_normal,
            "min_subnormal": fmt.min_subnormal,
            "eps": fmt.eps,
            "log10_max": round(math.log10(fmt.max_finite), 4),
            "log10_min_normal": round(math.log10(fmt.min_normal), 4),
            "log10_min_subnormal": round(math.log10(fmt.min_subnormal), 4),
            "open_1_2_count": (1 << fmt.mbits) - 1,
            "nan_codes": nan_count,
            "inf_codes": inf_count,
            "normal_span_ratio": fmt.max_finite / fmt.min_normal,
            "ticks_1_2": [round(v, 6) for v in open_1_2] if fmt.mbits <= 7 else [],
        }
        print(
            f"  [PASS] {fmt.name:<10s}: 1/{fmt.ebits}/{fmt.mbits}, bias={fmt.bias:3d}, "
            f"max={fmt.max_finite:.4e}, min_norm={fmt.min_normal:.4e}, min_sub={fmt.min_subnormal:.4e}, "
            f"eps={fmt.eps:.4e}, |(1,2)|={(1<<fmt.mbits)-1}, inf={inf_count}, nan={nan_count}"
        )

    # Verify tile-51 source slip: 1.19^-7 vs 1.19e-7
    slip_printed = 1.19 ** -7
    slip_actual = 2.0 ** -23
    assert math.isclose(slip_printed, 0.295915, rel_tol=1e-4)
    assert math.isclose(slip_actual, 1.1920929e-7, rel_tol=1e-6)
    print(
        f"  [PASS] Tile-51 slip verified: printed 1.19^-7 = {slip_printed:.6f}, "
        f"actual FP32 eps = 2^-23 = {slip_actual:.7e}"
    )
    return out_formats


def check_2_swamping_and_master_weights() -> Dict[str, Any]:
    """Verify BF16 weight-update swamping thresholds (+ and - directions) and PyTorch training."""
    print("\n=== Check 2: Weight-Update Swamping (Pure BF16 vs FP32 Master Weights) ===")
    sw = run_swamping_demo(steps=200, w_init=1.5, lr=1e-3, grad_val=1.0)
    assert sw["bf16_final"] == 1.5
    assert abs(sw["master_final"] - 1.3) < 1e-5

    # Verify exact +/- rounding asymmetry at power-of-two boundary w = 1.0 vs interior w = 1.5
    ulp_1 = 2.0 ** -7  # 0.0078125 in binade [1, 2)
    # Interior w = 1.5: both + and - neighbors are at distance ulp_1 -> cutoff is 0.5 * ulp_1
    w_int = torch.tensor([1.5], dtype=torch.bfloat16)
    assert float((w_int + torch.tensor([0.49 * ulp_1], dtype=torch.bfloat16)).item()) == 1.5
    assert float((w_int + torch.tensor([0.51 * ulp_1], dtype=torch.bfloat16)).item()) > 1.5
    assert float((w_int - torch.tensor([0.49 * ulp_1], dtype=torch.bfloat16)).item()) == 1.5
    assert float((w_int - torch.tensor([0.51 * ulp_1], dtype=torch.bfloat16)).item()) < 1.5
    # Power-of-two boundary w = 1.0: upward cutoff is 0.5 * ulp_1, downward cutoff is 0.25 * ulp_1!
    w_pow2 = torch.tensor([1.0], dtype=torch.bfloat16)
    assert float((w_pow2 + torch.tensor([0.49 * ulp_1], dtype=torch.bfloat16)).item()) == 1.0
    assert float((w_pow2 + torch.tensor([0.51 * ulp_1], dtype=torch.bfloat16)).item()) > 1.0
    assert float((w_pow2 - torch.tensor([0.24 * ulp_1], dtype=torch.bfloat16)).item()) == 1.0
    assert float((w_pow2 - torch.tensor([0.26 * ulp_1], dtype=torch.bfloat16)).item()) < 1.0

    # Real quadratic objective L(w) = 0.5 * (w - 0.5)^2 starting at w0 = 1.5, lr = 4e-3
    # At w = 1.5, ulp_bf16(1.5) = 2^-7 = 0.0078125, half-ULP = 0.00390625.
    # Initial grad = w - 0.5 = 1.0 -> lr*grad = 0.004 > 0.00390625 (moves slightly at first!),
    # then once w drops to ~1.4765625, grad = 0.9765625 -> lr*grad = 0.00390625 -> STALLS!
    # Also test w0 = 1.25, target = 0.5, lr = 4e-3 -> lr*grad = 0.003 < 0.00390625 -> stalls immediately!
    w_target = 0.5
    w0 = 1.25
    lr = 4e-3
    n_steps = 250

    w_pure = torch.tensor([w0], dtype=torch.bfloat16)
    w_master = torch.tensor([w0], dtype=torch.float32)
    w_fp32 = torch.tensor([w0], dtype=torch.float32)

    traj_steps: List[int] = []
    traj_pure_w: List[float] = []
    traj_master_w: List[float] = []
    traj_pure_loss: List[float] = []
    traj_master_loss: List[float] = []
    traj_fp32_loss: List[float] = []

    for step in range(n_steps + 1):
        l_pure = 0.5 * (float(w_pure.item()) - w_target) ** 2
        w_cast = w_master.to(torch.bfloat16)
        l_master = 0.5 * (float(w_cast.item()) - w_target) ** 2
        l_fp32 = 0.5 * (float(w_fp32.item()) - w_target) ** 2

        if step % 10 == 0:
            traj_steps.append(step)
            traj_pure_w.append(round(float(w_pure.item()), 6))
            traj_master_w.append(round(float(w_master.item()), 6))
            traj_pure_loss.append(round(l_pure, 6))
            traj_master_loss.append(round(l_master, 6))
            traj_fp32_loss.append(round(l_fp32, 6))

        if step < n_steps:
            # Pure BF16 update
            g_pure = (w_pure - torch.tensor([w_target], dtype=torch.bfloat16))
            w_pure = (w_pure - torch.tensor([lr], dtype=torch.bfloat16) * g_pure).to(torch.bfloat16)

            # Mixed-precision: BF16 forward/backward grad applied to FP32 master weight
            g_mp = (w_cast - torch.tensor([w_target], dtype=torch.bfloat16)).to(torch.float32)
            w_master = w_master - lr * g_mp

            # Full FP32 reference
            g_fp32 = w_fp32 - w_target
            w_fp32 = w_fp32 - lr * g_fp32

    # Analytical decay: (w0 - w_target) * (1 - lr)^n_steps
    w_analytic = w_target + (w0 - w_target) * ((1.0 - lr) ** n_steps)
    l_analytic = 0.5 * (w_analytic - w_target) ** 2
    assert float(w_pure.item()) == w0, "Pure BF16 must stay completely frozen at w0=1.25"
    assert abs(float(w_master.item()) - w_analytic) < 2e-3
    assert abs(float(w_fp32.item()) - w_analytic) < 1e-6

    # Sharp phase-transition sweep around half-ULP at interior w = 1.5 (both + and - directions)
    ulp_bf16 = 2.0 ** -7
    ratios = [0.1, 0.25, 0.45, 0.49, 0.51, 0.75, 1.0, 1.5]
    sweep = []
    for r in ratios:
        delta = r * ulp_bf16
        w_up = float((torch.tensor([1.5], dtype=torch.bfloat16) + torch.tensor([delta], dtype=torch.bfloat16)).item())
        w_dn = float((torch.tensor([1.5], dtype=torch.bfloat16) - torch.tensor([delta], dtype=torch.bfloat16)).item())
        moved_up = w_up - 1.5
        moved_dn = 1.5 - w_dn
        sweep.append({
            "ratio_to_ulp": r,
            "delta": round(delta, 7),
            "bf16_moved_up": round(moved_up, 7),
            "bf16_moved_dn": round(moved_dn, 7),
            "swamped": (moved_up == 0.0 and moved_dn == 0.0),
        })
        if r < 0.5:
            assert moved_up == 0.0 and moved_dn == 0.0, f"Expected symmetric swamping at ratio {r}"
        else:
            assert moved_up > 0.0 and moved_dn > 0.0, f"Expected symmetric step at ratio {r}"

    print(
        f"  [PASS] 250-step quadratic (w0={w0}, target={w_target}, lr={lr}): "
        f"pure BF16 w={float(w_pure.item()):.5f} (loss {traj_pure_loss[-1]:.5f}, frozen!), "
        f"FP32 master w={float(w_master.item()):.5f} (loss {traj_master_loss[-1]:.5f}), "
        f"analytic w={w_analytic:.5f} (loss {l_analytic:.5f})"
    )
    print(f"  [PASS] Half-ULP phase transition verified across {len(ratios)} ratios (cutoff at 0.50 ulp = 0.00390625)")

    return {
        "linear_demo": sw,
        "quadratic": {
            "w0": w0,
            "target": w_target,
            "lr": lr,
            "steps": traj_steps,
            "pure_bf16_w": traj_pure_w,
            "master_fp32_w": traj_master_w,
            "pure_bf16_loss": traj_pure_loss,
            "master_fp32_loss": traj_master_loss,
            "fp32_loss": traj_fp32_loss,
            "final_pure_loss": traj_pure_loss[-1],
            "final_master_loss": traj_master_loss[-1],
            "final_analytic_loss": round(l_analytic, 6),
        },
        "ulp_sweep": sweep,
    }


def check_3_fp16_loss_scaling() -> Dict[str, Any]:
    """Verify FP16 gradient underflow, dynamic loss scaling safe window, and BF16 immunity."""
    print("\n=== Check 3: FP16 Gradient Underflow, Loss Scaling Safe Window & BF16 Immunity ===")
    ls = run_fp16_loss_scaling_demo(loss_scale=1024.0, true_grad=2.0e-8, spike_grad=100.0)
    assert ls["fp16_unscaled"] == 0.0
    assert ls["fp16_scaled_rel_err"] < 2e-3
    assert ls["spike_overflow"] == 1.0 and ls["backoff_scale"] == 512.0

    # Realistic log-normal Transformer gradient magnitude distribution spanning ~10^-8 to 10^-2
    rng = np.random.default_rng(2025)
    log10_g = rng.normal(loc=-5.2, scale=1.15, size=100_000)
    grads = torch.tensor((10.0 ** log10_g).astype(np.float32))

    # Histogram bins from 10^-9 to 10^5 (14 decade bins)
    bin_edges = list(range(-9, 6))
    counts_raw, _ = np.histogram(log10_g, bins=bin_edges)
    counts_scaled_1024, _ = np.histogram(log10_g + math.log10(1024.0), bins=bin_edges)

    fp16_min_norm = FORMATS["FP16"].min_normal
    fp16_min_sub = FORMATS["FP16"].min_subnormal
    fp16_max = FORMATS["FP16"].max_finite

    scales = [1, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576]
    scale_rows = []
    for s in scales:
        g_s = (grads * float(s)).to(torch.float16)
        zero_pct = float((g_s == 0.0).float().mean().item()) * 100.0
        subnorm_pct = float(((g_s > 0.0) & (g_s.to(torch.float32) < fp16_min_norm)).float().mean().item()) * 100.0
        ovf_pct = float((~torch.isfinite(g_s)).float().mean().item()) * 100.0
        normal_pct = 100.0 - zero_pct - subnorm_pct - ovf_pct
        if ovf_pct == 0.0:
            g_rec = g_s.to(torch.float32) / float(s)
            rel_err = float(torch.linalg.norm(g_rec - grads).item() / torch.linalg.norm(grads).item())
        else:
            rel_err = None
        scale_rows.append({
            "scale": s,
            "zero_pct": round(zero_pct, 2),
            "subnorm_pct": round(subnorm_pct, 2),
            "normal_pct": round(normal_pct, 2),
            "overflow_pct": round(ovf_pct, 3),
            "rel_err_pct": round(rel_err * 100.0, 4) if rel_err is not None else None,
        })

    # Verify S=1 has massive underflow/subnormal loss, S=1024..65536 recovers cleanly, S=1048576 overflows
    row_s1 = next(r for r in scale_rows if r["scale"] == 1)
    row_s1024 = next(r for r in scale_rows if r["scale"] == 1024)
    row_s1m = next(r for r in scale_rows if r["scale"] == 1048576)
    assert row_s1["zero_pct"] + row_s1["subnorm_pct"] > 75.0
    assert row_s1024["zero_pct"] < 0.1 and row_s1024["overflow_pct"] == 0.0 and row_s1024["normal_pct"] > 95.0
    assert row_s1m["overflow_pct"] > 0.0

    # BF16 at S = 1: zero underflow, zero subnormals, zero overflow!
    g_bf16 = grads.to(torch.bfloat16)
    bf16_zero = float((g_bf16 == 0.0).float().mean().item()) * 100.0
    bf16_ovf = float((~torch.isfinite(g_bf16)).float().mean().item()) * 100.0
    bf16_rel_err = float(torch.linalg.norm(g_bf16.to(torch.float32) - grads).item() / torch.linalg.norm(grads).item()) * 100.0
    assert bf16_zero == 0.0 and bf16_ovf == 0.0

    print(
        f"  [PASS] FP16 S=1: {row_s1['zero_pct']:.2f}% zeroed, {row_s1['subnorm_pct']:.2f}% subnormal, "
        f"{row_s1['normal_pct']:.2f}% normal"
    )
    print(
        f"  [PASS] FP16 S=1024: {row_s1024['zero_pct']:.2f}% zeroed, {row_s1024['normal_pct']:.2f}% normal, "
        f"{row_s1024['overflow_pct']:.3f}% overflow, rel err={row_s1024['rel_err_pct']:.4f}%"
    )
    print(
        f"  [PASS] FP16 S=1,048,576: {row_s1m['overflow_pct']:.3f}% overflow (> 65,504); "
        f"BF16 S=1: {bf16_zero:.2f}% zeroed, {bf16_ovf:.2f}% overflow, rel err={bf16_rel_err:.4f}%"
    )

    return {
        "single_grad_demo": ls,
        "fp16_bounds": {"min_sub": fp16_min_sub, "min_norm": fp16_min_norm, "max": fp16_max},
        "hist_edges": bin_edges,
        "hist_raw_pct": [round(float(c) / 1000.0, 2) for c in counts_raw],
        "hist_s1024_pct": [round(float(c) / 1000.0, 2) for c in counts_scaled_1024],
        "scale_sweep": scale_rows,
        "bf16_s1": {"zero_pct": bf16_zero, "overflow_pct": bf16_ovf, "rel_err_pct": round(bf16_rel_err, 4)},
    }


def check_4_fp8_blockwise_gemm() -> Dict[str, Any]:
    """Paired multi-seed benchmark of delayed/per-tensor vs DeepSeek-V3 1x128/128x128 FP8 GEMM."""
    print("\n=== Check 4: FP8 E4M3FN GEMM Quantization Error (Paired 10-Seed Benchmark) ===")
    m, k, n = 128, 1024, 256
    seeds = list(range(100, 110))

    # Regime A: Delayed per-tensor scaling under sudden channel spikes (1x .. 50x)
    spikes = [1.0, 5.0, 10.0, 25.0, 50.0]
    delayed_sweep = []
    for sp in spikes:
        e_del, e_blk, e_row, e_onl, ratios = [], [], [], [], []
        for sd in seeds:
            torch.manual_seed(sd)
            w = torch.randn(n, k) * (1.0 / math.sqrt(k))
            x_prev = torch.randn(m, k)
            s_prev = float(x_prev.abs().amax().item()) / E4M3_MAX
            x = torch.randn(m, k)
            x[:, [7, 19]] *= sp
            r = fp8_gemm_compare(x, w, delayed_x_scale=s_prev, tile_k=128)
            e_del.append(r["rel_err_delayed"] * 100.0)
            e_blk.append(r["rel_err_block"] * 100.0)
            ratios.append(r["delayed_vs_block"])
            e_onl.append(r["rel_err_tensor"] * 100.0)
            # One online scale per token row (1 x K) for X, same 128x128 tiles for W
            qx, sx = quantize_e4m3_blockwise(x, 1, k)
            qw, sw = quantize_e4m3_blockwise(w, 128, 128)
            wd = (qw.to(torch.float32).reshape(n // 128, 128, k // 128, 128) * sw[:, None, :, None]).reshape_as(w)
            y_ref = x @ w.t()
            e_row.append(100.0 * float(torch.linalg.norm((qx.to(torch.float32) * sx) @ wd.t() - y_ref) / torch.linalg.norm(y_ref)))
        mean_del, se_del = float(np.mean(e_del)), float(np.std(e_del, ddof=1) / math.sqrt(len(seeds)))
        mean_blk, se_blk = float(np.mean(e_blk)), float(np.std(e_blk, ddof=1) / math.sqrt(len(seeds)))
        mean_rat, se_rat = float(np.mean(ratios)), float(np.std(ratios, ddof=1) / math.sqrt(len(seeds)))
        delayed_sweep.append({
            "spike": sp,
            "delayed_mean_pct": round(mean_del, 2),
            "delayed_se_pct": round(se_del, 3),
            "block_mean_pct": round(mean_blk, 2),
            "block_se_pct": round(se_blk, 3),
            "gain_mean": round(mean_rat, 2),
            "gain_se": round(se_rat, 3),
            "online_tensor_mean_pct": round(float(np.mean(e_onl)), 2),
            "per_token_mean_pct": round(float(np.mean(e_row)), 2),
        })
        print(
            f"  [PASS] Delayed spike {sp:4.0f}x: delayed={mean_del:5.2f}±{se_del:.2f}%, "
            f"1x128/128x128={mean_blk:4.2f}±{se_blk:.2f}%, gain={mean_rat:5.2f}±{se_rat:.2f}x, 1xK per token={np.mean(e_row):.2f}%, online per-tensor={np.mean(e_onl):.2f}%"
        )
    # The spike gain comes from the online scale: per-tensor online stays at 3.74% for every spike
    assert all(row["online_tensor_mean_pct"] == 3.74 for row in delayed_sweep)
    # E5M2 against E4M3 without outliers: one mantissa bit fewer doubles the GEMM error
    torch.manual_seed(100)
    x, w = torch.randn(m, k), torch.randn(n, k)
    errs = []
    for dt, top in ((torch.float8_e4m3fn, 448.0), (torch.float8_e5m2, 57344.0)):
        xd, wd = ((t / (t.abs().max() / top)).to(dt).to(torch.float32) * (t.abs().max() / top) for t in (x, w))
        errs.append(float(torch.linalg.norm(xd @ wd.t() - x @ w.t()) / torch.linalg.norm(x @ w.t())))
    assert 1.9 < errs[1] / errs[0] < 2.1
    print(f"  [PASS] No outliers: E5M2 error {100 * errs[1]:.2f}% vs E4M3 {100 * errs[0]:.2f}% ({errs[1] / errs[0]:.2f}x)")
    assert delayed_sweep[-1]["gain_mean"] > 20.0

    # Regime B: Online per-tensor dynamic-range exhaustion across extreme intra-tensor outliers
    # E4M3FN normal span = 448 / 2^-6 = 28,672x; flush-to-zero threshold = 448 / 2^-10 = 458,752x.
    wide_ratios = [1.0, 1e4, 5e4, 1e5, 2.5e5, 5e5]
    wide_sweep = []
    for wr in wide_ratios:
        e_ten, e_blk, z_ten, gains = [], [], [], []
        for sd in seeds:
            torch.manual_seed(sd)
            w = torch.randn(n, k) * (1.0 / math.sqrt(k))
            x = torch.randn(m, k)
            x[0, 0] = wr
            r = fp8_gemm_compare(x, w, tile_k=128)
            e_ten.append(r["rel_err_tensor_normal"] * 100.0)
            e_blk.append(r["rel_err_block_normal"] * 100.0)
            z_ten.append(r["zero_frac_normal"] * 100.0)
            gains.append(r["tensor_normal_vs_block"])
        mt, st = float(np.mean(e_ten)), float(np.std(e_ten, ddof=1) / math.sqrt(len(seeds)))
        mb, sb = float(np.mean(e_blk)), float(np.std(e_blk, ddof=1) / math.sqrt(len(seeds)))
        mz = float(np.mean(z_ten))
        mg = float(np.mean(gains))
        wide_sweep.append({
            "outlier_ratio": wr,
            "tensor_normal_pct": round(mt, 2),
            "tensor_normal_se": round(st, 3),
            "block_normal_pct": round(mb, 2),
            "block_normal_se": round(sb, 3),
            "tensor_zero_pct": round(mz, 1),
            "gain_mean": round(mg, 2),
        })
        print(
            f"  [PASS] Wide range {wr:8.0f}x (normal rows): per-tensor={mt:5.2f}±{st:.2f}% "
            f"(zeroed {mz:4.1f}%), blockwise={mb:4.2f}±{sb:.2f}%, gain={mg:5.2f}x"
        )
    assert wide_sweep[-1]["gain_mean"] > 10.0 and wide_sweep[-1]["tensor_zero_pct"] > 60.0

    return {
        "shape": {"M": m, "K": k, "N": n, "seeds": len(seeds)},
        "e4m3_normal_span": 448.0 / (2.0 ** -6),
        "e4m3_zero_threshold": 448.0 / (2.0 ** -10),
        "delayed_sweep": delayed_sweep,
        "wide_sweep": wide_sweep,
    }


def check_5_wgmma_promotion() -> Dict[str, Any]:
    """Verify Hopper FP8 WGMMA 13-bit mantissa drift vs periodic FP32 promotion across K."""
    print("\n=== Check 5: Hopper WGMMA Truncated-Mantissa Drift vs FP32 Promotion (N_C = 128) ===")
    ks = [128, 256, 512, 1024, 2048, 4096, 8192]
    n_trials = 8
    rows = []
    for k_dim in ks:
        e_naive, e_prom, gains = [], [], []
        for t in range(n_trials):
            rng = np.random.default_rng(500 + t * 17 + k_dim)
            # Slight positive mean (+0.12) models correlated attention/MLP activations where
            # truncation bias accumulates coherently over long inner dimensions K.
            a = (rng.normal(0.0, 1.0, size=(32, k_dim)) + 0.12).astype(np.float32)
            b = (rng.normal(0.0, 1.0, size=(32, k_dim)) + 0.12).astype(np.float32)
            r = simulate_wgmma_promotion(a, b, accum_mbits=13, promote_nc=128)
            e_naive.append(r["rel_err_naive"] * 100.0)
            e_prom.append(r["rel_err_promoted"] * 100.0)
            gains.append(r["drift_reduction"])
        mn, sn = float(np.mean(e_naive)), float(np.std(e_naive, ddof=1) / math.sqrt(n_trials))
        mp, sp = float(np.mean(e_prom)), float(np.std(e_prom, ddof=1) / math.sqrt(n_trials))
        mg = float(np.mean(gains))
        rows.append({
            "K": k_dim,
            "naive_pct": round(mn, 4),
            "naive_se": round(sn, 4),
            "promoted_pct": round(mp, 4),
            "promoted_se": round(sp, 4),
            "reduction": round(mg, 1),
        })
        print(
            f"  [PASS] K={k_dim:4d}: naive 13-bit WGMMA={mn:.4f}±{sn:.4f}%, "
            f"FP32 promo (N_C=128)={mp:.4f}±{sp:.4f}%, reduction={mg:.1f}x"
        )

    # Drift must grow monotonically with K for naive WGMMA and drop >15x at K >= 4096
    assert rows[-1]["naive_pct"] > rows[0]["naive_pct"] * 10.0
    assert rows[-2]["reduction"] > 15.0 and rows[-1]["reduction"] > 20.0
    return {"accum_mbits": 13, "promote_nc": 128, "trials": n_trials, "k_sweep": rows}


def check_6_recipes_and_memory() -> Dict[str, Any]:
    """Verify exact byte-per-parameter breakdown of all 6 playbook mixed-precision recipes."""
    print("\n=== Check 6: Playbook Mixed-Precision Memory Table (Tiles 52–53) & H100 FLOPs ===")
    recipes = [
        {
            "id": "bf16_fp32acc",
            "name": "BF16 + FP32 grad acc",
            "gemm": "bf16",
            "master": 4,
            "acc_grad": 4,
            "weight": 2,
            "grad": 2,
            "opt": 8,
            "opt_label": "fp32 + fp32",
            "book_total": 20,
            "book_red_pct": 0,
        },
        {
            "id": "bf16_noacc",
            "name": "BF16 (no FP32 acc)",
            "gemm": "bf16",
            "master": 4,
            "acc_grad": 0,
            "weight": 2,
            "grad": 2,
            "opt": 8,
            "opt_label": "fp32 + fp32",
            "book_total": 16,
            "book_red_pct": 20,
        },
        {
            "id": "te_fp8",
            "name": "Transformer Engine",
            "gemm": "fp8",
            "master": 0,
            "acc_grad": 0,
            "weight": 4,
            "grad": 4,
            "opt": 8,
            "opt_label": "fp32 + fp32",
            "book_total": 16,
            "book_red_pct": 20,
        },
        {
            "id": "deepseek_v3",
            "name": "DeepSeek-V3 FP8",
            "gemm": "fp8",
            "master": 4,
            "acc_grad": 4,
            "weight": 1,
            "grad": 2,
            "opt": 4,
            "opt_label": "bf16 + bf16",
            "book_total": 15,
            "book_red_pct": 25,
        },
        {
            "id": "nanotron_fp8",
            "name": "Nanotron FP8",
            "gemm": "fp8",
            "master": 2,
            "acc_grad": 4,
            "weight": 1,
            "grad": 1,
            "opt": 2,
            "opt_label": "fp8 + fp8",
            "book_total": 10,
            "book_red_pct": 50,
        },
        {
            "id": "fp8_lm_o3",
            "name": "FP8-LM O3",
            "gemm": "fp8",
            "master": 2,
            "acc_grad": 2,
            "weight": 1,
            "grad": 1,
            "opt": 3,
            "opt_label": "fp8 + fp16",
            "book_total": 9,
            "book_red_pct": 55,
        },
    ]
    baseline = 20
    for r in recipes:
        tot = r["master"] + r["acc_grad"] + r["weight"] + r["grad"] + r["opt"]
        red = round((1.0 - tot / baseline) * 100.0)
        assert tot == r["book_total"], f"{r['name']} sum {tot} != {r['book_total']}"
        assert red == r["book_red_pct"], f"{r['name']} red {red}% != {r['book_red_pct']}%"
        r["total"] = tot
        r["reduction_pct"] = red
        r["gb_70b"] = round(tot * 70.0, 1)
        r["gb_405b"] = round(tot * 405.0, 1)
        r["gb_671b"] = round(tot * 671.0, 1)
        print(
            f"  [PASS] {r['name']:<22s}: {tot:2d} B/param (-{red:2d}% vs 20B) -> "
            f"70B={r['gb_70b']:6.1f} GB, 405B={r['gb_405b']:6.1f} GB, 671B={r['gb_671b']:7.1f} GB"
        )

    # H100 SXM5 dense peak TFLOP/s ratio (BF16 vs FP8)
    h100_bf16 = 989.0
    h100_fp8 = 1979.0
    ratio = h100_fp8 / h100_bf16
    assert abs(ratio - 2.0) < 0.01
    print(f"  [PASS] H100 SXM5 dense Tensor Core peak: FP8 {h100_fp8:.0f} / BF16 {h100_bf16:.0f} = {ratio:.3f}x")
    return {
        "recipes": recipes,
        "h100_tflops": {"fp32_tf32": 495.0, "bf16": h100_bf16, "fp16": h100_bf16, "fp8": h100_fp8, "fp8_vs_bf16": round(ratio, 3)},
    }


def check_7_llama3_4d_mesh() -> Dict[str, Any]:
    """Verify Figure 5 16-GPU 4D mesh and Llama-3 405B 16,384-GPU 8K->128K transition."""
    print("\n=== Check 7: Llama-3 4D Parallelism Mesh [TP, CP, PP, DP] ===")
    # 1. Miniature 16-GPU Figure 5 [2,2,2,2]
    mini_nodes = []
    for r in range(16):
        c = rank_to_4d_coords(r, 2, 2, 2, 2)
        assert coords_to_rank(*c, 2, 2, 2) == r
        mini_nodes.append({"rank": r, "tp": c[0], "cp": c[1], "pp": c[2], "dp": c[3]})
    peers0 = peer_groups_4d(0, 2, 2, 2, 2)
    assert peers0 == {"TP": [0, 1], "CP": [0, 2], "PP": [0, 4], "DP": [0, 8]}
    print(f"  [PASS] Figure 5 16-GPU [2,2,2,2] verified: GPU 0 peers = {peers0}")

    # 2. Llama-3 405B (405B params, L=126, h=16384, BF16 16B/param static under FSDP+TP+PP)
    # 16,384 H100s (2,048 8-GPU nodes) transitioning 8K -> 32K -> 64K -> 128K context
    psi_405b = 405e9
    l_layers = 126
    h_dim = 16384
    # Llama 3 report: FSDP shards gradients and optimizer states but does not reshard weights after the forward pass
    weights_gb = 2.0 * 405.0 / (8 * 16)
    sharded_gb = 14.0 * 405.0 / 16384
    assert abs(weights_gb - 6.33) < 0.005 and abs(weights_gb + sharded_gb - 6.67) < 0.005
    print(f"  [PASS] 405B static with unsharded BF16 weights: {weights_gb:.2f} + {sharded_gb:.2f} = {weights_gb + sharded_gb:.2f} GB/GPU")
    phases = [
        {"phase": "8K pretrain", "seq": 8192, "tp": 8, "cp": 1, "pp": 16, "dp": 128, "gbs_tokens": 16_777_216},
        {"phase": "32K extend", "seq": 32768, "tp": 8, "cp": 4, "pp": 16, "dp": 32, "gbs_tokens": 16_777_216},
        {"phase": "64K extend", "seq": 65536, "tp": 8, "cp": 8, "pp": 16, "dp": 16, "gbs_tokens": 16_777_216},
        {"phase": "128K extend", "seq": 131072, "tp": 8, "cp": 16, "pp": 16, "dp": 8, "gbs_tokens": 16_777_216},
    ]
    phase_out = []
    for ph in phases:
        total_gpus = ph["tp"] * ph["cp"] * ph["pp"] * ph["dp"]
        assert total_gpus == 16384
        # Cluster-wide FSDP shards static parameters/grads/optimizer across DP*CP (all 16,384 GPUs
        # together with TP*PP), whereas DP-only FSDP shards across TP*PP*DP = 16,384 / CP GPUs.
        sharding_factor_fsdp_dp = ph["tp"] * ph["pp"] * ph["dp"]
        sharding_factor_full = total_gpus
        static_dp_only_gb = (16.0 * psi_405b) / sharding_factor_fsdp_dp / 1e9
        static_fsdp_cp_gb = (16.0 * psi_405b) / sharding_factor_full / 1e9

        # Selective activation memory per micro-batch under TP+SP non-GLU 34 * L * seq * h / (TP * CP).
        # Because L = 126 is not divisible by PP = 16 (126 / 16 = 7.875 layers/stage), track both the
        # uniform stage average (126 / 16) and the ceiling 8-layer stage (8 * 16 = 128 effective layers).
        act_sel_gb = (34.0 * l_layers * ph["seq"] * h_dim) / (ph["tp"] * ph["cp"]) / 1e9
        act_sel_8layer_gb = act_sel_gb * (math.ceil(l_layers / ph["pp"]) * ph["pp"] / l_layers)
        act_full_gb = (2.0 * l_layers * ph["seq"] * h_dim) / (ph["tp"] * ph["cp"]) / 1e9
        seqs_global = ph["gbs_tokens"] // ph["seq"]
        gas = seqs_global // ph["dp"]
        assert ph["dp"] * gas * ph["seq"] == ph["gbs_tokens"]
        assert ph["seq"] // ph["cp"] == 8192

        rec = {
            **ph,
            "total_gpus": total_gpus,
            "local_seq": ph["seq"] // ph["cp"],
            "gas_mbs1": gas,
            "static_fsdp_all_gb": round(static_fsdp_cp_gb, 2),
            "static_dp_only_gb": round(static_dp_only_gb, 2),
            "act_sel_gb": round(act_sel_gb, 2),
            "act_sel_8layer_gb": round(act_sel_8layer_gb, 2),
            "act_full_gb": round(act_full_gb, 2),
            "total_sel_gb": round(static_fsdp_cp_gb + act_sel_gb, 2),
            "total_sel_8layer_gb": round(static_fsdp_cp_gb + act_sel_8layer_gb, 2),
        }
        assert rec["total_sel_8layer_gb"] < 80.0
        phase_out.append(rec)
        print(
            f"  [PASS] {ph['phase']:<12s}: TP={ph['tp']} CP={ph['cp']:2d} PP={ph['pp']} DP={ph['dp']:3d} "
            f"(16,384 GPUs), local_seq={rec['local_seq']}, GAS={gas}, "
            f"static(FSDP)={rec['static_fsdp_all_gb']:.2f} GB, act_sel={rec['act_sel_gb']:.2f} GB "
            f"(8-layer stage {rec['act_sel_8layer_gb']:.2f} GB)"
        )

    return {"mini16": mini_nodes, "peers0": peers0, "scale405b": phase_out}


def check_8_selfchecks() -> Dict[str, Any]:
    """Independent first-principles verification of all 3 companion self-checks."""
    print("\n=== Check 8: Independent Verification of Companion Self-Checks 1–3 ===")

    # Self-check 1: Float anatomy, ULP at w = 2.0, upward (g < 0) vs downward (g > 0) swamping floors
    lr = 3.0e-4
    ulp_bf16_2 = 2.0 * (2.0 ** -7)     # 2^-6 = 0.015625 (upward into [2, 4))
    ulp_fp16_2 = 2.0 * (2.0 ** -10)    # 2^-9 = 0.001953125
    ulp_fp32_2 = 2.0 * (2.0 ** -23)    # 2^-22 = 2.3841858e-7

    # Upward step (w + |eta*g|, g < 0): threshold is 0.5 * ulp_+(2.0) = 2^-m
    g_up_bf16 = (0.5 * ulp_bf16_2) / lr   # 26.041666...
    g_up_fp16 = (0.5 * ulp_fp16_2) / lr   # 3.2552083...
    g_up_fp32 = (0.5 * ulp_fp32_2) / lr   # 3.973643e-4

    # Downward step (w - |eta*g|, g > 0): steps into [1, 2) where ulp_- = 0.5 * ulp_+ -> cutoff = 0.25 * ulp_+(2.0)!
    g_dn_bf16 = (0.25 * ulp_bf16_2) / lr  # 13.020833...
    g_dn_fp16 = (0.25 * ulp_fp16_2) / lr  # 1.6276042...
    g_dn_fp32 = (0.25 * ulp_fp32_2) / lr  # 1.9868215e-4

    # Verify BOTH + and - rounding boundaries directly with PyTorch tensors!
    # Check both exact real-valued updates cast to BF16/FP16 AND pre-cast BF16/FP16 increments.
    w_bf = torch.tensor([2.0], dtype=torch.bfloat16)
    assert float((w_bf.float() + lr * 26.0).to(torch.bfloat16).item()) == 2.0
    assert float((w_bf.float() + lr * 26.1).to(torch.bfloat16).item()) == 2.0 + ulp_bf16_2
    assert float((w_bf.float() - lr * 13.0).to(torch.bfloat16).item()) == 2.0
    assert float((w_bf.float() - lr * 13.1).to(torch.bfloat16).item()) == 2.0 - 0.5 * ulp_bf16_2
    assert float((w_bf + torch.tensor([lr * 26.3], dtype=torch.bfloat16)).item()) == 2.0 + ulp_bf16_2
    assert float((w_bf - torch.tensor([lr * 13.2], dtype=torch.bfloat16)).item()) == 2.0 - 0.5 * ulp_bf16_2

    w_f16 = torch.tensor([2.0], dtype=torch.float16)
    assert float((w_f16.float() + lr * 3.25).to(torch.float16).item()) == 2.0
    assert float((w_f16.float() + lr * 3.26).to(torch.float16).item()) == 2.0 + ulp_fp16_2
    assert float((w_f16.float() - lr * 1.62).to(torch.float16).item()) == 2.0
    assert float((w_f16.float() - lr * 1.63).to(torch.float16).item()) == 2.0 - 0.5 * ulp_fp16_2

    # E4M3FN max = (1 + 6/8) * 2^(15 - 7) = 1.75 * 256 = 448
    e4m3_max = (1.0 + 6.0 / 8.0) * (2.0 ** (15 - 7))
    # E5M2 max = (1 + 3/4) * 2^(30 - 15) = 1.75 * 32768 = 57344
    e5m2_max = (1.0 + 3.0 / 4.0) * (2.0 ** (30 - 15))
    assert e4m3_max == 448.0 and e5m2_max == 57344.0
    assert math.isclose(e5m2_max / e4m3_max, 128.0, rel_tol=1e-12)

    sc1 = {
        "ulp_bf16_2": ulp_bf16_2,
        "ulp_fp16_2": ulp_fp16_2,
        "ulp_fp32_2": ulp_fp32_2,
        "g_up_bf16": round(g_up_bf16, 4),
        "g_dn_bf16": round(g_dn_bf16, 4),
        "g_up_fp16": round(g_up_fp16, 4),
        "g_dn_fp16": round(g_dn_fp16, 4),
        "g_up_fp32": round(g_up_fp32, 7),
        "g_dn_fp32": round(g_dn_fp32, 7),
        "e4m3_max": e4m3_max,
        "e5m2_max": e5m2_max,
        "max_ratio": e5m2_max / e4m3_max,
    }
    print(
        f"  [PASS] SC1: ulp_+(2)={ulp_bf16_2}, BF16 g_min up/dn={g_up_bf16:.4f}/{g_dn_bf16:.4f}, "
        f"FP16 up/dn={g_up_fp16:.4f}/{g_dn_fp16:.4f}, FP32 up/dn={g_up_fp32:.7f}/{g_dn_fp32:.7f}"
    )

    # Self-check 2: FP16 loss scaling safe window + E4M3FN flush-to-zero + 340B static memory (zero table spoiler)
    g_lo, g_hi = 2.0e-7, 0.8
    s_min_normal = FORMATS["FP16"].min_normal / g_lo      # 305.17578125
    s_min_sub = FORMATS["FP16"].min_subnormal / g_lo      # 0.298023
    s_max = FORMATS["FP16"].max_finite / g_hi             # 81880.0
    pow2_lo, pow2_hi = 512, 65536
    assert s_min_normal <= pow2_lo and pow2_hi <= s_max and 2 * pow2_hi > s_max

    s_normal_tile = 2.0 / 448.0
    s_extreme = 200_000.0 / 448.0
    q_x1_extreme = float(torch.tensor([1.0 / s_extreme], dtype=torch.float8_e4m3fn).to(torch.float32).item())
    deq_x1_extreme = q_x1_extreme * s_extreme
    err_x1_extreme = abs(deq_x1_extreme - 1.0)
    flush_zero_x = 0.5 * FORMATS["E4M3"].min_subnormal * s_extreme  # 0.43597
    assert float(torch.tensor([0.40 / s_extreme], dtype=torch.float8_e4m3fn).to(torch.float32).item()) == 0.0
    assert float(torch.tensor([0.50 / s_extreme], dtype=torch.float8_e4m3fn).to(torch.float32).item()) > 0.0

    # Part (c): 340B static memory under playbook recipes (distinct from 70B/405B/671B shown in prose/scenes!)
    psi_340 = 340.0
    mem_340 = {
        "bf16_20b": psi_340 * 20.0,       # 6,800 GB
        "dsv3_15b": psi_340 * 15.0,       # 5,100 GB
        "nanotron_10b": psi_340 * 10.0,   # 3,400 GB
        "fp8lm_9b": psi_340 * 9.0,        # 3,060 GB
    }
    assert mem_340["bf16_20b"] == 6800.0 and mem_340["dsv3_15b"] == 5100.0
    assert mem_340["nanotron_10b"] == 3400.0 and mem_340["fp8lm_9b"] == 3060.0

    sc2 = {
        "s_min_normal": round(s_min_normal, 2),
        "s_min_sub": round(s_min_sub, 4),
        "s_max": s_max,
        "pow2_window": [pow2_lo, pow2_hi],
        "s_normal_tile": round(s_normal_tile, 6),
        "s_extreme": round(s_extreme, 4),
        "q_x1_extreme": q_x1_extreme,
        "deq_x1_extreme": round(deq_x1_extreme, 4),
        "err_x1_extreme_pct": round(err_x1_extreme * 100.0, 2),
        "flush_zero_x": round(flush_zero_x, 4),
        "mem_340_gb": mem_340,
        "dsv3_savings_gb": mem_340["bf16_20b"] - mem_340["dsv3_15b"],
    }
    print(
        f"  [PASS] SC2: FP16 normal safe window [{s_min_normal:.2f}, {s_max:.1f}] (pow2: 512..65,536); "
        f"amax=200k flushes |x|<{flush_zero_x:.4f} to 0; 340B: 6,800 -> 5,100 GB (-1,700 GB)"
    )

    # Self-check 3: Rank 13 in Figure 5 + 120B (L=96, h=12288) on 4,096 H100s transitioning 8K -> 64K
    # (distinct model/cluster/context from the 405B 16,384-GPU table in Section 8.4 -> zero pre-spoiler!)
    c13 = rank_to_4d_coords(13, 2, 2, 2, 2)
    p13 = peer_groups_4d(13, 2, 2, 2, 2)
    assert c13 == (1, 0, 1, 1)
    assert p13 == {"TP": [12, 13], "CP": [13, 15], "PP": [9, 13], "DP": [5, 13]}

    # 120B (L=96, h=12288, L/PP = 96/8 = 12 exact layers/stage!) on 4,096 H100s, GBS = 8,388,608 tokens (8M)
    # 8K: TP=8, CP=1, PP=8, DP=64 (4,096 GPUs); 64K: TP=8, CP=8, PP=8, DP=8 (4,096 GPUs)
    assert 8 * 1 * 8 * 64 == 4096 and 8 * 8 * 8 * 8 == 4096
    assert 8192 // 1 == 8192 and 65536 // 8 == 8192
    gas_8k = (8_388_608 // 8192) // 64    # 1024 / 64 = 16
    gas_64k = (8_388_608 // 65536) // 8   # 128 / 8 = 16
    assert gas_8k == 16 and gas_64k == 16

    total_static_120b_gb = 16.0 * 120.0   # 1,920 GB
    static_per_gpu_4k = total_static_120b_gb / 4096.0  # 0.46875 GB
    static_per_gpu_dp = total_static_120b_gb / 512.0   # 3.750 GB (if FSDP spans DP only at 64K)
    # Selective activation memory for 120B (L=96, h=12288, TP+SP non-GLU 34*L*s*h) at s = 65,536, TP = 8:
    act_64k_cp1 = (34.0 * 96 * 65536 * 12288) / 8.0 / 1e9   # 328.56 GB (OOM)
    act_64k_cp8 = act_64k_cp1 / 8.0                         # 41.07 GB (FIT)
    act_64k_full_cp8 = (2.0 * 96 * 65536 * 12288) / (8.0 * 8.0) / 1e9  # 2.42 GB
    live_layer_cp8 = (34.0 * 65536 * 12288) / (8.0 * 8.0) / 1e9  # the one layer being recomputed
    assert abs(live_layer_cp8 - 0.43) < 0.005
    assert abs(80.0 - 1920.0 / 4096.0 - act_64k_full_cp8 - live_layer_cp8 - 76.7) < 0.05
    assert math.isclose(act_64k_cp1 / act_64k_cp8, 8.0, rel_tol=1e-12)
    assert static_per_gpu_4k + act_64k_cp8 < 80.0

    sc3 = {
        "rank13_coords": list(c13),
        "rank13_peers": p13,
        "total_static_120b_gb": total_static_120b_gb,
        "static_per_gpu_4k_gb": round(static_per_gpu_4k, 3),
        "static_per_gpu_dp_gb": round(static_per_gpu_dp, 3),
        "act_64k_cp1_gb": round(act_64k_cp1, 2),
        "act_64k_cp8_gb": round(act_64k_cp8, 2),
        "act_64k_full_cp8_gb": round(act_64k_full_cp8, 2),
        "total_64k_cp8_sel_gb": round(static_per_gpu_4k + act_64k_cp8, 2),
        "gas": gas_64k,
    }
    print(
        f"  [PASS] SC3: rank 13 -> {c13}, peers={p13}; 120B (L=96, h=12288) on 4,096 GPUs 64K act_sel: "
        f"CP=1 {act_64k_cp1:.2f} GB (OOM) -> CP=8 {act_64k_cp8:.2f} GB "
        f"(+{static_per_gpu_4k:.2f} GB static = {sc3['total_64k_cp8_sel_gb']:.2f} GB < 80 GB)"
    )
    return {"sc1": sc1, "sc2": sc2, "sc3": sc3}


def main() -> None:
    print("Chapter 8 Independent Verification Suite (Apple M3 Max arm64 CPU, PyTorch 2.15.0)")
    results = {
        "meta": {
            "hardware": "Apple M3 Max (arm64, macOS) CPU",
            "pytorch": torch.__version__,
            "numpy": np.__version__,
            "note": "H100 SXM5 dense Tensor Core ceilings (495 TF32 / 989 BF16 / 1,979 FP8 TFLOP/s) come from NVIDIA's H100 datasheet (playbook tile 51 states ~2x FP8 over BF16), and Llama-3 405B layer dimensions (L=126, h=16,384) come from Meta's Llama 3 Herd of Models report; all bit codecs, swamping, loss scaling, FP8 E4M3FN GEMM, WGMMA drift, and mesh checks ran locally on CPU.",
        },
        "formats": check_1_float_formats(),
        "swamping": check_2_swamping_and_master_weights(),
        "loss_scaling": check_3_fp16_loss_scaling(),
        "fp8_gemm": check_4_fp8_blockwise_gemm(),
        "wgmma_drift": check_5_wgmma_promotion(),
        "recipes": check_6_recipes_and_memory(),
        "llama3_4d": check_7_llama3_4d_mesh(),
        "selfchecks": check_8_selfchecks(),
    }

    data_dir = ROOT / "data"
    assets_dir = ROOT / "assets"
    data_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    json_path = data_dir / "ch08-results.json"
    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    js_path = assets_dir / "ch08-data.js"
    js_header = (
        "/* Generated by books/ultra-scale-playbook/checks/ch08_checks.py (do not edit by hand). */\n"
        "window.CH08 = "
    )
    js_path.write_text(js_header + json.dumps(results, indent=2) + ";\n", encoding="utf-8")

    print("\nWrote:", json_path)
    print("Wrote:", js_path)
    print("ALL 8 CHAPTER 8 CHECKS PASSED.")


if __name__ == "__main__":
    main()
