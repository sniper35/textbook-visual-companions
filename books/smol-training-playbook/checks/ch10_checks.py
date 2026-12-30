#!/usr/bin/env python3
"""Deterministic verification suite for The Smol Training Playbook, Chapter 10.

Covers pp. 186-205 (Storage, Cluster Resilience and Parallelism Sizing):
  1. Verbatim 6x8 CPU-ONLY bandwidth heatmaps from p-191.png & p-192.png, implied
     64K IOPS and latency, GiB/s vs GB/s unit check, and checkpoint write times.
  2. Local Apple M3 Max APFS SSD sequential read/write micro-benchmark (1 GiB
     temp file inside TemporaryDirectory, cleaned up immediately on exit; 5 runs
     reporting median and IQR, clearly distinguished from p5 8xNVMe RAID 0).
     On macOS os.fsync leaves the data in the drive's own cache, so a write ends
     with F_FULLFSYNC, which waits until the drive has flushed that cache.
  3. DCGM diagnostic levels, AllReduce thermal-throttling schematic anchors,
     and StarCoder/SmolLM3 checkpoint retention counts.
  4. Young (1974) / Daly (2006) optimal checkpoint interval & exact renewal
     goodput verified against a seeded NumPy Monte Carlo renewal simulation.
  5. SmolLM3 GPU sizing (720 TF achieved vs 989.4 TF datasheet peak vs 500 TF
     sm_75 regression) and Amdahl's Law strong-scaling curves (s = 0..0.20).
  6. Exact nanotron predict_memory breakdown & timeline from p-202.png, 384-GPU
     factorizations, and ValueError guard tests on code/ch10_examples.py.
  7. Exact calculations for Companion Self-Checks ex1, ex2, and ex3 (logged to
     stdout/data file ONLY, never exported to window.CH10 to prevent spoilers).

Writes books/smol-training-playbook/assets/ch10-data.js.
Run: .venv/bin/python books/smol-training-playbook/checks/ch10_checks.py
"""
from __future__ import annotations

import json
import math
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

BOOK_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BOOK_DIR / "code"))

import ch10_examples as ex  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from saved_run import keep_saved  # noqa: E402

DATA_JS_PATH = BOOK_DIR / "assets" / "ch10-data.js"
GIB_TO_GB = (1024.0 ** 3) / 1e9  # 1.073741824

THREADS = [1, 4, 8, 16, 32, 64]
IO_LABELS = ["64K", "128K", "256K", "512K", "1M", "2M", "4M", "8M"]
IO_BYTES = [64 * 1024, 128 * 1024, 256 * 1024, 512 * 1024, 1024 * 1024, 2 * 1024 * 1024, 4 * 1024 * 1024, 8 * 1024 * 1024]

# Verbatim CPU-ONLY Bandwidth (GiB/s) heatmaps transcribed from p-191.png & p-192.png.
HEATMAPS_GIBS: Dict[str, List[List[float]]] = {
    "scratch": [
        [1.20, 1.69, 2.36, 2.82, 5.29, 9.28, 14.51, 12.24],
        [4.42, 6.51, 9.96, 10.74, 13.29, 22.72, 26.59, 26.31],
        [8.27, 12.15, 13.71, 14.90, 17.91, 24.58, 24.37, 25.56],
        [14.32, 19.40, 20.15, 20.11, 22.97, 23.63, 25.39, 24.91],
        [18.27, 23.25, 24.57, 24.83, 25.52, 26.41, 26.04, 25.14],
        [20.59, 24.29, 21.55, 24.28, 26.59, 23.33, 26.38, 26.35],
    ],
    "fsx": [
        [0.14, 0.22, 0.31, 0.39, 0.40, 0.41, 0.51, 0.54],
        [0.56, 0.88, 1.19, 1.46, 1.58, 1.81, 1.95, 2.04],
        [1.07, 1.66, 2.22, 2.71, 2.89, 3.35, 3.58, 3.73],
        [1.98, 2.88, 3.48, 3.92, 4.21, 4.11, 4.15, 3.93],
        [2.79, 3.43, 3.81, 4.06, 4.12, 4.04, 3.92, 3.83],
        [3.10, 3.79, 4.00, 3.88, 3.89, 3.77, 3.70, 3.67],
    ],
    "admin": [
        [0.15, 0.26, 0.41, 0.58, 0.57, 0.57, 0.58, 0.57],
        [0.54, 0.79, 1.09, 1.10, 1.09, 1.08, 1.08, 1.08],
        [0.84, 1.08, 1.05, 1.12, 1.13, 1.12, 1.12, 1.12],
        [0.99, 1.06, 1.12, 1.13, 1.12, 1.12, 1.11, 1.09],
        [0.99, 1.09, 1.09, 1.11, 1.12, 1.10, 1.10, 1.07],
        [1.03, 1.09, 1.09, 1.13, 1.12, 1.13, 1.07, 1.02],
    ],
    "root": [
        [0.04, 0.06, 0.08, 0.16, 0.31, 0.60, 1.08, 1.08],
        [0.04, 0.06, 0.08, 0.16, 0.31, 0.61, 1.08, 1.08],
        [0.04, 0.06, 0.08, 0.16, 0.31, 0.73, 1.08, 1.09],
        [0.04, 0.06, 0.08, 0.16, 0.31, 0.76, 1.09, 1.09],
        [0.04, 0.06, 0.08, 0.16, 0.31, 0.77, 1.09, 1.08],
        [0.04, 0.06, 0.08, 0.16, 0.31, 0.74, 1.07, 1.06],
    ],
}

# Verified p-202.png nanotron predict_memory components (MiB).
PREDICT_MEM_MIB = {
    "bf16_model": 5865,
    "fp32_params": 11730,
    "fp32_grads": 11730,
    "optimizer_states": 23460,
    "ddp_grad_buffers": 0,
    "zero3_buffers": 0,
    "overhead": 104,
    "activations": 21288,
}

PREDICT_TIMELINE_MIB = [
    {"phase": "Model Init", "printed": 5865},
    {"phase": "Grad Accum Init", "printed": 29325},
    {"phase": "Fwd-Bwd Peak", "printed": 50613},
    {"phase": "Optimizer Step", "printed": 52785},
    {"phase": "2nd Fwd-Bwd Peak", "printed": 74073},
    {"phase": "2nd Optimizer Step", "printed": 52785},
]


def assert_close(actual: float, expected: float, rel_tol: float, abs_tol: float, label: str) -> None:
    diff = abs(actual - expected)
    bound = max(abs_tol, rel_tol * abs(expected))
    if diff > bound:
        raise AssertionError(f"{label}: actual={actual}, expected={expected}, diff={diff:.3e} > bound={bound:.3e}")


def check_storage_benchmarks() -> Dict[str, Any]:
    print("=== 1. Storage Heatmaps & Checkpoint Write Times (pp. 188-193) ===")
    summary: Dict[str, Any] = {}
    # A checkpoint keeps BF16 weights, FP32 master and AdamW moments. Gradients are recomputed, not saved.
    ckpt_mib = 52785.0 - 11730.0
    ckpt_gib = ckpt_mib / 1024.0
    ckpt_gb = (ckpt_mib * 1024.0 * 1024.0) / 1e9

    for name, mat in HEATMAPS_GIBS.items():
        arr = np.asarray(mat, dtype=np.float64)
        peak = float(arr.max())
        peaks = [
            {"threads": THREADS[r], "io": IO_LABELS[c]}
            for r, c in zip(*np.where(np.isclose(arr, peak, atol=1e-9)))
        ]
        bw_64k_t64 = float(arr[5, 0])
        iops_64k_t64 = bw_64k_t64 * (1024.0 ** 3) / (64.0 * 1024.0)
        lat_us = (64.0 / iops_64k_t64) * 1e6
        write_s = ckpt_gib / peak
        summary[name] = {
            "peak_gibs": peak,
            "peak_gbs": peak * GIB_TO_GB,
            "peak_cells": peaks,
            "bw_64k_t64_gibs": bw_64k_t64,
            "implied_iops_64k_t64": iops_64k_t64,
            "implied_latency_us": lat_us,
            "ckpt_write_s": write_s,
            "matrix_gibs": mat,
        }
        cell_str = ", ".join(f"({p['threads']}, {p['io']})" for p in peaks)
        print(
            f"  /{name:<7s} peak={peak:5.2f} GiB/s ({peak * GIB_TO_GB:5.2f} GB/s) at {cell_str}; "
            f"64K/64t={bw_64k_t64:5.2f} GiB/s -> {iops_64k_t64:,.0f} IOPS ({lat_us:.1f} us); "
            f"{ckpt_gib:.2f} GiB write={write_s:.2f} s"
        )

    assert_close(summary["scratch"]["peak_gibs"], 26.59, 0.0, 1e-9, "scratch peak")
    assert len(summary["scratch"]["peak_cells"]) == 2, "scratch peak tie at (4, 4M) and (64, 1M)"
    assert_close(summary["scratch"]["implied_iops_64k_t64"], 337347.0, 0.005, 500.0, "scratch IOPS")
    assert_close(summary["scratch"]["implied_latency_us"], 189.7, 0.01, 1.0, "scratch latency us")
    assert_close(summary["fsx"]["peak_gibs"], 4.21, 0.0, 1e-9, "fsx peak")
    assert_close(summary["admin"]["peak_gibs"], 1.13, 0.0, 1e-9, "admin peak")
    assert_close(summary["root"]["peak_gibs"], 1.09, 0.0, 1e-9, "root peak")

    tp_ratio = summary["scratch"]["peak_gibs"] / summary["fsx"]["peak_gibs"]
    iops_ratio = summary["scratch"]["implied_iops_64k_t64"] / summary["fsx"]["implied_iops_64k_t64"]
    print(f"  /scratch vs /fsx: {tp_ratio:.2f}x throughput (book: 6.3x), {iops_ratio:.2f}x IOPS (book: 6.6x)")
    print(f"  Unit check p.193: 26.59 GiB/s = {26.59 * GIB_TO_GB:.2f} GB/s (+{(GIB_TO_GB - 1) * 100:.2f}% vs decimal)")
    print(f"  SmolLM3 checkpoint (14 B/param, no gradients): {ckpt_mib:.0f} MiB = {ckpt_gib:.2f} GiB = {ckpt_gb:.2f} GB")
    print(f"  One GPU over its 14.2 GB/s host link needs {ckpt_gb / 14.2:.2f} s; a TP=2 pair {ckpt_gb / 28.4:.2f} s")

    # 24-day retention check (p. 198).
    plan_4h = ex.checkpoint_storage_plan(ckpt_gib, 26.59, 4.0, 24.0, 8, 0.999)
    plan_2h = ex.checkpoint_storage_plan(ckpt_gib, 26.59, 2.0, 24.0, 8, 0.999)
    print(f"  24d @ 4h: {int(plan_4h['n_checkpoints'])} ckpts = {plan_4h['total_tib_retained']:.2f} TiB; "
          f"24d @ 2h: {int(plan_2h['n_checkpoints'])} ckpts = {plan_2h['total_tib_retained']:.2f} TiB")
    assert int(plan_4h["n_checkpoints"]) == 144
    assert int(plan_2h["n_checkpoints"]) == 288

    return {
        "threads": THREADS,
        "ioLabels": IO_LABELS,
        "gibToGb": round(GIB_TO_GB, 9),
        "ckptMib": ckpt_mib,
        "ckptGib": round(ckpt_gib, 4),
        "ckptGb": round(ckpt_gb, 4),
        "tiers": summary,
        "scratchOverFsxTp": round(tp_ratio, 3),
        "scratchOverFsxIops": round(iops_ratio, 3),
        "plan4hTib": round(plan_4h["total_tib_retained"], 3),
        "plan2hTib": round(plan_2h["total_tib_retained"], 3),
    }


def benchmark_local_apfs() -> Dict[str, Any]:
    print("\n=== 2. Local Apple M3 Max APFS SSD Sequential Micro-Benchmark ===")
    total_bytes = 1024 * 1024 * 1024  # 1 GiB: 64 MiB fits in the drive's cache and its write rate does not repeat
    block_sizes = [64 * 1024, 256 * 1024, 1024 * 1024, 4 * 1024 * 1024, 8 * 1024 * 1024]
    labels = ["64K", "256K", "1M", "4M", "8M"]
    n_trials = 5
    chunk_bytes = 64 * 1024 * 1024
    rng = np.random.default_rng(20261221)
    # Deterministic incompressible payload to defeat APFS transparent compression; written 16 times over.
    payload = memoryview(rng.integers(0, 256, size=chunk_bytes, dtype=np.uint8).tobytes())
    darwin = sys.platform == "darwin"
    f_nocache, f_fullfsync = 48, 51  # fcntl.h on Darwin
    import fcntl  # POSIX

    writes: Dict[str, List[float]] = {lbl: [] for lbl in labels}
    reads: Dict[str, List[float]] = {lbl: [] for lbl in labels}
    with tempfile.TemporaryDirectory(prefix="smol_ch10_io_") as tmpdir:
        path = Path(tmpdir) / "seq_1g.bin"
        # Each round visits every block size, so a busy moment does not fall on one row of the table.
        for _ in range(n_trials):
            for bs, lbl in zip(block_sizes, labels):
                fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
                if darwin:
                    fcntl.fcntl(fd, f_nocache, 1)
                t0 = time.perf_counter()
                for off in range(0, total_bytes, bs):
                    k = off % chunk_bytes
                    os.write(fd, payload[k : k + bs])
                if darwin:
                    fcntl.fcntl(fd, f_fullfsync)
                else:
                    os.fsync(fd)
                writes[lbl].append(total_bytes / 1024.0 ** 3 / (time.perf_counter() - t0))
                os.close(fd)

                fd = os.open(path, os.O_RDONLY)
                if darwin:
                    fcntl.fcntl(fd, f_nocache, 1)
                t0 = time.perf_counter()
                while os.read(fd, bs):
                    pass
                reads[lbl].append(total_bytes / 1024.0 ** 3 / (time.perf_counter() - t0))
                os.close(fd)

    # Medians of five runs agreed within 13%; an IQR over five trials does not, so it is printed for the page and not kept as data.
    rows: List[Dict[str, Any]] = []
    for bs, lbl in zip(block_sizes, labels):
        w_lo, w_med, w_hi = np.percentile(writes[lbl], [25, 50, 75])
        r_lo, r_med, r_hi = np.percentile(reads[lbl], [25, 50, 75])
        rows.append({
            "io": lbl,
            "blockBytes": bs,
            "writeMedGibs": round(float(w_med), 3),
            "readMedGibs": round(float(r_med), 3),
        })
        print(
            f"  block={lbl:>4s} (1 GiB x {n_trials}): "
            f"write={w_med:.2f} GiB/s (IQR {w_hi - w_lo:.2f}), "
            f"read={r_med:.2f} GiB/s (IQR {r_hi - r_lo:.2f}), "
            f"one read = {bs / 1024.0 ** 3 / r_med * 1e6:,.0f} us"
        )

    return {
        "host": f"{platform.machine()} / {platform.platform()}",
        "fileMib": total_bytes // 1024 ** 2,
        "trials": n_trials,
        "fNocacheRequested": darwin,
        "fFullfsync": darwin,
        "rows": rows,
    }


def check_young_daly_and_mc() -> Dict[str, Any]:
    print("\n=== 3. Young-Daly Optimal Checkpoint Interval & Renewal MC Verification ===")
    scenarios = [
        {"name": "scratch_async", "label": "/scratch async (30 s)", "delta_min": 0.5, "mtbf_h": 24.0, "restart_min": 5.0},
        {"name": "scratch_sync", "label": "/scratch sync (1.5 s)", "delta_min": 1.5078 / 60.0, "mtbf_h": 24.0, "restart_min": 5.0},
        {"name": "fsx_sync", "label": "/fsx WekaFS sync (9.5 s)", "delta_min": 9.523 / 60.0, "mtbf_h": 24.0, "restart_min": 5.0},
        {"name": "admin_sync", "label": "/admin Lustre sync (35.5 s)", "delta_min": 35.48 / 60.0, "mtbf_h": 24.0, "restart_min": 5.0},
        {"name": "heavy_ckpt", "label": "Heavy stall (6 min)", "delta_min": 6.0, "mtbf_h": 24.0, "restart_min": 10.0},
    ]
    out_sc = []
    for sc in scenarios:
        res = ex.young_daly_metrics(sc["delta_min"] / 60.0, sc["mtbf_h"], sc["restart_min"] / 60.0)
        # Verify exact optimality: perturbing tau_exact by +/- 2% strictly lowers goodput.
        g_opt = res["exact_goodput"]
        g_lo = ex.young_daly_metrics(sc["delta_min"] / 60.0, sc["mtbf_h"], sc["restart_min"] / 60.0, res["tau_exact_h"] * 0.98)["exact_goodput"]
        g_hi = ex.young_daly_metrics(sc["delta_min"] / 60.0, sc["mtbf_h"], sc["restart_min"] / 60.0, res["tau_exact_h"] * 1.02)["exact_goodput"]
        assert g_opt > g_lo and g_opt > g_hi, f"Optimum failed for {sc['name']}"
        rel_diff = abs(res["tau_exact_h"] - res["tau_young_h"]) / res["tau_young_h"]
        print(
            f"  {sc['label']:<28s}: tau_young={res['tau_young_h']*60:5.2f}m, "
            f"tau_exact={res['tau_exact_h']*60:5.2f}m (rel {100*rel_diff:.2f}%), "
            f"goodput={100*g_opt:.3f}%, waste={100*res['exact_waste']:.3f}%"
        )
        out_sc.append({
            "name": sc["name"],
            "label": sc["label"],
            "deltaMin": sc["delta_min"],
            "mtbfH": sc["mtbf_h"],
            "restartMin": sc["restart_min"],
            "tauYoungH": round(res["tau_young_h"], 5),
            "tauExactH": round(res["tau_exact_h"], 5),
            "goodput": round(g_opt, 6),
        })

    # Cost of the book's 2 h and 4 h cadences. The MTBF is our assumption; the book prints none.
    for m_h in (24.0, 168.0):
        waste = [100.0 * ex.young_daly_metrics(1.5078 / 3600.0, m_h, 5.0 / 60.0, t)["exact_waste"] for t in (2.0, 4.0)]
        best = 100.0 * ex.young_daly_metrics(1.5078 / 3600.0, m_h, 5.0 / 60.0)["exact_waste"]
        print(f"  /scratch, M={m_h:.0f} h: waste at 2 h = {waste[0]:.2f}%, at 4 h = {waste[1]:.2f}%, at the optimum = {best:.2f}%")

    # Seeded Monte Carlo check on the non-trivial regime (delta=0.25h, M=6h, R=0.5h, tau=1.5h)
    # where Young first-order and exact renewal differ clearly.
    rng = np.random.default_rng(42)
    delta_h, mtbf_h, restart_h, tau_h = 0.25, 6.0, 0.5, 1.5
    n_cycles = 40000
    target = tau_h + delta_h
    cycle_times = np.zeros(n_cycles, dtype=np.float64)
    active = np.arange(n_cycles)
    while active.size > 0:
        x = rng.exponential(scale=mtbf_h, size=active.size)
        ok = x >= target
        cycle_times[active[ok]] += target
        cycle_times[active[~ok]] += x[~ok] + restart_h
        active = active[~ok]

    mc_mean = float(np.mean(cycle_times))
    mc_se = float(np.std(cycle_times, ddof=1) / math.sqrt(n_cycles))
    mc_goodput = tau_h / mc_mean
    ana = ex.young_daly_metrics(delta_h, mtbf_h, restart_h, tau_h)
    ana_mean = tau_h / ana["exact_goodput"]
    z_score = abs(mc_mean - ana_mean) / mc_se
    print(
        f"  MC renewal check (N={n_cycles}, delta=0.25h, M=6h, R=0.5h, tau=1.5h): "
        f"E[T]={mc_mean:.4f}+/-{mc_se:.4f}h vs exact={ana_mean:.4f}h (z={z_score:.2f}); "
        f"goodput MC={100*mc_goodput:.2f}% vs exact={100*ana['exact_goodput']:.2f}% "
        f"(1st-order={100*(1-ana['approx_waste']):.2f}%)"
    )
    assert z_score < 3.5, f"MC renewal mismatch z={z_score:.2f}"

    # Tiny-delta regression guard: ensure lower bisection bound does not clamp tau_exact.
    tiny = ex.young_daly_metrics(1e-12, 24.0, 0.0)
    assert_close(tiny["tau_exact_h"], tiny["tau_young_h"], 0.01, 0.0, "tiny-delta tau_exact")
    print(
        f"  Tiny-delta check (delta=1e-12 h, M=24 h): "
        f"tau_young={tiny['tau_young_h']:.4e} h, tau_exact={tiny['tau_exact_h']:.4e} h"
    )

    return {
        "scenarios": out_sc,
        "mcCheck": {
            "nCycles": n_cycles,
            "deltaH": delta_h,
            "mtbfH": mtbf_h,
            "restartH": restart_h,
            "tauH": tau_h,
            "mcMeanCycleH": round(mc_mean, 4),
            "mcSeH": round(mc_se, 4),
            "exactMeanCycleH": round(ana_mean, 4),
            "zScore": round(z_score, 3),
        },
    }


def check_sizing_and_amdahl() -> Dict[str, Any]:
    print("\n=== 4. GPU Cluster Sizing & Amdahl's Law (pp. 198-201) ===")
    smol_ach = ex.size_gpu_cluster(3.0, 11.0, 720.0, 0.30, 4.0, 8)
    smol_ds = ex.size_gpu_cluster(3.0, 11.0, 989.4, 0.30, 4.0, 8)
    smol_sm75 = ex.size_gpu_cluster(3.0, 11.0, 500.0, 0.30, 4.0, 8)
    assert_close(smol_ach["total_flops"], 1.98e23, 0.0, 1e16, "SmolLM3 total FLOPs")
    assert_close(smol_ach["eff_tflops"], 216.0, 0.0, 1e-9, "SmolLM3 eff TF/s")
    assert_close(smol_ach["flops_per_gpu"], 5.225472e20, 1e-6, 0.0, "SmolLM3 FLOPs/GPU")
    assert_close(smol_ach["raw_gpus"], 378.9130, 1e-4, 0.0, "SmolLM3 raw GPUs")
    assert int(smol_ach["rounded_gpus"]) == 384

    mfu_vs_datasheet = 216.0 / 989.4
    actual_weeks_if_ds = (smol_ach["total_flops"] / (smol_ds["rounded_gpus"] * 216e12)) / (7 * 24 * 3600)
    print(f"  SmolLM3 (720 TF x 30% = 216 TF/s, 4 wk): C={smol_ach['total_flops']:.2e}, "
          f"FLOPs/GPU={smol_ach['flops_per_gpu']:.4e}, raw={smol_ach['raw_gpus']:.2f} -> 384 GPUs (48 nodes)")
    print(f"  Datasheet MFU equivalent: 216 / 989.4 = {100*mfu_vs_datasheet:.2f}% (vs 30.0% of 720 TF ceiling)")
    print(f"  Datasheet trap (989.4 TF x 30%): raw={smol_ds['raw_gpus']:.2f} -> {int(smol_ds['rounded_gpus'])} GPUs "
          f"(short by {384 - int(smol_ds['rounded_gpus'])} GPUs; actual time={actual_weeks_if_ds:.2f} weeks)")
    print(f"  sm_75 kernel bug (500 TF x 30%): raw={smol_sm75['raw_gpus']:.2f} -> {int(smol_sm75['rounded_gpus'])} GPUs")

    # Also check Stage 1+2+3 = 11.1T note (8T + 2T + 1.1T).
    smol_11_1 = ex.size_gpu_cluster(3.0, 11.1, 720.0, 0.30, 4.0, 8)
    print(f"  At D=11.1T exact stage sum: raw={smol_11_1['raw_gpus']:.2f} GPUs (still rounds to {int(smol_11_1['rounded_gpus'])})")

    # Plan versus the measured run (13,500 to 14,000 tok/s/GPU, pp. 101 to 108).
    for tps in (13500.0, 14000.0):
        tf = tps * 6.0 * 3e9 / 1e12
        print(f"  Measured {tps:,.0f} tok/s/GPU = {tf:.0f} TF/s = {100 * tf / 989.4:.1f}% of 989.4 = {100 * tf / 720:.1f}% of 720; "
              f"11T on 384 GPUs = {11e12 / (384 * tps) / 86400:.1f} days")

    # p. 201 reads "communication takes 10% of each step" as Amdahl's s = 0.10. Measured on P GPUs it means 90% efficiency.
    s_p = 0.90 * 384
    karp_flatt = (1.0 / s_p - 1.0 / 384) / (1.0 - 1.0 / 384)
    print(f"  10% communication measured at P=384: speedup {s_p:.1f}x, serial fraction s={karp_flatt:.6f} (not 0.10)")
    assert_close(1.0 / (karp_flatt + (1.0 - karp_flatt) / 384), s_p, 1e-9, 0.0, "Karp-Flatt round trip")

    # Amdahl curves for p-200.png.
    p_grid = [1, 8, 16, 32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 500]
    p_arr = np.asarray(p_grid, dtype=np.float64)
    s_list = [0.00, 0.01, 0.02, 0.05, 0.10, 0.20]
    curves: Dict[str, Any] = {}
    for s in s_list:
        res = ex.amdahl_curve(s, p_arr)
        s384 = float(res["speedup"][p_grid.index(384)])
        e384 = float(res["efficiency"][p_grid.index(384)])
        ceil = None if s == 0 else round(1.0 / s, 2)
        curves[f"{s:.2f}"] = {
            "s": s,
            "ceiling": ceil,
            "speedup384": round(s384, 3),
            "eff384Pct": round(100.0 * e384, 2),
            "speedup": [round(float(v), 4) for v in res["speedup"]],
            "effPct": [round(100.0 * float(v), 3) for v in res["efficiency"]],
        }
        print(f"  Amdahl s={s:.2f}: cap={ceil if ceil else 'inf'}, S(384)={s384:.2f}x, E(384)={100*e384:.2f}%")

    return {
        "smolAchieved": {
            "paramsB": 3.0,
            "tokensT": 11.0,
            "peakTflops": 720.0,
            "mfuRel": 0.30,
            "effTflops": 216.0,
            "targetWeeks": 4.0,
            "totalFlops": smol_ach["total_flops"],
            "flopsPerGpu": smol_ach["flops_per_gpu"],
            "rawGpus": round(smol_ach["raw_gpus"], 2),
            "roundedGpus": int(smol_ach["rounded_gpus"]),
            "roundedNodes": int(smol_ach["rounded_nodes"]),
            "mfuVsDatasheetPct": round(100.0 * mfu_vs_datasheet, 2),
        },
        "smolDatasheetTrap": {
            "peakTflops": 989.4,
            "effTflops": round(989.4 * 0.30, 2),
            "rawGpus": round(smol_ds["raw_gpus"], 2),
            "roundedGpus": int(smol_ds["rounded_gpus"]),
            "actualWeeksIfUsed": round(actual_weeks_if_ds, 2),
        },
        "smolSm75Bug": {
            "peakTflops": 500.0,
            "rawGpus": round(smol_sm75["raw_gpus"], 2),
            "roundedGpus": int(smol_sm75["rounded_gpus"]),
        },
        "amdahlP": p_grid,
        "amdahlCurves": curves,
    }


def check_memory_and_parallelism() -> Dict[str, Any]:
    print("\n=== 5. predict_memory (p. 202) & 3D Parallelism Solver (pp. 201-204) ===")
    m = PREDICT_MEM_MIB
    n_inferred = m["bf16_model"] * (1024 ** 2) / 2.0
    assert m["fp32_params"] == 2 * m["bf16_model"]
    assert m["fp32_grads"] == 2 * m["bf16_model"]
    assert m["optimizer_states"] == 4 * m["bf16_model"]
    static_sum = m["bf16_model"] + m["fp32_params"] + m["fp32_grads"] + m["optimizer_states"]
    assert static_sum == 52785

    expected_timeline = [
        m["bf16_model"],
        m["bf16_model"] + m["fp32_params"] + m["fp32_grads"],
        m["bf16_model"] + m["fp32_params"] + m["fp32_grads"] + m["activations"],
        static_sum,
        static_sum + m["activations"],
        static_sum,
    ]
    for row, exp_val in zip(PREDICT_TIMELINE_MIB, expected_timeline):
        assert row["printed"] == exp_val, f"{row['phase']}: {row['printed']} != {exp_val}"
    peak_no_oh = static_sum + m["activations"]
    peak_with_oh = peak_no_oh + m["overhead"]
    h100_mib = 80 * 1024
    print(f"  Inferred N from 5,865 MiB BF16: {n_inferred:,.0f} params ({n_inferred/1e9:.4f} B)")
    print(f"  Static sum: {static_sum:,} MiB (= 18 B/param x {n_inferred/1e9:.4f} B)")
    print(f"  Peak w/o overhead: {peak_no_oh:,} MiB ({peak_no_oh/1024:.2f} GiB); headroom vs 80 GiB = {h100_mib - peak_no_oh:,} MiB")
    print(f"  Peak with 104 MiB overhead: {peak_with_oh:,} MiB ({peak_with_oh/1024:.2f} GiB); headroom = {h100_mib - peak_with_oh:,} MiB")

    # Verify SmolLM3 chosen config (DP=192, TP=2, PP=1, ZeRO-0, MBS=3, GRAD_ACC=1, SEQLEN=4096).
    smol_cfg = ex.parallelism_memory_and_gbs(
        params_b=n_inferred / 1e9,
        total_gpus=384,
        tp=2,
        pp=1,
        zero_stage=0,
        mbs=3,
        grad_acc=1,
        seqlen=4096,
    )
    assert int(smol_cfg["dp"]) == 192
    assert int(smol_cfg["gbs_tokens"]) == 2_359_296
    assert_close(smol_cfg["tokens_per_gpu"], 6144.0, 0.0, 1e-9, "tok/GPU")
    print(
        f"  SmolLM3 config (DP=192, TP=2, PP=1, ZeRO-0, MBS=3, GA=1, S=4096): "
        f"GBS={int(smol_cfg['gbs_tokens']):,} tok ({smol_cfg['gbs_tokens']/1e6:.3f}M), "
        f"tok/GPU={int(smol_cfg['tokens_per_gpu']):,} (book p.201 says ~8K)"
    )

    # Check factorizations for 384 = 2^7 * 3 with TP in {1,2,3,4,6,8} and PP <= 48.
    all_facts = ex.enumerate_factorizations(384, [1, 2, 3, 4, 6, 8])
    pp48_facts = [f for f in all_facts if f["pp"] <= 48]
    print(f"  Valid (TP, PP, DP) for 384 GPUs with TP in [1,2,3,4,6,8]: {len(all_facts)} total, {len(pp48_facts)} with PP<=48")

    # Verify ValueError guards.
    guard_tests = [
        lambda: ex.parallelism_memory_and_gbs(3.0, 384, 5, 1, 0, 1, 1, 4096),
        lambda: ex.parallelism_memory_and_gbs(3.0, 384, 2, 1, 4, 1, 1, 4096),
        lambda: ex.size_gpu_cluster(3.0, 11.0, 720.0, 1.5, 4.0),
        lambda: ex.young_daly_metrics(-0.1, 24.0),
        lambda: ex.checkpoint_storage_plan(50.0, 0.0, 2.0, 24.0),
    ]
    for idx, fn in enumerate(guard_tests):
        try:
            fn()
            raise AssertionError(f"Guard test {idx} failed to raise ValueError")
        except ValueError:
            pass
    print(f"  All {len(guard_tests)} ValueError guards passed.")

    return {
        "paramsInferredB": round(n_inferred / 1e9, 6),
        "componentsMib": PREDICT_MEM_MIB,
        "timelineMib": [
            {"phase": row["phase"], "value": row["printed"]} for row in PREDICT_TIMELINE_MIB
        ],
        "staticMib": static_sum,
        "peakNoOverheadMib": peak_no_oh,
        "peakWithOverheadMib": peak_with_oh,
        "h100VramMib": h100_mib,
        "headroomNoOhMib": h100_mib - peak_no_oh,
        "headroomWithOhMib": h100_mib - peak_with_oh,
        "chosenConfig": {
            "dp": 192,
            "tp": 2,
            "pp": 1,
            "zero": 0,
            "mbs": 3,
            "gradAcc": 1,
            "seqlen": 4096,
            "gbsTokens": 2359296,
            "tokensPerGpu": 6144,
            "staticGib": round(smol_cfg["static_gib"], 3),
        },
        "factorCountTotal": len(all_facts),
        "factorCountPp48": len(pp48_facts),
    }


def check_self_checks() -> None:
    """Verify worked answers for #ex1, #ex2, and #ex3 (NEVER written to ch10-data.js)."""
    print("\n=== 6. Companion Self-Checks Verification (stdout/log ONLY) ===")

    # ex1: 7B dense, 4T tokens, 3 weeks, H100 (720 TF achieved vs 989.4 TF datasheet) at 30%
    e1_ach = ex.size_gpu_cluster(7.0, 4.0, 720.0, 0.30, 3.0, 8)
    e1_ds = ex.size_gpu_cluster(7.0, 4.0, 989.4, 0.30, 3.0, 8)
    t_actual_wk = (e1_ach["total_flops"] / (e1_ds["rounded_gpus"] * 216e12)) / (7 * 24 * 3600)
    mfu_ds = 216.0 / 989.4
    print(
        f"  [ex1] C={e1_ach['total_flops']:.2e} FLOPs; 3wk={e1_ach['target_seconds']:,.0f}s; "
        f"FLOPs/GPU={e1_ach['flops_per_gpu']:.4e}; "
        f"achieved(720x0.30)={e1_ach['raw_gpus']:.2f} -> {int(e1_ach['rounded_gpus'])} GPUs ({int(e1_ach['rounded_nodes'])} nodes); "
        f"datasheet(989.4x0.30)={e1_ds['raw_gpus']:.2f} -> {int(e1_ds['rounded_gpus'])} GPUs ({int(e1_ds['rounded_nodes'])} nodes); "
        f"actual_time_on_{int(e1_ds['rounded_gpus'])}={t_actual_wk:.2f} wk (+{100*(t_actual_wk/3-1):.1f}%); "
        f"datasheet_MFU={100*mfu_ds:.2f}%"
    )

    # ex2: 64-node (512-GPU), M=12 h, R=10 min, delta=6 min vs delta=0.5 min, 30-day run
    e2_net = ex.young_daly_metrics(6.0 / 60.0, 12.0, 10.0 / 60.0)
    e2_loc = ex.young_daly_metrics(0.5 / 60.0, 12.0, 10.0 / 60.0)
    e2_4h_net = ex.young_daly_metrics(6.0 / 60.0, 12.0, 10.0 / 60.0, tau_hours=4.0)
    extra_hours_30d = 30.0 * 24.0 * (e2_4h_net["exact_waste"] - e2_net["exact_waste"])
    surv_8 = 0.99 ** 8
    print(
        f"  [ex2] delta=6m, M=12h, R=10m: tau_young={e2_net['tau_young_h']:.3f}h ({e2_net['tau_young_h']*60:.1f}m), "
        f"tau_exact={e2_net['tau_exact_h']:.3f}h ({e2_net['tau_exact_h']*60:.1f}m), "
        f"waste_exact={100*e2_net['exact_waste']:.2f}% (1st-ord={100*e2_net['approx_waste']:.2f}%), "
        f"goodput={100*e2_net['exact_goodput']:.2f}%"
    )
    print(
        f"  [ex2] delta=0.5m, M=12h, R=10m: tau_young={e2_loc['tau_young_h']:.3f}h ({e2_loc['tau_young_h']*60:.1f}m), "
        f"tau_exact={e2_loc['tau_exact_h']:.3f}h ({e2_loc['tau_exact_h']*60:.1f}m), "
        f"waste_exact={100*e2_loc['exact_waste']:.2f}%, goodput={100*e2_loc['exact_goodput']:.2f}%"
    )
    print(
        f"  [ex2] Fixed 4h w/ delta=6m: waste_exact={100*e2_4h_net['exact_waste']:.2f}% "
        f"(1st-ord={100*e2_4h_net['approx_waste']:.2f}%), goodput={100*e2_4h_net['exact_goodput']:.2f}%, "
        f"extra lost over 30d={extra_hours_30d:.1f} h; RAID-0 p=0.99 x 8 drives: surv={100*surv_8:.2f}% (fail={100*(1-surv_8):.2f}%)"
    )

    # ex3: 14B dense, 384 GPUs, SEQLEN=8192, target GBS in [3.5M, 4.5M], 80 GiB H100 (4 GiB headroom -> max 76 GiB),
    # unsharded act at MBS=1, SEQLEN=8192 is 36 GiB, scaling as MBS / TP (overhead = 0 specified in prompt for cleanliness).
    for label, tp, zero in [("Layout A (TP=2, DP=192, ZeRO-0)", 2, 0), ("Layout B (TP=4, DP=96, ZeRO-1)", 4, 1)]:
        base = ex.parallelism_memory_and_gbs(
            params_b=14.0, total_gpus=384, tp=tp, pp=1, zero_stage=zero,
            mbs=1, grad_acc=1, seqlen=8192,
            act_base_gib=36.0, act_ref_mbs=1, act_ref_seqlen=8192,
            vram_gib=80.0, overhead_gib=0.0,
        )
        max_mbs = int(math.floor((76.0 - base["static_gib"]) / base["act_gib"]))
        best_ga = None
        if max_mbs >= 1:
            mbs_use = max_mbs
            raw_ga = 4_000_000.0 / (base["dp"] * mbs_use * 8192)
            ga_use = max(1, round(raw_ga))
            sol = ex.parallelism_memory_and_gbs(
                params_b=14.0, total_gpus=384, tp=tp, pp=1, zero_stage=zero,
                mbs=mbs_use, grad_acc=ga_use, seqlen=8192,
                act_base_gib=36.0, act_ref_mbs=1, act_ref_seqlen=8192,
                vram_gib=80.0, overhead_gib=0.0,
            )
            best_ga = (mbs_use, ga_use, sol["peak_gib"], int(sol["gbs_tokens"]), int(sol["tokens_per_gpu"]))
            # Also find max MBS whose (MBS, GA) lands inside [3.5M, 4.5M] tokens.
            in_band = []
            for m_try in range(1, max_mbs + 1):
                for ga_try in range(1, 17):
                    g = int(base["dp"]) * m_try * ga_try * 8192
                    if 3_500_000 <= g <= 4_500_000:
                        s_try = ex.parallelism_memory_and_gbs(
                            params_b=14.0, total_gpus=384, tp=tp, pp=1, zero_stage=zero,
                            mbs=m_try, grad_acc=ga_try, seqlen=8192,
                            act_base_gib=36.0, act_ref_mbs=1, act_ref_seqlen=8192,
                            vram_gib=80.0, overhead_gib=0.0,
                        )
                        in_band.append((m_try, ga_try, round(s_try["peak_gib"], 2), round(s_try["headroom_gib"], 2), g, int(s_try["tokens_per_gpu"])))
            print(f"        in-band [3.5M,4.5M] highest MBS: {in_band[-1] if in_band else None} (all: {in_band})")
        print(
            f"  [ex3] {label}: static={base['static_gib']:.2f} GiB "
            f"(bf16={base['bf16_gib']:.2f}, master={base['master_gib']:.2f}, grad={base['grad_gib']:.2f}, adam={base['adam_gib']:.2f}), "
            f"act@MBS1={base['act_gib']:.2f} GiB, max_MBS(<=76 GiB)={max_mbs}, sol={best_ga}"
        )


def write_data_js(payload: Dict[str, Any]) -> None:
    keep_saved(payload, __file__, "localApfs/rows")
    content = (
        "/* Generated by books/smol-training-playbook/checks/ch10_checks.py. Do not edit by hand. */\n"
        f"window.CH10 = {json.dumps(payload, indent=2)};\n"
    )
    DATA_JS_PATH.write_text(content, encoding="utf-8")
    print(f"\nWrote {DATA_JS_PATH.relative_to(BOOK_DIR.parent.parent)} ({len(content):,} bytes).")


def main() -> None:
    storage = check_storage_benchmarks()
    local_io = benchmark_local_apfs()
    yd = check_young_daly_and_mc()
    sizing = check_sizing_and_amdahl()
    mem = check_memory_and_parallelism()
    check_self_checks()

    payload = {
        "generatedDate": "2026-12-22",
        "storage": storage,
        "localApfs": local_io,
        "youngDaly": yd,
        "sizing": sizing,
        "memory": mem,
        "dcgmLevels": [
            {"level": "r1 (Short)", "duration": "Seconds", "checks": 3},
            {"level": "r2 (Medium)", "duration": "< 2 mins", "checks": 5},
            {"level": "r3 (Long)", "duration": "< 30 mins", "checks": 7},
            {"level": "r4 (Extra Long)", "duration": "1-2 hours", "checks": 7},
        ],
        "stackBandwidthGbs": [
            {"label": "HBM3 (GPU)", "gbs": 3000.0, "tier": "intra-gpu"},
            {"label": "NVLink 4.0 (meas.)", "gbs": 786.0, "tier": "intra-node"},
            {"label": "EFA (inter-node)", "gbs": 42.0, "tier": "inter-node"},
            {"label": "/scratch RAID 0", "gbs": round(26.59 * GIB_TO_GB, 2), "tier": "storage"},
            {"label": "PCIe Gen4 x8", "gbs": 14.2, "tier": "host-gpu"},
            {"label": "/fsx WekaFS", "gbs": round(4.21 * GIB_TO_GB, 2), "tier": "storage"},
            {"label": "/admin FSx Lustre", "gbs": round(1.13 * GIB_TO_GB, 2), "tier": "storage"},
            {"label": "/root EBS", "gbs": round(1.09 * GIB_TO_GB, 2), "tier": "storage"},
        ],
    }
    write_data_js(payload)
    print("ALL CH10 CHECKS PASSED.")


if __name__ == "__main__":
    main()
