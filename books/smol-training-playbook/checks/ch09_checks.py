"""Verification script for Allal et al., The Smol Training Playbook, Ch 9 (pp. 158-186).

GPU Architecture, Roofline and Interconnects.
Runs locally on Apple M3 Max arm64 CPU via .venv/bin/python.
Writes books/smol-training-playbook/assets/ch09-data.js (window.CH09) and prints
a reproducible verification log for books/smol-training-playbook/data/ch09-checks-2026-12-21.txt.
"""
from __future__ import annotations

import json
import math
import pathlib
import platform
import sys
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "tools"))
from saved_run import keep_saved  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from ch09_examples import (  # noqa: E402
    benchmark_dispatch_vs_batched,
    flash_attention_hbm_bytes,
    gemm_roofline,
    nccl_allreduce_model,
    ring_allreduce_sim,
    standard_attention_hbm_bytes,
    tiled_online_softmax_attention,
)


def main() -> None:
    print(f"=== ch09_checks.py | Python {platform.python_version()} | {platform.machine()} | "
          f"numpy {np.__version__} | torch {torch.__version__} (CPU) ===")
    print("Note: Multi-node H100 / NVLink / EFA / nvbandwidth / NCCL runs are skipped (no box cluster);")
    print("      published cluster measurements from Allal et al. (2025) pp. 158-186 are verified arithmetically.")

    # ------------------------------------------------------------------ 1. GPU specs & Roofline
    # Theoretical peaks: p. 160 table + NVIDIA H100/H200/B200 official datasheets (verified).
    gpu_specs = [
        {
            "id": "A100",
            "name": "A100 SXM4 (80 GB)",
            "hbm_tbps": 2.039,
            "hbm_gb": 80,
            "bf16_dense": 312.0,
            "bf16_ach": 240.0,
            "fp8_dense": None,
            "fp8_sparse": None,
            "tf32_dense": 156.0,
            "fp32_cuda": 19.5,
            "fp64_cuda": 9.7,
            "nvlink_bidir_gbs": 600.0,
            "source_note": "BF16/FP32/FP64 p. 160; HBM/NVLink NVIDIA A100 datasheet",
        },
        {
            "id": "H100",
            "name": "H100 SXM5 (80 GB)",
            "hbm_tbps": 3.35,
            "hbm_gb": 80,
            "bf16_dense": 989.0,
            "bf16_book": 990.0,
            "bf16_ach": 720.0,
            "fp8_dense": 1979.0,
            "fp8_sparse": 3958.0,
            "fp8_book": 3960.0,
            "fp8_ach_scaled_mm": 1334.0,
            "tf32_dense": 494.5,
            "fp32_cuda": 67.0,
            "fp64_cuda": 34.0,
            "fp64_tc": 67.0,
            "nvlink_bidir_gbs": 900.0,
            "source_note": "Book p. 160 + NVIDIA H100 SXM datasheet (FP8 dense 1,979 / sparse 3,958)",
        },
        {
            "id": "H200",
            "name": "H200 SXM (141 GB)",
            "hbm_tbps": 4.80,
            "hbm_gb": 141,
            "bf16_dense": 989.0,
            "bf16_ach": 720.0,
            "fp8_dense": 1979.0,
            "fp8_sparse": 3958.0,
            "tf32_dense": 494.5,
            "fp32_cuda": 67.0,
            "fp64_cuda": 34.0,
            "nvlink_bidir_gbs": 900.0,
            "source_note": "Compute p. 160 / H100; HBM3e 4.8 TB/s NVIDIA H200 datasheet",
        },
        {
            "id": "B200",
            "name": "B200 (192 GB)",
            "hbm_tbps": 8.00,
            "hbm_gb": 192,
            "bf16_dense": 2250.0,
            "bf16_ach": 1680.0,
            "fp8_dense": 4500.0,
            "fp8_sparse": 9000.0,
            "fp8_book": 5000.0,
            "tf32_dense": 1125.0,
            "fp32_cuda": 80.0,
            "fp64_cuda": 40.0,
            "nvlink_bidir_gbs": 1800.0,
            "source_note": "BF16 2,250 p. 160; FP8 dense 4,500 / HBM3e 8 TB/s / NVLink 5 1,800 GB/s NVIDIA datasheet",
        },
    ]

    h100_ridge_bf16_theo = 989.0 / 3.35
    h100_ridge_bf16_book = 990.0 / 3.35
    h100_ridge_bf16_ach = 720.0 / 3.35
    h100_meas_hbm = (1519.07 + 1518.93 + 1519.07 + 1519.60 + 1519.13 + 1518.86 + 1519.13 + 1519.33) / 8.0
    h100_meas_hbm_bidir_tbps = (2.0 * h100_meas_hbm) / 1000.0
    h100_ridge_bf16_meas = 720.0 / h100_meas_hbm_bidir_tbps
    h100_ridge_fp8_dense = 1979.0 / 3.35
    h100_ridge_fp8_sparse = 3958.0 / 3.35

    print("\n[1] H100 SXM5 Roofline Ridge Points")
    print(f"    BF16 theo (989 TF / 3.35 TB/s):    {h100_ridge_bf16_theo:.2f} FLOP/B")
    print(f"    BF16 book (990 TF / 3.35 TB/s):    {h100_ridge_bf16_book:.2f} FLOP/B")
    print(f"    BF16 ach  (720 TF / 3.35 TB/s):    {h100_ridge_bf16_ach:.2f} FLOP/B")
    print(f"    BF16 ach / meas HBM ({h100_meas_hbm_bidir_tbps:.3f} TB/s): {h100_ridge_bf16_meas:.2f} FLOP/B")
    print(f"    FP8 dense (1979 TF / 3.35 TB/s):   {h100_ridge_fp8_dense:.2f} FLOP/B")
    print(f"    FP8 sparse (3958 TF / 3.35 TB/s):  {h100_ridge_fp8_sparse:.2f} FLOP/B")
    assert abs(h100_meas_hbm - 1519.14) < 0.01
    assert abs(h100_meas_hbm_bidir_tbps - 3.03828) < 0.001
    hbm_pct = (h100_meas_hbm_bidir_tbps / 3.35) * 100.0
    print(f"    Measured local HBM3 mean read = {h100_meas_hbm:.2f} GB/s; bidir = {h100_meas_hbm_bidir_tbps:.3f} TB/s ({hbm_pct:.1f}% of 3.35 TB/s)")

    # ------------------------------------------------------------------ 2. Llama 70B GEMM table (p. 160)
    llama_gemms_raw = [
        ((16384, 8192, 1280), 51.5, 364.5, 686.5, 714.5, 837.6),
        ((16384, 1024, 8192), 56.1, 396.1, 720.0, 757.7, 547.3),
        ((16384, 8192, 7168), 49.5, 356.5, 727.1, 752.9, 1120.8),
        ((16384, 3584, 8192), 51.0, 373.3, 732.2, 733.0, 952.9),
        ((8192, 8192, 8192), 51.4, 372.7, 724.9, 729.4, 1029.1),
    ]
    llama_gemms = []
    print("\n[2] SemiAnalysis Llama 70B GEMMs on H100 (p. 160)")
    for (m, n, k), fp64, tf32, fp16, bf16, fp8_te in llama_gemms_raw:
        rb = gemm_roofline(m, n, k, 2, 989.0, 3.35)
        rf = gemm_roofline(m, n, k, 1, 1979.0, 3.35)
        llama_gemms.append({
            "shape": [m, n, k],
            "label": f"({m}, {n}, {k})",
            "fp64": fp64,
            "tf32": tf32,
            "fp16": fp16,
            "bf16": bf16,
            "fp8_te": fp8_te,
            "bf16_ai": round(rb["ai"], 1),
            "fp8_ai": round(rf["ai"], 1),
            "bf16_pct_dense": round(bf16 / 989.0 * 100.0, 1),
            "tf32_pct_dense": round(tf32 / 494.5 * 100.0, 1),
            "fp64_pct_tc": round(fp64 / 67.0 * 100.0, 1),
        })
        print(f"    {m:5d}x{n:4d}x{k:4d} | BF16={bf16:5.1f} TF ({bf16/989*100:4.1f}%), AI={rb['ai']:6.1f} | "
              f"FP8 TE={fp8_te:6.1f} TF, AI={rf['ai']:6.1f} ({rf['ai']/h100_ridge_fp8_dense:4.1f}x dense ridge)")

    scaled_mm_lo, scaled_mm_hi = 1210.0, 1457.0
    print(f"    torch._scaled_mm FP8 (p. 161): {scaled_mm_lo:.0f}-{scaled_mm_hi:.0f} TF = "
          f"{scaled_mm_lo/1979*100:.1f}-{scaled_mm_hi/1979*100:.1f}% of dense 1,979 TF "
          f"(vs {scaled_mm_lo/3960*100:.1f}-{scaled_mm_hi/3960*100:.1f}% of sparse 3,960 TF)")
    sq_fp8_ai = gemm_roofline(8192, 8192, 8192, 1, 1979.0, 3.35)["ai"]
    print(f"    (8192,8192,8192) FP8 AI = {sq_fp8_ai:.1f} FLOP/B = {sq_fp8_ai/h100_ridge_fp8_dense:.2f}x dense FP8 ridge")

    # MFU ratios (p. 161)
    print("\n[3] MFU vs Kernel Ceiling (p. 161)")
    for name, lo, hi in [("Llama 3 405B", 38.0, 41.0), ("DeepSeek-v3 MoE", 20.0, 30.0), ("SmolLM3", 30.0, 30.0)]:
        print(f"    {name:16s}: {lo:4.1f}-{hi:4.1f}% MFU = {lo/77*100:4.1f}-{hi/77*100:4.1f}% of 77% BF16 GEMM ceiling")

    # L1/SMEM aggregate check (p. 164)
    l1_agg_tbps = 132 * 128 * 1.83e9 / 1e12
    print(f"\n[4] H100 On-Chip L1/SMEM check (p. 164): 132 SMs * 128 B/cyc * 1.83 GHz = {l1_agg_tbps:.2f} TB/s aggregate (book says '~31 TB/s per SM')")
    assert 30.0 < l1_agg_tbps < 32.0

    # ------------------------------------------------------------------ 3. Flash Attention vs Standard HBM traffic
    seq_grid = [512, 1024, 2048, 4096, 8192, 16384, 32768]
    bh_ref, d_ref, eb_ref = 32, 128, 2
    attn_curves = []
    print(f"\n[5] Attention HBM Traffic & Capacity (BH={bh_ref}, d={d_ref}, BF16)")
    for s in seq_grid:
        flops = 4.0 * bh_ref * s * s * d_ref
        bs = standard_attention_hbm_bytes(bh_ref, s, d_ref, eb_ref)
        bs_fp32_sp = eb_ref * bh_ref * (4 * s * d_ref) + 4 * bh_ref * (4 * s * s)
        bf64 = flash_attention_hbm_bytes(bh_ref, s, d_ref, 64, eb_ref)
        bf128 = flash_attention_hbm_bytes(bh_ref, s, d_ref, 128, eb_ref)
        bf256 = flash_attention_hbm_bytes(bh_ref, s, d_ref, 256, eb_ref)
        b_ideal = eb_ref * bh_ref * (4 * s * d_ref) + bh_ref * s * 4
        # Peak HBM capacity footprint (distinct from total HBM byte traffic!)
        cap_std_fp32_gb = (eb_ref * bh_ref * 4 * s * d_ref + 4 * bh_ref * s * s) / 1e9
        cap_flash_gb = (eb_ref * bh_ref * 4 * s * d_ref + 4 * bh_ref * s) / 1e9
        attn_curves.append({
            "s": s,
            "std_gb": round(bs / 1e9, 4),
            "std_fp32_sp_gb": round(bs_fp32_sp / 1e9, 4),
            "flash64_gb": round(bf64 / 1e9, 4),
            "flash128_gb": round(bf128 / 1e9, 4),
            "flash256_gb": round(bf256 / 1e9, 4),
            "ideal_os_gb": round(b_ideal / 1e9, 4),
            "cap_std_fp32_gb": round(cap_std_fp32_gb, 4),
            "cap_flash_gb": round(cap_flash_gb, 4),
            "std_ai": round(flops / bs, 2),
            "flash128_ai": round(flops / bf128, 2),
            "flash256_ai": round(flops / bf256, 2),
            "ideal_ai": round(flops / b_ideal, 2),
            "ratio_128": round(bs / bf128, 3),
            "ratio_fp32_128": round(bs_fp32_sp / bf128, 3),
            "ratio_ideal": round(bs / b_ideal, 2),
        })
        print(f"    S={s:5d} | std={bs/1e9:7.3f}G (FP32 S/P={bs_fp32_sp/1e9:7.3f}G) | "
              f"FA64={bf64/1e9:6.3f}G FA128={bf128/1e9:6.3f}G FA256={bf256/1e9:6.3f}G | "
              f"ideal={b_ideal/1e9:5.3f}G | cap={cap_std_fp32_gb:6.2f}G vs {cap_flash_gb:5.3f}G")

    # Local PyTorch float64 online softmax equivalence across 3 non-dividing tile pairs
    torch.manual_seed(123)
    eps64 = torch.finfo(torch.float64).eps
    softmax_tests = []
    for sl, dd, br, bc in [(128, 32, 32, 32), (192, 32, 29, 37), (257, 64, 48, 33)]:
        q = torch.randn(sl, dd, dtype=torch.float64)
        k = torch.randn(sl, dd, dtype=torch.float64)
        v = torch.randn(sl, dd, dtype=torch.float64)
        ref = torch.softmax((q @ k.T) / math.sqrt(dd), dim=-1) @ v
        got = tiled_online_softmax_attention(q, k, v, block_r=br, block_c=bc)
        rel = float((got - ref).norm() / ref.norm())
        tol = 200.0 * eps64 * math.sqrt(sl * dd)
        assert rel < tol, f"Tile test failed: {rel} >= {tol}"
        softmax_tests.append({"s": sl, "d": dd, "br": br, "bc": bc, "rel_err": rel, "tol": tol})
        print(f"    PyTorch online softmax ({sl},{dd}) tiles=({br},{bc}): rel_err={rel:.2e} < tol={tol:.2e} PASS")

    # ------------------------------------------------------------------ 4. PCIe table & MoE sync & local CPU dispatch
    pcie_rows = [
        ("1.0", 2.5, 8.0 / 10.0),
        ("2.0", 5.0, 8.0 / 10.0),
        ("3.0", 8.0, 128.0 / 130.0),
        ("4.0", 16.0, 128.0 / 130.0),
        ("5.0", 32.0, 128.0 / 130.0),
        ("6.0", 64.0, 242.0 / 256.0),
        ("7.0", 128.0, 242.0 / 256.0),
    ]
    pcie_data = []
    print("\n[6] PCIe Bandwidth Exact Check (p. 170)")
    for gen, gts, eff in pcie_rows:
        x1 = gts * eff / 8.0
        x8 = x1 * 8.0
        x16 = x1 * 16.0
        pcie_data.append({
            "gen": gen, "gts": gts,
            "x1": round(x1, 3), "x8": round(x8, 3), "x16": round(x16, 3),
        })
        print(f"    PCIe {gen}: {gts:5.1f} GT/s | x1={x1:6.3f} GB/s | x8={x8:7.3f} GB/s | x16={x16:7.3f} GB/s")
    h2d_pct = 14.2 / pcie_data[3]["x8"] * 100.0
    print(f"    p5 CPU->GPU measured 14.2 GB/s / {pcie_data[3]['x8']:.3f} GB/s (Gen4 x8) = {h2d_pct:.1f}%")

    # DeepSeek MoE MakoGenerate (pp. 172-173)
    kern_cut = (1043 - 533) / 1043 * 100.0
    sync_cut = (67 - 3) / 67 * 100.0
    print(f"    MoE kernels 1043->533 ({kern_cut:.1f}% cut); syncs 67->3 ({sync_cut:.1f}% count cut; book states 97% sync overhead cut, 44% latency cut)")

    # Local CPU dispatch-vs-batched micro-benchmark
    print("\n[7] Local CPU Dispatch vs Batched Matmul (Apple M3 Max arm64, 30 repeats)")
    dispatch_bench = []
    for n_ops, dim in [(64, 32), (128, 32), (256, 32), (128, 64)]:
        r = benchmark_dispatch_vs_batched(n_ops=n_ops, dim=dim, repeats=30, warmup=6)
        assert r["max_abs_diff"] < 1e-4
        dispatch_bench.append({
            "n_ops": n_ops,
            "dim": dim,
            "eager_med_ms": round(r["eager_med_ms"], 4),
            "eager_q25_ms": round(r["eager_q25_ms"], 4),
            "eager_q75_ms": round(r["eager_q75_ms"], 4),
            "batch_med_ms": round(r["batch_med_ms"], 4),
            "batch_q25_ms": round(r["batch_q25_ms"], 4),
            "batch_q75_ms": round(r["batch_q75_ms"], 4),
            "speedup": round(r["speedup"], 2),
        })
        print(f"    {n_ops:3d} x ({dim}x{dim}): eager={r['eager_med_ms']:.3f} ms [IQR {r['eager_q25_ms']:.3f}-{r['eager_q75_ms']:.3f}] | "
              f"bmm={r['batch_med_ms']:.3f} ms [IQR {r['batch_q25_ms']:.3f}-{r['batch_q75_ms']:.3f}] | {r['speedup']:.2f}x")

    # ------------------------------------------------------------------ 5. Intra-node & Inter-node interconnects
    print("\n[8] Intra-Node NVLink vs EFA vs CPU (pp. 177-179)")
    nv_sr, efa_sr, cpu_sr = 364.93, 38.16, 3.24
    print(f"    SendRecv: NVLink/EFA = {nv_sr/efa_sr:.2f}x (book says '9x, or 18x bidirectional'); NVLink/CPU = {nv_sr/cpu_sr:.1f}x")
    nv_sum = 44013.06
    nv_mean = nv_sum / 56.0
    print(f"    nvbandwidth bidir 8x8 off-diag sum = {nv_sum:.2f} -> mean = {nv_mean:.2f} GB/s ({nv_mean/900*100:.2f}% of 900 GB/s; book says 85%)")
    print(f"    All-Reduce 480 GB/s vs NVLink 4.0 uni 450 GB/s ({480/450*100:.1f}%); All-to-All 340-344 GB/s ({340/450*100:.1f}-{344/450*100:.1f}%)")

    # Verify Ring All-Reduce simulation for N=4 and N=8
    print("\n[9] Ring All-Reduce Simulation Verification")
    rng = np.random.default_rng(2025)
    for ng in [4, 8]:
        arrs = [rng.standard_normal(512).astype(np.float64) for _ in range(ng)]
        ref = sum(arrs)
        out, sent = ring_allreduce_sim(arrs)
        expected_sent = 2 * (ng - 1) * (arrs[0].nbytes // ng)
        assert sent == expected_sent
        err = max(float(np.linalg.norm(o - ref) / np.linalg.norm(ref)) for o in out)
        tol = 200.0 * np.finfo(np.float64).eps * math.sqrt(ng)
        assert err < tol
        print(f"    N={ng}: bytes/rank={sent} (factor 2(N-1)/N = {2*(ng-1)/ng:.4f}), max_rel_err={err:.2e} < tol={tol:.2e} PASS")

    # AWS p5 multi-node summary data (pp. 182-184)
    p5_scaling = {
        "allreduce_bw_gbs": [
            {"nodes": 1, "bw": 480.0},
            {"nodes": 2, "bw": 479.0},
            {"nodes": 4, "bw": 340.0, "note": "book states 320-350 GB/s for 3-16 nodes"},
            {"nodes": 8, "bw": 335.0, "note": "midpoint of 320-350 GB/s range"},
            {"nodes": 16, "bw": 330.0, "note": "within 320-350 GB/s range"},
        ],
        "alltoall_bw_gbs": [
            {"nodes": 1, "bw": 344.0},
            {"nodes": 2, "bw": 81.0},
            {"nodes": 16, "bw": 51.5, "note": "midpoint of 45-58 GB/s range"},
        ],
        "sendrecv_bw_gbs": [
            {"nodes": 2, "bw": 42.5},
            {"nodes": 4, "bw": 42.5},
            {"nodes": 5, "bw": 21.0},
            {"nodes": 16, "bw": 21.0},
        ],
        "latency_us": {
            "allreduce_1n": 12.9, "allreduce_2n": 55.5, "allreduce_16n": 235.0,
            "alltoall_1n": 7.6, "alltoall_2n": 60.0, "alltoall_16n": 621.0,
            "sendrecv_lo": 40.0, "sendrecv_hi": 53.0,
        },
    }

    # One-way NIC ceilings behind the p. 182 to 183 scaling (50 GB/s per GPU, 8 GPUs and 400 GB/s per node).
    print("\n    NIC ceilings: All-to-All bus-BW <= 50 / (share of traffic that leaves the node); Ring All-Reduce bus-BW <= 8 rails x 50 = 400 GB/s")
    a2a_cap = {}
    for nn in (2, 3, 4, 8, 16):
        a2a_cap[nn] = 50.0 * (8 * nn - 1) / (8 * (nn - 1))
        print(f"      {nn:2d} nodes: {8 * (nn - 1)}/{8 * nn - 1} leaves -> All-to-All cap {a2a_cap[nn]:.1f} GB/s")
    assert 81.0 < a2a_cap[2] and 45.0 < a2a_cap[16] and 58.0 < a2a_cap[3]
    print(f"      measured 81 GB/s at 2 nodes = {81 / a2a_cap[2]:.0%} of cap; All-Reduce 320 to 350 = {320 / 400:.0%} to {350 / 400:.0%} of 400")
    # NVLS: bus-BW multiplies algo-BW by the ring factor 1.75, but each GPU sends its tensor only once.
    nvls_algbw = 480.0 / 1.75
    print(f"      NVLS 480 GB/s bus-BW = {nvls_algbw:.1f} GB/s algo-BW = {nvls_algbw / 450:.0%} of the 450 GB/s one-way link")
    assert nvls_algbw < 450

    # ------------------------------------------------------------------ 6. Self-check worked answers (NOT exported to JS!)
    print("\n[EX1] Self-check 9.1: H100 BF16 & FP8 decode vs prefill projection")
    ex1_dec_bf16_theo = gemm_roofline(32, 8192, 8192, 2, 989.0, 3.35)
    ex1_dec_bf16_ach = gemm_roofline(32, 8192, 8192, 2, 720.0, h100_meas_hbm_bidir_tbps)
    ex1_pre_bf16_theo = gemm_roofline(4096, 8192, 8192, 2, 989.0, 3.35)
    ex1_pre_bf16_ach = gemm_roofline(4096, 8192, 8192, 2, 720.0, h100_meas_hbm_bidir_tbps)
    ex1_dec_fp8_dense = gemm_roofline(32, 8192, 8192, 1, 1979.0, 3.35)
    ex1_dec_fp8_sparse = gemm_roofline(32, 8192, 8192, 1, 3958.0, 3.35)
    for tag, r in [
        ("Decode  (32,8192,8192) BF16 theo", ex1_dec_bf16_theo),
        ("Decode  (32,8192,8192) BF16 ach/meas", ex1_dec_bf16_ach),
        ("Prefill (4096,8192,8192) BF16 theo", ex1_pre_bf16_theo),
        ("Prefill (4096,8192,8192) BF16 ach/meas", ex1_pre_bf16_ach),
        ("Decode  (32,8192,8192) FP8 dense", ex1_dec_fp8_dense),
        ("Decode  (32,8192,8192) FP8 2:4 sparse", ex1_dec_fp8_sparse),
    ]:
        print(f"    {tag:40s} | FLOPs={r['flops']/1e9:8.2f}G | B={r['bytes']/1e6:7.2f}MB | "
              f"AI={r['ai']:7.2f} | ridge={r['ridge']:7.2f} | att={r['attainable_tflops']:6.2f} TF | "
              f"t={r['ideal_ms']:.4f} ms | {r['regime']}")
    # Exact check of FP8 speedup over BF16 during memory-bound decode
    print(f"    Decode FP8/BF16 attained speedup = {ex1_dec_fp8_dense['attainable_tflops']/ex1_dec_bf16_theo['attainable_tflops']:.3f}x "
          f"(dense vs sparse FP8 time identical = {math.isclose(ex1_dec_fp8_dense['ideal_ms'], ex1_dec_fp8_sparse['ideal_ms'])})")

    print("\n[EX2] Self-check 9.2: Flash Attention vs standard attention (BH=64, d=128, BF16)")
    ex2_bh, ex2_d, ex2_eb, ex2_s = 64, 128, 2, 8192
    ex2_std_b = standard_attention_hbm_bytes(ex2_bh, ex2_s, ex2_d, ex2_eb)
    ex2_std_fp32_b = ex2_eb * ex2_bh * (4 * ex2_s * ex2_d) + 4 * ex2_bh * (4 * ex2_s * ex2_s)
    ex2_flops = 4.0 * ex2_bh * ex2_s * ex2_s * ex2_d
    ex2_p_only_bf16 = (ex2_bh * ex2_s * ex2_s * ex2_eb) / 1e9
    ex2_p_only_fp32 = (ex2_bh * ex2_s * ex2_s * 4) / 1e9
    ex2_ideal_os = ex2_eb * ex2_bh * (4 * ex2_s * ex2_d) + ex2_bh * ex2_s * 4
    print(f"    BH=64, S=8192, d=128, BF16, FLOPs={ex2_flops/1e12:.3f} TFLOP:")
    print(f"    std(BF16 S/P) HBM traffic = {ex2_std_b:,} B ({ex2_std_b/1e9:.3f} GB), AI = {ex2_flops/ex2_std_b:.2f} FLOP/B")
    print(f"    std(FP32 S/P) HBM traffic = {ex2_std_fp32_b:,} B ({ex2_std_fp32_b/1e9:.3f} GB), AI = {ex2_flops/ex2_std_fp32_b:.2f} FLOP/B")
    for br_test in [64, 128, 256]:
        bt = flash_attention_hbm_bytes(ex2_bh, ex2_s, ex2_d, br_test, ex2_eb)
        print(f"    Flash B_r={br_test:3d}: {bt:,} B ({bt/1e9:.3f} GB), std(BF16)/FA={ex2_std_b/bt:.3f}x, "
              f"std(FP32)/FA={ex2_std_fp32_b/bt:.3f}x, AI={ex2_flops/bt:.2f} FLOP/B")
    print(f"    Ideal O(S) HBM floor (single Q,K,V,O + FP32 LSE) = {ex2_ideal_os:,} B ({ex2_ideal_os/1e9:.4f} GB), "
          f"std(BF16)/ideal={ex2_std_b/ex2_ideal_os:.1f}x")
    print(f"    Peak capacity of single SxS matrix: BF16={ex2_p_only_bf16:.3f} GB, FP32={ex2_p_only_fp32:.3f} GB "
          f"(vs Flash O(S) cap={ex2_ideal_os/1e9:.4f} GB)")
    ex2_s_oom_fp32 = math.sqrt((80e9) / (ex2_bh * 4))
    ex2_s_oom_bf16 = math.sqrt((80e9) / (ex2_bh * 2))
    print(f"    S where single BH=64 attention matrix alone hits 80 GB: BF16 S={ex2_s_oom_bf16:.0f}, FP32 S={ex2_s_oom_fp32:.0f}")
    # Also check Dao et al. 2022 Theorem 1 HBM traffic reduction factor 2*B_r/d
    for br_test in [64, 128, 256]:
        assert math.isclose(2.0 * br_test / ex2_d, [1.0, 2.0, 4.0][[64, 128, 256].index(br_test)])

    print("\n[EX3] Self-check 9.3: Multi-node Ring vs Tree All-Reduce (N=16, alpha=50 us, B=25 GB/s)")
    n3, a3, b3 = 16, 50e-6, 25.0
    factor3 = 2.0 * (n3 - 1) / n3
    for label, sz in [("16 MiB", 16 * 1024**2), ("2 GiB", 2 * 1024**3)]:
        mr = nccl_allreduce_model(sz, n3, a3, b3, "ring")
        mt = nccl_allreduce_model(sz, n3, a3, b3, "tree")
        print(f"    {label:6s} ({sz:10d} B) | Ring: {mr['time_us']:10.2f} us ({mr['time_us']/1e3:7.4f} ms), "
              f"algbw={mr['algbw_gbps']:6.3f}, busbw={mr['busbw_gbps']:6.3f} GB/s")
        print(f"                      | Tree: {mt['time_us']:10.2f} us ({mt['time_us']/1e3:7.4f} ms), "
              f"algbw={mt['algbw_gbps']:6.3f}, busbw={mt['busbw_gbps']:6.3f} GB/s")
    # Exact crossover: 2(N-1)*a + 2(N-1)/N * S/B = 2*log2(N)*a + 2*S/B
    # => 2*(N-1-log2(N))*a = (2/N) * S/B => S_cross = N * (N - 1 - log2(N)) * a * B
    s_cross_b = n3 * (n3 - 1 - math.log2(n3)) * a3 * (b3 * 1e9)
    mr_c = nccl_allreduce_model(s_cross_b, n3, a3, b3, "ring")
    mt_c = nccl_allreduce_model(s_cross_b, n3, a3, b3, "tree")
    assert math.isclose(mr_c["time_us"], mt_c["time_us"], rel_tol=1e-12)
    print(f"    Factor 2(N-1)/N = {factor3:.4f}")
    print(f"    Exact Ring-Tree crossover S_cross = {s_cross_b:,.0f} B = {s_cross_b/1e6:.2f} MB = {s_cross_b/(1024**2):.2f} MiB (T={mr_c['time_us']:.2f} us)")

    # Regression tests: N=2 Tree == Ring parity and invalid-input guards
    r2 = nccl_allreduce_model(16 * 1024**2, 2, 50e-6, 25.0, "ring")
    t2 = nccl_allreduce_model(16 * 1024**2, 2, 50e-6, 25.0, "tree")
    assert math.isclose(r2["time_us"], t2["time_us"], rel_tol=1e-12)
    assert math.isclose(r2["busbw_gbps"], t2["busbw_gbps"], rel_tol=1e-12)
    for fn_label, fn in [
        ("gemm M=0", lambda: gemm_roofline(0, 8192, 8192, 2, 989.0, 3.35)),
        ("nccl N=1", lambda: nccl_allreduce_model(1024, 1, 50e-6, 25.0, "ring")),
        ("nccl msg=0", lambda: nccl_allreduce_model(0, 8, 50e-6, 25.0, "ring")),
    ]:
        try:
            fn()
            raise AssertionError(f"Expected ValueError for {fn_label}")
        except ValueError:
            pass
    print("    Regression: N=2 Tree==Ring parity PASS; ValueError guards (M=0, N=1, msg=0) PASS")

    # ------------------------------------------------------------------ 7. Emit window.CH09 (ZERO EX1-EX3 spoilers!)
    # alpha is a per-step latency. p. 184 prints 12.9 us for a whole 8-GPU All-Reduce, so spread it over the ring's 14 steps.
    NVLINK_STEP_US = round(12.9 / 14, 2)
    links = [
        {"id": "cpu_shm", "label": "CPU / SHM (p5)", "bw_gbs": 3.24, "alpha_us": 25.0, "color": "#FC6255", "note": "Measured SendRecv p. 177 (3.24 GB/s; Gen4 x8 + DRAM copies); the 25 us latency is our assumption"},
        {"id": "pcie4_x8", "label": "PCIe Gen4 x8", "bw_gbs": 14.2, "alpha_us": 1.4, "color": "#FF862F", "note": "Measured H2D p. 172 (~90% of 15.754 GB/s, 1.4 us RTT)"},
        {"id": "efa_4x100", "label": "AWS EFA (4x100G)", "bw_gbs": 38.16, "alpha_us": 46.5, "color": "#F0AC5F", "note": "Measured SendRecv p. 177 (38.16 GB/s of 50 GB/s; 40-53 us RTT)"},
        {"id": "pcie5_x16", "label": "PCIe Gen5 x16", "bw_gbs": 63.02, "alpha_us": 1.4, "color": "#9A72AC", "note": "Theoretical uni p. 170 (126 GB/s bidir)"},
        {"id": "nvlink4_uni", "label": "NVLink 4.0 uni", "bw_gbs": 364.93, "alpha_us": NVLINK_STEP_US, "color": "#5CD0B3", "note": "Measured SendRecv p. 177 (364.93 GB/s of 450 GB/s); latency is 12.9 us per whole All-Reduce spread over 14 ring steps"},
        {"id": "nvlink4_spec", "label": "NVLink 4.0 uni spec", "bw_gbs": 450.0, "alpha_us": NVLINK_STEP_US, "color": "#58C4DD", "note": "One direction of the 900 GB/s spec; the 785.95 GB/s of p. 178 adds both directions, so one message never sees it"},
    ]
    fabrics = [
        {"id": "nvlink4", "label": "NVLink 4.0 (intra-node)", "bw_gbs": 450.0, "alpha_us": NVLINK_STEP_US, "max_n": 8},
        {"id": "efa_p5", "label": "AWS EFA 4x100G/GPU", "bw_gbs": 50.0, "alpha_us": 46.5, "max_n": 128},
        {"id": "ib_ndr", "label": "InfiniBand NDR (400G)", "bw_gbs": 50.0, "alpha_us": 1.0, "max_n": 128},
    ]

    data = {
        "gpus": gpu_specs,
        "h100": {
            "sms": 132,
            "l1_smem_kb_per_sm": 256,
            "l1_smem_agg_tbps": round(l1_agg_tbps, 2),
            "l2_mb": 50,
            "l2_tbps": 13.0,
            "hbm_gb": 80,
            "hbm_tbps": 3.35,
            "meas_hbm_read_gbs": round(h100_meas_hbm, 2),
            "meas_hbm_bidir_tbps": round(h100_meas_hbm_bidir_tbps, 3),
            "ridge_bf16_theo": round(h100_ridge_bf16_theo, 2),
            "ridge_bf16_book": round(h100_ridge_bf16_book, 2),
            "ridge_bf16_ach": round(h100_ridge_bf16_ach, 2),
            "ridge_bf16_meas": round(h100_ridge_bf16_meas, 2),
            "ridge_fp8_dense": round(h100_ridge_fp8_dense, 2),
            "ridge_fp8_sparse": round(h100_ridge_fp8_sparse, 2),
            "scaled_mm_lo": scaled_mm_lo,
            "scaled_mm_hi": scaled_mm_hi,
        },
        "llama_gemms": llama_gemms,
        "mfu": [
            {"label": "H100 BF16\npeak", "val": 100.0, "tflops": 989.0, "kind": "peak"},
            {"label": "Llama 70B\nBF16 GEMM", "val": 74.5, "tflops": 737.5, "kind": "gemm"},
            {"label": "Inference\ntarget", "val": 70.0, "tflops": 692.3, "kind": "inf"},
            {"label": "Llama 3\n405B", "val": 39.5, "tflops": 390.7, "kind": "train"},
            {"label": "SmolLM3\n3B", "val": 30.0, "tflops": 296.7, "kind": "smol"},
            {"label": "DeepSeek-v3\nMoE", "val": 25.0, "tflops": 247.3, "kind": "moe"},
        ],
        "mem_tiers": [
            {"name": "Registers (RMEM)", "cap_mb": 34.6, "cap_label": "33.0 MiB (256 KiB/SM)", "bw_tbps": 200.0, "bw_label": "~100s TB/s agg.", "color": "#F4D345"},
            {"name": "L1 / Shared Mem", "cap_mb": 34.6, "cap_label": "33.0 MiB (256 KiB/SM)", "bw_tbps": 30.9, "bw_label": "~31 TB/s agg.", "color": "#5CD0B3"},
            {"name": "L2 Cache (SRAM)", "cap_mb": 50.0, "cap_label": "50 MB shared", "bw_tbps": 13.0, "bw_label": "~13 TB/s", "color": "#58C4DD"},
            {"name": "HBM3 (DRAM)", "cap_mb": 81920.0, "cap_label": "80 GB HBM3", "bw_tbps": 3.35, "bw_label": "3.35 TB/s (3.04 meas)", "color": "#C55F73"},
        ],
        "attn_curves": attn_curves,
        "softmax_tests": softmax_tests,
        "pcie": pcie_data,
        "dispatch_bench": dispatch_bench,
        "moe_opt": {
            "kernels_before": 1043,
            "kernels_after": 533,
            "syncs_before": 67,
            "syncs_after": 3,
            "sync_count_cut_pct": round(sync_cut, 1),
            "book_overhead_cut_pct": 97.0,
            "latency_cut_pct": 44.0,
        },
        "intranode": {
            "cpu_shm_sr": cpu_sr,
            "efa_sr": efa_sr,
            "nvlink_sr": nv_sr,
            "nvlink_bidir_mean": round(nv_mean, 2),
            "nvlink_bidir_pct": round(nv_mean / 900.0 * 100.0, 2),
            "allreduce_busbw": 480.0,
            "alltoall_busbw": 340.0,
            "nvlink_uni_spec": 450.0,
            "nvlink_bidir_spec": 900.0,
        },
        "p5_scaling": p5_scaling,
        "links": links,
        "fabrics": fabrics,
    }

    out_js = ROOT / "assets" / "ch09-data.js"
    keep_saved(data, __file__, "dispatch_bench")
    out_js.write_text(
        "// Generated by checks/ch09_checks.py (2026-12-21). Do not edit by hand.\n"
        "window.CH09 = " + json.dumps(data, indent=2) + ";\n",
        encoding="utf-8",
    )
    print(f"\nWrote {out_js.relative_to(ROOT)} ({out_js.stat().st_size:,} bytes)")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
