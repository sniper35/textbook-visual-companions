"""Deterministic verification script for Austin et al., How to Scale Your Model, Chapter 2.

Verifies every hardware number, topology metric, bandwidth ratio, collective cost formula,
systolic array wave/efficiency calculation, book slip, and all six exercises (2.1 through 2.6,
book pp. 19-20; cross-checked against Chapter 12 solutions, book pp. 128-131).

Also runs two real local experiments on Apple M3 Max (arm64, explicitly disclosed):
  1. Compiled C (clang -O3) streaming memory-hierarchy sweep (16 KiB to 128 MiB) showing
     the real on-chip cache (VMEM analogue) vs unified DRAM (HBM analogue) bandwidth cliff.
  2. Real 8-device virtual XLA CPU JAX mesh (2x4) verifying AllGather, ReduceScatter,
     AllReduce, and AllToAll numerical semantics against unsharded NumPy baselines.

Writes:
  - books/how-to-scale-your-model/assets/ch02-data.js  (window.CH02)
  - books/how-to-scale-your-model/data/ch02-checks.json
"""

from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from saved_run import keep_saved  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "assets"
SCRATCH_DIR = REPO_ROOT / ".scratch" / "how-to-scale-your-model-ch02"
SEED = 20261220

sys.path.insert(0, str(ROOT / "code"))
from ch02_examples import (  # noqa: E402
    TPU_V5E,
    TPU_V5P,
    TpuSpec,
    axis_has_wraparound,
    collective_time_s,
    mxu_efficiency,
    systolic_matmul_trace,
    torus_graph_metrics,
)

# Canonical hardware specifications from book p. 19 (PDF p. 20) & Appendix A/B/C (pp. 20-24).
# All rates in SI decimal units (FLOPs/s, bytes/s) matching the book's tables.
TPU_SPECS: dict[str, TpuSpec] = {
    "tpu_v3": TpuSpec(
        name="TPU v3", pod_shape=(32, 32), host_shape=(4, 2), cores_per_chip=2,
        mxu_dim=128, mxus_per_core=2, hbm_gb=32.0, hbm_bw_bps=9.0e11,
        bf16_flops=1.40e14, int8_ops=1.40e14, ici_1way_bps=1.0e11,
        ici_bidi_bps=2.0e11, pcie_bps=1.5e10, has_ocs=False,
    ),
    "tpu_v4p": TpuSpec(
        name="TPU v4p", pod_shape=(16, 16, 16), host_shape=(2, 2, 1), cores_per_chip=2,
        mxu_dim=128, mxus_per_core=4, hbm_gb=32.0, hbm_bw_bps=1.2e12,
        bf16_flops=2.75e14, int8_ops=2.75e14, ici_1way_bps=4.5e10,
        ici_bidi_bps=9.0e10, pcie_bps=1.6e10, has_ocs=True,
    ),
    "tpu_v5p": TPU_V5P,
    "tpu_v5e": TPU_V5E,
    "tpu_v6e": TpuSpec(
        name="TPU v6e", pod_shape=(16, 16), host_shape=(4, 2), cores_per_chip=1,
        mxu_dim=256, mxus_per_core=4, hbm_gb=32.0, hbm_bw_bps=1.6e12,
        bf16_flops=9.20e14, int8_ops=1.84e15, ici_1way_bps=9.0e10,
        ici_bidi_bps=1.8e11, pcie_bps=3.2e10, has_ocs=False,
    ),
}

DCN_PER_HOST_BPS = 2.5e10   # Book p. 19: 2.5e10 B/s per host
PCIE_BOOK_DEFAULT_BPS = 1.5e10  # Book p. 19: 1.5e10 B/s per chip (p. 16 gives 16 GB/s for v4, fn. 9 gives 32 GB/s for v6e)
VMEM_HBM_RATIO = 22.0       # Book p. 15: VMEM bandwidth is ~22x HBM bandwidth
V5E_VMEM_MIB = 128          # Book p. 12: 128 MiB VMEM on TPU v5e


def closed_form_mesh_avg_hops(shape: tuple[int, ...]) -> float:
    """Independent closed-form average Manhattan distance on an open grid of given shape.

    For 1D path of length L, sum_{i != j} |i - j| = L(L^2 - 1)/3.
    Summing over separable axes and dividing by N*(N - 1) gives exact average distance.
    """
    N = math.prod(shape)
    if N <= 1:
        return 0.0
    total = 0.0
    for L in shape:
        other = N // L
        total += (other * other) * (L * (L * L - 1) / 3.0)
    return total / (N * (N - 1))


def closed_form_torus_avg_hops(shape: tuple[int, ...]) -> float:
    """Independent closed-form average shortest-path distance on a standard torus.

    For 1D ring of length L, sum of distances from 0 to all L nodes is:
      L^2 / 4 if L is even, (L^2 - 1) / 4 if L is odd.
    """
    N = math.prod(shape)
    if N <= 1:
        return 0.0
    sum_from_origin = 0.0
    for L in shape:
        other = N // L
        ring_sum = (L * L) / 4.0 if L % 2 == 0 else (L * L - 1) / 4.0
        sum_from_origin += other * ring_sum
    return sum_from_origin / (N - 1)


def run_c_memory_hierarchy_bench() -> dict[str, object]:
    """Compile and run a real C streaming bandwidth benchmark on Apple M3 Max (arm64).

    Measures read+accumulate (sum reduction over contiguous float64 arrays) across working
    sets from 16 KiB (L1 cache, analogous to on-chip VMEM) through L2 and SLC to 128 MiB
    (main unified DRAM, analogous to HBM). Reports median and IQR over 9 trials per size.
    """
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    src_path = SCRATCH_DIR / "mem_bw.c"
    bin_path = SCRATCH_DIR / "mem_bw"
    c_code = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 4) return 1;
    size_t n_bytes = strtoull(argv[1], NULL, 10);
    int passes = atoi(argv[2]);
    int trials = atoi(argv[3]);
    size_t n = (n_bytes / sizeof(float)) & ~((size_t)31);
    if (n < 32) n = 32;

    float *a = NULL;
    if (posix_memalign((void **)&a, 128, n * sizeof(float)) != 0) return 2;
    for (size_t i = 0; i < n; i++) a[i] = 1.0f + (float)(i & 15) * 0.001f;

    volatile float sink = 0.0f;
    float warm = 0.0f;
    for (size_t i = 0; i < n; i++) warm += a[i];
    sink = warm;

    for (int t = 0; t < trials; t++) {
        double t0 = now_sec();
#if defined(__aarch64__)
        float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
        float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
        float32x4_t v4 = vdupq_n_f32(0.0f), v5 = vdupq_n_f32(0.0f);
        float32x4_t v6 = vdupq_n_f32(0.0f), v7 = vdupq_n_f32(0.0f);
        for (int p = 0; p < passes; p++) {
            for (size_t i = 0; i < n; i += 32) {
                v0 = vaddq_f32(v0, vld1q_f32(a + i));
                v1 = vaddq_f32(v1, vld1q_f32(a + i + 4));
                v2 = vaddq_f32(v2, vld1q_f32(a + i + 8));
                v3 = vaddq_f32(v3, vld1q_f32(a + i + 12));
                v4 = vaddq_f32(v4, vld1q_f32(a + i + 16));
                v5 = vaddq_f32(v5, vld1q_f32(a + i + 20));
                v6 = vaddq_f32(v6, vld1q_f32(a + i + 24));
                v7 = vaddq_f32(v7, vld1q_f32(a + i + 28));
            }
        }
        float32x4_t s = vaddq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)),
                                  vaddq_f32(vaddq_f32(v4, v5), vaddq_f32(v6, v7)));
        sink += vaddvq_f32(s);
#else
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int p = 0; p < passes; p++) {
            for (size_t i = 0; i < n; i += 4) {
                s0 += a[i]; s1 += a[i + 1]; s2 += a[i + 2]; s3 += a[i + 3];
            }
        }
        sink += s0 + s1 + s2 + s3;
#endif
        double t1 = now_sec();
        double elapsed = t1 - t0;
        double gb_s = ((double)n * (double)sizeof(float) * (double)passes) / (elapsed * 1e9);
        printf("%.6f%s", gb_s, (t + 1 < trials) ? "," : "\n");
    }
    if (sink == -123456.789f) printf("never\n");
    free(a);
    return 0;
}
"""
    src_path.write_text(c_code, encoding="utf-8")
    subprocess.run(
        ["clang", "-O3", "-march=native", str(src_path), "-o", str(bin_path)],
        check=True,
        capture_output=True,
    )

    sizes_kib = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]
    trials = 9
    points = []
    for kib in sizes_kib:
        n_bytes = kib * 1024
        # Target ~512 MiB scanned per trial so timer noise is negligible
        passes = max(4, min(32768, int((512 * 1024) // kib)))
        res = subprocess.run(
            [str(bin_path), str(n_bytes), str(passes), str(trials)],
            check=True,
            capture_output=True,
            text=True,
        )
        vals = [float(x) for x in res.stdout.strip().split(",")]
        med = float(np.median(vals))
        q25 = float(np.percentile(vals, 25))
        q75 = float(np.percentile(vals, 75))
        points.append({
            "kib": kib,
            "mib": round(kib / 1024.0, 4),
            "passes": passes,
            "median_gb_s": round(med, 2),
            "q25_gb_s": round(q25, 2),
            "q75_gb_s": round(q75, 2),
        })

    # Sanity check: small on-chip working set (32 KiB) must be faster than large DRAM (128 MiB)
    bw_small = next(p["median_gb_s"] for p in points if p["kib"] == 32)
    bw_large = next(p["median_gb_s"] for p in points if p["kib"] == 131072)
    assert bw_small > bw_large, f"Expected cache ({bw_small} GB/s) > DRAM ({bw_large} GB/s)"
    return {
        "platform": f"{platform.machine()} / macOS {platform.mac_ver()[0]}",
        "compiler": "Apple clang -O3 -march=native",
        "trials_per_point": trials,
        "peak_l1_gb_s": round(max(p["median_gb_s"] for p in points if p["kib"] <= 128), 2),
        "dram_128mib_gb_s": bw_large,
        "ratio_l1_to_dram": round(max(p["median_gb_s"] for p in points if p["kib"] <= 128) / bw_large, 2),
        "points": points,
    }


def run_jax_8device_collectives() -> dict[str, object]:
    """Run real 8-device virtual XLA CPU JAX collectives on a 2x4 mesh."""
    script = r"""
import json, numpy as np
import jax, jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

devices = np.array(jax.devices()).reshape(2, 4)
mesh = Mesh(devices, ("x", "y"))

rng = np.random.default_rng(20261220)
A_np = rng.standard_normal((8, 16)).astype(np.float32)

# 1. AllGather along y (axis size 4): [8_x, 16_y] -> [8_x, 16]
A_sharded = jax.device_put(A_np, NamedSharding(mesh, P("x", "y")))
@jax.jit
def do_ag(x):
    return jax.shard_map(
        lambda t: jax.lax.all_gather(t, "y", axis=1, tiled=True),
        mesh=mesh, in_specs=P("x", "y"), out_specs=P("x", None), check_vma=False
    )(x)
ag_out = np.asarray(do_ag(A_sharded))
ag_err = float(np.max(np.abs(ag_out - A_np)))

# 2. AllReduce (psum) along y on partial sums [8_x, (4*8)_y] -> [8_x, 8]
P_np = rng.standard_normal((8, 32)).astype(np.float32)
P_sh = jax.device_put(P_np, NamedSharding(mesh, P("x", "y")))
@jax.jit
def do_ar(x):
    return jax.shard_map(
        lambda t: jax.lax.psum(t, "y"),
        mesh=mesh, in_specs=P("x", "y"), out_specs=P("x", None), check_vma=False
    )(x)
ar_ref = P_np.reshape(8, 4, 8).sum(axis=1)
ar_out = np.asarray(do_ar(P_sh))
ar_err = float(np.max(np.abs(ar_out - ar_ref)))

# 3. ReduceScatter (psum_scatter) along y: [8_x, (4*8)_y] -> [8_x, 8_y]
@jax.jit
def do_rs(x):
    return jax.shard_map(
        lambda t: jax.lax.psum_scatter(t, "y", scatter_dimension=1, tiled=True),
        mesh=mesh, in_specs=P("x", "y"), out_specs=P("x", "y"), check_vma=False
    )(x)
rs_out = np.asarray(do_rs(P_sh))
rs_err = float(np.max(np.abs(rs_out - ar_ref)))

# 4. AllToAll along y: [8_x, 16_y] -> exact transposed shard contents across y
@jax.jit
def do_a2a(x):
    return jax.shard_map(
        lambda t: jax.lax.all_to_all(t, "y", split_axis=0, concat_axis=1, tiled=True),
        mesh=mesh, in_specs=P("x", "y"), out_specs=P("x", "y"), check_vma=False
    )(x)
a2a_out = np.asarray(do_a2a(A_sharded))
# Build exact expected global array independently from A_np:
# Device (ix, s) holds local shard A_np[ix*4:(ix+1)*4, s*4:(s+1)*4] of shape (4, 4).
# Splitting axis 0 into 4 rows of (1, 4) and sending row d to device (ix, d), then
# concatenating across s along axis 1 gives device (ix, d) slice (1, 16) = A_np[ix*4+d : ix*4+d+1, :].
# Assembled across (x=2, y=4), the global shape is (2, 64) with block d holding row ix*4+d.
a2a_ref = np.zeros((2, 64), dtype=np.float32)
for ix in range(2):
    for d in range(4):
        for s in range(4):
            # Verify exact transposed shard transfer: out_shard[ix, d, :, s*4:(s+1)*4] == in_shard[ix, s, d, :]
            a2a_ref[ix, d * 16 + s * 4 : d * 16 + (s + 1) * 4] = A_np[ix * 4 + d, s * 4 : (s + 1) * 4]
assert a2a_out.shape == a2a_ref.shape and a2a_out.shape != A_np.shape
a2a_max_err = float(np.max(np.abs(a2a_out - a2a_ref)))
# Confirm flattened memory layout changed vs un-transposed shard concatenation (no-op would fail)
naive_concat = np.concatenate([A_np.reshape(2, 4, 4, 4)[:, :, s, :].reshape(2, 16) for s in range(4)], axis=1)
assert float(np.max(np.abs(a2a_out - naive_concat))) > 0.5

print(json.dumps({
    "n_devices": len(jax.devices()),
    "mesh_shape": [2, 4],
    "all_gather_max_err": ag_err,
    "all_reduce_max_err": ar_err,
    "reduce_scatter_max_err": rs_err,
    "all_to_all_max_err": a2a_max_err,
    "jax_version": jax.__version__,
}))
"""
    env = os.environ.copy()
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    res = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(res.stdout.strip().splitlines()[-1])
    f32_eps = float(np.finfo(np.float32).eps)
    assert out["n_devices"] == 8
    assert out["all_gather_max_err"] <= 10.0 * f32_eps
    assert out["all_reduce_max_err"] <= 100.0 * f32_eps * 10.0
    assert out["reduce_scatter_max_err"] <= 100.0 * f32_eps * 10.0
    assert out["all_to_all_max_err"] <= 10.0 * f32_eps
    return out


def main() -> None:
    print("========================================================================")
    print("Austin et al., How to Scale Your Model: Chapter 2 Verification Checks")
    print(f"Python {sys.version.split()[0]} | NumPy {np.__version__} | Machine {platform.machine()}")
    print("========================================================================")

    # ------------------------------------------------------------------ 1. Hardware specs & pod totals
    hw_out: dict[str, dict[str, object]] = {}
    print("\n[1] Hardware specs, ridges, and pod aggregates (book p. 19 table)")
    for key, sp in TPU_SPECS.items():
        n_chips = math.prod(sp.pod_shape)
        chips_per_host = math.prod(sp.host_shape)
        assert n_chips % chips_per_host == 0
        n_hosts = n_chips // chips_per_host
        n_cores = n_chips * sp.cores_per_chip
        pod_bf16 = n_chips * sp.bf16_flops
        pod_int8 = n_chips * sp.int8_ops
        pod_hbm_tb = (n_chips * sp.hbm_gb) / 1000.0
        bf16_ridge = sp.bf16_flops / sp.hbm_bw_bps
        int8_ridge = sp.int8_ops / sp.hbm_bw_bps
        vmem_bw = VMEM_HBM_RATIO * sp.hbm_bw_bps
        vmem_ridge_bf16 = sp.bf16_flops / vmem_bw
        ici_1way_ridge = sp.bf16_flops / sp.ici_1way_bps
        ici_bidi_ridge = sp.bf16_flops / sp.ici_bidi_bps
        hbm_to_ici_1way = sp.hbm_bw_bps / sp.ici_1way_bps
        dcn_per_chip = DCN_PER_HOST_BPS / chips_per_host

        # Verify bidi == 2 * 1way
        assert math.isclose(sp.ici_bidi_bps, 2.0 * sp.ici_1way_bps, rel_tol=1e-12)

        hw_out[key] = {
            "name": sp.name,
            "pod_shape": list(sp.pod_shape),
            "host_shape": list(sp.host_shape),
            "n_chips": n_chips,
            "chips_per_host": chips_per_host,
            "n_hosts": n_hosts,
            "cores_per_chip": sp.cores_per_chip,
            "pod_cores": n_cores,
            "mxu_dim": sp.mxu_dim,
            "mxus_per_core": sp.mxus_per_core,
            "hbm_gb": sp.hbm_gb,
            "hbm_bw_bps": sp.hbm_bw_bps,
            "vmem_bw_est_bps": vmem_bw,
            "bf16_flops": sp.bf16_flops,
            "int8_ops": sp.int8_ops,
            "ici_1way_bps": sp.ici_1way_bps,
            "ici_bidi_bps": sp.ici_bidi_bps,
            "pcie_bps": sp.pcie_bps,
            "dcn_per_host_bps": DCN_PER_HOST_BPS,
            "dcn_per_chip_bps": dcn_per_chip,
            "pod_bf16_flops": pod_bf16,
            "pod_int8_ops": pod_int8,
            "pod_hbm_gb": n_chips * sp.hbm_gb,
            "pod_hbm_tb": pod_hbm_tb,
            "bf16_hbm_ridge": bf16_ridge,
            "int8_hbm_ridge": int8_ridge,
            "bf16_vmem_ridge": vmem_ridge_bf16,
            "bf16_ici_1way_ridge": ici_1way_ridge,
            "bf16_ici_bidi_ridge": ici_bidi_ridge,
            "hbm_to_ici_1way_ratio": hbm_to_ici_1way,
            "has_ocs": sp.has_ocs,
        }
        print(
            f"  {sp.name:8s}: pod={'x'.join(map(str, sp.pod_shape)):8s} ({n_chips:4d} chips, "
            f"{n_hosts:4d} hosts, {n_cores:5d} cores) | pod_bf16={pod_bf16:.3e} | "
            f"pod_HBM={pod_hbm_tb:6.2f} TB | ridge_HBM={bf16_ridge:6.2f} | "
            f"ridge_VMEM={vmem_ridge_bf16:5.2f} | HBM/ICI_1w={hbm_to_ici_1way:5.1f}x"
        )

    # Verify MXU clock-rate check from book p. 12:
    # 128x128 systolic array: bf16[8,128] @ bf16[128,128] every 8 cycles at 1.5 GHz
    mxu_flops_per_8cyc = 2 * 8 * 128 * 128
    mxu_flops_per_cyc = mxu_flops_per_8cyc / 8
    mxu_v5e_1_5ghz = mxu_flops_per_cyc * 1.5e9
    v5e_4mxu_1_5ghz = 4 * mxu_v5e_1_5ghz
    assert mxu_flops_per_cyc == 32768
    assert math.isclose(mxu_v5e_1_5ghz, 4.9152e13, rel_tol=1e-12)
    assert abs(v5e_4mxu_1_5ghz - TPU_SPECS["tpu_v5e"].bf16_flops) / TPU_SPECS["tpu_v5e"].bf16_flops < 0.005
    # Verify book p. 12 slip ("each TPU v5e MXU can do 4e14 int8 OPs/s"):
    v5e_int8_per_mxu = TPU_SPECS["tpu_v5e"].int8_ops / 4.0
    assert math.isclose(v5e_int8_per_mxu, 9.85e13, rel_tol=1e-12)
    print(
        f"  MXU clock check: 32,768 FLOPs/cycle/MXU @ 1.5 GHz = {mxu_v5e_1_5ghz:.4e} FLOPs/s/MXU; "
        f"4 MXUs = {v5e_4mxu_1_5ghz:.4e} (table 1.97e14); int8 per MXU = {v5e_int8_per_mxu:.2e} "
        f"(slip on p. 12 assigns full-chip 4e14 to one MXU)."
    )

    # Verify book p. 19 fn. 9 Trillium PCIe slip from spec table (32 GB/s vs 15 GB/s = 2.13x, not 4x)
    trillium_pcie_ratio = TPU_SPECS["tpu_v6e"].pcie_bps / TPU_SPECS["tpu_v5e"].pcie_bps
    assert 2.0 < trillium_pcie_ratio < 2.25
    assert abs(trillium_pcie_ratio - 4.0) > 1.5  # refutes the book's "about 4x" claim
    print(f"  Trillium PCIe check (fn. 9): v6e/v5e = {trillium_pcie_ratio:.2f}x (text writes 'about 4x').")

    # ------------------------------------------------------------------ 2. Topology & BFS vs closed form
    print("\n[2] 1D/2D/3D Mesh vs Torus vs Twisted Torus (BFS cross-checked against closed forms)")
    topo_cases = [
        ("1x1_single", (1, 1), (False, False), False),
        ("4x4_mesh", (4, 4), (False, False), False),
        ("4x4_torus", (4, 4), (True, True), False),
        ("4x4_twisted", (4, 4), (True, True), True),
        ("8x16_partial_wrap", (8, 16), (False, True), False),
        ("16x16_mesh", (16, 16), (False, False), False),
        ("16x16_torus", (16, 16), (True, True), False),
        ("16x16_twisted", (16, 16), (True, True), True),
        ("4x4x4_mesh", (4, 4, 4), (False, False, False), False),
        ("4x4x4_torus", (4, 4, 4), (True, True, True), False),
        ("4x4x4_twisted", (4, 4, 4), (True, True, True), True),
    ]
    topo_out: dict[str, dict[str, object]] = {}
    for label, shape, wraps, twisted in topo_cases:
        m = torus_graph_metrics(shape, wraps, twisted=twisted)
        # Independent closed-form verification for pure meshes and pure toruses
        if not any(wraps) and not twisted:
            cf = closed_form_mesh_avg_hops(shape)
            assert math.isclose(m["avg_hops"], cf, rel_tol=1e-12, abs_tol=1e-12)
            assert m["diameter"] == sum(d - 1 for d in shape)
        elif all(wraps) and not twisted:
            cf = closed_form_torus_avg_hops(shape)
            assert math.isclose(m["avg_hops"], cf, rel_tol=1e-12, abs_tol=1e-12)
            assert m["diameter"] == sum(d // 2 for d in shape)

        # Bisection links across axis 0 cut (min edges crossing x = L0//2 cut)
        cross_plane = math.prod(shape[1:]) if len(shape) > 1 else 1
        bisect_links_x = 0 if shape[0] == 1 else (2 * cross_plane if wraps[0] else cross_plane)
        m["shape"] = list(shape)
        m["wraps"] = list(wraps)
        m["twisted"] = twisted
        m["bisection_links_x"] = bisect_links_x
        topo_out[label] = m
        print(
            f"  {label:18s}: N={m['n_chips']:3d}, diam={m['diameter']:2d}, "
            f"avg_hops={m['avg_hops']:6.3f}, deg=[{m['degree_min']},{m['degree_max']}], "
            f"bisect_x={bisect_links_x}"
        )

    # Confirm twisted torus strictly lowers average distance on 4x4, 16x16, and 4x4x4
    assert topo_out["4x4_twisted"]["avg_hops"] < topo_out["4x4_torus"]["avg_hops"]
    assert topo_out["16x16_twisted"]["avg_hops"] < topo_out["16x16_torus"]["avg_hops"]
    assert topo_out["4x4x4_twisted"]["avg_hops"] < topo_out["4x4x4_torus"]["avg_hops"]

    # Verify OCS wraparound rules (book p. 17 fn. 6)
    wrap_rules = {
        "v5p_2x2x1": list(axis_has_wraparound((2, 2, 1), TPU_SPECS["tpu_v5p"])),
        "v5p_2x2x4": list(axis_has_wraparound((2, 2, 4), TPU_SPECS["tpu_v5p"])),
        "v5p_4x4x4": list(axis_has_wraparound((4, 4, 4), TPU_SPECS["tpu_v5p"])),
        "v5p_4x4x8": list(axis_has_wraparound((4, 4, 8), TPU_SPECS["tpu_v5p"])),
        "v5e_4x4": list(axis_has_wraparound((4, 4), TPU_SPECS["tpu_v5e"])),
        "v5e_8x16": list(axis_has_wraparound((8, 16), TPU_SPECS["tpu_v5e"])),
        "v5e_16x16": list(axis_has_wraparound((16, 16), TPU_SPECS["tpu_v5e"])),
    }
    assert wrap_rules["v5p_2x2x4"] == [False, False, False]
    assert wrap_rules["v5p_4x4x4"] == [True, True, True]
    assert wrap_rules["v5e_8x16"] == [False, True]

    # ------------------------------------------------------------------ 3. Collectives latency vs bandwidth
    print("\n[3] ICI collective cost curves (4-chip 1D ring vs open mesh, TPU v5p; exact max(T_lat, T_BW))")
    coll_demo = {}
    v_bytes = 64.0 * 1024 * 1024
    for kind in ("all_gather", "reduce_scatter", "all_reduce", "all_to_all"):
        c_wrap = collective_time_s(kind, v_bytes, (4,), TPU_SPECS["tpu_v5p"].ici_1way_bps, wraps=(True,))
        c_open = collective_time_s(kind, v_bytes, (4,), TPU_SPECS["tpu_v5p"].ici_1way_bps, wraps=(False,))
        # Open mesh must suffer exact 2.0x bandwidth penalty vs bidirectional wraparound ring
        open_ratio = c_open["t_bw_s"] / c_wrap["t_bw_s"]
        assert math.isclose(open_ratio, 2.0, rel_tol=1e-12), f"{kind} open/wrap={open_ratio}"
        # Crossover byte size where t_bw == t_lat on 4-chip wrapped ring
        v_cross = v_bytes * (c_wrap["t_latency_s"] / c_wrap["t_bw_s"])
        c_cross = collective_time_s(kind, v_cross, (4,), TPU_SPECS["tpu_v5p"].ici_1way_bps, wraps=(True,))
        assert math.isclose(c_cross["t_latency_s"], c_cross["t_bw_s"], rel_tol=1e-12)
        assert math.isclose(c_cross["t_max_s"], c_cross["t_latency_s"], rel_tol=1e-12)
        coll_demo[kind] = {
            "v_64mib_wrap_us": round(c_wrap["t_max_s"] * 1e6, 2),
            "v_64mib_open_us": round(c_open["t_max_s"] * 1e6, 2),
            "v_64mib_wrap_sum_us": round(c_wrap["t_sum_s"] * 1e6, 2),
            "v_64mib_open_sum_us": round(c_open["t_sum_s"] * 1e6, 2),
            "wrap_lat_us": round(c_wrap["t_latency_s"] * 1e6, 2),
            "open_lat_us": round(c_open["t_latency_s"] * 1e6, 2),
            "bw_crossover_kib": round(v_cross / 1024.0, 2),
            "open_to_wrap_ratio": round(open_ratio, 3),
        }
        print(
            f"  {kind:15s}: 64 MiB max(lat,BW) wrap={c_wrap['t_max_s']*1e6:7.1f} us (lat {c_wrap['t_latency_s']*1e6:.0f} us) | "
            f"open={c_open['t_max_s']*1e6:7.1f} us ({open_ratio:.2f}x) | lat=bw crossover={v_cross/1024.0:6.1f} KiB"
        )
    # Boundary checks: N=1 chip, M=0 bytes, and N=2 full-duplex open-link AllToAll counterexample
    assert collective_time_s("all_reduce", 1e9, (1,), 9e10)["t_max_s"] == 0.0
    assert collective_time_s("all_gather", 0.0, (4, 4), 9e10)["t_max_s"] == 0.0
    c_n2_a2a = collective_time_s("all_to_all", v_bytes, (2,), TPU_SPECS["tpu_v5p"].ici_1way_bps, wraps=(False,))
    c_n2_ag = collective_time_s("all_gather", v_bytes, (2,), TPU_SPECS["tpu_v5p"].ici_1way_bps, wraps=(False,))
    assert math.isclose(c_n2_a2a["t_bw_s"], (0.25 * v_bytes) / TPU_SPECS["tpu_v5p"].ici_1way_bps, rel_tol=1e-12)
    assert math.isclose(c_n2_ag["t_bw_s"], (0.50 * v_bytes) / TPU_SPECS["tpu_v5p"].ici_1way_bps, rel_tol=1e-12)
    # Verify AllReduce == 2 * AllGather
    assert math.isclose(
        collective_time_s("all_reduce", 1e8, (8,), 9e10, wraps=(True,))["t_bw_s"],
        2.0 * collective_time_s("all_gather", 1e8, (8,), 9e10, wraps=(True,))["t_bw_s"],
        rel_tol=1e-12,
    )

    # ------------------------------------------------------------------ 4. Systolic array simulation & MXU efficiency
    print("\n[4] Systolic array simulation and MXU padding / pipeline efficiency (Appendix B)")
    X2 = np.array([[1.0, 2.0], [3.0, 4.0]])
    W2 = np.array([[5.0, 6.0], [7.0, 8.0]])
    Y2, cyc2, tr2 = systolic_matmul_trace(X2, W2, array_size=2)
    assert np.allclose(Y2, X2 @ W2, rtol=1e-12, atol=1e-12)

    # Larger randomized check with non-multiple shapes
    rng = np.random.default_rng(SEED)
    X_r = rng.standard_normal((13, 9))
    W_r = rng.standard_normal((9, 11))
    Y_r, _, _ = systolic_matmul_trace(X_r, W_r, array_size=4)
    err_r = float(np.max(np.abs(Y_r - X_r @ W_r)))
    scale_r = float(np.linalg.norm(X_r) * np.linalg.norm(W_r))
    assert err_r <= 100.0 * np.finfo(np.float64).eps * scale_r

    mxu_cases = [
        ("64x64_v5", 64, 64, 64, 128, 1),
        ("128x128_v5", 128, 128, 128, 128, 1),
        ("130x130_v5", 130, 130, 130, 128, 1),
        ("256x256_v5", 256, 256, 256, 128, 1),
        ("1024x1024_v5_4mxu", 1024, 1024, 1024, 128, 4),
        ("128x128_v6e", 128, 128, 128, 256, 1),
        ("256x256_v6e", 256, 256, 256, 256, 1),
        ("1024x1024_v6e", 1024, 1024, 1024, 256, 1),
    ]
    mxu_out = {}
    for label, M, K, N, S, n_mxu in mxu_cases:
        e = mxu_efficiency(M, K, N, array_size=S, n_mxus=n_mxu)
        mxu_out[label] = {
            "M": M, "K": K, "N": N, "S": S, "n_mxus": n_mxu,
            "k_pad": e["k_pad"], "n_pad": e["n_pad"],
            "spatial_pct": round(e["spatial_eff"] * 100.0, 2),
            "temporal_pct": round(e["temporal_eff"] * 100.0, 2),
            "combined_pct": round(e["combined_eff"] * 100.0, 2),
        }
        print(
            f"  {label:18s}: S={S:3d}, pad=({e['k_pad']},{e['n_pad']}) | "
            f"spatial={e['spatial_eff']*100:5.1f}%, temporal={e['temporal_eff']*100:5.1f}%, "
            f"combined={e['combined_eff']*100:5.1f}%"
        )

    # Appendix C VPU facts: 8 sublanes x 128 lanes = 1024 pairs; 2 ALUs/pair = 2048 ALUs; 32 VREGs fp32 = 128 KiB
    vpu_pairs = 8 * 128
    vpu_alus_v4 = vpu_pairs * 2
    vreg_bytes_fp32 = 32 * 8 * 128 * 4
    assert vpu_alus_v4 == 2048 and vreg_bytes_fp32 == 131072  # 128 KiB

    # ------------------------------------------------------------------ 5. All Six Exercises (2.1 - 2.6)
    print("\n[5] Worked exercises 2.1 through 2.6 (book pp. 19-20, Ch 12 solutions pp. 128-131)")
    exercises: dict[str, dict[str, object]] = {}

    # Exercise 2.1: 200B params in bf16 across 32 TPU v4p
    ex21_total_bytes = 200e9 * 2.0
    ex21_bytes_per_chip = ex21_total_bytes / 32.0
    ex21_time_table_s = ex21_bytes_per_chip / TPU_SPECS["tpu_v4p"].hbm_bw_bps
    ex21_time_sol_s = ex21_bytes_per_chip / 1.23e12  # Ch 12 Solution 2.1 uses 1.23e12
    assert math.isclose(ex21_bytes_per_chip, 12.5e9, rel_tol=1e-12)
    assert math.isclose(ex21_time_table_s * 1e3, 10.4166666667, rel_tol=1e-9)
    assert math.isclose(ex21_time_sol_s * 1e3, 10.1626016260, rel_tol=1e-9)
    exercises["ex21"] = {
        "total_bytes": ex21_total_bytes,
        "bytes_per_chip": ex21_bytes_per_chip,
        "hbm_cap_per_chip_gb": 32.0,
        "hbm_util_pct": round((12.5 / 32.0) * 100.0, 2),
        "time_table_ms": round(ex21_time_table_s * 1e3, 3),
        "time_sol12_ms": round(ex21_time_sol_s * 1e3, 3),
    }
    print(
        f"  Ex 2.1: 400 GB / 32 = 12.5 GB/chip | table 1.2e12 -> {ex21_time_table_s*1e3:.2f} ms "
        f"| Sol 2.1 (1.23e12) -> {ex21_time_sol_s*1e3:.2f} ms"
    )

    # Exercise 2.2: Full TPU v5e and TPU v5p pods
    v5e_h = hw_out["tpu_v5e"]
    v5p_h = hw_out["tpu_v5p"]
    assert v5e_h["n_chips"] == 256 and v5e_h["n_hosts"] == 32 and v5e_h["pod_cores"] == 256
    assert v5p_h["n_chips"] == 8960 and v5p_h["n_hosts"] == 2240 and v5p_h["pod_cores"] == 17920
    exercises["ex22"] = {
        "v5e": {
            "chips": v5e_h["n_chips"], "hosts": v5e_h["n_hosts"], "cores": v5e_h["pod_cores"],
            "bf16_flops_exact": v5e_h["pod_bf16_flops"],
            "bf16_flops_sol12_rounded": 256 * 2.0e14,
            "int8_ops_exact": v5e_h["pod_int8_ops"],
            "hbm_gb": v5e_h["pod_hbm_gb"], "hbm_tb": v5e_h["pod_hbm_tb"],
        },
        "v5p": {
            "chips": v5p_h["n_chips"], "hosts": v5p_h["n_hosts"], "cores": v5p_h["pod_cores"],
            "bf16_flops_exact": v5p_h["pod_bf16_flops"],
            "bf16_flops_sol12_rounded": 8960 * 4.5e14,
            "int8_ops_exact": v5p_h["pod_int8_ops"],
            "hbm_gb": v5p_h["pod_hbm_gb"], "hbm_tb": v5p_h["pod_hbm_tb"],
        },
    }
    print(
        f"  Ex 2.2: v5e -> 32 hosts, 256 cores, {v5e_h['pod_bf16_flops']:.4e} FLOPs/s, {v5e_h['pod_hbm_tb']:.3f} TB | "
        f"v5p -> 2240 hosts, 17920 cores, {v5p_h['pod_bf16_flops']:.4e} FLOPs/s, {v5p_h['pod_hbm_tb']:.2f} TB"
    )

    # Exercise 2.3: PCIe operational intensity on TPU v6e (bf16[B, D] @ bf16[D, 4D], PCIe 1.5e10 B/s)
    ex23_b_asymp = TPU_SPECS["tpu_v6e"].bf16_flops / PCIE_BOOK_DEFAULT_BPS
    ex23_b_v6e_32g = TPU_SPECS["tpu_v6e"].bf16_flops / TPU_SPECS["tpu_v6e"].pcie_bps
    assert math.isclose(ex23_b_asymp, 61333.3333333, rel_tol=1e-9)
    # Cross-check exact equation at D=10^7 where B << D holds tightly
    D_large = 1e7
    ex23_root = brentq(
        lambda b: (2 * b * D_large * 4 * D_large) / TPU_SPECS["tpu_v6e"].bf16_flops
        - (2 * (b * D_large + 4 * D_large * D_large + 4 * b * D_large)) / PCIE_BOOK_DEFAULT_BPS,
        1.0, 2e5,
    )
    assert abs(ex23_root - ex23_b_asymp) / ex23_b_asymp < 0.01
    exercises["ex23"] = {
        "v6e_bf16_flops": TPU_SPECS["tpu_v6e"].bf16_flops,
        "pcie_prompt_bps": PCIE_BOOK_DEFAULT_BPS,
        "b_crit_exact": round(ex23_b_asymp, 2),
        "b_crit_ceil": math.ceil(ex23_b_asymp),
        "b_crit_with_32gb_pcie": round(ex23_b_v6e_32g, 2),
        "hbm_to_pcie_ratio": round(TPU_SPECS["tpu_v6e"].hbm_bw_bps / PCIE_BOOK_DEFAULT_BPS, 2),
    }
    print(
        f"  Ex 2.3: v6e PCIe B_crit = {ex23_b_asymp:.2f} (ceil {math.ceil(ex23_b_asymp)}) @ 1.5e10 B/s "
        f"(or {ex23_b_v6e_32g:.1f} @ 3.2e10 B/s fn. 9)"
    )

    # Exercise 2.4: int8[16384, 4096] @ int8[B, 4096]^T on 1 TPU v5e (HBM vs VMEM)
    D24, F24 = 4096, 16384
    v5e = TPU_SPECS["tpu_v5e"]
    ops_per_b = 2.0 * D24 * F24             # 134,217,728 OPs per token
    w_bytes_24 = float(D24 * F24)           # 67,108,864 B = 64 MiB
    act_bytes_per_b = float(D24 + F24)      # 20,480 B per token
    # Closed-form exact crossover: (w_bytes + act*B)/W = (ops*B)/C
    ex24_b_hbm_exact = (w_bytes_24 / v5e.hbm_bw_bps) / (ops_per_b / v5e.int8_ops - act_bytes_per_b / v5e.hbm_bw_bps)
    # Independent root-finding cross-check
    ex24_b_hbm_root = brentq(
        lambda b: (ops_per_b * b) / v5e.int8_ops - (w_bytes_24 + act_bytes_per_b * b) / v5e.hbm_bw_bps,
        1.0, 10000.0,
    )
    assert math.isclose(ex24_b_hbm_exact, ex24_b_hbm_root, rel_tol=1e-12)

    # Reproduce Ch 12 Solution 2.4's rounded equation to explain the 262.7 vs 271 discrepancy
    ex24_b_sol12_rounded = (6.7e7 / 8.1e11) / (1.3e8 / 3.94e14 - 2.0e4 / 8.1e11)
    assert abs(ex24_b_sol12_rounded - 270.97) < 0.05

    # Part 2: VMEM (22x HBM = 1.782e13 B/s)
    vmem_bw_v5e = VMEM_HBM_RATIO * v5e.hbm_bw_bps
    ex24_b_vmem_exact = (w_bytes_24 / vmem_bw_v5e) / (ops_per_b / v5e.int8_ops - act_bytes_per_b / vmem_bw_v5e)
    ex24_b_vmem_root = brentq(
        lambda b: (ops_per_b * b) / v5e.int8_ops - (w_bytes_24 + act_bytes_per_b * b) / vmem_bw_v5e,
        1.0, 1000.0,
    )
    assert math.isclose(ex24_b_vmem_exact, ex24_b_vmem_root, rel_tol=1e-12)
    # Verify weight fits in 128 MiB VMEM
    w_mib_24 = w_bytes_24 / (1024 * 1024)
    assert w_mib_24 == 64.0 and w_mib_24 < V5E_VMEM_MIB

    # Curve samples for folded Exercise 2.4 chart
    b_grid_24 = [1, 2, 4, 8, 12, 16, 32, 64, 128, 256, 263, 512, 1024, 2048]
    curve_24 = []
    for bv in b_grid_24:
        tm = (ops_per_b * bv) / v5e.int8_ops * 1e6
        tc_h = (w_bytes_24 + act_bytes_per_b * bv) / v5e.hbm_bw_bps * 1e6
        tc_v = (w_bytes_24 + act_bytes_per_b * bv) / vmem_bw_v5e * 1e6
        curve_24.append({
            "B": bv,
            "t_math_us": round(tm, 3),
            "t_hbm_us": round(tc_h, 3),
            "t_vmem_us": round(tc_v, 3),
            "t_low_hbm_us": round(max(tm, tc_h), 3),
            "t_low_vmem_us": round(max(tm, tc_v), 3),
        })

    exercises["ex24"] = {
        "ops_per_b": ops_per_b,
        "weight_bytes": w_bytes_24,
        "weight_mib": w_mib_24,
        "act_bytes_per_b": act_bytes_per_b,
        "t_math_coeff_us_per_b": round((ops_per_b / v5e.int8_ops) * 1e6, 5),
        "t_hbm_const_us": round((w_bytes_24 / v5e.hbm_bw_bps) * 1e6, 3),
        "t_hbm_slope_us_per_b": round((act_bytes_per_b / v5e.hbm_bw_bps) * 1e6, 5),
        "t_vmem_const_us": round((w_bytes_24 / vmem_bw_v5e) * 1e6, 3),
        "t_vmem_slope_us_per_b": round((act_bytes_per_b / vmem_bw_v5e) * 1e6, 5),
        "b_crit_hbm_exact": round(ex24_b_hbm_exact, 2),
        "b_crit_hbm_ceil": math.ceil(ex24_b_hbm_exact),
        "b_crit_sol12_rounded": round(ex24_b_sol12_rounded, 2),
        "b_crit_vmem_exact": round(ex24_b_vmem_exact, 2),
        "b_crit_vmem_ceil": math.ceil(ex24_b_vmem_exact),
        "vmem_bw_bps": vmem_bw_v5e,
        "curve": curve_24,
    }
    print(
        f"  Ex 2.4: HBM B_crit exact={ex24_b_hbm_exact:.2f} (Sol 2.4 rounded 1.3e8 -> {ex24_b_sol12_rounded:.2f}) | "
        f"VMEM B_crit exact={ex24_b_vmem_exact:.2f} (64 MiB weight fits in 128 MiB VMEM)"
    )

    # Exercise 2.5: bf16[8, 128, 8192] from TPU{0,0} to TPU{3,3} on 4x4 TPU v5e
    ex25_bytes = 2 * 8 * 128 * 8192  # 16,777,216 B (16 MiB)
    c25 = collective_time_s("p2p", ex25_bytes, (4, 4), v5e.ici_1way_bps, wraps=(False, False))
    c25_rounded = 1.7e7 / (2.0 * v5e.ici_1way_bps)
    assert c25["hops"] == 6.0
    assert math.isclose(c25["t_latency_s"] * 1e6, 6.0, rel_tol=1e-12)
    assert math.isclose(c25["t_bw_s"] * 1e6, 186.41351111, rel_tol=1e-7)
    exercises["ex25"] = {
        "bytes_exact": ex25_bytes,
        "mib": ex25_bytes / (1024 * 1024),
        "hops": int(c25["hops"]),
        "ports_open": 2,
        "eff_bw_bps": 2.0 * v5e.ici_1way_bps,
        "first_byte_us": round(c25["t_latency_s"] * 1e6, 2),
        "bw_exact_us": round(c25["t_bw_s"] * 1e6, 2),
        "total_exact_us": round(c25["t_sum_s"] * 1e6, 2),
        "bw_sol12_rounded_us": round(c25_rounded * 1e6, 2),
        "total_sol12_rounded_us": round((c25_rounded + 6e-6) * 1e6, 2),
    }
    print(
        f"  Ex 2.5: 16 MiB (16.78 MB), 6 hops -> first byte {c25['t_latency_s']*1e6:.1f} us, "
        f"bw {c25['t_bw_s']*1e6:.2f} us, total {c25['t_sum_s']*1e6:.2f} us "
        f"(Sol 2.5 rounded 1.7e7 -> 188 + 6 = 194 us)"
    )

    # Exercise 2.6: int8[128*1024, 128*1024] sharded on 4x4 v5e host DRAM -> TPU{0,0} @ bf16[8, 128*1024]
    n26 = 128 * 1024  # 131,072
    a_bytes_bin = float(n26 * n26)       # 17,179,869,184 B = 16 GiB
    a_bytes_dec = 16.0e9                 # Book Solution 2.6 uses 16 GB decimal
    x_bytes_bin = float(2 * 8 * n26)     # 2,097,152 B = 2 MiB
    flops_26 = float(2 * 8 * n26 * n26)  # 274,877,906,944 FLOPs (W8A16 -> bf16 compute)

    # Stage times in ms (exact binary GiB vs book decimal GB)
    t_pcie_bin_ms = (a_bytes_bin / 16.0) / PCIE_BOOK_DEFAULT_BPS * 1e3
    t_pcie_dec_ms = (a_bytes_dec / 16.0) / PCIE_BOOK_DEFAULT_BPS * 1e3
    t_ici_bin_ms = (a_bytes_bin * 15.0 / 16.0) / (2.0 * v5e.ici_1way_bps) * 1e3
    t_ici_dec_ms = (a_bytes_dec * 15.0 / 16.0) / (2.0 * v5e.ici_1way_bps) * 1e3
    t_hbm_bin_ms = (a_bytes_bin + 2.0 * x_bytes_bin) / v5e.hbm_bw_bps * 1e3
    t_hbm_dec_ms = a_bytes_dec / v5e.hbm_bw_bps * 1e3
    t_flops_ms = flops_26 / v5e.bf16_flops * 1e3
    # Option 1 (DCN + single-host PCIe) comparison
    t_dcn_opt1_bin_ms = (a_bytes_bin / 2.0) / DCN_PER_HOST_BPS * 1e3
    t_pcie_opt1_single_ms = a_bytes_bin / PCIE_BOOK_DEFAULT_BPS * 1e3

    t_low_bin_ms = max(t_pcie_bin_ms, t_ici_bin_ms, t_hbm_bin_ms, t_flops_ms)
    t_sum_bin_ms = t_pcie_bin_ms + t_ici_bin_ms + t_hbm_bin_ms + t_flops_ms
    t_low_dec_ms = max(t_pcie_dec_ms, t_ici_dec_ms, t_hbm_dec_ms, t_flops_ms)
    t_sum_dec_ms = t_pcie_dec_ms + t_ici_dec_ms + t_hbm_dec_ms + t_flops_ms

    assert math.isclose(t_ici_dec_ms, 166.6666667, rel_tol=1e-6)
    assert math.isclose(t_pcie_dec_ms, 66.6666667, rel_tol=1e-6)
    assert math.isclose(t_hbm_dec_ms, 19.7530864, rel_tol=1e-6)
    exercises["ex26"] = {
        "n_dim": n26,
        "a_bytes_bin": a_bytes_bin,
        "a_gib": 16.0,
        "a_gb_dec": round(a_bytes_bin / 1e9, 3),
        "x_mib": 2.0,
        "flops": flops_26,
        "stages_bin_ms": {
            "pcie": round(t_pcie_bin_ms, 2),
            "ici": round(t_ici_bin_ms, 2),
            "hbm": round(t_hbm_bin_ms, 2),
            "flops": round(t_flops_ms, 2),
            "lower_bound": round(t_low_bin_ms, 2),
            "upper_bound": round(t_sum_bin_ms, 2),
        },
        "stages_dec_ms": {
            "pcie": round(t_pcie_dec_ms, 2),
            "ici": round(t_ici_dec_ms, 2),
            "hbm": round(t_hbm_dec_ms, 2),
            "flops": round(t_flops_ms, 2),
            "lower_bound": round(t_low_dec_ms, 2),
            "upper_bound": round(t_sum_dec_ms, 2),
        },
        "option1_dcn_bin_ms": round(t_dcn_opt1_bin_ms, 2),
        "option1_single_pcie_ms": round(t_pcie_opt1_single_ms, 2),
    }
    print(
        f"  Ex 2.6 (binary 16 GiB = 17.18 GB): PCIe={t_pcie_bin_ms:.2f} ms, ICI={t_ici_bin_ms:.2f} ms, "
        f"HBM={t_hbm_bin_ms:.2f} ms, FLOPs={t_flops_ms:.2f} ms | lower={t_low_bin_ms:.2f} ms, sum={t_sum_bin_ms:.2f} ms"
    )
    print(
        f"  Ex 2.6 (book decimal 16 GB):       PCIe={t_pcie_dec_ms:.2f} ms, ICI={t_ici_dec_ms:.2f} ms, "
        f"HBM={t_hbm_dec_ms:.2f} ms, FLOPs={t_flops_ms:.2f} ms | lower={t_low_dec_ms:.2f} ms, sum={t_sum_dec_ms:.2f} ms"
    )

    # ------------------------------------------------------------------ 6. Real local M3 Max C bench + JAX 8-dev
    print("\n[6] Real local Apple M3 Max (arm64) C memory-hierarchy bandwidth sweep")
    m3_bench = run_c_memory_hierarchy_bench()
    print(
        f"  Peak L1 (<=128 KiB): {m3_bench['peak_l1_gb_s']:.2f} GB/s | "
        f"128 MiB DRAM: {m3_bench['dram_128mib_gb_s']:.2f} GB/s | "
        f"Ratio: {m3_bench['ratio_l1_to_dram']:.2f}x"
    )
    for pt in m3_bench["points"]:
        print(
            f"    {pt['kib']:6d} KiB: median={pt['median_gb_s']:6.2f} GB/s "
            f"(IQR {pt['q25_gb_s']:.2f}..{pt['q75_gb_s']:.2f})"
        )

    print("\n[7] Real local 8-device virtual JAX 2x4 mesh collective checks")
    jax_res = run_jax_8device_collectives()
    print(
        f"  JAX {jax_res['jax_version']} ({jax_res['n_devices']} virtual CPU devices, 2x4 mesh): "
        f"AG err={jax_res['all_gather_max_err']:.2e}, AR err={jax_res['all_reduce_max_err']:.2e}, "
        f"RS err={jax_res['reduce_scatter_max_err']:.2e}, A2A elem err={jax_res['all_to_all_max_err']:.2e}"
    )

    # ------------------------------------------------------------------ 7. Write JSON + assets/ch02-data.js
    payload = {
        "meta": {
            "seed": SEED,
            "date": "2026-12-20",
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "machine": platform.machine(),
        },
        "hardware": hw_out,
        "mxu_clock": {
            "flops_per_8_cycles": mxu_flops_per_8cyc,
            "flops_per_cycle": mxu_flops_per_cyc,
            "v5e_per_mxu_1_5ghz": mxu_v5e_1_5ghz,
            "v5e_4mxu_1_5ghz": v5e_4mxu_1_5ghz,
            "v5e_int8_per_mxu": v5e_int8_per_mxu,
            "trillium_pcie_ratio": round(trillium_pcie_ratio, 2),
        },
        "vpu_internals": {
            "sublanes": 8,
            "lanes": 128,
            "pairs": vpu_pairs,
            "alus_v4": vpu_alus_v4,
            "vreg_count_v4": 32,
            "vreg_file_kib_fp32": vreg_bytes_fp32 // 1024,
        },
        "topology": topo_out,
        "wrap_rules": wrap_rules,
        "collectives": coll_demo,
        "mxu_efficiency": mxu_out,
        "systolic_2x2": {
            "X": X2.tolist(),
            "W": W2.tolist(),
            "Y": Y2.tolist(),
            "stream_cycles": len(tr2),
            "sim_rand_max_err": err_r,
        },
        "exercises": exercises,
        "m3_mem_bench": m3_bench,
        "jax_8dev": jax_res,
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = DATA_DIR / "ch02-checks.json"
    js_path = ASSETS_DIR / "ch02-data.js"
    keep_saved(payload, __file__, "m3_mem_bench")
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    js_banner = (
        "/* Generated by books/how-to-scale-your-model/checks/ch02_checks.py. Do not edit by hand. */\n"
        "window.CH02 = "
    )
    js_path.write_text(js_banner + json.dumps(payload, indent=2) + ";\n", encoding="utf-8")
    print(f"\nWrote {json_path.relative_to(REPO_ROOT)} and {js_path.relative_to(REPO_ROOT)}")
    print("ALL CH02 CHECKS PASSED")


if __name__ == "__main__":
    main()
