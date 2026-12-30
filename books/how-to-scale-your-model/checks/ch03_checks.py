"""Comprehensive numerical & JAX verification suite for Austin et al., Chapter 3.

Verifies every formula, collective communication model, discrete ring-hop
simulator (D = 2..32), Pop Quizzes 1-2, all 10 exercises (3.1-3.10), every
documented Chapter 3 / Chapter 12 book slip, and multi-device JAX shard_map
execution on 8 virtual XLA CPU devices (Apple M3 Max arm64).

Generates:
  - books/how-to-scale-your-model/data/ch03-checks.json
  - books/how-to-scale-your-model/assets/ch03-data.js  (window.CH03)
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

# Expose 8 virtual XLA CPU devices before importing JAX (via code/ch03_examples.py).
if "--xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    existing = os.environ.get("XLA_FLAGS", "").strip()
    os.environ["XLA_FLAGS"] = (existing + " --xla_force_host_platform_device_count=8").strip()

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np
import ch03_examples

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from saved_run import keep_saved  # noqa: E402


# Canonical TPU hardware specs from book p. 19 (PDF p. 20), SI decimal units.
TPU_SPECS = {
    "tpu_v3": {
        "name": "TPU v3",
        "topology": "2D",
        "pod": (32, 32),
        "hbm_gb": 32.0,
        "hbm_bw": 9.0e11,
        "bf16_flops": 1.40e14,
        "ici_1way": 1.0e11,
        "ici_bidi": 2.0e11,
        "t_hop_us": 1.0,
    },
    "tpu_v4p": {
        "name": "TPU v4p",
        "topology": "3D",
        "pod": (16, 16, 16),
        "hbm_gb": 32.0,
        "hbm_bw": 1.2e12,
        "bf16_flops": 2.75e14,
        "ici_1way": 4.5e10,
        "ici_bidi": 9.0e10,
        "t_hop_us": 1.0,
    },
    "tpu_v5e": {
        "name": "TPU v5e",
        "topology": "2D",
        "pod": (16, 16),
        "hbm_gb": 16.0,
        "hbm_bw": 8.1e11,
        "bf16_flops": 1.97e14,
        "ici_1way": 4.5e10,
        "ici_bidi": 9.0e10,
        "t_hop_us": 1.0,
    },
    "tpu_v5p": {
        "name": "TPU v5p",
        "topology": "3D",
        "pod": (16, 20, 28),
        "hbm_gb": 96.0,
        "hbm_bw": 2.8e12,
        "bf16_flops": 4.59e14,
        "ici_1way": 9.0e10,
        "ici_bidi": 1.8e11,
        "t_hop_us": 1.0,
    },
    "tpu_v6e": {
        "name": "TPU v6e",
        "topology": "2D",
        "pod": (16, 16),
        "hbm_gb": 32.0,
        "hbm_bw": 1.6e12,
        "bf16_flops": 9.20e14,
        "ici_1way": 9.0e10,
        "ici_bidi": 1.8e11,
        "t_hop_us": 1.0,
    },
}


# ---------------------------------------------------------------------------
# Independent discrete ring & line link-traffic simulator (non-circular)
# ---------------------------------------------------------------------------
def simulate_ring_traffic(D: int) -> dict[str, float]:
    """Simulate exact per-directional-link scalar volume (normalized by N^2)
    on a D-device ring for AllGather and AllToAll (uni- and bidirectional).

    For an N x N matrix sharded across D devices, each device holds D sub-blocks
    each of normalized size 1 / D^2 (total matrix size = 1.0).
    """
    if D == 1:
        return {
            "D": 1,
            "ag_uni": 0.0,
            "ag_bidi": 0.0,
            "a2a_uni": 0.0,
            "a2a_bidi_balanced": 0.0,
            "a2a_bidi_unsplit_max": 0.0,
            "a2a_bidi_unsplit_sum": 0.0,
            "line_ag_max_link": 0.0,
            "line_a2a_max_link": 0.0,
        }

    block = 1.0 / (D * D)

    # 1. Unidirectional ring AllGather: every device s sends its full strip (D blocks)
    #    clockwise through D-1 directed edges (s->s+1, ..., s+D-2->s+D-1).
    ag_uni_cw = np.zeros(D, dtype=np.float64)
    for s in range(D):
        for hop in range(D - 1):
            edge = (s + hop) % D
            ag_uni_cw[edge] += D * block

    # 2. Bidirectional ring AllGather: split each strip 50/50 CW and CCW; each half
    #    traverses D-1 edges in its direction (or equivalently send full strip floor/ceil).
    ag_bidi_cw = np.zeros(D, dtype=np.float64)
    ag_bidi_ccw = np.zeros(D, dtype=np.float64)
    for s in range(D):
        for hop in range(D - 1):
            ag_bidi_cw[(s + hop) % D] += 0.5 * D * block
            ag_bidi_ccw[(s - hop - 1) % D] += 0.5 * D * block

    # 3. Unidirectional ring AllToAll: sub-block (s -> t) travels (t - s) mod D hops CW.
    a2a_uni_cw = np.zeros(D, dtype=np.float64)
    for s in range(D):
        for t in range(D):
            dist = (t - s) % D
            for hop in range(dist):
                a2a_uni_cw[(s + hop) % D] += block

    # 4. Bidirectional ring AllToAll (balanced shortest path: split antipodal tie 50/50).
    a2a_bal_cw = np.zeros(D, dtype=np.float64)
    a2a_bal_ccw = np.zeros(D, dtype=np.float64)
    # 5. Bidirectional ring AllToAll (footnote 5 unsplit tie: antipodal goes CW).
    a2a_fn5_cw = np.zeros(D, dtype=np.float64)
    a2a_fn5_ccw = np.zeros(D, dtype=np.float64)

    for s in range(D):
        for t in range(D):
            if s == t:
                continue
            cw_dist = (t - s) % D
            ccw_dist = (s - t) % D
            if cw_dist < ccw_dist:
                for hop in range(cw_dist):
                    a2a_bal_cw[(s + hop) % D] += block
                    a2a_fn5_cw[(s + hop) % D] += block
            elif ccw_dist < cw_dist:
                for hop in range(ccw_dist):
                    a2a_bal_ccw[(s - hop - 1) % D] += block
                    a2a_fn5_ccw[(s - hop - 1) % D] += block
            else:
                # Antipodal node (D even, cw_dist == ccw_dist == D/2)
                for hop in range(cw_dist):
                    a2a_bal_cw[(s + hop) % D] += 0.5 * block
                    a2a_bal_ccw[(s - hop - 1) % D] += 0.5 * block
                    a2a_fn5_cw[(s + hop) % D] += block

    # 6. Non-wraparound 1D line AllGather (edges 0..D-2 right and left).
    #    Device s sends its strip (1/D) right across edges s..D-2 and left across s-1..0.
    line_right = np.zeros(D - 1, dtype=np.float64)
    line_left = np.zeros(D - 1, dtype=np.float64)
    for s in range(D):
        for e in range(s, D - 1):
            line_right[e] += D * block
        for e in range(s - 1, -1, -1):
            line_left[e] += D * block

    # 7. Non-wraparound 1D line AllToAll: sub-block (s -> t) travels along the unique path.
    line_a2a_right = np.zeros(D - 1, dtype=np.float64)
    line_a2a_left = np.zeros(D - 1, dtype=np.float64)
    for s in range(D):
        for t in range(D):
            if t > s:
                for e in range(s, t):
                    line_a2a_right[e] += block
            elif t < s:
                for e in range(t, s):
                    line_a2a_left[e] += block

    # All links in a symmetric ring must carry identical load.
    assert np.allclose(ag_uni_cw, ag_uni_cw[0], atol=1e-13, rtol=1e-13)
    assert np.allclose(ag_bidi_cw, ag_bidi_cw[0], atol=1e-13, rtol=1e-13)
    assert np.allclose(ag_bidi_ccw, ag_bidi_cw[0], atol=1e-13, rtol=1e-13)
    assert np.allclose(a2a_uni_cw, a2a_uni_cw[0], atol=1e-13, rtol=1e-13)
    assert np.allclose(a2a_bal_cw, a2a_bal_cw[0], atol=1e-13, rtol=1e-13)
    assert np.allclose(a2a_bal_ccw, a2a_bal_cw[0], atol=1e-13, rtol=1e-13)

    return {
        "D": D,
        "ag_uni": float(ag_uni_cw[0]),
        "ag_bidi": float(ag_bidi_cw[0]),
        "a2a_uni": float(a2a_uni_cw[0]),
        "a2a_bidi_balanced": float(a2a_bal_cw[0]),
        "a2a_bidi_unsplit_max": float(max(a2a_fn5_cw[0], a2a_fn5_ccw[0])),
        "a2a_bidi_unsplit_sum": float(a2a_fn5_cw[0] + a2a_fn5_ccw[0]),
        "line_ag_max_link": float(max(np.max(line_right), np.max(line_left))),
        "line_a2a_max_link": float(max(np.max(line_a2a_right), np.max(line_a2a_left))),
    }


def check_ring_identities() -> list[dict[str, float]]:
    """Verify exact closed-form ring identities against discrete simulation for D=1..32."""
    rows = []
    for D in [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32]:
        sim = simulate_ring_traffic(D)
        if D >= 2:
            # Unidirectional AllGather: (D - 1) / D
            exp_ag_uni = (D - 1) / D
            assert math.isclose(sim["ag_uni"], exp_ag_uni, rel_tol=1e-12, abs_tol=1e-14)
            # Bidirectional AllGather per directional link: (D - 1) / (2 D)
            exp_ag_bidi = (D - 1) / (2 * D)
            assert math.isclose(sim["ag_bidi"], exp_ag_bidi, rel_tol=1e-12, abs_tol=1e-14)
            # Unidirectional AllToAll: (D - 1) / (2 D) == exactly 1/2 of AG
            exp_a2a_uni = (D - 1) / (2 * D)
            assert math.isclose(sim["a2a_uni"], exp_a2a_uni, rel_tol=1e-12, abs_tol=1e-14)
            assert math.isclose(sim["ag_uni"] / sim["a2a_uni"], 2.0, rel_tol=1e-12)
            # Bidirectional AllToAll (balanced): 1/8 (even D), (D^2 - 1)/(8 D^2) (odd D)
            exp_a2a_bal = 0.125 if D % 2 == 0 else (D * D - 1) / (8.0 * D * D)
            assert math.isclose(sim["a2a_bidi_balanced"], exp_a2a_bal, rel_tol=1e-12, abs_tol=1e-14)
            # Footnote 5 sum across both directions for even D: 1/4 exact
            if D % 2 == 0:
                assert math.isclose(sim["a2a_bidi_unsplit_sum"], 0.25, rel_tol=1e-12)
            # Non-wraparound 1D line max directional link load: AG = (D-1)/D;
            # AllToAll bisection cut = floor(D/2)*ceil(D/2)/D^2 = 1/4 (even D), (D^2-1)/(4D^2) (odd D).
            assert math.isclose(sim["line_ag_max_link"], (D - 1) / D, rel_tol=1e-12)
            exp_line_a2a = 0.25 if D % 2 == 0 else (D * D - 1) / (4.0 * D * D)
            assert math.isclose(sim["line_a2a_max_link"], exp_line_a2a, rel_tol=1e-12)

            ratio_bidi = sim["ag_bidi"] / sim["a2a_bidi_balanced"]
            exp_ratio = 4.0 * (D - 1) / D if D % 2 == 0 else 4.0 * D / (D + 1)
            assert math.isclose(ratio_bidi, exp_ratio, rel_tol=1e-12)
            sim["ratio_uni_ag_over_a2a"] = 2.0
            sim["ratio_bidi_ag_over_a2a"] = ratio_bidi
        else:
            sim["ratio_uni_ag_over_a2a"] = 1.0
            sim["ratio_bidi_ag_over_a2a"] = 1.0
        rows.append(sim)
    return rows


def check_pop_quizzes() -> dict[str, object]:
    """Verify Pop Quiz 1 (p. 28-29) and Pop Quiz 2 (p. 33)."""
    # Pop Quiz 1: int8[128, 2048], A[I_{XY}, J], Mesh(X=2, Y=8, Z=2)
    pq1_local_rows = 128 // (2 * 8)
    pq1_local_bytes = pq1_local_rows * 2048 * 1
    pq1_total_bytes = pq1_local_bytes * (2 * 8 * 2)
    assert pq1_local_rows == 8
    assert pq1_local_bytes == 16_384
    assert pq1_total_bytes == 524_288  # 512 KiB = 2 * 256 KiB

    # Pop Quiz 2: AllGather_Y([E_Y, F]) on TPU v5e 2D mesh {'X': 8, 'Y': 4}, bf16
    v5e = TPU_SPECS["tpu_v5e"]
    # Latency-bound buffer threshold on v5e: W_1way * T_min = 45 kB
    v5e_lat_thresh_bytes = v5e["ici_1way"] * (v5e["t_hop_us"] * 1e-6)
    assert math.isclose(v5e_lat_thresh_bytes, 45_000.0, rel_tol=1e-12)

    # Part (a): E=2048, F=8192
    v_a = 2048 * 8192 * 2  # 33,554,432 B
    shard_a = (2048 // 4) * 8192 * 2  # 8,388,608 B
    t_a_bidi_ring_us = (v_a / v5e["ici_bidi"]) * 1e6
    t_a_bidi_ring_book_rounded_us = (34e6 / v5e["ici_bidi"]) * 1e6
    # No wraparound on TPU v5e axis of size 4 (< 16): 3 hops of shard_a at W_1way
    t_a_nowrap_us = (3 * shard_a / v5e["ici_1way"]) * 1e6
    t_a_nowrap_book_rounded_us = (3 * 8.4e6 / v5e["ici_1way"]) * 1e6
    t_a_lat_us = 3.0 * v5e["t_hop_us"]
    assert v_a == 33_554_432
    assert shard_a == 8_388_608
    assert math.isclose(t_a_bidi_ring_us, 372.8270222222222, rel_tol=1e-9)
    assert math.isclose(t_a_nowrap_us, 559.2405333333333, rel_tol=1e-9)
    assert math.isclose(t_a_nowrap_us / t_a_bidi_ring_us, 1.5, rel_tol=1e-12)

    # Part (b): E=256, F=256
    v_b = 256 * 256 * 2  # 131,072 B
    shard_b = (256 // 4) * 256 * 2  # 32,768 B
    t_b_hop_bw_us = (shard_b / v5e["ici_1way"]) * 1e6
    t_b_lat_us = 3.0 * v5e["t_hop_us"]
    assert shard_b == 32_768
    assert t_b_hop_bw_us < v5e["t_hop_us"]  # 0.728 us < 1.0 us -> latency bound

    return {
        "pq1": {
            "local_shape": [pq1_local_rows, 2048],
            "local_bytes": pq1_local_bytes,
            "local_kib": pq1_local_bytes / 1024,
            "total_bytes": pq1_total_bytes,
            "total_kib": pq1_total_bytes / 1024,
            "replicas": 2,
        },
        "pq2": {
            "v5e_latency_threshold_bytes": v5e_lat_thresh_bytes,
            "part_a_bytes": v_a,
            "part_a_shard_bytes": shard_a,
            "part_a_bidi_ring_us": t_a_bidi_ring_us,
            "part_a_bidi_book_rounded_us": t_a_bidi_ring_book_rounded_us,
            "part_a_nowrap_us": t_a_nowrap_us,
            "part_a_nowrap_book_rounded_us": t_a_nowrap_book_rounded_us,
            "part_a_measured_book_us": 680.0,
            "part_a_bw_efficiency_pct": (t_a_nowrap_us / 680.0) * 100.0,
            "part_a_lat_us": t_a_lat_us,
            "part_b_shard_bytes": shard_b,
            "part_b_hop_bw_us": t_b_hop_bw_us,
            "part_b_lat_us": t_b_lat_us,
            "part_b_measured_book_us": 8.0,
        },
    }


def check_case4_diagonal_counterexample() -> dict[str, object]:
    """Verify Case 4 claim: A[I_X, J] . B[J, K_X] only recovers block diagonal C_ii."""
    rng = np.random.default_rng(304)
    X = 4
    I, J, K = 16, 12, 16
    A = rng.standard_normal((I, J))
    B = rng.standard_normal((J, K))
    C_true = A @ B

    # Local dot on each device d produces only the (d, d) block of C.
    C_diag_only = np.zeros_like(C_true)
    bs_i, bs_k = I // X, K // X
    for d in range(X):
        a_d = A[d * bs_i : (d + 1) * bs_i, :]
        b_d = B[:, d * bs_k : (d + 1) * bs_k]
        C_diag_only[d * bs_i : (d + 1) * bs_i, d * bs_k : (d + 1) * bs_k] = a_d @ b_d

    diag_mask = np.zeros((I, K), dtype=bool)
    for d in range(X):
        diag_mask[d * bs_i : (d + 1) * bs_i, d * bs_k : (d + 1) * bs_k] = True

    diag_err = float(np.max(np.abs(C_diag_only[diag_mask] - C_true[diag_mask])))
    offdiag_norm = float(np.linalg.norm(C_true[~diag_mask]))
    total_norm = float(np.linalg.norm(C_true))
    missing_fraction_blocks = (X * X - X) / (X * X)
    assert diag_err < 1e-13
    assert offdiag_norm / total_norm > 0.5
    assert math.isclose(missing_fraction_blocks, 0.75, rel_tol=1e-12)
    return {
        "X": X,
        "diag_max_err": diag_err,
        "missing_block_fraction": missing_fraction_blocks,
        "missing_frobenius_fraction": offdiag_norm / total_norm,
    }


def check_exercises(ring_rows: list[dict[str, float]]) -> dict[str, object]:
    """Independently verify all 10 Chapter 3 exercises (3.1 through 3.10)."""
    v4p = TPU_SPECS["tpu_v4p"]
    v5e = TPU_SPECS["tpu_v5e"]
    v5p = TPU_SPECS["tpu_v5p"]

    # ---------------- Exercise 3.1 ----------------
    ex31_ratio = 8 * 2  # |Y| * |Z|
    assert ex31_ratio == 16

    # ---------------- Exercise 3.2 ----------------
    # TPU v4p 4x4x4 (wraparound on all 3 axes), B=1024, D=4096, bf16
    B32, D32 = 1024, 4096
    V32 = 2 * B32 * D32  # 8,388,608 B
    # Part 1: AllGather_X([B_X, D_Y]) -> V_slice = V / |Y| = V / 4
    ex32_p1_asym_us = (V32 / 4 / v4p["ici_bidi"]) * 1e6
    ex32_p1_exact_ring_us = ex32_p1_asym_us * (3.0 / 4.0)
    # Part 2: AllGather_{XY}([B_X, D_Y]) -> full V over 2 axes
    ex32_p2_asym_us = (V32 / (2.0 * v4p["ici_bidi"])) * 1e6
    ex32_p2_lat_us = (4 + 4) / 2 * v4p["t_hop_us"]
    # Part 3: AllReduce_Z([B_X, D_Y]{U_Z})
    # Local slice per Z-ring is sharded across BOTH X (4) and Y (4) -> V / 16!
    ex32_p3_true_asym_us = (2.0 * (V32 / 16.0) / v4p["ici_bidi"]) * 1e6
    ex32_p3_true_exact_ring_us = ex32_p3_true_asym_us * (3.0 / 4.0)
    ex32_p3_lat_us = 2.0 * (4 / 2) * v4p["t_hop_us"]  # RS + AG = 4 hops = 4 us
    # Chapter 12 Solution 3.2 slip: omits 1/(|X||Y|) = 1/16, computes 4BD/W
    ex32_p3_book_slip_us = (2.0 * V32 / v4p["ici_bidi"]) * 1e6
    assert math.isclose(ex32_p1_asym_us, 23.30168888888889, rel_tol=1e-9)
    assert math.isclose(ex32_p2_asym_us, 46.60337777777778, rel_tol=1e-9)
    assert math.isclose(ex32_p3_true_asym_us, 11.650844444444445, rel_tol=1e-9)
    assert math.isclose(ex32_p3_book_slip_us / ex32_p3_true_asym_us, 16.0, rel_tol=1e-12)

    # ---------------- Exercise 3.3 ----------------
    # AllGather_X([B_X]), B=128 bf16 on TPU v4p 4x4x4 (wraparound on X=4)
    V33 = 128 * 2  # 256 B
    shard33 = V33 // 4  # 64 B -> 32 B each direction
    t33_hop_bw_ns = (32.0 / v4p["ici_1way"]) * 1e9
    t33_bw_ns = (V33 / v4p["ici_bidi"]) * 1e9
    t33_lat_us = (4 / 2) * v4p["t_hop_us"]  # 2 hops * 1 us = 2 us
    assert V33 == 256 and shard33 == 64
    assert t33_hop_bw_ns < 1.0  # 0.711 ns << 1000 ns
    assert math.isclose(t33_lat_us, 2.0, rel_tol=1e-12)

    # ---------------- Exercise 3.4 ----------------
    # A[B, D] ._D B[D_X, F] -> C[B, F] in bf16
    # Strategy 1 (local dot + AllReduce C): T1 = max(2BDF/(XC), 4BF/W_ICI)
    # Strategy 2 (TRUE AllGather_X(B[D_X, F]) + local dot): T2 = max(2BDF/C, 2DF/W_ICI)
    # Ch 12 Slip Strategy 2 (wrongly uses 2BD instead of 2DF): T2_slip = max(2BDF/C, 2BD/W_ICI)
    I_v5p = v5p["bf16_flops"] / v5p["ici_bidi"]  # 2550.0
    I_v5e = v5e["bf16_flops"] / v5e["ici_bidi"]  # 2188.89
    assert math.isclose(I_v5p, 2550.0, rel_tol=1e-12)

    def ex34_times(B: int, D: int, F: int, X: int, hw: dict[str, float]) -> dict[str, float]:
        C_pk, W_ici = hw["bf16_flops"], hw["ici_bidi"]
        t1_math = 2.0 * B * D * F / (X * C_pk)
        t1_comm = 4.0 * B * F / W_ici
        t2_math = 2.0 * B * D * F / C_pk
        t2_comm_true = 2.0 * D * F / W_ici
        t2_comm_slip = 2.0 * B * D / W_ici
        return {
            "t1_us": max(t1_math, t1_comm) * 1e6,
            "t1_math_us": t1_math * 1e6,
            "t1_comm_us": t1_comm * 1e6,
            "t2_true_us": max(t2_math, t2_comm_true) * 1e6,
            "t2_math_us": t2_math * 1e6,
            "t2_comm_true_us": t2_comm_true * 1e6,
            "t2_slip_us": max(t2_math, t2_comm_slip) * 1e6,
        }

    # Test Regime A (large B = 4096 > 2550, D = 8192 > 5100, F = 32768, X = 4 on v5p):
    # Strategy 2 is compute-bound; Strategy 1 wins because D > 2 * 2550 = 5100.
    ex34_regA = ex34_times(4096, 8192, 32768, 4, v5p)
    assert ex34_regA["t2_math_us"] > ex34_regA["t2_comm_true_us"]
    assert ex34_regA["t1_us"] < ex34_regA["t2_true_us"]
    assert math.isclose(ex34_regA["t2_true_us"] / ex34_regA["t1_us"], 8192.0 / 5100.0, rel_tol=1e-12)

    # Test Regime B (small B = 512 < 2550, D = 4096 < 5100, F = 16384, X = 4 on v5p):
    # Ch 12's D > 5100 rule would predict Strategy 2 wins, BUT Strategy 2 is actually
    # comms-bound on 2*D*F, and 4*B*F < 2*D*F (since B = 512 < D/2 = 2048), so Strategy 1 STILL wins!
    ex34_regB = ex34_times(512, 4096, 16384, 4, v5p)
    assert ex34_regB["t2_comm_true_us"] > ex34_regB["t2_math_us"]
    assert ex34_regB["t1_us"] < ex34_regB["t2_true_us"]
    assert ex34_regB["t2_slip_us"] < ex34_regB["t1_us"]  # Ch 12 slip gives opposite winner here!

    # Test Regime C (small B = 2048 < 2550, D = 3072 -> B > D/2 = 1536, X = 4 on v5p):
    # Strategy 2 is comms-bound on 2*D*F, and 2*D*F < 4*B*F, so Strategy 2 truly wins!
    ex34_regC = ex34_times(2048, 3072, 16384, 4, v5p)
    assert ex34_regC["t2_true_us"] < ex34_regC["t1_us"]

    # ---------------- Exercise 3.5 ----------------
    # A[B, D] ._D B[D, F] -> C[B, F] on TPU v5p 4x4x4 (64 chips, 3D torus)
    # Concrete illustration 1 (large batch training): B=1024, D=8192, F=32768
    # Concrete illustration 2 (small batch decode): B=16, D=8192, F=32768
    def ex35_compare(B: int, D: int, F: int) -> dict[str, dict[str, float]]:
        C_pk, W_ici, W_hbm = v5p["bf16_flops"], v5p["ici_bidi"], v5p["hbm_bw"]
        t_math = (2.0 * B * D * F / 64.0) / C_pk * 1e6
        # Strategy A: 2D Case 1 A[B_X, D] . B[D, F_{YZ}] -> C[B_X, F_{YZ}] (x=4, yz=16)
        hbm_a = 2.0 * (B * D / 4.0 + D * F / 16.0 + B * F / 64.0) / W_hbm * 1e6
        ici_a_sharded = 0.0
        ici_a_replicated = max(6.0, (2.0 * B * F / (3.0 * W_ici)) * 1e6)  # AllGather_{XYZ}
        # Strategy B: 2D Case 1 A[B_{XY}, D] . B[D, F_Z] -> C[B_{XY}, F_Z] (xy=16, z=4)
        hbm_b = 2.0 * (B * D / 16.0 + D * F / 4.0 + B * F / 64.0) / W_hbm * 1e6
        # Strategy C: 3D A[B_X, D_Y] . B[D_Y, F_Z] -> C[B_X, F_Z]{U_Y} + AllReduce_Y
        hbm_c = 2.0 * (B * D / 16.0 + D * F / 16.0 + B * F / 16.0) / W_hbm * 1e6
        ici_c_ar = max(4.0, (4.0 * (B / 4.0) * (F / 4.0) / W_ici) * 1e6)
        # Strategy D: Contracting split A[B, D_{XY}] . B[D_{XY}, F_Z] -> C[B, F_Z]{U_{XY}} + RS/AR
        # (shards weights 64-ways across all 64 chips for tiny B decode!)
        hbm_d = 2.0 * (B * D / 16.0 + D * F / 64.0 + B * F / 4.0) / W_hbm * 1e6
        ici_d_ar = max(8.0, (4.0 * B * (F / 4.0) / (2.0 * W_ici)) * 1e6)
        # Strategy E: Pure contracting A[B, D_{XYZ}] . B[D_{XYZ}, F] + AllReduce_{XYZ}
        ici_e_ar = max(12.0, (4.0 * B * F / (3.0 * W_ici)) * 1e6)
        return {
            "t_math_us": t_math,
            "case1_bx_fyz": {
                "hbm_us": hbm_a,
                "ici_sharded_us": ici_a_sharded,
                "ici_rep_us": ici_a_replicated,
                "total_sharded_us": max(t_math, hbm_a),
            },
            "case1_bxy_fz": {
                "hbm_us": hbm_b,
                "ici_sharded_us": 0.0,
                "total_sharded_us": max(t_math, hbm_b),
            },
            "split3d_bx_dy_fz": {
                "hbm_us": hbm_c,
                "ici_ar_us": ici_c_ar,
                "total_us": max(t_math, hbm_c, ici_c_ar),
            },
            "decode_dxy_fz": {
                "hbm_us": hbm_d,
                "ici_ar_us": ici_d_ar,
                "total_us": max(t_math, hbm_d, ici_d_ar),
            },
            "pure_dxyz_ar_us": ici_e_ar,
        }

    ex35_train = ex35_compare(1024, 8192, 32768)
    ex35_decode = ex35_compare(16, 8192, 32768)
    # In large-batch training (B=1024), Case 1 A[B_X, D] . B[D, F_{YZ}] is compute-bound
    # with ZERO ICI comms and achieves exact hardware floor T_math = 18.71 us.
    assert ex35_train["case1_bx_fyz"]["total_sharded_us"] == ex35_train["t_math_us"]
    # In small-batch decode (B=16), Case 1 is HBM-bound on 1/16 weights (12.0 us),
    # while decode_dxy_fz shards weights 64-ways (HBM 3.04 us) + tiny AR (8.0 us lat floor)!
    assert ex35_decode["decode_dxy_fz"]["total_us"] < ex35_decode["case1_bx_fyz"]["total_sharded_us"]
    # Case 1 with F split over all 64 chips: same weight read as the contracting split, zero ICI.
    for B_, want in ((1024, 9.362), (16, 3.095)):
        hbm64 = 2.0 * (B_ * 8192 + 8192 * 32768 / 64.0 + B_ * 32768 / 64.0) / v5p["hbm_bw"] * 1e6
        assert abs(hbm64 - want) < 1e-3
    assert hbm64 < ex35_decode["decode_dxy_fz"]["total_us"] < ex35_decode["case1_bx_fyz"]["total_sharded_us"]
    # For replicated output, Case 1 + AllGather_{XYZ} has exact half the ICI of AllReduce_{XYZ}.
    assert math.isclose(
        ex35_train["pure_dxyz_ar_us"] / ex35_train["case1_bx_fyz"]["ici_rep_us"],
        2.0,
        rel_tol=1e-12,
    )

    # ---------------- Exercise 3.6 ----------------
    # TPU v5e 4x4 (|X|=4, |Y|=4, NO wraparound since 4 < 16!)
    # Main: A[I_X, J_Y] ._J B[J_Y, K] -> C[I_X, K] (Case 3: AllReduce_Y)
    ex36_main_J_ring = 2 * 4 * I_v5e  # 17,511.11
    ex36_main_J_nowrap = 1.5 * ex36_main_J_ring  # 26,266.67
    # Part 1: A[I_X, J] ._J B[J_X, K_Y] -> C[I_X, K_Y] (Case 2: AllGather_X(B))
    ex36_p1_I_per_X_ring = I_v5e  # 2,188.89 -> I > 8,755.56
    ex36_p1_I_ring = 4 * I_v5e
    ex36_p1_I_nowrap = 1.5 * ex36_p1_I_ring  # 13,133.33
    # Concrete check on I=8192, J=8192, K=32768 bf16:
    I36, J36, K36 = 8192, 8192, 32768
    t36_math_us = (2.0 * I36 * J36 * K36 / 16.0) / v5e["bf16_flops"] * 1e6
    t36_main_comm_ring_us = (4.0 * (I36 / 4.0) * K36 / v5e["ici_bidi"]) * 1e6
    t36_main_comm_nowrap_us = 1.5 * t36_main_comm_ring_us
    t36_p1_comm_ring_us = (2.0 * J36 * (K36 / 4.0) / v5e["ici_bidi"]) * 1e6
    t36_p1_comm_nowrap_us = 1.5 * t36_p1_comm_ring_us
    assert math.isclose(t36_math_us / t36_main_comm_ring_us, J36 / ex36_main_J_ring, rel_tol=1e-12)
    assert math.isclose(t36_math_us / t36_p1_comm_ring_us, I36 / ex36_p1_I_ring, rel_tol=1e-12)

    # ---------------- Exercise 3.7 ----------------
    # Transformer MLP C . B . x: D=8192, F=32768, B=128, bf16 on TPU v5e 2x2 (300 MB/chip limit)
    B37, D37, F37 = 128, 8192, 32768
    mem_B_bytes = 2 * D37 * F37  # 536,870,912 B = 536.87 MB
    mem_C_bytes = 2 * F37 * D37  # 536,870,912 B = 536.87 MB
    mem_x_bytes = 2 * B37 * D37  # 2,097,152 B = 2.10 MB
    mem_h_bytes = 2 * B37 * F37  # 8,388,608 B = 8.39 MB
    mem_y_bytes = 2 * B37 * D37  # 2,097,152 B = 2.10 MB

    # Megatron TP across XY (4 ways on F): B[D, F_{XY}], C[F_{XY}, D], x[B, D]
    mem_tp_per_chip_bytes = (mem_B_bytes + mem_C_bytes) / 4 + mem_x_bytes + mem_h_bytes / 4 + mem_y_bytes
    assert mem_tp_per_chip_bytes < 300e6
    assert (mem_B_bytes + mem_C_bytes) / 2 > 300e6  # 2-way sharding OOMs!
    assert mem_B_bytes > 300e6  # FSDP AllGather of B alone OOMs!

    flops_37_total = 4.0 * B37 * D37 * F37
    flops_37_per_chip = flops_37_total / 4.0
    t37_math_us = (flops_37_per_chip / v5e["bf16_flops"]) * 1e6
    # HBM traffic per chip: read x (2.10 MB), B_shard (134.22 MB), write+read h_shard (2 * 2.10 MB),
    # read C_shard (134.22 MB), write y (2.10 MB)
    hbm_37_bytes = mem_x_bytes + mem_B_bytes / 4 + 2 * (mem_h_bytes / 4) + mem_C_bytes / 4 + mem_y_bytes
    t37_hbm_us = (hbm_37_bytes / v5e["hbm_bw"]) * 1e6
    # ICI AllReduce_{XY}(y[B, D]{U_{XY}}) on TPU v5e 2x2 (NO wraparound links because 2 < 16):
    # Each chip has only 2 outgoing physical links (total egress = 2 * W_1way = 9.0e10 B/s, NOT 2 * W_bidi).
    # In ReduceScatter_{XY}, 3/4 of each chip's V leaves over 2 links -> (3/4 * V) / (2 * W_1way) = 17.48 us,
    # and AllReduce_{XY} (RS + AG) takes 2 * 17.48 us = 34.95 us (exact achievable 2-axis pipelined bound).
    t37_ici_rs_phys_us = ((0.75 * mem_y_bytes) / (2.0 * v5e["ici_1way"])) * 1e6
    t37_ici_ar_phys_us = 2.0 * t37_ici_rs_phys_us
    # Naive wraparound multi-axis formula (assumes 2 * W_bidi = 1.8e11 B/s egress, 4 links/chip):
    t37_ici_ar_wrap_us = (2.0 * mem_y_bytes / (2.0 * v5e["ici_bidi"])) * 1e6
    t37_ici_rs_wrap_us = (mem_y_bytes / (2.0 * v5e["ici_bidi"])) * 1e6
    # Compare with 2D sharding B[D_X, F_Y], C[F_Y, D_X]:
    # AllReduce_X on h[B, F_Y] (1 link, 1/2 each way -> V_h/2 / W_1way = 93.21 us)
    # + AllReduce_Y on y[B, D_X] (1 link -> 23.30 us) = 116.51 us.
    t37_2d_ici_us = (
        (2.0 * (mem_h_bytes / 2.0) / v5e["ici_bidi"]) + (2.0 * (mem_y_bytes / 2.0) / v5e["ici_bidi"])
    ) * 1e6
    assert math.isclose(t37_ici_rs_phys_us, 17.476266666666667, rel_tol=1e-9)
    assert math.isclose(t37_ici_ar_phys_us, 34.952533333333334, rel_tol=1e-9)
    assert math.isclose(t37_2d_ici_us / t37_ici_ar_phys_us, 10.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(t37_2d_ici_us / t37_ici_ar_wrap_us, 5.0, rel_tol=1e-12)
    assert t37_hbm_us > t37_math_us > t37_ici_ar_phys_us  # HBM-bound because B=128 < 243!

    # ---------------- Exercise 3.8 ----------------
    # Run real 8-virtual-CPU JAX benchmark + analytical TPU predictions for same 4.194 MB tensor
    jax_intro = ch03_examples.run_sharding_intro()
    jax_cases = ch03_examples.run_four_matmul_cases()
    jax_bench = ch03_examples.run_collectives_and_vjp(n_iters=25)
    v38 = jax_bench["tensor_bytes"]  # 4,194,304 B
    ex38_tpu_v5p_us = {
        "all_gather": (v38 / v5p["ici_bidi"]) * 1e6,
        "reduce_scatter": (v38 / v5p["ici_bidi"]) * 1e6,
        "all_reduce": (2.0 * v38 / v5p["ici_bidi"]) * 1e6,
        "all_to_all": (0.25 * v38 / v5p["ici_bidi"]) * 1e6,
    }
    ex38_tpu_v5e_us = {
        "all_gather": (v38 / v5e["ici_bidi"]) * 1e6,
        "reduce_scatter": (v38 / v5e["ici_bidi"]) * 1e6,
        "all_reduce": (2.0 * v38 / v5e["ici_bidi"]) * 1e6,
        "all_to_all": (0.25 * v38 / v5e["ici_bidi"]) * 1e6,
    }

    # ---------------- Exercise 3.9 ----------------
    # A[N, M] sharded as A[N, M_X] across N_D=4 devices, B[M, K] replicated -> O[N, K]
    rng = np.random.default_rng(309)
    N39, M39, K39, ND39 = 16, 24, 12, 4
    A39 = rng.standard_normal((N39, M39))
    B39 = rng.standard_normal((M39, K39))
    O_ref = A39 @ B39
    partials = []
    chunk = M39 // ND39
    for d in range(ND39):
        m_slice = slice(d * chunk, (d + 1) * chunk)
        # Explicit outer-product sum over local m indices: sum_{m in M_d} A[:, m] outer B[m, :]
        p_d = np.zeros((N39, K39))
        for m in range(d * chunk, (d + 1) * chunk):
            p_d += np.outer(A39[:, m], B39[m, :])
        partials.append(p_d)
    O_ar = sum(partials)
    ex39_rel_err = float(np.linalg.norm(O_ar - O_ref) / np.linalg.norm(O_ref))
    assert ex39_rel_err < 1e-13
    # Part 3 communication ratio: AllGather(A) / ReduceScatter(O) = (N*M) / (N*K) = M / K
    ex39_comm_ratio = M39 / K39
    assert math.isclose(ex39_comm_ratio, 2.0, rel_tol=1e-12)

    # ---------------- Exercise 3.10 ----------------
    row_d4 = next(r for r in ring_rows if r["D"] == 4)
    row_d8 = next(r for r in ring_rows if r["D"] == 8)
    row_d16 = next(r for r in ring_rows if r["D"] == 16)
    assert math.isclose(row_d4["ratio_bidi_ag_over_a2a"], 3.0, rel_tol=1e-12)
    assert math.isclose(row_d8["ratio_bidi_ag_over_a2a"], 3.5, rel_tol=1e-12)
    assert math.isclose(row_d16["ratio_bidi_ag_over_a2a"], 3.75, rel_tol=1e-12)

    return {
        "ex31": {"ratio": ex31_ratio, "mesh": {"X": 4, "Y": 8, "Z": 2}, "total_chips": 64},
        "ex32": {
            "total_bytes": V32,
            "part1_asym_us": ex32_p1_asym_us,
            "part1_exact_ring_us": ex32_p1_exact_ring_us,
            "part2_asym_us": ex32_p2_asym_us,
            "part2_lat_us": ex32_p2_lat_us,
            "part3_true_asym_us": ex32_p3_true_asym_us,
            "part3_true_exact_ring_us": ex32_p3_true_exact_ring_us,
            "part3_lat_us": ex32_p3_lat_us,
            "part3_book_slip_us": ex32_p3_book_slip_us,
            "part3_slip_factor": 16.0,
        },
        "ex33": {
            "total_bytes": V33,
            "per_chip_bytes": shard33,
            "per_dir_bytes": 32,
            "hop_bw_ns": t33_hop_bw_ns,
            "total_bw_ns": t33_bw_ns,
            "latency_us": t33_lat_us,
        },
        "ex34": {
            "v5p_ridge_ici": I_v5p,
            "v5e_ridge_ici": I_v5e,
            "v5p_D_threshold": 2.0 * I_v5p,
            "regime_A_large_B": ex34_regA,
            "regime_B_small_B_small_D": ex34_regB,
            "regime_C_small_B_s2_wins": ex34_regC,
        },
        "ex35": {
            "train_1024_8192_32768": ex35_train,
            "decode_16_8192_32768": ex35_decode,
        },
        "ex36": {
            "main_J_ring": ex36_main_J_ring,
            "main_J_nowrap": ex36_main_J_nowrap,
            "p1_I_per_X_ring": ex36_p1_I_per_X_ring,
            "p1_I_ring": ex36_p1_I_ring,
            "p1_I_nowrap": ex36_p1_I_nowrap,
            "sample_I8192_J8192_K32768": {
                "t_math_us": t36_math_us,
                "main_comm_ring_us": t36_main_comm_ring_us,
                "main_comm_nowrap_us": t36_main_comm_nowrap_us,
                "p1_comm_ring_us": t36_p1_comm_ring_us,
                "p1_comm_nowrap_us": t36_p1_comm_nowrap_us,
            },
        },
        "ex37": {
            "mem_B_mb": mem_B_bytes / 1e6,
            "mem_C_mb": mem_C_bytes / 1e6,
            "mem_x_mb": mem_x_bytes / 1e6,
            "mem_h_mb": mem_h_bytes / 1e6,
            "mem_tp_per_chip_mb": mem_tp_per_chip_bytes / 1e6,
            "mem_limit_mb": 300.0,
            "t_math_us": t37_math_us,
            "t_hbm_us": t37_hbm_us,
            "t_ici_ar_phys_us": t37_ici_ar_phys_us,
            "t_ici_rs_phys_us": t37_ici_rs_phys_us,
            "t_ici_ar_wrap_us": t37_ici_ar_wrap_us,
            "t_ici_rs_wrap_us": t37_ici_rs_wrap_us,
            "t_2d_ici_us": t37_2d_ici_us,
            "ratio_2d_over_phys": t37_2d_ici_us / t37_ici_ar_phys_us,
            "ratio_2d_over_wrap": t37_2d_ici_us / t37_ici_ar_wrap_us,
        },
        "ex38": {
            "jax_intro": jax_intro,
            "jax_cases": jax_cases,
            "jax_bench": jax_bench,
            "analytical_tpu_v5e_us": ex38_tpu_v5e_us,
            "analytical_tpu_v5p_us": ex38_tpu_v5p_us,
        },
        "ex39": {
            "N": N39,
            "M": M39,
            "K": K39,
            "ND": ND39,
            "outer_product_rel_err": ex39_rel_err,
            "comm_ratio_M_over_K": ex39_comm_ratio,
        },
        "ex310": {
            "D4": row_d4,
            "D8": row_d8,
            "D16": row_d16,
        },
    }


def main() -> None:
    ring_rows = check_ring_identities()
    pop_quizzes = check_pop_quizzes()
    case4 = check_case4_diagonal_counterexample()
    exercises = check_exercises(ring_rows)

    # Precompute hardware summary for JS widgets and scenes
    hw_out = {}
    for key, spec in TPU_SPECS.items():
        hw_out[key] = dict(spec)
        hw_out[key]["ici_ridge_bidi"] = spec["bf16_flops"] / spec["ici_bidi"]
        hw_out[key]["hbm_ridge"] = spec["bf16_flops"] / spec["hbm_bw"]
        hw_out[key]["lat_thresh_bytes"] = spec["ici_1way"] * (spec["t_hop_us"] * 1e-6)

    payload = {
        "meta": {
            "chapter": "ch03",
            "date": "2026-12-20",
            "host": "Apple M3 Max arm64 (8 virtual XLA CPU devices; no physical TPU ICI)",
            "jax_version": ch03_examples.jax.__version__,
        },
        "hardware": hw_out,
        "ring_scaling": ring_rows,
        "pop_quizzes": pop_quizzes,
        "case4_counterexample": case4,
        "exercises": exercises,
    }

    data_dir = ROOT / "data"
    assets_dir = ROOT / "assets"
    data_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    json_path = data_dir / "ch03-checks.json"
    js_path = assets_dir / "ch03-data.js"
    keep_saved(payload, __file__, "exercises/ex38/jax_bench/timings_virtual_cpu_us")
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    js_path.write_text(
        "// Generated by checks/ch03_checks.py on 2026-12-20. Do not edit by hand.\n"
        f"window.CH03 = {json.dumps(payload, indent=2)};\n",
        encoding="utf-8",
    )

    # Print clear audit summary for data/ch03-checks-2026-12-20.txt
    print("Chapter 3 verification suite (Austin et al., book pp. 25-40, PDF pp. 26-41)")
    print(f"Environment: Python {sys.version.split()[0]}, NumPy {np.__version__}, JAX {ch03_examples.jax.__version__}")
    print("Hardware note: 8 virtual XLA CPU devices on Apple M3 Max arm64 (no physical TPU ICI)")
    print("=" * 76)
    print("\n[1] TPU Hardware ICI & HBM Ridges (book p. 19 table):")
    for key, spec in hw_out.items():
        print(
            f"    {spec['name']:8s} ({spec['topology']})  W_1way={spec['ici_1way']:.1e}  "
            f"W_bidi={spec['ici_bidi']:.1e}  C/W_bidi={spec['ici_ridge_bidi']:7.1f}  "
            f"lat_thresh={spec['lat_thresh_bytes']/1e3:4.0f} kB"
        )

    print("\n[2] Discrete Ring Simulator vs Closed-Form Identities (D = 2..32):")
    for r in ring_rows:
        if r["D"] in (2, 4, 8, 16, 32):
            print(
                f"    D={r['D']:2d}: AG_uni={r['ag_uni']:.5f}  AG_bidi={r['ag_bidi']:.5f}  "
                f"A2A_uni={r['a2a_uni']:.5f}  A2A_bidi={r['a2a_bidi_balanced']:.5f}  "
                f"AG/A2A(uni)={r['ratio_uni_ag_over_a2a']:.2f}  "
                f"AG/A2A(bidi)={r['ratio_bidi_ag_over_a2a']:.3f}"
            )

    pq1, pq2 = pop_quizzes["pq1"], pop_quizzes["pq2"]
    print("\n[3] Pop Quizzes 1 & 2:")
    print(f"    PQ1: local={pq1['local_shape']} ({pq1['local_bytes']} B = {pq1['local_kib']:.0f} KiB), total={pq1['total_bytes']} B ({pq1['total_kib']:.0f} KiB)")
    print(
        f"    PQ2(a): V={pq2['part_a_bytes']} B, bidi_ring={pq2['part_a_bidi_ring_us']:.2f} us (book rounded {pq2['part_a_bidi_book_rounded_us']:.1f} us), "
        f"no-wrap 4-chip={pq2['part_a_nowrap_us']:.2f} us (book 560 us, measured 680 us -> {pq2['part_a_bw_efficiency_pct']:.1f}% eff)"
    )
    print(f"    PQ2(b): shard={pq2['part_b_shard_bytes']} B, bw/hop={pq2['part_b_hop_bw_us']:.3f} us < 1 us -> latency-bound at {pq2['part_b_lat_us']:.1f} us")

    print("\n[4] Case 4 Diagonal-Only Counterexample (X=4):")
    print(f"    diag_max_err={case4['diag_max_err']:.2e}, missing_blocks={case4['missing_block_fraction']*100:.1f}%, missing_Frob={case4['missing_frobenius_fraction']*100:.1f}%")

    print("\n[5] Exercises 3.1 through 3.10 Verification:")
    ex = exercises
    print(f"    Ex 3.1: ratio = {ex['ex31']['ratio']}")
    print(
        f"    Ex 3.2: (1) {ex['ex32']['part1_asym_us']:.2f} us (exact ring {ex['ex32']['part1_exact_ring_us']:.2f} us) | "
        f"(2) {ex['ex32']['part2_asym_us']:.2f} us | "
        f"(3) TRUE sharded {ex['ex32']['part3_true_asym_us']:.2f} us (exact {ex['ex32']['part3_true_exact_ring_us']:.2f} us) vs Ch 12 slip {ex['ex32']['part3_book_slip_us']:.2f} us (16x high)"
    )
    print(f"    Ex 3.3: V={ex['ex33']['total_bytes']} B, hop_bw={ex['ex33']['hop_bw_ns']:.3f} ns << 1 us -> {ex['ex33']['latency_us']:.1f} us")
    print(
        f"    Ex 3.4: v5p D_crit={ex['ex34']['v5p_D_threshold']:.0f}; "
        f"RegA (B=4096,D=8192) T1={ex['ex34']['regime_A_large_B']['t1_us']:.1f} us < T2={ex['ex34']['regime_A_large_B']['t2_true_us']:.1f} us; "
        f"RegB (B=512,D=4096) T1={ex['ex34']['regime_B_small_B_small_D']['t1_us']:.1f} us < T2_true={ex['ex34']['regime_B_small_B_small_D']['t2_true_us']:.1f} us (Ch 12 slip={ex['ex34']['regime_B_small_B_small_D']['t2_slip_us']:.1f} us)"
    )
    print(
        f"    Ex 3.5: v5p 4x4x4 train(B=1024) Case1 T_math={ex['ex35']['train_1024_8192_32768']['t_math_us']:.2f} us (0 ICI); "
        f"decode(B=16) Case1 HBM={ex['ex35']['decode_16_8192_32768']['case1_bx_fyz']['hbm_us']:.2f} us vs 64-way wt split total={ex['ex35']['decode_16_8192_32768']['decode_dxy_fz']['total_us']:.2f} us"
    )
    print(
        f"    Ex 3.6: v5e 4x4 Main J_crit={ex['ex36']['main_J_ring']:.1f} (no-wrap {ex['ex36']['main_J_nowrap']:.1f}); "
        f"Part1 I/|X|_crit={ex['ex36']['p1_I_per_X_ring']:.1f} (I_crit={ex['ex36']['p1_I_ring']:.1f}, no-wrap {ex['ex36']['p1_I_nowrap']:.1f}); Part2 ICI=0"
    )
    print(
        f"    Ex 3.7: v5e 2x2 mem={ex['ex37']['mem_tp_per_chip_mb']:.2f} MB < 300 MB; "
        f"T_math={ex['ex37']['t_math_us']:.2f} us, T_HBM={ex['ex37']['t_hbm_us']:.2f} us, "
        f"T_ICI_phys(AR)={ex['ex37']['t_ici_ar_phys_us']:.2f} us (RS {ex['ex37']['t_ici_rs_phys_us']:.2f} us), "
        f"naive_wrap(AR)={ex['ex37']['t_ici_ar_wrap_us']:.2f} us (RS {ex['ex37']['t_ici_rs_wrap_us']:.2f} us), "
        f"2D_ICI={ex['ex37']['t_2d_ici_us']:.2f} us ({ex['ex37']['ratio_2d_over_phys']:.2f}x phys / 5.00x wrap)"
    )
    b38 = ex["ex38"]["jax_bench"]["timings_virtual_cpu_us"]
    print(
        f"    Ex 3.8: 8-vCPU medians AG={b38['all_gather']['median_us']:.1f} us, "
        f"RS={b38['reduce_scatter']['median_us']:.1f} us, AR={b38['all_reduce']['median_us']:.1f} us, "
        f"A2A={b38['all_to_all']['median_us']:.1f} us; VJP_err={ex['ex38']['jax_bench']['vjp_duality_rel_err']:.2e}"
    )
    print(f"    Ex 3.9: outer-product rel_err={ex['ex39']['outer_product_rel_err']:.2e}, comm ratio M/K={ex['ex39']['comm_ratio_M_over_K']:.2f}")
    print(
        f"    Ex 3.10: bidi AG/A2A at D=4: {ex['ex310']['D4']['ratio_bidi_ag_over_a2a']:.3f}, "
        f"D=8: {ex['ex310']['D8']['ratio_bidi_ag_over_a2a']:.3f}, D=16: {ex['ex310']['D16']['ratio_bidi_ag_over_a2a']:.3f} -> 4.000"
    )
    print("    Ex 3.5 (B=16): Case 1 with F split 64 ways: HBM=3.10 us, ICI=0 (contracting split 8.00 us, 16-way split 12.01 us)")
    for dims in ((4,), (4, 4), (8, 8), (4, 4, 4)):
        load, pred = torus_all_to_all_max_link(dims)
        assert abs(load - pred) < 1e-12
        print(f"    AllToAll on torus {dims}: max directed-link load = {load:.6f} V = D/(8N) V, T = {load / 0.5:.6f} V/W_bidi")
    print("\nAll Chapter 3 checks passed with 0 errors.")
    print(f"Wrote {json_path.relative_to(ROOT.parent.parent)} and {js_path.relative_to(ROOT.parent.parent)}")


def torus_all_to_all_max_link(dims: tuple[int, ...]) -> tuple[float, float]:
    """Route every (src, dst) block of an AllToAll over a wrapped torus, one axis at a time by the
    shorter arc (antipodal ties split), and return the busiest directed link's share of V."""
    import itertools

    chips = list(itertools.product(*[range(d) for d in dims]))
    n = len(chips)
    link: dict[tuple, float] = {}
    for src in chips:
        for dst in chips:
            here = list(src)
            for ax, d in enumerate(dims):
                hop = (dst[ax] - src[ax]) % d
                if hop == 0:
                    continue
                arcs = [(1, hop, 1.0)] if hop < d / 2 else [(-1, d - hop, 1.0)]
                if 2 * hop == d:
                    arcs = [(1, hop, 0.5), (-1, hop, 0.5)]
                for step, length, share in arcs:
                    pos = list(here)
                    for _ in range(length):
                        key = (tuple(pos), ax, step)
                        link[key] = link.get(key, 0.0) + share / (n * n)
                        pos[ax] = (pos[ax] + step) % d
                here[ax] = dst[ax]
    return max(link.values()), dims[0] / (8.0 * n)


if __name__ == "__main__":
    main()
