"""Runnable implementation examples for Austin et al., How to Scale Your Model, Chapter 2.

Demonstrates:
  1. TPU hardware specs, pod/slice sizing, and 1D/2D/3D mesh vs torus vs twisted-torus
     graph metrics (diameter, average distance, bisection bandwidth, wraparound rules).
  2. Exact latency-plus-bandwidth collective cost models (AllGather, ReduceScatter,
     AllReduce, AllToAll, Point-to-Point) across open meshes and wraparound toruses.
  3. Exact cycle-by-cycle weight-stationary systolic array matmul simulator plus
     spatial padding and temporal pipeline fill/drain utilization for 128x128 vs 256x256 MXUs.

Run directly with:
    .venv/bin/python books/how-to-scale-your-model/code/ch02_examples.py
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import numpy as np


# [region: tpu_topology]
@dataclass(frozen=True)
class TpuSpec:
    """Single-chip and pod specification from Austin et al. (book p. 19, PDF p. 20)."""

    name: str
    pod_shape: tuple[int, ...]      # e.g. (16, 16) for v5e, (16, 20, 28) for v5p
    host_shape: tuple[int, ...]     # chips per CPU host, e.g. (4, 2) or (2, 2, 1)
    cores_per_chip: int             # 1 for v5e/v6e, 2 for v3/v4p/v5p
    mxu_dim: int                    # 128 for v3..v5, 256 for v6e (Trillium)
    mxus_per_core: int              # 2 for v3, 4 for v4/v5 (per book p. 23)
    hbm_gb: float                   # HBM capacity per chip (GB)
    hbm_bw_bps: float               # HBM bandwidth per chip (bytes/s)
    bf16_flops: float               # bf16 peak FLOPs/s per chip
    int8_ops: float                 # int8 peak OPs/s per chip
    ici_1way_bps: float             # unidirectional ICI link bandwidth (bytes/s)
    ici_bidi_bps: float             # bidirectional ICI bandwidth per axis (bytes/s)
    pcie_bps: float                 # host-to-chip PCIe bandwidth each way (bytes/s)
    has_ocs: bool                   # optical wraparounds on 4x4x4 cube multiples


TPU_V5E = TpuSpec(
    name="TPU v5e", pod_shape=(16, 16), host_shape=(4, 2), cores_per_chip=1,
    mxu_dim=128, mxus_per_core=4, hbm_gb=16.0, hbm_bw_bps=8.1e11,
    bf16_flops=1.97e14, int8_ops=3.94e14, ici_1way_bps=4.5e10,
    ici_bidi_bps=9.0e10, pcie_bps=1.5e10, has_ocs=False,
)

TPU_V5P = TpuSpec(
    name="TPU v5p", pod_shape=(16, 20, 28), host_shape=(2, 2, 1), cores_per_chip=2,
    mxu_dim=128, mxus_per_core=4, hbm_gb=96.0, hbm_bw_bps=2.8e12,
    bf16_flops=4.59e14, int8_ops=9.18e14, ici_1way_bps=9.0e10,
    ici_bidi_bps=1.8e11, pcie_bps=1.5e10, has_ocs=True,
)


def axis_has_wraparound(slice_shape: tuple[int, ...], spec: TpuSpec) -> tuple[bool, ...]:
    """Return per-axis wraparound availability (book p. 17 & fn. 6).

    On OCS-equipped 3D pods (v4p, v5p), wraparound is available only when the slice is
    a multiple of a full 4x4x4 cube (every axis >= 4 and divisible by 4). On fixed 2D
    pods (v3, v5e, v6e), an axis wraps only when it spans the full pod extent.
    """
    if len(slice_shape) != len(spec.pod_shape):
        raise ValueError(f"Expected {len(spec.pod_shape)}D slice for {spec.name}")
    if any(d < 1 for d in slice_shape):
        raise ValueError("All slice dimensions must be positive integers")
    if spec.has_ocs:
        full_cube_mult = all(d >= 4 and d % 4 == 0 for d in slice_shape)
        return tuple(full_cube_mult and d > 1 for d in slice_shape)
    return tuple(d == p and d > 1 for d, p in zip(slice_shape, spec.pod_shape))


def torus_graph_metrics(
    shape: tuple[int, ...],
    wraps: tuple[bool, ...],
    *,
    twisted: bool = False,
) -> dict[str, float]:
    """Exact diameter and average shortest-path hops via BFS on a 1D/2D/3D chip grid.

    Supports open meshes, standard toruses, and 2D/3D twisted toruses (Mobius-like
    shift along the second axis when wrapping the first axis; requires wrap on axis 0).
    Handles N=1 chip and unit-length axes cleanly without division by zero.
    """
    if len(shape) != len(wraps) or not shape or any(d < 1 for d in shape):
        raise ValueError("shape and wraps must have matching positive lengths")
    n_chips = math.prod(shape)
    if n_chips == 1:
        return {"n_chips": 1, "diameter": 0, "avg_hops": 0.0, "degree_min": 0, "degree_max": 0}

    # Build adjacency list over grid coordinates
    coords = [tuple(idx) for idx in np.ndindex(*shape)]
    adj: dict[tuple[int, ...], set[tuple[int, ...]]] = {c: set() for c in coords}
    twist_shift = shape[1] // 2 if (twisted and len(shape) >= 2 and shape[1] > 1) else 0

    for c in coords:
        for ax, dim in enumerate(shape):
            if dim == 1:
                continue
            for step in (-1, 1):
                nxt = list(c)
                if 0 <= c[ax] + step < dim:
                    nxt[ax] = c[ax] + step
                    adj[c].add(tuple(nxt))
                elif wraps[ax]:
                    nxt[ax] = (c[ax] + step) % dim
                    if twisted and ax == 0 and twist_shift > 0:
                        # Mobius-like shift on axis 1 across the axis-0 wraparound link
                        nxt[1] = (c[1] + (twist_shift if step == 1 else -twist_shift)) % shape[1]
                    adj[c].add(tuple(nxt))

    # All-pairs shortest paths via BFS from each node (small slices) or origin if vertex-transitive
    vertex_transitive = all(w or d == 1 for w, d in zip(wraps, shape))
    sources = [coords[0]] if vertex_transitive else coords
    max_dist = 0
    total_dist = 0
    total_pairs = 0
    for src in sources:
        dist = {src: 0}
        q = deque([src])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        max_dist = max(max_dist, max(dist.values()))
        total_dist += sum(dist.values())
        total_pairs += n_chips - 1

    degrees = [len(adj[c]) for c in coords]
    return {
        "n_chips": n_chips,
        "diameter": max_dist,
        "avg_hops": total_dist / total_pairs,
        "degree_min": min(degrees),
        "degree_max": max(degrees),
    }
# [end]


# [region: collective_cost]
def collective_time_s(
    kind: str,
    total_bytes: float,
    axis_sizes: tuple[int, ...],
    ici_1way_bps: float,
    *,
    wraps: tuple[bool, ...] | None = None,
    hop_latency_s: float = 1e-6,
) -> dict[str, float]:
    """Latency-plus-bandwidth ICI collective cost on a 1D/2D/3D TPU slice.

    Matches Austin et al. (Ch 2 p. 19 fn. 8 & Ch 3/NOTES collective formulas):
      - With wraparound on an axis of size N > 1, a bidirectional ring delivers
        W_bidi = 2 * ici_1way_bps and takes floor(N/2) hops.
      - Without wraparound (open mesh), each edge only transfers half-ring bandwidth
        (effective W_1way) and requires (N - 1) hops, roughly doubling communication time.
      - Guards N = 1 chip (zero communication) and M = 0 bytes (zero serialization).
    """
    if total_bytes < 0 or ici_1way_bps <= 0 or hop_latency_s < 0:
        raise ValueError("total_bytes >= 0, ici_1way_bps > 0, hop_latency_s >= 0 required")
    active_axes = [i for i, d in enumerate(axis_sizes) if d > 1]
    if wraps is None:
        wraps = tuple(d > 1 for d in axis_sizes)
    if len(wraps) != len(axis_sizes):
        raise ValueError("wraps must match length of axis_sizes")

    n_chips = math.prod(axis_sizes)
    if n_chips <= 1 or not active_axes or total_bytes == 0:
        return {"t_latency_s": 0.0, "t_bw_s": 0.0, "t_max_s": 0.0, "t_sum_s": 0.0, "hops": 0.0}

    n_axes = len(active_axes)
    # Effective per-axis ring bandwidth: 2*W_1way if wrapped, W_1way on an open mesh
    per_axis_bw = [
        (2.0 * ici_1way_bps if wraps[i] else ici_1way_bps) for i in active_axes
    ]
    # Bottleneck aggregate bandwidth across participating axes
    agg_bw = min(per_axis_bw) * n_axes
    # Worst-case hop count across axes for ring/mesh phase
    hops_per_axis = [
        (axis_sizes[i] // 2 if wraps[i] else axis_sizes[i] - 1) for i in active_axes
    ]
    total_hops = float(sum(hops_per_axis))
    ring_factor = (n_chips - 1.0) / n_chips  # exact ring volume factor (N-1)/N

    if kind in ("all_gather", "reduce_scatter"):
        t_lat = hop_latency_s * total_hops
        t_bw = (total_bytes * ring_factor) / agg_bw
    elif kind == "all_reduce":
        # ReduceScatter + AllGather = 2x hops and 2x bytes
        t_lat = 2.0 * hop_latency_s * total_hops
        t_bw = (2.0 * total_bytes * ring_factor) / agg_bw
    elif kind == "all_to_all":
        # One axis: V/4 crosses the ring, so T = V / (4 * W_axis) with W_axis = 2*W_1way
        # (wrapped) or W_1way (open), an exact 2.0x open-mesh penalty.
        # Several axes: routing one axis at a time, axis i carries V * D_i / (4 * N * W_i);
        # the slowest axis sets the time (extra axes help by more than a factor n_axes).
        t_lat = hop_latency_s * total_hops
        t_bw = max(
            0.25 * total_bytes * axis_sizes[i] / (n_chips * bw)
            for i, bw in zip(active_axes, per_axis_bw)
        )
    elif kind == "p2p":
        # Corner-to-corner transfer across all active axes using edge-disjoint paths
        # Open mesh corner has n_axes outgoing links (each W_1way); full torus has 2*n_axes
        n_ports = sum(2 if wraps[i] else 1 for i in active_axes)
        t_lat = hop_latency_s * total_hops
        t_bw = total_bytes / (n_ports * ici_1way_bps)
    else:
        raise ValueError(f"Unknown collective kind: {kind}")

    return {
        "t_latency_s": t_lat,
        "t_bw_s": t_bw,
        "t_max_s": max(t_lat, t_bw),
        "t_sum_s": t_lat + t_bw,
        "hops": total_hops,
    }
# [end]


# [region: systolic_sim]
def systolic_matmul_trace(
    X: np.ndarray,
    W: np.ndarray,
    array_size: int,
) -> tuple[np.ndarray, int, list[dict[str, object]]]:
    """Cycle-by-cycle weight-stationary systolic array simulator (Appendix B, pp. 21-24).

    Tiles [M, K] @ [K, N] onto an S x S grid of multiply-accumulate PEs where PE(r, c)
    latches W_tile[r, c]. Activations X_tile[:, r] enter row r from the left skewed by r
    cycles; partial sums stream downward through column c, accumulating into Y_tile[:, c].

    Cycle accounting note: a single standalone tile flushed completely from PE(0, 0) to
    PE(S - 1, S - 1) takes S weight-load cycles plus (M + 2*S - 2) streaming cycles.
    When back-to-back tiles are pipelined (book p. 23), each subsequent tile overlaps
    the drain ramp of its predecessor, leaving only the (S - 1)-cycle skew overhead
    modeled by mxu_efficiency() below.
    """
    if X.ndim != 2 or W.ndim != 2 or X.shape[1] != W.shape[0]:
        raise ValueError("Expected 2D matrices with X.shape[1] == W.shape[0]")
    if array_size < 1:
        raise ValueError("array_size must be >= 1")

    M, K = X.shape
    _, N = W.shape
    S = array_size
    Y = np.zeros((M, N), dtype=np.float64)
    trace: list[dict[str, object]] = []
    total_cycles = 0

    for k0 in range(0, K, S):
        k_len = min(S, K - k0)
        for n0 in range(0, N, S):
            n_len = min(S, N - n0)
            # Load weight tile into S x S PEs (zero-padded to array_size)
            W_pe = np.zeros((S, S), dtype=np.float64)
            W_pe[:k_len, :n_len] = W[k0:k0 + k_len, n0:n0 + n_len]

            # Stream all M rows of X[:, k0:k0+k_len] through the latched S x S array:
            # Wavefront cycle t: PE(r, c) processes row i = t - r - c when 0 <= i < M.
            # Total streaming cycles = M + 2*S - 2 (plus S cycles initial weight load).
            n_stream = M + 2 * S - 2
            y_tile = np.zeros((M, S), dtype=np.float64)
            psum_buf = np.zeros((S, S), dtype=np.float64)

            for t in range(n_stream):
                next_psum = np.zeros((S, S), dtype=np.float64)
                active_pes = 0
                for r in range(S):
                    for c in range(S):
                        i = t - r - c
                        if 0 <= i < M:
                            x_val = float(X[i, k0 + r]) if r < k_len else 0.0
                            in_sum = psum_buf[r - 1, c] if r > 0 else 0.0
                            out_sum = in_sum + x_val * W_pe[r, c]
                            next_psum[r, c] = out_sum
                            if r < k_len and c < n_len:
                                active_pes += 1
                            if r == S - 1:
                                y_tile[i, c] = out_sum
                psum_buf = next_psum
                if M <= 4 and K <= 4 and N <= 4 and S <= 4:
                    trace.append({
                        "cycle": t,
                        "active_pes": active_pes,
                        "psum_snapshot": psum_buf.copy(),
                    })

            Y[:, n0:n0 + n_len] += y_tile[:, :n_len]
            total_cycles += S + n_stream

    return Y, total_cycles, trace


def mxu_efficiency(
    M: int,
    K: int,
    N: int,
    array_size: int = 128,
    n_mxus: int = 1,
) -> dict[str, float]:
    """Exact spatial padding and pipelined temporal utilization on an S x S MXU.

    Spatial efficiency measures useful MACs vs zero-padded tiles of size S (and n_mxus
    tiling across N, per book p. 23). Temporal efficiency M / (M + S - 1) models
    pipelined execution across M activation rows where double-buffered weight preload
    and back-to-back tile overlap hide the second (S - 1)-cycle flush ramp seen in a
    standalone systolic_matmul_trace() tile (M + 2*S - 2 cycles).
    """
    if M < 1 or K < 1 or N < 1 or array_size < 1 or n_mxus < 1:
        raise ValueError("All dimensions, array_size, and n_mxus must be >= 1")
    S = array_size
    k_pad = math.ceil(K / S) * S
    n_tile_unit = S * n_mxus
    n_pad = math.ceil(N / n_tile_unit) * n_tile_unit
    spatial_eff = (K / k_pad) * (N / n_pad)
    # Single-tile pipeline cycles = M steady cycles + (S - 1) fill/drain skew cycles
    temporal_eff = M / (M + S - 1)
    # Combined utilization assuming weight preload is double-buffered after first tile
    combined_eff = spatial_eff * temporal_eff
    return {
        "k_pad": k_pad,
        "n_pad": n_pad,
        "spatial_eff": spatial_eff,
        "temporal_eff": temporal_eff,
        "combined_eff": combined_eff,
    }
# [end]


def main() -> None:
    print("=== Chapter 2 Implementation Examples Self-Test ===")
    # 1. Topology checks
    m4_open = torus_graph_metrics((4, 4), (False, False))
    m4_torus = torus_graph_metrics((4, 4), (True, True))
    m4_twist = torus_graph_metrics((4, 4), (True, True), twisted=True)
    m1 = torus_graph_metrics((1, 1), (False, False))
    assert m1["diameter"] == 0 and m1["avg_hops"] == 0.0
    assert m4_open["diameter"] == 6 and m4_torus["diameter"] == 4
    assert m4_twist["diameter"] == 3 and m4_twist["avg_hops"] < m4_torus["avg_hops"]
    assert axis_has_wraparound((4, 4), TPU_V5E) == (False, False)
    assert axis_has_wraparound((8, 16), TPU_V5E) == (False, True)
    assert axis_has_wraparound((2, 2, 4), TPU_V5P) == (False, False, False)
    assert axis_has_wraparound((4, 4, 8), TPU_V5P) == (True, True, True)
    print(
        f"4x4 mesh diam={m4_open['diameter']} avg={m4_open['avg_hops']:.3f} | "
        f"torus diam={m4_torus['diameter']} avg={m4_torus['avg_hops']:.3f} | "
        f"twisted diam={m4_twist['diameter']} avg={m4_twist['avg_hops']:.3f}"
    )

    # 2. Collective cost checks (including N=1 and M=0 guards, N=2 AllToAll check, + Ex 2.5)
    c_zero = collective_time_s("all_gather", 0.0, (4, 4), TPU_V5E.ici_1way_bps)
    c_single = collective_time_s("all_reduce", 1e9, (1, 1), TPU_V5E.ici_1way_bps)
    assert c_zero["t_max_s"] == 0.0 and c_single["t_max_s"] == 0.0
    v_test = 64.0 * 1024 * 1024
    c_a2a_2 = collective_time_s("all_to_all", v_test, (2,), TPU_V5P.ici_1way_bps, wraps=(False,))
    c_ag_2 = collective_time_s("all_gather", v_test, (2,), TPU_V5P.ici_1way_bps, wraps=(False,))
    assert math.isclose(c_a2a_2["t_bw_s"], (0.25 * v_test) / TPU_V5P.ici_1way_bps, rel_tol=1e-12)
    assert math.isclose(c_ag_2["t_bw_s"], 2.0 * c_a2a_2["t_bw_s"], rel_tol=1e-12)
    ex25_bytes = 2 * 8 * 128 * 8192
    c_ex25 = collective_time_s("p2p", ex25_bytes, (4, 4), TPU_V5E.ici_1way_bps, wraps=(False, False))
    assert math.isclose(c_ex25["t_latency_s"], 6e-6, rel_tol=1e-12)
    assert math.isclose(c_ex25["t_bw_s"], ex25_bytes / 9e10, rel_tol=1e-12)
    print(
        f"Ex 2.5 p2p (4x4 v5e open): lat={c_ex25['t_latency_s']*1e6:.2f} us, "
        f"bw={c_ex25['t_bw_s']*1e6:.2f} us, sum={c_ex25['t_sum_s']*1e6:.2f} us"
    )

    # 3. Systolic array simulator exact matmul verification
    rng = np.random.default_rng(20261220)
    X2 = np.array([[1.0, 2.0], [3.0, 4.0]])
    W2 = np.array([[5.0, 6.0], [7.0, 8.0]])
    Y2, cyc2, tr2 = systolic_matmul_trace(X2, W2, array_size=2)
    assert np.allclose(Y2, X2 @ W2, rtol=1e-12, atol=1e-12)
    assert len(tr2) == 2 + 2 * 2 - 2  # 4 streaming cycles for 2x2 @ 2x2
    X_big = rng.standard_normal((11, 7))
    W_big = rng.standard_normal((7, 13))
    Y_big, _, _ = systolic_matmul_trace(X_big, W_big, array_size=4)
    err = float(np.max(np.abs(Y_big - X_big @ W_big)))
    scale = float(np.linalg.norm(X_big) * np.linalg.norm(W_big))
    assert err <= 100.0 * np.finfo(np.float64).eps * scale
    eff_128 = mxu_efficiency(128, 128, 128, array_size=128)
    eff_130 = mxu_efficiency(128, 130, 130, array_size=128)
    eff_256 = mxu_efficiency(128, 128, 128, array_size=256)
    print(
        f"Systolic sim max_err={err:.2e} | 128x128 spatial={eff_128['spatial_eff']*100:.1f}% | "
        f"130x130 spatial={eff_130['spatial_eff']*100:.1f}% | "
        f"128 on 256x256 spatial={eff_256['spatial_eff']*100:.1f}%"
    )
    print("ALL CH02 EXAMPLE ASSERTIONS PASSED")


if __name__ == "__main__":
    main()
