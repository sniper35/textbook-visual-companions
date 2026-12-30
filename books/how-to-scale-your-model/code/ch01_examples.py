"""Implementation examples for Austin et al., How to Scale Your Model, Chapter 1.

Covers single-chip matmul roofline modeling (exact and asymptotic critical batch sizes)
and a two-device contracting-dimension split with ICI communication roofline analysis,
verified locally on Apple M3 Max (arm64) with Python, NumPy, and JAX.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

# Expose 2 virtual host CPU devices for real multi-device JAX execution when run standalone.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=2")

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


# [region: roofline_model]
@dataclass(frozen=True)
class AcceleratorSpec:
    """Hardware compute and bandwidth specification (SI decimal units)."""

    name: str
    peak_bf16_flops: float  # FLOPs/s (decimal, e.g. 1.97e14)
    peak_int8_ops: float    # OPs/s (decimal, e.g. 3.94e14)
    hbm_bw_bps: float       # bytes/s (decimal, e.g. 8.1e11)
    ici_1way_bps: float     # unidirectional ICI bytes/s (e.g. 4.5e10)


TPU_V5E = AcceleratorSpec(
    name="TPU v5e",
    peak_bf16_flops=1.97e14,
    peak_int8_ops=3.94e14,
    hbm_bw_bps=8.1e11,
    ici_1way_bps=4.5e10,
)


def matmul_roofline(
    B: int,
    D: int,
    F: int,
    spec: AcceleratorSpec,
    *,
    act_bytes: int = 2,
    weight_bytes: int = 2,
    out_bytes: int = 2,
    use_int8_ops: bool = False,
) -> dict[str, float]:
    """Compute roofline bounds for X[B, D] @ Y[D, F] -> Z[B, F] on HBM.

    Returns exact FLOPs (2BDF), HBM traffic bytes, arithmetic intensity (FLOPs/byte),
    T_math, T_comms, T_lower = max(T_math, T_comms), T_upper = T_math + T_comms,
    achievable throughput, utilization, and exact finite-dimension B_crit.
    """
    if B <= 0 or D <= 0 or F <= 0:
        raise ValueError("Matrix dimensions B, D, F must be strictly positive")
    if act_bytes <= 0 or weight_bytes <= 0 or out_bytes <= 0:
        raise ValueError("Element byte widths must be strictly positive")
    peak = spec.peak_int8_ops if use_int8_ops else spec.peak_bf16_flops
    if peak <= 0.0 or spec.hbm_bw_bps <= 0.0:
        raise ValueError("Peak throughput and HBM bandwidth must be strictly positive")

    flops = 2.0 * B * D * F
    # Load X (B*D*act_bytes) and Y (D*F*weight_bytes), store Z (B*F*out_bytes).
    traffic_bytes = float(B * D * act_bytes + D * F * weight_bytes + B * F * out_bytes)
    intensity = flops / traffic_bytes
    ridge = peak / spec.hbm_bw_bps

    t_math = flops / peak
    t_comms = traffic_bytes / spec.hbm_bw_bps
    t_lower = max(t_math, t_comms)
    t_upper = t_math + t_comms
    achieved_flops = flops / t_lower
    utilization = achieved_flops / peak

    # Solve 2*B*D*F / (B*(D*act + F*out) + D*F*weight) = ridge for B:
    # B * (2*D*F - ridge*(D*act + F*out)) = ridge * D * F * weight.
    denom = 2.0 * D * F - ridge * (D * act_bytes + F * out_bytes)
    b_crit_exact = (ridge * D * F * weight_bytes) / denom if denom > 0.0 else math.inf
    b_crit_asymp = ridge * (weight_bytes / 2.0)

    return {
        "flops": flops,
        "bytes": traffic_bytes,
        "intensity": intensity,
        "ridge": ridge,
        "t_math": t_math,
        "t_comms": t_comms,
        "t_lower": t_lower,
        "t_upper": t_upper,
        "achieved_flops": achieved_flops,
        "utilization": utilization,
        "b_crit_exact": b_crit_exact,
        "b_crit_asymp": b_crit_asymp,
    }
# [end]


# [region: two_chip_split]
def two_chip_ici_roofline(
    B: int,
    D: int,
    F: int,
    spec: AcceleratorSpec,
    *,
    out_bytes: int = 2,
) -> dict[str, float]:
    """Two-chip contracting-dimension split of X[B, D] @ Y[D, F] -> Z[B, F].

    Each chip multiplies half of D locally (BDF FLOPs per chip) and sends its
    [B, F] partial sum (out_bytes * B * F bytes) to the peer chip over ICI.
    """
    if B <= 0 or D <= 0 or F <= 0 or out_bytes <= 0:
        raise ValueError("Dimensions B, D, F and out_bytes must be strictly positive")
    if spec.peak_bf16_flops <= 0.0 or spec.ici_1way_bps <= 0.0:
        raise ValueError("Peak FLOPs/s and ICI bandwidth must be strictly positive")

    flops_per_chip = float(B * D * F)  # Half of 2*B*D*F total FLOPs
    bytes_sent_per_dir = float(out_bytes * B * F)
    net_intensity = flops_per_chip / bytes_sent_per_dir  # Equals D / out_bytes
    ici_ridge = spec.peak_bf16_flops / spec.ici_1way_bps

    t_math = flops_per_chip / spec.peak_bf16_flops
    t_comms = bytes_sent_per_dir / spec.ici_1way_bps
    d_crit = out_bytes * ici_ridge  # B and F cancel identically

    return {
        "flops_per_chip": flops_per_chip,
        "bytes_sent": bytes_sent_per_dir,
        "net_intensity": net_intensity,
        "ici_ridge": ici_ridge,
        "t_math": t_math,
        "t_comms": t_comms,
        "t_lower": max(t_math, t_comms),
        "t_upper": t_math + t_comms,
        "d_crit": d_crit,
    }


def run_two_chip_jax_split(x_np: np.ndarray, y_np: np.ndarray) -> np.ndarray:
    """Execute X[:, :D//2] @ Y[:D//2, :] + X[:, D//2:] @ Y[D//2:, :] on 2 XLA devices."""
    devices = jax.devices()
    if len(devices) < 2:
        raise RuntimeError(f"Expected at least 2 JAX devices, found {len(devices)}")
    mesh = Mesh(np.array(devices[:2]), ("d",))

    # Shard contracting dimension D across the 2-device mesh axis "d".
    x_sharded = jax.device_put(jnp.asarray(x_np), NamedSharding(mesh, P(None, "d")))
    y_sharded = jax.device_put(jnp.asarray(y_np), NamedSharding(mesh, P("d", None)))

    def local_matmul_and_sum(x_local: jax.Array, y_local: jax.Array) -> jax.Array:
        # Local shape: x_local [B, D//2], y_local [D//2, F] -> partial [B, F].
        partial = jnp.matmul(x_local, y_local)
        # Exchange [B, F] partial sums across the 2 devices and add them.
        return jax.lax.psum(partial, axis_name="d")

    sharded_fn = jax.jit(
        jax.shard_map(
            local_matmul_and_sum,
            mesh=mesh,
            in_specs=(P(None, "d"), P("d", None)),
            out_specs=P(None, None),
        )
    )
    return np.asarray(sharded_fn(x_sharded, y_sharded))
# [end]


def main() -> None:
    print("=== Chapter 1 implementation examples self-test ===")
    # 1. Single-chip bf16 matmul roofline on TPU v5e (LLaMA 3-70B MLP dimensions).
    res_small = matmul_roofline(64, 8192, 28672, TPU_V5E)
    res_large = matmul_roofline(512, 8192, 28672, TPU_V5E)
    assert res_small["t_comms"] > res_small["t_math"], "B=64 should be HBM-bound"
    assert res_large["t_math"] > res_large["t_comms"], "B=512 should be compute-bound"
    assert abs(res_large["ridge"] - 1.97e14 / 8.1e11) < 1e-9
    print(
        f"TPU v5e bf16 (D=8192, F=28672): ridge={res_large['ridge']:.2f} FLOPs/B, "
        f"B_crit_asymp={res_large['b_crit_asymp']:.2f}, B_crit_exact={res_large['b_crit_exact']:.2f}"
    )
    print(
        f"  B=64 : I={res_small['intensity']:.2f} FLOPs/B, T_math={res_small['t_math']*1e3:.3f} ms, "
        f"T_comms={res_small['t_comms']*1e3:.3f} ms, util={res_small['utilization']*100:.1f}%"
    )
    print(
        f"  B=512: I={res_large['intensity']:.2f} FLOPs/B, T_math={res_large['t_math']*1e3:.3f} ms, "
        f"T_comms={res_large['t_comms']*1e3:.3f} ms, util={res_large['utilization']*100:.1f}%"
    )

    # 2. Small (D, F) impossibility check: D=256, F=256 has D*F/(D+F)=128 < 243.21.
    res_tiny = matmul_roofline(1024, 256, 256, TPU_V5E)
    assert math.isinf(res_tiny["b_crit_exact"]), "D=F=256 can never reach compute-bound on v5e"
    print(f"TPU v5e bf16 (D=256, F=256): B_crit_exact={res_tiny['b_crit_exact']} (never compute-bound)")

    # 3. Two-chip ICI roofline check (book pp. 10-11).
    ici_lo = two_chip_ici_roofline(128, 4096, 16384, TPU_V5E)
    ici_hi = two_chip_ici_roofline(128, 16384, 16384, TPU_V5E)
    assert ici_lo["t_comms"] > ici_lo["t_math"], "D=4096 should be ICI-bound"
    assert ici_hi["t_math"] > ici_hi["t_comms"], "D=16384 should be compute-bound"
    assert abs(ici_hi["d_crit"] - 2.0 * (1.97e14 / 4.5e10)) < 1e-9
    print(
        f"TPU v5e 2-chip ICI split: ridge={ici_hi['ici_ridge']:.2f} FLOPs/B, "
        f"D_crit={ici_hi['d_crit']:.2f}"
    )

    # 4. Real 2-device JAX sharded contracting-dimension matmul numerical verification.
    rng = np.random.default_rng(20261220)
    B, D, F = 32, 256, 128
    x_np = rng.standard_normal((B, D)).astype(np.float32)
    y_np = rng.standard_normal((D, F)).astype(np.float32)
    ref = x_np @ y_np
    got = run_two_chip_jax_split(x_np, y_np)
    max_err = float(np.max(np.abs(got - ref)))
    # Tolerance scaled to float32 machine epsilon * sqrt(D) * ||x|| * ||y||.
    eps32 = float(np.finfo(np.float32).eps)
    tol = 20.0 * eps32 * math.sqrt(D) * float(np.max(np.abs(x_np))) * float(np.max(np.abs(y_np)))
    assert max_err <= tol, f"Sharded matmul error {max_err:.3e} exceeded tol {tol:.3e}"
    print(
        f"JAX 2-device shard_map contracting split ({B}x{D} @ {D}x{F}, fp32): "
        f"max_abs_err={max_err:.3e} (tol={tol:.3e}, devices={len(jax.devices())})"
    )

    # 5. Degenerate boundary input guards.
    for bad in [(0, 64, 64), (64, 0, 64), (64, 64, -1)]:
        try:
            matmul_roofline(*bad, TPU_V5E)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for dimensions {bad}")
    print("Boundary guards passed.")
    print("ALL EXAMPLES PASSED.")


if __name__ == "__main__":
    main()
