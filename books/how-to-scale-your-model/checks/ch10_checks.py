"""Deterministic verification suite for Austin et al., Chapter 10 (Programming TPUs in JAX).

Runs locally on Apple M3 Max arm64 using 8 virtual XLA CPU devices (no physical
Cloud TPU pod). Verifies every numerical claim, HLO collective check, book slip,
analytical TPU v5e/v5p/v6e roofline model, and Exercise 10.1 through 10.4 result.
Writes:
  - books/how-to-scale-your-model/assets/ch10-data.js (window.CH10)
  - books/how-to-scale-your-model/data/ch10-checks-2026-12-20.json
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import sys

if "--xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    existing = os.environ.get("XLA_FLAGS", "").strip()
    os.environ["XLA_FLAGS"] = (existing + " --xla_force_host_platform_device_count=8").strip()

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import jax
import jax.numpy as jnp
import jax.sharding as shd
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

import ch10_examples as ex


# Exact hardware table from Chapter 2 (book p. 19, PDF p. 20), SI decimal bytes/s.
TPU_SPECS = {
    "tpu_v5e": {
        "name": "TPU v5e",
        "bf16_flops": 1.97e14,
        "hbm_bw": 8.1e11,
        "ici_1way": 4.5e10,
        "ici_bidi": 9.0e10,
        "hbm_gb": 16,
        "wrap_multiple": 16,
        "hop_lat_s": 1.0e-6,
    },
    "tpu_v5p": {
        "name": "TPU v5p",
        "bf16_flops": 4.59e14,
        "hbm_bw": 2.8e12,
        "ici_1way": 9.0e10,
        "ici_bidi": 1.8e11,
        "hbm_gb": 96,
        "wrap_multiple": 4,
        "hop_lat_s": 1.0e-6,
    },
    "tpu_v6e": {
        "name": "TPU v6e",
        "bf16_flops": 9.20e14,
        "hbm_bw": 1.6e12,
        "ici_1way": 9.0e10,
        "ici_bidi": 1.8e11,
        "hbm_gb": 32,
        "wrap_multiple": 16,
        "hop_lat_s": 1.0e-6,
    },
}


def overlap_model(
    kind: str,
    hw: dict[str, float],
    B_local: int,
    D: int,
    F: int,
    Y: int,
    bpe: int = 2,
) -> dict[str, float]:
    """Analytical step times (seconds) for blocking jit, uni CM, bidi CM, and compute floor.

    kind:
      - 'allgather':     A[B_X, D_Y] @ W[D, F_Y]   -> Out[B_X, F_Y]
      - 'reducescatter': Tmp[B_X, F_Y] @ W[F_Y, D] -> Out[B_X, D_Y]
      - 'allreduce':     A[B_X, D_Y] @ W[D_Y, F]   -> Out[B_X, F]
      - 'mlp_block':     In[B_X, D_Y] @ W_in[D, F_Y] -> gelu -> W_out[F_Y, D] -> Out[B_X, D_Y]
    """
    C = hw["bf16_flops"]
    W1 = hw["ici_1way"]
    assert abs(hw["ici_bidi"] - 2.0 * W1) < 1e-6 * hw["ici_bidi"]
    # Both link directions help only on a wrapped axis. On an open line of Y chips the end chip receives
    # an AllGather over one link, and each direction of a middle link carries one ring's neighbour hops
    # plus the other ring's wrap-around message, so a dual ring moves no more than a single ring.
    W2 = hw["ici_bidi"] if Y % hw["wrap_multiple"] == 0 else W1

    if kind == "mlp_block":
        ag = overlap_model("allgather", hw, B_local, D, F, Y, bpe)
        rs = overlap_model("reducescatter", hw, B_local, D, F, Y, bpe)
        t_floor = ag["t_floor"] + rs["t_floor"]
        t_jit = ag["t_jit"] + rs["t_jit"]
        t_uni = ag["t_uni"] + rs["t_uni"]
        t_bidi = ag["t_bidi"] + rs["t_bidi"]
        return {
            "flops_per_chip": ag["flops_per_chip"] + rs["flops_per_chip"],
            "bytes_per_chip": ag["bytes_per_chip"] + rs["bytes_per_chip"],
            "t_floor": t_floor,
            "t_comms_uni": ag["t_comms_uni"] + rs["t_comms_uni"],
            "t_comms_bidi": ag["t_comms_bidi"] + rs["t_comms_bidi"],
            "t_jit": t_jit,
            "t_uni": t_uni,
            "t_bidi": t_bidi,
            "speedup_uni_vs_jit": t_jit / t_uni,
            "speedup_bidi_vs_jit": t_jit / t_bidi,
            "speedup_bidi_vs_uni": t_uni / t_bidi,
        }

    # Per-chip FLOPs for a single sharded matmul: always 2 * (B/X) * D * F / Y.
    flops = 2.0 * B_local * D * F / Y
    t_floor = flops / C
    t_chunk_math = t_floor / Y

    ring_frac = (Y - 1.0) / Y
    if kind == "allgather":
        # Total bytes received per chip for AllGather_Y(A[B_X, D_Y]) -> [B_X, D].
        bytes_chip = ring_frac * B_local * D * bpe
        t_comm_uni = bytes_chip / W1
        t_comm_bidi = bytes_chip / W2
        # Blocking jit: AllGather at W2 (both directions on a wrapped axis) before the matmul.
        t_jit = t_floor + t_comm_bidi
        # Unidirectional CM overlaps Y-1 chunk matmuls with Y-1 ppermutes; 1st chunk compute
        # or last chunk compute sits exposed at the boundary.
        t_uni = t_chunk_math + (Y - 1.0) * max(t_chunk_math, (B_local * (D / Y) * bpe) / W1)
        t_bidi = t_chunk_math + (Y - 1.0) * max(t_chunk_math, (B_local * (D / Y) * bpe) / W2)
    elif kind == "reducescatter":
        # Total bytes sent per chip for ReduceScatter_Y(Out[B_X, D]{U_Y}) -> Out[B_X, D_Y].
        bytes_chip = ring_frac * B_local * D * bpe
        t_comm_uni = bytes_chip / W1
        t_comm_bidi = bytes_chip / W2
        t_jit = t_floor + t_comm_bidi
        t_uni = t_chunk_math + (Y - 1.0) * max(t_chunk_math, (B_local * (D / Y) * bpe) / W1)
        t_bidi = t_chunk_math + (Y - 1.0) * max(t_chunk_math, (B_local * (D / Y) * bpe) / W2)
    elif kind == "allreduce":
        # AllReduce = ReduceScatter + AllGather = 2 * ((Y-1)/Y) * (B/X) * F * bpe.
        rs_bytes = ring_frac * B_local * F * bpe
        bytes_chip = 2.0 * rs_bytes
        t_comm_uni = bytes_chip / W1
        t_comm_bidi = bytes_chip / W2
        t_jit = t_floor + t_comm_bidi
        # Ring RS+AG: RS overlaps with all Y matmul chunks; AG phase follows RS (exposed).
        t_rs_uni = t_chunk_math + (Y - 1.0) * max(t_chunk_math, (B_local * (F / Y) * bpe) / W1)
        t_rs_bidi = t_chunk_math + (Y - 1.0) * max(t_chunk_math, (B_local * (F / Y) * bpe) / W2)
        t_uni = t_rs_uni + rs_bytes / W1
        t_bidi = t_rs_bidi + rs_bytes / W2
    else:
        raise ValueError(f"Unknown kind: {kind}")

    return {
        "flops_per_chip": flops,
        "bytes_per_chip": bytes_chip,
        "t_floor": t_floor,
        "t_comms_uni": t_comm_uni,
        "t_comms_bidi": t_comm_bidi,
        "t_jit": t_jit,
        "t_uni": t_uni,
        "t_bidi": t_bidi,
        "speedup_uni_vs_jit": t_jit / t_uni,
        "speedup_bidi_vs_jit": t_jit / t_bidi,
        "speedup_bidi_vs_uni": t_uni / t_bidi,
    }


def check_book_slips() -> dict[str, object]:
    """Verify every documented Chapter 10 book slip directly via XLA and arithmetic."""
    mesh = ex._auto_mesh((2, 2), ("X", "Y"))
    S = lambda *axes: NamedSharding(mesh, P(*axes))

    # Slip 1 (book p. 120): prose says W[D_X, F] while code uses P('Y', None) = W[D_Y, F].
    x = jnp.zeros((8, 256), dtype=jnp.bfloat16, device=S("X", "Y"))
    w_code = jnp.zeros((256, 512), dtype=jnp.bfloat16, device=S("Y", None))
    w_prose_typo = jnp.zeros((256, 512), dtype=jnp.bfloat16, device=S("X", None))

    def matmul_sq(a, w):
        return jnp.einsum("bd,df->bf", jnp.square(a), w)

    ops_code = ex._hlo_ops(
        jax.jit(matmul_sq, out_shardings=S("X", None)).lower(x, w_code).compile().as_text()
    )
    ops_typo = ex._hlo_ops(
        jax.jit(matmul_sq, out_shardings=S("X", None)).lower(x, w_prose_typo).compile().as_text()
    )
    assert ops_code["all-reduce"] == 1 and ops_code["collective-permute"] == 0 and ops_code["all-gather"] == 0
    # On a 2x2 mesh, mismatched W[D_X, F] forces GSPMD to reshard W via collective-permute before all-reduce.
    assert ops_typo["collective-permute"] >= 1 and ops_typo["all-reduce"] == 1

    # Slip 2 (book p. 124): screenshot span reads 234.826 us while prose says 244 us;
    # p. 123 screenshot reads 311.989 us while prose says 311 us; unsharded floor is 224 us.
    t_jit_img = 311.989
    t_cm_img = 234.826
    t_cm_text = 244.0
    t_floor_text = 224.0
    speedup_img = t_jit_img / t_cm_img
    speedup_text = 311.0 / t_cm_text
    overhead_cut_img = 1.0 - (t_cm_img - t_floor_text) / (t_jit_img - t_floor_text)
    overhead_cut_text = 1.0 - (t_cm_text - t_floor_text) / (311.0 - t_floor_text)
    img_vs_text_pct = (t_cm_text - t_cm_img) / t_cm_img * 100.0

    # Slip 3 (book p. 123 comment): after Y - 1 left shifts on a Y=4 ring, chip idx holds
    # shard (idx + 3) % 4, not its starting shard idx.
    Y = 4
    final_shards = [(idx + (Y - 1)) % Y for idx in range(Y)]
    assert final_shards == [3, 0, 1, 2]
    assert all(final_shards[idx] != idx for idx in range(Y))

    # Slip 4 (book pp. 119, 121, 122 API evolution): jax.shard_map promoted out of experimental,
    # and jax.make_mesh defaults to Explicit axis types in JAX 0.12.1.
    mk = jax.make_mesh((2, 2), ("X", "Y"), devices=jax.devices()[:4])
    explicit_default = all(at == shd.AxisType.Explicit for at in mk.axis_types)
    assert hasattr(jax, "shard_map")
    assert explicit_default

    return {
        "slip1_p120_ops_code": ops_code,
        "slip1_p120_ops_typo": ops_typo,
        "slip2_p124_t_jit_img_us": t_jit_img,
        "slip2_p124_t_cm_img_us": t_cm_img,
        "slip2_p124_t_cm_text_us": t_cm_text,
        "slip2_p124_t_floor_us": t_floor_text,
        "slip2_p124_speedup_img": speedup_img,
        "slip2_p124_speedup_text": speedup_text,
        "slip2_p124_overhead_cut_img_pct": overhead_cut_img * 100.0,
        "slip2_p124_overhead_cut_text_pct": overhead_cut_text * 100.0,
        "slip2_p124_discrepancy_pct": img_vs_text_pct,
        "slip3_p123_final_shards_after_3_left_shifts": final_shards,
        "slip4_jax_version": jax.__version__,
        "slip4_make_mesh_explicit_default": explicit_default,
    }


def check_backend_claims() -> dict[str, object]:
    """Claims about JAX and XLA behaviour that the page makes beyond the listings."""
    # 1. Who merges the four psums of Exercise 10.1? Turn the combiner pass off and count again.
    mesh = ex._auto_mesh((2, 4), ("X", "Y"))
    low = jax.jit(
        jax.shard_map(
            ex.collective_matmul_allreduce_tiled_psum,
            mesh=mesh,
            in_specs=(P("X", "Y"), P("Y", None)),
            out_specs=P("X", None),
            check_vma=False,
        )
    ).lower(jnp.zeros((64, 128)), jnp.zeros((128, 256)))
    n_default = ex._hlo_ops(low.compile().as_text())["all-reduce"]
    off = {"xla_disable_hlo_passes": "cpu-all-reduce-combiner"}
    n_off = ex._hlo_ops(low.compile(compiler_options=off).as_text())["all-reduce"]
    assert (n_default, n_off) == (1, 4)

    # 2. Gradient scale after psum('Y') when the local loss divides by X*Y or by X, for both check_vma values.
    mesh42 = ex._auto_mesh((4, 2), ("X", "Y"))
    k1, k2 = jax.random.split(jax.random.key(0))
    x, w = jax.random.normal(k1, (8, 16)), jax.random.normal(k2, (16, 8))
    dw_ref = jax.grad(lambda w_: 0.5 * jnp.mean((x @ w_) ** 2))(w)
    scale = {}
    for vma in (False, True):
        for div in ("X*Y", "X"):

            def local_grad(xl, wl):
                def loss(w_):
                    y = jax.lax.psum(xl @ w_, "Y")
                    d = jax.lax.axis_size("X") * (jax.lax.axis_size("Y") if div == "X*Y" else 1)
                    return 0.5 * jnp.mean(y**2) / d

                g = jax.grad(loss)(wl)
                # With check_vma=True the cotangent of the X-replicated weight is already summed over X.
                return g if vma else jax.lax.psum(g, "X")

            g = jax.shard_map(
                local_grad, mesh=mesh42, in_specs=(P("X", "Y"), P("Y", None)), out_specs=P("Y", None), check_vma=vma
            )(x, w)
            scale[f"check_vma={vma}, loss/({div})"] = float(jnp.vdot(g, dw_ref) / jnp.vdot(dw_ref, dw_ref))
    for got, want in zip(scale.values(), (1.0, 2.0, 0.5, 1.0)):
        assert abs(got - want) < 1e-5

    # 3. The widget's hand rule against compiled HLO: its six presets, and two free choices where XLA differs.
    cases = {  # mesh, In spec, W spec, Out spec, the widget's prediction
        "book_1011": ((2, 2), ("X", "Y"), ("Y", None), ("X", None), "all-reduce"),
        "book_1012": ((2, 4), ("X", "Y"), (None, "Y"), ("X", "Y"), "all-gather"),
        "megatron_down": ((2, 4), ("X", "Y"), ("Y", None), ("X", "Y"), "reduce-scatter"),
        "fsdp_up": ((4, 2), ("X", None), ("X", "Y"), ("X", "Y"), "all-gather"),
        "zero_comm": ((4, 2), ("X", None), (None, "Y"), ("X", "Y"), ""),
        "p120_slip": ((2, 2), ("X", "Y"), ("X", None), ("X", None), "collective-permute+all-reduce"),
        "free_1": ((2, 2), (None, None), ("X", None), (None, "X"), "all-gather"),
        "free_2": ((2, 2), (None, None), ("X", "Y"), (None, "Y"), "all-gather"),
    }
    rows = {}
    for name, (shape, in_s, w_s, out_s, rule) in cases.items():
        m = ex._auto_mesh(shape, ("X", "Y"))
        S = lambda s: NamedSharding(m, P(*s))
        text = (
            jax.jit(lambda a, b: a @ b, in_shardings=(S(in_s), S(w_s)), out_shardings=S(out_s))
            .lower(jax.ShapeDtypeStruct((64, 128), jnp.float32), jax.ShapeDtypeStruct((128, 256), jnp.float32))
            .compile()
            .as_text()
        )
        real = "+".join(k for k, v in ex._hlo_ops(text).items() if v and k != "dot")
        rows[name] = {"rule": rule, "xla_cpu": real, "same": set(real.split("+")) == set(rule.split("+"))}
    assert [k for k, r in rows.items() if not r["same"]] == ["megatron_down", "free_1", "free_2"]

    # 4. Who propagates shardings here, and what dtype the book's jnp.arange operands have.
    assert jax.config.jax_use_shardy_partitioner
    assert jnp.arange(4).dtype == jnp.int32
    return {"psum_all_reduces": [n_default, n_off], "grad_scale": scale, "widget_rule": rows}


def check_analytical_tables() -> dict[str, object]:
    """Compute analytical TPU v5e and v5p tables for Section 10.1.2 and Exercises 10.1-10.4."""
    # Exact overlap ridge points for TPU v5e, v5p, v6e.
    ridges = {}
    for slug, hw in TPU_SPECS.items():
        alpha_bidi = hw["bf16_flops"] / hw["ici_bidi"]
        alpha_uni = hw["bf16_flops"] / hw["ici_1way"]
        # For AllGather CM (A[B_X, D_Y] @ W[D, F_Y]): compute per chip = 2*(B/X)*D*(F/Y),
        # comm per chip = ((Y-1)/Y)*(B/X)*D*bpe. Overlap requires F/Y >= (bpe/2) * (Y-1)/Y * alpha,
        # or per-chunk (exact step overlap): 2*(B/X)*(D/Y)*(F/Y)/C >= (B/X)*(D/Y)*bpe / W
        # => F/Y >= (bpe / 2) * (C / W). For bf16 (bpe=2), F/Y >= C / W!
        ridges[slug] = {
            "name": hw["name"],
            "alpha_bidi": alpha_bidi,
            "alpha_uni": alpha_uni,
            "f_per_y_crit_bf16_bidi": alpha_bidi,
            "f_per_y_crit_bf16_uni": alpha_uni,
        }

    # Sweep Y in {2, 4, 8, 16} for TPU v5e and v5p on LLaMA-3 70B shapes (D=8192, F=28672, B/X=512).
    llama_sweep = {}
    for slug in ("tpu_v5e", "tpu_v5p"):
        hw = TPU_SPECS[slug]
        rows = []
        for Y in (2, 4, 8, 16):
            ag = overlap_model("allgather", hw, 512, 8192, 28672, Y, bpe=2)
            rs = overlap_model("reducescatter", hw, 512, 8192, 28672, Y, bpe=2)
            ar = overlap_model("allreduce", hw, 512, 8192, 28672, Y, bpe=2)
            mlp = overlap_model("mlp_block", hw, 512, 8192, 28672, Y, bpe=2)
            rows.append(
                {
                    "Y": Y,
                    "F_per_Y": 28672 // Y,
                    "ag_jit_us": ag["t_jit"] * 1e6,
                    "ag_uni_us": ag["t_uni"] * 1e6,
                    "ag_bidi_us": ag["t_bidi"] * 1e6,
                    "ag_floor_us": ag["t_floor"] * 1e6,
                    "rs_jit_us": rs["t_jit"] * 1e6,
                    "rs_uni_us": rs["t_uni"] * 1e6,
                    "rs_bidi_us": rs["t_bidi"] * 1e6,
                    "ar_jit_us": ar["t_jit"] * 1e6,
                    "ar_uni_us": ar["t_uni"] * 1e6,
                    "ar_bidi_us": ar["t_bidi"] * 1e6,
                    "mlp_jit_us": mlp["t_jit"] * 1e6,
                    "mlp_uni_us": mlp["t_uni"] * 1e6,
                    "mlp_bidi_us": mlp["t_bidi"] * 1e6,
                    "mlp_floor_us": mlp["t_floor"] * 1e6,
                    "mlp_speedup_uni": mlp["speedup_uni_vs_jit"],
                    "mlp_speedup_bidi": mlp["speedup_bidi_vs_jit"],
                    "mlp_bidi_vs_uni": mlp["speedup_bidi_vs_uni"],
                }
            )
        llama_sweep[slug] = rows

    # Book p. 122 concrete dimensions: B=1024, D=2048, F=8192 on mesh (2, 4) -> B/X = 512, Y = 4.
    book_p122_v5e_bf16 = {
        k: overlap_model(k, TPU_SPECS["tpu_v5e"], 512, 2048, 8192, 4, bpe=2)
        for k in ("allgather", "reducescatter", "allreduce", "mlp_block")
    }
    book_p122_v5p_bf16 = {
        k: overlap_model(k, TPU_SPECS["tpu_v5p"], 512, 2048, 8192, 4, bpe=2)
        for k in ("allgather", "reducescatter", "allreduce", "mlp_block")
    }

    # Verify analytical invariant: per-chunk overlap condition F/Y >= C / W_bidi (bf16).
    # At F/Y = alpha_bidi, chunk math time equals bidirectional chunk comm time exactly.
    v5p = TPU_SPECS["tpu_v5p"]
    alpha_v5p = v5p["bf16_flops"] / v5p["ici_bidi"]
    m_at_ridge = overlap_model("allgather", v5p, 512, 8192, int(round(4 * alpha_v5p)), 4, bpe=2)
    chunk_math = m_at_ridge["t_floor"] / 4.0
    chunk_comm_bidi = (512 * (8192 / 4.0) * 2.0) / v5p["ici_bidi"]
    assert abs(chunk_math - chunk_comm_bidi) / chunk_math < 5e-4

    # Bidirectional halves communication time on a wrapped axis (v5p, Y = 4) and not on an open one (v5e, Y = 4).
    for slug, gain in (("tpu_v5e", 1.0), ("tpu_v5p", 2.0)):
        for kind in ("allgather", "reducescatter", "allreduce", "mlp_block"):
            m = overlap_model(kind, TPU_SPECS[slug], 512, 2048, 8192, 4, bpe=2)
            assert abs(m["t_comms_uni"] / m["t_comms_bidi"] - gain) < 1e-12

    # Exercise 10.1, Route A if its K = 4 psums stayed separate: tile t's AllReduce overlaps tile t+1's matmul.
    ar = book_p122_v5p_bf16["allreduce"]
    tile_math, tile_comm = ar["t_floor"] / 4.0, ar["t_comms_bidi"] / 4.0
    t_tiled = tile_math + 3.0 * max(tile_math, tile_comm) + tile_comm
    ar4 = overlap_model("allreduce", TPU_SPECS["tpu_v5p"], 512, 8 * 8192, 8192, 4, bpe=2)
    tm4, tc4 = ar4["t_floor"] / 4.0, ar4["t_comms_bidi"] / 4.0
    assert tm4 > tc4  # deep D: three of the four tile AllReduces are hidden, against half for ring RS + AG
    hidden_tiled = 1.0 - (tm4 + 3.0 * max(tm4, tc4) + tc4 - ar4["t_floor"]) / ar4["t_comms_bidi"]
    hidden_ring = 1.0 - (ar4["t_bidi"] - ar4["t_floor"]) / ar4["t_comms_bidi"]
    assert abs(hidden_tiled - 0.75) < 1e-9 and abs(hidden_ring - 0.5) < 1e-9

    return {
        "ex10_1_tiled": {"p122_v5p_us": t_tiled * 1e6, "hidden_tiled": hidden_tiled, "hidden_ring": hidden_ring},
        "ridges": ridges,
        "llama_sweep": llama_sweep,
        "book_p122_v5e_bf16": book_p122_v5e_bf16,
        "book_p122_v5p_bf16": book_p122_v5p_bf16,
    }


def main() -> None:
    eps_f32 = float(np.finfo(np.float32).eps)
    eps_bf16 = 2.0**-7  # 7-bit significand machine epsilon = 7.8125e-3

    r_jit = ex.run_jit_matmul_hlo()
    r_slice = ex.run_shard_map_slice()
    r_ag = ex.run_collective_matmul_ag()
    r_fsdp = ex.run_fsdp_tp_parity()
    r_ex = ex.run_all_exercises()
    r_slips = check_book_slips()
    r_ana = check_analytical_tables()
    r_back = check_backend_claims()

    # Tight machine-epsilon-scaled tolerances (never arbitrary max(1.0, ...) floors).
    assert r_jit["has_spmd_all_reduce"]
    assert r_jit["ops"]["all-reduce"] == 1 and r_jit["ops"]["all-gather"] == 0
    assert r_jit["ops_tp"]["all-reduce"] == 1 and r_jit["ops_tp"]["all-gather"] == 0
    assert r_jit["ops_rep"]["all-reduce"] == 1 and r_jit["ops_rep"]["all-gather"] == 1
    assert r_jit["rel_err"] < 2.0 * eps_bf16
    assert r_jit["mlp_max_diff"] < 100.0 * eps_f32

    assert r_slice["max_abs_err"] == 0.0
    assert r_slice["out_values"] == [224.0, 225.0, 226.0, 227.0]

    assert r_ag["int_exact_equal"] is True
    assert r_ag["rel_err"] < 100.0 * eps_f32
    assert r_ag["hlo_cm"]["collective-permute"] == 3 and r_ag["hlo_cm"]["all-gather"] == 0
    assert r_ag["hlo_jit"]["all-gather"] >= 1

    for k in ("jit_dx_rel", "jit_dwin_rel", "jit_dwout_rel", "sm_dx_rel", "sm_dwin_rel", "sm_dwout_rel"):
        assert r_fsdp[k] < 100.0 * eps_f32
    assert r_fsdp["a2a_max_err"] == 0.0

    # Exercise 10.1 checks
    assert r_ex["ex10_1"]["tiled_rel_err"] < 100.0 * eps_f32
    assert r_ex["ex10_1"]["ring_rel_err"] < 100.0 * eps_f32
    assert r_ex["ex10_1"]["hlo_tiled"]["all-reduce"] == 1  # XLA AllReduceCombiner coalesces 4 psums
    assert r_ex["ex10_1"]["hlo_ring"]["collective-permute"] == 6
    assert r_ex["ex10_1"]["hlo_ring"]["all-reduce"] == 0

    # Exercise 10.2 checks
    assert r_ex["ex10_2"]["rel_err"] < 100.0 * eps_f32
    assert r_ex["ex10_2"]["hlo"]["collective-permute"] == 3
    assert r_ex["ex10_2"]["hlo"]["reduce-scatter"] == 0
    assert r_ex["ex10_2"]["hlo"]["all-reduce"] == 0

    # Exercise 10.3 checks
    assert r_ex["ex10_3"]["fwd_rel_err"] < 100.0 * eps_f32
    assert r_ex["ex10_3"]["dx_rel_err"] < 100.0 * eps_f32
    assert r_ex["ex10_3"]["dwi_rel_err"] < 100.0 * eps_f32
    assert r_ex["ex10_3"]["dwo_rel_err"] < 100.0 * eps_f32
    assert r_ex["ex10_3"]["hlo_fwd"]["collective-permute"] == 6

    # Exercise 10.4 checks
    assert r_ex["ex10_4"]["rs_bidi_rel_err"] < 100.0 * eps_f32
    assert r_ex["ex10_4"]["ar_bidi_rel_err"] < 100.0 * eps_f32
    assert r_ex["ex10_4"]["hlo_rs_bidi"]["collective-permute"] == 6
    assert r_ex["ex10_4"]["hlo_ar_bidi"]["collective-permute"] == 12

    payload = {
        "env": {
            "jax_version": jax.__version__,
            "device_count": len(jax.devices()),
            "platform": jax.devices()[0].platform,
            "host": "Apple M3 Max arm64 (8 virtual XLA CPU devices, no physical TPU slice)",
        },
        "tpu_specs": TPU_SPECS,
        "jit_matmul_hlo": {
            "in_local": list(r_jit["in_local"]),
            "w_local": list(r_jit["w_local"]),
            "out_local": list(r_jit["out_local"]),
            "ops": r_jit["ops"],
            "has_spmd_all_reduce": r_jit["has_spmd_all_reduce"],
            "rel_err": r_jit["rel_err"],
            "ops_tp": r_jit["ops_tp"],
            "ops_rep": r_jit["ops_rep"],
            "mlp_max_diff": r_jit["mlp_max_diff"],
        },
        "shard_map_slice": {
            "local_shape": list(r_slice["local_shape"]),
            "out_shape": list(r_slice["out_shape"]),
            "out_values": r_slice["out_values"],
            "max_abs_err": r_slice["max_abs_err"],
        },
        "collective_matmul_ag": r_ag,
        "fsdp_tp_parity": r_fsdp,
        "exercises": r_ex,
        "book_slips": r_slips,
        "analytical": r_ana,
        "backend_claims": r_back,
    }

    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    json_path = data_dir / "ch10-checks-2026-12-20.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    js_path = ROOT / "assets" / "ch10-data.js"
    js_header = (
        "/* Generated by checks/ch10_checks.py on 2026-12-20. Do not edit by hand.\n"
        " * Verified on Apple M3 Max arm64 with JAX 0.12.1 (8 virtual XLA CPU devices).\n"
        " */\n"
    )
    js_path.write_text(
        js_header + "window.CH10 = " + json.dumps(payload, indent=2) + ";\n",
        encoding="utf-8",
    )

    print("=" * 72)
    print(f"CH10 CHECKS SUMMARY ({payload['env']['host']}, JAX {payload['env']['jax_version']})")
    print("=" * 72)
    print(
        f"1. 10.1.1 jax.jit matmul_square: local In={r_jit['in_local']} W={r_jit['w_local']} "
        f"Out={r_jit['out_local']} | all-reduce={r_jit['ops']['all-reduce']} spmd={r_jit['has_spmd_all_reduce']} "
        f"| bf16 rel_err={r_jit['rel_err']:.3e} (< {2*eps_bf16:.3e})"
    )
    print(
        f"2. 10.1.1 with_sharding_constraint: TP all-gather={r_jit['ops_tp']['all-gather']} "
        f"vs Rep all-gather={r_jit['ops_rep']['all-gather']} | max_diff={r_jit['mlp_max_diff']:.3e}"
    )
    print(
        f"3. 10.1.2 shard_map slice_and_average: values={r_slice['out_values']} "
        f"max_abs_err={r_slice['max_abs_err']:.3e}"
    )
    print(
        f"4. 10.1.2 AllGather CM: int_exact={r_ag['int_exact_equal']} rel_err={r_ag['rel_err']:.3e} "
        f"| CM ppermutes={r_ag['hlo_cm']['collective-permute']} all-gather={r_ag['hlo_cm']['all-gather']} "
        f"| JIT all-gather={r_ag['hlo_jit']['all-gather']}"
    )
    print(
        f"5. 10.1.2 4x2 FSDP+TP parity: loss={r_fsdp['loss_ref']:.6f} "
        f"max_grad_rel(jit)={max(r_fsdp['jit_dx_rel'], r_fsdp['jit_dwin_rel'], r_fsdp['jit_dwout_rel']):.3e} "
        f"max_grad_rel(sm)={max(r_fsdp['sm_dx_rel'], r_fsdp['sm_dwin_rel'], r_fsdp['sm_dwout_rel']):.3e} "
        f"a2a_err={r_fsdp['a2a_max_err']:.3e}"
    )
    print(
        f"6. Ex 10.1 AllReduce CM: tiled_rel={r_ex['ex10_1']['tiled_rel_err']:.3e} "
        f"(HLO all-reduce={r_ex['ex10_1']['hlo_tiled']['all-reduce']}) "
        f"| ring_rel={r_ex['ex10_1']['ring_rel_err']:.3e} "
        f"(HLO ppermutes={r_ex['ex10_1']['hlo_ring']['collective-permute']})"
    )
    print(
        f"7. Ex 10.2 ReduceScatter CM: rel_err={r_ex['ex10_2']['rel_err']:.3e} "
        f"(HLO ppermutes={r_ex['ex10_2']['hlo']['collective-permute']}, "
        f"reduce-scatter={r_ex['ex10_2']['hlo']['reduce-scatter']})"
    )
    print(
        f"8. Ex 10.3 Transformer MLP: fwd_rel={r_ex['ex10_3']['fwd_rel_err']:.3e} "
        f"max_grad_rel={max(r_ex['ex10_3']['dx_rel_err'], r_ex['ex10_3']['dwi_rel_err'], r_ex['ex10_3']['dwo_rel_err']):.3e} "
        f"(HLO ppermutes={r_ex['ex10_3']['hlo_fwd']['collective-permute']})"
    )
    print(
        f"9. Ex 10.4 Bidirectional CM: RS_bidi_rel={r_ex['ex10_4']['rs_bidi_rel_err']:.3e} "
        f"(ppermutes={r_ex['ex10_4']['hlo_rs_bidi']['collective-permute']}) "
        f"| AR_bidi_rel={r_ex['ex10_4']['ar_bidi_rel_err']:.3e} "
        f"(ppermutes={r_ex['ex10_4']['hlo_ar_bidi']['collective-permute']})"
    )
    print(
        f"10. Book slips verified: p.120 W[D_X,F] inserts collective-permute={r_slips['slip1_p120_ops_typo']['collective-permute']} "
        f"+ all-reduce={r_slips['slip1_p120_ops_typo']['all-reduce']} (vs code W[D_Y,F]: 0 permutes, 1 all-reduce); "
        f"p.124 img={r_slips['slip2_p124_t_cm_img_us']:.3f}us vs text={r_slips['slip2_p124_t_cm_text_us']:.1f}us "
        f"(speedup {r_slips['slip2_p124_speedup_img']:.3f}x vs {r_slips['slip2_p124_speedup_text']:.3f}x, "
        f"overhead cut {r_slips['slip2_p124_overhead_cut_img_pct']:.1f}% vs {r_slips['slip2_p124_overhead_cut_text_pct']:.1f}%); "
        f"p.123 final shards={r_slips['slip3_p123_final_shards_after_3_left_shifts']}; "
        f"make_mesh explicit_default={r_slips['slip4_make_mesh_explicit_default']}"
    )
    print(
        f"11. Ex 10.1 psums left after compile: {r_back['psum_all_reduces'][0]} by default, "
        f"{r_back['psum_all_reduces'][1]} with cpu-all-reduce-combiner off"
    )
    print("12. dW scale after psum('Y'): " + "; ".join(f"{k}: {v:.3f}" for k, v in r_back["grad_scale"].items()))
    for name, r in r_back["widget_rule"].items():
        print(f"13. widget rule {name}: rule={r['rule'] or 'none'} | XLA CPU={r['xla_cpu'] or 'none'}")
    print("\nBidirectional rates need a wrapped axis: Y a multiple of 4 on v5p, Y = 16 on v5e and v6e.")
    print("\nAnalytical TPU v5e/v5p overlap ridges (bf16, F/Y threshold for full chunk overlap):")
    for slug in ("tpu_v5e", "tpu_v5p", "tpu_v6e"):
        rg = r_ana["ridges"][slug]
        print(
            f"  {rg['name']:7s}: bidi alpha = {rg['alpha_bidi']:7.1f} (F/Y >= {rg['f_per_y_crit_bf16_bidi']:.0f}) | "
            f"uni alpha = {rg['alpha_uni']:7.1f} (F/Y >= {rg['f_per_y_crit_bf16_uni']:.0f})"
        )
    print("\nAnalytical Book p.122 shapes (B/X=512, D=2048, F=8192, Y=4, bf16):")
    for label, grp in (("TPU v5e", r_ana["book_p122_v5e_bf16"]), ("TPU v5p", r_ana["book_p122_v5p_bf16"])):
        m = grp["mlp_block"]
        ag = grp["allgather"]
        ar = grp["allreduce"]
        print(
            f"  {label} AG-CM: floor={ag['t_floor']*1e6:.2f}us jit={ag['t_jit']*1e6:.2f}us "
            f"uni={ag['t_uni']*1e6:.2f}us bidi={ag['t_bidi']*1e6:.2f}us "
            f"(bidi/jit={ag['speedup_bidi_vs_jit']:.3f}x, bidi/uni={ag['speedup_bidi_vs_uni']:.3f}x)"
        )
        print(
            f"  {label} AR-CM: floor={ar['t_floor']*1e6:.2f}us jit={ar['t_jit']*1e6:.2f}us "
            f"uni={ar['t_uni']*1e6:.2f}us bidi={ar['t_bidi']*1e6:.2f}us "
            f"(bidi/jit={ar['speedup_bidi_vs_jit']:.3f}x, bidi/uni={ar['speedup_bidi_vs_uni']:.3f}x)"
        )
        print(
            f"  {label} MLP  : floor={m['t_floor']*1e6:.2f}us jit={m['t_jit']*1e6:.2f}us "
            f"uni={m['t_uni']*1e6:.2f}us bidi={m['t_bidi']*1e6:.2f}us "
            f"(bidi/jit={m['speedup_bidi_vs_jit']:.3f}x, bidi/uni={m['speedup_bidi_vs_uni']:.3f}x)"
        )
    t = r_ana["ex10_1_tiled"]
    print(
        f"  TPU v5p AR with 4 separate tile psums: {t['p122_v5p_us']:.2f}us; with 8x deeper D the tiles hide "
        f"{t['hidden_tiled']:.0%} of the AllReduce and ring RS+AG hides {t['hidden_ring']:.0%}"
    )
    print("\nAnalytical LLaMA-3 70B MLP block sweep (B/X=512, D=8192, F=28672, bf16, TPU v5p):")
    for row in r_ana["llama_sweep"]["tpu_v5p"]:
        print(
            f"  Y={row['Y']:2d} (F/Y={row['F_per_Y']:5d}): floor={row['mlp_floor_us']:6.1f}us "
            f"jit={row['mlp_jit_us']:6.1f}us uni={row['mlp_uni_us']:6.1f}us bidi={row['mlp_bidi_us']:6.1f}us "
            f"| bidi/jit={row['mlp_speedup_bidi']:.3f}x bidi/uni={row['mlp_bidi_vs_uni']:.3f}x"
        )
    print("\nALL CH10 CHECKS PASSED.")


if __name__ == "__main__":
    main()
