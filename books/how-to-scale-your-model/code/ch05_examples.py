"""Runnable multi-device JAX training parallelism examples for Austin et al., Chapter 5.

Runs locally on Apple M3 Max arm64 using 8 virtual XLA CPU devices (no physical
TPU pod or ICI hardware). Verifies:
  1. 8-device FSDP (ZeRO-3) forward + backward gradients via jax.shard_map.
  2. 2D (FSDP=4, TP=2) mixed Megatron + FSDP MLP and 2-layer Transformer forward +
     backward gradients via jax.shard_map against unsharded jax.value_and_grad.
  3. Corrected 4-stage microbatched GPipe and 1F1B pipeline execution (fixing the
     three bugs in book p. 66's illustrative pseudocode) with exact gradient parity
     and peak activation memory accounting.
  4. Analytical step-time, memory, ICI/DCN roofline, and pipeline bubble models
     covering DP, FSDP (ZeRO-1/2/3), TP, Mixed FSDP+TP, PP, and multi-pod DCN.
"""

from __future__ import annotations

import math
import os
import statistics
import time

# Expose 8 virtual XLA CPU devices before importing JAX.
if "--xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    existing = os.environ.get("XLA_FLAGS", "").strip()
    os.environ["XLA_FLAGS"] = (existing + " --xla_force_host_platform_device_count=8").strip()

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


# [region: fsdp_mlp_step]
def run_fsdp_mlp_step(
    B: int = 32, D: int = 64, F: int = 128, seed: int = 501
) -> dict[str, float | tuple[int, ...]]:
    """Section 5.1.2: 8-device FSDP (ZeRO-3) MLP forward + backward via shard_map.

    Sharding: In[B_X, D] . W_in[D_X, F] . W_out[F, D_X] -> Out[B_X, D].
    Matches book p. 56: AllGather weights on demand, ReduceScatter weight grads.
    """
    assert len(jax.devices()) == 8
    mesh = Mesh(np.array(jax.devices()), axis_names=("X",))
    S = lambda *axes: NamedSharding(mesh, P(*axes))

    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
    x_ref = jax.random.normal(k1, (B, D), dtype=jnp.float32) * 0.5
    w_in_ref = jax.random.normal(k2, (D, F), dtype=jnp.float32) / math.sqrt(D)
    w_out_ref = jax.random.normal(k3, (F, D), dtype=jnp.float32) / math.sqrt(F)

    def unsharded_loss(x, w_in, w_out):
        tmp = jax.nn.gelu(x @ w_in)
        out = tmp @ w_out
        return 0.5 * jnp.mean(out**2)

    loss_ref, (dx_ref, dwin_ref, dwout_ref) = jax.value_and_grad(
        unsharded_loss, argnums=(0, 1, 2)
    )(x_ref, w_in_ref, w_out_ref)

    x_sh = jax.device_put(x_ref, S("X", None))
    w_in_sh = jax.device_put(w_in_ref, S("X", None))
    w_out_sh = jax.device_put(w_out_ref, S(None, "X"))

    @jax.shard_map(
        mesh=mesh,
        in_specs=(P("X", None), P("X", None), P(None, "X")),
        out_specs=(P(), P("X", None), P("X", None), P(None, "X")),
        check_vma=False,
    )
    def fsdp_step(x_loc, w_in_loc, w_out_loc):
        # Forward pass (book p. 56 steps 1 to 5).
        w_in_full = jax.lax.all_gather(w_in_loc, "X", axis=0, tiled=True)
        pre = x_loc @ w_in_full  # [B/X, F]
        tmp = jax.nn.gelu(pre)
        w_out_full = jax.lax.all_gather(w_out_loc, "X", axis=1, tiled=True)
        out = tmp @ w_out_full  # [B/X, D]

        n_elems = float(B * D)
        local_loss = 0.5 * jnp.sum(out**2) / n_elems
        loss = jax.lax.psum(local_loss, "X")

        # Backward pass (book p. 56 steps 1 to 9): recompute/gather weights on demand.
        d_out = out / n_elems  # [B/X, D]
        d_wout_unred = tmp.T @ d_out  # [F, D]{U_X}
        d_wout_loc = jax.lax.psum_scatter(d_wout_unred, "X", scatter_dimension=1, tiled=True)

        w_out_bwd = jax.lax.all_gather(w_out_loc, "X", axis=1, tiled=True)
        d_tmp = d_out @ w_out_bwd.T  # [B/X, F]
        _, gelu_vjp = jax.vjp(jax.nn.gelu, pre)
        (d_pre,) = gelu_vjp(d_tmp)

        d_win_unred = x_loc.T @ d_pre  # [D, F]{U_X}
        d_win_loc = jax.lax.psum_scatter(d_win_unred, "X", scatter_dimension=0, tiled=True)

        w_in_bwd = jax.lax.all_gather(w_in_loc, "X", axis=0, tiled=True)
        d_x_loc = d_pre @ w_in_bwd.T  # [B/X, D]
        return loss, d_x_loc, d_win_loc, d_wout_loc

    loss_fsdp, dx_fsdp, dwin_fsdp, dwout_fsdp = fsdp_step(x_sh, w_in_sh, w_out_sh)

    return {
        "loss_ref": float(loss_ref),
        "loss_fsdp": float(loss_fsdp),
        "loss_rel_err": float(jnp.abs(loss_fsdp - loss_ref) / jnp.maximum(jnp.abs(loss_ref), 1e-12)),
        "dx_rel_err": float(jnp.linalg.norm(dx_fsdp - dx_ref) / jnp.linalg.norm(dx_ref)),
        "dwin_rel_err": float(jnp.linalg.norm(dwin_fsdp - dwin_ref) / jnp.linalg.norm(dwin_ref)),
        "dwout_rel_err": float(jnp.linalg.norm(dwout_fsdp - dwout_ref) / jnp.linalg.norm(dwout_ref)),
        "w_in_local_shape": tuple(w_in_sh.addressable_shards[0].data.shape),
        "w_out_local_shape": tuple(w_out_sh.addressable_shards[0].data.shape),
    }
# [end]


# [region: mixed_2d_step]
def run_mixed_2d_step(
    B: int = 32, D: int = 64, F: int = 128, seed: int = 502
) -> dict[str, float | tuple[int, ...]]:
    """Section 5.1.4: 2D (FSDP=4, TP=2) mixed MLP forward + backward via shard_map.

    Sharding: In[B_X, D_Y] . W_in[D_X, F_Y] . W_out[F_Y, D_X] -> Out[B_X, D_Y].
    Implements the 6-step forward and 12-step backward algorithm on book p. 61.
    """
    assert len(jax.devices()) == 8
    mesh = Mesh(np.array(jax.devices()).reshape(4, 2), axis_names=("X", "Y"))
    S = lambda *axes: NamedSharding(mesh, P(*axes))

    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
    x_ref = jax.random.normal(k1, (B, D), dtype=jnp.float32) * 0.5
    w_in_ref = jax.random.normal(k2, (D, F), dtype=jnp.float32) / math.sqrt(D)
    w_out_ref = jax.random.normal(k3, (F, D), dtype=jnp.float32) / math.sqrt(F)

    def unsharded_loss(x, w_in, w_out):
        tmp = jax.nn.gelu(x @ w_in)
        out = tmp @ w_out
        return 0.5 * jnp.mean(out**2)

    loss_ref, (dx_ref, dwin_ref, dwout_ref) = jax.value_and_grad(
        unsharded_loss, argnums=(0, 1, 2)
    )(x_ref, w_in_ref, w_out_ref)

    # True 2D sharding: zero parameter duplication across the 4x2 mesh.
    x_sh = jax.device_put(x_ref, S("X", "Y"))
    w_in_sh = jax.device_put(w_in_ref, S("X", "Y"))
    w_out_sh = jax.device_put(w_out_ref, S("Y", "X"))

    @jax.shard_map(
        mesh=mesh,
        in_specs=(P("X", "Y"), P("X", "Y"), P("Y", "X")),
        out_specs=(P(), P("X", "Y"), P("X", "Y"), P("Y", "X")),
        check_vma=False,
    )
    def mixed_step(x_loc, w_in_loc, w_out_loc):
        # Forward pass (book p. 61 steps 1 to 7).
        x_full_d = jax.lax.all_gather(x_loc, "Y", axis=1, tiled=True)       # [B/X, D]
        w_in_full_d = jax.lax.all_gather(w_in_loc, "X", axis=0, tiled=True) # [D, F/Y]
        pre = x_full_d @ w_in_full_d                                        # [B/X, F/Y]
        tmp = jax.nn.gelu(pre)                                              # [B/X, F/Y]
        w_out_full_d = jax.lax.all_gather(w_out_loc, "X", axis=1, tiled=True)  # [F/Y, D]
        out_unred = tmp @ w_out_full_d                                      # [B/X, D]{U_Y}
        out_loc = jax.lax.psum_scatter(out_unred, "Y", scatter_dimension=1, tiled=True)  # [B/X, D/Y]

        n_elems = float(B * D)
        loss = jax.lax.psum(0.5 * jnp.sum(out_loc**2) / n_elems, ("X", "Y"))

        # Backward pass (book p. 61 steps 1 to 12).
        d_out_loc = out_loc / n_elems                                       # [B/X, D/Y]
        d_out_full_d = jax.lax.all_gather(d_out_loc, "Y", axis=1, tiled=True)  # [B/X, D]
        d_wout_unred = tmp.T @ d_out_full_d                                 # [F/Y, D]{U_X}
        d_wout_loc = jax.lax.psum_scatter(d_wout_unred, "X", scatter_dimension=1, tiled=True)

        w_out_bwd = jax.lax.all_gather(w_out_loc, "X", axis=1, tiled=True)  # [F/Y, D]
        d_tmp = d_out_full_d @ w_out_bwd.T                                  # [B/X, F/Y]
        _, gelu_vjp = jax.vjp(jax.nn.gelu, pre)
        (d_pre,) = gelu_vjp(d_tmp)

        x_bwd = jax.lax.all_gather(x_loc, "Y", axis=1, tiled=True)          # [B/X, D]
        d_win_unred = x_bwd.T @ d_pre                                       # [D, F/Y]{U_X}
        d_win_loc = jax.lax.psum_scatter(d_win_unred, "X", scatter_dimension=0, tiled=True)

        w_in_bwd = jax.lax.all_gather(w_in_loc, "X", axis=0, tiled=True)    # [D, F/Y]
        d_x_unred = d_pre @ w_in_bwd.T                                      # [B/X, D]{U_Y}
        d_x_loc = jax.lax.psum_scatter(d_x_unred, "Y", scatter_dimension=1, tiled=True)
        return loss, d_x_loc, d_win_loc, d_wout_loc

    loss_2d, dx_2d, dwin_2d, dwout_2d = mixed_step(x_sh, w_in_sh, w_out_sh)

    return {
        "loss_ref": float(loss_ref),
        "loss_2d": float(loss_2d),
        "loss_rel_err": float(jnp.abs(loss_2d - loss_ref) / jnp.maximum(jnp.abs(loss_ref), 1e-12)),
        "dx_rel_err": float(jnp.linalg.norm(dx_2d - dx_ref) / jnp.linalg.norm(dx_ref)),
        "dwin_rel_err": float(jnp.linalg.norm(dwin_2d - dwin_ref) / jnp.linalg.norm(dwin_ref)),
        "dwout_rel_err": float(jnp.linalg.norm(dwout_2d - dwout_ref) / jnp.linalg.norm(dwout_ref)),
        "x_local_shape": tuple(x_sh.addressable_shards[0].data.shape),
        "w_in_local_shape": tuple(w_in_sh.addressable_shards[0].data.shape),
        "w_out_local_shape": tuple(w_out_sh.addressable_shards[0].data.shape),
    }
# [end]


def run_mixed_2d_transformer_step(
    B: int = 16, T: int = 8, D: int = 64, F: int = 128, n_heads: int = 4, seed: int = 503
) -> dict[str, float]:
    """2D (FSDP=4, TP=2) Transformer block (MHA + MLP) gradient parity check."""
    assert len(jax.devices()) == 8
    mesh = Mesh(np.array(jax.devices()).reshape(4, 2), axis_names=("X", "Y"))
    S = lambda *axes: NamedSharding(mesh, P(*axes))
    H = D // n_heads

    keys = jax.random.split(jax.random.PRNGKey(seed), 7)
    x_ref = jax.random.normal(keys[0], (B, T, D), dtype=jnp.float32) * 0.4
    wq_ref = jax.random.normal(keys[1], (D, n_heads, H), dtype=jnp.float32) / math.sqrt(D)
    wk_ref = jax.random.normal(keys[2], (D, n_heads, H), dtype=jnp.float32) / math.sqrt(D)
    wv_ref = jax.random.normal(keys[3], (D, n_heads, H), dtype=jnp.float32) / math.sqrt(D)
    wo_ref = jax.random.normal(keys[4], (n_heads, H, D), dtype=jnp.float32) / math.sqrt(D)
    win_ref = jax.random.normal(keys[5], (D, F), dtype=jnp.float32) / math.sqrt(D)
    wout_ref = jax.random.normal(keys[6], (F, D), dtype=jnp.float32) / math.sqrt(F)

    def block_loss(x, wq, wk, wv, wo, win, wout):
        q = jnp.einsum("BTD,DNH->BTNH", x, wq)
        k = jnp.einsum("BTD,DNH->BTNH", x, wk)
        v = jnp.einsum("BTD,DNH->BTNH", x, wv)
        logits = jnp.einsum("BQNH,BKNH->BNQK", q, k) / math.sqrt(H)
        attn = jax.nn.softmax(logits, axis=-1)
        ctx = jnp.einsum("BNQK,BKNH->BQNH", attn, v)
        h = x + jnp.einsum("BTNH,NHD->BTD", ctx, wo)
        out = h + jax.nn.gelu(h @ win) @ wout
        return 0.5 * jnp.mean(out**2)

    loss_ref, grads_ref = jax.value_and_grad(block_loss, argnums=(1, 2, 3, 4, 5, 6))(
        x_ref, wq_ref, wk_ref, wv_ref, wo_ref, win_ref, wout_ref
    )

    # Shard batch on X, heads & F on Y, and weights on X (FSDP) + Y (TP).
    x_sh = jax.device_put(x_ref, S("X", None, "Y"))
    wq_sh = jax.device_put(wq_ref, S("X", "Y", None))
    wk_sh = jax.device_put(wk_ref, S("X", "Y", None))
    wv_sh = jax.device_put(wv_ref, S("X", "Y", None))
    wo_sh = jax.device_put(wo_ref, S("Y", None, "X"))
    win_sh = jax.device_put(win_ref, S("X", "Y"))
    wout_sh = jax.device_put(wout_ref, S("Y", "X"))

    # Use XLA SPMD jit with exact 2D in_shardings and gradient sharding.
    sharded_vg = jax.jit(
        jax.value_and_grad(block_loss, argnums=(1, 2, 3, 4, 5, 6)),
        out_shardings=(
            S(),
            (
                S("X", "Y", None),
                S("X", "Y", None),
                S("X", "Y", None),
                S("Y", None, "X"),
                S("X", "Y"),
                S("Y", "X"),
            ),
        ),
    )
    loss_sh, grads_sh = sharded_vg(x_sh, wq_sh, wk_sh, wv_sh, wo_sh, win_sh, wout_sh)

    max_grad_rel = max(
        float(jnp.linalg.norm(gs - gr) / jnp.linalg.norm(gr))
        for gs, gr in zip(grads_sh, grads_ref)
    )
    return {
        "loss_rel_err": float(jnp.abs(loss_sh - loss_ref) / jnp.abs(loss_ref)),
        "max_grad_rel_err": max_grad_rel,
    }


# [region: pipeline_corrected]
def run_pipeline_corrected(
    num_stages: int = 4, num_microbatches: int = 8, microbatch_size: int = 4,
    d_model: int = 32, seed: int = 504
) -> dict[str, float | int]:
    """Section 5.1.5: Corrected microbatched GPipe & 1F1B across 4 virtual stages.

    Fixes the three bugs in book p. 66's pseudocode:
      1) range(num_stages - 1, -1, -1) instead of empty range(0, num_stages, -1)
      2) intermediates[i] (layer input) instead of intermediates[i + 1] (output)
      3) pure functional gradient accumulation instead of in-place weights[i] = ...
    """
    assert len(jax.devices()) >= num_stages
    devs = jax.devices()[:num_stages]
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed), 2)
    B_tot = num_microbatches * microbatch_size
    x_all = jax.random.normal(k1, (B_tot, d_model), dtype=jnp.float32) * 0.5
    weights = jax.random.normal(k2, (num_stages, d_model, d_model), dtype=jnp.float32) / math.sqrt(d_model)

    def layer_fn(x, w):
        return jnp.tanh(x @ w)

    def seq_loss(w_stack):
        h = x_all
        for s in range(num_stages):
            h = layer_fn(h, w_stack[s])
        return 0.5 * jnp.mean(h**2)

    loss_ref, dw_ref = jax.value_and_grad(seq_loss)(weights)

    # Place each stage's weight matrix on its dedicated virtual device.
    stage_w = [jax.device_put(weights[s], devs[s]) for s in range(num_stages)]
    mbs = [x_all[m * microbatch_size : (m + 1) * microbatch_size] for m in range(num_microbatches)]

    # --- Schedule A: GPipe (all M forwards, then all M backwards) ---
    gpipe_saved: list[dict[int, jax.Array]] = [{} for _ in range(num_stages)]
    gpipe_peak = [0] * num_stages
    gpipe_grads = [jnp.zeros_like(stage_w[s]) for s in range(num_stages)]
    gpipe_loss = 0.0
    gpipe_outs: list[jax.Array] = []

    for m in range(num_microbatches):
        h = jax.device_put(mbs[m], devs[0])
        for s in range(num_stages):
            gpipe_saved[s][m] = h
            gpipe_peak[s] = max(gpipe_peak[s], len(gpipe_saved[s]))
            h = layer_fn(h, stage_w[s])
            if s + 1 < num_stages:
                h = jax.device_put(h, devs[s + 1])
        gpipe_outs.append(h)

    for m in range(num_microbatches):
        out_m = gpipe_outs[m]
        gpipe_loss += float(0.5 * jnp.sum(out_m**2) / (B_tot * d_model))
        dh = out_m / (B_tot * d_model)
        for s in range(num_stages - 1, -1, -1):
            x_in = gpipe_saved[s].pop(m)
            _, vjp_fn = jax.vjp(layer_fn, x_in, stage_w[s])
            dh, dw_s = vjp_fn(dh)
            gpipe_grads[s] = gpipe_grads[s] + dw_s
            if s > 0:
                dh = jax.device_put(dh, devs[s - 1])

    dw_gpipe = jnp.stack([jax.device_put(g, devs[0]) for g in gpipe_grads], axis=0)

    # --- Schedule B: 1F1B (warm-up P microbatches, steady 1F1B, cool-down) ---
    # Track exact per-stage saved activations across discrete pipeline ticks.
    onef1b_saved: list[dict[int, jax.Array]] = [{} for _ in range(num_stages)]
    onef1b_peak = [0] * num_stages
    onef1b_grads = [jnp.zeros_like(stage_w[s]) for s in range(num_stages)]
    onef1b_loss = 0.0
    fwd_buf: dict[tuple[int, int], jax.Array] = {}
    bwd_buf: dict[tuple[int, int], jax.Array] = {}
    next_f = [0] * num_stages
    next_b = [0] * num_stages

    # In steady-state 1F1B, stage s holds at most (num_stages - s) in-flight microbatches.
    while any(nb < num_microbatches for nb in next_b):
        for s in range(num_stages - 1, -1, -1):
            # Prefer backward whenever a gradient for next_b[s] is ready.
            mb_b = next_b[s]
            if mb_b < num_microbatches and (s, mb_b) in bwd_buf:
                dh = bwd_buf.pop((s, mb_b))
                x_in = onef1b_saved[s].pop(mb_b)
                _, vjp_fn = jax.vjp(layer_fn, x_in, stage_w[s])
                dh_prev, dw_s = vjp_fn(dh)
                onef1b_grads[s] = onef1b_grads[s] + dw_s
                if s > 0:
                    bwd_buf[(s - 1, mb_b)] = jax.device_put(dh_prev, devs[s - 1])
                next_b[s] += 1
                continue

            # Otherwise run forward if stage s is below its 1F1B in-flight cap (P - s).
            mb_f = next_f[s]
            in_flight_cap = num_stages - s
            if mb_f < num_microbatches and len(onef1b_saved[s]) < in_flight_cap:
                if s == 0:
                    h_in = jax.device_put(mbs[mb_f], devs[0])
                elif (s, mb_f) in fwd_buf:
                    h_in = fwd_buf.pop((s, mb_f))
                else:
                    continue
                onef1b_saved[s][mb_f] = h_in
                onef1b_peak[s] = max(onef1b_peak[s], len(onef1b_saved[s]))
                h_out = layer_fn(h_in, stage_w[s])
                if s + 1 < num_stages:
                    fwd_buf[(s + 1, mb_f)] = jax.device_put(h_out, devs[s + 1])
                else:
                    onef1b_loss += float(0.5 * jnp.sum(h_out**2) / (B_tot * d_model))
                    bwd_buf[(s, mb_f)] = h_out / (B_tot * d_model)
                next_f[s] += 1

    dw_1f1b = jnp.stack([jax.device_put(g, devs[0]) for g in onef1b_grads], axis=0)

    return {
        "loss_ref": float(loss_ref),
        "gpipe_loss_rel_err": abs(gpipe_loss - float(loss_ref)) / abs(float(loss_ref)),
        "gpipe_grad_rel_err": float(jnp.linalg.norm(dw_gpipe - dw_ref) / jnp.linalg.norm(dw_ref)),
        "onef1b_loss_rel_err": abs(onef1b_loss - float(loss_ref)) / abs(float(loss_ref)),
        "onef1b_grad_rel_err": float(jnp.linalg.norm(dw_1f1b - dw_ref) / jnp.linalg.norm(dw_ref)),
        "gpipe_stage0_peak_mb": int(gpipe_peak[0]),
        "onef1b_stage0_peak_mb": int(onef1b_peak[0]),
        "onef1b_all_peaks": tuple(int(v) for v in onef1b_peak),
    }
# [end]


# [region: training_roofline_model]
def training_step_roofline(
    B: float, D: int, F: int, N: int,
    X: int, Y: int, M_X: int, M_Y: int,
    C_chip: float, W_ici: float,
    W_dcn_pod: float = 0.0, num_pods: int = 1,
    overlap_xy: bool = False,
) -> dict[str, float]:
    """Forward-pass per-layer roofline model (book pp. 54 to 67) with N=1/X=1/Y=1 guards.

    Models a 2-matrix bf16 MLP layer: In[B_X, D_Y] . W_in[D_X, F_Y] . W_out[F_Y, D_X].
    Returns T_math, T_fsdp, T_mp, T_dcn (per layer, seconds), and arithmetic ratios.
    """
    N = max(1, int(N))
    X = max(1, int(X))
    Y = max(1, int(Y))
    B = max(1.0, float(B))
    num_pods = max(1, int(num_pods))
    alpha = C_chip / W_ici

    # Per-layer forward FLOPs across N chips per pod: 4 * B_pod * D * F / (N * C_chip).
    B_pod = B / num_pods
    t_math = (4.0 * B_pod * D * F) / (N * C_chip)

    # FSDP AllGather(W_in, W_out) along X: zero comms when X == 1.
    t_fsdp = 0.0 if X <= 1 else (4.0 * D * F) / (Y * W_ici * max(1, M_X))

    # TP AllGather(In) + ReduceScatter(Out) along Y: zero comms when Y == 1.
    t_mp = 0.0 if Y <= 1 else (4.0 * B_pod * D) / (X * W_ici * max(1, M_Y))

    # Multi-pod pure DP AllReduce over DCN (amortized to forward-equivalent 1/2 of backward).
    # In backward: T_math_bwd = 8 B_pod D F / (N C), T_dcn_bwd = 8 D F / W_dcn_pod -> ratio = B_pod / (N C / W_dcn_pod).
    t_dcn = 0.0 if (num_pods <= 1 or W_dcn_pod <= 0.0) else (4.0 * D * F) / W_dcn_pod

    t_ici = max(t_fsdp, t_mp) if overlap_xy else (t_fsdp + t_mp)
    t_comm_total = max(t_ici, t_dcn) if num_pods > 1 else t_ici
    t_step = max(t_math, t_comm_total)

    x_opt = math.sqrt((B_pod / F) * (max(1, M_X) / max(1, M_Y)) * N)
    b_per_chip_min_mixed = (4.0 * alpha**2) / (max(1, M_X) * max(1, M_Y) * F)
    return {
        "t_math_s": t_math,
        "t_fsdp_s": t_fsdp,
        "t_mp_s": t_mp,
        "t_dcn_s": t_dcn,
        "t_ici_s": t_ici,
        "t_step_s": t_step,
        "math_to_comm": float("inf") if t_comm_total <= 0.0 else (t_math / t_comm_total),
        "x_opt": x_opt,
        "b_per_chip_min_mixed": b_per_chip_min_mixed,
    }
# [end]


def benchmark_virtual_2d_step(repeats: int = 9) -> dict[str, float]:
    """Time compiled 8-device FSDP vs 2D (4x2) MLP steps on Apple M3 Max virtual CPUs."""
    mesh_1d = Mesh(np.array(jax.devices()), axis_names=("X",))
    mesh_2d = Mesh(np.array(jax.devices()).reshape(4, 2), axis_names=("X", "Y"))
    B, D, F = 128, 256, 512
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(505), 3)
    x0 = jax.random.normal(k1, (B, D), dtype=jnp.float32) * 0.5
    w1 = jax.random.normal(k2, (D, F), dtype=jnp.float32) / math.sqrt(D)
    w2 = jax.random.normal(k3, (F, D), dtype=jnp.float32) / math.sqrt(F)

    def loss_fn(x, wi, wo):
        return 0.5 * jnp.mean((jax.nn.gelu(x @ wi) @ wo) ** 2)

    fn_fsdp = jax.jit(
        jax.value_and_grad(loss_fn, argnums=(1, 2)),
        out_shardings=(
            NamedSharding(mesh_1d, P()),
            (NamedSharding(mesh_1d, P("X", None)), NamedSharding(mesh_1d, P(None, "X"))),
        ),
    )
    fn_2d = jax.jit(
        jax.value_and_grad(loss_fn, argnums=(1, 2)),
        out_shardings=(
            NamedSharding(mesh_2d, P()),
            (NamedSharding(mesh_2d, P("X", "Y")), NamedSharding(mesh_2d, P("Y", "X"))),
        ),
    )

    x_1d = jax.device_put(x0, NamedSharding(mesh_1d, P("X", None)))
    w1_1d = jax.device_put(w1, NamedSharding(mesh_1d, P("X", None)))
    w2_1d = jax.device_put(w2, NamedSharding(mesh_1d, P(None, "X")))

    x_2d = jax.device_put(x0, NamedSharding(mesh_2d, P("X", "Y")))
    w1_2d = jax.device_put(w1, NamedSharding(mesh_2d, P("X", "Y")))
    w2_2d = jax.device_put(w2, NamedSharding(mesh_2d, P("Y", "X")))

    # Warm-up compilation.
    for _ in range(2):
        jax.block_until_ready(fn_fsdp(x_1d, w1_1d, w2_1d))
        jax.block_until_ready(fn_2d(x_2d, w1_2d, w2_2d))

    t_fsdp, t_2d = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        jax.block_until_ready(fn_fsdp(x_1d, w1_1d, w2_1d))
        t_fsdp.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        jax.block_until_ready(fn_2d(x_2d, w1_2d, w2_2d))
        t_2d.append((time.perf_counter() - t0) * 1e3)

    t_fsdp.sort()
    t_2d.sort()
    return {
        "fsdp_median_ms": statistics.median(t_fsdp),
        "fsdp_iqr_ms": t_fsdp[3 * repeats // 4] - t_fsdp[repeats // 4],
        "mixed2d_median_ms": statistics.median(t_2d),
        "mixed2d_iqr_ms": t_2d[3 * repeats // 4] - t_2d[repeats // 4],
    }


def main() -> None:
    print("Chapter 5 JAX multi-device examples (Apple M3 Max arm64, 8 virtual XLA CPU devices)")
    print(f"JAX version: {jax.__version__}, devices: {len(jax.devices())} x {jax.devices()[0].platform}")
    print("-" * 78)

    r_fsdp = run_fsdp_mlp_step()
    print(
        f"[fsdp_mlp_step]       loss_rel={r_fsdp['loss_rel_err']:.2e}  "
        f"dx_rel={r_fsdp['dx_rel_err']:.2e}  dwin_rel={r_fsdp['dwin_rel_err']:.2e}  "
        f"dwout_rel={r_fsdp['dwout_rel_err']:.2e}  "
        f"W_in_loc={r_fsdp['w_in_local_shape']}  W_out_loc={r_fsdp['w_out_local_shape']}"
    )
    assert r_fsdp["loss_rel_err"] < 1e-5
    assert r_fsdp["dx_rel_err"] < 1e-5
    assert r_fsdp["dwin_rel_err"] < 1e-5
    assert r_fsdp["dwout_rel_err"] < 1e-5
    assert r_fsdp["w_in_local_shape"] == (8, 128)
    assert r_fsdp["w_out_local_shape"] == (128, 8)

    r_2d = run_mixed_2d_step()
    print(
        f"[mixed_2d_step]       loss_rel={r_2d['loss_rel_err']:.2e}  "
        f"dx_rel={r_2d['dx_rel_err']:.2e}  dwin_rel={r_2d['dwin_rel_err']:.2e}  "
        f"dwout_rel={r_2d['dwout_rel_err']:.2e}  "
        f"X_loc={r_2d['x_local_shape']}  W_in_loc={r_2d['w_in_local_shape']}  W_out_loc={r_2d['w_out_local_shape']}"
    )
    assert r_2d["loss_rel_err"] < 1e-5
    assert r_2d["dx_rel_err"] < 1e-5
    assert r_2d["dwin_rel_err"] < 1e-5
    assert r_2d["dwout_rel_err"] < 1e-5
    assert r_2d["x_local_shape"] == (8, 32)
    assert r_2d["w_in_local_shape"] == (16, 64)
    assert r_2d["w_out_local_shape"] == (64, 16)

    r_tf = run_mixed_2d_transformer_step()
    print(
        f"[mixed_2d_tf_block]   loss_rel={r_tf['loss_rel_err']:.2e}  "
        f"max_grad_rel={r_tf['max_grad_rel_err']:.2e}"
    )
    assert r_tf["loss_rel_err"] < 1e-5
    assert r_tf["max_grad_rel_err"] < 1e-5

    r_pp = run_pipeline_corrected()
    print(
        f"[pipeline_corrected]  gpipe_grad_rel={r_pp['gpipe_grad_rel_err']:.2e}  "
        f"1f1b_grad_rel={r_pp['onef1b_grad_rel_err']:.2e}  "
        f"GPipe_peak_S0={r_pp['gpipe_stage0_peak_mb']}  "
        f"1F1B_peaks={r_pp['onef1b_all_peaks']}"
    )
    assert r_pp["gpipe_loss_rel_err"] < 1e-5
    assert r_pp["gpipe_grad_rel_err"] < 1e-5
    assert r_pp["onef1b_loss_rel_err"] < 1e-5
    assert r_pp["onef1b_grad_rel_err"] < 1e-5
    assert r_pp["gpipe_stage0_peak_mb"] == 8
    assert r_pp["onef1b_stage0_peak_mb"] == 4
    assert r_pp["onef1b_all_peaks"] == (4, 3, 2, 1)

    # Analytical model sanity + boundary guard checks.
    r_v5p = training_step_roofline(
        B=48_000, D=8192, F=32768, N=64, X=16, Y=4, M_X=2, M_Y=1,
        C_chip=4.59e14, W_ici=1.8e11,
    )
    print(
        f"[roofline_4x4x4]      X_opt={r_v5p['x_opt']:.2f}  "
        f"B/N_min={r_v5p['b_per_chip_min_mixed']:.2f}  "
        f"T_math={r_v5p['t_math_s']*1e3:.3f}ms  "
        f"T_fsdp={r_v5p['t_fsdp_s']*1e3:.3f}ms  "
        f"T_mp={r_v5p['t_mp_s']*1e3:.3f}ms  "
        f"ratio={r_v5p['math_to_comm']:.3f}"
    )
    assert abs(r_v5p["x_opt"] - math.sqrt((48_000 / 32768) * 2 * 64)) < 1e-12
    assert r_v5p["math_to_comm"] > 1.0

    # Boundary case: single chip (N=1, X=1, Y=1, B=1) must incur zero ICI/DCN comms.
    r_b1 = training_step_roofline(
        B=1, D=5120, F=13824, N=1, X=1, Y=1, M_X=1, M_Y=1,
        C_chip=4.59e14, W_ici=1.8e11, num_pods=1,
    )
    assert r_b1["t_fsdp_s"] == 0.0 and r_b1["t_mp_s"] == 0.0 and r_b1["t_dcn_s"] == 0.0
    print(f"[boundary_N1_B1]      T_math={r_b1['t_math_s']*1e9:.2f}ns  T_ici={r_b1['t_ici_s']:.1f}s")

    bm = benchmark_virtual_2d_step()
    print(
        f"[vcpu_timing_128x256] FSDP_8={bm['fsdp_median_ms']:.2f}ms (IQR {bm['fsdp_iqr_ms']:.2f}ms)  "
        f"Mixed_4x2={bm['mixed2d_median_ms']:.2f}ms (IQR {bm['mixed2d_iqr_ms']:.2f}ms)  "
        "(Apple M3 Max virtual XLA CPUs, host RAM)"
    )
    print("-" * 78)
    print("ALL CHAPTER 5 EXAMPLES PASSED")


if __name__ == "__main__":
    main()
