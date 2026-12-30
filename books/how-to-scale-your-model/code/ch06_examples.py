"""Runnable JAX and analytical training simulator for Austin et al., Chapter 6 (LLaMA 3 on TPUs).

Runs locally on Apple M3 Max arm64 using 8 virtual XLA CPU devices (no physical
TPU v5p pod or ICI/DCN interconnect). Verifies:
  1. Exact LLaMA 3 architecture accounting (parameters, linear + causal attention FLOPs,
     and training HBM waterfall across 8B, 70B, and 405B configs).
  2. TPU v5p sharding roofline and step-time/MFU simulator supporting FSDP, TP, PP,
     ZeRO-1 vs ZeRO-3, additive vs axis-overlapped ICI collectives, and multi-pod DCN.
  3. Scaled-down LLaMA 3 decoder block (RMSNorm + RoPE + GQA + SwiGLU 3-matrix MLP)
     executed on 8 virtual XLA CPU devices with 2D (FSDP=4, TP=2) jax.shard_map and
     verified against unsharded jax.value_and_grad to tight floating-point tolerance.
"""

from __future__ import annotations

import math
import os
import statistics
import time
from dataclasses import dataclass

# Expose 8 virtual XLA CPU devices before importing JAX.
if "--xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    existing = os.environ.get("XLA_FLAGS", "").strip()
    os.environ["XLA_FLAGS"] = (existing + " --xla_force_host_platform_device_count=8").strip()

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


# ------------------------------------------------------------------ Hardware & model specs
TPU_V5P = {
    "name": "TPU v5p",
    "pod_shape": (16, 20, 28),
    "pod_chips": 8960,
    "chips_per_host": 4,
    "axes": 3,
    "hbm_bytes": 96e9,
    "hbm_bw": 2.8e12,
    "bf16_flops": 4.59e14,
    "ici_bidi": 1.8e11,
    "dcn_host_bw": 2.5e10,
}


@dataclass(frozen=True)
class LlamaConfig:
    name: str
    L: int  # num_hidden_layers
    D: int  # hidden_size
    F: int  # intermediate_size (SwiGLU)
    N: int  # num_attention_heads
    K: int  # num_key_value_heads
    H: int  # head_dim
    V: int  # vocab_size
    tied_embeddings: bool = False


LLAMA3_8B = LlamaConfig("LLaMA 3-8B", L=32, D=4096, F=14336, N=32, K=8, H=128, V=128256)
LLAMA3_70B = LlamaConfig("LLaMA 3-70B", L=80, D=8192, F=28672, N=64, K=8, H=128, V=128256)
LLAMA3_405B = LlamaConfig("LLaMA 3.1-405B", L=126, D=16384, F=53248, N=128, K=8, H=128, V=128256)


# [region: llama3_accounting]
def llama3_accounting(
    cfg: LlamaConfig,
    batch_tokens: int = 4 * 1024 * 1024,
    seq_len: int = 4096,
    ckpts_per_layer: int = 4,
    include_fp32_master: bool = False,
) -> dict[str, float]:
    """Exact parameter count, per-token FLOPs, and global HBM footprint for a LLaMA 3 model."""
    # SwiGLU gated MLP uses three [D, F] matrices per layer: W_gate, W_up, W_down.
    ffw_params = cfg.L * 3 * cfg.D * cfg.F
    # GQA attention: W_Q [D, N*H], W_O [N*H, D], W_K [D, K*H], W_V [D, K*H].
    attn_params = cfg.L * (2 * cfg.D * cfg.N * cfg.H + 2 * cfg.D * cfg.K * cfg.H)
    # Untied input embedding + output unembedding head.
    vocab_mult = 1 if cfg.tied_embeddings else 2
    vocab_params = vocab_mult * cfg.V * cfg.D
    # Pre-attention + pre-MLP RMSNorm per layer plus final RMSNorm.
    norm_params = (2 * cfg.L + 1) * cfg.D

    dense_params = ffw_params + attn_params + vocab_params
    total_params = dense_params + norm_params

    # Linear training FLOPs per token: 6 * P (2 forward + 4 backward).
    linear_flops_per_tok = 6.0 * dense_params
    # Attention QK^T and PV matmuls: 12 * L * T * N * H full, halved for causal masking.
    attn_flops_full_per_tok = 12.0 * cfg.L * seq_len * cfg.N * cfg.H
    attn_flops_causal_per_tok = 0.5 * attn_flops_full_per_tok

    # Memory footprint: bf16 params (2B), fp32 Adam m,v (8B, +4B if fp32 master copy),
    # and bf16 gradient checkpoints [B, D] saved ckpts_per_layer times per layer.
    param_bytes = 2.0 * total_params
    opt_bytes_per_param = 12.0 if include_fp32_master else 8.0
    opt_bytes = opt_bytes_per_param * total_params
    ckpt_bytes = 2.0 * cfg.D * batch_tokens * ckpts_per_layer * cfg.L
    total_hbm_bytes = param_bytes + opt_bytes + ckpt_bytes

    return {
        "ffw_params": float(ffw_params),
        "attn_params": float(attn_params),
        "vocab_params": float(vocab_params),
        "norm_params": float(norm_params),
        "dense_params": float(dense_params),
        "total_params": float(total_params),
        "ffw_share": ffw_params / total_params,
        "attn_share": attn_params / total_params,
        "vocab_share": vocab_params / total_params,
        "linear_flops_per_tok": linear_flops_per_tok,
        "attn_flops_causal_per_tok": attn_flops_causal_per_tok,
        "attn_flops_full_per_tok": attn_flops_full_per_tok,
        "param_bytes": param_bytes,
        "opt_bytes": opt_bytes,
        "ckpt_bytes": ckpt_bytes,
        "total_hbm_bytes": total_hbm_bytes,
    }
# [end]


# [region: tpu_sharding_simulator]
def simulate_tpu_v5p_training(
    cfg: LlamaConfig,
    n_chips: int = 8960,
    batch_tokens: int = 4 * 1024 * 1024,
    fsdp_x: int = 2240,
    tp_y: int = 4,
    pp_z: int = 1,
    dcn_dp: int = 1,
    m_x: int = 2,
    m_y: int = 1,
    microbatches: int = 16,
    ckpts_per_layer: int = 4,
    zero_stage: int = 3,
    overlap_axes: bool = False,
    nominal_mfu: float = 0.40,
    total_tokens: float = 15e12,
    use_nominal_70b: bool = False,
) -> dict[str, float | str | bool]:
    """Roofline and HBM simulator for LLaMA 3 training on TPU v5p slices or multi-pod clusters.

    Validates that fsdp_x * tp_y * pp_z * dcn_dp == n_chips and guards boundary cases
    (n_chips=1, fsdp_x=1, tp_y=1, pp_z=1, dcn_dp=1, OOM detection). Accounts for
    per-microbatch ZeRO-3 AllGather when pp_z > 1 and the per-microbatch HBM roofline.
    """
    n_chips = max(1, int(n_chips))
    fsdp_x = max(1, int(fsdp_x))
    tp_y = max(1, int(tp_y))
    pp_z = max(1, int(pp_z))
    dcn_dp = max(1, int(dcn_dp))
    m_x = max(1, int(m_x))
    m_y = max(1, int(m_y))
    microbatches = max(1, int(microbatches))

    if fsdp_x * tp_y * pp_z * dcn_dp != n_chips:
        raise ValueError(
            f"Chip product mismatch: fsdp_x({fsdp_x}) * tp_y({tp_y}) * "
            f"pp_z({pp_z}) * dcn_dp({dcn_dp}) = {fsdp_x * tp_y * pp_z * dcn_dp} != n_chips({n_chips})"
        )

    C = TPU_V5P["bf16_flops"]
    W_ici = TPU_V5P["ici_bidi"]
    alpha = C / W_ici  # 2550.0 tokens per chip per single ICI axis
    i_hbm = C / TPU_V5P["hbm_bw"]  # 163.93 tokens per chip HBM roofline ridge
    b_dcn_pod = TPU_V5P["chips_per_host"] * C / TPU_V5P["dcn_host_bw"]  # 73,440 tokens/pod

    # Effective batch seen by each pipeline stage (after cross-pod DP split).
    stage_batch = batch_tokens / dcn_dp
    # Per-chip tokens inside a stage (for FSDP + TP).
    stage_chips = fsdp_x * tp_y
    tokens_per_chip = batch_tokens / n_chips
    tokens_per_fsdp_shard = stage_batch / fsdp_x
    # Under pipeline parallelism (pp_z > 1), each microbatch holds stage_batch / microbatches.
    eff_mb = microbatches if pp_z > 1 else 1
    tokens_per_chip_mb = tokens_per_fsdp_shard / eff_mb

    # Per-layer MLP compute vs ICI communication ratios (Ch 5 Sec 5.1.4 and Ch 6 Sec 6.3):
    #   ZeRO-3 without PP: T_fsdp / T_math = (alpha / m_x) / (stage_batch / fsdp_x).
    #   ZeRO-3 WITH PP (pp_z > 1): weights must be AllGathered on every microbatch,
    #     multiplying FSDP communication by microbatches (tokens_per_chip_mb denominator).
    #   ZeRO-1 (DP grad AllReduce once per global step): amortized over full stage_batch.
    fsdp_denom = tokens_per_chip_mb if (zero_stage == 3 and pp_z > 1) else tokens_per_fsdp_shard
    ratio_fsdp = 0.0 if fsdp_x == 1 else (alpha / m_x) / max(fsdp_denom, 1e-9)
    ratio_tp = 0.0 if tp_y == 1 else (tp_y * alpha) / (m_y * cfg.F)

    if overlap_axes:
        ici_ratio = max(ratio_fsdp, ratio_tp)
    else:
        ici_ratio = ratio_fsdp + ratio_tp

    # Per-microbatch HBM roofline ratio (weights loaded from HBM per microbatch):
    ratio_hbm_mb = i_hbm / max(tokens_per_chip_mb, 1e-9)

    # Cross-pod DCN DP ratio (only active if dcn_dp > 1):
    ratio_dcn_dp = 0.0 if dcn_dp == 1 else b_dcn_pod / max(stage_batch, 1e-9)

    # Cross-pod DCN PP activation transfer ratio (only active if pp_z > 1):
    if pp_z == 1:
        ratio_dcn_pp = 0.0
        bubble_frac = 0.0
    else:
        hosts_per_stage = stage_chips / TPU_V5P["chips_per_host"]
        w_dcn_stage_uni = 0.5 * hosts_per_stage * TPU_V5P["dcn_host_bw"]
        act_bytes_fwd = 2.0 * stage_batch * cfg.D
        t_pp_comm = act_bytes_fwd / max(w_dcn_stage_uni, 1.0)
        acct_tmp = llama3_accounting(cfg, batch_tokens=batch_tokens, ckpts_per_layer=ckpts_per_layer)
        stage_params = acct_tmp["dense_params"] / pp_z
        t_stage_fwd = (2.0 * stage_params * stage_batch) / (stage_chips * C)
        ratio_dcn_pp = t_pp_comm / max(t_stage_fwd, 1e-12)
        bubble_frac = (pp_z - 1.0) / (microbatches + pp_z - 1.0)

    comm_ratio = max(ici_ratio, ratio_dcn_dp, ratio_dcn_pp, ratio_hbm_mb)
    compute_bound = comm_ratio <= 1.0

    # Effective utilization: roofline slowdown max(1, comm_ratio) times pipeline efficiency.
    slowdown = max(1.0, comm_ratio)
    eff_mfu = nominal_mfu * (1.0 - bubble_frac) / slowdown

    # HBM per chip breakdown:
    acct = llama3_accounting(cfg, batch_tokens=batch_tokens, ckpts_per_layer=ckpts_per_layer)
    # Weights: sharded by (pp_z * tp_y * fsdp_x) in ZeRO-3, or (pp_z * tp_y) in ZeRO-1.
    weight_denom = (pp_z * tp_y * fsdp_x) if zero_stage == 3 else (pp_z * tp_y)
    # Grads buffer (bf16) + optimizer states (fp32 m,v = 8B/param) sharded across full stage.
    opt_denom = pp_z * tp_y * fsdp_x
    hbm_weights_gb = acct["param_bytes"] / weight_denom / 1e9
    hbm_grads_gb = (0.0 if zero_stage == 3 else acct["param_bytes"] / weight_denom) / 1e9
    hbm_opt_gb = acct["opt_bytes"] / opt_denom / 1e9
    # Activations: sharded by (dcn_dp * fsdp_x * tp_y * pp_z); with 1F1B pipelining, peak
    # in-flight microbatches on stage 0 is min(microbatches, pp_z) instead of full batch.
    if pp_z > 1:
        act_scale = min(microbatches, pp_z) / microbatches
    else:
        act_scale = 1.0
    hbm_acts_gb = (acct["ckpt_bytes"] / (dcn_dp * fsdp_x * tp_y * pp_z)) * act_scale / 1e9
    hbm_total_gb = hbm_weights_gb + hbm_grads_gb + hbm_opt_gb + hbm_acts_gb
    oom = hbm_total_gb > (TPU_V5P["hbm_bytes"] / 1e9)

    # Total FLOPs and training duration:
    p_eff = 70e9 if (use_nominal_70b and cfg.name == "LLaMA 3-70B") else acct["dense_params"]
    total_flops = 6.0 * p_eff * total_tokens
    step_flops = 6.0 * p_eff * batch_tokens
    t_math_step_s = step_flops / (n_chips * C)
    t_step_roofline_s = t_math_step_s * slowdown / max(1.0 - bubble_frac, 1e-6)
    t_step_real_s = step_flops / (n_chips * C * eff_mfu)
    days_to_train = total_flops / (n_chips * C * eff_mfu) / 86400.0

    # Mixed FSDP + TP critical per-chip batch size (M_X=2, M_Y=1):
    b_crit_mixed = (4.0 * alpha * alpha) / (m_x * m_y * cfg.F)

    return {
        "n_chips": float(n_chips),
        "tokens_per_chip": tokens_per_chip,
        "tokens_per_chip_mb": tokens_per_chip_mb,
        "b_crit_mixed": b_crit_mixed,
        "ratio_fsdp": ratio_fsdp,
        "ratio_tp": ratio_tp,
        "ici_ratio": ici_ratio,
        "ratio_hbm_mb": ratio_hbm_mb,
        "ratio_dcn_dp": ratio_dcn_dp,
        "ratio_dcn_pp": ratio_dcn_pp,
        "comm_ratio": comm_ratio,
        "bubble_frac": bubble_frac,
        "compute_bound": compute_bound,
        "eff_mfu": eff_mfu,
        "hbm_weights_gb": hbm_weights_gb,
        "hbm_grads_gb": hbm_grads_gb,
        "hbm_opt_gb": hbm_opt_gb,
        "hbm_acts_gb": hbm_acts_gb,
        "hbm_total_gb": hbm_total_gb,
        "oom": oom,
        "t_math_step_s": t_math_step_s,
        "t_step_roofline_s": t_step_roofline_s,
        "t_step_real_s": t_step_real_s,
        "days_to_train": days_to_train,
    }
# [end]


# [region: llama3_block_shard_map]
def run_llama3_2d_shard_map(
    B: int = 4,
    T: int = 16,
    D: int = 64,
    F: int = 224,
    N: int = 8,
    K: int = 2,
    seed: int = 606,
) -> dict[str, float | tuple[int, ...]]:
    """Scaled-down LLaMA 3 block (RMSNorm + RoPE + GQA + SwiGLU) on 8 XLA CPU devices.

    Uses a 2D mesh (FSDP X=4, TP Y=2), matching F/D = 3.5 and GQA ratio N/K = 4.
    Verifies forward output and reverse-mode gradients of all 7 weight matrices
    against unsharded jax.value_and_grad.
    """
    assert len(jax.devices()) == 8
    H = D // N
    G = N // K
    mesh = Mesh(np.array(jax.devices()).reshape(4, 2), axis_names=("X", "Y"))
    S = lambda *axes: NamedSharding(mesh, P(*axes))

    keys = jax.random.split(jax.random.PRNGKey(seed), 10)
    x_ref = jax.random.normal(keys[0], (B, T, D), dtype=jnp.float32) * 0.5
    gamma1 = jnp.ones((D,), dtype=jnp.float32)
    gamma2 = jnp.ones((D,), dtype=jnp.float32)

    wq_ref = jax.random.normal(keys[1], (D, N, H), dtype=jnp.float32) / math.sqrt(D)
    wk_ref = jax.random.normal(keys[2], (D, K, H), dtype=jnp.float32) / math.sqrt(D)
    wv_ref = jax.random.normal(keys[3], (D, K, H), dtype=jnp.float32) / math.sqrt(D)
    wo_ref = jax.random.normal(keys[4], (N, H, D), dtype=jnp.float32) / math.sqrt(D)

    w_gate_ref = jax.random.normal(keys[5], (D, F), dtype=jnp.float32) / math.sqrt(D)
    w_up_ref = jax.random.normal(keys[6], (D, F), dtype=jnp.float32) / math.sqrt(D)
    w_down_ref = jax.random.normal(keys[7], (F, D), dtype=jnp.float32) / math.sqrt(F)

    # Precompute RoPE sin/cos tables (theta = 500000.0 as in LLaMA 3 config.json).
    pos = jnp.arange(T, dtype=jnp.float32)[:, None]
    freqs = 1.0 / (500000.0 ** (jnp.arange(0, H, 2, dtype=jnp.float32) / H))[None, :]
    ang = pos * freqs
    cos_t = jnp.cos(ang)[None, :, None, :]  # [1, T, 1, H/2]
    sin_t = jnp.sin(ang)[None, :, None, :]

    def apply_rope(arr):
        a0, a1 = arr[..., 0::2], arr[..., 1::2]
        o0 = a0 * cos_t - a1 * sin_t
        o1 = a0 * sin_t + a1 * cos_t
        return jnp.stack([o0, o1], axis=-1).reshape(arr.shape)

    def rms_norm(arr, g, eps=1e-5):
        rms = jnp.sqrt(jnp.mean(arr * arr, axis=-1, keepdims=True) + eps)
        return (arr / rms) * g

    causal_mask = jnp.tril(jnp.ones((T, T), dtype=jnp.bool_))[None, None, None, :, :]

    def unsharded_loss(x, wq, wk, wv, wo, wg, wu, wd):
        h = rms_norm(x, gamma1)
        q = apply_rope(jnp.einsum("btd,dnh->btnh", h, wq)).reshape(B, T, K, G, H)
        k = apply_rope(jnp.einsum("btd,dkh->btkh", h, wk))
        v = jnp.einsum("btd,dkh->btkh", h, wv)
        scores = jnp.einsum("btkgh,bskh->bkgts", q, k) / math.sqrt(H)
        scores = jnp.where(causal_mask, scores, -1e9)
        probs = jax.nn.softmax(scores, axis=-1)
        ctx = jnp.einsum("bkgts,bskh->btkgh", probs, v).reshape(B, T, N, H)
        attn_out = jnp.einsum("btnh,nhd->btd", ctx, wo)
        r1 = x + attn_out

        h2 = rms_norm(r1, gamma2)
        ff = jax.nn.silu(h2 @ wg) * (h2 @ wu)
        out = r1 + (ff @ wd)
        return 0.5 * jnp.mean(out * out)

    loss_ref, grads_ref = jax.value_and_grad(unsharded_loss, argnums=(0, 1, 2, 3, 4, 5, 6, 7))(
        x_ref, wq_ref, wk_ref, wv_ref, wo_ref, w_gate_ref, w_up_ref, w_down_ref
    )

    # 2D sharding: batch B on X (FSDP=4), heads (N, K) and F on Y (TP=2), D on X for weights.
    x_sh = jax.device_put(x_ref, S("X", None, None))
    wq_sh = jax.device_put(wq_ref, S("X", "Y", None))
    wk_sh = jax.device_put(wk_ref, S("X", "Y", None))
    wv_sh = jax.device_put(wv_ref, S("X", "Y", None))
    wo_sh = jax.device_put(wo_ref, S("Y", None, "X"))
    wg_sh = jax.device_put(w_gate_ref, S("X", "Y"))
    wu_sh = jax.device_put(w_up_ref, S("X", "Y"))
    wd_sh = jax.device_put(w_down_ref, S("Y", "X"))

    @jax.shard_map(
        mesh=mesh,
        in_specs=(
            P("X", None, None),
            P("X", "Y", None),
            P("X", "Y", None),
            P("X", "Y", None),
            P("Y", None, "X"),
            P("X", "Y"),
            P("X", "Y"),
            P("Y", "X"),
        ),
        out_specs=P(),
        check_vma=False,
    )
    def sharded_loss_body(x_l, wq_l, wk_l, wv_l, wo_l, wg_l, wu_l, wd_l):
        # FSDP AllGather of weights along X; heads & F stay sharded along TP axis Y.
        wq_f = jax.lax.all_gather(wq_l, "X", axis=0, tiled=True)  # [D, N/Y, H]
        wk_f = jax.lax.all_gather(wk_l, "X", axis=0, tiled=True)  # [D, K/Y, H]
        wv_f = jax.lax.all_gather(wv_l, "X", axis=0, tiled=True)  # [D, K/Y, H]
        wo_f = jax.lax.all_gather(wo_l, "X", axis=2, tiled=True)  # [N/Y, H, D]

        h = rms_norm(x_l, gamma1)
        b_loc = x_l.shape[0]
        k_loc = wk_f.shape[1]
        n_loc = wq_f.shape[1]
        q = apply_rope(jnp.einsum("btd,dnh->btnh", h, wq_f)).reshape(b_loc, T, k_loc, G, H)
        k = apply_rope(jnp.einsum("btd,dkh->btkh", h, wk_f))
        v = jnp.einsum("btd,dkh->btkh", h, wv_f)
        scores = jnp.einsum("btkgh,bskh->bkgts", q, k) / math.sqrt(H)
        scores = jnp.where(causal_mask, scores, -1e9)
        probs = jax.nn.softmax(scores, axis=-1)
        ctx = jnp.einsum("bkgts,bskh->btkgh", probs, v).reshape(b_loc, T, n_loc, H)
        attn_partial = jnp.einsum("btnh,nhd->btd", ctx, wo_f)  # [B/X, T, D]{U_Y}
        attn_out = jax.lax.psum(attn_partial, "Y")  # TP AllReduce
        r1 = x_l + attn_out

        # SwiGLU gated MLP: W_gate[D_X, F_Y], W_up[D_X, F_Y], W_down[F_Y, D_X].
        wg_f = jax.lax.all_gather(wg_l, "X", axis=0, tiled=True)
        wu_f = jax.lax.all_gather(wu_l, "X", axis=0, tiled=True)
        wd_f = jax.lax.all_gather(wd_l, "X", axis=1, tiled=True)
        h2 = rms_norm(r1, gamma2)
        ff = jax.nn.silu(h2 @ wg_f) * (h2 @ wu_f)  # [B/X, T, F/Y]
        mlp_partial = ff @ wd_f  # [B/X, T, D]{U_Y}
        out = r1 + jax.lax.psum(mlp_partial, "Y")

        # Mean over global [B, T, D]; sum across FSDP axis X (Y holds identical replicated out).
        local_sum = 0.5 * jnp.sum(out * out) / float(B * T * D)
        return jax.lax.psum(local_sum, "X")

    def sharded_loss_fn(x, wq, wk, wv, wo, wg, wu, wd):
        return sharded_loss_body(x, wq, wk, wv, wo, wg, wu, wd)

    loss_sh, grads_sh = jax.value_and_grad(sharded_loss_fn, argnums=(0, 1, 2, 3, 4, 5, 6, 7))(
        x_sh, wq_sh, wk_sh, wv_sh, wo_sh, wg_sh, wu_sh, wd_sh
    )

    names = ["dx", "dwq", "dwk", "dwv", "dwo", "dw_gate", "dw_up", "dw_down"]
    errs: dict[str, float | tuple[int, ...]] = {
        "loss_ref": float(loss_ref),
        "loss_sh": float(loss_sh),
        "loss_rel_err": float(jnp.abs(loss_sh - loss_ref) / jnp.maximum(jnp.abs(loss_ref), 1e-12)),
        "w_gate_local_shape": tuple(wg_sh.addressable_shards[0].data.shape),
        "wq_local_shape": tuple(wq_sh.addressable_shards[0].data.shape),
    }
    max_grad_err = 0.0
    for nm, g_r, g_s in zip(names, grads_ref, grads_sh):
        g_s_np = np.asarray(g_s)
        g_r_np = np.asarray(g_r)
        rel = float(np.linalg.norm(g_s_np - g_r_np) / max(np.linalg.norm(g_r_np), 1e-12))
        errs[f"{nm}_rel_err"] = rel
        max_grad_err = max(max_grad_err, rel)
    errs["max_grad_rel_err"] = max_grad_err
    return errs
# [end]


def main() -> None:
    print("=== Chapter 6 Implementation Examples (Apple M3 Max, 8 virtual XLA CPU devices) ===")
    print(f"JAX version: {jax.__version__}, devices: {len(jax.devices())} x {jax.devices()[0].platform}")

    print("\n1. LLaMA 3 Architecture Accounting (exact vs book rounded):")
    for cfg in (LLAMA3_8B, LLAMA3_70B, LLAMA3_405B):
        a = llama3_accounting(cfg, batch_tokens=4 * 1024 * 1024, seq_len=4096, ckpts_per_layer=4)
        print(
            f"  {cfg.name:14s}: total={a['total_params']/1e9:6.2f}B "
            f"(FFW={a['ffw_params']/1e9:6.2f}B {a['ffw_share']*100:4.1f}%, "
            f"Attn={a['attn_params']/1e9:5.2f}B {a['attn_share']*100:4.1f}%, "
            f"Vocab={a['vocab_params']/1e9:4.2f}B) | "
            f"6P={a['linear_flops_per_tok']/1e11:6.2f}e11 FLOPs/tok | "
            f"HBM(4M,4ckpt)={a['total_hbm_bytes']/1e12:5.2f} TB"
        )

    print("\n2. LLaMA 3-70B TPU v5p Sharding Simulator (B = 4 Mi = 4,194,304 tokens, 40% nom MFU):")
    configs = [
        ("1 pod 3D FSDP (8960)", 8960, 8960, 1, 1, 1, 3, 1, 3),
        ("1 pod Mixed (2240, 4)", 8960, 2240, 4, 1, 1, 2, 1, 3),
        ("1 pod Mixed (1120, 8)", 8960, 1120, 8, 1, 1, 2, 1, 3),
        ("8192 slice (2048, 4)", 8192, 2048, 4, 1, 1, 2, 1, 3),
        ("4 pods DP + Mixed", 35840, 1120, 8, 1, 4, 2, 1, 3),
        ("4 pods PP4 + Z1-DP+TP", 35840, 1120, 8, 4, 1, 2, 1, 1),
    ]
    for label, n, x, y, z, dp, mx, my, zs in configs:
        r = simulate_tpu_v5p_training(
            LLAMA3_70B, n_chips=n, fsdp_x=x, tp_y=y, pp_z=z, dcn_dp=dp,
            m_x=mx, m_y=my, zero_stage=zs, use_nominal_70b=True,
        )
        print(
            f"  {label:24s}: B/N={r['tokens_per_chip']:6.1f} | "
            f"comm/math={r['comm_ratio']:5.3f} | bub={r['bubble_frac']*100:4.1f}% | "
            f"MFU={r['eff_mfu']*100:4.1f}% | HBM={r['hbm_total_gb']:5.2f} GB | "
            f"days={r['days_to_train']:5.1f}"
        )

    print("\n3. 2D (FSDP=4, TP=2) LLaMA 3 Decoder Block on 8 Virtual XLA CPU Devices:")
    t0 = time.perf_counter()
    res = run_llama3_2d_shard_map()
    dt_first = (time.perf_counter() - t0) * 1e3
    times = []
    for _ in range(5):
        ta = time.perf_counter()
        res = run_llama3_2d_shard_map()
        times.append((time.perf_counter() - ta) * 1e3)
    med_ms = statistics.median(times)
    iqr_ms = statistics.quantiles(times, n=4)[2] - statistics.quantiles(times, n=4)[0]
    print(f"  loss_ref={res['loss_ref']:.8f}, loss_sh={res['loss_sh']:.8f}, rel_err={res['loss_rel_err']:.2e}")
    print(f"  w_gate local shape={res['w_gate_local_shape']}, wq local shape={res['wq_local_shape']}")
    print(f"  max_grad_rel_err={res['max_grad_rel_err']:.2e} (dx={res['dx_rel_err']:.2e}, dw_gate={res['dw_gate_rel_err']:.2e}, dwq={res['dwq_rel_err']:.2e})")
    print(f"  compile+run={dt_first:.1f} ms; repeat median={med_ms:.1f} ms (IQR={iqr_ms:.1f} ms over 5 runs)")

    # Tight self-test assertions (float32 machine eps ~ 1.19e-7; 20x eps tolerance).
    eps32 = float(np.finfo(np.float32).eps)
    assert res["loss_rel_err"] < 10.0 * eps32, f"loss mismatch: {res['loss_rel_err']}"
    assert res["max_grad_rel_err"] < 20.0 * eps32, f"grad mismatch: {res['max_grad_rel_err']}"
    assert res["w_gate_local_shape"] == (16, 112)
    assert res["wq_local_shape"] == (16, 4, 8)
    print("\nAll Chapter 6 implementation self-tests passed.")


if __name__ == "__main__":
    main()
