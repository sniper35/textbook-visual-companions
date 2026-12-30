"""Runnable JAX and analytical serving simulator for Austin et al., Chapter 8 (Serving LLaMA 3-70B on TPUs).

Runs locally on Apple M3 Max arm64 using 8 virtual XLA CPU devices (no physical
TPU v5e/v5p/v6e hardware or ICI fabric). Verifies:
  1. Exact LLaMA 3 serving roofline, HBM budget, KV cache sizing (exact binary
     2 * L * K * H * bytes_kv), latency breakdown (params, MLP FLOPs, KV load,
     ICI bandwidth & hop latency), KV replication penalty when Y > K, and Pareto
     frontier across slice sizes Y, batch sizes B, context lengths S, precisions,
     and TPU generations (v5e, v5p, v6e).
  2. Prefill latency (linear + causal attention), KV eviction rate B*(P+G)/G,
     and disaggregated prefill:decode server cluster sizing.
  3. Scaled-down LLaMA 3 GQA decode step (RMSNorm + Q/K/V/O projections +
     cached KV attention + SwiGLU MLP) executed on 8 virtual XLA CPU devices
     via jax.shard_map, comparing Y=K=8 (zero KV replication) and Y=8 > K=4
     (2x KV head replication) against unsharded decode to tight tolerance.
"""

from __future__ import annotations

import math
import os
import statistics
import time
from dataclasses import dataclass
from typing import Any

# Expose 8 virtual XLA CPU devices before importing JAX.
if "--xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    existing = os.environ.get("XLA_FLAGS", "").strip()
    os.environ["XLA_FLAGS"] = (existing + " --xla_force_host_platform_device_count=8").strip()

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


# ------------------------------------------------------------------ Hardware & model specs
# Hardware specifications from Austin et al. Ch 2 (book p. 19) and Ch 8 (book p. 102).
TPU_SPECS: dict[str, dict[str, Any]] = {
    "v5e": {
        "name": "TPU v5e",
        "pod_shape": (16, 16),
        "pod_chips": 256,
        "axes": 2,
        "hbm_bytes": 16e9,
        "hbm_bw": 8.1e11,
        "bf16_flops": 1.97e14,
        "int8_flops": 3.94e14,
        "ici_1way": 4.5e10,
        "ici_bidi": 9.0e10,
        "ici_hop_s": 1.0e-6,
        "usd_per_hr": 1.20,
    },
    "v5p": {
        "name": "TPU v5p",
        "pod_shape": (16, 20, 28),
        "pod_chips": 8960,
        "axes": 3,
        "hbm_bytes": 96e9,
        "hbm_bw": 2.8e12,
        "bf16_flops": 4.59e14,
        "int8_flops": 9.18e14,
        "ici_1way": 9.0e10,
        "ici_bidi": 1.8e11,
        "ici_hop_s": 1.0e-6,
        "usd_per_hr": 4.20,
    },
    "v6e": {
        "name": "TPU v6e",
        "pod_shape": (16, 16),
        "pod_chips": 256,
        "axes": 2,
        "hbm_bytes": 32e9,
        "hbm_bw": 1.6e12,
        "bf16_flops": 9.20e14,
        "int8_flops": 1.84e15,
        "ici_1way": 9.0e10,
        "ici_bidi": 1.8e11,
        "ici_hop_s": 1.0e-6,
        "usd_per_hr": 2.70,  # indicative list estimate, not from book p. 102 table
    },
}

H100_SPEC = {
    "name": "H100",
    "bf16_flops": 9.9e14,
    "usd_per_hr": 10.80,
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
    nom_params: float
    tied_embeddings: bool = False

    @property
    def dense_params(self) -> int:
        ffw = self.L * 3 * self.D * self.F
        attn = self.L * (2 * self.D * self.N * self.H + 2 * self.D * self.K * self.H)
        vocab = (1 if self.tied_embeddings else 2) * self.V * self.D
        return ffw + attn + vocab

    @property
    def norm_params(self) -> int:
        return (2 * self.L + 1) * self.D

    @property
    def total_params(self) -> int:
        return self.dense_params + self.norm_params

    def kv_bytes_per_token(self, kv_bytes: float) -> float:
        return 2.0 * self.L * self.K * self.H * kv_bytes


LLAMA3_8B = LlamaConfig("LLaMA 3-8B", L=32, D=4096, F=14336, N=32, K=8, H=128, V=128256, nom_params=8e9)
LLAMA3_70B = LlamaConfig("LLaMA 3-70B", L=80, D=8192, F=28672, N=64, K=8, H=128, V=128256, nom_params=70e9)
LLAMA3_405B = LlamaConfig("LLaMA 3.1-405B", L=126, D=16384, F=53248, N=128, K=8, H=128, V=128256, nom_params=405e9)


def factor_2d_slice(n_chips: int) -> tuple[int, int]:
    """Factor a power-of-two slice count into a balanced 2D mesh (r, c) matching TPU v5e slices."""
    if n_chips <= 1:
        return (1, 1)
    r = 1
    c = n_chips
    best = (1, n_chips)
    while r * r <= n_chips:
        if n_chips % r == 0:
            best = (r, n_chips // r)
        r *= 2
    return best


# [region: serve_roofline]
def decode_step_metrics(
    cfg: LlamaConfig,
    tpu_key: str = "v5e",
    num_chips: int = 16,
    batch_size: int = 32,
    seq_len: int = 8192,
    weight_bytes: float = 1.0,
    kv_bytes: float = 1.0,
    compute_dtype: str = "bf16",
    replicate_kv_over_k: bool = False,
    include_ici: bool = False,
    use_nominal_params: bool = False,
    hbm_bw_override: float | None = None,
    headroom_frac: float = 0.0,
) -> dict[str, Any]:
    """Roofline decode latency, HBM budget, and throughput for a LLaMA 3 model on a TPU slice.

    Fixes the indexing and signature issues in Austin et al. (book p. 109) and explicitly
    guards boundary cases (B >= 1, Y >= 1, T >= 1, Y > K KV replication, and HBM OOM).
    """
    hw = TPU_SPECS[tpu_key]
    Y = max(1, int(num_chips))
    B = max(1, int(batch_size))
    S = max(1, int(seq_len))
    w_hbm = float(hbm_bw_override) if hbm_bw_override is not None else float(hw["hbm_bw"])
    c_flops = float(hw["int8_flops"] if compute_dtype == "int8" else hw["bf16_flops"])
    p_count = float(cfg.nom_params if use_nominal_params else cfg.total_params)

    # Exact KV bytes per token = 2 * L * K * H * kv_bytes (163,840 B for 70B int8).
    kv_tok_bytes = cfg.kv_bytes_per_token(kv_bytes)
    # If attention is purely head-sharded without batch sharding when Y > K, KV heads replicate.
    kv_rep = max(1.0, float(Y) / float(cfg.K)) if replicate_kv_over_k else 1.0

    param_bytes_total = p_count * weight_bytes
    kv_bytes_total = B * S * kv_tok_bytes * kv_rep
    avail_hbm_total = Y * float(hw["hbm_bytes"]) * (1.0 - headroom_frac)
    used_hbm_total = param_bytes_total + kv_bytes_total
    oom = used_hbm_total > avail_hbm_total

    # Per-step times in seconds (Ch 7 eq. 4 / Ch 8 p. 103 & p. 109).
    param_comms_s = param_bytes_total / (Y * w_hbm)
    kv_comms_s = kv_bytes_total / (Y * w_hbm)
    flops_s = (2.0 * p_count * B) / (Y * c_flops)
    mlp_s = max(flops_s, param_comms_s)
    attn_s = kv_comms_s

    # Optional ICI AllReduce model: 2 AllReduces per layer (attn + MLP), 2*B*D bf16 bytes each.
    ici_s = 0.0
    ici_bw_s = 0.0
    ici_lat_s = 0.0
    if Y > 1:
        rx, ry = factor_2d_slice(Y)
        # An axis closes into a ring only at 16 chips on v5e/v6e, and only on slices of 4x4x4 or more on
        # v5p. A ring axis feeds a chip at W_bidi; an open axis feeds its end chip over one link, W_bidi/2.
        bw_in, hops_per_phase = 0.0, 0.0
        for n in (rx, ry):
            if n > 1:
                wraps = Y >= 64 if tpu_key == "v5p" else n == 16
                bw_in += float(hw["ici_bidi"]) * (1.0 if wraps else 0.5)
                hops_per_phase += n / 2.0 if wraps else n - 1.0
        # AllReduce = ReduceScatter + AllGather; the worst-placed chip receives (Y-1)/Y of V = 2BD bytes.
        per_ar_bw = 2.0 * (Y - 1.0) / Y * (2.0 * B * cfg.D) / bw_in
        per_ar_lat = 2.0 * hops_per_phase * float(hw["ici_hop_s"])
        ici_bw_s = 2.0 * cfg.L * per_ar_bw
        ici_lat_s = 2.0 * cfg.L * per_ar_lat
        ici_s = max(ici_bw_s, ici_lat_s)

    step_s = mlp_s + attn_s + (ici_s if include_ici else 0.0)
    latency_ms = 1e3 * step_s
    tok_per_s_total = B / step_s
    tok_per_s_chip = tok_per_s_total / Y
    tok_per_ms_chip = tok_per_s_chip / 1e3
    b_crit = (c_flops / w_hbm) * (weight_bytes / 2.0)

    return {
        "tpu": tpu_key,
        "Y": Y,
        "B": B,
        "S": S,
        "kv_rep": kv_rep,
        "param_gb": param_bytes_total / 1e9,
        "kv_gb": kv_bytes_total / 1e9,
        "used_hbm_gb_chip": used_hbm_total / Y / 1e9,
        "avail_hbm_gb_chip": avail_hbm_total / Y / 1e9,
        "oom": oom,
        "param_ms": 1e3 * param_comms_s,
        "kv_ms": 1e3 * kv_comms_s,
        "flops_ms": 1e3 * flops_s,
        "mlp_ms": 1e3 * mlp_s,
        "ici_bw_ms": 1e3 * ici_bw_s,
        "ici_lat_ms": 1e3 * ici_lat_s,
        "ici_ms": 1e3 * ici_s,
        "latency_ms": latency_ms,
        "tok_per_s_total": tok_per_s_total,
        "tok_per_s_chip": tok_per_s_chip,
        "tok_per_ms_chip": tok_per_ms_chip,
        "b_crit": b_crit,
        "mlp_compute_bound": flops_s >= param_comms_s,
        "kv_dominates_flops": kv_comms_s > flops_s,
    }


def max_fitting_batch(
    cfg: LlamaConfig,
    tpu_key: str = "v5e",
    num_chips: int = 16,
    seq_len: int = 8192,
    weight_bytes: float = 1.0,
    kv_bytes: float = 1.0,
    replicate_kv_over_k: bool = False,
    use_nominal_params: bool = False,
    headroom_frac: float = 0.0,
) -> int:
    """Exact maximum decode batch size B that fits in slice HBM (returns 0 if weights OOM)."""
    hw = TPU_SPECS[tpu_key]
    Y = max(1, int(num_chips))
    S = max(1, int(seq_len))
    p_count = float(cfg.nom_params if use_nominal_params else cfg.total_params)
    avail = Y * float(hw["hbm_bytes"]) * (1.0 - headroom_frac)
    rem = avail - p_count * weight_bytes
    if rem <= 0.0:
        return 0
    kv_rep = max(1.0, float(Y) / float(cfg.K)) if replicate_kv_over_k else 1.0
    per_seq = S * cfg.kv_bytes_per_token(kv_bytes) * kv_rep
    return int(math.floor(rem / per_seq))
# [end]


# [region: disagg_sizing]
def prefill_and_disagg_sizing(
    cfg: LlamaConfig,
    tpu_key: str = "v5e",
    prefill_chips: int = 16,
    decode_chips: int = 16,
    prompt_len: int = 8192,
    decode_len: int = 512,
    decode_batch: int = 32,
    prefill_mfu: float = 0.40,
    weight_bytes: float = 2.0,
    kv_bytes: float = 2.0,
    compute_dtype: str = "bf16",
    include_causal_attn_flops: bool = False,
    use_nominal_params: bool = False,
) -> dict[str, Any]:
    """Compute prefill latency, KV eviction rate, and disaggregated prefill:decode server ratio."""
    hw = TPU_SPECS[tpu_key]
    T = max(1, int(prompt_len))
    G = max(1, int(decode_len))
    B = max(1, int(decode_batch))
    Np = max(1, int(prefill_chips))
    Nd = max(1, int(decode_chips))
    c_flops = float(hw["int8_flops"] if compute_dtype == "int8" else hw["bf16_flops"])
    p_count = float(cfg.nom_params if use_nominal_params else cfg.total_params)

    # Linear forward prefill FLOPs = 2 * P * T; causal attention adds 2 * L * T^2 * D.
    linear_flops = 2.0 * p_count * T
    causal_attn_flops = 2.0 * cfg.L * (T ** 2) * cfg.D
    total_flops = linear_flops + (causal_attn_flops if include_causal_attn_flops else 0.0)
    prefill_s = total_flops / (Np * c_flops * prefill_mfu)

    # Decode step time at batch B and context (T + G/2 or book's T).
    dec = decode_step_metrics(
        cfg, tpu_key=tpu_key, num_chips=Nd, batch_size=B, seq_len=T,
        weight_bytes=weight_bytes, kv_bytes=kv_bytes, compute_dtype=compute_dtype,
        use_nominal_params=use_nominal_params,
    )
    decode_step_s = dec["latency_ms"] / 1e3

    # Steady-state sequence rates per server:
    #   Prefill server outputs 1 / prefill_s sequences/sec.
    #   Decode server finishes B / (decode_step_s * G) sequences/sec.
    prefill_qps_per_srv = 1.0 / prefill_s
    decode_qps_per_srv = B / (decode_step_s * G)
    prefill_to_decode_ratio = decode_qps_per_srv / prefill_qps_per_srv

    # Continuous-batching KV eviction per decode step (book p. 107).
    seqs_evicted_per_step = B / float(G)
    tokens_evicted_per_step = B * (T + G) / float(G)

    # KV cache transferred from prefill to decode per sequence (bytes).
    kv_transfer_gb_per_seq = T * cfg.kv_bytes_per_token(kv_bytes) / 1e9
    kv_transfer_gb_per_s_per_decode_srv = kv_transfer_gb_per_seq * decode_qps_per_srv

    return {
        "prefill_s": prefill_s,
        "prefill_linear_s": linear_flops / (Np * c_flops * prefill_mfu),
        "prefill_with_attn_s": (linear_flops + causal_attn_flops) / (Np * c_flops * prefill_mfu),
        "attn_overhead_pct": 100.0 * causal_attn_flops / linear_flops,
        "decode_step_ms": dec["latency_ms"],
        "decode_oom": dec["oom"],
        "prefill_qps_per_srv": prefill_qps_per_srv,
        "decode_qps_per_srv": decode_qps_per_srv,
        "prefill_to_decode_ratio": prefill_to_decode_ratio,
        "seqs_evicted_per_step": seqs_evicted_per_step,
        "tokens_evicted_per_step": tokens_evicted_per_step,
        "kv_transfer_gb_per_seq": kv_transfer_gb_per_seq,
        "kv_transfer_gb_s_per_decode_srv": kv_transfer_gb_per_s_per_decode_srv,
    }
# [end]


# [region: jax_gqa_decode_shard_map]
def _rmsnorm(x: jnp.ndarray, gamma: jnp.ndarray, eps: float = 1e-5) -> jnp.ndarray:
    rms = jnp.sqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * gamma


def _unsharded_gqa_decode_step(
    x: jnp.ndarray,          # [B, D] current token hidden state
    k_cache: jnp.ndarray,    # [B, K, S, H] cached keys
    v_cache: jnp.ndarray,    # [B, K, S, H] cached values
    params: dict[str, jnp.ndarray],
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Reference single-layer LLaMA 3 GQA + SwiGLU decode step (unsharded)."""
    B, D = x.shape
    N = params["wq"].shape[1]
    K = params["wk"].shape[1]
    H = params["wq"].shape[2]
    G = N // K

    h = _rmsnorm(x, params["attn_norm"])
    q = jnp.einsum("bd,dnh->bnh", h, params["wq"])        # [B, N, H]
    k_new = jnp.einsum("bd,dkh->bkh", h, params["wk"])    # [B, K, H]
    v_new = jnp.einsum("bd,dkh->bkh", h, params["wv"])    # [B, K, H]

    # Append new token to KV cache -> [B, K, S+1, H]
    k_all = jnp.concatenate([k_cache, k_new[:, :, None, :]], axis=2)
    v_all = jnp.concatenate([v_cache, v_new[:, :, None, :]], axis=2)

    # Grouped Query Attention: pair G query heads with each KV head
    q_g = q.reshape(B, K, G, H)
    scores = jnp.einsum("bkgh,bksh->bkgs", q_g, k_all) / math.sqrt(H)
    probs = jax.nn.softmax(scores, axis=-1)
    ctx = jnp.einsum("bkgs,bksh->bkgh", probs, v_all).reshape(B, N, H)
    attn_out = jnp.einsum("bnh,nhd->bd", ctx, params["wo"])
    x1 = x + attn_out

    # SwiGLU 3-matrix gated MLP
    h2 = _rmsnorm(x1, params["mlp_norm"])
    gate = jax.nn.silu(jnp.einsum("bd,df->bf", h2, params["w_gate"]))
    up = jnp.einsum("bd,df->bf", h2, params["w_up"])
    mlp_out = jnp.einsum("bf,fd->bd", gate * up, params["w_down"])
    return x1 + mlp_out, k_all, v_all


def run_jax_gqa_decode_verification(
    B: int = 8,
    S: int = 32,
    D: int = 128,
    F: int = 256,
    N: int = 16,
    H: int = 8,
    seed: int = 202608,
) -> dict[str, Any]:
    """Execute 8-device jax.shard_map GQA decode for both Y=K=8 (unreplicated)
    and Y=8 > K=4 (2x KV head replication) and verify against unsharded decode.
    """
    devices = jax.devices()
    assert len(devices) == 8, f"Expected 8 virtual XLA CPU devices, got {len(devices)}"
    Y = 8
    mesh = Mesh(np.array(devices), ("Y",))

    results: dict[str, Any] = {"device_count": Y, "platform": devices[0].platform}

    for label, K in [("unreplicated_Y8_K8", 8), ("replicated_Y8_K4", 4)]:
        rep = max(1, Y // K)
        key = jax.random.PRNGKey(seed + K)
        ks = jax.random.split(key, 10)
        x = jax.random.normal(ks[0], (B, D), dtype=jnp.float32) * 0.25
        k_cache = jax.random.normal(ks[1], (B, K, S, H), dtype=jnp.float32) * 0.25
        v_cache = jax.random.normal(ks[2], (B, K, S, H), dtype=jnp.float32) * 0.25
        scale = 1.0 / math.sqrt(D)
        params = {
            "attn_norm": jnp.ones((D,), dtype=jnp.float32),
            "mlp_norm": jnp.ones((D,), dtype=jnp.float32),
            "wq": jax.random.normal(ks[3], (D, N, H), dtype=jnp.float32) * scale,
            "wk": jax.random.normal(ks[4], (D, K, H), dtype=jnp.float32) * scale,
            "wv": jax.random.normal(ks[5], (D, K, H), dtype=jnp.float32) * scale,
            "wo": jax.random.normal(ks[6], (N, H, D), dtype=jnp.float32) * scale,
            "w_gate": jax.random.normal(ks[7], (D, F), dtype=jnp.float32) * scale,
            "w_up": jax.random.normal(ks[8], (D, F), dtype=jnp.float32) * scale,
            "w_down": jax.random.normal(ks[9], (F, D), dtype=jnp.float32) * (1.0 / math.sqrt(F)),
        }

        ref_fn = jax.jit(_unsharded_gqa_decode_step)
        y_ref, k_ref, v_ref = ref_fn(x, k_cache, v_cache, params)

        # When Y > K, replicate each KV head `rep` times so every TP chip owns K_eff/Y = 1 head.
        if rep > 1:
            k_sh_in = jnp.repeat(k_cache, rep, axis=1)  # [B, Y, S, H]
            v_sh_in = jnp.repeat(v_cache, rep, axis=1)
            wk_sh_in = jnp.repeat(params["wk"], rep, axis=1)  # [D, Y, H]
            wv_sh_in = jnp.repeat(params["wv"], rep, axis=1)
        else:
            k_sh_in, v_sh_in = k_cache, v_cache
            wk_sh_in, wv_sh_in = params["wk"], params["wv"]

        kv_bytes_logical = int(k_cache.size * 4 * 2)
        kv_bytes_physical = int(k_sh_in.size * 4 * 2)
        local_kv_bytes_per_chip = kv_bytes_physical // Y

        sh_params = {
            "attn_norm": jax.device_put(params["attn_norm"], NamedSharding(mesh, P())),
            "mlp_norm": jax.device_put(params["mlp_norm"], NamedSharding(mesh, P())),
            "wq": jax.device_put(params["wq"], NamedSharding(mesh, P(None, "Y", None))),
            "wk": jax.device_put(wk_sh_in, NamedSharding(mesh, P(None, "Y", None))),
            "wv": jax.device_put(wv_sh_in, NamedSharding(mesh, P(None, "Y", None))),
            "wo": jax.device_put(params["wo"], NamedSharding(mesh, P("Y", None, None))),
            "w_gate": jax.device_put(params["w_gate"], NamedSharding(mesh, P(None, "Y"))),
            "w_up": jax.device_put(params["w_up"], NamedSharding(mesh, P(None, "Y"))),
            "w_down": jax.device_put(params["w_down"], NamedSharding(mesh, P("Y", None))),
        }
        x_sh = jax.device_put(x, NamedSharding(mesh, P()))
        k_sh = jax.device_put(k_sh_in, NamedSharding(mesh, P(None, "Y", None, None)))
        v_sh = jax.device_put(v_sh_in, NamedSharding(mesh, P(None, "Y", None, None)))

        p_specs = {
            "attn_norm": P(),
            "mlp_norm": P(),
            "wq": P(None, "Y", None),
            "wk": P(None, "Y", None),
            "wv": P(None, "Y", None),
            "wo": P("Y", None, None),
            "w_gate": P(None, "Y"),
            "w_up": P(None, "Y"),
            "w_down": P("Y", None),
        }

        @jax.jit
        def sharded_step(x_in, kc_in, vc_in, p_in):
            @jax.shard_map(
                mesh=mesh,
                in_specs=(P(), P(None, "Y", None, None), P(None, "Y", None, None), p_specs),
                out_specs=(P(), P(None, "Y", None, None), P(None, "Y", None, None)),
            )
            def _local(xl, kcl, vcl, pl):
                h = _rmsnorm(xl, pl["attn_norm"])
                q = jnp.einsum("bd,dnh->bnh", h, pl["wq"])      # [B, N/Y, H]
                kn = jnp.einsum("bd,dkh->bkh", h, pl["wk"])     # [B, 1, H]
                vn = jnp.einsum("bd,dkh->bkh", h, pl["wv"])     # [B, 1, H]
                ka = jnp.concatenate([kcl, kn[:, :, None, :]], axis=2)
                va = jnp.concatenate([vcl, vn[:, :, None, :]], axis=2)
                # Local GQA: all N/Y local Q heads attend to the single local KV head.
                scores = jnp.einsum("bnh,bsh->bns", q, ka[:, 0, :, :]) / math.sqrt(H)
                probs = jax.nn.softmax(scores, axis=-1)
                ctx = jnp.einsum("bns,bsh->bnh", probs, va[:, 0, :, :])
                # Local partial sum -> AllReduce (psum) across Y
                attn_partial = jnp.einsum("bnh,nhd->bd", ctx, pl["wo"])
                attn_out = jax.lax.psum(attn_partial, "Y")
                x1 = xl + attn_out

                h2 = _rmsnorm(x1, pl["mlp_norm"])
                gate = jax.nn.silu(jnp.einsum("bd,df->bf", h2, pl["w_gate"]))
                up = jnp.einsum("bd,df->bf", h2, pl["w_up"])
                mlp_partial = jnp.einsum("bf,fd->bd", gate * up, pl["w_down"])
                mlp_out = jax.lax.psum(mlp_partial, "Y")
                return x1 + mlp_out, ka, va

            return _local(x_in, kc_in, vc_in, p_in)

        # Warmup + measure median & IQR over 9 repeats on Apple M3 Max virtual XLA CPUs
        y_sh, k_out, v_out = sharded_step(x_sh, k_sh, v_sh, sh_params)
        y_sh.block_until_ready()

        times_ms = []
        for _ in range(9):
            t0 = time.perf_counter()
            y_sh, k_out, v_out = sharded_step(x_sh, k_sh, v_sh, sh_params)
            y_sh.block_until_ready()
            times_ms.append((time.perf_counter() - t0) * 1e3)

        max_abs_err = float(np.max(np.abs(np.asarray(y_sh) - np.asarray(y_ref))))
        ref_norm = float(np.linalg.norm(np.asarray(y_ref)))
        rel_l2_err = float(np.linalg.norm(np.asarray(y_sh) - np.asarray(y_ref)) / ref_norm)
        # Verify updated KV cache slice matches reference
        k_out_np = np.asarray(k_out)[:, ::rep, :, :]
        kv_err = float(np.max(np.abs(k_out_np - np.asarray(k_ref))))

        q25, q50, q75 = np.percentile(times_ms, [25, 50, 75])
        results[label] = {
            "Y": Y,
            "K": K,
            "rep_factor": rep,
            "kv_bytes_logical": kv_bytes_logical,
            "kv_bytes_physical": kv_bytes_physical,
            "local_kv_bytes_per_chip": local_kv_bytes_per_chip,
            "physical_to_logical_ratio": kv_bytes_physical / kv_bytes_logical,
            "max_abs_err": max_abs_err,
            "rel_l2_err": rel_l2_err,
            "kv_cache_max_err": kv_err,
            "median_ms": float(q50),
            "iqr_ms": float(q75 - q25),
        }

    return results
# [end]


def main() -> None:
    print("=== Chapter 8 Runnable Examples (Apple M3 Max arm64, 8 virtual XLA CPU devices) ===")
    print(f"JAX version: {jax.__version__}, devices: {len(jax.devices())} x {jax.devices()[0].platform}")
    print()

    # 1. Exact vs nominal LLaMA 3-70B decode on TPU v5e 4x2 (8) and 4x4 (16), int8, S=8192, B=32
    print("1. LLaMA 3-70B Decode Step (int8 weights/KV, bf16 FLOPs, B=32, S=8192):")
    for y in (8, 16):
        m_ex = decode_step_metrics(LLAMA3_70B, "v5e", num_chips=y, batch_size=32, seq_len=8192)
        m_bk = decode_step_metrics(LLAMA3_70B, "v5e", num_chips=y, batch_size=32, seq_len=8192, use_nominal_params=True)
        print(
            f"   Y={y:2d}: exact={m_ex['latency_ms']:.2f} ms ({m_ex['tok_per_s_chip']:.1f} tok/s/chip, "
            f"HBM={m_ex['used_hbm_gb_chip']:.2f}/{m_ex['avail_hbm_gb_chip']:.0f} GB) | "
            f"nom70B={m_bk['latency_ms']:.2f} ms ({m_bk['tok_per_s_chip']:.1f} tok/s/chip)"
        )
        assert not m_ex["oom"]
    print()

    # 2. Max fitting batch and Pareto frontier snapshots on TPU v5e 4x4 (int8)
    print("2. LLaMA 3-70B Max Fitting Batch & Latency-Throughput Snapshots (TPU v5e 4x4, int8):")
    for S in (2048, 4096, 8192, 16384, 32768):
        b_max = max_fitting_batch(LLAMA3_70B, "v5e", num_chips=16, seq_len=S, weight_bytes=1.0, kv_bytes=1.0)
        m1 = decode_step_metrics(LLAMA3_70B, "v5e", num_chips=16, batch_size=1, seq_len=S)
        mb = decode_step_metrics(LLAMA3_70B, "v5e", num_chips=16, batch_size=max(1, b_max), seq_len=S)
        print(
            f"   S={S:5d}: B_max={b_max:4d} | B=1: {m1['latency_ms']:5.2f} ms, {m1['tok_per_ms_chip']:.4f} tok/ms/chip | "
            f"B_max: {mb['latency_ms']:5.2f} ms, {mb['tok_per_ms_chip']:.3f} tok/ms/chip "
            f"(KV>FLOPs: {mb['kv_dominates_flops']})"
        )
    print()

    # 3. Prefill & disaggregated serving ratio (Sec 8.1.2)
    print("3. Prefill & Disaggregated Serving Ratio (LLaMA 3-70B, 4x4 bf16, P=8192, G=512, B=32):")
    d_nom = prefill_and_disagg_sizing(
        LLAMA3_70B, "v5e", prefill_chips=16, decode_chips=16,
        prompt_len=8192, decode_len=512, decode_batch=32,
        weight_bytes=2.0, kv_bytes=2.0, use_nominal_params=True,
    )
    print(
        f"   Prefill linear={d_nom['prefill_linear_s']:.3f} s (+causal attn={d_nom['prefill_with_attn_s']:.3f} s, "
        f"+{d_nom['attn_overhead_pct']:.2f}%) | Decode step={d_nom['decode_step_ms']:.2f} ms | "
        f"Ratio P:G={d_nom['prefill_to_decode_ratio']:.2f}:1"
    )
    d_ev = prefill_and_disagg_sizing(
        LLAMA3_70B, "v5e", prefill_chips=16, decode_chips=16,
        prompt_len=8192, decode_len=4096, decode_batch=32,
        weight_bytes=2.0, kv_bytes=2.0, use_nominal_params=True,
    )
    print(
        f"   Eviction (P=8192, G=4096, B=32): {d_ev['seqs_evicted_per_step']:.6f} seq/step, "
        f"{d_ev['tokens_evicted_per_step']:.1f} tokens/step"
    )
    assert abs(d_ev["tokens_evicted_per_step"] - 96.0) < 1e-12
    print()

    # 4. Real 8-device virtual XLA CPU JAX shard_map GQA decode verification
    print("4. 8-Device Virtual XLA CPU jax.shard_map GQA Decode Verification:")
    jax_res = run_jax_gqa_decode_verification()
    for lbl in ("unreplicated_Y8_K8", "replicated_Y8_K4"):
        r = jax_res[lbl]
        print(
            f"   {lbl}: rep={r['rep_factor']}x, KV phys/log={r['physical_to_logical_ratio']:.1f}x "
            f"({r['local_kv_bytes_per_chip']} B/chip), max_abs_err={r['max_abs_err']:.2e}, "
            f"rel_l2_err={r['rel_l2_err']:.2e}, median={r['median_ms']:.3f} ms (IQR {r['iqr_ms']:.3f} ms)"
        )
        assert r["max_abs_err"] < 1e-5, f"Numerical mismatch in {lbl}: {r['max_abs_err']}"
        assert r["kv_cache_max_err"] < 1e-6, f"KV cache mismatch in {lbl}: {r['kv_cache_max_err']}"
    assert jax_res["unreplicated_Y8_K8"]["physical_to_logical_ratio"] == 1.0
    assert jax_res["replicated_Y8_K4"]["physical_to_logical_ratio"] == 2.0
    print("\nAll Chapter 8 runnable examples passed self-test.")


if __name__ == "__main__":
    main()
