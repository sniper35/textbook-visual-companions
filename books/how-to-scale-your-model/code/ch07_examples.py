"""Chapter 7 implementation examples: All about Transformer inference.

Austin et al., *How to Scale Your Model: A Systems View of LLMs on TPUs*
(Google DeepMind, 2025), Chapter 7 (book pp. 77-101, PDF pp. 78-102).

Runs locally on Apple M3 Max (arm64) using `.venv/bin/python` with JAX 0.12.1
on 8 virtual XLA CPU devices (`XLA_FLAGS="--xla_force_host_platform_device_count=8"`).
No physical Cloud TPU hardware or remote GPU box is required.
"""
from __future__ import annotations

import math
import os

# Enable 8 virtual XLA CPU devices before JAX initializes its backend.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

from collections import OrderedDict
from dataclasses import dataclass
import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P


# [region: roofline_pareto]
@dataclass(frozen=True)
class HardwareSpec:
    name: str
    hbm_bytes: float          # HBM capacity per chip (bytes)
    hbm_bw: float             # HBM bandwidth per chip (B/s)
    flops_bf16: float         # Peak bf16 MXU FLOPs/s per chip
    flops_int8: float         # Peak int8 MXU OPs/s per chip
    ici_bidi_bw: float        # Bidirectional ICI BW per axis (B/s)
    ici_hop_lat_s: float = 1e-6  # Fixed latency per ring hop (s)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    L: int     # layers
    D: int     # d_model
    F: int     # d_ff
    N: int     # query heads
    K: int     # KV heads
    H: int     # head dim
    V: int     # vocab size
    mlp_mats: int = 3          # 3 for SwiGLU/gated MLP, 2 for standard MLP
    tied_vocab: bool = False   # True if input and output embeddings are shared

    @property
    def total_params(self) -> int:
        mlp = self.L * self.mlp_mats * self.D * self.F
        attn = self.L * 2 * self.D * self.H * (self.N + self.K)
        vocab = (1 if self.tied_vocab else 2) * self.V * self.D
        return mlp + attn + vocab

    def kv_bytes_per_token(self, kv_dtype_bytes: float) -> float:
        return 2.0 * kv_dtype_bytes * self.L * self.K * self.H


def decode_step_metrics(
    model: ModelSpec,
    hw: HardwareSpec,
    n_chips: int,
    batch_size: int,
    seq_len: int,
    w_bytes: float = 2.0,
    kv_bytes: float = 2.0,
    act_is_int8: bool = False,
) -> dict[str, float]:
    """Exact Chapter 7 Eq. (4) analytical decode latency, throughput, and HBM."""
    n_chips = max(1, int(n_chips))
    B = max(1, int(batch_size))
    S = max(1, int(seq_len))

    param_bytes = model.total_params * w_bytes
    kv_per_seq = model.kv_bytes_per_token(kv_bytes) * S
    total_kv_bytes = B * kv_per_seq
    total_hbm_bytes = param_bytes + total_kv_bytes
    slice_hbm_bytes = n_chips * hw.hbm_bytes

    total_bw = n_chips * hw.hbm_bw
    peak_flops = n_chips * (hw.flops_int8 if act_is_int8 else hw.flops_bf16)

    # Attention is always HBM bandwidth-bound during decode (I = S/(S+1) ~ 1).
    t_attn = total_kv_bytes / total_bw
    # Linear projections (MLP + QKV/O) follow the compute/HBM roofline.
    t_mlp_math = (2.0 * B * model.total_params) / peak_flops
    t_mlp_hbm = param_bytes / total_bw
    t_mlp = max(t_mlp_math, t_mlp_hbm)
    t_step = t_attn + t_mlp

    # Critical batch size where MLP transitions from HBM-bound to compute-bound.
    b_crit = (w_bytes * peak_flops) / (2.0 * total_bw)

    return {
        "B": float(B),
        "S": float(S),
        "param_gb": param_bytes / 1e9,
        "kv_gb": total_kv_bytes / 1e9,
        "total_hbm_gb": total_hbm_bytes / 1e9,
        "fits_hbm": float(total_hbm_bytes <= slice_hbm_bytes),
        "t_attn_ms": t_attn * 1e3,
        "t_mlp_math_ms": t_mlp_math * 1e3,
        "t_mlp_hbm_ms": t_mlp_hbm * 1e3,
        "t_step_ms": t_step * 1e3,
        "throughput_tok_s": B / t_step,
        "tok_s_per_chip": (B / t_step) / n_chips,
        "b_crit": b_crit,
    }
# [end]


# [region: kv_cache_tp_jax]
def init_gqa_block(
    key: jax.Array, D: int, F: int, N: int, K: int, H: int
) -> dict[str, jax.Array]:
    """Initialize one GQA + SwiGLU Transformer block in float32."""
    ks = jax.random.split(key, 7)
    s_d = 1.0 / math.sqrt(D)
    s_f = 1.0 / math.sqrt(F)
    return {
        "W_Q": jax.random.normal(ks[0], (D, N, H), jnp.float32) * s_d,
        "W_K": jax.random.normal(ks[1], (D, K, H), jnp.float32) * s_d,
        "W_V": jax.random.normal(ks[2], (D, K, H), jnp.float32) * s_d,
        "W_O": jax.random.normal(ks[3], (N, H, D), jnp.float32) * s_d,
        "W_gate": jax.random.normal(ks[4], (D, F), jnp.float32) * s_d,
        "W_up": jax.random.normal(ks[5], (D, F), jnp.float32) * s_d,
        "W_down": jax.random.normal(ks[6], (F, D), jnp.float32) * s_f,
    }


def dense_prefill_reference(
    x: jax.Array, params: dict[str, jax.Array]
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Unsharded full-sequence causal GQA + SwiGLU block: x[B, T, D]."""
    B, T, _ = x.shape
    N, H = params["W_Q"].shape[1], params["W_Q"].shape[2]
    K = params["W_K"].shape[1]
    M = N // K

    q = jnp.einsum("btd,dnh->btnh", x, params["W_Q"]).reshape(B, T, K, M, H)
    k = jnp.einsum("btd,dkh->btkh", x, params["W_K"])
    v = jnp.einsum("btd,dkh->btkh", x, params["W_V"])

    scores = jnp.einsum("btkmh,bskh->btkms", q, k) / math.sqrt(H)
    mask = jnp.tril(jnp.ones((T, T), dtype=bool))
    scores = jnp.where(mask[None, :, None, None, :], scores, -1e9)
    probs = jax.nn.softmax(scores, axis=-1)

    attn_out = jnp.einsum("btkms,bskh->btkmh", probs, v).reshape(B, T, N, H)
    h = x + jnp.einsum("btnh,nhd->btd", attn_out, params["W_O"])
    gate = jax.nn.silu(jnp.einsum("btd,df->btf", h, params["W_gate"]))
    up = jnp.einsum("btd,df->btf", h, params["W_up"])
    out = h + jnp.einsum("btf,fd->btd", gate * up, params["W_down"])
    return out, k, v


def make_2d_kv_decode_step(mesh: Mesh, K: int, N: int):
    """Section 7.3.3 12-line KV batch-sharded decode step on 2D mesh (Z, Y).

    Total TP degree is |Z| * |Y| > K. Weights shard across both Z and Y:
      W_Q[D, N_{ZY}, H], W_O[N_{ZY}, H, D], W_gate/up[D, F_{ZY}], W_down[F_{ZY}, D].
    KV caches shard heads along Y (size K) and batch along Z (avoiding replication):
      K_cache[B_Z, S, K_Y, H], V_cache[B_Z, S, K_Y, H].
    Two AllToAll collectives over Z switch activations between head-sharded
    and batch-sharded layouts around dot-product attention.
    """
    Z = mesh.shape["z"]
    Y = mesh.shape["y"]
    assert K % Y == 0 and N % (Y * Z) == 0
    K_local = K // Y
    M_global = N // K
    assert M_global % Z == 0

    @jax.jit
    def decode_step(x_tok, k_cache, v_cache, params, step_idx):
        def body(x_loc, k_loc, v_loc, wq, wk, wv, wo, wg, wu, wd):
            # x_loc: [B, D] replicated; k_loc/v_loc: [B/Z, S, K/Y, H]
            B_full, D = x_loc.shape
            B_z = B_full // Z
            H = wq.shape[2]
            M_z = M_global // Z

            # 1. Project Q sharded over (Y, Z): shape [B, K/Y, M/Z, H]
            q_yz = jnp.einsum("bd,dnh->bnh", x_loc, wq).reshape(
                B_full, K_local, M_z, H
            )
            # 2. AllToAll along Z: split B across Z, gather M across Z -> [B/Z, K/Y, M, H]
            q_bz = jax.lax.all_to_all(
                q_yz.reshape(Z, B_z, K_local, M_z, H),
                axis_name="z",
                split_axis=0,
                concat_axis=2,
            ).reshape(B_z, K_local, M_global, H)

            # 3. Project new token's K, V on batch slice [B/Z, D] and write slot step_idx
            z_id = jax.lax.axis_index("z")
            x_bz = jax.lax.dynamic_slice_in_dim(x_loc, z_id * B_z, B_z, axis=0)
            k_new = jnp.einsum("bd,dkh->bkh", x_bz, wk)
            v_new = jnp.einsum("bd,dkh->bkh", x_bz, wv)
            k_loc = k_loc.at[:, step_idx, :, :].set(k_new)
            v_loc = v_loc.at[:, step_idx, :, :].set(v_new)

            # 4. Local GQA dot-product attention against stationary sharded KV cache
            S = k_loc.shape[1]
            valid = jnp.arange(S) <= step_idx
            scores = jnp.einsum("bkmh,bskh->bkms", q_bz, k_loc) / math.sqrt(H)
            scores = jnp.where(valid[None, None, None, :], scores, -1e9)
            probs = jax.nn.softmax(scores, axis=-1)
            o_bz = jnp.einsum("bkms,bskh->bkmh", probs, v_loc)

            # 5. AllToAll along Z back to head-sharded [B, K/Y, M/Z, H]
            o_yz = jax.lax.all_to_all(
                o_bz.reshape(B_z, K_local, Z, M_z, H),
                axis_name="z",
                split_axis=2,
                concat_axis=0,
            ).reshape(B_full, K_local * M_z, H)

            # 6. Output projection + AllReduce across (Y, Z)
            proj = jnp.einsum("bnh,nhd->bd", o_yz, wo)
            h = x_loc + jax.lax.psum(proj, axis_name=("y", "z"))

            # 7. Megatron-sharded SwiGLU MLP across (Y, Z) + AllReduce
            g_loc = jax.nn.silu(jnp.einsum("bd,df->bf", h, wg))
            u_loc = jnp.einsum("bd,df->bf", h, wu)
            mlp_part = jnp.einsum("bf,fd->bd", g_loc * u_loc, wd)
            out = h + jax.lax.psum(mlp_part, axis_name=("y", "z"))
            return out, k_loc, v_loc

        fn = jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(
                P(),                   # x_tok[B, D] replicated
                P("z", None, "y", None),  # k_cache[B_Z, S, K_Y, H]
                P("z", None, "y", None),  # v_cache[B_Z, S, K_Y, H]
                P(None, ("y", "z"), None),  # W_Q[D, N_{YZ}, H]
                P(None, "y", None),         # W_K[D, K_Y, H]
                P(None, "y", None),         # W_V[D, K_Y, H]
                P(("y", "z"), None, None),  # W_O[N_{YZ}, H, D]
                P(None, ("y", "z")),        # W_gate[D, F_{YZ}]
                P(None, ("y", "z")),        # W_up[D, F_{YZ}]
                P(("y", "z"), None),        # W_down[F_{YZ}, D]
            ),
            out_specs=(P(), P("z", None, "y", None), P("z", None, "y", None)),
        )
        return fn(
            x_tok, k_cache, v_cache,
            params["W_Q"], params["W_K"], params["W_V"], params["W_O"],
            params["W_gate"], params["W_up"], params["W_down"],
        )

    return decode_step
# [end]


# [region: speculative_sampling]
def expected_speculative_tokens(alpha: float, K: int) -> float:
    """Analytical expected tokens per verification step (Leviathan et al., 2023).

    Guarded at alpha = 0 (returns 1.0) and alpha = 1 (returns K + 1.0).
    """
    K = max(0, int(K))
    if K == 0 or alpha <= 0.0:
        return 1.0
    if abs(1.0 - alpha) < 1e-12:
        return float(K + 1)
    return (1.0 - alpha ** (K + 1)) / (1.0 - alpha)


def speculative_step_sample(
    p: np.ndarray, q: np.ndarray, rng: np.random.Generator
) -> tuple[int, bool]:
    """Single-token exact Metropolis-Hastings speculative draw from target p using draft q.

    1. Sample x ~ q.
    2. Accept x with probability min(1, p(x) / q(x)).
    3. On rejection, sample from the normalized positive residual max(0, p - q).
    Theorem: marginal P(output = v) == p(v) identically for every token v.
    """
    x = int(rng.choice(len(q), p=q))
    accept_prob = min(1.0, float(p[x]) / max(float(q[x]), 1e-30))
    if rng.random() < accept_prob:
        return x, True
    residual = np.maximum(0.0, p - q)
    residual_sum = float(residual.sum())
    if residual_sum <= 0.0:
        return x, True
    residual /= residual_sum
    return int(rng.choice(len(p), p=residual)), False
# [end]


# [region: paged_kv_prefix]
class PagedPrefixCache:
    """Block-paged KV allocator with LRU prefix-tree (trie) reuse."""

    def __init__(self, num_blocks: int, block_size: int = 16):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks: list[int] = list(range(num_blocks))
        # OrderedDict acts as LRU map: prefix_tuple -> block_id
        self.prefix_to_block: OrderedDict[tuple[int, ...], int] = OrderedDict()

    def allocate_sequence(self, tokens: list[int]) -> dict[str, int]:
        n_toks = len(tokens)
        n_blocks = (n_toks + self.block_size - 1) // self.block_size
        hit_tokens = 0
        blocks_used: list[int] = []

        for b in range(n_blocks):
            chunk = tuple(tokens[b * self.block_size : (b + 1) * self.block_size])
            key = tuple(tokens[: (b + 1) * self.block_size])
            is_full = len(chunk) == self.block_size
            if is_full and key in self.prefix_to_block:
                blk_id = self.prefix_to_block[key]
                self.prefix_to_block.move_to_end(key)
                blocks_used.append(blk_id)
                hit_tokens += self.block_size
            else:
                if not self.free_blocks:
                    if not self.prefix_to_block:
                        raise MemoryError(
                            "PagedPrefixCache exhausted: no free or evictable KV blocks."
                        )
                    # Evict least recently used prefix block
                    _, evicted_id = self.prefix_to_block.popitem(last=False)
                    self.free_blocks.append(evicted_id)
                blk_id = self.free_blocks.pop()
                blocks_used.append(blk_id)
                if is_full:
                    self.prefix_to_block[key] = blk_id

        padded_slots = n_blocks * self.block_size
        waste_slots = padded_slots - n_toks
        return {
            "tokens": n_toks,
            "blocks": len(blocks_used),
            "hit_tokens": hit_tokens,
            "prefill_tokens": n_toks - hit_tokens,
            "waste_slots": waste_slots,
        }
# [end]


def main() -> None:
    print("=== Chapter 7 Implementation Examples Self-Test ===")
    print(f"Environment: Apple M3 Max (arm64), JAX {jax.__version__}, "
          f"{jax.device_count()} virtual XLA CPU devices")

    # 1. Roofline & Pareto frontier verification (LLaMA 2-13B MHA vs 1:5 GQA)
    tpu_v5e = HardwareSpec("TPU v5e", 16e9, 8.1e11, 1.97e14, 3.94e14, 9.0e10)
    llama2_13b_mha = ModelSpec("LLaMA 2-13B MHA", 40, 5120, 13824, 40, 40, 128, 32000)
    llama2_13b_gqa = ModelSpec("LLaMA 2-13B 1:5 GQA", 40, 5120, 13824, 40, 8, 128, 32000)

    mha_b16 = decode_step_metrics(llama2_13b_mha, tpu_v5e, n_chips=8, batch_size=16, seq_len=8192)
    gqa_b64 = decode_step_metrics(llama2_13b_gqa, tpu_v5e, n_chips=8, batch_size=64, seq_len=8192)
    print(f"\n[1] Roofline Pareto (8x TPU v5e, bf16, S=8192):")
    print(f"    MHA B=16: HBM={mha_b16['total_hbm_gb']:.2f} GB (fits={bool(mha_b16['fits_hbm'])}), "
          f"step={mha_b16['t_step_ms']:.2f} ms, thr={mha_b16['throughput_tok_s']:.1f} tok/s")
    print(f"    GQA B=64: HBM={gqa_b64['total_hbm_gb']:.2f} GB (fits={bool(gqa_b64['fits_hbm'])}), "
          f"step={gqa_b64['t_step_ms']:.2f} ms, thr={gqa_b64['throughput_tok_s']:.1f} tok/s")
    assert mha_b16["fits_hbm"] == 0.0 and gqa_b64["fits_hbm"] == 1.0
    assert abs(mha_b16["b_crit"] - 243.20987654320987) < 1e-6

    # 2. Real 8-device JAX shard_map 2D KV batch-sharded incremental decode (Y=4, Z=2, K=4, N=16)
    mesh = Mesh(np.array(jax.devices()).reshape(2, 4), ("z", "y"))
    B, T_seq, D, F, N_heads, K_heads, H_dim = 4, 12, 64, 128, 16, 4, 16
    key = jax.random.PRNGKey(2026)
    k_p, k_x = jax.random.split(key)
    params = init_gqa_block(k_p, D, F, N_heads, K_heads, H_dim)
    x_seq = jax.random.normal(k_x, (B, T_seq, D), jnp.float32)

    ref_out, ref_k, ref_v = dense_prefill_reference(x_seq, params)
    decode_fn = make_2d_kv_decode_step(mesh, K=K_heads, N=N_heads)

    k_cache = jnp.zeros((B, T_seq, K_heads, H_dim), jnp.float32)
    v_cache = jnp.zeros((B, T_seq, K_heads, H_dim), jnp.float32)
    outs = []
    for t in range(T_seq):
        y_t, k_cache, v_cache = decode_fn(x_seq[:, t, :], k_cache, v_cache, params, t)
        outs.append(y_t)
    sharded_out = jnp.stack(outs, axis=1)

    max_out_err = float(jnp.max(jnp.abs(sharded_out - ref_out)))
    max_k_err = float(jnp.max(jnp.abs(k_cache - ref_k)))
    max_v_err = float(jnp.max(jnp.abs(v_cache - ref_v)))
    print(f"\n[2] Real 8-device JAX shard_map (Z=2 batch-KV, Y=4 head-KV, TP=8 > K=4):")
    print(f"    Max |decode - prefill| output error : {max_out_err:.3e}")
    print(f"    Max |K_cache - ref_K| error         : {max_k_err:.3e}")
    print(f"    Max |V_cache - ref_V| error         : {max_v_err:.3e}")
    assert max_out_err < 1e-5, f"output mismatch: {max_out_err}"
    assert max_k_err < 1e-5 and max_v_err < 1e-5

    # 3. Exact non-greedy speculative sampling verification (200,000 draws)
    rng = np.random.default_rng(707)
    p = np.array([0.42, 0.25, 0.16, 0.10, 0.05, 0.02], dtype=np.float64)
    q = np.array([0.28, 0.35, 0.12, 0.15, 0.07, 0.03], dtype=np.float64)
    alpha_exact = float(np.minimum(p, q).sum())
    n_draws = 200_000
    counts = np.zeros(len(p), dtype=np.int64)
    accepted = 0
    for _ in range(n_draws):
        tok, ok = speculative_step_sample(p, q, rng)
        counts[tok] += 1
        accepted += int(ok)
    emp_p = counts / n_draws
    emp_alpha = accepted / n_draws
    tv_dist = 0.5 * float(np.abs(emp_p - p).sum())
    se_alpha = math.sqrt(alpha_exact * (1.0 - alpha_exact) / n_draws)
    print(f"\n[3] Speculative Sampling Exactness ({n_draws:,} draws):")
    print(f"    Analytical alpha = sum min(p,q) = {alpha_exact:.4f}, "
          f"empirical = {emp_alpha:.4f} (SE = {se_alpha:.4f})")
    print(f"    Total variation distance TV(emp, p) = {tv_dist:.5f}")
    assert abs(emp_alpha - alpha_exact) < 5.0 * se_alpha
    assert tv_dist < 0.005
    assert expected_speculative_tokens(0.0, 5) == 1.0
    assert expected_speculative_tokens(1.0, 5) == 6.0

    # 4. PagedAttention + LRU Prefix Cache
    cache = PagedPrefixCache(num_blocks=16, block_size=16)
    system_prompt = list(range(100, 148))  # 48 tokens = 3 full blocks
    r1 = cache.allocate_sequence(system_prompt + list(range(1000, 1021)))  # 69 tokens
    r2 = cache.allocate_sequence(system_prompt + list(range(2000, 2013)))  # 61 tokens
    print(f"\n[4] PagedAttention + Prefix Cache (block_size=16):")
    print(f"    Req 1 (69 tok): blocks={r1['blocks']}, hit={r1['hit_tokens']}, "
          f"prefill={r1['prefill_tokens']}, internal waste={r1['waste_slots']} slots")
    print(f"    Req 2 (61 tok): blocks={r2['blocks']}, hit={r2['hit_tokens']}, "
          f"prefill={r2['prefill_tokens']}, internal waste={r2['waste_slots']} slots")
    assert r1["hit_tokens"] == 0 and r1["prefill_tokens"] == 69 and r1["waste_slots"] == 11
    assert r2["hit_tokens"] == 48 and r2["prefill_tokens"] == 13 and r2["waste_slots"] == 3
    print("\nALL CHAPTER 7 EXAMPLE SELF-TESTS PASSED.")


if __name__ == "__main__":
    main()
