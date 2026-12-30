"""Executable Chapter 4 examples for Austin et al., How to Scale Your Model.

Runs locally on Apple M3 Max (arm64) using Python 3.13, NumPy, and JAX.
Regions delimited by `# [region: name]` and `# [end]` are embedded into ch04.html
via `python3 tools/listings.py --write books/how-to-scale-your-model/ch04.html`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


# [region: forward_backward_flops]
def verify_matmul_vjp_and_flops(
    n_batch: int = 32,
    p_in: int = 64,
    m_out: int = 48,
    seed: int = 4,
) -> dict[str, float]:
    """Verify forward (2NPM) and backward (4NPM) matmul gradients against jax.grad."""
    rng = np.random.default_rng(seed)
    A = jnp.asarray(rng.standard_normal((n_batch, p_in)), dtype=jnp.float32)
    B = jnp.asarray(rng.standard_normal((p_in, m_out)), dtype=jnp.float32)
    # Upstream cotangent dL/dC for linear loss L = sum(C * G)
    G = jnp.asarray(rng.standard_normal((n_batch, m_out)), dtype=jnp.float32)

    def loss_fn(a: jax.Array, b: jax.Array) -> jax.Array:
        return jnp.sum((a @ b) * G)

    val, (dA_jax, dB_jax) = jax.value_and_grad(loss_fn, argnums=(0, 1))(A, B)

    # Analytical reverse-mode matmuls from Section 4.1.1 (book pp. 41-42):
    #   dL/dB = A^T @ (dL/dC)  -> [P, N] @ [N, M] = [P, M], cost 2 N P M FLOPs
    #   dL/dA = (dL/dC) @ B^T  -> [N, M] @ [M, P] = [N, P], cost 2 N P M FLOPs
    dB_manual = A.T @ G
    dA_manual = G @ B.T

    err_dA = float(jnp.max(jnp.abs(dA_jax - dA_manual)))
    err_dB = float(jnp.max(jnp.abs(dB_jax - dB_manual)))
    fwd_flops = 2 * n_batch * p_in * m_out
    bwd_flops = 2 * n_batch * p_in * m_out + 2 * n_batch * p_in * m_out
    return {
        "loss": float(val),
        "err_dA": err_dA,
        "err_dB": err_dB,
        "fwd_flops": float(fwd_flops),
        "bwd_flops": float(bwd_flops),
        "total_flops": float(fwd_flops + bwd_flops),
        "train_to_fwd_ratio": float((fwd_flops + bwd_flops) / fwd_flops),
    }
# [end]


# [region: transformer_accounting]
@dataclass(frozen=True)
class TransformerSpec:
    name: str
    L: int            # number of layers
    D: int            # d_model (embedding dimension)
    F: int            # d_ff (per-expert MLP hidden dimension)
    N: int            # query heads
    K: int            # key/value heads (K=N MHA, 1<K<N GQA, K=1 MQA)
    H: int            # head dimension
    V: int            # vocabulary size
    gated_mlp: bool = True
    tied_embed: bool = False
    n_experts: int = 1       # E=1 for dense, E>1 for MoE
    active_experts: int = 1  # k active experts per token (1 <= k <= E)


def account_transformer(
    spec: TransformerSpec,
    B: int = 1,
    T: int = 4096,
    kv_bytes_per_elem: int = 2,
) -> dict[str, float]:
    """Exact parameter, training FLOPs, and KV-cache accounting (Sections 4.3-4.4)."""
    if T < 1 or spec.K < 1 or spec.N < 1 or spec.n_experts < 1:
        raise ValueError("T, N, K, and n_experts must be positive integers.")
    if spec.K > spec.N or spec.N % spec.K != 0:
        raise ValueError("KV heads K must satisfy 1 <= K <= N and divide N.")
    if spec.active_experts < 1 or spec.active_experts > spec.n_experts:
        raise ValueError("active_experts must satisfy 1 <= k <= E.")

    mlp_mats = 3 if spec.gated_mlp else 2
    # Per-layer MLP params (total across E experts vs active k experts)
    mlp_total_layer = spec.n_experts * mlp_mats * spec.D * spec.F
    mlp_active_layer = spec.active_experts * mlp_mats * spec.D * spec.F
    router_layer = spec.D * spec.n_experts if spec.n_experts > 1 else 0

    # Per-layer Attention QKVO params: W_Q [D,N,H], W_K [D,K,H], W_V [D,K,H], W_O [N,H,D]
    attn_layer = 2 * spec.D * spec.H * (spec.N + spec.K)
    # Two RMSNorm/LayerNorm vectors per layer (plus final norm D)
    norm_layer = 2 * spec.D
    vocab_params = (1 if spec.tied_embed else 2) * spec.D * spec.V

    total_params = spec.L * (mlp_total_layer + router_layer + attn_layer + norm_layer) + spec.D + vocab_params
    active_params = spec.L * (mlp_active_layer + router_layer + attn_layer + norm_layer) + spec.D + vocab_params

    # Training FLOPs (6 * tokens * active matmul weights + 12 * L * B * T^2 * N * H)
    tokens = B * T
    mlp_flops = 6 * tokens * spec.L * (mlp_active_layer + router_layer)
    qkvo_flops = 6 * tokens * spec.L * attn_layer
    attn_dp_flops = 12 * spec.L * B * (T ** 2) * spec.N * spec.H
    unembed_flops = 6 * tokens * spec.D * spec.V
    exact_flops = mlp_flops + qkvo_flops + attn_dp_flops + unembed_flops
    # Non-embedding active params (input embedding lookup has 0 matmul FLOPs; unembed takes 6BTDV)
    active_non_embed = active_params - (spec.D * spec.V if not spec.tied_embed else 0)
    rule_6nt = 6 * tokens * active_non_embed

    # KV cache: 2 (K and V) * L * K * H * bytes per token
    kv_bytes_per_tok = 2 * spec.L * spec.K * spec.H * kv_bytes_per_elem
    kv_bytes_seq = kv_bytes_per_tok * T
    attn_to_matmul = attn_dp_flops / (mlp_flops + qkvo_flops)
    return {
        "total_params": float(total_params),
        "active_params": float(active_params),
        "mlp_flops": float(mlp_flops),
        "qkvo_flops": float(qkvo_flops),
        "attn_dp_flops": float(attn_dp_flops),
        "unembed_flops": float(unembed_flops),
        "exact_flops": float(exact_flops),
        "rule_6nt": float(rule_6nt),
        "attn_to_matmul_ratio": float(attn_to_matmul),
        "kv_bytes_per_tok": float(kv_bytes_per_tok),
        "kv_bytes_seq": float(kv_bytes_seq),
    }
# [end]


# [region: remat_checkpoint]
def compare_remat_policies(
    n_layers: int = 4,
    batch_tokens: int = 16,
    d_model: int = 32,
    d_ff: int = 128,
    seed: int = 11,
) -> dict[str, float]:
    """Compare none, dots-saveable, and full block jax.checkpoint on a gated MLP stack."""
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal((batch_tokens, d_model)), dtype=jnp.float32)
    params = [
        (
            jnp.asarray(rng.standard_normal((d_model, d_ff)) * 0.1, dtype=jnp.float32),
            jnp.asarray(rng.standard_normal((d_model, d_ff)) * 0.1, dtype=jnp.float32),
            jnp.asarray(rng.standard_normal((d_ff, d_model)) * 0.1, dtype=jnp.float32),
        )
        for _ in range(n_layers)
    ]

    def mlp_block(h: jax.Array, w: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        w1, w2, wo = w
        a1 = jax.nn.silu(h @ w1)
        a2 = h @ w2
        return h + (a1 * a2) @ wo

    def run_policy(policy_name: str):
        if policy_name == "none":
            step = mlp_block
        elif policy_name == "dots_only":
            step = jax.checkpoint(
                mlp_block,
                policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable,
            )
        elif policy_name == "block_remat":
            step = jax.checkpoint(mlp_block)
        else:
            raise ValueError(f"Unknown policy: {policy_name}")

        def loss_fn(p_list):
            h = x
            for w in p_list:
                h = step(h, w)
            return jnp.mean(h ** 2)

        grad_fn = jax.jit(jax.grad(loss_fn))
        stablehlo_text = grad_fn.lower(params).as_text()
        dot_count = stablehlo_text.count("stablehlo.dot")
        grads = grad_fn(params)
        return grads, dot_count

    g_none, dots_none = run_policy("none")
    g_dots, dots_only = run_policy("dots_only")
    g_block, dots_block = run_policy("block_remat")

    max_diff_dots = max(
        float(jnp.max(jnp.abs(a - b)))
        for layer_a, layer_b in zip(g_none, g_dots)
        for a, b in zip(layer_a, layer_b)
    )
    max_diff_block = max(
        float(jnp.max(jnp.abs(a - b)))
        for layer_a, layer_b in zip(g_none, g_block)
        for a, b in zip(layer_a, layer_b)
    )
    return {
        "dots_none": float(dots_none),
        "dots_saveable": float(dots_only),
        "dots_block_remat": float(dots_block),
        "max_grad_diff_dots": max_diff_dots,
        "max_grad_diff_block": max_diff_block,
    }
# [end]


# [region: flash_attention_tiled]
def flash_attention_forward(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    B_r: int = 16,
    B_c: int = 16,
    causal: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tiled online-softmax Flash Attention (Appendix A, Algorithm 1 loop structure).

    Handles arbitrary sequence lengths T, S (including T=1 and non-dividing B_r, B_c)
    and optional causal masking without materializing the full [T, S] attention matrix.
    Shapes: Q[T, d], K[S, d], V[S, d] -> O[T, d], m[T], l[T].
    """
    T, d = Q.shape
    S = K.shape[0]
    dtype = np.result_type(Q.dtype, K.dtype, V.dtype, np.float32)
    scale = dtype.type(1.0 / math.sqrt(d))
    zero = dtype.type(0.0)
    neg_inf = dtype.type(-np.inf)

    O = np.zeros((T, d), dtype=dtype)
    l = np.zeros((T,), dtype=dtype)
    m = np.full((T,), neg_inf, dtype=dtype)

    for j0 in range(0, S, B_c):
        j1 = min(j0 + B_c, S)
        K_j = K[j0:j1].astype(dtype, copy=False)  # [b_c, d] loaded once into on-chip SRAM/VMEM
        V_j = V[j0:j1].astype(dtype, copy=False)  # [b_c, d]
        k_idx = np.arange(j0, j1)[None, :]

        for i0 in range(0, T, B_r):
            i1 = min(i0 + B_r, T)
            if causal and j0 > i1 - 1:
                continue  # entire tile lies strictly above the causal diagonal

            Q_i = Q[i0:i1].astype(dtype, copy=False)
            S_ij = (Q_i @ K_j.T) * scale  # [b_r, b_c] stays on chip

            if causal:
                q_idx = np.arange(i0, i1)[:, None]
                S_ij = np.where(k_idx <= q_idx, S_ij, neg_inf)

            m_tilde = np.max(S_ij, axis=1)  # [b_r]
            # Guard rows where every key in this tile is masked out (-inf)
            valid = np.isfinite(m_tilde)
            safe_m_tilde = np.where(valid, m_tilde, zero)
            P_tilde = np.where(
                valid[:, None],
                np.exp(S_ij - safe_m_tilde[:, None]),
                zero,
            )
            l_tilde = np.sum(P_tilde, axis=1)

            m_old = m[i0:i1]
            l_old = l[i0:i1]
            O_old = O[i0:i1]

            m_new = np.maximum(m_old, m_tilde)
            safe_m_new = np.where(np.isfinite(m_new), m_new, zero)
            alpha = np.where(np.isfinite(m_old), np.exp(m_old - safe_m_new), zero)
            beta = np.where(valid, np.exp(safe_m_tilde - safe_m_new), zero)

            l_new = alpha * l_old + beta * l_tilde
            # Rescale running numerator and accumulate current tile contribution
            inv_l_new = np.where(l_new > zero, dtype.type(1.0) / l_new, zero)
            O[i0:i1] = (
                (alpha * l_old)[:, None] * O_old
                + beta[:, None] * (P_tilde @ V_j)
            ) * inv_l_new[:, None]
            m[i0:i1] = m_new
            l[i0:i1] = l_new

    return O, m, l


def verify_flash_vjp_identity(T: int = 37, S: int = 41, d: int = 16, seed: int = 7) -> dict[str, float]:
    """Verify Flash Attention equivalence and the Appendix A VJP contraction identity."""
    rng = np.random.default_rng(seed)
    Q = rng.standard_normal((T, d))
    K = rng.standard_normal((S, d))
    V = rng.standard_normal((S, d))
    dO = rng.standard_normal((T, d))

    # Reference dense attention
    scale = 1.0 / math.sqrt(d)
    logits = (Q @ K.T) * scale
    logits_shift = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(logits_shift) / np.sum(np.exp(logits_shift), axis=1, keepdims=True)
    O_ref = probs @ V

    # Non-dividing tile sizes B_r=11, B_c=13
    O_flash, _, _ = flash_attention_forward(Q, K, V, B_r=11, B_c=13, causal=False)
    err_noncausal = float(np.max(np.abs(O_flash - O_ref)))

    # Causal check on square T=S=37 with non-dividing B_r=11, B_c=13
    K_sq = rng.standard_normal((T, d))
    V_sq = rng.standard_normal((T, d))
    logits_c = (Q @ K_sq.T) * scale
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    logits_c = np.where(mask, -np.inf, logits_c)
    logits_c_s = logits_c - np.max(logits_c, axis=1, keepdims=True)
    probs_c = np.exp(logits_c_s) / np.sum(np.exp(logits_c_s), axis=1, keepdims=True)
    O_ref_c = probs_c @ V_sq
    O_flash_c, _, _ = flash_attention_forward(Q, K_sq, V_sq, B_r=11, B_c=13, causal=True)
    err_causal = float(np.max(np.abs(O_flash_c - O_ref_c)))

    # Appendix A VJP identity (book p. 50): sum_j S_ij * dS_ij == sum_d dO_id * O_id
    dS = dO @ V.T
    lhs = np.sum(probs * dS, axis=1)
    rhs = np.sum(dO * O_ref, axis=1)
    vjp_err = float(np.max(np.abs(lhs - rhs)))

    return {
        "err_noncausal": err_noncausal,
        "err_causal": err_causal,
        "vjp_identity_err": vjp_err,
    }
# [end]


def main() -> None:
    print("Chapter 4 executable examples (Apple M3 Max arm64, NumPy + JAX CPU)")
    print("=" * 72)

    # 1. Forward vs backward FLOPs and exact jax.grad check
    r1 = verify_matmul_vjp_and_flops()
    assert r1["err_dA"] < 1e-4, f"dA mismatch: {r1['err_dA']}"
    assert r1["err_dB"] < 1e-4, f"dB mismatch: {r1['err_dB']}"
    assert r1["train_to_fwd_ratio"] == 3.0
    print(
        f"[1] Matmul VJP check (N=32, P=64, M=48): "
        f"fwd={int(r1['fwd_flops']):,} bwd={int(r1['bwd_flops']):,} "
        f"total={int(r1['total_flops']):,} (ratio={r1['train_to_fwd_ratio']:.1f}x) "
        f"max_err_dA={r1['err_dA']:.2e} max_err_dB={r1['err_dB']:.2e}"
    )

    # 2. Transformer accounting across real architectures
    models = [
        TransformerSpec("LLaMA-3-8B", L=32, D=4096, F=14336, N=32, K=8, H=128, V=128256),
        TransformerSpec("LLaMA-3-70B", L=80, D=8192, F=28672, N=64, K=8, H=128, V=128256),
        TransformerSpec("Gemma-2-27B", L=46, D=4608, F=36864, N=32, K=16, H=128, V=256000, tied_embed=True),
        TransformerSpec(
            "Mixtral-8x7B", L=32, D=4096, F=14336, N=32, K=8, H=128, V=32000,
            n_experts=8, active_experts=2,
        ),
    ]
    print("\n[2] Real architecture accounting (B=1, T=8192, bf16 KV):")
    for m in models:
        acc = account_transformer(m, B=1, T=8192, kv_bytes_per_elem=2)
        print(
            f"  {m.name:14s} total={acc['total_params']/1e9:6.2f}B "
            f"active={acc['active_params']/1e9:6.2f}B "
            f"attn/matmul={acc['attn_to_matmul_ratio']*100:5.2f}% "
            f"KV/tok={acc['kv_bytes_per_tok']/1024:6.1f} KiB "
            f"KV@8k={acc['kv_bytes_seq']/1024**3:5.2f} GiB"
        )

    # 3. JAX gradient checkpointing comparison
    r3 = compare_remat_policies()
    assert r3["max_grad_diff_dots"] < 1e-5
    assert r3["max_grad_diff_block"] < 1e-5
    assert r3["dots_saveable"] == r3["dots_none"]
    assert r3["dots_block_remat"] > r3["dots_none"]
    print(
        f"\n[3] JAX jax.checkpoint on 4-layer gated MLP (3 matmuls/layer): "
        f"StableHLO dots none={int(r3['dots_none'])} dots_saveable={int(r3['dots_saveable'])} "
        f"block_remat={int(r3['dots_block_remat'])} "
        f"max_diff_dots={r3['max_grad_diff_dots']:.2e} max_diff_block={r3['max_grad_diff_block']:.2e}"
    )

    # 4. Flash Attention tiled online-softmax and VJP identity
    r4 = verify_flash_vjp_identity()
    assert r4["err_noncausal"] < 1e-12
    assert r4["err_causal"] < 1e-12
    assert r4["vjp_identity_err"] < 1e-12
    # Guard T=1 decode edge case
    rng = np.random.default_rng(19)
    q1 = rng.standard_normal((1, 16))
    k1 = rng.standard_normal((29, 16))
    v1 = rng.standard_normal((29, 16))
    o1_f, _, _ = flash_attention_forward(q1, k1, v1, B_r=8, B_c=7, causal=False)
    sc = (q1 @ k1.T) / math.sqrt(16)
    p1 = np.exp(sc - np.max(sc)) / np.sum(np.exp(sc - np.max(sc)))
    err_t1 = float(np.max(np.abs(o1_f - p1 @ v1)))
    assert err_t1 < 1e-12
    print(
        f"\n[4] Flash Attention tiled online softmax (T=37, S=41, d=16, Br=11, Bc=13): "
        f"err_noncausal={r4['err_noncausal']:.2e} err_causal={r4['err_causal']:.2e} "
        f"err_T1={err_t1:.2e} vjp_identity_err={r4['vjp_identity_err']:.2e}"
    )
    print("\nAll Chapter 4 example self-tests passed.")


if __name__ == "__main__":
    main()
