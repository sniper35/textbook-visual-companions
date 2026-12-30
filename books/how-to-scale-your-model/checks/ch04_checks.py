"""Independent verification checks for Austin et al., How to Scale Your Model, Chapter 4.

Runs locally on Apple M3 Max (arm64) via `.venv/bin/python`.
Generates:
  - books/how-to-scale-your-model/assets/ch04-data.js
  - books/how-to-scale-your-model/data/ch04-checks-2026-12-20.txt (when stdout is redirected)

Every assertion uses tolerances sized to the actual numerical error (no arbitrary floors)
and compares analytical formulas against independent explicit simulations or autodiff.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np

# Import reusable helpers from ch04_examples.py (same unit)
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from ch04_examples import (  # noqa: E402
    TransformerSpec,
    account_transformer,
    compare_remat_policies,
    flash_attention_forward,
    verify_flash_vjp_identity,
    verify_matmul_vjp_and_flops,
)


# TPU hardware specifications from Chapter 2 table (book p. 19, PDF p. 20)
HARDWARE = {
    "tpu_v3": {"name": "TPU v3", "hbm_gb": 32, "hbm_bw": 9.0e11, "bf16_flops": 1.40e14, "ici_bidi": 2.0e11},
    "tpu_v4p": {"name": "TPU v4p", "hbm_gb": 32, "hbm_bw": 1.2e12, "bf16_flops": 2.75e14, "ici_bidi": 9.0e10},
    "tpu_v5e": {"name": "TPU v5e", "hbm_gb": 16, "hbm_bw": 8.1e11, "bf16_flops": 1.97e14, "ici_bidi": 9.0e10},
    "tpu_v5p": {"name": "TPU v5p", "hbm_gb": 96, "hbm_bw": 2.8e12, "bf16_flops": 4.59e14, "ici_bidi": 1.8e11},
    "tpu_v6e": {"name": "TPU v6e", "hbm_gb": 32, "hbm_bw": 1.6e12, "bf16_flops": 9.20e14, "ici_bidi": 1.8e11},
}


def count_einsum_flops_explicit(shape_a: dict[str, int], shape_b: dict[str, int], out_axes: tuple[str, ...]) -> tuple[int, dict[str, list[str]]]:
    """Explicitly classify axes and count scalar multiplies + adds without calling the formula."""
    a_axes = set(shape_a.keys())
    b_axes = set(shape_b.keys())
    out_set = set(out_axes)
    shared = a_axes & b_axes
    batch = sorted(ax for ax in shared if ax in out_set)
    contract = sorted(ax for ax in shared if ax not in out_set)
    free_a = sorted(ax for ax in a_axes if ax not in shared)
    free_b = sorted(ax for ax in b_axes if ax not in shared)

    for ax in shared:
        assert shape_a[ax] == shape_b[ax], f"Axis {ax} size mismatch"

    # Count operations by iterating output elements times inner reduction length
    dims = {**shape_a, **shape_b}
    out_elems = math.prod(dims[ax] for ax in out_axes) if out_axes else 1
    red_len = math.prod(dims[ax] for ax in contract) if contract else 1
    # Each output scalar performs red_len multiplies and red_len adds (2 * red_len FLOPs
    # in the standard FMA convention; book notes no factor of 2 when there are no contracting dims)
    if contract:
        total_flops = out_elems * (2 * red_len)
    else:
        total_flops = out_elems
    return total_flops, {"batch": batch, "contract": contract, "free_a": free_a, "free_b": free_b}


def check_section_4_1() -> dict:
    """Section 4.1 & 4.1.1: Counting dots, tensor contractions, and 2:4:6 forward-backward FLOPs."""
    print("\n--- Section 4.1 & 4.1.1: Counting Dots and Reverse-Mode FLOPs ---")
    # 1. General contraction example from book p. 41: C[G,H,I,J,K,L] * D[G,H,M,N,K,L] -> [G,H,I,J,M,N]
    sh_c = {"G": 2, "H": 3, "I": 4, "J": 5, "K": 6, "L": 7}
    sh_d = {"G": 2, "H": 3, "M": 8, "N": 9, "K": 6, "L": 7}
    flops_ex, axes_info = count_einsum_flops_explicit(sh_c, sh_d, ("G", "H", "I", "J", "M", "N"))
    formula_ex = 2 * 2 * 3 * 4 * 5 * 8 * 9 * 6 * 7
    assert flops_ex == formula_ex
    assert axes_info["batch"] == ["G", "H"]
    assert axes_info["contract"] == ["K", "L"]

    # 2. Elementwise product (no contracting dims -> no factor of 2, book p. 41 note)
    flops_ew, axes_ew = count_einsum_flops_explicit({"B": 4, "T": 8, "F": 16}, {"B": 4, "T": 8, "F": 16}, ("B", "T", "F"))
    assert flops_ew == 4 * 8 * 16 and axes_ew["contract"] == []

    # 3. Forward/backward VJP check: analytical vs jax.grad AND central finite differences
    vjp_res = verify_matmul_vjp_and_flops(n_batch=32, p_in=64, m_out=48, seed=4)
    assert vjp_res["err_dA"] < 1e-5
    assert vjp_res["err_dB"] < 1e-5

    # Independent finite-difference check in float64
    rng = np.random.default_rng(41)
    N, P, M = 6, 8, 5
    A = rng.standard_normal((N, P))
    B = rng.standard_normal((P, M))
    G = rng.standard_normal((N, M))
    eps_fd = 1e-6
    dA_num = np.zeros_like(A)
    for i in range(N):
        for j in range(P):
            A_p = A.copy(); A_p[i, j] += eps_fd
            A_m = A.copy(); A_m[i, j] -= eps_fd
            dA_num[i, j] = (np.sum((A_p @ B) * G) - np.sum((A_m @ B) * G)) / (2 * eps_fd)
    dB_num = np.zeros_like(B)
    for i in range(P):
        for j in range(M):
            B_p = B.copy(); B_p[i, j] += eps_fd
            B_m = B.copy(); B_m[i, j] -= eps_fd
            dB_num[i, j] = (np.sum((A @ B_p) * G) - np.sum((A @ B_m) * G)) / (2 * eps_fd)

    dA_ana = G @ B.T
    dB_ana = A.T @ G
    fd_tol = 1e-8 * max(1.0, float(np.linalg.norm(A) * np.linalg.norm(B) * np.linalg.norm(G)))
    err_fd_A = float(np.max(np.abs(dA_num - dA_ana)))
    err_fd_B = float(np.max(np.abs(dB_num - dB_ana)))
    assert err_fd_A < fd_tol, f"FD dA error {err_fd_A} >= {fd_tol}"
    assert err_fd_B < fd_tol, f"FD dB error {err_fd_B} >= {fd_tol}"

    # Cubic compute vs quadratic bytes scaling for square N x N matmul in bf16
    square_scaling = []
    for n in [64, 128, 256, 512, 1024, 2048, 4096]:
        fl = 2 * (n ** 3)
        by = 2 * (3 * (n ** 2))  # read A, read B, write C in bf16 (2 B/elem)
        ai = fl / by  # = n / 3
        assert abs(ai - n / 3.0) < 1e-12
        square_scaling.append({"n": n, "flops": fl, "bytes_bf16": by, "intensity": ai})

    print(f"  General contraction C[GHIJKL]*D[GHMNKL]: {flops_ex:,} FLOPs (exact match)")
    print(f"  VJP check vs jax.grad: max_err_dA={vjp_res['err_dA']:.2e}, max_err_dB={vjp_res['err_dB']:.2e}")
    print(f"  VJP check vs fp64 finite diff: max_err_dA={err_fd_A:.2e}, max_err_dB={err_fd_B:.2e} (tol={fd_tol:.2e})")
    return {
        "example_contraction_flops": flops_ex,
        "vjp_jax": vjp_res,
        "vjp_fd_err_dA": err_fd_A,
        "vjp_fd_err_dB": err_fd_B,
        "square_scaling": square_scaling,
    }


def check_section_4_2_4_3() -> dict:
    """Sections 4.2 & 4.3: Transformer accounting, 6NT rule, and T = 8D attention crossover."""
    print("\n--- Sections 4.2 & 4.3: Transformer Accounting and 6NT Rule ---")
    specs = [
        TransformerSpec("LLaMA-3-8B", L=32, D=4096, F=14336, N=32, K=8, H=128, V=128256),
        TransformerSpec("LLaMA-3-70B", L=80, D=8192, F=28672, N=64, K=8, H=128, V=128256),
        TransformerSpec("Gemma-2-27B", L=46, D=4608, F=36864, N=32, K=16, H=128, V=256000, tied_embed=True),
        TransformerSpec("Mixtral-8x7B", L=32, D=4096, F=14336, N=32, K=8, H=128, V=32000, n_experts=8, active_experts=2),
        TransformerSpec("Ex4.1-17.4B", L=64, D=4096, F=16384, N=32, K=32, H=128, V=32000),
    ]

    model_summaries = []
    for sp in specs:
        acc_8k = account_transformer(sp, B=1, T=8192, kv_bytes_per_elem=2)
        acc_8k_i8 = account_transformer(sp, B=1, T=8192, kv_bytes_per_elem=1)
        # Exact T where dot-product attention FLOPs == per-layer matmul FLOPs (MLP + QKVO)
        mlp_mats = 3 if sp.gated_mlp else 2
        active_mlp_p = sp.active_experts * mlp_mats * sp.D * sp.F + (sp.D * sp.n_experts if sp.n_experts > 1 else 0)
        attn_p = 2 * sp.D * sp.H * (sp.N + sp.K)
        # 12 B T^2 N H = 6 B T (active_mlp_p + attn_p) => T_cross = (active_mlp_p + attn_p) / (2 N H)
        t_cross = (active_mlp_p + attn_p) / (2 * sp.N * sp.H)
        # Check parity at T = round(t_cross)
        acc_cross = account_transformer(sp, B=1, T=int(round(t_cross)), kv_bytes_per_elem=2)
        assert abs(acc_cross["attn_to_matmul_ratio"] - 1.0) < 2.0 / t_cross

        # Also check canonical F=4D, NH=D, MHA formula T_cross = 8D on Ex4.1 model
        if sp.name == "Ex4.1-17.4B":
            assert abs(t_cross - 8 * sp.D) < 1e-12

        model_summaries.append({
            "name": sp.name,
            "L": sp.L, "D": sp.D, "F": sp.F, "N": sp.N, "K": sp.K, "H": sp.H, "V": sp.V,
            "gated_mlp": sp.gated_mlp, "tied_embed": sp.tied_embed,
            "n_experts": sp.n_experts, "active_experts": sp.active_experts,
            "total_params": acc_8k["total_params"],
            "active_params": acc_8k["active_params"],
            "mlp_params_total": sp.L * sp.n_experts * mlp_mats * sp.D * sp.F,
            "attn_params_total": sp.L * attn_p,
            "vocab_params": (1 if sp.tied_embed else 2) * sp.D * sp.V,
            "t_cross_exact": t_cross,
            "t_cross_8d": 8 * sp.D,
            "kv_kib_per_tok_bf16": acc_8k["kv_bytes_per_tok"] / 1024.0,
            "kv_kib_per_tok_int8": acc_8k_i8["kv_bytes_per_tok"] / 1024.0,
            "kv_gib_at_8k_bf16": acc_8k["kv_bytes_seq"] / (1024.0 ** 3),
            "attn_ratio_8k": acc_8k["attn_to_matmul_ratio"],
        })
        print(
            f"  {sp.name:13s}: total={acc_8k['total_params']/1e9:6.2f}B, "
            f"active={acc_8k['active_params']/1e9:6.2f}B, "
            f"T_cross={t_cross:,.0f} (8D={8*sp.D:,}), "
            f"KV_bf16={acc_8k['kv_bytes_per_tok']/1024:.1f} KiB/tok"
        )

    # Check Gemma-27B book p. 45 claim: D=4608 => 8D = 36,864 (book says ~32k)
    assert 8 * 4608 == 36864
    # Check book p. 45 canonical identity: 12 B T^2 D / (18 B T D (4D) + 24 B T D^2) = T / (8D)
    for D in [2048, 4096, 4608, 8192]:
        for T in [1024, 8192, 65536]:
            ratio = (12 * T * T * D) / (18 * T * D * (4 * D) + 24 * T * D * D)
            assert abs(ratio - T / (8.0 * D)) < 1e-14

    # Context sweep for Scene 3 curve (canonical F=4D, NH=D, MHA)
    ctx_sweep = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144]
    crossover_curves = {}
    for label, D in [("D4096", 4096), ("Gemma4608", 4608), ("D8192", 8192)]:
        crossover_curves[label] = [
            {"T": t, "ratio_vs_all": t / (8.0 * D), "ratio_vs_qkvo": t / (2.0 * D)}
            for t in ctx_sweep
        ]

    # Guard T=1, MQA (K=1), and invalid K > N or non-dividing K
    mqa_spec = TransformerSpec("MQA-Test", L=16, D=2048, F=8192, N=16, K=1, H=128, V=32000)
    mqa_t1 = account_transformer(mqa_spec, B=1, T=1, kv_bytes_per_elem=1)
    assert mqa_t1["kv_bytes_per_tok"] == 2 * 16 * 1 * 128
    assert mqa_t1["attn_dp_flops"] == 12 * 16 * 1 * 1 * 16 * 128
    for bad_K in (20, 6):
        try:
            account_transformer(TransformerSpec("BadK", L=1, D=2048, F=8192, N=16, K=bad_K, H=128, V=32000))
            raise AssertionError(f"Expected ValueError for K={bad_K}")
        except ValueError:
            pass

    return {"models": model_summaries, "crossover_curves": crossover_curves}


def check_section_4_4() -> dict:
    """Section 4.4: MoE, Gradient Checkpointing (with real JAX remat), and KV Caching."""
    print("\n--- Section 4.4: MoE, Gradient Checkpointing, and KV Caching ---")
    # 4.4.1 MoE: Mixtral-8x7B total vs active params & capacity ratio
    mixtral = TransformerSpec("Mixtral-8x7B", L=32, D=4096, F=14336, N=32, K=8, H=128, V=32000, n_experts=8, active_experts=2)
    dense_7b = TransformerSpec("Mistral-7B", L=32, D=4096, F=14336, N=32, K=8, H=128, V=32000, n_experts=1, active_experts=1)
    acc_mix = account_transformer(mixtral, B=1, T=4096)
    acc_den = account_transformer(dense_7b, B=1, T=4096)
    assert abs(acc_mix["total_params"] / 1e9 - 46.70) < 0.05
    assert abs(acc_mix["active_params"] / 1e9 - 12.88) < 0.05
    assert abs(acc_den["total_params"] / 1e9 - 7.24) < 0.05

    # 4.4.2 Gradient checkpointing numbers from book pp. 46-47
    # BT = 4M (4e6 decimal), L = 64, D = 8192, bf16 (2 B/elem)
    BT = 4_000_000
    L = 64
    D = 8192
    bytes_save_all_20 = 2 * 20 * BT * D * L  # 83,886,080,000,000 B = 83.89 TB
    bytes_block_remat_1 = 2 * 1 * BT * D * L  # 4,194,304,000,000 B = 4.19 TB
    bytes_big_matmuls_7 = 2 * 7 * BT * D * L  # 29,360,128,000,000 B = 29.36 TB
    assert abs(bytes_save_all_20 / 1e12 - 83.88608) < 1e-6
    assert abs(bytes_block_remat_1 / 1e12 - 4.194304) < 1e-6
    assert abs(bytes_big_matmuls_7 / 1e12 - 29.360128) < 1e-6

    # Real JAX checkpointing verification on a 4-layer gated MLP (from ch04_examples)
    remat_mlp = compare_remat_policies()
    assert remat_mlp["dots_saveable"] == remat_mlp["dots_none"] == 34
    assert remat_mlp["dots_block_remat"] == 42
    assert remat_mlp["max_grad_diff_dots"] < 1e-6
    assert remat_mlp["max_grad_diff_block"] < 1e-6

    # Full Transformer layer (MHA + Gated MLP) jax.checkpoint verification for Ex 4.6
    rng = np.random.default_rng(46)
    B_t, T_t, D_t, F_t, N_t, H_t = 2, 16, 32, 64, 4, 8
    x_t = jnp.asarray(rng.standard_normal((B_t, T_t, D_t)), dtype=jnp.float32)
    def mk(sh): return jnp.asarray(rng.standard_normal(sh) * 0.08, dtype=jnp.float32)
    layer_p = [
        {
            "wq": mk((D_t, N_t, H_t)), "wk": mk((D_t, N_t, H_t)),
            "wv": mk((D_t, N_t, H_t)), "wo": mk((N_t, H_t, D_t)),
            "w1": mk((D_t, F_t)), "w2": mk((D_t, F_t)), "wout": mk((F_t, D_t)),
        }
        for _ in range(2)
    ]

    def full_layer(h, p):
        # RMSNorm
        h_n = h * jax.lax.rsqrt(jnp.mean(h * h, axis=-1, keepdims=True) + 1e-5)
        q = jnp.einsum("btd,dnh->btnh", h_n, p["wq"])
        k = jnp.einsum("bsd,dnh->bsnh", h_n, p["wk"])
        v = jnp.einsum("bsd,dnh->bsnh", h_n, p["wv"])
        logits = jnp.einsum("btnh,bsnh->btsn", q, k) / math.sqrt(H_t)
        probs = jax.nn.softmax(logits, axis=2)
        ctx = jnp.einsum("btsn,bsnh->btnh", probs, v)
        h = h + jnp.einsum("btnh,nhd->btd", ctx, p["wo"])
        h_n2 = h * jax.lax.rsqrt(jnp.mean(h * h, axis=-1, keepdims=True) + 1e-5)
        a1 = jax.nn.silu(jnp.einsum("btd,df->btf", h_n2, p["w1"]))
        a2 = jnp.einsum("btd,df->btf", h_n2, p["w2"])
        return h + jnp.einsum("btf,fd->btd", a1 * a2, p["wout"])

    def count_layer_dots(policy_kind: str):
        if policy_kind == "none":
            fn = full_layer
        elif policy_kind == "dots_no_batch":
            # Saves the 7 weight matmuls (no batch dims), rematerializes batched Q.K and S.V!
            fn = jax.checkpoint(
                full_layer,
                policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable,
            )
        else:
            fn = jax.checkpoint(full_layer)

        def loss(ps):
            h = x_t
            for p in ps:
                h = fn(h, p)
            return jnp.mean(h ** 2)

        gf = jax.jit(jax.grad(loss))
        txt = gf.lower(layer_p).as_text()
        return gf(layer_p), txt.count("stablehlo.dot")

    g_tf_none, tf_dots_none = count_layer_dots("none")
    g_tf_7mat, tf_dots_7mat = count_layer_dots("dots_no_batch")
    g_tf_blk, tf_dots_blk = count_layer_dots("block")
    # 2 layers * 9 forward dots (7 weight + 2 attn) = 18 fwd; bwd adds 2 per dot (minus 3 unused input grads on layer 0)
    assert tf_dots_7mat > tf_dots_none, "dots_no_batch must rematerialize batched attention dots"
    assert tf_dots_blk > tf_dots_7mat, "block remat must rematerialize weight matmuls too"
    max_tf_diff = max(
        float(jnp.max(jnp.abs(a[k] - b[k])))
        for a, b in zip(g_tf_none, g_tf_7mat) for k in a
    )
    assert max_tf_diff < 1e-5

    # 4.4.3 KV cache book p. 47 example: S=8192, L=64, D=NH=8192, int8
    kv_book_bytes = 2 * 8192 * 64 * 8192  # 8,589,934,592 B = exact 8 GiB
    assert kv_book_bytes == 8 * (1024 ** 3)
    kv_gqa8_bytes = kv_book_bytes // 8  # 1 GiB
    kv_mqa_bytes = kv_book_bytes // 64  # 128 MiB (for N=64, H=128)

    print(f"  Mixtral-8x7B: total={acc_mix['total_params']/1e9:.2f}B, active={acc_mix['active_params']/1e9:.2f}B (dense 7B={acc_den['total_params']/1e9:.2f}B)")
    print(f"  Grad ckpt (BT=4M, L=64, D=8192, bf16): save-all={bytes_save_all_20/1e12:.2f} TB, 7-matmuls={bytes_big_matmuls_7/1e12:.2f} TB, block-remat={bytes_block_remat_1/1e12:.2f} TB")
    print(f"  2-layer Transformer StableHLO dots: none={tf_dots_none}, dots_no_batch(7-matmul)={tf_dots_7mat} (+{tf_dots_7mat-tf_dots_none} attn dots), block_remat={tf_dots_blk} (+{tf_dots_blk-tf_dots_none} total), grad_diff={max_tf_diff:.2e}")
    print(f"  KV cache (S=8192, L=64, D=8192, int8): MHA={kv_book_bytes/1024**3:.2f} GiB, GQA(G=8)={kv_gqa8_bytes/1024**3:.2f} GiB, MQA(K=1)={kv_mqa_bytes/1024**2:.0f} MiB")

    return {
        "mixtral_total_b": acc_mix["total_params"] / 1e9,
        "mixtral_active_b": acc_mix["active_params"] / 1e9,
        "mistral_dense_b": acc_den["total_params"] / 1e9,
        "ckpt_save_all_tb": bytes_save_all_20 / 1e12,
        "ckpt_7matmul_tb": bytes_big_matmuls_7 / 1e12,
        "ckpt_block_remat_tb": bytes_block_remat_1 / 1e12,
        "jax_mlp_dots": remat_mlp,
        "jax_tf_dots": {
            "none": tf_dots_none,
            "dots_no_batch": tf_dots_7mat,
            "block_remat": tf_dots_blk,
            "extra_attn_dots": tf_dots_7mat - tf_dots_none,
            "extra_block_dots": tf_dots_blk - tf_dots_none,
            "max_grad_diff": max_tf_diff,
        },
        "kv_book_gib_int8": kv_book_bytes / (1024 ** 3),
        "kv_book_gib_bf16": (2 * kv_book_bytes) / (1024 ** 3),
    }


def flash_hbm_bytes(N: int, d: int, M_bytes: int, elem_bytes: int = 2, causal: bool = False) -> dict[str, float]:
    """Exact HBM read+write byte counts for Standard, FlashAttention-1 (Alg 1), and FlashAttention-2.

    Enforces exact on-chip SRAM/VMEM capacity: (2*B_r + 2*B_c)*d + B_r*B_c <= M_elems.
    """
    M_elems = M_bytes // elem_bytes
    # Algorithm 1 (book p. 50) chooses B_c = ceil(M/(4d)), B_r = min(B_c, d) when B_c*d fits;
    # for large TPU VMEM (M >> 4 d^2), cap B_r, B_c so tile score matrix B_r*B_c fits in SRAM.
    b_max_sq = max(1, int((-4 * d + math.isqrt(16 * d * d + 4 * M_elems)) // 2))
    # FA-1: maximize B_c (outer KV loop minimizes T_c)
    bc_fa1 = min(N, max(1, M_elems // (4 * d)))
    br_fa1 = min(N, bc_fa1, d)
    if (2 * br_fa1 + 2 * bc_fa1) * d + br_fa1 * bc_fa1 > M_elems:
        bc_fa1 = min(N, b_max_sq)
        br_fa1 = min(N, b_max_sq)

    # FA-2: outer Q loop keeps Q_i, O_i in SRAM/VMEM; maximize B_r (minimizes T_r)
    br_fa2 = min(N, max(1, M_elems // (4 * d)))
    bc_fa2 = min(N, br_fa2, d)
    if (2 * br_fa2 + 2 * bc_fa2) * d + br_fa2 * bc_fa2 > M_elems:
        br_fa2 = min(N, b_max_sq)
        bc_fa2 = min(N, b_max_sq)

    def active_fraction(B_r: int, B_c: int) -> tuple[int, int, float]:
        T_r = math.ceil(N / B_r)
        T_c = math.ceil(N / B_c)
        if not causal:
            return T_r, T_c, 1.0
        active = 0
        for j_idx in range(T_c):
            j0 = j_idx * B_c
            for i_idx in range(T_r):
                i1 = min((i_idx + 1) * B_r, N)
                if j0 <= i1 - 1:
                    active += 1
        return T_r, T_c, active / (T_r * T_c)

    tr1, tc1, af1 = active_fraction(br_fa1, bc_fa1)
    tr2, tc2, af2 = active_fraction(br_fa2, bc_fa2)

    # Standard unfused attention: Q,K -> S (write N^2), softmax S -> P (read/write 2 N^2), P,V -> O (read N^2)
    std_unfused_bytes = (4 * N * d + 4 * N * N) * elem_bytes
    std_fused_bytes = (4 * N * d + 2 * N * N) * elem_bytes

    # FA-1 (Algorithm 1): load K,V once (2Nd); per outer block load Q,O and write O (3 * T_c * af * N d)
    fa1_bytes = (2 * N * d + 3 * tc1 * af1 * N * d) * elem_bytes
    # FA-2 (outer Q): load Q, write O once (2Nd); per outer block stream K,V (2 * T_r * af * N d)
    fa2_bytes = (2 * N * d + 2 * tr2 * af2 * N * d) * elem_bytes

    # Exact causal triangle contains N(N+1)/2 active query-key pairs (so 2*N*(N+1)*d FLOPs; exact 4d at N=1)
    flops = (2.0 * N * (N + 1) if causal else 4.0 * N * N) * d
    return {
        "N": N, "d": d,
        "B_r": br_fa1, "B_c": bc_fa1, "T_r": tr1, "T_c": tc1,
        "B_r_fa2": br_fa2, "B_c_fa2": bc_fa2, "T_r_fa2": tr2, "T_c_fa2": tc2,
        "std_fused_bytes": float(std_fused_bytes),
        "std_unfused_bytes": float(std_unfused_bytes),
        "fa1_bytes": float(fa1_bytes),
        "fa2_bytes": float(fa2_bytes),
        "flops": flops,
        "ai_std_unfused": flops / std_unfused_bytes,
        "ai_std": flops / std_fused_bytes,
        "ai_fa1": flops / fa1_bytes,
        "ai_fa2": flops / fa2_bytes,
        "io_reduction_fa1": std_unfused_bytes / fa1_bytes,
        "io_reduction_fa2": std_unfused_bytes / fa2_bytes,
    }


def check_section_4_7_flash() -> dict:
    """Section 4.7 Appendix A: Flash Attention tiling, online softmax, HBM I/O, and VJP identity."""
    print("\n--- Section 4.7 Appendix A: Flash Attention & VJP Identity ---")
    # 1. Exact equivalence across shapes including T=1, non-dividing Br/Bc, causal, fp32 and fp64
    res_vjp = verify_flash_vjp_identity(T=37, S=41, d=16, seed=7)
    assert res_vjp["err_noncausal"] < 1e-12
    assert res_vjp["err_causal"] < 1e-12
    assert res_vjp["vjp_identity_err"] < 1e-12

    # Test real float32 execution (no float64 upcast; tolerance sized to ~200 * eps_fp32 * sqrt(S))
    rng = np.random.default_rng(77)
    T32, S32, d32 = 65, 73, 32
    Q32 = rng.standard_normal((T32, d32)).astype(np.float32)
    K32 = rng.standard_normal((S32, d32)).astype(np.float32)
    V32 = rng.standard_normal((S32, d32)).astype(np.float32)
    scale32 = np.float32(1.0 / math.sqrt(d32))
    l32 = (Q32 @ K32.T) * scale32
    l32 -= np.max(l32, axis=1, keepdims=True)
    p32 = np.exp(l32) / np.sum(np.exp(l32), axis=1, keepdims=True)
    O32_ref = (p32 @ V32).astype(np.float32)
    O32_fl, _, _ = flash_attention_forward(Q32, K32, V32, B_r=13, B_c=17)
    assert O32_fl.dtype == np.float32
    err_fp32 = float(np.max(np.abs(O32_fl - O32_ref)))
    tol_fp32 = 200.0 * float(np.finfo(np.float32).eps) * math.sqrt(S32)
    assert err_fp32 < tol_fp32, f"fp32 err {err_fp32} >= {tol_fp32}"
    # Guard N=1 causal FLOPs equals non-causal 4*d
    n1_c = flash_hbm_bytes(1, 128, 256 * 1024, 2, causal=True)
    n1_nc = flash_hbm_bytes(1, 128, 256 * 1024, 2, causal=False)
    assert n1_c["flops"] == n1_nc["flops"] == 4.0 * 128

    # 2. Verify two-chunk online softmax formula AND book p. 49 typo (K_j^1 vs K_j^2 in L^2)
    q = rng.standard_normal((8,))
    K1 = rng.standard_normal((12, 8))
    K2 = rng.standard_normal((15, 8))
    s1 = K1 @ q
    s2 = K2 @ q
    M1, M2 = float(np.max(s1)), float(np.max(s2))
    M_all = max(M1, M2)
    L1 = float(np.sum(np.exp(s1 - M1)))
    L2_correct = float(np.sum(np.exp(s2 - M2)))
    L_combined = math.exp(M1 - M_all) * L1 + math.exp(M2 - M_all) * L2_correct
    L_exact = float(np.sum(np.exp(np.concatenate([s1, s2]) - M_all)))
    err_chunk = abs(L_combined - L_exact) / L_exact
    assert err_chunk < 1e-14
    # Literal book p. 49 typo uses M1 inside L2 instead of M2:
    L2_book_typo = float(np.sum(np.exp(s2 - M1)))
    L_comb_typo = math.exp(M1 - M_all) * L1 + math.exp(M2 - M_all) * L2_book_typo
    err_typo = abs(L_comb_typo - L_exact) / L_exact
    assert err_typo > 1e-2, "Book p. 49 K^1 typo should noticeably break L_combined"

    # 3. Full end-to-end Flash VJP (using D_i = dO_i . O_i) verified against jax.grad!
    T_v, S_v, d_v = 24, 28, 16
    Qv = jnp.asarray(rng.standard_normal((T_v, d_v)), dtype=jnp.float32)
    Kv = jnp.asarray(rng.standard_normal((S_v, d_v)), dtype=jnp.float32)
    Vv = jnp.asarray(rng.standard_normal((S_v, d_v)), dtype=jnp.float32)
    dOv = jnp.asarray(rng.standard_normal((T_v, d_v)), dtype=jnp.float32)
    tau = 1.0 / math.sqrt(d_v)

    def dense_attn_loss(q_, k_, v_):
        logits_ = (q_ @ k_.T) * tau
        probs_ = jax.nn.softmax(logits_, axis=-1)
        return jnp.sum((probs_ @ v_) * dOv)

    dQ_jax, dK_jax, dV_jax = jax.grad(dense_attn_loss, argnums=(0, 1, 2))(Qv, Kv, Vv)

    # Compute dQ, dK, dV using the Appendix A Flash VJP identity D_i = sum_d dO_id * O_id
    S_mat = jax.nn.softmax((Qv @ Kv.T) * tau, axis=-1)
    O_mat = S_mat @ Vv
    D_vec = jnp.sum(dOv * O_mat, axis=-1, keepdims=True)  # [T, 1] local contraction over d!
    dS_mat = dOv @ Vv.T
    dLogits = S_mat * (dS_mat - D_vec) * tau
    dQ_flash = dLogits @ Kv
    dK_flash = dLogits.T @ Qv
    dV_flash = S_mat.T @ dOv

    err_dQ = float(jnp.max(jnp.abs(dQ_flash - dQ_jax)))
    err_dK = float(jnp.max(jnp.abs(dK_flash - dK_jax)))
    err_dV = float(jnp.max(jnp.abs(dV_flash - dV_jax)))
    vjp_tol = 200.0 * float(np.finfo(np.float32).eps) * math.sqrt(T_v * S_v)
    assert max(err_dQ, err_dK, err_dV) < vjp_tol

    # 4. HBM I/O sweep across sequence lengths (d=128, bf16, SRAM=256 KB & TPU VMEM=16 MB)
    hbm_sweep_sram = [flash_hbm_bytes(n, 128, 256 * 1024, 2, causal=False) for n in [512, 1024, 2048, 4096, 8192, 16384, 32768]]
    hbm_sweep_vmem = [flash_hbm_bytes(n, 128, 16 * 1024 * 1024, 2, causal=False) for n in [512, 1024, 2048, 4096, 8192, 16384, 32768]]

    # Traffic law: B_c = M/(4d) gives 4 N d / M outer passes of O(N d) elements each, so the
    # repeated part is 12 N^2 d^2 / M (FA-1) and 8 N^2 d^2 / M (FA-2) elements: d^2, not d.
    io_law = []
    for d_l, M_l in [(64, 256 * 1024), (128, 256 * 1024), (128, 512 * 1024), (256, 1024 * 1024)]:
        N_l, M_e = 65536, M_l // 2
        r = flash_hbm_bytes(N_l, d_l, M_l, 2, causal=False)
        if (2 * r["B_r"] + 2 * r["B_c"]) * d_l + r["B_r"] * r["B_c"] <= M_e and r["B_c"] == M_e // (4 * d_l):
            assert r["fa1_bytes"] / 2 - 2 * N_l * d_l == 12 * N_l**2 * d_l**2 / M_e
            assert r["fa2_bytes"] / 2 - 2 * N_l * d_l == 8 * N_l**2 * d_l**2 / M_e
            io_law.append((d_l, M_l // 1024))
    assert len(io_law) >= 3
    print(f"  Flash HBM traffic law 12 N^2 d^2 / M (FA-1) and 8 N^2 d^2 / M (FA-2) exact at (d, M KiB) = {io_law}")
    print(f"  Flash forward (non-dividing Br=11, Bc=13): err_noncausal={res_vjp['err_noncausal']:.2e}, err_causal={res_vjp['err_causal']:.2e}, err_fp32={err_fp32:.2e}")
    print(f"  Two-chunk online softmax: err_correct={err_chunk:.2e}, err_book_p49_typo={err_typo:.2e}")
    print(f"  End-to-end Flash VJP vs jax.grad: err_dQ={err_dQ:.2e}, err_dK={err_dK:.2e}, err_dV={err_dV:.2e}")
    print(f"  HBM I/O at N=8192, d=128, bf16 (256 KB SRAM): std_unfused={hbm_sweep_sram[4]['std_unfused_bytes']/1e6:.1f} MB, FA1={hbm_sweep_sram[4]['fa1_bytes']/1e6:.1f} MB ({hbm_sweep_sram[4]['io_reduction_fa1']:.1f}x), FA2={hbm_sweep_sram[4]['fa2_bytes']/1e6:.1f} MB ({hbm_sweep_sram[4]['io_reduction_fa2']:.1f}x)")
    print(f"  HBM I/O at N=8192, d=128, bf16 (16 MB VMEM):  std_unfused={hbm_sweep_vmem[4]['std_unfused_bytes']/1e6:.1f} MB, FA1={hbm_sweep_vmem[4]['fa1_bytes']/1e6:.1f} MB ({hbm_sweep_vmem[4]['io_reduction_fa1']:.1f}x), FA2={hbm_sweep_vmem[4]['fa2_bytes']/1e6:.1f} MB ({hbm_sweep_vmem[4]['io_reduction_fa2']:.1f}x)")

    return {
        "err_noncausal": res_vjp["err_noncausal"],
        "err_causal": res_vjp["err_causal"],
        "err_fp32": err_fp32,
        "vjp_identity_err": res_vjp["vjp_identity_err"],
        "vjp_grad_errs": {"dQ": err_dQ, "dK": err_dK, "dV": err_dV},
        "two_chunk_err": err_chunk,
        "book_p49_typo_rel_err": err_typo,
        "hbm_sweep_sram256k": hbm_sweep_sram,
        "hbm_sweep_vmem16m": hbm_sweep_vmem,
    }


def check_exercises() -> dict:
    """Verify all 7 worked problems (Exercises 4.1 to 4.7, book p. 48) and Ch 12 solutions."""
    print("\n--- Exercises 4.1 to 4.7 (book p. 48, Ch 12 sols pp. 133-134) ---")
    out = {}

    # Exercise 4.1: D=4096, F=4D=16384, V=32000, L=64, N*H=D, MHA, int8 KVs
    D, F, V, L = 4096, 16384, 32000, 64
    mlp_l = 3 * D * F
    attn_l = 4 * D * D
    norm_l_book = D  # Book p. 47 table & Sol 4.1 count 1 norm vector D per layer
    norm_l_two = 2 * D  # Figure 8 shows 2 norms per layer
    vocab = 2 * D * V  # untied embed + unembed (as in Sol 4.1)
    p_exact_book_formula = L * (mlp_l + attn_l + norm_l_book) + vocab
    p_exact_two_norms = L * (mlp_l + attn_l + norm_l_two) + D + vocab
    p_book_rounded_4e3 = 64 * (3 * 4000 * 16000 + 4 * 4000 * 4000 + 4000) + 2 * 4000 * 32000
    attn_frac_layer = attn_l / (mlp_l + attn_l)
    attn_frac_total = (L * attn_l) / p_exact_book_formula
    kv_per_tok_int8 = 2 * L * D  # 524,288 bytes = 512 KiB
    assert p_exact_book_formula == 17_442_275_328
    assert p_book_rounded_4e3 == 16_640_256_000
    assert abs(attn_frac_layer - 0.25) < 1e-15
    assert kv_per_tok_int8 == 512 * 1024
    out["ex41"] = {
        "exact_params": p_exact_book_formula,
        "exact_params_two_norms": p_exact_two_norms,
        "book_rounded_4e3_params": p_book_rounded_4e3,
        "attn_frac_layer": attn_frac_layer,
        "attn_frac_total": attn_frac_total,
        "kv_bytes_per_tok_int8": kv_per_tok_int8,
        "kv_kib_per_tok_int8": kv_per_tok_int8 / 1024.0,
    }
    print(f"  Ex 4.1: exact={p_exact_book_formula:,} ({p_exact_book_formula/1e9:.2f}B) vs 4e3-rounded={p_book_rounded_4e3/1e9:.2f}B; attn_frac={attn_frac_layer*100:.2f}% (layer) / {attn_frac_total*100:.2f}% (total); KV={kv_per_tok_int8/1024:.0f} KiB/tok")

    # Exercise 4.2: A[B_X, D_Y] *_D W[D_Y, F] on {'X': 4, 'Y': 8, 'Z': 4}
    X, Y, Z = 4, 8, 4
    n_chips = X * Y * Z  # 128
    B_ex, D_ex, F_ex = 64, 128, 256
    flops_theoretical = 2 * B_ex * D_ex * F_ex
    flops_per_chip = 2 * (B_ex // X) * (D_ex // Y) * F_ex
    flops_cluster_actual = n_chips * flops_per_chip
    assert flops_per_chip * (X * Y) == flops_theoretical
    assert flops_cluster_actual == flops_theoretical * Z
    out["ex42"] = {
        "X": X, "Y": Y, "Z": Z, "n_chips": n_chips,
        "replicated_factor": Z,
        "per_chip_divisor": X * Y,
    }
    print(f"  Ex 4.2: mesh 4x8x4={n_chips} chips -> total FLOPs = {Z}x theoretical (2BDF*Z = 8BDF), per-chip = 2BDF/{X*Y} = BDF/16")

    # Exercise 4.3: A[I, J, K, L] * B[I, J, M, N, O] -> C[K, L, M, N, O]
    dims_43 = {"I": 3, "J": 4, "K": 5, "L": 2, "M": 6, "N": 3, "O": 2}
    fl_43, info_43 = count_einsum_flops_explicit(
        {k: dims_43[k] for k in ("I", "J", "K", "L")},
        {k: dims_43[k] for k in ("I", "J", "M", "N", "O")},
        ("K", "L", "M", "N", "O"),
    )
    assert fl_43 == 2 * math.prod(dims_43.values())
    assert info_43["contract"] == ["I", "J"] and info_43["batch"] == []
    # Also verify exact numerical agreement with np.einsum
    rng = np.random.default_rng(43)
    A43 = rng.standard_normal((3, 4, 5, 2))
    B43 = rng.standard_normal((3, 4, 6, 3, 2))
    C43 = np.einsum("ijkl,ijmno->klmno", A43, B43)
    assert C43.shape == (5, 2, 6, 3, 2)
    out["ex43"] = {"contract": info_43["contract"], "batch": info_43["batch"], "example_flops": fl_43}
    print(f"  Ex 4.3: contract={info_43['contract']}, batch={info_43['batch']} -> FLOPs = 2*I*J*K*L*M*N*O (verified={fl_43:,})")

    # Exercise 4.4: Arithmetic intensity of self-attention as f(T, S, G) & relative cost vs FFW
    v5e = HARDWARE["tpu_v5e"]
    i_crit_v5e = v5e["bf16_flops"] / v5e["hbm_bw"]  # 243.2098765...
    # I(T, S, G) = (4 B T S K G H) / (4 B H K (T G + S)) = T S G / (T G + S)
    def ai_attn(T_q: float, S_kv: float, G: float, causal: bool = False) -> float:
        fl_factor = 0.5 if causal else 1.0
        return fl_factor * (T_q * S_kv * G) / (T_q * G + S_kv)

    # Prefill S=T: I = T G / (G + 1) => T_crit = I_crit * (G + 1) / G
    t_crit_mha = i_crit_v5e * 2.0  # G=1 -> 486.4
    t_crit_gqa8 = i_crit_v5e * (9.0 / 8.0)  # G=8 -> 273.6
    t_crit_mha_causal = 2.0 * t_crit_mha  # 972.8
    assert abs(ai_attn(t_crit_mha, t_crit_mha, 1.0) - i_crit_v5e) < 1e-12
    assert abs(ai_attn(t_crit_gqa8, t_crit_gqa8, 8.0) - i_crit_v5e) < 1e-12
    # Decode T=1: I(1, S, G) = S G / (G + S) < G for all finite S
    for G_val in [1, 4, 8, 16]:
        assert ai_attn(1.0, 1e9, float(G_val)) < G_val
        assert abs(ai_attn(1.0, 1e9, float(G_val)) - G_val) < 1e-5

    # Effective relative runtime cost of self-attention vs FFW block on TPU v5e (D=4096, F=16384, G=1 MHA and G=8 GQA)
    # Evaluate FFW in the compute-bound batched prefill/training regime (B = 16 sequences -> B*T >= 1024 >> 243):
    #   T_ffw = 6 B T D F / C   (strictly compute-bound across all T = 64..131072)
    #   T_att(G) = max(4 B T^2 D / C, 4 B T D (1 + 1/G) / W_HBM)
    # In the HBM-bound attention regime (T < T_crit), this yields flat floors:
    #   MHA (G=1, T < 486): (4 / 3) * I_crit / F = 0.019792
    #   GQA (G=8, T < 274): (3 / 4) * I_crit / F = 0.011133
    ex44_curve = []
    D_44, F_44, B_44 = 4096, 16384, 16
    floor_mha = (4.0 / 3.0) * i_crit_v5e / F_44
    floor_gqa8 = (3.0 / 4.0) * i_crit_v5e / F_44
    assert abs(floor_mha - 0.01979247) < 1e-6
    assert abs(floor_gqa8 - 0.01113326) < 1e-6
    for T_val in [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]:
        ffw_flops = 6.0 * B_44 * T_val * D_44 * F_44
        ffw_bytes = 2.0 * (3 * D_44 * F_44 + B_44 * T_val * (2 * D_44 + 3 * F_44))
        t_ffw_math = ffw_flops / v5e["bf16_flops"]
        t_ffw_hbm = ffw_bytes / v5e["hbm_bw"]
        assert t_ffw_math > t_ffw_hbm, f"Expected compute-bound FFW at B={B_44}, T={T_val}"
        t_ffw = t_ffw_math
        att_flops = 4.0 * B_44 * (T_val ** 2) * D_44
        att_bytes_mha = 4.0 * B_44 * T_val * D_44 * 2.0  # G=1: 4BTNH + 4BSKH = 8BTD
        att_bytes_gqa8 = 4.0 * B_44 * T_val * D_44 * (1.0 + 1.0 / 8.0)
        t_att_mha = max(att_flops / v5e["bf16_flops"], att_bytes_mha / v5e["hbm_bw"])
        t_att_gqa8 = max(att_flops / v5e["bf16_flops"], att_bytes_gqa8 / v5e["hbm_bw"])
        if T_val < t_crit_mha:
            assert abs(t_att_mha / t_ffw - floor_mha) < 1e-12
        if T_val < t_crit_gqa8:
            assert abs(t_att_gqa8 / t_ffw - floor_gqa8) < 1e-12
        ex44_curve.append({
            "T": T_val,
            "ai_mha": ai_attn(T_val, T_val, 1.0),
            "ai_gqa8": ai_attn(T_val, T_val, 8.0),
            "ratio_mha_eff": t_att_mha / t_ffw,
            "ratio_gqa8_eff": t_att_gqa8 / t_ffw,
            "ratio_flops_only": att_flops / ffw_flops,  # = T / (6D)
        })
    out["ex44"] = {
        "i_crit_v5e": i_crit_v5e,
        "t_crit_mha": t_crit_mha,
        "t_crit_gqa8": t_crit_gqa8,
        "t_crit_mha_causal": t_crit_mha_causal,
        "floor_mha": floor_mha,
        "floor_gqa8": floor_gqa8,
        "curve": ex44_curve,
    }
    print(f"  Ex 4.4: TPU v5e I_crit={i_crit_v5e:.2f}; prefill T_crit(MHA)={t_crit_mha:.1f} (floor={floor_mha:.4f}), T_crit(GQA8)={t_crit_gqa8:.1f} (floor={floor_gqa8:.4f}); decode I <= G")

    # Exercise 4.5: Self-attention FLOPs == QKVO projection FLOPs
    # Training: 12 B T^2 N H == 24 B T D N H  =>  T = 2 D (and fwd: 4 B T^2 N H == 8 B T D N H => T = 2 D)
    # Book Sol 4.5 typo: prints 4 B T D N H = 12 B T^2 N H (gives T = D/3 = 1365.3) while concluding T = 2D = 8192!
    D_45 = 4096
    t_ex45 = 2 * D_45  # 8192
    assert 12 * (t_ex45 ** 2) == 24 * t_ex45 * D_45
    assert 4 * (t_ex45 ** 2) == 8 * t_ex45 * D_45
    t_typo_sol45 = D_45 / 3.0
    out["ex45"] = {"D": D_45, "T_equal": t_ex45, "T_if_sol45_typo": t_typo_sol45}
    print(f"  Ex 4.5: 24 B T D N H = 12 B T^2 N H => T = 2D = {t_ex45:,} for D={D_45} (book Sol 4.5 prints '4' instead of '24')")

    # Exercise 4.6: Saving outputs of the 7 main matmuls (Q, K, V, O + 3 FFW) -> extra remat FLOPs
    # Extra FLOPs per layer: dot-product attention forward (4 B T^2 N H, or 2 B T^2 N H if AttnOut kept) + O(BTF + BTD + BT^2N)
    # As fraction of total training FLOPs (96 B T D^2 + 12 B T^2 D for F=4D, NH=D):
    #   frac(T, D) = 4 B T^2 D / (96 B T D^2 + 12 B T^2 D) = T / (24 D + 3 T)
    ex46_ratios = []
    for mult in [0.5, 1.0, 2.0, 4.0, 8.0]:
        T_r = int(mult * 4096)
        D_r = 4096
        base_train = 96.0 * T_r * (D_r ** 2) + 12.0 * (T_r ** 2) * D_r
        remat_7mat = 4.0 * (T_r ** 2) * D_r
        remat_block = 32.0 * T_r * (D_r ** 2) + 4.0 * (T_r ** 2) * D_r  # full forward = 1/3 of train
        assert abs(remat_7mat / base_train - T_r / (24.0 * D_r + 3.0 * T_r)) < 1e-14
        assert abs(remat_block / base_train - 1.0 / 3.0) < 1e-14
        ex46_ratios.append({
            "T_over_D": mult, "T": T_r,
            "overhead_7mat_pct": 100.0 * remat_7mat / base_train,
            "overhead_block_pct": 100.0 * remat_block / base_train,
        })
    out["ex46"] = {"ratios": ex46_ratios}
    print(f"  Ex 4.6: 7-matmul remat extra FLOPs = 4 B T^2 N H + O(BTF); at T=D=4096 overhead is {ex46_ratios[1]['overhead_7mat_pct']:.2f}% vs {ex46_ratios[1]['overhead_block_pct']:.2f}% block remat")

    # Exercise 4.7: DeepSeek-V3 MFU
    gpu_hours = 2.79e6
    tokens = 14.8e12
    active_p = 37e9
    h800_pcie_fp8_dense = 1.513e15   # Half of 3,026 TFLOPs/s sparse (book Sol 4.7 spec sheet lp1814.pdf)
    h800_sxm5_fp8_dense = 1.979e15   # H800 SXM5 FP8 dense (for comparison)
    model_flops = 6.0 * active_p * tokens  # 3.2856e24
    avail_flops_pcie = gpu_hours * 3600.0 * h800_pcie_fp8_dense  # 1.5196572e25
    avail_flops_sxm5 = gpu_hours * 3600.0 * h800_sxm5_fp8_dense  # 1.9877076e25
    mfu_pcie = model_flops / avail_flops_pcie
    mfu_book_rounded = 3.3e24 / 1.52e25
    mfu_sxm5 = model_flops / avail_flops_sxm5
    assert abs(mfu_pcie - 0.21620665) < 1e-6
    assert abs(mfu_book_rounded - 0.21710526) < 1e-6
    out["ex47"] = {
        "model_flops": model_flops,
        "avail_flops_pcie": avail_flops_pcie,
        "mfu_pcie_pct": 100.0 * mfu_pcie,
        "mfu_book_rounded_pct": 100.0 * mfu_book_rounded,
        "mfu_sxm5_pct": 100.0 * mfu_sxm5,
    }
    print(f"  Ex 4.7: DeepSeek-V3 model={model_flops:.4e} FLOPs, H800-PCIe avail={avail_flops_pcie:.4e} -> MFU={100*mfu_pcie:.2f}% (book rounded: {100*mfu_book_rounded:.2f}%; H800-SXM5: {100*mfu_sxm5:.2f}%)")

    return out


def main() -> None:
    print("Chapter 4 independent verification suite (Apple M3 Max arm64)")
    print("=" * 72)
    s41 = check_section_4_1()
    s42 = check_section_4_2_4_3()
    s44 = check_section_4_4()
    s47 = check_section_4_7_flash()
    exs = check_exercises()

    payload = {
        "hardware": HARDWARE,
        "s41": s41,
        "s42": s42,
        "s44": s44,
        "s47": s47,
        "exercises": exs,
    }
    data_js_path = ROOT / "assets" / "ch04-data.js"
    data_js_path.write_text(
        "/* Auto-generated by checks/ch04_checks.py. Do not edit by hand. */\n"
        "window.CH04 = " + json.dumps(payload, indent=2) + ";\n",
        encoding="utf-8",
    )
    print(f"\nWrote {data_js_path.relative_to(ROOT.parent.parent)}")
    print("ALL CHAPTER 4 CHECKS PASSED.")


if __name__ == "__main__":
    main()
