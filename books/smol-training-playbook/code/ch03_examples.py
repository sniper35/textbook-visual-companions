"""Runnable Python/PyTorch examples for Smol Training Playbook Chapter 3.

Covers:
1. Sparse MoE top-k router comparing auxiliary load-balancing loss (with N_r factor)
   against DeepSeek-V3 style auxiliary-loss-free bias updates, plus SwiGLU MoE
   active vs total parameter accounting.
2. Linear attention associativity (Q K^T) V vs Q (K^T V), causal recurrent state
   S_t = G_t * S_{t-1} + v_t k_t^T, and Lightning/Norm attention RMSNorm stabilization.
3. Minimal byte-level BPE merge trainer plus fertility and proportion-of-continued-words
   (PCW) evaluation contrasting isolated-word vs running-text encoding.

Runs locally on Apple M3 Max arm64 CPU inside .venv/bin/python (no GPU or network required).
"""

from __future__ import annotations

import glob
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# [region: moe_router]
def moe_swiglu_params(
    d_model: int,
    d_expert: int,
    n_routed: int,
    top_k: int,
    n_shared: int = 0,
) -> dict[str, int | float]:
    """Count parameters in one SwiGLU MoE FFN layer (gate, up, down; no bias)."""
    per_expert = 3 * d_model * d_expert
    router = d_model * n_routed
    total = router + (n_routed + n_shared) * per_expert
    active = router + (top_k + n_shared) * per_expert
    n_tot_experts = n_routed + n_shared
    n_act_experts = top_k + n_shared
    return {
        "per_expert": per_expert,
        "router": router,
        "total": total,
        "active": active,
        "sparsity": n_tot_experts / n_act_experts,
        "granularity_a2": 2.0 * d_model / d_expert,
    }


def route_and_balance(
    logits: torch.Tensor,
    top_k: int,
    bias: torch.Tensor | None = None,
    alpha: float = 0.01,
    gamma: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Top-k routing with optional auxiliary loss or DeepSeek-V3 bias update.

    logits: shape [T, N_r] raw router affinities for T tokens and N_r routed experts.
    bias:   shape [N_r] selection-only bias (added for top-k pick, excluded from weights).
    """
    n_tokens, n_routed = logits.shape
    probs = F.softmax(logits, dim=-1)  # [T, N_r], smooth probabilities

    # Selection adds bias to affinity logits; gate weights stay strictly unbiased.
    scores = logits if bias is None else logits + bias.unsqueeze(0)
    _, top_idx = torch.topk(scores, k=top_k, dim=-1)  # [T, top_k]

    # Gather unbiased probabilities for the chosen experts and renormalize.
    gate_w = torch.gather(probs, dim=-1, index=top_idx)
    gate_w = gate_w / gate_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    # Traffic fraction f_i (share of top-k slots assigned to expert i; sums to 1).
    one_hot = F.one_hot(top_idx, num_classes=n_routed).to(logits.dtype)  # [T, k, N_r]
    counts = one_hot.sum(dim=(0, 1))  # [N_r], sums to T * top_k
    f_i = counts / (n_tokens * top_k)
    p_i = probs.mean(dim=0)  # [N_r], sums to 1

    # Switch Transformer scaling includes N_r so uniform routing yields L_bal = alpha.
    l_bal = alpha * n_routed * torch.sum(f_i * p_i)
    l_bal_no_nr = alpha * torch.sum(f_i * p_i)

    new_bias = bias
    if bias is not None and gamma > 0.0:
        target = torch.full_like(f_i, 1.0 / n_routed)
        load_err = target - f_i  # positive if underutilized, negative if overloaded
        new_bias = bias + gamma * torch.sign(load_err)

    return {
        "top_idx": top_idx,
        "gate_w": gate_w,
        "f_i": f_i,
        "p_i": p_i,
        "l_bal": l_bal,
        "l_bal_no_nr": l_bal_no_nr,
        "new_bias": new_bias,
    }
# [end]


# [region: linear_attention]
def linear_attention_compare(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Verify associativity and causal gated recurrence on [n, d] tensors.

    q, k, v: shape [n, d] for one head.
    gate:    optional shape [n] scalar per-step retention factor in (0, 1].
    """
    n, d = q.shape
    # Unmasked (bidirectional) associativity: (Q K^T) V == Q (K^T V)
    out_quad = (q @ k.T) @ v          # [n, n] @ [n, d] -> O(n^2 d)
    kv_state = k.T @ v                # [d, n] @ [n, d] -> [d, d]
    out_lin = q @ kv_state            # [n, d] @ [d, d] -> O(n d^2)

    # Causal explicit matrix form vs recurrent state S_t = g_t S_{t-1} + v_t k_t^T
    if gate is None:
        g = torch.ones(n, dtype=q.dtype, device=q.device)
    else:
        g = gate

    # Build explicit lower-triangular decay weights D[t, j] = prod_{m=j+1}^{t} g[m].
    log_g = torch.log(g.clamp_min(1e-12))
    cs = torch.cumsum(log_g, dim=0)
    decay = torch.exp(cs[:, None] - cs[None, :])
    causal_mask = torch.tril(torch.ones(n, n, dtype=torch.bool, device=q.device))
    scores = (q @ k.T) * decay.masked_fill(~causal_mask, 0.0)
    out_causal_mat = scores @ v       # [n, d]

    # Recurrent state loop (row-vector convention: o_t = (S_t q_t)^T = q_t^T S_t^T).
    state = torch.zeros(d, d, dtype=q.dtype, device=q.device)
    rows = []
    for t in range(n):
        state = g[t] * state + torch.outer(v[t], k[t])
        rows.append(state @ q[t])
    out_causal_rec = torch.stack(rows, dim=0)

    # NormAttention stabilization: RMSNorm over the feature dimension d.
    norm_fn = nn.RMSNorm(d, dtype=q.dtype, device=q.device)
    out_norm = norm_fn(out_causal_rec)

    return {
        "out_quad": out_quad,
        "out_lin": out_lin,
        "out_causal_mat": out_causal_mat,
        "out_causal_rec": out_causal_rec,
        "out_norm": out_norm,
    }
# [end]


# [region: bpe_and_fertility]
def train_toy_bpe(corpus: list[str], num_merges: int) -> tuple[list[tuple[str, str]], dict[str, list[str]]]:
    """Deterministic word-level character BPE trainer for small educational corpora."""
    # Represent each word as a tuple of symbols ending with end-of-word marker </w>.
    vocab: dict[tuple[str, ...], int] = Counter()
    for line in corpus:
        for word in line.split():
            syms = tuple(list(word) + ["</w>"])
            vocab[syms] += 1

    merges: list[tuple[str, str]] = []
    for _ in range(num_merges):
        pair_counts: Counter[tuple[str, str]] = Counter()
        for syms, freq in vocab.items():
            for i in range(len(syms) - 1):
                pair_counts[(syms[i], syms[i + 1])] += freq
        if not pair_counts:
            break
        # Tie-break lexicographically for full determinism across Python versions.
        best_pair = min(pair_counts.keys(), key=lambda p: (-pair_counts[p], p))
        if pair_counts[best_pair] < 2:
            break
        merges.append(best_pair)
        a, b = best_pair
        new_vocab: dict[tuple[str, ...], int] = {}
        for syms, freq in vocab.items():
            merged: list[str] = []
            i = 0
            while i < len(syms):
                if i < len(syms) - 1 and syms[i] == a and syms[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(syms[i])
                    i += 1
            new_vocab[tuple(merged)] = freq
        vocab = new_vocab

    rendered = {
        "".join(syms).replace("</w>", ""): list(syms)
        for syms in sorted(vocab.keys(), key=lambda k: "".join(k))
    }
    return merges, rendered


def fertility_and_pcw(token_counts_per_word: list[int]) -> tuple[float, float]:
    """Return (fertility = tokens/word, pcw = fraction of words split into 2+ tokens)."""
    arr = np.asarray(token_counts_per_word, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("token_counts_per_word must be non-empty")
    fertility = float(arr.mean())
    pcw = float((arr >= 2).mean())
    return fertility, pcw
# [end]


def _find_cached_tokenizer(repo_dir: str) -> str | None:
    pattern = str(Path.home() / ".cache" / "huggingface" / "hub" / repo_dir / "snapshots" / "*" / "tokenizer.json")
    matches = sorted(glob.glob(pattern))
    return matches[0] if matches else None


def main() -> None:
    torch.manual_seed(42)
    print("ch03_examples.py self-test (Apple M3 Max arm64 CPU, PyTorch/tokenizers)")

    # 1. MoE parameter check and router check
    qwen_next = moe_swiglu_params(d_model=2048, d_expert=512, n_routed=512, top_k=10, n_shared=1)
    assert math.isclose(qwen_next["sparsity"], 513.0 / 11.0, rel_tol=1e-12)
    assert math.isclose(qwen_next["granularity_a2"], 8.0, rel_tol=1e-12)

    uniform_logits = torch.zeros(16, 8, dtype=torch.float64)
    out_u = route_and_balance(uniform_logits, top_k=2, bias=torch.zeros(8, dtype=torch.float64), alpha=0.01, gamma=0.001)
    assert abs(float(out_u["l_bal"]) - 0.01) < 1e-12, f"expected 0.01, got {out_u['l_bal']}"
    assert abs(float(out_u["l_bal_no_nr"]) - 0.01 / 8.0) < 1e-12
    print(
        f"moe_router: Qwen3-Next sparsity={qwen_next['sparsity']:.3f}, G={qwen_next['granularity_a2']:.1f}, "
        f"uniform L_bal(with N_r)={float(out_u['l_bal']):.4f} vs without={float(out_u['l_bal_no_nr']):.5f}"
    )

    # 2. Linear attention associativity and causal recurrence
    n, d = 64, 32
    q = torch.randn(n, d, dtype=torch.float64)
    k = torch.randn(n, d, dtype=torch.float64)
    v = torch.randn(n, d, dtype=torch.float64)
    gate = torch.full((n,), 0.95, dtype=torch.float64)
    res = linear_attention_compare(q, k, v, gate=gate)
    err_assoc = float((res["out_quad"] - res["out_lin"]).abs().max())
    err_causal = float((res["out_causal_mat"] - res["out_causal_rec"]).abs().max())
    eps = torch.finfo(torch.float64).eps
    scale = float(q.norm() * k.norm() * v.norm())
    assert err_assoc < 1000.0 * eps * scale
    assert err_causal < 1000.0 * eps * scale
    print(
        f"linear_attention (n={n}, d={d}, float64): max|quad-lin|={err_assoc:.2e}, "
        f"max|causal_mat-rec|={err_causal:.2e}"
    )

    # Quick CPU timing check at n=1024, d=64 (median of 7 runs)
    q2 = torch.randn(1024, 64, dtype=torch.float32)
    k2 = torch.randn(1024, 64, dtype=torch.float32)
    v2 = torch.randn(1024, 64, dtype=torch.float32)
    t_quad, t_lin = [], []
    for _ in range(7):
        t0 = time.perf_counter()
        _ = (q2 @ k2.T) @ v2
        t_quad.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        _ = q2 @ (k2.T @ v2)
        t_lin.append((time.perf_counter() - t0) * 1e3)
    mq, ml = float(np.median(t_quad)), float(np.median(t_lin))
    q_iqr = float(np.percentile(t_quad, 75) - np.percentile(t_quad, 25))
    l_iqr = float(np.percentile(t_lin, 75) - np.percentile(t_lin, 25))
    print(
        f"linear_attention timing (n=1024, d=64, fp32 CPU median/7): "
        f"quad={mq:.3f} ms (IQR {q_iqr:.3f}), lin={ml:.3f} ms (IQR {l_iqr:.3f}), ratio={mq/ml:.2f}x"
    )

    # 3. Toy BPE merges and fertility check
    corpus = ["low " * 5 + "lower " * 2 + "newest " * 6 + "widest " * 3]
    merges, rendered = train_toy_bpe(corpus, num_merges=8)
    f_val, pcw_val = fertility_and_pcw([len(v) for v in rendered.values()])
    print(f"toy_bpe (8 merges): first3={merges[:3]}, unique_words={len(rendered)}, avg_pieces={f_val:.2f}, pcw={pcw_val:.2f}")

    # Verify ValueError guard
    try:
        fertility_and_pcw([])
        raise AssertionError("expected ValueError on empty input")
    except ValueError:
        pass

    # Cached tokenizer digit-splitting sanity check (offline)
    from tokenizers import Tokenizer

    en_sentence = (
        "The development of large language models has revolutionized artificial "
        "intelligence research and applications across multiple domains especially education."
    )
    for label, repo in [
        ("GPT-2", "models--openai-community--gpt2"),
        ("Llama-3.2", "models--mlx-community--Llama-3.2-1B-Instruct-4bit"),
        ("Qwen3", "models--Qwen--Qwen3-0.6B-Base"),
    ]:
        path = _find_cached_tokenizer(repo)
        if path is None:
            continue
        tok = Tokenizer.from_file(path)
        en_ids = tok.encode(en_sentence, add_special_tokens=False).ids
        num_toks = tok.encode("123456", add_special_tokens=False).tokens
        print(f"cached_tok {label}: vocab={tok.get_vocab_size()}, p73_en_tokens={len(en_ids)}, '123456'->{num_toks}")

    print("All self-tests and ValueError guards passed.")


if __name__ == "__main__":
    main()
