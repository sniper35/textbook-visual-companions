"""Runnable companion examples for Allal et al., The Smol Training Playbook, Ch 5 (pp. 95-113).

Every computation runs locally on Apple M3 Max arm64 CPU with .venv/bin/python (NumPy + PyTorch).
SmolLM3's actual 11T-token marathon ran on 384 H100 GPUs (48 nodes), so cluster storage and
multi-node TP/DP jobs are represented as exact mathematical models and CPU-scale PyTorch equivalents.
"""
from __future__ import annotations

import hashlib
import math
import time
import numpy as np
import torch
import torch.nn as nn


# [region: data_epochs]
def stage_epoch_report(
    horizon_tokens_t: float,
    shares: dict[str, float],
    pools_b: dict[str, float],
) -> dict[str, dict[str, float]]:
    """Compute token draw (billions) and epoch count for each finite data pool.

    horizon_tokens_t: stage length in trillions of tokens (1T = 1000B).
    shares: domain proportions summing to 1.0.
    pools_b: unique available tokens per domain in billions.
    """
    total_share = sum(shares.values())
    if horizon_tokens_t <= 0.0:
        raise ValueError(f"horizon_tokens_t must be positive, got {horizon_tokens_t}")
    if any(v < 0.0 for v in shares.values()):
        raise ValueError("Mixture shares must be non-negative")
    if any(p <= 0.0 for p in pools_b.values() if math.isfinite(p)):
        raise ValueError("Finite pool sizes must be positive")
    if not math.isclose(total_share, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"Mixture shares must sum to 1.0, got {total_share:.6f}")

    total_b = horizon_tokens_t * 1000.0
    report: dict[str, dict[str, float]] = {}
    for domain, share in shares.items():
        drawn_b = total_b * share
        pool = pools_b.get(domain, math.inf)
        epochs = drawn_b / pool if math.isfinite(pool) else 0.0
        report[domain] = {
            "share": share,
            "drawn_b": drawn_b,
            "pool_b": pool,
            "epochs": epochs,
        }
    return report


def max_share_for_epochs(horizon_tokens_t: float, pool_b: float, max_epochs: float) -> float:
    """Maximum mixture weight keeping a finite pool at or below max_epochs."""
    if horizon_tokens_t <= 0.0 or pool_b <= 0.0 or max_epochs <= 0.0:
        raise ValueError("horizon_tokens_t, pool_b, and max_epochs must all be positive")
    return (max_epochs * pool_b) / (horizon_tokens_t * 1000.0)


def blend_annealing_mix(
    base_mix: dict[str, float],
    new_dataset: dict[str, float],
    new_weight: float = 0.60,
) -> dict[str, float]:
    """Build SmolLM3's annealing ablation blend: (1 - w) baseline + w candidate (p. 99)."""
    if not (0.0 <= new_weight <= 1.0):
        raise ValueError(f"new_weight must lie in [0, 1], got {new_weight}")
    keys = sorted(set(base_mix) | set(new_dataset))
    return {
        k: (1.0 - new_weight) * base_mix.get(k, 0.0) + new_weight * new_dataset.get(k, 0.0)
        for k in keys
    }
# [end]


# [region: dedup_ngram]
def max_repeated_ngram_count(tokens: list[int | str], min_n: int = 1, max_n: int = 13) -> tuple[int, int]:
    """Find the largest repetition count of any contiguous span of length 1..13.

    Mirrors OLMo2's spike-prevention filter reported on p. 109 (removing documents
    with 32 or more repetitions of 1 to 13 token spans).
    Returns (best_count, span_len).
    """
    if min_n < 1 or max_n < min_n:
        raise ValueError("Require 1 <= min_n <= max_n")
    best_count, best_n = 0, 0
    length = len(tokens)
    for n in range(min_n, min(max_n, length) + 1):
        counts: dict[tuple[int | str, ...], int] = {}
        for i in range(length - n + 1):
            gram = tuple(tokens[i : i + n])
            c = counts.get(gram, 0) + 1
            counts[gram] = c
            if c > best_count:
                best_count, best_n = c, n
    return best_count, best_n


def minhash_signature(text: str, k_shingle: int = 5, num_hashes: int = 64) -> np.ndarray:
    """Deterministic MinHash signature over character k-shingles using 64-bit affine hashes."""
    if k_shingle < 1 or num_hashes < 1:
        raise ValueError("k_shingle and num_hashes must be positive integers")
    cleaned = " ".join(text.lower().split())
    if len(cleaned) < k_shingle:
        shingles = {cleaned}
    else:
        shingles = {cleaned[i : i + k_shingle] for i in range(len(cleaned) - k_shingle + 1)}

    prime = (1 << 61) - 1
    rng = np.random.default_rng(20251030)
    a = rng.integers(1, prime - 1, size=num_hashes, dtype=np.uint64)
    b = rng.integers(0, prime - 1, size=num_hashes, dtype=np.uint64)
    sig = np.full(num_hashes, prime, dtype=np.uint64)

    for sh in shingles:
        h = int.from_bytes(hashlib.blake2b(sh.encode("utf-8"), digest_size=8).digest(), "little") % prime
        vals = (a.astype(object) * h + b.astype(object)) % prime
        sig = np.minimum(sig, np.array(vals, dtype=np.uint64))
    return sig


def lsh_collision_prob(jaccard: float, bands: int, rows_per_band: int) -> float:
    """Exact S-curve probability that two docs with Jaccard similarity s collide in LSH."""
    if not (0.0 <= jaccard <= 1.0):
        raise ValueError(f"jaccard must lie in [0, 1], got {jaccard}")
    if bands < 1 or rows_per_band < 1:
        raise ValueError("bands and rows_per_band must be positive integers")
    return 1.0 - (1.0 - jaccard ** rows_per_band) ** bands
# [end]


# [region: seq_shuffle]
def simulate_shuffling_variance(
    num_docs: int = 64,
    batch_size: int = 16,
    num_epochs: int = 4,
    seed: int = 42,
) -> dict[str, float]:
    """Compare document-level shuffling (sequential chunk reads) vs sequence-level shuffling.

    Models Mystery #3 (pp. 104-105): a few long repetitive code/boilerplate documents can
    monopolize an entire batch when only documents are shuffled, inflating loss and gradient
    norm variance. Each sequence carries a scalar target gradient mean g_i; batch noise
    is the sample variance of batch means relative to the true corpus gradient mean.
    """
    if num_docs < 1 or batch_size < 1 or num_epochs < 1:
        raise ValueError("num_docs, batch_size, and num_epochs must all be positive integers")
    rng = np.random.default_rng(seed)
    # Most docs are short (1 to 3 seqs) near mean 0.0; 4 long boilerplate docs hold 24 seqs at +2.5 or -2.0.
    doc_seqs: list[np.ndarray] = []
    for d in range(num_docs):
        if d < 2:
            n_seq, mu, sd = 24, 2.5, 0.25
        elif d < 4:
            n_seq, mu, sd = 24, -2.0, 0.25
        else:
            n_seq = int(rng.integers(1, 4))
            mu, sd = float(rng.normal(0.0, 0.35)), 0.35
        doc_seqs.append(rng.normal(mu, sd, size=n_seq))

    total_seqs = sum(len(x) for x in doc_seqs)
    if batch_size > total_seqs or (total_seqs // batch_size) * num_epochs < 2:
        raise ValueError(
            f"Need at least 2 total batches; got total_seqs={total_seqs}, "
            f"batch_size={batch_size}, num_epochs={num_epochs}"
        )

    doc_batch_means: list[float] = []
    seq_batch_means: list[float] = []
    doc_max_abs = 0.0
    seq_max_abs = 0.0

    for ep in range(num_epochs):
        ep_rng = np.random.default_rng(seed + 1009 * (ep + 1))
        # Document-level shuffle: permute docs, then read chunks sequentially (TokenizedBytes bug).
        doc_order = ep_rng.permutation(num_docs)
        stream_doc = np.concatenate([doc_seqs[i] for i in doc_order])
        # Sequence-level shuffle: permute every sequence globally with a fresh epoch seed.
        stream_seq = ep_rng.permutation(stream_doc)

        n_batches = len(stream_doc) // batch_size
        for b in range(n_batches):
            s0, s1 = b * batch_size, (b + 1) * batch_size
            md = float(stream_doc[s0:s1].mean())
            ms = float(stream_seq[s0:s1].mean())
            doc_batch_means.append(md)
            seq_batch_means.append(ms)
            doc_max_abs = max(doc_max_abs, abs(md))
            seq_max_abs = max(seq_max_abs, abs(ms))

    var_doc = float(np.var(doc_batch_means, ddof=1))
    var_seq = float(np.var(seq_batch_means, ddof=1))
    return {
        "n_sequences": int(sum(len(x) for x in doc_seqs)),
        "doc_batch_var": var_doc,
        "seq_batch_var": var_seq,
        "variance_ratio": var_doc / max(var_seq, 1e-12),
        "doc_max_batch_mean": doc_max_abs,
        "seq_max_batch_mean": seq_max_abs,
    }
# [end]


# [region: tp2_seed_fix]
class TP2TwoLayerMLP(nn.Module):
    """Exact algebraic simulator of a TP=2 Megatron-style MLP (column-parallel then row-parallel).

    When tp_rank 0 and tp_rank 1 initialize their shards with the same RNG seed,
    W_up_0 == W_up_1 and W_down_0 == W_down_1 exactly. Without dropout or downstream
    asymmetry, gradients remain identical on both ranks at every step, permanently
    halving effective hidden width from 2*h to h (Mystery #4, pp. 105-106).
    """

    def __init__(self, d_in: int, d_shard: int, d_out: int, seed: int, shared_tp_seed: bool):
        super().__init__()
        self.shared_tp_seed = shared_tp_seed
        # Shard 0 (tp_rank = 0)
        g0 = torch.Generator().manual_seed(seed)
        # Shard 1 (tp_rank = 1): identical seed reproduces the bug; seed + 1 fixes it.
        g1 = torch.Generator().manual_seed(seed if shared_tp_seed else seed + 1)

        std_in = 1.0 / math.sqrt(d_in)
        std_h = 1.0 / math.sqrt(2 * d_shard)

        self.w_up_0 = nn.Parameter(torch.randn(d_in, d_shard, generator=g0) * std_in)
        self.w_up_1 = nn.Parameter(torch.randn(d_in, d_shard, generator=g1) * std_in)
        self.w_dn_0 = nn.Parameter(torch.randn(d_shard, d_out, generator=g0) * std_h)
        self.w_dn_1 = nn.Parameter(torch.randn(d_shard, d_out, generator=g1) * std_h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Column-parallel forward (no comm), GELU, then row-parallel all-reduce sum.
        h0 = torch.nn.functional.gelu(x @ self.w_up_0)
        h1 = torch.nn.functional.gelu(x @ self.w_up_1)
        return h0 @ self.w_dn_0 + h1 @ self.w_dn_1

    def shard_diff_norm(self) -> float:
        with torch.no_grad():
            d_up = (self.w_up_0 - self.w_up_1).norm().item()
            d_dn = (self.w_dn_0 - self.w_dn_1).norm().item()
        return math.hypot(d_up, d_dn)


def run_tp2_seed_experiment(steps: int = 80, lr: float = 0.015) -> dict[str, list[float] | float]:
    """Compare TP=2 with identical seeds vs rank-offset seeds (seed + tp_rank) on a CPU task."""
    torch.manual_seed(7)
    d_in, d_shard, d_out, n_samples = 16, 16, 12, 192
    x = torch.randn(n_samples, d_in)
    # Full-rank teacher MLP with hidden width 2 * d_shard = 32.
    w1_t = torch.randn(d_in, 2 * d_shard) / math.sqrt(d_in)
    w2_t = torch.randn(2 * d_shard, d_out) / math.sqrt(2 * d_shard)
    with torch.no_grad():
        y = torch.nn.functional.gelu(x @ w1_t) @ w2_t

    bug_model = TP2TwoLayerMLP(d_in, d_shard, d_out, seed=1234, shared_tp_seed=True)
    fix_model = TP2TwoLayerMLP(d_in, d_shard, d_out, seed=1234, shared_tp_seed=False)
    opt_bug = torch.optim.AdamW(bug_model.parameters(), lr=lr, weight_decay=0.0)
    opt_fix = torch.optim.AdamW(fix_model.parameters(), lr=lr, weight_decay=0.0)

    losses_bug: list[float] = []
    losses_fix: list[float] = []
    for _ in range(steps):
        opt_bug.zero_grad()
        lb = torch.nn.functional.mse_loss(bug_model(x), y)
        lb.backward()
        opt_bug.step()
        losses_bug.append(float(lb.item()))

        opt_fix.zero_grad()
        lf = torch.nn.functional.mse_loss(fix_model(x), y)
        lf.backward()
        opt_fix.step()
        losses_fix.append(float(lf.item()))

    return {
        "bug_shard_diff_final": bug_model.shard_diff_norm(),
        "fix_shard_diff_final": fix_model.shard_diff_norm(),
        "bug_final_loss": losses_bug[-1],
        "fix_final_loss": losses_fix[-1],
        "losses_bug": losses_bug,
        "losses_fix": losses_fix,
    }
# [end]


# [region: rope_abf_yarn]
def rope_wavelengths(d_head: int, base: float) -> np.ndarray:
    """Return RoPE wavelengths lambda_k = 2*pi * base^(2k/d_head) for pairs k = 0..d_head/2-1."""
    if d_head < 2 or d_head % 2 != 0 or base <= 1.0:
        raise ValueError("d_head must be an even integer >= 2 and base must exceed 1.0")
    k = np.arange(d_head // 2, dtype=np.float64)
    inv_freq = base ** (-2.0 * k / d_head)
    return 2.0 * math.pi / inv_freq


def yarn_effective_inv_freq(
    d_head: int,
    base: float,
    scale: float,
    orig_ctx: int,
    alpha: float = 1.0,
    beta: float = 32.0,
) -> tuple[np.ndarray, float, float, float]:
    """Compute YaRN ramp-interpolated inverse frequencies and attention scale (Peng et al., 2023).

    Pairs with more than beta rotations in orig_ctx stay unscaled (extrapolation).
    Pairs with fewer than alpha rotations are divided by scale (interpolation).
    Pairs between alpha and beta blend linearly in dimension index k.
    """
    if d_head < 2 or d_head % 2 != 0 or base <= 1.0 or scale <= 0.0 or orig_ctx <= 0:
        raise ValueError("Invalid YaRN parameters: require even d_head >= 2, base > 1, scale > 0, orig_ctx > 0")
    k = np.arange(d_head // 2, dtype=np.float64)
    inv_freq = base ** (-2.0 * k / d_head)
    if scale <= 1.0:
        return inv_freq, 1.0, float("inf"), float("inf")

    # Inverse mapping: orig_ctx / lambda_k = n_rot gives pair index k = r(n_rot).
    r_high = (d_head / 2.0) * math.log(orig_ctx / (2.0 * math.pi * beta)) / math.log(base)
    r_low = (d_head / 2.0) * math.log(orig_ctx / (2.0 * math.pi * alpha)) / math.log(base)
    # Ramp gamma(k) = 1 where high-freq (keep), 0 where low-freq (scale by 1/s).
    gamma = np.clip((r_low - k) / max(r_low - r_high, 1e-12), 0.0, 1.0)
    eff_inv_freq = (1.0 - gamma) * (inv_freq / scale) + gamma * inv_freq
    # YaRN temperature factor: sqrt(1/t) = 0.1 * ln(s) + 1.
    mscale = 0.1 * math.log(scale) + 1.0
    return eff_inv_freq, mscale, r_high, r_low


def attention_quad_ratio(seq_len: int, base_len: int = 4096) -> float:
    """Relative per-sequence self-attention score-matrix cost (S / S_0)^2."""
    if seq_len <= 0 or base_len <= 0:
        raise ValueError("seq_len and base_len must be positive integers")
    return (seq_len / base_len) ** 2
# [end]


def main() -> None:
    t0 = time.perf_counter()
    print("=== Ch 5 runnable examples (Apple M3 Max arm64 CPU) ===")

    # 1. Data curation and Stage 1 epoch check (pp. 98-99)
    pools = {"english": 5100.0, "multilingual": 628.0, "code": math.inf, "math": 54.0}
    s1_mix = {"english": 0.75, "multilingual": 0.12, "code": 0.10, "math": 0.03}
    r8 = stage_epoch_report(8.0, s1_mix, pools)
    r9 = stage_epoch_report(9.0, s1_mix, pools)
    print(f"[data_epochs] Stage 1 8T: math={r8['math']['drawn_b']:.1f}B ({r8['math']['epochs']:.2f} ep), "
          f"multi={r8['multilingual']['drawn_b']:.1f}B ({r8['multilingual']['epochs']:.2f} ep), "
          f"en={r8['english']['drawn_b']:.1f}B ({r8['english']['epochs']:.2f} ep)")
    print(f"[data_epochs] Stage 1 9T: math={r9['math']['drawn_b']:.1f}B ({r9['math']['epochs']:.2f} ep)")
    assert math.isclose(r9["math"]["epochs"], 5.0, abs_tol=1e-9)
    assert math.isclose(max_share_for_epochs(9.0, 54.0, 5.0), 0.03, abs_tol=1e-9)
    anneal = blend_annealing_mix(s1_mix, {"megamath": 1.0}, new_weight=0.60)
    assert math.isclose(sum(anneal.values()), 1.0, abs_tol=1e-12)
    print(f"[data_epochs] Anneal 40/60 MegaMath sum={sum(anneal.values()):.1f}, "
          f"megamath={anneal['megamath']:.2f}, en={anneal['english']:.2f}")

    # 2. Repeated n-gram spam filter & MinHash LSH (p. 109)
    clean_toks = list(range(120))
    spam_toks = [10, 20, 30, 40] * 35
    c_clean, _ = max_repeated_ngram_count(clean_toks)
    c_spam, n_spam = max_repeated_ngram_count(spam_toks)
    print(f"[dedup_ngram] clean max_rep={c_clean}, spam max_rep={c_spam} (n={n_spam}, drop>=32)")
    assert c_clean == 1 and c_spam >= 32
    s_a = minhash_signature("The quick brown fox jumps over the lazy dog in Paris.")
    s_b = minhash_signature("The quick brown fox jumps over the lazy dog in London.")
    s_c = minhash_signature("Matrix multiplication decomposes into tiled shared memory loads.")
    print(f"[dedup_ngram] MinHash est J(a,b)={float((s_a == s_b).mean()):.3f}, "
          f"J(a,c)={float((s_a == s_c).mean()):.3f}, LSH p(0.8)={lsh_collision_prob(0.8, 16, 4):.3f}")
    assert (s_a == s_b).mean() > (s_a == s_c).mean()

    # 3. Document-level vs sequence-level shuffling (pp. 104-105)
    shuf = simulate_shuffling_variance()
    print(f"[seq_shuffle] n_seq={shuf['n_sequences']}, doc_var={shuf['doc_batch_var']:.4f}, "
          f"seq_var={shuf['seq_batch_var']:.4f}, ratio={shuf['variance_ratio']:.1f}x")
    assert shuf["variance_ratio"] > 5.0

    # 4. TP=2 identical-seed bug vs rank-offset seed (pp. 105-106)
    tp = run_tp2_seed_experiment()
    print(f"[tp2_seed_fix] bug ||W0-W1||={tp['bug_shard_diff_final']:.2e} loss={tp['bug_final_loss']:.5f} | "
          f"fix ||W0-W1||={tp['fix_shard_diff_final']:.3f} loss={tp['fix_final_loss']:.5f}")
    assert tp["bug_shard_diff_final"] == 0.0
    assert tp["fix_shard_diff_final"] > 1.0
    assert tp["fix_final_loss"] < tp["bug_final_loss"]

    # 5. RoPE ABF & YaRN (p. 112)
    wl_50k = rope_wavelengths(128, 50_000.0)
    wl_2m = rope_wavelengths(128, 2_000_000.0)
    wl_5m = rope_wavelengths(128, 5_000_000.0)
    _, mscale, r_hi, r_lo = yarn_effective_inv_freq(128, 5_000_000.0, scale=2.0, orig_ctx=65_536)
    print(f"[rope_abf_yarn] max_lambda(50k)={wl_50k[-1]:.0f}, (2M)={wl_2m[-1]:.0f}, (5M)={wl_5m[-1]:.0f} | "
          f"attn_ratio(64k/4k)={attention_quad_ratio(65536, 4096):.0f}x | "
          f"YaRN(s=2) band=[{r_hi:.2f}, {r_lo:.2f}] mscale={mscale:.4f}")
    assert math.isclose(attention_quad_ratio(65536, 4096), 256.0, abs_tol=1e-9)

    dt = time.perf_counter() - t0
    print(f"ALL EXAMPLES PASSED in {dt:.2f}s (device=cpu)")


if __name__ == "__main__":
    main()
