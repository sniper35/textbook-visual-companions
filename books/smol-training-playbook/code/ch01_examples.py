"""Runnable implementation examples for The Smol Training Playbook, Chapter 1.

Covers parameter accounting (pp. 16-18), cloze-formulation character-length
normalization (p. 19), statistical power and paired evaluation noise floors
(pp. 18-19), and 6ND cluster sizing with ablation reserves (pp. 20, 160, 199).
Runs on Apple M3 Max arm64 CPU with .venv/bin/python (no GPU cluster needed).
"""

from __future__ import annotations

import math
from statistics import NormalDist
import numpy as np

NORM = NormalDist()


# [region: param_count]
def param_count(
    hidden_size: int = 2048,
    num_hidden_layers: int = 16,
    num_attention_heads: int = 32,
    num_key_value_heads: int = 8,
    intermediate_size: int = 8192,
    vocab_size: int = 128256,
    tie_word_embeddings: bool = True,
) -> dict[str, int | str | float]:
    """Exact Llama-style dense transformer parameter breakdown (no biases).

    Matches LlamaForCausalLM(config).parameters() with RMSNorm in each layer
    plus one final RMSNorm before the language-modeling head.
    """
    vals = (
        hidden_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        intermediate_size,
        vocab_size,
    )
    if any(v <= 0 for v in vals):
        raise ValueError("All architectural dimensions must be positive integers.")
    if hidden_size % num_attention_heads != 0:
        raise ValueError("hidden_size must be divisible by num_attention_heads.")
    if num_attention_heads % num_key_value_heads != 0:
        raise ValueError("num_attention_heads must be divisible by num_key_value_heads.")

    d = hidden_size
    head_dim = d // num_attention_heads
    kv_dim = num_key_value_heads * head_dim

    embeddings = vocab_size * d * (1 if tie_word_embeddings else 2)
    q_proj = d * d
    k_proj = d * kv_dim
    v_proj = d * kv_dim
    o_proj = d * d
    attn_per_layer = q_proj + k_proj + v_proj + o_proj
    ffn_per_layer = 3 * d * intermediate_size  # SwiGLU: gate, up, down
    norms_per_layer = 2 * d  # input_layernorm + post_attention_layernorm
    final_norm = d

    attention = num_hidden_layers * attn_per_layer
    ffn = num_hidden_layers * ffn_per_layer
    norms = num_hidden_layers * norms_per_layer + final_norm
    total = embeddings + attention + ffn + norms
    per_layer = attn_per_layer + ffn_per_layer + norms_per_layer

    if num_key_value_heads == num_attention_heads:
        attn_kind = "MHA"
    elif num_key_value_heads == 1:
        attn_kind = "MQA"
    else:
        attn_kind = f"GQA-{num_attention_heads // num_key_value_heads}"

    return {
        "embeddings": embeddings,
        "attention": attention,
        "ffn": ffn,
        "norms": norms,
        "total": total,
        "params_per_layer": per_layer,
        "attention_type": attn_kind,
        "total_b": total / 1e9,
    }
# [end]


# [region: cf_score]
def score_cloze_choices(
    choices: list[str],
    token_logprobs: list[list[float]],
) -> dict[str, int | list[float]]:
    """Compare raw sum, token-mean, and char-normalized log-likelihood (p. 19).

    The playbook normalizes sequence log-probability by character length so
    longer answer strings are not systematically penalized.
    """
    if len(choices) != len(token_logprobs) or not choices:
        raise ValueError("choices and token_logprobs must be non-empty and aligned.")
    raw_sums: list[float] = []
    tok_means: list[float] = []
    char_norms: list[float] = []
    for text, lps in zip(choices, token_logprobs):
        if len(text) == 0 or len(lps) == 0:
            raise ValueError("Each choice needs non-empty text and token log-probs.")
        s = float(sum(lps))
        raw_sums.append(s)
        tok_means.append(s / len(lps))
        char_norms.append(s / len(text))
    return {
        "raw_sums": raw_sums,
        "tok_means": tok_means,
        "char_norms": char_norms,
        "pick_raw": int(np.argmax(raw_sums)),
        "pick_tok": int(np.argmax(tok_means)),
        "pick_char": int(np.argmax(char_norms)),
    }
# [end]


# [region: eval_power]
def eval_power(
    p0: float,
    delta: float,
    n: int,
    rho: float = 0.0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Two-sided normal approximation for detecting gain delta on n items.

    When rho > 0, paired item-level evaluation reduces difference variance:
      var_diff = v0 + v1 - 2 * rho * sqrt(v0 * v1)
    where v0 = p0*(1-p0) and v1 = p1*(1-p1). rho = 0 recovers independent runs.
    """
    p1 = p0 + delta
    if not all(math.isfinite(float(x)) for x in (p0, delta, n, rho, alpha)):
        raise ValueError("p0, delta, n, rho, and alpha must be finite numbers.")
    if not (0.0 < p0 < 1.0) or not (0.0 < p1 < 1.0):
        raise ValueError("p0 and p0 + delta must lie strictly inside (0, 1).")
    if n <= 0:
        raise ValueError("Sample size n must be positive.")
    if not (-1.0 <= rho <= 1.0):
        raise ValueError("Correlation rho must lie in [-1, 1].")
    if not (0.0 < alpha < 1.0):
        raise ValueError("Significance level alpha must lie strictly inside (0, 1).")

    v0 = p0 * (1.0 - p0)
    v1 = p1 * (1.0 - p1)
    denom = math.sqrt(v0 * v1)
    rho_min = (max(0.0, p0 + p1 - 1.0) - p0 * p1) / denom
    rho_max = (min(p0, p1) - p0 * p1) / denom
    if rho < rho_min - 1e-12 or rho > rho_max + 1e-12:
        raise ValueError(
            f"Correlation rho={rho:.4f} violates Frechet-Hoeffding bounds "
            f"[{rho_min:.4f}, {rho_max:.4f}] for p0={p0}, p1={p1}."
        )
    rho_eff = min(rho_max, max(rho_min, rho))
    var_diff = max(0.0, v0 + v1 - 2.0 * rho_eff * denom)
    se_null = math.sqrt(max(0.0, 2.0 * v0 * (1.0 - rho_eff)) / n)
    se_alt = math.sqrt(var_diff / n)
    z_crit = NORM.inv_cdf(1.0 - alpha / 2.0)

    if se_alt == 0.0:
        power = 1.0 if abs(delta) > 0.0 else alpha
        z_mean = math.inf if delta > 0.0 else (-math.inf if delta < 0.0 else 0.0)
    else:
        thresh = z_crit * se_null
        power = (1.0 - NORM.cdf((thresh - delta) / se_alt)) + NORM.cdf(
            (-thresh - delta) / se_alt
        )
        z_mean = delta / se_alt

    # Standard asymptotic n for 80 percent power (two-sided, using se_alt).
    z_beta = NORM.inv_cdf(0.80)
    if abs(delta) == 0.0:
        n_for_80 = math.inf
    else:
        n_for_80 = ((z_crit * math.sqrt(max(0.0, 2.0 * v0 * (1.0 - rho_eff)))
                     + z_beta * math.sqrt(var_diff)) / abs(delta)) ** 2

    return {
        "p0": p0,
        "p1": p1,
        "delta": delta,
        "n": float(n),
        "rho": rho_eff,
        "rho_min": rho_min,
        "rho_max": rho_max,
        "alpha": alpha,
        "se_null": se_null,
        "se_alt": se_alt,
        "z_crit": z_crit,
        "z_mean": z_mean,
        "power": power,
        "n_for_80": n_for_80,
    }
# [end]


# [region: cost_estimator]
def cost_estimator(
    params_b: float,
    tokens_t: float,
    mfu: float = 0.30,
    peak_tflops: float = 720.0,
    num_gpus: int = 384,
    usd_per_gpu_hr: float = 2.0,
    reserve_frac: float = 0.0,
) -> dict[str, float]:
    """Estimate dense transformer FLOPs (C = 6ND), GPU-hours, days, and cost.

    peak_tflops defaults to 720 TFLOPS (the playbook's p. 199 BF16 reference);
    pass 990.0 to use the H100 datasheet theoretical peak listed on p. 160.
    """
    if not all(
        math.isfinite(float(x))
        for x in (params_b, tokens_t, mfu, peak_tflops, num_gpus, usd_per_gpu_hr, reserve_frac)
    ):
        raise ValueError("All cost_estimator inputs must be finite numbers.")
    if params_b <= 0.0 or tokens_t <= 0.0:
        raise ValueError("params_b and tokens_t must be positive.")
    if not (0.0 < mfu <= 1.0):
        raise ValueError("mfu must lie in (0, 1].")
    if peak_tflops <= 0.0:
        raise ValueError("peak_tflops must be positive.")
    if num_gpus <= 0:
        raise ValueError("num_gpus must be a positive integer.")
    if usd_per_gpu_hr < 0.0:
        raise ValueError("usd_per_gpu_hr cannot be negative.")
    if reserve_frac < 0.0:
        raise ValueError("reserve_frac cannot be negative.")

    flops = 6.0 * (params_b * 1e9) * (tokens_t * 1e12)
    eff_flops_per_sec = peak_tflops * 1e12 * mfu
    gpu_seconds = flops / eff_flops_per_sec
    gpu_hours_main = gpu_seconds / 3600.0
    gpu_hours_reserve = gpu_hours_main * reserve_frac
    gpu_hours_total = gpu_hours_main + gpu_hours_reserve
    days_main = gpu_hours_main / (num_gpus * 24.0)
    days_total = gpu_hours_total / (num_gpus * 24.0)
    gpus_for_4w = gpu_hours_main / (28.0 * 24.0)
    cost_usd_total = gpu_hours_total * usd_per_gpu_hr

    return {
        "flops": flops,
        "eff_tflops": eff_flops_per_sec / 1e12,
        "gpu_hours_main": gpu_hours_main,
        "gpu_hours_reserve": gpu_hours_reserve,
        "gpu_hours_total": gpu_hours_total,
        "days_main": days_main,
        "days_total": days_total,
        "gpus_for_4w": gpus_for_4w,
        "cost_usd_total": cost_usd_total,
    }
# [end]


def main() -> None:
    print("ch01_examples.py self-test (Apple M3 Max arm64 CPU, synthetic/analytical checks)")
    p15 = param_count(num_key_value_heads=8, vocab_size=128256, tie_word_embeddings=True)
    p16 = param_count(num_key_value_heads=4, vocab_size=128256, tie_word_embeddings=True)
    p17 = param_count(num_key_value_heads=32, vocab_size=128000, tie_word_embeddings=True)
    assert p15["total"] == 1_235_814_400 and p15["attention_type"] == "GQA-4"
    assert p16["total"] == 1_219_037_184 and p16["attention_type"] == "GQA-8"
    assert p17["total"] == 1_335_953_408 and p17["attention_type"] == "MHA"
    print(f"param_count p.15 (GQA-4, tied, V=128256): {p15['total']:,} ({p15['total_b']:.4f}B)")
    print(f"param_count p.16 (GQA-8, tied, V=128256): {p16['total']:,} ({p16['total_b']:.4f}B)")
    print(f"param_count p.17 (MHA,   tied, V=128000): {p17['total']:,} ({p17['total_b']:.4f}B)")

    cf = score_cloze_choices(
        choices=["cat", "domestic feline mammal"],
        token_logprobs=[[-1.9], [-2.1, -2.0, -2.0, -2.0]],
    )
    assert cf["pick_raw"] == 0 and cf["pick_char"] == 1
    print(
        f"cf_score: raw pick={cf['pick_raw']} ({cf['raw_sums'][0]:.2f} vs {cf['raw_sums'][1]:.2f}), "
        f"char-norm pick={cf['pick_char']} ({cf['char_norms'][0]:.3f} vs {cf['char_norms'][1]:.3f})"
    )

    pw_unpaired = eval_power(p0=0.50, delta=0.02, n=1000, rho=0.0)
    pw_paired = eval_power(p0=0.50, delta=0.02, n=1000, rho=0.80)
    assert pw_paired["power"] > pw_unpaired["power"]
    assert math.isclose(pw_unpaired["se_null"], math.sqrt(2 * 0.25 / 1000), rel_tol=1e-12)
    print(
        f"eval_power (p0=0.50, delta=2.0pp, n=1000): "
        f"unpaired SE={pw_unpaired['se_alt']*100:.2f}pp power={pw_unpaired['power']*100:.1f}%, "
        f"paired(rho=0.80) SE={pw_paired['se_alt']*100:.2f}pp power={pw_paired['power']*100:.1f}%"
    )

    est_720 = cost_estimator(params_b=3.0, tokens_t=11.0, mfu=0.30, peak_tflops=720.0, num_gpus=384)
    est_990 = cost_estimator(params_b=3.0, tokens_t=11.0, mfu=0.30, peak_tflops=990.0, num_gpus=384)
    assert math.isclose(est_720["flops"], 1.98e23, rel_tol=1e-12)
    assert math.isclose(est_720["gpu_hours_main"], 1.98e23 / (216e12 * 3600.0), rel_tol=1e-12)
    assert round(est_720["gpus_for_4w"]) == 379
    print(
        f"cost_estimator (3B, 11T, 30% MFU): "
        f"720 TFLOPS -> {est_720['gpus_for_4w']:.1f} GPUs for 4w ({est_720['gpu_hours_main']:,.0f} GPU-h), "
        f"990 TFLOPS -> {est_990['gpus_for_4w']:.1f} GPUs for 4w ({est_990['gpu_hours_main']:,.0f} GPU-h)"
    )

    # Confirm invalid-input guards raise ValueError.
    for bad in (
        lambda: param_count(hidden_size=2048, num_attention_heads=30),
        lambda: cost_estimator(params_b=3.0, tokens_t=11.0, mfu=0.0),
        lambda: cost_estimator(params_b=-1.0, tokens_t=11.0),
        lambda: eval_power(p0=0.95, delta=0.10, n=100),
        lambda: eval_power(p0=0.25, delta=0.08, n=1000, rho=0.95),
        lambda: eval_power(p0=0.50, delta=0.02, n=float("nan")),
        lambda: eval_power(p0=0.50, delta=0.02, n=float("inf")),
        lambda: cost_estimator(params_b=float("nan"), tokens_t=11.0),
        lambda: cost_estimator(params_b=3.0, tokens_t=float("inf")),
        lambda: score_cloze_choices(["a"], []),
    ):
        try:
            bad()
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError was not raised.")
    print("All self-tests and ValueError guards passed.")


if __name__ == "__main__":
    main()
