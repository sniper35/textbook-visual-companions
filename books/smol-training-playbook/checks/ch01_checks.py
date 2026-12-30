"""Verification suite for The Smol Training Playbook, Chapter 1 (pp. 1-21).

Runs locally on Apple M3 Max arm64 CPU using .venv/bin/python (no multi-GPU
H100 cluster or remote box server jobs). Emits:
  - books/smol-training-playbook/assets/ch01-data.js   (window.CH01)
  - stdout log intended for books/smol-training-playbook/data/ch01-checks-2026-12-21.txt
"""

from __future__ import annotations

import datetime as dt
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from saved_run import keep_saved  # noqa: E402

RUN_DATE = dt.date.today().isoformat() if "--retime" in sys.argv else "2026-12-21"  # date of the recorded run

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from ch01_examples import (  # noqa: E402
    cost_estimator,
    eval_power,
    param_count,
    score_cloze_choices,
)

PASSED = 0
FAILED = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print(f"[PASS] {name}" + (f" :: {detail}" if detail else ""))
    else:
        FAILED += 1
        print(f"[FAIL] {name}" + (f" :: {detail}" if detail else ""))


def meta_llama_params(
    d: int, L: int, nh: int, nkv: int, inter: int, V: int, tied: bool
) -> int:
    cfg = LlamaConfig(
        hidden_size=d,
        num_hidden_layers=L,
        num_attention_heads=nh,
        num_key_value_heads=nkv,
        intermediate_size=inter,
        vocab_size=V,
        max_position_embeddings=4096,
        tie_word_embeddings=tied,
    )
    with torch.device("meta"):
        model = LlamaForCausalLM(cfg)
    return sum(p.numel() for p in model.parameters())


class TinySwiGLUBlock(nn.Module):
    def __init__(self, d: int, nh: int, d_ff: int) -> None:
        super().__init__()
        self.nh = nh
        self.hd = d // nh
        self.n1 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.n2 = nn.RMSNorm(d)
        self.gate = nn.Linear(d, d_ff, bias=False)
        self.up = nn.Linear(d, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, S, self.nh, self.hd).transpose(1, 2)
        k = k.view(B, S, self.nh, self.hd).transpose(1, 2)
        v = v.view(B, S, self.nh, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.o(y)
        h2 = self.n2(x)
        return x + self.down(F.silu(self.gate(h2)) * self.up(h2))


class TinyLM(nn.Module):
    def __init__(self, vocab: int = 512, d: int = 128, L: int = 2, nh: int = 4, d_ff: int = 384) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([TinySwiGLUBlock(d, nh, d_ff) for _ in range(L)])
        self.nf = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.nf(x))


def main() -> None:
    print(f"Smol Training Playbook Ch 1 checks ({RUN_DATE})")
    print(f"Platform: {platform.system()} {platform.machine()}, Python {platform.python_version()}")
    print(f"NumPy {np.__version__}, PyTorch {torch.__version__} (CPU-only inside sandbox)")
    print("-" * 72)

    # 1. Parameter accounting vs transformers.LlamaForCausalLM on meta device.
    print("\n== 1. Dense parameter accounting (pp. 15-18, 39) ==")
    configs = [
        ("p15_yaml_tied", "p.15 YAML (GQA-4, tied, V=128256)", 2048, 16, 32, 8, 8192, 128256, True),
        ("p15_yaml_untied", "p.15 YAML (GQA-4, untied, V=128256)", 2048, 16, 32, 8, 8192, 128256, False),
        ("p16_fn_tied", "p.16 fn (GQA-8, tied, V=128256)", 2048, 16, 32, 4, 8192, 128256, True),
        ("p16_fn_untied", "p.16 fn (GQA-8, untied, V=128256)", 2048, 16, 32, 4, 8192, 128256, False),
        ("p17_widget_mha", "p.17 widget (MHA, tied, V=128000)", 2048, 16, 32, 32, 8192, 128000, True),
        ("p17_widget_untied", "p.17 widget (MHA, untied, V=128000)", 2048, 16, 32, 32, 8192, 128000, False),
        ("p39_l12_gqa4", "p.39 iso-L12 (GQA-4, untied, V=128256)", 2048, 12, 32, 8, 8192, 128256, False),
        ("p39_l12_gqa8", "p.39 iso-L12 (GQA-8, untied, V=128256)", 2048, 12, 32, 4, 8192, 128256, False),
    ]
    param_rows = []
    for key, label, d, L, nh, nkv, inter, V, tied in configs:
        got = param_count(d, L, nh, nkv, inter, V, tied)
        ref = meta_llama_params(d, L, nh, nkv, inter, V, tied)
        check(f"param_count exact match {key}", got["total"] == ref, f"{got['total']:,} == {ref:,}")
        param_rows.append({
            "key": key,
            "label": label,
            "layers": L,
            "n_kv": nkv,
            "vocab": V,
            "tied": tied,
            "attn_type": got["attention_type"],
            "emb": got["embeddings"],
            "attn": got["attention"],
            "ffn": got["ffn"],
            "norms": got["norms"],
            "total": got["total"],
            "per_layer": got["params_per_layer"],
        })

    # Verify p.17/p.18 printed component numbers and missing final norm text.
    p17 = param_rows[4]
    check("p.17 widget rounds to 1.34B", round(p17["total"] / 1e9, 2) == 1.34, f"{p17['total']/1e9:.4f}B")
    check("p.17 emb rounds to 262M", round(p17["emb"] / 1e6) == 262, f"{p17['emb']/1e6:.2f}M")
    check("p.17 attn rounds to 268M", round(p17["attn"] / 1e6) == 268, f"{p17['attn']/1e6:.2f}M")
    check("p.17 ffn rounds to 805M", round(p17["ffn"] / 1e6) == 805, f"{p17['ffn']/1e6:.2f}M")
    check("p.18 norms rounds to 68K (includes final RMSNorm)", round(p17["norms"] / 1e3) == 68, f"{p17['norms']:,} vs printed 16*2048*2={16*2048*2:,}")
    check("p.18 params/layer rounds to 67M", round(p17["per_layer"] / 1e6) == 67, f"{p17['per_layer']/1e6:.2f}M")
    pct_fewer_gqa4 = (param_rows[1]["total"] - param_rows[0]["total"]) / param_rows[1]["total"] * 100.0
    pct_fewer_gqa8 = (param_rows[3]["total"] - param_rows[2]["total"]) / param_rows[3]["total"] * 100.0
    print(f"  Tied vs untied reduction: GQA-4 = {pct_fewer_gqa4:.2f}%, GQA-8 = {pct_fewer_gqa8:.2f}% (p.40 reports 18% for 1.2B vs 1.46B)")

    # 2. p.13 vs p.15 YAML GBS, tokens, schedule, and wall-clock time.
    print("\n== 2. Playbook 1B ablation YAML arithmetic (pp. 13, 15) ==")
    dp, batch_acc, mbs, seqlen, train_steps = 8, 16, 3, 4096, 20000
    gbs = dp * batch_acc * mbs * seqlen
    yaml_tokens = gbs * train_steps
    tok_per_s_per_gpu = 42_000
    hours_yaml = yaml_tokens / (dp * tok_per_s_per_gpu * 3600.0)
    tokens_1p5_days = dp * tok_per_s_per_gpu * 1.5 * 86400.0
    steps_for_45b = 45e9 / gbs
    hours_45b = 45e9 / (dp * tok_per_s_per_gpu * 3600.0)
    warmup_steps, decay_start, decay_steps = 2000, 2000, 18000
    check("GBS exact", gbs == 1_572_864, f"8*16*3*4096 = {gbs:,} (comment says 1.5M)")
    check("YAML total tokens", yaml_tokens == 31_457_280_000, f"{yaml_tokens/1e9:.2f}B (comment says 30B; p.13 prose says 45B)")
    check("Cosine schedule sums to train_steps", decay_start + decay_steps == train_steps, f"{decay_start} + {decay_steps} = {train_steps}")
    check("1.5d at 42k tok/s/GPU is ~43.5B", 43e9 < tokens_1p5_days < 44e9, f"{tokens_1p5_days/1e9:.2f}B")
    print(f"  YAML 31.46B runtime at 8x42k tok/s = {hours_yaml:.2f} h ({hours_yaml/24:.2f} d)")
    print(f"  45B tokens needs {steps_for_45b:,.0f} steps ({hours_45b:.2f} h = {hours_45b/24:.2f} d)")
    # Cosine LR values for Scene 5.
    lr_peak, lr_min = 5e-4, 5e-5
    lr_mid = lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * 0.5))
    check("Cosine LR midpoint", math.isclose(lr_mid, 2.75e-4, rel_tol=1e-12), f"{lr_mid:.2e}")

    # 3. 2025 architecture landscape (p. 11).
    print("\n== 3. 2025 model landscape (p. 11) ==")
    landscape = [
        {"name": "Llama 3.2 1B", "family": "Dense", "total_b": 1.0, "active_b": 1.0},
        {"name": "Llama 3.2 3B", "family": "Dense", "total_b": 3.0, "active_b": 3.0},
        {"name": "SmolLM2 135M", "family": "Dense", "total_b": 0.135, "active_b": 0.135},
        {"name": "SmolLM2 360M", "family": "Dense", "total_b": 0.36, "active_b": 0.36},
        {"name": "SmolLM2 1.7B", "family": "Dense", "total_b": 1.7, "active_b": 1.7},
        {"name": "SmolLM3 3B", "family": "Dense", "total_b": 3.0, "active_b": 3.0},
        {"name": "Qwen3 0.6B", "family": "Dense", "total_b": 0.6, "active_b": 0.6},
        {"name": "Qwen3 1.7B", "family": "Dense", "total_b": 1.7, "active_b": 1.7},
        {"name": "Qwen3 4B", "family": "Dense", "total_b": 4.0, "active_b": 4.0},
        {"name": "Qwen3 14B", "family": "Dense", "total_b": 14.0, "active_b": 14.0},
        {"name": "Qwen3 32B", "family": "Dense", "total_b": 32.0, "active_b": 32.0},
        {"name": "Llama 3.1 8B", "family": "Dense", "total_b": 8.0, "active_b": 8.0},
        {"name": "Llama 3.1 70B", "family": "Dense", "total_b": 70.0, "active_b": 70.0},
        {"name": "Gemma3 12B", "family": "Dense", "total_b": 12.0, "active_b": 12.0},
        {"name": "Gemma3 27B", "family": "Dense", "total_b": 27.0, "active_b": 27.0},
        {"name": "Qwen3 MoE 30B-A3B", "family": "MoE", "total_b": 30.0, "active_b": 3.0},
        {"name": "Qwen3 MoE 235B-A22B", "family": "MoE", "total_b": 235.0, "active_b": 22.0},  # p. 11 misprints A122B; pp. 59-60 say A22B
        {"name": "GPT-OSS 21B-A3B", "family": "MoE", "total_b": 21.0, "active_b": 3.0},
        {"name": "GPT-OSS 117B-A5B", "family": "MoE", "total_b": 117.0, "active_b": 5.0},
        {"name": "Kimi Moonlight 16B-A3B", "family": "MoE", "total_b": 16.0, "active_b": 3.0},
        {"name": "Kimi-k2 1T-A32B", "family": "MoE", "total_b": 1000.0, "active_b": 32.0},
        {"name": "DeepSeek V3 671B-A37B", "family": "MoE", "total_b": 671.0, "active_b": 37.0},
        {"name": "Zamba2 1.2B", "family": "Hybrid", "total_b": 1.2, "active_b": 1.2},
        {"name": "Zamba2 2.7B", "family": "Hybrid", "total_b": 2.7, "active_b": 2.7},
        {"name": "Zamba2 7B", "family": "Hybrid", "total_b": 7.0, "active_b": 7.0},
        {"name": "Falcon-H1 0.5B", "family": "Hybrid", "total_b": 0.5, "active_b": 0.5},
        {"name": "Falcon-H1 1.5B", "family": "Hybrid", "total_b": 1.5, "active_b": 1.5},
        {"name": "Falcon-H1 3B", "family": "Hybrid", "total_b": 3.0, "active_b": 3.0},
        {"name": "Falcon-H1 7B", "family": "Hybrid", "total_b": 7.0, "active_b": 7.0},
        {"name": "Falcon-H1 34B", "family": "Hybrid", "total_b": 34.0, "active_b": 34.0},
        {"name": "Qwen3-Next 80B-A3B", "family": "MoE+Hybrid", "total_b": 80.0, "active_b": 3.0},
        {"name": "MiniMax-01 456B-A46B", "family": "MoE+Hybrid", "total_b": 456.0, "active_b": 46.0},
    ]
    check("Landscape count loaded", len(landscape) == 32, f"{len(landscape)} plotted configs from p.11 table (0.135B to 1000B)")

    # 4. Benchmark suite & binomial noise floor (p. 19).
    print("\n== 4. Benchmark suite & discriminative power (pp. 18-19) ==")
    benchmarks = [
        {"name": "MMLU", "domain": "Knowledge", "type": "Multiple choice", "n_full": 14000, "n_ablation": 1000, "omitted_1b": False, "chance": 0.25},
        {"name": "ARC", "domain": "Science", "type": "Multiple choice", "n_full": 7000, "n_ablation": 1000, "omitted_1b": False, "chance": 0.25},
        {"name": "HellaSwag", "domain": "Commonsense", "type": "Multiple choice", "n_full": 10000, "n_ablation": 1000, "omitted_1b": False, "chance": 0.25},
        {"name": "WinoGrande", "domain": "Commonsense", "type": "Binary choice", "n_full": 1700, "n_ablation": 1000, "omitted_1b": False, "chance": 0.50},
        {"name": "CommonSenseQA", "domain": "Commonsense", "type": "Multiple choice", "n_full": 1100, "n_ablation": 1000, "omitted_1b": False, "chance": 0.20},
        {"name": "OpenBookQA", "domain": "Science", "type": "Multiple choice", "n_full": 500, "n_ablation": 500, "omitted_1b": False, "chance": 0.25},
        {"name": "PIQA", "domain": "Physical", "type": "Binary choice", "n_full": 1800, "n_ablation": 1000, "omitted_1b": False, "chance": 0.50},
        {"name": "GSM8K", "domain": "Math", "type": "Free-form", "n_full": 1300, "n_ablation": 1300, "omitted_1b": True, "chance": 0.00},
        {"name": "HumanEval", "domain": "Code", "type": "Free-form", "n_full": 164, "n_ablation": 164, "omitted_1b": True, "chance": 0.00},
    ]
    z95 = 1.959963984540054
    for b in benchmarks:
        n_a = b["n_ablation"]
        n_f = b["n_full"]
        b["se_single_ablation_pp"] = math.sqrt(0.25 / n_a) * 100.0
        b["se_single_full_pp"] = math.sqrt(0.25 / n_f) * 100.0
        b["se_diff_unpaired_pp"] = math.sqrt(2.0 * 0.25 / n_a) * 100.0
        b["se_diff_paired80_pp"] = math.sqrt(2.0 * 0.25 * (1.0 - 0.80) / n_a) * 100.0
        b["hw95_single_pp"] = z95 * b["se_single_ablation_pp"]
        b["hw95_unpaired_pp"] = z95 * b["se_diff_unpaired_pp"]
        b["hw95_paired80_pp"] = z95 * b["se_diff_paired80_pp"]
        b["hw95_full_single_pp"] = z95 * b["se_single_full_pp"]
        b["hw95_full_unpaired_pp"] = z95 * math.sqrt(2.0 * 0.25 / n_f) * 100.0
        b["hw95_full_paired80_pp"] = z95 * math.sqrt(2.0 * 0.25 * (1.0 - 0.80) / n_f) * 100.0
        note_1b = "3B-only" if b["omitted_1b"] else "1B abl."
        print(
            f"  {b['name']:14s} ({note_1b}) full={n_f:5d} eval_n={n_a:4d}  "
            f"SE(p=0.5)={b['se_single_ablation_pp']:.2f}pp  "
            f"diff_SE unp={b['se_diff_unpaired_pp']:.2f}pp  pair(.80)={b['se_diff_paired80_pp']:.2f}pp"
        )
    check("HumanEval worst-case single-run SE > 3.8pp", benchmarks[-1]["se_single_ablation_pp"] > 3.8, f"{benchmarks[-1]['se_single_ablation_pp']:.2f}pp")
    check("OpenBookQA capped at 500 < 1000", benchmarks[5]["n_ablation"] == 500, "SE=2.24pp")

    # Regression tests: Frechet-Hoeffding Bernoulli bounds & non-finite cost inputs.
    fh_raised = False
    try:
        eval_power(p0=0.25, delta=0.08, n=1000, rho=0.95)
    except ValueError:
        fh_raised = True
    check("eval_power rejects rho > Frechet-Hoeffding bound", fh_raised, "p0=0.25, delta=0.08, rho=0.95 > rho_max=0.8227")
    p0_fh, p1_fh = 0.25, 0.33
    rmax_fh = (min(p0_fh, p1_fh) - p0_fh * p1_fh) / math.sqrt(p0_fh * (1 - p0_fh) * p1_fh * (1 - p1_fh))
    fh_edge = eval_power(p0=p0_fh, delta=0.08, n=1000, rho=rmax_fh)
    check("eval_power accepts exact rho_max", math.isfinite(fh_edge["n_for_80"]) and fh_edge["n_for_80"] > 0, f"rho_max={rmax_fh:.4f}, n80={math.ceil(fh_edge['n_for_80'])}")
    nonfin_raised = True
    for bad_call in (
        lambda: cost_estimator(float("nan"), 11.0),
        lambda: cost_estimator(3.0, float("inf")),
        lambda: cost_estimator(3.0, 11.0, mfu=float("nan")),
        lambda: eval_power(0.50, 0.02, float("nan")),
        lambda: eval_power(0.50, 0.02, float("inf")),
    ):
        try:
            bad_call()
            nonfin_raised = False
        except ValueError:
            pass
    check("cost_estimator and eval_power reject NaN and Inf", nonfin_raised, "ValueError on NaN/Inf")

    # Seeded Monte Carlo check verifying eval_power against empirical paired & unpaired rejection rates.
    rng = np.random.default_rng(20251030)
    trials = 25_000
    p0_mc, delta_mc, n_mc = 0.50, 0.02, 1000
    p1_mc = p0_mc + delta_mc
    z_crit = 1.959963984540054

    # Unpaired Monte Carlo
    k0 = rng.binomial(n_mc, p0_mc, size=trials)
    k1 = rng.binomial(n_mc, p1_mc, size=trials)
    ph0, ph1 = k0 / n_mc, k1 / n_mc
    pbar = 0.5 * (ph0 + ph1)
    se_pool = np.sqrt(np.maximum(2.0 * pbar * (1.0 - pbar) / n_mc, 1e-18))
    emp_pow_unp = float(np.mean(np.abs((ph1 - ph0) / se_pool) > z_crit))
    ana_unp = eval_power(p0_mc, delta_mc, n_mc, rho=0.0)
    mc_se_unp = math.sqrt(ana_unp["power"] * (1.0 - ana_unp["power"]) / trials)
    check(
        "MC unpaired power matches normal approx",
        abs(emp_pow_unp - ana_unp["power"]) < 3.5 * mc_se_unp,
        f"emp={emp_pow_unp:.4f} ana={ana_unp['power']:.4f} tol={3.5*mc_se_unp:.4f}",
    )

    # Paired McNemar Monte Carlo with correlation rho = 0.80.
    rho_mc = 0.80
    v0_mc, v1_mc = p0_mc * (1.0 - p0_mc), p1_mc * (1.0 - p1_mc)
    p11 = p0_mc * p1_mc + rho_mc * math.sqrt(v0_mc * v1_mc)
    p10 = p0_mc - p11  # baseline right, candidate wrong
    p01 = p1_mc - p11  # baseline wrong, candidate right
    p00 = 1.0 - p11 - p10 - p01
    assert p00 >= 0 and p10 >= 0 and p01 >= 0
    draws = rng.multinomial(n_mc, [p00, p10, p01, p11], size=trials)
    n10, n01 = draws[:, 1], draws[:, 2]
    disc = np.maximum(n10 + n01, 1)
    z_mcnemar = (n01 - n10) / np.sqrt(disc)
    emp_pow_pair = float(np.mean(np.abs(z_mcnemar) > z_crit))
    ana_pair = eval_power(p0_mc, delta_mc, n_mc, rho=rho_mc)
    mc_se_pair = math.sqrt(ana_pair["power"] * (1.0 - ana_pair["power"]) / trials)
    check(
        "MC paired McNemar power matches normal approx",
        abs(emp_pow_pair - ana_pair["power"]) < 3.5 * mc_se_pair,
        f"emp={emp_pow_pair:.4f} ana={ana_pair['power']:.4f} tol={3.5*mc_se_pair:.4f}",
    )
    print(f"  Empirical pairing gain (n=1000, d=2pp, rho=0.80): {emp_pow_unp*100:.1f}% -> {emp_pow_pair*100:.1f}%")

    # Bootstrap CI verification on one synthetic paired benchmark draw (n=1000, B=4000).
    sample_n = 1000
    one_draw = rng.multinomial(sample_n, [p00, p10, p01, p11])
    diffs = np.concatenate([
        np.zeros(one_draw[0]),
        np.full(one_draw[1], -1.0),
        np.full(one_draw[2], +1.0),
        np.zeros(one_draw[3]),
    ])
    obs_diff = float(np.mean(diffs))
    idx = rng.integers(0, sample_n, size=(4000, sample_n))
    boot_means = np.mean(diffs[idx], axis=1)
    boot_se = float(np.std(boot_means, ddof=1))
    emp_diff_se = float(np.std(diffs, ddof=1) / math.sqrt(sample_n))
    se_of_boot_se = emp_diff_se / math.sqrt(2.0 * 3999)
    check(
        "Paired bootstrap SE matches sample paired SE",
        abs(boot_se - emp_diff_se) < 6.0 * se_of_boot_se + 0.0005,
        f"obs={obs_diff*100:+.2f}pp boot_SE={boot_se*100:.3f}pp sample_SE={emp_diff_se*100:.3f}pp",
    )

    # 5. Cloze-formulation (CF) character normalization & length-bias simulation (p. 19).
    print("\n== 5. Cloze-formulation character normalization & MCF vs CF (p. 19) ==")
    cf_demo = score_cloze_choices(
        choices=["cat", "domestic feline mammal"],
        token_logprobs=[[-1.9], [-2.1, -2.0, -2.0, -2.0]],
    )
    check("CF demo flips short-answer bias", cf_demo["pick_raw"] == 0 and cf_demo["pick_char"] == 1,
          f"raw: {cf_demo['raw_sums'][0]:.2f} vs {cf_demo['raw_sums'][1]:.2f}; char: {cf_demo['char_norms'][0]:.3f} vs {cf_demo['char_norms'][1]:.3f}")
    # 5000 trials where short (6 chars) and long (18 chars) choices have IDENTICAL expected log-prob/char = -0.35.
    n_cf = 5000
    lp_short_char = rng.normal(-0.35, 0.08, size=n_cf)
    lp_long_char = rng.normal(-0.35, 0.08, size=n_cf)
    raw_short, raw_long = lp_short_char * 6.0, lp_long_char * 18.0
    raw_pick_short_rate = float(np.mean(raw_short > raw_long))
    norm_pick_short_rate = float(np.mean(lp_short_char > lp_long_char))
    check("Unnormalized sum heavily favors short string", raw_pick_short_rate > 0.99, f"{raw_pick_short_rate*100:.2f}% short")
    check("Char-normalized CF removes length bias (~50%)", abs(norm_pick_short_rate - 0.5) < 0.025, f"{norm_pick_short_rate*100:.2f}% short")

    # Illustrative synthetic trajectory for Scene 7 (early MCF near chance vs CF smooth rise).
    # Explicitly labeled as an illustrative synthetic model, NOT raw LightEval curves.
    ckpts = [0, 5, 10, 15, 20, 30, 45]
    cf_cand = [27.0, 31.4, 34.8, 37.9, 40.5, 44.6, 48.2]
    cf_base = [26.8, 29.9, 32.6, 35.1, 37.4, 41.2, 44.7]
    mcf_cand = [24.6, 25.4, 24.9, 25.8, 26.2, 27.9, 31.4]
    mcf_base = [25.2, 24.7, 25.6, 25.1, 25.9, 27.0, 29.8]

    # 6. SmolLM3 cost table (p. 20) & GPU sizing (pp. 160, 199).
    print("\n== 6. SmolLM3 compute table & cluster sizing (pp. 20, 160, 199) ==")
    phases = [
        ("Main pretraining run", "384", "30", 384 * 30 * 24),
        ("Ablations (pretraining)", "192", "15", 192 * 15 * 24),
        ("Ablations (mid-training)", "192", "10", 192 * 10 * 24),
        ("Training reset & debugging", "384/192", "3/4", (384 * 3 + 192 * 4) * 24),
    ]
    table_total = sum(x[3] for x in phases)
    overhead = sum(x[3] for x in phases[1:])
    overhead_pct_of_main = overhead / phases[0][3] * 100.0
    overhead_pct_of_total = overhead / table_total * 100.0
    check("p.20 main GPU-h exact", phases[0][3] == 276_480, f"{phases[0][3]:,}")
    check("p.20 pretrain abl GPU-h exact", phases[1][3] == 69_120, f"{phases[1][3]:,}")
    check("p.20 midtrain abl GPU-h exact", phases[2][3] == 46_080, f"{phases[2][3]:,}")
    check("p.20 reset/debug GPU-h exact", phases[3][3] == 46_080, f"384*3*24 + 192*4*24 = {phases[3][3]:,}")
    check("p.20 total GPU-h exact", table_total == 437_760, f"{table_total:,}")
    check("p.20 overhead sum exact", overhead == 161_280, f"{overhead:,} = {overhead_pct_of_main:.1f}% of main, {overhead_pct_of_total:.1f}% of total")

    # Source discrepancy check: prose says 20 days on pre-training ablations vs table 15 days.
    prose_pretrain_h = 192 * 20 * 24
    prose_total_h = phases[0][3] + prose_pretrain_h + phases[2][3] + phases[3][3]
    print(f"  DISCREPANCY p.20: table=15d ({phases[1][3]:,} GPU-h) vs prose=20d ({prose_pretrain_h:,} GPU-h), diff=+{prose_pretrain_h - phases[1][3]:,} GPU-h, total={prose_total_h:,}")

    est_720 = cost_estimator(3.0, 11.0, mfu=0.30, peak_tflops=720.0, num_gpus=384, reserve_frac=overhead / phases[0][3])
    est_990 = cost_estimator(3.0, 11.0, mfu=0.30, peak_tflops=990.0, num_gpus=384, reserve_frac=overhead / phases[0][3])
    realized_tflops = est_720["flops"] / (phases[0][3] * 3600.0) / 1e12
    realized_mfu_990 = realized_tflops / 990.0 * 100.0
    realized_mfu_720 = realized_tflops / 720.0 * 100.0
    stage_sum_t = 8.0 + 2.0 + 1.1
    flops_11p1 = 6.0 * 3e9 * stage_sum_t * 1e12
    check("p.199 6ND FLOPs exact", math.isclose(est_720["flops"], 1.98e23, rel_tol=1e-12), f"{est_720['flops']:.3e}")
    check("p.199 sizing @720*0.30 ~379 GPUs", abs(est_720["gpus_for_4w"] - 379.0) < 0.2, f"{est_720['gpus_for_4w']:.2f} GPUs")
    print(f"  Sizing @990*0.30 (p.160 peak): {est_990['gpus_for_4w']:.2f} GPUs (4w)")
    print(f"  Realized over 276,480 GPU-h (incl. downtime): {realized_tflops:.1f} TFLOPS/GPU ({realized_mfu_990:.1f}% of 990, {realized_mfu_720:.1f}% of 720)")
    print(f"  Note: Stage 1+2+3 = 8T+2T+1.1T = {stage_sum_t:.1f}T -> {flops_11p1:.3e} FLOPs")

    # 7. Local Apple M3 Max arm64 CPU micro-benchmark (NOT H100).
    print("\n== 7. Local Apple M3 Max CPU sanity micro-benchmark (tiny SwiGLU LM) ==")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    tiny = TinyLM(vocab=512, d=128, L=2, nh=4, d_ff=384)
    n_tiny = sum(p.numel() for p in tiny.parameters())
    B_t, S_t = 4, 128
    ids = torch.randint(0, 512, (B_t, S_t))
    opt = torch.optim.AdamW(tiny.parameters(), lr=1e-3)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        out = tiny(ids[:, :-1])
        loss = F.cross_entropy(out.reshape(-1, 512), ids[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
    times_ms = []
    for _ in range(15):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out = tiny(ids[:, :-1])
        loss = F.cross_entropy(out.reshape(-1, 512), ids[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    med_ms = float(np.median(times_ms))
    q25, q75 = float(np.percentile(times_ms, 25)), float(np.percentile(times_ms, 75))
    toks_per_step = B_t * (S_t - 1)
    cpu_tok_s = toks_per_step / (med_ms / 1000.0)
    cpu_gflops = 6.0 * n_tiny * toks_per_step / (med_ms / 1000.0) / 1e9
    h100_speedup_est = (216e12) / (cpu_gflops * 1e9)
    check("TinyLM forward/backward finite & positive timing", med_ms > 0 and math.isfinite(float(loss.item())),
          f"N={n_tiny:,}, med={med_ms:.2f}ms (IQR {q25:.2f}-{q75:.2f}ms), {cpu_tok_s:,.0f} tok/s, {cpu_gflops:.1f} GFLOP/s (~{h100_speedup_est:,.0f}x slower than 1 H100 @216 TFLOPS)")

    # 8. Companion Self-Checks (distinct params, ZERO spoilers in body!).
    print("\n== 8. Companion Self-Check answers (EX1, EX2, EX3) ==")
    # EX1: d=1536, L=24, nh=24, nkv=6 (GQA-4), d_ff=6144, V=128256, tied vs untied, iso-budget L'
    ex1_tied = param_count(1536, 24, 24, 6, 6144, 128256, True)
    ex1_untied = param_count(1536, 24, 24, 6, 6144, 128256, False)
    ex1_meta_t = meta_llama_params(1536, 24, 24, 6, 6144, 128256, True)
    ex1_meta_u = meta_llama_params(1536, 24, 24, 6, 6144, 128256, False)
    check("EX1 matches meta LlamaForCausalLM", ex1_tied["total"] == ex1_meta_t and ex1_untied["total"] == ex1_meta_u)
    ex1_emb_add = ex1_untied["total"] - ex1_tied["total"]
    ex1_layer_cost = ex1_tied["params_per_layer"]
    ex1_best = min(
        (
            (abs(param_count(1536, Lc, 24, 6, 6144, 128256, False)["total"] - ex1_tied["total"]), Lc,
             param_count(1536, Lc, 24, 6, 6144, 128256, False)["total"])
            for Lc in range(15, 25)
        ),
        key=lambda t: t[0],
    )
    ex1_l19 = param_count(1536, 19, 24, 6, 6144, 128256, False)["total"]
    ex1_l18 = param_count(1536, 18, 24, 6, 6144, 128256, False)["total"]
    print(f"  EX1 tied L=24: {ex1_tied['total']:,} ({ex1_tied['total_b']:.4f}B), emb={ex1_tied['embeddings']:,}, attn={ex1_tied['attention']:,}, ffn={ex1_tied['ffn']:,}, norms={ex1_tied['norms']:,}")
    print(f"  EX1 untied L=24: {ex1_untied['total']:,} (+{ex1_emb_add:,} = +{ex1_emb_add/ex1_tied['total']*100:.2f}%)")
    print(f"  EX1 per layer: {ex1_layer_cost:,}; best L'={ex1_best[1]} -> {ex1_best[2]:,} (diff={(ex1_best[2]-ex1_tied['total'])/1e6:+.2f}M, {(ex1_best[2]-ex1_tied['total'])/ex1_tied['total']*100:+.2f}%)")
    print(f"  EX1 neighbor L=18: {ex1_l18:,} ({(ex1_l18-ex1_tied['total'])/1e6:+.2f}M), L=19: {ex1_l19:,} ({(ex1_l19-ex1_tied['total'])/1e6:+.2f}M)")

    # EX2: 7B dense, 2.5T tokens, 21 days, 32% MFU, 45% reserve, $2.50/GPU-hr
    ex2_720 = cost_estimator(7.0, 2.5, mfu=0.32, peak_tflops=720.0, num_gpus=1, usd_per_gpu_hr=2.50, reserve_frac=0.45)
    ex2_gpus_720_exact = ex2_720["gpu_hours_main"] / (21.0 * 24.0)
    ex2_nodes_720 = math.ceil(ex2_gpus_720_exact / 8.0)
    ex2_gpus_720_node = ex2_nodes_720 * 8
    ex2_days_720_node = ex2_720["gpu_hours_main"] / (ex2_gpus_720_node * 24.0)
    ex2_990 = cost_estimator(7.0, 2.5, mfu=0.32, peak_tflops=990.0, num_gpus=1, usd_per_gpu_hr=2.50, reserve_frac=0.45)
    ex2_gpus_990_exact = ex2_990["gpu_hours_main"] / (21.0 * 24.0)
    ex2_nodes_990 = math.ceil(ex2_gpus_990_exact / 8.0)
    ex2_gpus_990_node = ex2_nodes_990 * 8
    ex2_actual_days_if_undersized = ex2_720["gpu_hours_main"] / (ex2_gpus_990_node * 24.0)
    ex2_extra_days = ex2_actual_days_if_undersized - 21.0
    print(f"  EX2 C = {ex2_720['flops']:.3e} FLOPs; @720*0.32={ex2_720['eff_tflops']:.1f} TF/s -> main={ex2_720['gpu_hours_main']:,.1f} GPU-h")
    print(f"  EX2 @720 GPUs for 21d: {ex2_gpus_720_exact:.2f} -> {ex2_nodes_720} nodes ({ex2_gpus_720_node} GPUs), {ex2_days_720_node:.2f} d")
    print(f"  EX2 @990 GPUs for 21d: {ex2_gpus_990_exact:.2f} -> {ex2_nodes_990} nodes ({ex2_gpus_990_node} GPUs); if true eff=230.4 TF/s, takes {ex2_actual_days_if_undersized:.2f} d (+{ex2_extra_days:.2f} d)")
    print(f"  EX2 reserve(45%)={ex2_720['gpu_hours_reserve']:,.1f} GPU-h, total={ex2_720['gpu_hours_total']:,.1f} GPU-h, cost=${ex2_720['cost_usd_total']:,.0f}")

    # EX3: p0=0.55, delta=0.025, alpha=0.05, n in {164, 1000}, rho in {0.0, 0.75}, n* for 80% power
    ex3_164_u = eval_power(0.55, 0.025, 164, rho=0.0, alpha=0.05)
    ex3_1000_u = eval_power(0.55, 0.025, 1000, rho=0.0, alpha=0.05)
    ex3_1000_p = eval_power(0.55, 0.025, 1000, rho=0.75, alpha=0.05)
    print(f"  EX3 n=164  unpaired: SE_alt={ex3_164_u['se_alt']*100:.2f}pp, z_mean={ex3_164_u['z_mean']:.3f}, power={ex3_164_u['power']*100:.1f}%")
    print(f"  EX3 n=1000 unpaired: SE_alt={ex3_1000_u['se_alt']*100:.2f}pp, z_mean={ex3_1000_u['z_mean']:.3f}, power={ex3_1000_u['power']*100:.1f}%, n80={math.ceil(ex3_1000_u['n_for_80']):,}")
    print(f"  EX3 n=1000 paired(.75): SE_alt={ex3_1000_p['se_alt']*100:.2f}pp, z_mean={ex3_1000_p['z_mean']:.3f}, power={ex3_1000_p['power']*100:.1f}%, n80={math.ceil(ex3_1000_p['n_for_80']):,}")

    # 9. Emit window.CH01 data JS for scenes and interactive widgets.
    data = {
        "meta": {
            "date": RUN_DATE,
            "platform": f"{platform.system()} {platform.machine()}",
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "params": param_rows,
        "yaml": {
            "dp": dp,
            "batchAcc": batch_acc,
            "mbs": mbs,
            "seqLen": seqlen,
            "gbs": gbs,
            "trainSteps": train_steps,
            "yamlTokensB": yaml_tokens / 1e9,
            "proseTokensB": 45.0,
            "stepsFor45B": round(steps_for_45b),
            "tokPerSecPerGpu": tok_per_s_per_gpu,
            "hoursYaml": round(hours_yaml, 2),
            "hours45B": round(hours_45b, 2),
            "tokens1p5DaysB": round(tokens_1p5_days / 1e9, 2),
            "warmupSteps": warmup_steps,
            "decaySteps": decay_steps,
            "lrPeak": lr_peak,
            "lrMin": lr_min,
            "mix": [
                {"name": "FineWeb-Edu", "weight": 0.70},
                {"name": "Stack-Edu-Python", "weight": 0.20},
                {"name": "FineMath-3plus", "weight": 0.10},
            ],
        },
        "landscape": landscape,
        "benchmarks": benchmarks,
        "mc": {
            "trials": trials,
            "p0": p0_mc,
            "delta": delta_mc,
            "n": n_mc,
            "rho": rho_mc,
            "empUnpairedPower": round(emp_pow_unp, 4),
            "anaUnpairedPower": round(ana_unp["power"], 4),
            "empPairedPower": round(emp_pow_pair, 4),
            "anaPairedPower": round(ana_pair["power"], 4),
            "obsBootDiffPp": round(obs_diff * 100.0, 2),
            "bootSePp": round(boot_se * 100.0, 3),
        },
        "cf": {
            "demoChoices": ["cat", "domestic feline mammal"],
            "demoLens": [len("cat"), len("domestic feline mammal")],
            "demoTokLens": [1, 4],
            "demoRaw": [round(x, 3) for x in cf_demo["raw_sums"]],
            "demoTokMean": [round(x, 3) for x in cf_demo["tok_means"]],
            "demoCharNorm": [round(x, 3) for x in cf_demo["char_norms"]],
            "rawPickShortPct": round(raw_pick_short_rate * 100.0, 2),
            "normPickShortPct": round(norm_pick_short_rate * 100.0, 2),
            "synthCkpts": ckpts,
            "synthCfCand": cf_cand,
            "synthCfBase": cf_base,
            "synthMcfCand": mcf_cand,
            "synthMcfBase": mcf_base,
        },
        "cost": {
            "phases": [
                {"name": p[0], "gpus": p[1], "days": p[2], "gpuHours": p[3]}
                for p in phases
            ],
            "totalGpuHours": table_total,
            "overheadGpuHours": overhead,
            "overheadPctMain": round(overhead_pct_of_main, 1),
            "overheadPctTotal": round(overhead_pct_of_total, 1),
            "prosePretrainHours": prose_pretrain_h,
            "proseTotalHours": prose_total_h,
            "flops3B11T": est_720["flops"],
            "gpus720For4w": round(est_720["gpus_for_4w"], 2),
            "gpus990For4w": round(est_990["gpus_for_4w"], 2),
            "realizedTflops": round(realized_tflops, 1),
            "realizedMfu990Pct": round(realized_mfu_990, 1),
            "realizedMfu720Pct": round(realized_mfu_720, 1),
        },
        "localBench": {
            "nParams": n_tiny,
            "batch": B_t,
            "seqLen": S_t,
            "medianMs": round(med_ms, 2),
            "q25Ms": round(q25, 2),
            "q75Ms": round(q75, 2),
            "tokPerSec": round(cpu_tok_s, 1),
            "gflops": round(cpu_gflops, 1),
            "h100SpeedupEst": round(h100_speedup_est),
        },
    }

    out_js = ROOT / "assets" / "ch01-data.js"
    out_js.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "/* Generated by checks/ch01_checks.py on "
        + RUN_DATE
        + ". Do not edit by hand. */\n"
    )
    keep_saved(data, __file__, "localBench")
    out_js.write_text(
        header + "window.CH01 = " + json.dumps(data, indent=2) + ";\n",
        encoding="utf-8",
    )

    print("\n" + "-" * 72)
    print(f"Summary: {PASSED} passed, {FAILED} failed. Wrote {out_js.relative_to(ROOT)}")
    if FAILED:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
