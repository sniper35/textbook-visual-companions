"""Deterministic numerical verification suite for The Smol Training Playbook, Chapter 2.

Covers Allal et al. (Hugging Face, Oct. 2025), pp. 21-54:
  - Attention KV-cache formulas (MHA, MQA, GQA, MLA) and Llama 3 / SmolLM3-scale presets
  - Exact parameter counts for p. 26 GQA table and pp. 37-39 tied vs untied ablations
  - Intra-document block-diagonal masking on p. 31 [5,4,6] + synthetic short-doc packing MC
  - RoPE frequencies, wavelengths, p. 42 docstring check, p. 43 sine cross-term, ABF, YaRN
  - MLA query absorption (p. 47 transpose check) and Partial RoPE split
  - Five attention-scope masks (S=16, pretrain W=8, pp. 47-49)
  - Z-loss exact gradient, logit-shift invariance, toy head |log Z| drift, RMSNorm Jacobian,
    and embedding weight decay gradient amplification on a tiny CPU transformer
  - Worked answers for companion Self-Checks #ex1, #ex2, and #ex3

Exports `assets/ch02-data.js` (`window.CH02`) and writes stdout log to `data/ch02-checks-2026-12-21.txt`.
Runs on Apple M3 Max arm64 CPU (no multi-GPU H100 / remote box runs).
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import ch02_examples as ex  # noqa: E402


def count_params(n_layers: int, d_model: int, n_q: int, n_kv: int,
                 d_ff: int, vocab: int, tied: bool = True,
                 d_head: int | None = None) -> dict[str, float]:
    dh = d_model // n_q if d_head is None else d_head
    emb = vocab * d_model * (1 if tied else 2)
    attn_per = d_model * (n_q * dh) + 2 * d_model * (n_kv * dh) + (n_q * dh) * d_model
    ffn_per = 3 * d_model * d_ff  # SwiGLU gate, up, down
    norm_per = 2 * d_model
    total = emb + n_layers * (attn_per + ffn_per + norm_per) + d_model
    return {
        "total": float(total),
        "emb": float(emb),
        "attn": float(n_layers * attn_per),
        "ffn": float(n_layers * ffn_per),
        "norm": float(n_layers * norm_per + d_model),
        "emb_pct": 100.0 * emb / total,
        "attn_pct": 100.0 * (n_layers * attn_per) / total,
        "ffn_pct": 100.0 * (n_layers * ffn_per) / total,
    }


def make_scope_masks(seq: int = 16, window: int = 8, chunk: int = 4,
                     local_w: int = 3, sinks: int = 2) -> dict[str, dict]:
    """Build the five 16x16 attention-scope patterns from pp. 47-49 (pretrain window W=8)."""
    idx = np.arange(seq)
    i = idx[:, None]
    j = idx[None, :]
    causal = j <= i

    # Build DCA (An et al., 2024) explicitly with its remapped relative distance matrix:
    # intra-chunk keeps r - c in [0, chunk-1]; successive-chunk local window keeps r - c <= local_w;
    # inter-chunk assigns query position (window - 1) and key position (c % chunk), capping
    # effective relative distance strictly inside [0, window - 1].
    dca_mask = np.zeros((seq, seq), dtype=bool)
    raw_dist = i - j
    dca_eff_dist = np.full((seq, seq), -1, dtype=int)
    for r in range(seq):
        rc = r // chunk
        for c in range(r + 1):
            cc = c // chunk
            if rc == cc:
                dca_mask[r, c] = True
                dca_eff_dist[r, c] = r - c
            elif rc == cc + 1 and (r - c) <= local_w:
                dca_mask[r, c] = True
                dca_eff_dist[r, c] = r - c
            elif rc > cc:
                dca_mask[r, c] = True
                dca_eff_dist[r, c] = (window - 1) - (c % chunk)

    # StreamingLLM (Xiao et al., 2024, Sec. 3.2) numbers positions inside the rolling cache, not in
    # the original text, so the query sits (kept - 1 - slot) positions after each kept key.
    sink_mask = causal & ((j < sinks) | ((i - j) < (window - sinks)))
    slot = np.cumsum(sink_mask, axis=1) - 1
    sink_eff_dist = np.where(sink_mask, sink_mask.sum(axis=1)[:, None] - 1 - slot, -1)

    patterns = {
        "causal": (causal, raw_dist),
        "chunked": (causal & ((i // window) == (j // window)), raw_dist),
        "swa": (causal & ((i - j) < window), raw_dist),
        "dca": (dca_mask, dca_eff_dist),
        "swa_sink": (sink_mask, sink_eff_dist),
    }
    total_causal = int(causal.sum())
    summary = {}
    for name, (mask, eff_dist) in patterns.items():
        active = int(mask.sum())
        ood_raw = int((mask & (raw_dist >= window)).sum())
        ood_eff = int((mask & (eff_dist >= window)).sum())
        max_eff = int(eff_dist[mask].max())
        summary[name] = {
            "mask": mask.astype(int).tolist(),
            "active": active,
            "density_pct": 100.0 * active / total_causal,
            "ood_raw": ood_raw,
            "ood_eff": ood_eff,
            "max_eff_dist": max_eff,
        }
    assert summary["causal"]["ood_eff"] > 0
    assert summary["dca"]["ood_raw"] > 0 and summary["dca"]["ood_eff"] == 0
    assert summary["dca"]["max_eff_dist"] < window
    assert summary["swa_sink"]["ood_raw"] == 15 and summary["swa_sink"]["ood_eff"] == 0
    assert summary["swa_sink"]["max_eff_dist"] == window - 1
    return summary


def synthetic_packing_mc(seq_len: int = 4096, n_packs: int = 2000,
                         seed: int = 42) -> dict[str, float]:
    """Monte Carlo cross-document attention fraction for a synthetic short-doc mix.

    Models p. 30's observation (>80% of docs < 2k tokens) using a log-normal length
    distribution calibrated so ~85% of documents fall below 2,000 tokens.
    """
    rng = np.random.default_rng(seed)
    mu, sigma = math.log(650.0), 0.95
    # Verify fraction < 2000 tokens on a large draw.
    pool = np.clip(np.round(rng.lognormal(mu, sigma, size=200000)).astype(int), 64, 16384)
    frac_lt_2k = float(np.mean(pool < 2000))
    total_causal = seq_len * (seq_len + 1) / 2.0

    cross_fracs = np.empty(n_packs, dtype=np.float64)
    docs_per_pack = np.empty(n_packs, dtype=np.float64)
    ptr = 0
    for p in range(n_packs):
        rem = seq_len
        intra = 0.0
        nd = 0
        while rem > 0:
            ln = int(pool[ptr % len(pool)])
            ptr += 1
            take = min(ln, rem)
            intra += take * (take + 1) / 2.0
            rem -= take
            nd += 1
        cross_fracs[p] = (total_causal - intra) / total_causal
        docs_per_pack[p] = nd

    return {
        "pool_frac_lt_2k_pct": 100.0 * frac_lt_2k,
        "pool_median_len": float(np.median(pool)),
        "mean_docs_per_pack": float(np.mean(docs_per_pack)),
        "mean_cross_pct": 100.0 * float(np.mean(cross_fracs)),
        "se_cross_pct": 100.0 * float(np.std(cross_fracs, ddof=1) / math.sqrt(n_packs)),
        "n_packs": float(n_packs),
    }


def embedding_wd_experiment(steps: int = 120, seed: int = 23) -> dict[str, list[float]]:
    """Compare embedding weight norm and early-layer grad norm with wd=0.1 vs wd=0.0."""
    def run(emb_wd: float) -> dict[str, list[float]]:
        torch.manual_seed(seed)
        vocab, d_model = 128, 32
        emb = nn.Embedding(vocab, d_model)
        nn.init.normal_(emb.weight, std=0.5)
        norm_w = nn.Parameter(torch.ones(d_model))
        head = nn.Linear(d_model, vocab, bias=False)
        params = [
            {"params": [emb.weight], "weight_decay": emb_wd},
            {"params": [norm_w], "weight_decay": 0.0},
            {"params": list(head.parameters()), "weight_decay": 0.0},
        ]
        opt = torch.optim.AdamW(params, lr=0.08, betas=(0.9, 0.95))
        emb_norms, grad_norms = [], []
        for step in range(steps):
            x_idx = torch.randint(0, vocab, (32, 8))
            targets = torch.randint(0, vocab, (32, 8))
            opt.zero_grad()
            h = emb(x_idx)
            rms = torch.sqrt(torch.mean(h * h, dim=-1, keepdim=True) + 1e-6)
            hn = (h / rms) * norm_w
            logits = head(hn)
            loss = F.cross_entropy(logits.view(-1, vocab), targets.view(-1))
            loss.backward()
            gn = float(emb.weight.grad.norm().item())
            en = float(emb.weight.norm(dim=-1).mean().item())
            opt.step()
            if step % 3 == 0 or step == steps - 1:
                emb_norms.append(round(en, 4))
                grad_norms.append(round(gn, 4))
        return {"emb_norm": emb_norms, "grad_norm": grad_norms}

    r_wd = run(0.1)
    r_no = run(0.0)
    return {
        "wd_emb_norm": r_wd["emb_norm"],
        "wd_grad_norm": r_wd["grad_norm"],
        "nowd_emb_norm": r_no["emb_norm"],
        "nowd_grad_norm": r_no["grad_norm"],
    }


def main() -> None:
    t0 = time.time()
    print("=== Smol Training Playbook Ch 2 Verification Suite ===")
    print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, "
          f"numpy {np.__version__}, device=CPU (Apple M3 Max arm64)")
    print()

    # 1. KV-cache formulas and presets
    print("[1] Attention KV-cache sizing (pp. 23-26)")
    presets = [
        {"id": "llama32_1b", "name": "Llama 3.2 1B", "n_layers": 16, "n_q": 32,
         "n_kv": 8, "d_head": 64, "d_model": 2048, "d_ff": 8192, "vocab": 128256,
         "tied": True, "mla_factor": 4.5, "note": "Playbook ablation config (p. 15, p. 38)"},
        {"id": "smollm3_3b", "name": "SmolLM3-3B scale", "n_layers": 36, "n_q": 16,
         "n_kv": 4, "d_head": 128, "d_model": 2048, "d_ff": 11008, "vocab": 128256,
         "tied": True, "mla_factor": 4.5,
         "note": "3B, GQA 4 KV, tied, V=128,256; 36L/11008 from public release config (not printed pp. 21-54)"},
        {"id": "llama31_8b", "name": "Llama 3.1 8B", "n_layers": 32, "n_q": 32,
         "n_kv": 8, "d_head": 128, "d_model": 4096, "d_ff": 14336, "vocab": 128256,
         "tied": False, "mla_factor": 4.5, "note": "p. 23 Eq. (1) MHA=4.00 GiB; actual GQA-8=1.00 GiB"},
        {"id": "llama31_70b", "name": "Llama 3.1 70B", "n_layers": 80, "n_q": 64,
         "n_kv": 8, "d_head": 128, "d_model": 8192, "d_ff": 28672, "vocab": 128256,
         "tied": False, "mla_factor": 4.5, "note": "p. 23 Eq. (1) MHA=20.00 GiB; actual GQA-8=2.50 GiB"},
        {"id": "deepseek_v2_dim", "name": "DeepSeek-V2 scale", "n_layers": 60, "n_q": 128,
         "n_kv": 128, "d_head": 128, "d_model": 5120, "d_ff": 12288, "vocab": 102400,
         "tied": False, "mla_factor": 4.5, "note": "p. 23 MLA latent=4*d_h + 0.5*d_h RoPE = 4.5*d_h"},
    ]
    l8_mha = ex.kv_cache_gib("mha", 1, 8192, 2, 32, 128, 32)
    l8_gqa = ex.kv_cache_gib("gqa", 1, 8192, 2, 32, 128, 32, n_kv_heads=8)
    l8_gqa4 = ex.kv_cache_gib("gqa", 1, 8192, 2, 32, 128, 32, n_kv_heads=4)
    l8_gqa2 = ex.kv_cache_gib("gqa", 1, 8192, 2, 32, 128, 32, n_kv_heads=2)
    l8_mqa = ex.kv_cache_gib("mqa", 1, 8192, 2, 32, 128, 32)
    l8_mla = ex.kv_cache_gib("mla", 1, 8192, 2, 32, 128, 32)
    l70_mha = ex.kv_cache_gib("mha", 1, 8192, 2, 80, 128, 64)
    l70_gqa = ex.kv_cache_gib("gqa", 1, 8192, 2, 80, 128, 64, n_kv_heads=8)
    l8_mha_dec_gb = 2 * 2 * 8192 * 32 * 32 * 128 / 1e9
    l70_mha_dec_gb = 2 * 2 * 8192 * 80 * 64 * 128 / 1e9
    assert abs(l8_mha - 4.0) < 1e-12
    assert abs(l70_mha - 20.0) < 1e-12
    assert abs(l8_gqa - 1.0) < 1e-12
    assert abs(l70_gqa - 2.5) < 1e-12
    assert abs(l8_mla / l8_mha - 4.5 / (2 * 32)) < 1e-12
    print(f"  Llama 3 8B  S=8192 BF16: MHA={l8_mha:.3f} GiB ({l8_mha_dec_gb:.3f} GB dec), "
          f"GQA-16={l8_mha/2:.3f}, GQA-8={l8_gqa:.3f}, GQA-4={l8_gqa4:.3f}, "
          f"MLA={l8_mla:.4f}, GQA-2={l8_gqa2:.3f}, MQA={l8_mqa:.3f} GiB")
    print(f"  Llama 3 70B S=8192 BF16: MHA={l70_mha:.3f} GiB ({l70_mha_dec_gb:.3f} GB dec), "
          f"GQA-8={l70_gqa:.3f} GiB (8.0x reduction)")
    print(f"  MLA equivalence: 4.5 / 2 = {4.5/2:.2f} KV groups (DeepSeek-V2 p. 23)")
    print()

    # 2. Parameter counts: p. 26 GQA table + pp. 37-39 tied vs untied
    print("[2] Exact parameter counts (p. 26 GQA table, pp. 37-39 tied vs untied)")
    gqa_rows = [
        ("MQA", 32, 1, 16, 1.21, ""),
        ("GQA (ratio 16)", 32, 2, 16, 1.21, ""),
        ("GQA (ratio 8)", 32, 4, 16, 1.22, "Playbook table: baseline"),
        ("GQA (ratio 4)", 32, 8, 16, 1.24, "Playbook prose / p. 15 / p. 38"),
        ("GQA (ratio 2, 15L)", 32, 16, 15, 1.22, "Reduced layers"),
        ("MHA (14L)", 32, 32, 14, 1.20, "Reduced layers"),
        ("GQA (ratio 2, 16L)", 32, 16, 16, 1.27, "Too large, not ablated"),
        ("MHA (16L)", 32, 32, 16, 1.34, "Too large, not ablated"),
    ]
    gqa_table_out = []
    for label, nq, nkv, layers, book_b, note in gqa_rows:
        cp = count_params(layers, 2048, nq, nkv, 8192, 128256, tied=True)
        kv_bytes_bf16 = 2 * ex.kv_cache_params_per_token("gqa", layers, 64, nq, n_kv_heads=nkv)
        diff_m = (cp["total"] / 1e9 - book_b) * 1000.0
        print(f"  {label:18s} L={layers:2d} Q/KV={nq}/{nkv:<2d} "
              f"calc={cp['total']/1e9:.4f}B book={book_b:.2f}B diff={diff_m:+.1f}M "
              f"KV/tok={kv_bytes_bf16/1024:.1f} KiB")
        gqa_table_out.append({
            "label": label, "nq": nq, "nkv": nkv, "layers": layers,
            "calc_b": round(cp["total"] / 1e9, 4),
            "book_b": book_b,
            "kv_kib_per_tok": round(kv_bytes_bf16 / 1024, 2),
            "emb_pct": round(cp["emb_pct"], 1),
            "attn_pct": round(cp["attn_pct"], 1),
            "ffn_pct": round(cp["ffn_pct"], 1),
            "note": note,
        })

    # Verify p. 38 Llama 3.2 1B pie breakdown (16L, 2048, 32/8, 8192, V=128256, tied)
    l1b = count_params(16, 2048, 32, 8, 8192, 128256, tied=True)
    l1b_u16 = count_params(16, 2048, 32, 8, 8192, 128256, tied=False)
    l1b_u12 = count_params(12, 2048, 32, 8, 8192, 128256, tied=False)
    l1b4 = count_params(16, 2048, 32, 4, 8192, 128256, tied=True)
    l1b4_u16 = count_params(16, 2048, 32, 4, 8192, 128256, tied=False)
    l1b4_u12 = count_params(12, 2048, 32, 4, 8192, 128256, tied=False)
    l8 = count_params(32, 4096, 32, 8, 14336, 128256, tied=False)
    l70 = count_params(80, 8192, 64, 8, 28672, 128256, tied=False)
    smol3 = count_params(36, 2048, 16, 4, 11008, 128256, tied=True)
    assert abs(round(l1b["emb_pct"], 1) - 21.3) == 0.0
    assert abs(round(l1b["attn_pct"], 1) - 13.6) == 0.0
    assert abs(round(l1b["ffn_pct"], 1) - 65.2) == 0.0
    emb_save_params = 128256 * 2048
    emb_save_fp32_gib = emb_save_params * 16 / (1024 ** 3)   # FP32 w + g + m + v (4+4+4+4)
    emb_save_mixed_gib = emb_save_params * 18 / (1024 ** 3)  # BF16 w + FP32 g + master + m + v (2+4+4+4+4)
    print(f"  p.38 Llama 3.2 1B (32/8 tied): {l1b['total']/1e9:.4f}B "
          f"(emb={l1b['emb_pct']:.1f}%, attn={l1b['attn_pct']:.1f}%, ffn={l1b['ffn_pct']:.1f}%)")
    print(f"  Tied vs untied (32/8): 16L tied={l1b['total']/1e9:.4f}B, "
          f"12L untied={l1b_u12['total']/1e9:.4f}B, 16L untied={l1b_u16['total']/1e9:.4f}B")
    print(f"  Tied vs untied (32/4): 16L tied={l1b4['total']/1e9:.4f}B, "
          f"12L untied={l1b4_u12['total']/1e9:.4f}B, 16L untied={l1b4_u16['total']/1e9:.4f}B")
    print(f"  Embedding tie savings (128,256 x 2,048): {emb_save_params/1e6:.2f}M params "
          f"({100*emb_save_params/l1b_u16['total']:.1f}% of 1.50B), "
          f"{emb_save_fp32_gib:.2f} GiB FP32 AdamW, {emb_save_mixed_gib:.2f} GiB mixed-prec")
    print(f"  Llama 3.1 8B untied:  {l8['total']/1e9:.4f}B, "
          f"emb={l8['emb_pct']:.1f}%, attn={l8['attn_pct']:.1f}%, ffn={l8['ffn_pct']:.1f}% (book ~13% emb)")
    print(f"  Llama 3.1 70B untied: {l70['total']/1e9:.4f}B, "
          f"emb={l70['emb_pct']:.1f}%, attn={l70['attn_pct']:.1f}%, ffn={l70['ffn_pct']:.1f}% (book ~3% emb)")
    print(f"  SmolLM3-3B scale tied: {smol3['total']/1e9:.4f}B, "
          f"emb={smol3['emb_pct']:.1f}%, attn={smol3['attn_pct']:.1f}%, ffn={smol3['ffn_pct']:.1f}%")
    print()

    # Guard regression checks for ch02_examples ValueError contracts.
    for bad_call in [
        lambda: ex.kv_cache_params_per_token("gqa", 16, 64, 32, n_kv_heads=0),
        lambda: ex.kv_cache_params_per_token("gqa", 16, 64, 32, n_kv_heads=6),
        lambda: ex.kv_cache_params_per_token("gqa", 16, 64, 32, n_kv_heads=64),
        lambda: ex.kv_cache_params_per_token("mha", 0, 64, 32),
        lambda: ex.kv_cache_gib("mha", 0, 8192, 2, 32, 128, 32),
        lambda: ex.kv_cache_gib("mha", 1, 0, 2, 32, 128, 32),
        lambda: ex.kv_cache_gib("mha", 1, 8192, 0, 32, 128, 32),
        lambda: ex.GroupedQueryAttention(128, 8, 3),
        lambda: ex.doc_leakage_experiment([10]),
        lambda: ex.doc_leakage_experiment([4, 0, 3]),
    ]:
        try:
            bad_call()
            raise AssertionError("Expected ValueError was not raised.")
        except ValueError:
            pass
    print("  Input-validation guards: 10/10 invalid calls raised ValueError as expected")
    print()

    # 3. Intra-document masking (p. 31 [5,4,6] + synthetic 4k packing MC)
    print("[3] Intra-document masking (pp. 29-35)")
    dm31 = ex.doc_leakage_experiment([5, 4, 6], d_head=32, seed=7)
    assert dm31["total_causal"] == 120 and dm31["intra_pairs"] == 46 and dm31["cross_pairs"] == 74
    assert dm31["intra_later_diff"] < 1e-12
    # Verify per-doc causal vs intra-doc allowed pairs for [5, 4, 6]:
    # Doc 0 (pos 0..4): 0 cross; Doc 1 (pos 5..8): 5*4=20 cross; Doc 2 (pos 9..14): 9*6=54 cross.
    assert 0 + 20 + 54 == 74
    mc = synthetic_packing_mc(seq_len=4096, n_packs=2000, seed=42)
    print(f"  p.31 [5,4,6]: total causal={int(dm31['total_causal'])}, "
          f"intra={int(dm31['intra_pairs'])}, cross={int(dm31['cross_pairs'])} "
          f"({dm31['cross_frac']*100:.1f}% = 0 + 20 + 54)")
    print(f"  Leakage max |delta out| on Docs 1-2: causal={dm31['causal_later_diff']:.4f}, "
          f"intra={dm31['intra_later_diff']:.2e}")
    print(f"  Synthetic 4k packing MC (n={int(mc['n_packs'])}, {mc['pool_frac_lt_2k_pct']:.1f}% < 2k, "
          f"median={mc['pool_median_len']:.0f}): mean {mc['mean_docs_per_pack']:.2f} docs/pack, "
          f"cross-doc={mc['mean_cross_pct']:.2f}% +/- {mc['se_cross_pct']:.2f}% SE")
    print()

    # 4. RoPE frequencies, wavelengths, docstring slip, sine cross-term, YaRN, ABF
    print("[4] RoPE, ABF, YaRN, and RNoPE (pp. 41-47)")
    omega64 = ex.rope_inv_freqs(64, 10000.0)
    lam64 = 2.0 * math.pi / omega64
    assert omega64[0] == 1.0 and omega64[-1] < omega64[0]
    fox_deg = math.degrees(3.0 * omega64[0])
    print(f"  d_head=64 base=10k: k=0 omega={omega64[0]:.6f} (lambda={lam64[0]:.2f} tok), "
          f"k=31 omega={omega64[-1]:.6e} (lambda={lam64[-1]:.0f} tok)")
    print(f"  'fox' p=3, k=0: theta={3.0*omega64[0]:.2f} rad = {fox_deg:.1f} deg (p.43 says 172 deg)")
    # Verify p. 43 missing sine term quantitatively
    rng = np.random.default_rng(3)
    x_v = rng.normal(size=(64,))
    y_v = rng.normal(size=(64,))
    full_pos, cos_pos = ex.rope_pair_dot_exact(x_v, y_v, 5, 2, 10000.0)
    full_neg, cos_neg = ex.rope_pair_dot_exact(x_v, y_v, 2, 5, 10000.0)
    dir_pos = float(ex.apply_rope(x_v, 5) @ ex.apply_rope(y_v, 2))
    dir_neg = float(ex.apply_rope(x_v, 2) @ ex.apply_rope(y_v, 5))
    dir_shift = float(ex.apply_rope(x_v, 105) @ ex.apply_rope(y_v, 102))
    eps = np.finfo(np.float64).eps
    pnorm = float(np.linalg.norm(x_v) * np.linalg.norm(y_v))
    assert abs(full_pos - dir_pos) < 50 * eps * pnorm
    assert abs(full_neg - dir_neg) < 50 * eps * pnorm
    assert abs(dir_pos - dir_shift) < 5000 * eps * pnorm
    assert abs(cos_pos - cos_neg) < 50 * eps * pnorm  # cosine-only cannot distinguish direction
    assert abs(dir_pos - dir_neg) > 1.0               # exact RoPE distinguishes direction
    print(f"  p.43 dot check: <R(5)x,R(2)y>={dir_pos:.4f}, <R(2)x,R(5)y>={dir_neg:.4f}, "
          f"cos_only={cos_pos:.4f} (symmetric!), shift(+100) err={abs(dir_pos-dir_shift):.2e}")

    # YaRN bands at d_head=128, base=10k, orig=4k, target=32k (scale=8)
    y_d128 = ex.yarn_effective_freqs(128, 10000.0, scale=8.0, orig_ctx=4096)
    w_d128 = ex.rope_inv_freqs(128, 10000.0)
    rot_d128 = 4096.0 / (2.0 * math.pi / w_d128)
    n_extrap = int(np.sum(rot_d128 >= 32.0))
    n_interp = int(np.sum(rot_d128 <= 1.0))
    n_ramp = 64 - n_extrap - n_interp
    print(f"  YaRN (d_h=128, base=10k, 4k->32k): extrap={n_extrap} pairs, "
          f"ramp={n_ramp} pairs, linear_interp={n_interp} pairs")
    print()

    # 5. MLA projection absorption (p. 47)
    print("[5] MLA absorption check (p. 47 transpose convention)")
    mla = ex.mla_absorption_residual(seed=11)
    assert mla["abs_diff"] < 1e-12
    print(f"  NoPE score={mla['nope_score']:.6f}, absorption err={mla['abs_diff']:.2e}, "
          f"RoPE distortion vs unrotated={mla['rope_vs_unrotated']:.4f}")
    print()

    # 6. Five attention-scope masks (S=16, W=8)
    print("[6] Attention-scope masks (S=16, pretrain W=8, pp. 47-49)")
    scopes = make_scope_masks(seq=16, window=8, chunk=4, local_w=3, sinks=2)
    for k, info in scopes.items():
        print(f"  {k:10s}: active={info['active']:3d}/136 ({info['density_pct']:5.1f}%), "
              f"ood_raw={info['ood_raw']:2d}, ood_eff={info['ood_eff']:2d}, "
              f"max_eff_dist={info['max_eff_dist']:2d}")
    print()

    # 7. Stability: Z-loss, logit-shift invariance, toy drift, RMSNorm Jacobian, embedding WD
    print("[7] Stability checks (pp. 49-54)")
    z_vec = torch.tensor([4.0, 2.0, 1.5, -0.5], dtype=torch.float64, requires_grad=True)
    zl, zg = ex.z_loss_and_grad(z_vec, lam=1e-3)
    zl.backward()
    zg_err = float((z_vec.grad - zg).abs().max().item())
    assert zg_err < 1e-12
    # Logit-shift invariance of softmax vs Z-loss sensitivity
    p0 = torch.softmax(z_vec.detach(), dim=-1)
    p_shift = torch.softmax(z_vec.detach() + 25.0, dim=-1)
    l0 = float(ex.z_loss_and_grad(z_vec.detach(), lam=1e-4)[0].item())
    l_shift = float(ex.z_loss_and_grad(z_vec.detach() + 25.0, lam=1e-4)[0].item())
    assert float((p0 - p_shift).abs().max().item()) < 1e-14
    print(f"  Z-loss grad err vs autograd={zg_err:.2e}; +25 shift: "
          f"softmax diff={float((p0-p_shift).abs().max()):.2e}, L_z {l0:.6f} -> {l_shift:.6f}")

    # Toy softmax head |log Z| drift across 80 steps (identical initial shift=6.0)
    drift_0 = ex.z_loss_toy_drift(steps=80, lam=0.0, lr=0.35, init_shift=6.0, seed=19)
    drift_4 = ex.z_loss_toy_drift(steps=80, lam=1e-4, lr=0.35, init_shift=6.0, seed=19)
    drift_3 = ex.z_loss_toy_drift(steps=80, lam=1e-3, lr=0.35, init_shift=6.0, seed=19)
    drift_2 = ex.z_loss_toy_drift(steps=80, lam=1e-2, lr=0.35, init_shift=6.0, seed=19)
    # Also report final cross-entropy to show Z-loss curbs |log Z| with minimal CE shift.
    def final_ce(lam: float) -> float:
        torch.manual_seed(19)
        w = nn.Parameter(torch.randn(32, 64) * 0.4)
        b = nn.Parameter(torch.full((64,), 6.0))
        x = torch.randn(32, 32)
        targets = torch.randint(0, 64, (32,))
        opt = torch.optim.SGD([w, b], lr=0.35, momentum=0.9)
        for _ in range(80):
            opt.zero_grad()
            logits = x @ w + b
            ce = F.cross_entropy(logits, targets)
            loss = ce + lam * (torch.logsumexp(logits, dim=-1) ** 2).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            return float(F.cross_entropy(x @ w + b, targets).item())

    ce_0, ce_4, ce_3, ce_2 = (final_ce(v) for v in (0.0, 1e-4, 1e-3, 1e-2))
    print(f"  Toy head |log Z| (start={drift_0[0]:.2f}, step 80): "
          f"lam=0 -> {drift_0[-1]:.3f}, lam=1e-4 -> {drift_4[-1]:.3f}, "
          f"lam=1e-3 -> {drift_3[-1]:.3f}, lam=1e-2 -> {drift_2[-1]:.3f}")
    print(f"  Toy head final CE (step 80): "
          f"lam=0 -> {ce_0:.4f}, lam=1e-4 -> {ce_4:.4f}, "
          f"lam=1e-3 -> {ce_3:.4f}, lam=1e-2 -> {ce_2:.4f}")

    # RMSNorm Jacobian spectral norm scaling across scales
    xv = torch.tensor([1.0, -2.0, 3.0, 0.5], dtype=torch.float64)
    scales = [0.25, 0.5, 1.0, 2.0, 4.0]
    j_norms = [ex.rmsnorm_jacobian_norm(sc * xv) for sc in scales]
    ratios = [j_norms[i] * scales[i] / j_norms[2] for i in range(len(scales))]
    assert max(abs(r - 1.0) for r in ratios) < 1e-6
    j_tiny_eps12 = ex.rmsnorm_jacobian_norm(1e-6 * xv, eps=1e-12)
    j_tiny_scaled_ratio = (1e-6 * j_tiny_eps12) / ex.rmsnorm_jacobian_norm(xv, eps=1e-12)
    j_tiny_half_eps12 = ex.rmsnorm_jacobian_norm(0.5e-6 * xv, eps=1e-12) / j_tiny_eps12
    print(f"  RMSNorm J spectral norm: J(0.25x)={j_norms[0]:.4f}, J(1x)={j_norms[2]:.4f}, "
          f"J(4x)={j_norms[4]:.4f} (exact 1/scale when eps << mean(x^2), gamma=1)")
    print(f"  RMSNorm tiny-norm caveat (1e-6*x, eps=1e-12): "
          f"s*J(s)/J(1)={j_tiny_scaled_ratio:.4f}, J(0.5s)/J(s)={j_tiny_half_eps12:.4f}")

    # Embedding weight decay micro-experiment
    wd_exp = embedding_wd_experiment(steps=120, seed=23)
    print(f"  Embedding WD (120 steps, AdamW): mean ||e|| {wd_exp['nowd_emb_norm'][0]:.3f} -> "
          f"wd=0.1: {wd_exp['wd_emb_norm'][-1]:.3f}, wd=0.0: {wd_exp['nowd_emb_norm'][-1]:.3f}")
    print(f"  Embedding grad norm (step 120): "
          f"wd=0.1: {wd_exp['wd_grad_norm'][-1]:.3f}, wd=0.0: {wd_exp['nowd_grad_norm'][-1]:.3f}")
    print()

    # 8. Companion Self-Checks (#ex1, #ex2, #ex3)
    print("[8] Companion Self-Checks (#ex1-#ex3)")
    # ex1: 32L, n_q=32, d_head=128, B=2, S=32768, BF16 (2 bytes); budget=8 GiB; S_max at B=1 FP8
    ex1_mha = ex.kv_cache_gib("mha", 2, 32768, 2, 32, 128, 32)
    ex1_gqa4 = ex.kv_cache_gib("gqa", 2, 32768, 2, 32, 128, 32, n_kv_heads=4)
    ex1_mqa = ex.kv_cache_gib("mqa", 2, 32768, 2, 32, 128, 32)
    ex1_mla = ex.kv_cache_gib("mla", 2, 32768, 2, 32, 128, 32)
    ex1_smax_gqa4_fp8 = int((8.0 * (1024 ** 3)) / (1 * 1 * 2 * 4 * 32 * 128))
    assert abs(ex1_mha - 32.0) < 1e-12
    assert abs(ex1_gqa4 - 4.0) < 1e-12
    assert abs(ex1_mqa - 1.0) < 1e-12
    assert abs(ex1_mla - 2.25) < 1e-12
    assert ex1_smax_gqa4_fp8 == 262144
    print(f"  ex1: MHA={ex1_mha:.2f}, GQA-4={ex1_gqa4:.2f}, MLA={ex1_mla:.2f}, MQA={ex1_mqa:.2f} GiB; "
          f"S_max(GQA-4, B=1, FP8, 8 GiB)={ex1_smax_gqa4_fp8}")

    # ex2: [3, 5, 2, 6] (S=16), d_head=64, base=50000; angles + wavelengths + dot with sine term
    dm_ex2 = ex.doc_leakage_experiment([3, 5, 2, 6])
    # Per doc intra: 6 + 15 + 3 + 21 = 45; causal total = 136; cross = 91
    assert dm_ex2["total_causal"] == 136 and dm_ex2["intra_pairs"] == 45 and dm_ex2["cross_pairs"] == 91
    w50 = ex.rope_inv_freqs(64, 50000.0)
    lam50 = 2.0 * math.pi / w50
    # ABF base such that lambda_31 = 1_000_000 tokens
    target_w31 = 2.0 * math.pi / 1_000_000.0
    abf_base = target_w31 ** (-32.0 / 31.0)
    # Check rotation of x=(1,0), y=(0,1) at m-n=1, k=0 (omega=1 rad)
    x2 = np.array([1.0, 0.0], dtype=np.float64)
    y2 = np.array([0.0, 1.0], dtype=np.float64)
    dot_pos = float(ex.apply_rope(x2, 1, 50000.0) @ ex.apply_rope(y2, 0, 50000.0))
    dot_neg = float(ex.apply_rope(x2, 0, 50000.0) @ ex.apply_rope(y2, 1, 50000.0))
    cos_ex2 = float((x2[0]*y2[0] + x2[1]*y2[1]) * math.cos(1.0))
    sin_ex2 = float((x2[0]*y2[1] - x2[1]*y2[0]) * math.sin(1.0))
    assert abs(dot_pos - (cos_ex2 + sin_ex2)) < 1e-14
    assert abs(dot_neg - (-sin_ex2)) < 1e-14
    print(f"  ex2: [3,5,2,6] causal=136, intra=45, cross=91 ({91/136*100:.2f}%); "
          f"k=0 lam={lam50[0]:.2f}, k=16 lam={lam50[16]:.1f}, k=31 lam={lam50[31]:.1f}; "
          f"ABF base(lam31=1M)={abf_base:.0f}; dot(m-n=+1)={dot_pos:.4f}, dot(m-n=-1)={dot_neg:.4f}")

    # ex3: z=(10,8,8,6), lam=1e-4; tied savings for V=151936, d=2560
    z_ex3 = torch.tensor([10.0, 8.0, 8.0, 6.0], dtype=torch.float64, requires_grad=True)
    zl3, zg3 = ex.z_loss_and_grad(z_ex3, lam=1e-4)
    zl3.backward()
    assert float((z_ex3.grad - zg3).abs().max().item()) < 1e-14
    Z3 = float(torch.exp(z_ex3.detach()).sum().item())
    logZ3 = float(torch.logsumexp(z_ex3.detach(), dim=0).item())
    p3 = torch.softmax(z_ex3.detach(), dim=0).tolist()
    tie_p3 = 151936 * 2560
    tie_fp32_gib = tie_p3 * 16 / (1024 ** 3)
    tie_mixed_gib = tie_p3 * 18 / (1024 ** 3)
    print(f"  ex3: Z={Z3:.2f}, logZ={logZ3:.5f}, L_z={float(zl3.item()):.6f}, "
          f"p={[round(v, 5) for v in p3]}, g={[round(float(v), 7) for v in zg3.detach().tolist()]}")
    print(f"  ex3 tie: {tie_p3/1e6:.4f}M params, {tie_fp32_gib:.3f} GiB FP32 AdamW, "
          f"{tie_mixed_gib:.3f} GiB mixed-prec")
    print()

    # Export compact JSON to assets/ch02-data.js
    payload = {
        "meta": {
            "device": "Apple M3 Max arm64 CPU",
            "torch": torch.__version__,
            "numpy": np.__version__,
            "date": "2026-12-21",
        },
        "presets": presets,
        "kv_llama3_8b_s8192_bf16": {
            "mha": round(l8_mha, 4),
            "gqa16": round(l8_mha / 2, 4),
            "gqa8": round(l8_gqa, 4),
            "gqa4": round(l8_gqa4, 4),
            "mla": round(l8_mla, 5),
            "gqa2": round(l8_gqa2, 4),
            "mqa": round(l8_mqa, 4),
            "mha_dec_gb": round(l8_mha_dec_gb, 3),
        },
        "kv_llama3_70b_s8192_bf16": {
            "mha": round(l70_mha, 4),
            "gqa8": round(l70_gqa, 4),
            "mha_dec_gb": round(l70_mha_dec_gb, 3),
        },
        "gqa_table": gqa_table_out,
        "params": {
            "l1b_32_8_tied": {k: round(v, 4) for k, v in l1b.items()},
            "l1b_32_8_u16": {k: round(v, 4) for k, v in l1b_u16.items()},
            "l1b_32_8_u12": {k: round(v, 4) for k, v in l1b_u12.items()},
            "l1b_32_4_tied": {k: round(v, 4) for k, v in l1b4.items()},
            "l1b_32_4_u16": {k: round(v, 4) for k, v in l1b4_u16.items()},
            "l1b_32_4_u12": {k: round(v, 4) for k, v in l1b4_u12.items()},
            "l8_untied": {k: round(v, 4) for k, v in l8.items()},
            "l70_untied": {k: round(v, 4) for k, v in l70.items()},
            "smol3_scale_tied": {k: round(v, 4) for k, v in smol3.items()},
            "tie_savings_1b_m": round(emb_save_params / 1e6, 3),
            "tie_savings_1b_fp32_gib": round(emb_save_fp32_gib, 3),
            "tie_savings_1b_mixed_gib": round(emb_save_mixed_gib, 3),
        },
        "doc_mask": {
            "p31_lengths": [5, 4, 6],
            "p31_total_causal": 120,
            "p31_intra": 46,
            "p31_cross": 74,
            "p31_cross_pct": round(100.0 * 74 / 120, 2),
            "p31_causal_leak": round(dm31["causal_later_diff"], 4),
            "p31_intra_leak": dm31["intra_later_diff"],
            "mc_4k": {k: round(v, 3) for k, v in mc.items()},
        },
        "rope": {
            "d64_b10k_k0_omega": round(float(omega64[0]), 6),
            "d64_b10k_k0_lam": round(float(lam64[0]), 3),
            "d64_b10k_k31_omega": float(f"{omega64[-1]:.6e}"),
            "d64_b10k_k31_lam": round(float(lam64[-1]), 1),
            "dot_pos": round(dir_pos, 4),
            "dot_neg": round(dir_neg, 4),
            "dot_cos_only": round(cos_pos, 4),
            "shift_100_err": float(f"{abs(dir_pos - dir_shift):.2e}"),
            "yarn_d128_4k_32k": {"extrap": n_extrap, "ramp": n_ramp, "interp": n_interp},
        },
        "mla": {k: round(v, 6) if k != "abs_diff" else float(f"{v:.2e}") for k, v in mla.items()},
        "scopes": scopes,
        "stability": {
            "z_grad_err": float(f"{zg_err:.2e}"),
            "z_shift_l0": round(l0, 6),
            "z_shift_l25": round(l_shift, 6),
            "toy_steps": list(range(1, 81)),
            "drift_lam0": [round(v, 4) for v in drift_0],
            "drift_lam1e4": [round(v, 4) for v in drift_4],
            "drift_lam1e3": [round(v, 4) for v in drift_3],
            "drift_lam1e2": [round(v, 4) for v in drift_2],
            "final_ce": {
                "lam0": round(ce_0, 4),
                "lam1e4": round(ce_4, 4),
                "lam1e3": round(ce_3, 4),
                "lam1e2": round(ce_2, 4),
            },
            "rmsnorm_scales": scales,
            "rmsnorm_j": [round(v, 4) for v in j_norms],
            "emb_wd": wd_exp,
        },
    }

    out_js = ROOT / "assets" / "ch02-data.js"
    out_js.write_text(
        "/* Generated by checks/ch02_checks.py on 2026-12-21. Do not edit by hand. */\n"
        "window.CH02 = " + json.dumps(payload, indent=2) + ";\n",
        encoding="utf-8",
    )
    print(f"Wrote {out_js} ({out_js.stat().st_size} bytes)")
    print(f"ALL CHECKS PASSED in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
