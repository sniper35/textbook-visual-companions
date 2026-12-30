"""Independent verification script for ultra-scale-playbook Chapter 1.

Runs locally on Apple M3 Max arm64 CPU with PyTorch and NumPy.
Verifies:
  1. Non-GLU parameter count formula N = h*v + L*(12*h^2 + 13*h) + 2*h against
     explicitly constructed PyTorch nn.Module parameter count (exact integer match).
  2. Static memory table (16N and 20N in decimal GB and binary GiB) for 1B/7B/70B/405B
     and Step-1 vs Step-2 lazy AdamW optimizer allocation in real PyTorch.
  3. Korthikanti et al. (2022) activation memory across Llama-3.2-1B, Llama-3.1-8B,
     Llama-3.1-70B, Llama-3.1-405B, and GPT-3-175B, including crossover sequence
     length s* = 34*h / (5*n_heads) and GPT-3 175B 70.18% selective reduction.
  4. Real PyTorch recomputation (none vs selective vs full) using saved_tensors_hooks
     across multiple sequence lengths (seq = 64, 128, 256, 512) verifying quadratic
     scaling of dropped attention tensors and exact gradient parity.
  5. HFU vs MFU identities: HFU = (1 + r) * MFU and step-time tradeoff model.
  6. Gradient accumulation parity for LayerNorm (exact) vs BatchNorm (breaks equivalence)
     and the Kx unscaled-loss error.
  7. All numerical values used in Companion Self-Checks 1, 2, and 3.
  8. Generates books/ultra-scale-playbook/assets/ch01-data.js.
"""
from __future__ import annotations

import json
import math
import pathlib
import platform
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import ch01_examples as ex  # noqa: E402

GIB = 1024 ** 3
GB = 10 ** 9
EPS_F32 = float(np.finfo(np.float32).eps)


class ExactNonGLUTransformer(nn.Module):
    """Explicit non-GLU Transformer with tied LM head, biases, and no fixed pos emb."""

    def __init__(self, L: int, h: int, v: int):
        super().__init__()
        self.tok_emb = nn.Embedding(v, h)
        self.blocks = nn.ModuleList()
        for _ in range(L):
            blk = nn.ModuleDict({
                "ln1": nn.LayerNorm(h),
                "qkv": nn.Linear(h, 3 * h, bias=True),
                "out": nn.Linear(h, h, bias=True),
                "ln2": nn.LayerNorm(h),
                "fc1": nn.Linear(h, 4 * h, bias=True),
                "fc2": nn.Linear(4 * h, h, bias=True),
            })
            self.blocks.append(blk)
        self.ln_f = nn.LayerNorm(h)


def check_param_count() -> dict:
    """Verify N = h*v + L*(12*h^2 + 13*h) + 2*h against actual PyTorch module."""
    configs = [(2, 64, 512), (4, 128, 1000), (6, 256, 2048)]
    verified = []
    for L, h, v in configs:
        m = ExactNonGLUTransformer(L, h, v)
        actual = sum(p.numel() for p in m.parameters())
        formula = ex.transformer_params_non_glu(L, h, v)
        assert actual == formula, f"Param mismatch: actual={actual}, formula={formula}"
        # Decompose per-layer terms independently: 4h^2+4h (attn) + 8h^2+5h (MLP) + 4h (2 LNs)
        per_layer = (3 * h * h + 3 * h) + (h * h + h) + (4 * h * h + 4 * h) + (4 * h * h + h) + 4 * h
        assert per_layer == 12 * h * h + 13 * h
        verified.append({"L": L, "h": h, "v": v, "N": actual})
    return {"configs": verified}


def check_static_memory_and_step2_oom() -> dict:
    """Verify p-07 table (decimal GB and binary GiB) and PyTorch lazy AdamW state allocation."""
    expected_gb = {
        "1B": (1e9, 16.0, 20.0),
        "7B": (7e9, 112.0, 140.0),
        "70B": (70e9, 1120.0, 1400.0),
        "405B": (405e9, 6480.0, 8100.0),
    }
    table = []
    for label, (n, gb16, gb20) in expected_gb.items():
        b16 = sum(ex.static_memory_bytes(int(n), "bf16_16n").values())
        b20 = sum(ex.static_memory_bytes(int(n), "bf16_20n").values())
        assert abs(b16 / GB - gb16) < 1e-9
        assert abs(b20 / GB - gb20) < 1e-9
        # Check FP32 and BF16-16N have identical static byte total (different internal split)
        bfp32 = sum(ex.static_memory_bytes(int(n), "fp32_16n").values())
        assert bfp32 == b16
        table.append({
            "label": label,
            "N_B": n / 1e9,
            "gb_16n": round(b16 / GB, 2),
            "gib_16n": round(b16 / GIB, 2),
            "gb_20n": round(b20 / GB, 2),
            "gib_20n": round(b20 / GIB, 2),
        })

    # Verify lazy AdamW optimizer state creation in PyTorch (Step 1 before step() -> 0 opt bytes;
    # after step() -> 8 bytes/param for FP32 exp_avg and exp_avg_sq).
    torch.manual_seed(0)
    lin = nn.Linear(256, 256, bias=False)
    n_p = sum(p.numel() for p in lin.parameters())
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3)
    opt_bytes_before = sum(
        t.numel() * t.element_size()
        for st in opt.state.values()
        for t in st.values()
        if isinstance(t, torch.Tensor)
    )
    assert opt_bytes_before == 0

    loss = lin(torch.randn(4, 256)).pow(2).mean()
    loss.backward()
    grad_bytes = sum(p.grad.numel() * p.grad.element_size() for p in lin.parameters())
    assert grad_bytes == 4 * n_p
    opt.step()
    opt_bytes_after = sum(
        t.numel() * t.element_size()
        for st in opt.state.values()
        for t in st.values()
        if isinstance(t, torch.Tensor) and t.ndim > 0
    )
    assert opt_bytes_after == 8 * n_p, f"Expected 8*N={8*n_p}, got {opt_bytes_after}"

    return {
        "table": table,
        "lazy_adamw_n_params": n_p,
        "opt_bytes_before_step1": opt_bytes_before,
        "opt_bytes_after_step1": opt_bytes_after,
    }


def check_activation_memory_and_models() -> dict:
    """Verify Korthikanti activation formula across Llama-3.1 and GPT-3 models."""
    models = {
        "llama1b": {"name": "Llama-3.2-1B", "L": 16, "h": 2048, "a": 32, "N_B": 1.24},
        "llama8b": {"name": "Llama-3.1-8B", "L": 32, "h": 4096, "a": 32, "N_B": 8.03},
        "llama70b": {"name": "Llama-3.1-70B", "L": 80, "h": 8192, "a": 64, "N_B": 70.55},
        "llama405b": {"name": "Llama-3.1-405B", "L": 126, "h": 16384, "a": 128, "N_B": 405.85},
        "gpt3_175b": {"name": "GPT-3-175B", "L": 96, "h": 12288, "a": 96, "N_B": 175.0},
    }
    seqs = [1024, 2048, 4096, 8192, 16384]
    out = {}
    for key, cfg in models.items():
        L, h, a, N_B = cfg["L"], cfg["h"], cfg["a"], cfg["N_B"]
        s_star = 34.0 * h / (5.0 * a)
        # Verify at s = s_star, linear == quadratic exactly
        at_star = ex.activation_memory_bytes(L, h, a, s_star, 1, "none")
        assert abs(at_star["linear"] - at_star["quadratic"]) <= 1e-12 * at_star["linear"]

        static_16_gib = 16 * N_B * 1e9 / GIB
        static_20_gib = 20 * N_B * 1e9 / GIB
        series = []
        for s in seqs:
            r_none = ex.activation_memory_bytes(L, h, a, s, 1, "none")
            r_sel = ex.activation_memory_bytes(L, h, a, s, 1, "selective")
            r_full = ex.activation_memory_bytes(L, h, a, s, 1, "full")
            assert abs(r_none["total"] - (r_none["linear"] + r_none["quadratic"])) < 1e-9
            assert abs(r_sel["total"] - r_none["linear"]) < 1e-9
            series.append({
                "seq": s,
                "lin_gib": round(r_none["linear"] / GIB, 3),
                "quad_gib": round(r_none["quadratic"] / GIB, 3),
                "none_gib": round(r_none["total"] / GIB, 3),
                "sel_gib": round(r_sel["total"] / GIB, 3),
                "full_gib": round(r_full["total"] / GIB, 3),
                "sel_saving_pct": round((1.0 - r_sel["total"] / r_none["total"]) * 100.0, 2),
                "full_saving_pct": round((1.0 - r_full["total"] / r_none["total"]) * 100.0, 2),
            })
        out[key] = {
            **cfg,
            "s_star": round(s_star, 1),
            "static_16_gib": round(static_16_gib, 2),
            "static_20_gib": round(static_20_gib, 2),
            "series": series,
        }

    # Verify GPT-3 175B at seq=2048 matches playbook's ~70% selective reduction (80 / 114 = 70.18%)
    gpt3_2048 = next(r for r in out["gpt3_175b"]["series"] if r["seq"] == 2048)
    assert abs(gpt3_2048["sel_saving_pct"] - (80.0 / 114.0 * 100.0)) < 0.01
    # Verify Llama-3.1-8B at seq=16384: lin = 68 GiB, quad = 1280 GiB, total = 1348 GiB
    l8_16k = next(r for r in out["llama8b"]["series"] if r["seq"] == 16384)
    assert abs(l8_16k["lin_gib"] - 68.0) < 1e-6
    assert abs(l8_16k["quad_gib"] - 1280.0) < 1e-6
    assert abs(l8_16k["none_gib"] - 1348.0) < 1e-6
    # Verify FP32 activation memory constants: float tensors double while 1-byte dropout masks stay 1 byte
    # BF16: 34 = 16*2 + 2 masks -> FP32: 16*4 + 2 = 66; BF16 attn: 5 = 2*2 + 1 mask -> FP32: 2*4 + 1 = 9;
    # Full checkpoint: 2*s*b*h (BF16) -> 4*s*b*h (FP32). Crossover s*_fp32 = 66*h / (9*a).
    for cfg in models.values():
        L, h, a = cfg["L"], cfg["h"], cfg["a"]
        s_star_fp32 = 66.0 * h / (9.0 * a)
        fp32_lin = L * s_star_fp32 * h * 66.0
        fp32_quad = L * s_star_fp32 * 9.0 * a * s_star_fp32
        assert abs(fp32_lin - fp32_quad) <= 1e-12 * fp32_lin
        bf16_at_2k = ex.activation_memory_bytes(L, h, a, 2048, 1, "none")["total"]
        fp32_at_2k = L * 2048 * (h * 66.0 + 9.0 * a * 2048.0)
        assert fp32_at_2k > bf16_at_2k
    return out


def check_pytorch_recomputation_sweep() -> dict:
    """Measure real PyTorch saved activation bytes vs seq length across none/selective/full."""
    torch.manual_seed(7)
    L, h, n_heads, mbs = 4, 128, 8, 2
    blocks = nn.ModuleList([ex.ToyBlock(h, n_heads) for _ in range(L)])
    rows = []
    for seq in [64, 128, 256, 512]:
        x = torch.randn(mbs, seq, h)
        y = torch.randn(mbs, seq, h)
        b_none, c_none, g_none = ex.measure_saved_activations(blocks, x, y, "none")
        b_sel, c_sel, g_sel = ex.measure_saved_activations(blocks, x, y, "selective")
        b_full, c_full, g_full = ex.measure_saved_activations(blocks, x, y, "full")

        # Tight tolerance scaled to FP32 eps and gradient norm
        g_norm = max(g.abs().max().item() for g in g_none.values())
        tol = 500.0 * EPS_F32 * max(1.0, g_norm)
        diff_sel = max((g_none[k] - g_sel[k]).abs().max().item() for k in g_none)
        diff_full = max((g_none[k] - g_full[k]).abs().max().item() for k in g_none)
        assert diff_sel <= tol, f"Selective grad diff {diff_sel} > tol {tol}"
        assert diff_full <= tol, f"Full grad diff {diff_full} > tol {tol}"
        assert b_full < b_sel < b_none

        dropped_bytes = b_none - b_sel
        rows.append({
            "seq": seq,
            "none_mb": round(b_none / 1e6, 3),
            "sel_mb": round(b_sel / 1e6, 3),
            "full_mb": round(b_full / 1e6, 3),
            "dropped_mb": round(dropped_bytes / 1e6, 3),
            "sel_drop_pct": round((1.0 - b_sel / b_none) * 100.0, 2),
            "full_drop_pct": round((1.0 - b_full / b_none) * 100.0, 2),
            "cnt_none": c_none,
            "cnt_sel": c_sel,
            "cnt_full": c_full,
            "diff_sel": diff_sel,
            "diff_full": diff_full,
        })

    # Verify dropped attention bytes scale quadratically: doubling seq 256->512 is exact 4.000x
    r256 = next(r for r in rows if r["seq"] == 256)
    r512 = next(r for r in rows if r["seq"] == 512)
    quad_ratio = r512["dropped_mb"] / r256["dropped_mb"]
    assert abs(quad_ratio - 4.0) <= 0.005, f"Expected 4.000x quadratic drop ratio, got {quad_ratio:.4f}"
    return {"L": L, "h": h, "n_heads": n_heads, "mbs": mbs, "rows": rows, "quad_ratio_512_256": round(quad_ratio, 3)}


def check_hfu_mfu() -> dict:
    """Verify HFU vs MFU relationship: HFU = (1 + r) * MFU under identical wall-clock or memory-bound speedup."""
    # Baseline model FLOPs per token: 6*N (2N fwd + 4N bwd).
    # Full recompute executes 8*N FLOPs (extra 2N fwd -> r = 2/6 = 1/3 = 33.33%).
    # Selective recompute: one more forward of QK^T and A*V (4bs^2h) over 72bsh^2 + 12bs^2h.
    # Step times are invented; only the HFU/MFU identity is checked.
    def r_sel(s: int, h: int) -> float:
        return 4 * s / (72 * h + 12 * s)
    r_counts = {"gpt3_2048": r_sel(2048, 12288), "8b_4096": r_sel(4096, 4096),
                "8b_8192": r_sel(8192, 4096), "8b_16384": r_sel(16384, 4096)}
    paper_gpt3 = (1 + 2048 / (3 * 12288)) / (1 + 2048 / (6 * 12288)) - 1  # eq. 8 over eq. 7
    assert abs(paper_gpt3 - 0.027) < 5e-4 and abs(r_counts["8b_8192"] - 1 / 12) < 1e-12
    peak_tflops = 989.0  # H100 SXM5 BF16 dense Tensor Core peak (from NVIDIA datasheet / playbook)
    N = 8.03e9
    tokens_per_step = 4 * 4096  # mbs=4, seq=4096 -> 16,384 tokens
    model_flops = 6.0 * N * tokens_per_step

    scenarios = [
        # (name, recompute_overhead_r, step_time_ms)
        ("No recompute", 0.0, 1.95e3),
        ("Selective (FlashAttn)", r_counts["8b_4096"], 1.58e3),
        ("Full recompute", 1.0 / 3.0, 2.40e3),
    ]
    out = []
    for name, r, t_ms in scenarios:
        t_s = t_ms / 1e3
        hw_flops = model_flops * (1.0 + r)
        mfu = (model_flops / t_s) / (peak_tflops * 1e12)
        hfu = (hw_flops / t_s) / (peak_tflops * 1e12)
        assert abs(hfu - (1.0 + r) * mfu) < 1e-12
        out.append({
            "name": name,
            "r_pct": round(r * 100.0, 2),
            "step_ms": t_ms,
            "mfu_pct": round(mfu * 100.0, 2),
            "hfu_pct": round(hfu * 100.0, 2),
        })
    # Notice the HFU/MFU paradox: Full recompute has higher HFU than No recompute (44.4% vs 41.0%)
    # while having LOWER MFU (33.3% vs 41.0%)!
    assert out[2]["hfu_pct"] > out[0]["hfu_pct"]
    assert out[2]["mfu_pct"] < out[0]["mfu_pct"]
    # Selective recompute wins on MFU over both because eliminating HBM attention traffic cuts step time.
    assert out[1]["mfu_pct"] > out[0]["mfu_pct"] > out[2]["mfu_pct"]
    return {"peak_tflops": peak_tflops, "N_B": 8.03, "tokens": tokens_per_step, "scenarios": out,
            "selective_r_pct": {k: round(v * 100, 2) for k, v in r_counts.items()}, "paper_gpt3_pct": round(paper_gpt3 * 100, 2)}


def check_grad_acc_and_norm_equivalence() -> dict:
    """Verify exact gradient accumulation equivalence with LayerNorm and divergence with BatchNorm."""
    torch.manual_seed(123)
    xb = torch.randn(16, 32)
    yb = torch.randn(16, 32)

    # 1. LayerNorm MLP: exact equivalence across K=1, 2, 4, 8
    def make_ln_net() -> nn.Module:
        return nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.LayerNorm(64), nn.Linear(64, 32))

    base = make_ln_net()
    m_ref = make_ln_net()
    m_ref.load_state_dict(base.state_dict())
    g_ref, w_ref = ex.run_full_batch_step(m_ref, xb, yb, lr=1e-3)
    g_norm = max(g.abs().max().item() for g in g_ref.values())
    tol = 500.0 * EPS_F32 * max(1.0, g_norm)

    ln_results = []
    for K in [2, 4, 8]:
        m_k = make_ln_net()
        m_k.load_state_dict(base.state_dict())
        g_k, w_k = ex.run_grad_acc_step(m_k, xb, yb, grad_acc=K, lr=1e-3, scale_loss=True)
        gd = max((g_ref[n] - g_k[n]).abs().max().item() for n in g_ref)
        wd = max((w_ref[n] - w_k[n]).abs().max().item() for n in w_ref)
        assert gd <= tol, f"K={K} grad diff {gd} > tol {tol}"
        assert wd <= tol, f"K={K} weight diff {wd} > tol {tol}"

        m_bug = make_ln_net()
        m_bug.load_state_dict(base.state_dict())
        g_bug, _ = ex.run_grad_acc_step(m_bug, xb, yb, grad_acc=K, lr=1e-3, scale_loss=False)
        ratio = g_bug["0.weight"].norm().item() / g_ref["0.weight"].norm().item()
        assert abs(ratio - K) <= 1e-4 * K
        ln_results.append({"K": K, "mbs": 16 // K, "grad_diff": gd, "weight_diff": wd, "bug_ratio": round(ratio, 4)})

    # 2. BatchNorm MLP: micro-batch mean/variance differs from full-batch -> breaks exact equivalence!
    def make_bn_net() -> nn.Module:
        return nn.Sequential(nn.Linear(32, 64), nn.BatchNorm1d(64), nn.GELU(), nn.Linear(64, 32))

    base_bn = make_bn_net()
    m_bn_ref = make_bn_net()
    m_bn_acc = make_bn_net()
    m_bn_ref.load_state_dict(base_bn.state_dict())
    m_bn_acc.load_state_dict(base_bn.state_dict())
    g_bn_ref, _ = ex.run_full_batch_step(m_bn_ref, xb, yb, lr=1e-3)
    g_bn_acc, _ = ex.run_grad_acc_step(m_bn_acc, xb, yb, grad_acc=4, lr=1e-3, scale_loss=True)
    bn_rel_diff = (g_bn_ref["0.weight"] - g_bn_acc["0.weight"]).norm().item() / g_bn_ref["0.weight"].norm().item()
    assert bn_rel_diff > 0.05, f"Expected BatchNorm to break equivalence, got rel_diff={bn_rel_diff}"

    return {"gbs": 16, "ln_results": ln_results, "bn_rel_grad_diff_K4": round(bn_rel_diff, 4)}


def check_unscaled_loss_optimizers(K: int = 512, steps: int = 50) -> dict:
    """Weights after `steps` updates with every gradient scaled by K, against the unscaled run."""
    def run(scale: int, opt_cls, clip: float | None) -> tuple[torch.Tensor, torch.Tensor]:
        torch.manual_seed(0)
        m = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.LayerNorm(64), nn.Linear(64, 32))
        flat = lambda: torch.cat([p.detach().flatten() for p in m.parameters()]).clone()
        w0 = flat()
        opt = opt_cls(m.parameters(), lr=1e-3, weight_decay=0.1)
        for _ in range(steps):
            x, y = torch.randn(16, 32), torch.randn(16, 32)
            opt.zero_grad()
            (nn.functional.mse_loss(m(x), y) * scale).backward()
            if clip is not None:
                nn.utils.clip_grad_norm_(m.parameters(), clip)
            opt.step()
        return w0, flat()

    out = {}
    for name, cls in (("AdamW", torch.optim.AdamW), ("Adam_L2", torch.optim.Adam)):
        w0, ref = run(1, cls, None)
        _, bug = run(K, cls, None)
        out[name] = ((bug - ref).norm() / (ref - w0).norm()).item()
    assert out["AdamW"] < 1e-4 < 0.5 < out["Adam_L2"]
    return out


def check_self_checks() -> dict:
    """Verify every numerical answer in Companion Self-Checks 1, 2, and 3 (fresh numbers, zero spoilers above fold)."""
    # Self-check 1: 5.0B model on an 80 GiB H100, Step 1 vs Step 2 OOM with BF16+AdamW (16N vs 20N)
    # N = 5.0e9 params, activations = 11.0 GiB, CUDA context = 1.5 GiB.
    # Step 1 static (BF16 weights 2N + BF16 grads 2N + FP32 master 4N = 8N) = 37.25 GiB.
    # Step 1 peak = 37.25 + 11.0 + 1.5 = 49.75 GiB (fits 80 GiB).
    # Step 2 static (16N) = 74.51 GiB -> peak = 87.01 GiB > 80 GiB (OOM!).
    # Step 2 static (20N) = 93.13 GiB -> peak = 105.63 GiB (static alone exceeds 80 GiB).
    n1 = 5.0e9
    step1_static_gib = 8 * n1 / GIB
    opt_state_gib = 8 * n1 / GIB
    step2_static_16_gib = 16 * n1 / GIB
    step2_static_20_gib = 20 * n1 / GIB
    act1_gib = 11.0
    cuda_ctx_gib = 1.5
    peak_s1 = step1_static_gib + act1_gib + cuda_ctx_gib
    peak_s2_16 = step2_static_16_gib + act1_gib + cuda_ctx_gib
    peak_s2_20 = step2_static_20_gib + act1_gib + cuda_ctx_gib
    assert peak_s1 < 80.0 < peak_s2_16 < peak_s2_20

    # Self-check 2: Llama-3.1-70B (L=80, h=8192, a=64), seq=4096, mbs=1 (fresh vs Scene 5/6 8B!)
    # L*s*b*h = 80 * 4096 * 1 * 8192 = 2.5 GiB exactly.
    # Linear = 34 * 2.5 = 85.00 GiB; Quadratic = (5 * 64 * 4096 / 8192) * 2.5 = 160 * 2.5 = 400.00 GiB;
    # Total = 485.00 GiB. Selective saves 400 / 485 = 82.47% (leaves 85.00 GiB).
    # Full leaves 2 * 2.5 = 5.00 GiB (saves 480 / 485 = 98.97%).
    # HFU/MFU check: full at 52.0% HFU (r=1/3) -> MFU = 39.00%; selective at 44.0% HFU (r=0.027) -> MFU = 42.84%.
    sc2_none = ex.activation_memory_bytes(80, 8192, 64, 4096, 1, "none")
    sc2_sel = ex.activation_memory_bytes(80, 8192, 64, 4096, 1, "selective")
    sc2_full = ex.activation_memory_bytes(80, 8192, 64, 4096, 1, "full")
    s_star_70b = 34.0 * 8192.0 / (5.0 * 64.0)
    assert abs(s_star_70b - 870.4) < 1e-9
    assert abs(sc2_none["linear"] / GIB - 85.0) < 1e-9
    assert abs(sc2_none["quadratic"] / GIB - 400.0) < 1e-9
    assert abs(sc2_none["total"] / GIB - 485.0) < 1e-9
    assert abs(sc2_full["total"] / GIB - 5.0) < 1e-9
    sc2_sel_pct = (1.0 - sc2_sel["total"] / sc2_none["total"]) * 100.0
    sc2_full_pct = (1.0 - sc2_full["total"] / sc2_none["total"]) * 100.0
    mfu_full = 52.0 / (4.0 / 3.0)
    mfu_sel = 44.0 / 1.027
    assert abs(mfu_full - 39.0) < 1e-9
    assert mfu_sel > mfu_full

    # Self-check 3: Target bst = 4,194,304 tokens (2^22) at seq = 4096 -> GBS = 1024 samples.
    # Single GPU fits mbs = 2 -> grad_acc = 1024 / 2 = 512 micro-batches.
    bst_target = 4 * 1024 * 1024
    seq3 = 4096
    gbs3 = bst_target // seq3
    mbs3 = 2
    grad_acc3 = gbs3 // mbs3
    assert gbs3 == 1024 and grad_acc3 == 512

    return {
        "sc1": {
            "N_B": 5.0,
            "step1_static_gib": round(step1_static_gib, 2),
            "opt_state_gib": round(opt_state_gib, 2),
            "step2_static_16_gib": round(step2_static_16_gib, 2),
            "step2_static_20_gib": round(step2_static_20_gib, 2),
            "peak_s1_gib": round(peak_s1, 2),
            "peak_s2_16_gib": round(peak_s2_16, 2),
            "peak_s2_20_gib": round(peak_s2_20, 2),
        },
        "sc2": {
            "s_star": round(s_star_70b, 1),
            "lin_gib": round(sc2_none["linear"] / GIB, 2),
            "quad_gib": round(sc2_none["quadratic"] / GIB, 2),
            "none_gib": round(sc2_none["total"] / GIB, 2),
            "sel_gib": round(sc2_sel["total"] / GIB, 2),
            "full_gib": round(sc2_full["total"] / GIB, 2),
            "sel_saving_pct": round(sc2_sel_pct, 2),
            "full_saving_pct": round(sc2_full_pct, 2),
            "mfu_full_pct": round(mfu_full, 2),
            "mfu_sel_pct": round(mfu_sel, 2),
        },
        "sc3": {
            "bst_tokens": bst_target,
            "seq": seq3,
            "gbs": gbs3,
            "mbs": mbs3,
            "grad_acc": grad_acc3,
        },
    }


def main() -> None:
    print(f"Environment: {platform.machine()} {platform.platform()} | PyTorch {torch.__version__} | NumPy {np.__version__}")
    print("Device: CPU (Apple M3 Max arm64 local verification; H100 numbers quoted from playbook)\n")

    res_params = check_param_count()
    print("[PASS] 1. Non-GLU parameter formula matches exact PyTorch nn.Module:", res_params["configs"])

    res_static = check_static_memory_and_step2_oom()
    print("[PASS] 2. Static memory table (16N/20N) & lazy AdamW allocation verified:")
    for row in res_static["table"]:
        print(f"   {row['label']:>4s}: 16N={row['gb_16n']:6.1f} GB ({row['gib_16n']:7.2f} GiB) | "
              f"20N={row['gb_20n']:6.1f} GB ({row['gib_20n']:7.2f} GiB)")
    print(f"   Lazy AdamW ({res_static['lazy_adamw_n_params']} params): before step 1 = {res_static['opt_bytes_before_step1']} B, "
          f"after step 1 = {res_static['opt_bytes_after_step1']} B (8*N)")

    res_act = check_activation_memory_and_models()
    print("[PASS] 3. Korthikanti activation formula & crossover s* verified:")
    for k, m in res_act.items():
        r16 = next(x for x in m["series"] if x["seq"] == 16384)
        print(f"   {m['name']:14s}: s*={m['s_star']:6.1f} | static16={m['static_16_gib']:7.2f} GiB | "
              f"seq=16384: none={r16['none_gib']:8.2f} GiB (lin={r16['lin_gib']:6.2f}, quad={r16['quad_gib']:8.2f}), "
              f"sel={r16['sel_gib']:6.2f} GiB (-{r16['sel_saving_pct']:.1f}%), full={r16['full_gib']:5.2f} GiB")

    res_recomp = check_pytorch_recomputation_sweep()
    print("[PASS] 4. Real PyTorch saved_tensors_hooks recomputation sweep verified:")
    for r in res_recomp["rows"]:
        print(f"   seq={r['seq']:3d}: none={r['none_mb']:7.3f} MB ({r['cnt_none']:2d}), "
              f"sel={r['sel_mb']:7.3f} MB (-{r['sel_drop_pct']:5.1f}%, diff={r['diff_sel']:.1e}), "
              f"full={r['full_mb']:6.3f} MB (-{r['full_drop_pct']:5.1f}%, diff={r['diff_full']:.1e})")
    print(f"   Dropped attention bytes 512/256 ratio = {res_recomp['quad_ratio_512_256']}x (theory ~4.0x)")

    res_hfu = check_hfu_mfu()
    print("[PASS] 5. HFU vs MFU identities verified:")
    for sc in res_hfu["scenarios"]:
        print(f"   {sc['name']:22s}: r={sc['r_pct']:5.2f}%, t={sc['step_ms']:6.0f} ms, "
              f"HFU={sc['hfu_pct']:5.2f}%, MFU={sc['mfu_pct']:5.2f}%")

    res_ga = check_grad_acc_and_norm_equivalence()
    print("[PASS] 6. Gradient accumulation parity (LayerNorm vs BatchNorm) verified:")
    for r in res_ga["ln_results"]:
        print(f"   K={r['K']} (mbs={r['mbs']}): grad_diff={r['grad_diff']:.2e}, weight_diff={r['weight_diff']:.2e}, "
              f"unscaled_bug={r['bug_ratio']:.4f}x")
    print(f"   BatchNorm1d K=4 relative grad mismatch = {res_ga['bn_rel_grad_diff_K4']*100:.2f}% (breaks equivalence)")

    print(f"   Selective overhead by operation count (%): {res_hfu['selective_r_pct']}; paper eq. 8/eq. 7 on GPT-3: {res_hfu['paper_gpt3_pct']}%")
    res_bug = check_unscaled_loss_optimizers()
    print(f"   Loss left unscaled (K=512, 50 steps, no clipping): weight change / distance traveled: "
          f"AdamW {res_bug['AdamW']:.1e}, Adam with L2 {res_bug['Adam_L2']:.2f}")

    res_sc = check_self_checks()
    print("[PASS] 7. Companion self-check arithmetic verified:")
    print(f"   SC1 (5.0B): Step1={res_sc['sc1']['peak_s1_gib']} GiB, Step2(16N)={res_sc['sc1']['peak_s2_16_gib']} GiB, "
          f"Step2(20N)={res_sc['sc1']['peak_s2_20_gib']} GiB")
    print(f"   SC2 (70B, seq=4096): s*={res_sc['sc2']['s_star']}, lin={res_sc['sc2']['lin_gib']} GiB, "
          f"quad={res_sc['sc2']['quad_gib']} GiB, sel_save={res_sc['sc2']['sel_saving_pct']}%, "
          f"MFU_full={res_sc['sc2']['mfu_full_pct']}%, MFU_sel={res_sc['sc2']['mfu_sel_pct']}%")
    print(f"   SC3 (4M tokens, seq=4096): GBS={res_sc['sc3']['gbs']}, mbs={res_sc['sc3']['mbs']}, "
          f"grad_acc={res_sc['sc3']['grad_acc']}")

    payload = {
        "staticTable": res_static["table"],
        "models": res_act,
        "pytorchRecompute": res_recomp,
        "hfuMfu": res_hfu,
        "gradAcc": res_ga,
        "selfChecks": res_sc,
    }
    js_path = ROOT / "assets" / "ch01-data.js"
    js_path.write_text(
        "/* Generated by books/ultra-scale-playbook/checks/ch01_checks.py; do not edit by hand. */\n"
        f"window.CH01 = {json.dumps(payload, indent=2)};\n",
        encoding="utf-8",
    )
    print(f"\nWrote {js_path.relative_to(ROOT.parent.parent)}")
    print("ALL CHAPTER 1 CHECKS PASSED.")


if __name__ == "__main__":
    main()
