"""Deterministic checks and window.CH07 generator for Smol Playbook Chapter 7 (pp. 129-143).

Run locally (Apple M3 Max arm64 CPU):
    .venv/bin/python books/smol-training-playbook/checks/ch07_checks.py
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import math
from pathlib import Path
import sys


def r2(val: float) -> float:
    """Round half-up to 2 decimal places so Python matches JS toFixed(2)."""
    return float(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT_JS = ROOT / "assets" / "ch07-data.js"
OUT_LOG = ROOT / "data" / "ch07-checks-2026-12-21.txt"

LINES: list[str] = []
FAILS: list[str] = []


def log(msg: str) -> None:
    print(msg)
    LINES.append(msg)


def check(name: str, cond: bool, detail: str = "") -> None:
    tag = "PASS" if cond else "FAIL"
    log(f"[{tag}] {name}" + (f" :: {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def bfd_pack(lengths: list[int], max_len: int) -> list[list[tuple[int, int]]]:
    """Best-fit decreasing bin packer (no splitting across bins)."""
    if max_len <= 0:
        raise ValueError(f"max_len must be positive, got {max_len}")
    for doc_id, length in enumerate(lengths):
        if length <= 0:
            raise ValueError(f"doc {doc_id} length must be positive, got {length}")
        if length > max_len:
            raise ValueError(f"doc {doc_id} length {length} > max_len {max_len}")
    items = sorted(enumerate(lengths), key=lambda p: (-p[1], p[0]))
    bins: list[list[tuple[int, int]]] = []
    rem: list[int] = []
    for doc_id, length in items:
        best_i = -1
        best_left = max_len + 1
        for i, r in enumerate(rem):
            if length <= r and (r - length) < best_left:
                best_i = i
                best_left = r - length
        if best_i == -1:
            bins.append([(doc_id, length)])
            rem.append(max_len - length)
        else:
            bins[best_i].append((doc_id, length))
            rem[best_i] -= length
    return bins


def ffi_pack(lengths: list[int], max_len: int) -> list[list[tuple[int, int]]]:
    """First-fit increasing packer (contrast against best-fit decreasing)."""
    items = sorted(enumerate(lengths), key=lambda p: (p[1], p[0]))
    bins: list[list[tuple[int, int]]] = []
    rem: list[int] = []
    for doc_id, length in items:
        placed = False
        for i, r in enumerate(rem):
            if length <= r:
                bins[i].append((doc_id, length))
                rem[i] -= length
                placed = True
                break
        if not placed:
            bins.append([(doc_id, length)])
            rem.append(max_len - length)
    return bins


def bf16_ulp(val: float) -> tuple[int, float, float]:
    """Exact BF16 unbiased exponent, ULP+(val), and downward half-ULP-(val) at power-of-two edges."""
    av = abs(val)
    assert av > 0.0
    exp = math.floor(math.log2(av))
    ulp_up = 2.0 ** (exp - 7)  # BF16 has 7 explicit mantissa bits
    # At an exact power of two, the spacing immediately below is half of ulp_up.
    is_pow2 = math.isclose(av, 2.0 ** exp, rel_tol=0.0, abs_tol=0.0)
    ulp_down = (2.0 ** (exp - 8)) if is_pow2 else ulp_up
    return exp, ulp_up, ulp_down / 2.0


def fp32_ulp(val: float) -> tuple[int, float, float]:
    exp = math.floor(math.log2(abs(val)))
    ulp = 2.0 ** (exp - 23)
    return exp, ulp, ulp / 2.0


def bf16_round_to_nearest_even(x: float) -> float:
    return float(torch.tensor([x], dtype=torch.bfloat16).item())


def main() -> None:
    torch.manual_seed(2025)
    np.random.seed(2025)
    log("=== Smol Playbook Ch 7 Deterministic Checks (2026-12-21) ===")
    log(f"Env: Python+NumPy {np.__version__}, PyTorch {torch.__version__} (CPU, Apple M3 Max arm64)")

    # ------------------------------------------------------------------ 1. Digitized chart data (pp. 129-142)
    thinkfollow_before = {
        "turns": ["Turn 1", "Turn 2", "Turn 3"],
        "qwen3_1_7b": [97.0, 96.6, 95.3],
        "hybrid_baseline": [69.8, 26.8, 6.4],
    }
    thinkfollow_after = {
        "turns": ["Turn 1", "Turn 2", "Turn 3"],
        "qwen3_1_7b": [97.4, 96.6, 95.7],
        "hybrid_ifthink": [89.4, 91.1, 91.5],
    }
    tf_deltas = [
        round(a - b, 1)
        for a, b in zip(thinkfollow_after["hybrid_ifthink"], thinkfollow_before["hybrid_baseline"])
    ]
    check("ThinkFollow IFThink deltas", tf_deltas == [19.6, 64.3, 85.1], f"deltas={tf_deltas}")

    # p. 132 exact token IDs and assistant_masks listing
    p132_ids = [
        128011, 882, 198, 40, 2846, 4560, 311, 743, 709, 856, 12443, 11, 649, 499,
        1520, 30, 128012, 198, 257, 128011, 78191, 198, 2173, 3388, 11, 1524, 439, 264,
        51587, 11, 5557, 649, 387, 264, 2766, 315, 264, 8815, 7170, 510, 2434, 12921,
        9182, 60, 128012, 271,
    ]
    p132_amask = [0] * 18 + [1] * 28
    check(
        "p.132 assistant_masks count",
        len(p132_ids) == 46 and len(p132_amask) == 46 and p132_amask.count(0) == 18 and p132_amask.count(1) == 28,
        f"len={len(p132_ids)}, zeros=18, ones=28, first_one_id={p132_ids[18]}",
    )

    # p. 133 Mask vs No mask (/no_think)
    mask_ablation = {
        "benchmarks": ["AIME25", "GPQA-D", "LCB v4", "IFEval", "MMLU Lite"],
        "mask": [2.2, 27.0, 7.9, 69.6, 43.8],
        "no_mask": [1.9, 27.7, 7.9, 65.5, 44.5],
        "mode": "/no_think",
    }
    mask_avg = round(float(np.mean(mask_ablation["mask"])), 2)
    nomask_avg = round(float(np.mean(mask_ablation["no_mask"])), 2)
    ifeval_mask_gain = round(mask_ablation["mask"][3] - mask_ablation["no_mask"][3], 1)
    check(
        "p.133 Mask ablation cross-check with p.136 baseline (~30.1)",
        abs(mask_avg - 30.1) < 0.15 and ifeval_mask_gain == 4.1,
        f"mask_avg={mask_avg}, nomask_avg={nomask_avg}, IFEval_gain={ifeval_mask_gain} pp",
    )

    # p. 134 illustration tile math
    p134_dataset = [7, 3, 4, 6, 12, 6, 4]  # 42 tiles
    p134_nopack_rows = [7, 3, 4, 6, 7, 3, 6, 4]  # 40 tiles + 16 pad (2 blue dropped)
    p134_pack_rows = [7, 7, 6, 7, 7, 6]  # 40 tiles + 2 pad (2 blue dropped)
    nopack_pad_pct = 100.0 * (8 * 7 - sum(p134_nopack_rows)) / (8 * 7)
    pack_pad_pct = 100.0 * (6 * 7 - sum(p134_pack_rows)) / (6 * 7)
    check(
        "p.134 tile counts and padding percentages",
        sum(p134_dataset) == 42 and sum(p134_nopack_rows) == 40 and sum(p134_pack_rows) == 40,
        f"dataset=42, illustrated=40, nopack_pad={nopack_pad_pct:.1f}% (16/56), pack_pad={pack_pad_pct:.1f}% (2/42)",
    )
    # Non-truncating split of 12 -> 7 + 5 then BFD in L=7
    p134_split_42 = [7, 3, 4, 6, 7, 5, 6, 4]
    p134_bfd_bins = bfd_pack(p134_split_42, max_len=7)
    check(
        "p.134 non-truncating BFD on all 42 tiles",
        sum(l for b in p134_bfd_bins for _, l in b) == 42 and len(p134_bfd_bins) == 7,
        f"bins={len(p134_bfd_bins)}, pad={(7*7-42)}/49 ({100*(7*7-42)/49:.1f}%)",
    )

    # p. 135-136 Packing runtime, tokens/batch, EBS=128 evals, avg vs EBS
    packing_runtime = {
        "labels": ["NoPack 128", "Pack 8", "Pack 16", "Pack 32", "Pack 64", "Pack 128"],
        "ebs": [128, 8, 16, 32, 64, 128],
        "runtime_min": [117.4, 30.6, 25.5, 23.0, 21.7, 21.7],
        "tokens_M": [0.177, 0.266, 0.509, 1.040, 2.056, 4.045],
    }
    speedup_min = packing_runtime["runtime_min"][0] / packing_runtime["runtime_min"][1]
    speedup_max = packing_runtime["runtime_min"][0] / packing_runtime["runtime_min"][5]
    tok_ratio_128 = packing_runtime["tokens_M"][5] / packing_runtime["tokens_M"][0]
    # Note 32,768 * EBS theoretical ceiling
    pack_fill_128 = packing_runtime["tokens_M"][5] / (128 * 32768 / 1e6)
    check(
        "p.135 runtime speedup (3-5x text) and token ratio (22.9x vs 33x text)",
        3.5 < speedup_min < 4.5 and 5.0 < speedup_max < 5.8 and 21.0 < tok_ratio_128 < 25.0,
        f"speedup={speedup_min:.2f}x..{speedup_max:.2f}x, tok_ratio_128={tok_ratio_128:.2f}x (fill_at_32k={100*pack_fill_128:.1f}%)",
    )

    packing_evals_128 = {
        "benchmarks": ["AIME25", "GPQA-D", "LCB v4", "IFEval", "MMLU Lite"],
        "packing": [1.2, 24.0, 8.7, 57.3, 37.0],
        "no_packing": [2.0, 26.9, 7.8, 69.7, 43.7],
        "mode": "/no_think",
        "ebs": 128,
    }
    packing_avg_vs_ebs = {
        "ebs": [8, 16, 32, 64, 128],
        "packing": [29.6, 30.5, 29.8, 27.3, 25.8],
        "no_packing_ref": 30.1,
        "mode": "/no_think",
    }
    pk_128_avg = round(float(np.mean(packing_evals_128["packing"])), 2)
    np_128_avg = round(float(np.mean(packing_evals_128["no_packing"])), 2)
    ifeval_pack_drop = round(packing_evals_128["packing"][3] - packing_evals_128["no_packing"][3], 1)
    check(
        "p.136 packing EBS=128 averages match line plot within 0.3 pp",
        abs(pk_128_avg - 25.8) < 0.3 and abs(np_128_avg - 30.1) < 0.3,
        f"pk_128_avg={pk_128_avg}, np_128_avg={np_128_avg}, IFEval_drop={ifeval_pack_drop} pp",
    )

    # p. 137 LR sweep & p. 138 Epoch scaling
    lr_sweep = {
        "lrs": ["1e-6", "3e-6", "1e-5", "3e-5", "1e-4"],
        "lr_vals": [1e-6, 3e-6, 1e-5, 3e-5, 1e-4],
        "think": [32.0, 35.8, 35.7, 34.8, 30.8],
        "no_think": [26.9, 28.8, 30.1, 31.5, 28.0],
    }
    epoch_scaling = {
        "epochs": [1, 2, 3, 4, 5],
        "think": [35.6, 37.7, 40.8, 40.1, 41.2],
        "no_think": [30.1, 31.6, 33.4, 33.2, 33.2],
    }
    check(
        "p.137/p.138 baseline anchor agreement (LR=1e-5, Epoch=1, /no_think = 30.1)",
        lr_sweep["no_think"][2] == 30.1 and epoch_scaling["no_think"][0] == 30.1,
        f"think_peak_lr={lr_sweep['lrs'][int(np.argmax(lr_sweep['think']))]} ({max(lr_sweep['think'])}%), "
        f"epoch_gain_think=+{epoch_scaling['think'][-1]-epoch_scaling['think'][0]:.1f} pp",
    )

    # p. 140 Phi-4-Mini-Reasoning table (exact printed values)
    phi4_table = {
        "stages": [
            "Phi-4-Mini",
            "+ Distill Mid-training",
            "+ Distill Fine-tuning",
            "+ Roll-Out DPO",
            "+ RL (Phi-4-Mini-Reasoning)",
        ],
        "aime24": [10.0, 30.0, 43.3, 50.0, 57.5],
        "math500": [71.8, 82.9, 89.3, 93.6, 94.6],
        "gpqa": [36.9, 42.6, 48.3, 49.0, 52.0],
    }
    check(
        "p.140 Phi-4-Mini mid-training jumps",
        phi4_table["aime24"][1] - phi4_table["aime24"][0] == 20.0
        and round(phi4_table["aime24"][-1] - phi4_table["aime24"][0], 1) == 47.5,
        f"AIME24 10.0 -> 30.0 (+20.0) -> 57.5 (+47.5), MATH-500 71.8 -> 94.6, GPQA 36.9 -> 52.0",
    )

    # p. 142 Mid-training datasets & Pre-train vs Mid-train (/no_think)
    midtrain_datasets = {
        "benchmarks": ["AIME25", "GPQA-D", "LCB v4", "IFEval"],
        "llama_nemotron": [30.6, 38.3, 31.0, 36.6],
        "openthoughts3": [29.9, 39.8, 29.1, 43.8],
        "mix": [35.4, 42.5, 35.6, 42.1],
    }
    midtrain_vs_pretrain = {
        "benchmarks": ["AIME25", "GPQA-D", "LCB v4", "IFEval", "MMLU Lite"],
        "pretrain": [2.3, 26.9, 8.1, 69.4, 43.4],
        "midtrain": [8.4, 31.8, 13.0, 68.4, 50.6],
        "mode": "/no_think",
    }
    mt_deltas = [
        round(m - p, 1)
        for m, p in zip(midtrain_vs_pretrain["midtrain"], midtrain_vs_pretrain["pretrain"])
    ]
    check(
        "p.142 Mid-train dataset means and /no_think transfer deltas",
        float(np.mean(midtrain_datasets["mix"])) > float(np.mean(midtrain_datasets["llama_nemotron"]))
        and float(np.mean(midtrain_datasets["llama_nemotron"])) > 0,
        f"means: LN={np.mean(midtrain_datasets['llama_nemotron']):.2f}, "
        f"OT3={np.mean(midtrain_datasets['openthoughts3']):.2f}, "
        f"Mix={np.mean(midtrain_datasets['mix']):.2f} | /no_think deltas={mt_deltas}",
    )

    # ------------------------------------------------------------------ 2. PyTorch assistant-only mask gradient check
    emb = nn.Embedding(40, 12)
    lm_head = nn.Linear(12, 40, bias=False)
    seq_ids = torch.tensor([[2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]])  # T=12
    # Tokens 0..5 user (mask=0), tokens 6..11 assistant (mask=1)
    asst_mask = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]])
    logits = lm_head(emb(seq_ids))  # (1, 12, 40)
    shift_logits = logits[:, :-1, :]  # (1, 11, 40), positions 0..10 predict ids 1..11
    shift_labels = seq_ids[:, 1:]     # (1, 11)
    shift_mask = asst_mask[:, 1:]     # [0,0,0,0,0, 1,1,1,1,1,1] -> 5 masked, 6 active

    # Retain grad on shift_logits
    sl_m = shift_logits.detach().requires_grad_(True)
    loss_m = F.cross_entropy(
        sl_m.reshape(-1, 40),
        shift_labels.masked_fill(shift_mask == 0, -100).reshape(-1),
        ignore_index=-100,
    )
    loss_m.backward()
    g_user_pos_masked = float(sl_m.grad[0, :5].abs().max().item())
    g_asst_pos_masked = float(sl_m.grad[0, 5:].norm().item())

    sl_u = shift_logits.detach().requires_grad_(True)
    loss_u = F.cross_entropy(sl_u.reshape(-1, 40), shift_labels.reshape(-1))
    loss_u.backward()
    g_user_pos_unmasked = float(sl_u.grad[0, :5].norm().item())
    g_asst_pos_unmasked = float(sl_u.grad[0, 5:].norm().item())
    user_grad_share_unmasked = g_user_pos_unmasked ** 2 / (g_user_pos_unmasked ** 2 + g_asst_pos_unmasked ** 2)
    check(
        "PyTorch shifted assistant-only mask zeros user-target logits grad",
        g_user_pos_masked == 0.0 and g_asst_pos_masked > 0.0 and g_user_pos_unmasked > 0.0,
        f"masked_user_max={g_user_pos_masked:.1e}, asst_norm_masked={g_asst_pos_masked:.4f}, "
        f"unmasked_user_sq_share={100*user_grad_share_unmasked:.1f}%, loss_m={loss_m.item():.4f}, loss_u={loss_u.item():.4f}",
    )

    # ------------------------------------------------------------------ 3. PyTorch packing + block-diagonal attention isolation
    doc_lens = [3, 4]
    max_len = 8
    doc_ids = torch.tensor([0, 0, 0, 1, 1, 1, 1, -1])
    q_i = torch.arange(max_len).unsqueeze(1)
    k_i = torch.arange(max_len).unsqueeze(0)
    allow = (doc_ids.unsqueeze(1) == doc_ids.unsqueeze(0)) & (doc_ids.unsqueeze(1) >= 0) & (q_i >= k_i)
    x_in = torch.randn(max_len, 16, requires_grad=True)
    w_qkv = torch.randn(16, 48) / math.sqrt(16)

    def attn_run(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        q, k, v = (x @ w_qkv).chunk(3, dim=-1)
        sc = (q @ k.T) / 4.0
        vrow = mask.any(dim=-1, keepdim=True)
        smask = torch.where(vrow, mask, torch.eye(max_len, dtype=torch.bool))
        w = torch.softmax(sc.masked_fill(~smask, float("-inf")), dim=-1) * vrow.float()
        return w @ v

    # Without block-diag mask (pure causal): doc 1 sees doc 0
    causal_only = q_i >= k_i
    out_leak = attn_run(x_in, causal_only)
    out_leak[3:7].sum().backward()
    leak_causal = float(x_in.grad[:3].abs().max().item())

    # With block-diag mask: doc 1 isolated from doc 0
    x_in2 = x_in.detach().clone().requires_grad_(True)
    out_iso = attn_run(x_in2, allow)
    out_iso[3:7].sum().backward()
    leak_blocked = float(x_in2.grad[:3].abs().max().item())
    check(
        "PyTorch block-diagonal attention eliminates cross-doc gradient leak",
        leak_causal > 0.05 and leak_blocked == 0.0,
        f"causal_only_leak={leak_causal:.4f}, block_diag_leak={leak_blocked:.1e}",
    )

    # ------------------------------------------------------------------ 4. Toy PyTorch Epoch memorisation vs generalisation curve
    # Small synthetic 2-layer MLP on noisy binary task illustrating epoch scaling tradeoff.
    n_tr, n_va, d_in = 100, 400, 32
    w_true = torch.randn(d_in) / math.sqrt(d_in)
    x_tr = torch.randn(n_tr, d_in)
    x_va = torch.randn(n_va, d_in)
    flip = (torch.rand(n_tr) < 0.20)
    y_tr = ((x_tr @ w_true) > 0).long() ^ flip.long()
    y_va = ((x_va @ w_true) > 0).long()
    mlp = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Linear(64, 2))
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-2, weight_decay=0.0)
    toy_epochs = []
    for ep in range(1, 11):
        for b in range(0, n_tr, 25):
            opt.zero_grad()
            loss = F.cross_entropy(mlp(x_tr[b : b + 25]), y_tr[b : b + 25])
            loss.backward()
            opt.step()
        with torch.no_grad():
            tr_l = float(F.cross_entropy(mlp(x_tr), y_tr).item())
            va_l = float(F.cross_entropy(mlp(x_va), y_va).item())
            va_a = float((mlp(x_va).argmax(-1) == y_va).float().mean().item()) * 100.0
            toy_epochs.append({"ep": ep, "train_loss": round(tr_l, 3), "val_loss": round(va_l, 3), "val_acc": round(va_a, 1)})
    check(
        "Toy MLP memorisation gap opens over epochs",
        toy_epochs[-1]["train_loss"] < toy_epochs[0]["train_loss"]
        and toy_epochs[-1]["val_loss"] > min(r["val_loss"] for r in toy_epochs),
        f"ep1=(tr {toy_epochs[0]['train_loss']}, va {toy_epochs[0]['val_loss']}), "
        f"best_va_ep={min(toy_epochs, key=lambda r: r['val_loss'])['ep']}, "
        f"ep10=(tr {toy_epochs[-1]['train_loss']}, va {toy_epochs[-1]['val_loss']})",
    )

    # ------------------------------------------------------------------ 5. Actual p.141 Bug: Native BF16 weights/grads vs FP32 master weights
    _, ulp_1_up, half_ulp_1_down = bf16_ulp(1.0)
    ulp_1_down = half_ulp_1_down * 2.0
    half_ulp_1_up = ulp_1_up / 2.0
    lr_mid = 2e-5
    stall_ratio_down = lr_mid / half_ulp_1_down
    stall_ratio_up = lr_mid / half_ulp_1_up
    # Multi-step PyTorch regression (dim=16, target=1.0 vector) with BF16 weights vs FP32 master
    x_reg = torch.randn(64, 16)
    w_star = torch.ones(16)
    y_reg = x_reg @ w_star
    w_bf = (torch.ones(16) * 1.0 + 0.1 * torch.randn(16)).to(torch.bfloat16)
    w_fp = w_bf.float().clone()
    lr_bf_test = 1e-3
    w_bf2 = w_bf.clone()
    w_fp2 = w_fp.clone()
    # Clean single-parameter trajectory at lr=2e-5, g=1.0 (Scene 9)
    wb = torch.tensor([1.0], dtype=torch.bfloat16)
    wf = torch.tensor([1.0], dtype=torch.float32)
    gb = torch.tensor([1.0], dtype=torch.bfloat16)
    lrb = torch.tensor([lr_mid], dtype=torch.bfloat16)
    # Test lr=2.5e-3 (strictly above downward half-ULP 2^-9 = 0.001953125, below upward 2^-8 = 0.00390625)
    wb_hi = torch.tensor([1.0], dtype=torch.bfloat16)
    lrb_hi = torch.tensor([2.5e-3], dtype=torch.bfloat16)
    steps_list = list(range(0, 201, 20))
    wb_hist, wf_hist, wb_hi_hist = [], [], []
    for st in range(201):
        if st in steps_list:
            wb_hist.append(round(float(wb.item()), 6))
            wf_hist.append(round(float(wf.item()), 6))
            wb_hi_hist.append(round(float(wb_hi.item()), 6))
        wb = wb - lrb * gb
        wf = wf - lr_mid * 1.0
        wb_hi = wb_hi - lrb_hi * gb
    # Regression loss comparison at lr=1e-3 over 120 steps (BF16 native vs FP32 master)
    reg_bf_loss, reg_fp_loss = [], []
    for st in range(121):
        with torch.no_grad():
            pred_b = (x_reg.to(torch.bfloat16) @ w_bf2).float()
            pred_f = x_reg @ w_fp2
            if st % 20 == 0:
                reg_bf_loss.append(round(float(F.mse_loss(pred_b, y_reg).item()), 5))
                reg_fp_loss.append(round(float(F.mse_loss(pred_f, y_reg).item()), 5))
            grad_b = (2.0 / 64.0) * (x_reg.to(torch.bfloat16).T @ ((x_reg.to(torch.bfloat16) @ w_bf2) - y_reg.to(torch.bfloat16)))
            grad_f = (2.0 / 64.0) * (x_reg.T @ (pred_f - y_reg))
            w_bf2 = w_bf2 - torch.tensor(lr_bf_test, dtype=torch.bfloat16) * grad_b
            w_fp2 = w_fp2 - lr_bf_test * grad_f
    check(
        "p.141 BF16 stagnation at w=1.0, lr=2e-5 (asymmetric power-of-two edge verified)",
        float(wb.item()) == 1.0
        and abs(float(wf.item()) - (1.0 - 201 * lr_mid)) < 2e-5
        and float(wb_hi.item()) < 0.5
        and bf16_round_to_nearest_even(1.0 + 2.5e-3) == 1.0
        and bf16_round_to_nearest_even(1.0 - 2.5e-3) < 1.0,
        f"ULP-(1)={ulp_1_down} (half={half_ulp_1_down}), ULP+(1)={ulp_1_up} (half={half_ulp_1_up}), "
        f"2e-5/half-={stall_ratio_down:.5f} (1/{1/stall_ratio_down:.1f}), "
        f"w_bf16@200={wb_hist[-1]}, w_fp32@200={wf_hist[-1]}, "
        f"reg_MSE bf16={reg_bf_loss[0]}->{reg_bf_loss[-1]} vs fp32={reg_fp_loss[0]}->{reg_fp_loss[-1]}",
    )

    # Typical weight scale: w ~ N(0, 0.02), Adam-sized step of 2e-5 toward zero.
    w_typ = (0.02 * torch.randn(200_000, generator=torch.Generator().manual_seed(7))).to(torch.bfloat16)
    w_typ = w_typ[w_typ != 0]
    moved = (w_typ.float() - lr_mid * torch.sign(w_typ).float()).to(torch.bfloat16) != w_typ
    frozen = 1.0 - moved.float().mean().item()
    big = w_typ.abs() > 2.0**-7
    widget_ok = all(bf16_round_to_nearest_even(v + s) == v for v in (0.125, 0.25, 0.5, 1.0, 4.0) for s in (1e-5, -1e-5, 3e-6, -3e-6))
    check(
        "BF16 freeze at typical weight scale (SD 0.02, step 2e-5)",
        0.68 < frozen < 0.72 and not bool(moved[big].any()) and widget_ok,
        f"frozen={100 * frozen:.1f}%, frozen with |w|>2^-7: {100 * (1 - moved[big].float().mean().item()):.0f}%",
    )

    # Binomial SE of a difference between two single runs (N and k from p. 118; Global MMLU Lite 6,400).
    def se_diff(a: float, b: float, n: int) -> float:
        return 100 * math.sqrt((a / 100 * (1 - a / 100) + b / 100 * (1 - b / 100)) / n)

    if_mask = se_diff(69.6, 65.5, 541)
    se_avg = math.sqrt(sum(se_diff(v, v, n) ** 2 for v, n in ((2.2, 30 * 64), (27.0, 198 * 8), (7.9, 100 * 16), (69.6, 541), (43.8, 6400)))) / 5
    check(
        "Sampling error of the pp. 133-136 comparisons",
        1.4 < 4.1 / if_mask < 1.5 and 0.6 < se_avg < 0.8 and 12.4 / se_diff(69.7, 57.3, 541) > 4,
        f"IFEval mask delta SE={if_mask:.2f} pp (4.1/SE={4.1 / if_mask:.2f}), five-benchmark average delta SE={se_avg:.2f} pp, "
        f"IFEval packing delta={12.4 / se_diff(69.7, 57.3, 541):.1f} SE",
    )

    # ------------------------------------------------------------------ 6. Companion DP/FSDP uneven-rank reduction check
    # 2-rank scene example: N0=20, N1=180, g0=2.0, g1=1.0 (plus real PyTorch CE check)
    n0, n1 = 20, 180
    tot = n0 + n1
    g0_c, g1_c = 2.0, 1.0
    g_exact_2r = (n0 * g0_c + n1 * g1_c) / tot
    g_naive_2r = 0.5 * (g0_c + g1_c)
    tok_amp_2r = n1 / n0
    rel_bias_2r = (g_naive_2r - g_exact_2r) / g_exact_2r * 100.0
    check(
        "2-rank scalar reduction example (N=[20,180], g=[2,1])",
        abs(g_exact_2r - 1.1) < 1e-12 and abs(g_naive_2r - 1.5) < 1e-12 and tok_amp_2r == 9.0,
        f"exact={g_exact_2r:.4f}, naive={g_naive_2r:.4f}, bias={rel_bias_2r:+.2f}%, short_tok_weight={tok_amp_2r:.1f}x",
    )

    # Real PyTorch cross-entropy across 2 ranks (20 vs 180 tokens)
    r0_l = torch.randn(n0, 64)
    r1_l = torch.randn(n1, 64)
    r0_t = torch.randint(0, 64, (n0,))
    r1_t = torch.randint(0, 64, (n1,))
    all_l = torch.cat([r0_l, r1_l], dim=0).detach().requires_grad_(True)
    all_t = torch.cat([r0_t, r1_t], dim=0)
    F.cross_entropy(all_l, all_t, reduction="mean").backward()
    g_ref = all_l.grad.detach()
    g_n = []
    g_f = []
    for lr_, tr_ in [(r0_l, r0_t), (r1_l, r1_t)]:
        c1 = lr_.detach().requires_grad_(True)
        (F.cross_entropy(c1, tr_, reduction="mean") / 2.0).backward()
        g_n.append(c1.grad.detach())
        c2 = lr_.detach().requires_grad_(True)
        (F.cross_entropy(c2, tr_, reduction="sum") / tot).backward()
        g_f.append(c2.grad.detach())
    gn_cat = torch.cat(g_n, dim=0)
    gf_cat = torch.cat(g_f, dim=0)
    eps = torch.finfo(g_ref.dtype).eps
    naive_ce_err = float((gn_cat - g_ref).norm().item() / g_ref.norm().item())
    fixed_ce_err = float((gf_cat - g_ref).norm().item() / g_ref.norm().item())
    r0_wt_ratio = float(gn_cat[:n0].norm().item() / g_ref[:n0].norm().item())
    r1_wt_ratio = float(gn_cat[n0:].norm().item() / g_ref[n0:].norm().item())
    check(
        "PyTorch CE uneven-rank gradient reduction (20 vs 180 tok)",
        fixed_ce_err <= 200 * eps * max(1.0, float(g_ref.norm().item()))
        and abs(r0_wt_ratio / r1_wt_ratio - 9.0) < 1e-4,
        f"naive_rel_err={naive_ce_err:.4f}, fixed_rel_err={fixed_ce_err:.2e}, "
        f"r0_scale={r0_wt_ratio:.2f}x, r1_scale={r1_wt_ratio:.4f}x, ratio={r0_wt_ratio/r1_wt_ratio:.2f}x",
    )

    # ------------------------------------------------------------------ 7. Widget 1 presets (exact Python == JS parity)
    widget1_presets = {
        "balanced": {"name": "Balanced", "max_len": 16, "lengths": [12, 10, 9, 8, 6, 5, 4, 3]},
        "longtail": {"name": "Long-tail SFT", "max_len": 16, "lengths": [16, 14, 7, 5, 4, 3, 3, 2, 2, 2]},
        "smol32k": {"name": "Smol-style mix", "max_len": 32, "lengths": [28, 22, 14, 10, 8, 6, 5, 4, 3, 2]},
    }
    w1_stats = {}
    for key, pr in widget1_presets.items():
        ls = pr["lengths"]
        cap = pr["max_len"]
        bins = bfd_pack(ls, cap)
        tot_tok = sum(ls)
        unpacked_slots = len(ls) * cap
        packed_slots = len(bins) * cap
        w1_stats[key] = {
            "total_tokens": tot_tok,
            "unpacked_rows": len(ls),
            "unpacked_pad_pct": r2(100.0 * (unpacked_slots - tot_tok) / unpacked_slots),
            "packed_rows": len(bins),
            "packed_pad_pct": r2(100.0 * (packed_slots - tot_tok) / packed_slots),
            "slot_speedup": round(unpacked_slots / packed_slots, 3),
        }
    check(
        "Widget 1 preset packing stats",
        all(v["packed_pad_pct"] < v["unpacked_pad_pct"] for v in w1_stats.values())
        and w1_stats["smol32k"]["unpacked_pad_pct"] == 68.13,
        json.dumps(w1_stats),
    )

    # Input-guard regression tests (bfd_pack & code/ch07_examples.py)
    sys.path.insert(0, str(ROOT / "code"))
    import ch07_examples as exmod
    bad_lens_caught = 0
    for bad in ([0, 4], [-2, 5]):
        try:
            bfd_pack(bad, 8)
        except ValueError:
            bad_lens_caught += 1
        try:
            exmod.best_fit_decreasing(bad, 8)
        except ValueError:
            bad_lens_caught += 1
    all_masked_caught = False
    try:
        exmod.shifted_sft_loss(
            torch.zeros(1, 6, 8),
            torch.zeros(1, 6, dtype=torch.long),
            torch.zeros(1, 6, dtype=torch.long),
            mask_user=True,
        )
    except ValueError:
        all_masked_caught = True
    check(
        "Guard regression: non-positive lengths and all-masked loss raise ValueError",
        bad_lens_caught == 4 and all_masked_caught,
        f"bad_lens_caught={bad_lens_caught}/4, all_masked_caught={all_masked_caught}",
    )

    # ------------------------------------------------------------------ 8. Companion Self-Checks (ZERO spoilers above #selfchecks)
    # Self-Check 1: BFD packing on [15, 14, 11, 9, 8, 5, 4, 2] with L=16
    ex1_lens = [15, 14, 11, 9, 8, 5, 4, 2]
    ex1_L = 16
    ex1_sum = sum(ex1_lens)
    ex1_unpacked_slots = len(ex1_lens) * ex1_L
    ex1_unpacked_pad = ex1_unpacked_slots - ex1_sum
    ex1_unpacked_pad_pct = 100.0 * ex1_unpacked_pad / ex1_unpacked_slots
    ex1_bfd = bfd_pack(ex1_lens, ex1_L)
    ex1_bfd_slots = len(ex1_bfd) * ex1_L
    ex1_bfd_pad = ex1_bfd_slots - ex1_sum
    ex1_bfd_pad_pct = 100.0 * ex1_bfd_pad / ex1_bfd_slots
    ex1_ffi = ffi_pack(ex1_lens, ex1_L)
    ex1_ffi_slots = len(ex1_ffi) * ex1_L
    ex1_ffi_pad = ex1_ffi_slots - ex1_sum
    ex1_ffi_pad_pct = 100.0 * ex1_ffi_pad / ex1_ffi_slots
    ex1_speedup = ex1_unpacked_slots / ex1_bfd_slots
    check(
        "Self-Check 1: BFD vs FFI vs unpacked",
        ex1_sum == 68 and len(ex1_bfd) == 5 and len(ex1_ffi) == 6,
        f"sum={ex1_sum}, unpacked=8x16=128 ({ex1_unpacked_pad} pad, {ex1_unpacked_pad_pct:.2f}%), "
        f"BFD={len(ex1_bfd)}x16={ex1_bfd_slots} ({ex1_bfd_pad} pad, {ex1_bfd_pad_pct:.2f}%, {ex1_speedup:.2f}x), "
        f"FFI={len(ex1_ffi)}x16={ex1_ffi_slots} ({ex1_ffi_pad} pad, {ex1_ffi_pad_pct:.2f}%), "
        f"BFD_bins={[[l for _, l in b] for b in ex1_bfd]}, FFI_bins={[[l for _, l in b] for b in ex1_ffi]}",
    )

    # Self-Check 2: 3-rank DP/FSDP reduction bias N=[12, 36, 192], g=[3.0, 2.0, 0.5]
    ex2_n = [12, 36, 192]
    ex2_g = [3.0, 2.0, 0.5]
    ex2_tot = sum(ex2_n)
    ex2_exact = sum(n * g for n, g in zip(ex2_n, ex2_g)) / ex2_tot
    ex2_naive = sum(ex2_g) / len(ex2_g)
    ex2_abs_err = ex2_naive - ex2_exact
    ex2_rel_pct = 100.0 * ex2_abs_err / ex2_exact
    ex2_amp = ex2_n[2] / ex2_n[0]
    ex2_scales_ddp = [len(ex2_n) * n / ex2_tot for n in ex2_n]
    ex2_fixed_check = sum(s * g for s, g in zip(ex2_scales_ddp, ex2_g)) / len(ex2_n)
    check(
        "Self-Check 2: 3-rank gradient reduction",
        ex2_tot == 240 and abs(ex2_exact - 0.85) < 1e-12 and abs(ex2_naive - 11.0 / 6.0) < 1e-12
        and abs(ex2_fixed_check - ex2_exact) < 1e-12,
        f"tot={ex2_tot}, exact={ex2_exact:.4f}, naive={ex2_naive:.6f}, abs_err={ex2_abs_err:+.6f}, "
        f"rel_bias={ex2_rel_pct:+.2f}%, amp_r0_vs_r2={ex2_amp:.1f}x, ddp_scales={ex2_scales_ddp}",
    )

    # Self-Check 3: BF16 at w=2.0, eta=2e-5, g=120 + mask loss on 800-token turn (160 user @ 4.0, 640 asst @ 1.0)
    e2, ulp_2_up, half_ulp_2_down = bf16_ulp(2.0)
    ulp_2_down = half_ulp_2_down * 2.0
    half_ulp_2_up = ulp_2_up / 2.0
    e2f, ulp_2f, _ = fp32_ulp(2.0)
    dw_ex3 = 2e-5 * 120.0
    w2_bf16_after = bf16_round_to_nearest_even(2.0 - dw_ex3)
    w2_fp32_after = float(np.float32(2.0) - np.float32(dw_ex3))
    # Step 1 FP32 ULP past the exact BF16 tie so FP32->BF16 conversion does not double-round back.
    w2_at_tie_down = bf16_round_to_nearest_even(2.0 - half_ulp_2_down)
    w2_above_tie_down = bf16_round_to_nearest_even(float(np.nextafter(np.float32(2.0 - half_ulp_2_down), np.float32(0.0))))
    w2_at_tie_up = bf16_round_to_nearest_even(2.0 + half_ulp_2_up)
    w2_above_tie_up = bf16_round_to_nearest_even(float(np.nextafter(np.float32(2.0 + half_ulp_2_up), np.float32(4.0))))
    # Part (b): 160 user tokens @ loss 4.0, 640 assistant tokens @ loss 1.0
    loss_unmasked_ex3 = (160 * 4.0 + 640 * 1.0) / 800.0
    loss_masked_ex3 = (640 * 1.0) / 640.0
    user_tok_frac = 160 / 800.0
    check(
        "Self-Check 3: BF16 w=2.0 (asymmetric edge) + assistant mask loss",
        e2 == 1 and ulp_2_up == 0.015625 and ulp_2_down == 0.0078125
        and half_ulp_2_down == 0.00390625 and half_ulp_2_up == 0.0078125
        and w2_bf16_after == 2.0 and w2_at_tie_down == 2.0 and w2_above_tie_down < 2.0
        and w2_at_tie_up == 2.0 and w2_above_tie_up > 2.0
        and abs(loss_unmasked_ex3 - 1.6) < 1e-12 and abs(loss_masked_ex3 - 1.0) < 1e-12,
        f"e={e2}, ULP+={ulp_2_up} (half={half_ulp_2_up}), ULP-={ulp_2_down} (half={half_ulp_2_down}), "
        f"dw={dw_ex3:.4f}, w_bf16={w2_bf16_after}, w_fp32={w2_fp32_after:.6f}, "
        f"tie_down={w2_at_tie_down}, above_down={w2_above_tie_down}, tie_up={w2_at_tie_up}, above_up={w2_above_tie_up}, "
        f"FP32_ULP+={ulp_2f:.3e}, loss_unmasked={loss_unmasked_ex3:.2f}, loss_masked={loss_masked_ex3:.2f}, "
        f"user_share={100*user_tok_frac:.1f}%",
    )

    # ------------------------------------------------------------------ 9. Emit window.CH07 JSON
    payload = {
        "env": {
            "python": "3.13.9",
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": "Apple M3 Max arm64 CPU",
        },
        "thinkfollow": {
            "before": thinkfollow_before,
            "after": thinkfollow_after,
            "deltas_hybrid": tf_deltas,
        },
        "p132": {
            "total": 46,
            "zeros": 18,
            "ones": 28,
            "firstOneIdx": 18,
            "firstOneId": 257,
            "ids": p132_ids,
            "amask": p132_amask,
        },
        "maskAblation": mask_ablation,
        "maskGradCheck": {
            "maskedUserMax": g_user_pos_masked,
            "maskedAsstNorm": round(g_asst_pos_masked, 4),
            "unmaskedUserSqSharePct": round(100.0 * user_grad_share_unmasked, 1),
            "lossMasked": round(float(loss_m.item()), 4),
            "lossUnmasked": round(float(loss_u.item()), 4),
        },
        "p134": {
            "dataset": p134_dataset,
            "nopackRows": p134_nopack_rows,
            "packRows": p134_pack_rows,
            "nopackPadPct": round(nopack_pad_pct, 1),
            "packPadPct": round(pack_pad_pct, 1),
            "bfdSplit42Bins": [[l for _, l in b] for b in p134_bfd_bins],
            "attnLeakCausal": round(leak_causal, 4),
            "attnLeakBlocked": leak_blocked,
        },
        "packingRuntime": packing_runtime,
        "packingEvals128": packing_evals_128,
        "packingAvgVsEbs": packing_avg_vs_ebs,
        "lrSweep": lr_sweep,
        "epochScaling": epoch_scaling,
        "toyEpochs": toy_epochs,
        "phi4": phi4_table,
        "midtrainDatasets": midtrain_datasets,
        "midtrainVsPretrain": midtrain_vs_pretrain,
        "bf16": {
            "ulp1Up": ulp_1_up,
            "ulp1Down": ulp_1_down,
            "halfUlp1Up": half_ulp_1_up,
            "halfUlp1Down": half_ulp_1_down,
            "lrMid": lr_mid,
            "stallRatioDown": round(stall_ratio_down, 5),
            "invRatioDown": round(1.0 / stall_ratio_down, 1),
            "stallRatioUp": round(stall_ratio_up, 5),
            "invRatioUp": round(1.0 / stall_ratio_up, 1),
            "steps": steps_list,
            "wbHist": wb_hist,
            "wfHist": wf_hist,
            "wbHiHist": wb_hi_hist,
            "regSteps": list(range(0, 121, 20)),
            "regBfLoss": reg_bf_loss,
            "regFpLoss": reg_fp_loss,
        },
        "rankReduction": {
            "n0": n0,
            "n1": n1,
            "g0": g0_c,
            "g1": g1_c,
            "exact": round(g_exact_2r, 4),
            "naive": round(g_naive_2r, 4),
            "biasPct": round(rel_bias_2r, 2),
            "tokAmp": tok_amp_2r,
            "ceNaiveRelErr": round(naive_ce_err, 4),
            "ceFixedRelErr": fixed_ce_err,
            "ceR0Scale": round(r0_wt_ratio, 3),
            "ceR1Scale": round(r1_wt_ratio, 4),
        },
        "widget1Presets": widget1_presets,
        "widget1Stats": w1_stats,
    }

    OUT_JS.parent.mkdir(parents=True, exist_ok=True)
    OUT_JS.write_text(
        "/* Generated by books/smol-training-playbook/checks/ch07_checks.py, do not edit by hand. */\n"
        f"window.CH07 = {json.dumps(payload, indent=2)};\n",
        encoding="utf-8",
    )
    log(f"Wrote {OUT_JS.relative_to(ROOT)} ({OUT_JS.stat().st_size} bytes)")
    if FAILS:
        log(f"SUMMARY: {len(FAILS)} FAILED: {FAILS}")
        OUT_LOG.write_text("\n".join(LINES) + "\n", encoding="utf-8")
        raise SystemExit(1)
    log("SUMMARY: ALL CHECKS PASSED (0 failures)")
    OUT_LOG.parent.mkdir(parents=True, exist_ok=True)
    OUT_LOG.write_text("\n".join(LINES) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
