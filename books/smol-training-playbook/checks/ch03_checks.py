"""Comprehensive verification and data generation for Smol Training Playbook Chapter 3.

Verifies:
1. MoE Efficiency Leverage power-law fit (illustrative Chinchilla-shaped curves matching p. 56).
2. All 15 MoE sparsity rows (p. 59) and all 14 granularity rows (p. 60), flagging rounding and
   the inverted gpt-oss-20b / gpt-oss-120b G values (confirmed against cached gpt-oss-20b config).
3. Load-balancing loss normalization (Switch N_r factor vs p. 61 formula) plus deterministic
   8-expert top-2 router simulation comparing none, auxiliary balance loss, and DeepSeek-V3
   loss-free bias update, plus narrow micro-batch vs global batch variance (p. 62).
4. Linear attention associativity (Q K^T) V == Q (K^T V), causal gated recurrence, p. 63 transpose
   flip, p. 64 Q(K V^T) shape mismatch, NormAttention stability, exact FLOP crossover at n = d,
   and real Apple M3 Max CPU timing sweep (median + IQR over 11 repeats).
5. Published Hybrid-lightning benchmark scores across 410M, 1B, 3B, 7B (pp. 65-67).
6. Tokenizer metrics: p. 77 28-row FineWeb2 Wikipedia dataframe, real offline cached tokenizer
   benchmark (GPT-2 50k, Llama-3.2 128k, Qwen3 152k, gpt-oss-20b 200k, XLM-R 250k) on real
   WikiText-2 validation English text and a fixed parallel 7-language + Python + math probe
   (contrasting isolated-word vs running-text fertility), embedding overhead at 3B, and toy BPE.
7. Exact SmolLM3-3B layout accounting (Qwen2.5-3B geometry, pp. 78-79) and all 3 Companion
   Self-Checks (EX1, EX2, EX3).

Writes books/smol-training-playbook/assets/ch03-data.js as window.CH03.
Runs inside .venv/bin/python on Apple M3 Max arm64 CPU with HF_HUB_OFFLINE=1 (no network).
"""

from __future__ import annotations

import glob
import json
import math
import platform
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import scipy
import scipy.optimize
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
OUT_JS = ROOT / "assets" / "ch03-data.js"
sys.path.insert(0, str(CODE_DIR))
import ch03_examples as ex3  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from saved_run import keep_saved  # noqa: E402

PASSED = 0
FAILED = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if ok:
        PASSED += 1
        print(f"[PASS] {name} :: {detail}")
    else:
        FAILED += 1
        print(f"[FAIL] {name} :: {detail}")


def find_hf_file(repo_dir: str, rel_pattern: str) -> str | None:
    pat = str(Path.home() / ".cache" / "huggingface" / "hub" / repo_dir / "snapshots" / "*" / rel_pattern)
    hits = sorted(glob.glob(pat))
    return hits[0] if hits else None


def clean_wikitext_line(line: str) -> str:
    s = line.strip()
    s = s.replace(" @-@ ", "-").replace(" @.@ ", ".").replace(" @,@ ", ",")
    s = re.sub(r"\s+([,.;:!?%)\]])", r"\1", s)
    s = re.sub(r"([(\[$])\s+", r"\1", s)
    s = re.sub(r"\s+'(s|t|re|ve|ll|d|m)\b", r"'\1", s)
    return s


def main() -> None:
    global PASSED, FAILED
    torch.manual_seed(20251030)
    rng = np.random.default_rng(20251030)
    today = "2026-12-21"

    print(f"Smol Training Playbook Ch 3 checks ({today})")
    print(f"Platform: {platform.system()} {platform.machine()}, Python {sys.version.split()[0]}")
    print(f"NumPy {np.__version__}, SciPy {scipy.__version__}, PyTorch {torch.__version__} (CPU-only inside sandbox)")
    print("-" * 72)

    data: dict = {
        "meta": {
            "date": today,
            "platform": f"{platform.system()} {platform.machine()}",
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
        }
    }

    # ------------------------------------------------------------------ 1. MoE Efficiency Leverage (p. 56)
    print("\n== 1. MoE Efficiency Leverage power-law fit (p. 56, illustrative) ==")
    # Illustrative Chinchilla-shaped curves (FLOPs C in units of 1e20)
    l_inf = 0.85
    a_dense, a_moe, alpha_el = 2.65, 2.04, 0.115
    c_grid = np.geomspace(0.1, 1e5, 16)  # 1e19 to 1e25 FLOPs

    def pl(c: np.ndarray, l0: float, a: float, al: float) -> np.ndarray:
        return l0 + a * np.power(c, -al)

    ld_true = pl(c_grid, l_inf, a_dense, alpha_el)
    lm_true = pl(c_grid, l_inf, a_moe, alpha_el)
    # Fit on lightly perturbed synthetic samples to confirm parameter recovery
    ld_obs = ld_true + rng.normal(0.0, 0.004, size=c_grid.size)
    lm_obs = lm_true + rng.normal(0.0, 0.004, size=c_grid.size)
    popt_d, _ = scipy.optimize.curve_fit(pl, c_grid, ld_obs, p0=[0.9, 2.5, 0.11], maxfev=10000)
    popt_m, _ = scipy.optimize.curve_fit(pl, c_grid, lm_obs, p0=[0.9, 2.0, 0.11], maxfev=10000)
    el_exact = (a_dense / a_moe) ** (1.0 / alpha_el)

    def invert_pl(target_l: float, l0: float, a: float, al: float) -> float:
        return float(((a / (target_l - l0)) ** (1.0 / al)))

    el_at_16 = invert_pl(1.60, l_inf, a_dense, alpha_el) / invert_pl(1.60, l_inf, a_moe, alpha_el)
    el_at_14 = invert_pl(1.40, l_inf, a_dense, alpha_el) / invert_pl(1.40, l_inf, a_moe, alpha_el)
    check(
        "EL power-law invariance across iso-loss levels",
        abs(el_at_16 - el_exact) / el_exact < 1e-12 and abs(el_at_14 - el_exact) / el_exact < 1e-12,
        f"EL(1.60)={el_at_16:.4f}, EL(1.40)={el_at_14:.4f}, analytic={el_exact:.4f}",
    )
    # Also report fitted curves with differing exponents check
    c_d_16 = invert_pl(1.60, l_inf, a_dense, alpha_el) * 1e20
    c_m_16 = invert_pl(1.60, l_inf, a_moe, alpha_el) * 1e20
    print(f"  At L=1.60 (illustrative): C_Dense={c_d_16:.3e}, C_MoE={c_m_16:.3e}, EL={el_exact:.3f}x")
    # Vertical gap at the compute where the MoE curve reaches L*: it shrinks as L* falls while EL stays fixed.
    vgap = {t: (a_dense / a_moe - 1.0) * (t - l_inf) for t in (1.40, 1.60, 1.95)}
    check("Vertical gap grows with L*, EL does not", vgap[1.40] < vgap[1.60] < vgap[1.95],
          ", ".join(f"gap(L*={t:.2f})={g:.3f}" for t, g in vgap.items()))
    # Curves drawn on p. 56, read from the 994 px wide page image: ticks at 1e19 (x=137.7 px),
    # 90.9 px per decade; loss 2.4 at y=549.5 px, 1.0 at y=783.9 px. Points are curve midlines.
    px_d = [(235, 547), (275, 573.5), (315, 599), (355, 622.5), (395, 644.5), (435, 665.5), (515, 702), (555, 718.5), (595, 732.5), (635, 745.5), (675, 756.5)]
    px_m = [(197, 551), (240, 582), (283, 610.5), (326, 637.5), (369, 662), (455, 705.5), (498, 724.5), (541, 741.5), (584, 756), (627, 768.5), (670, 779.5)]

    def read_px(pts: list, target: float) -> float:
        lg = [19 + (x - 137.7) / 90.9 for x, _ in pts]
        ls = [2.4 - (y - 549.5) * 1.4 / (783.9 - 549.5) for _, y in pts]
        return float(10 ** np.interp(-target, [-v for v in ls], lg))

    el_p56 = {t: read_px(px_d, t) / read_px(px_m, t) for t in (2.38, 1.60, 1.17)}
    check("p. 56 drawn curves: EL is not constant", el_p56[2.38] < 3.5 < el_p56[1.60] < 6.0 < el_p56[1.17],
          f"C_MoE(1.6)={read_px(px_m, 1.6):.2e}, C_Dense(1.6)={read_px(px_d, 1.6):.2e}, "
          + ", ".join(f"EL({t})={v:.1f}" for t, v in el_p56.items()))
    print(f"  Recovered dense fit: L0={popt_d[0]:.3f}, A={popt_d[1]:.3f}, alpha={popt_d[2]:.4f}")
    print(f"  Recovered MoE fit:   L0={popt_m[0]:.3f}, A={popt_m[1]:.3f}, alpha={popt_m[2]:.4f}")
    data["el_demo"] = {
        "l_inf": l_inf,
        "a_dense": a_dense,
        "a_moe": a_moe,
        "alpha": alpha_el,
        "el_exact": round(el_exact, 4),
        "c_dense_16": c_d_16,
        "c_moe_16": c_m_16,
        "dense_pts": [[float(c * 1e20), float(y)] for c, y in zip(c_grid[::2], ld_obs[::2])],
        "moe_pts": [[float(c * 1e20), float(y)] for c, y in zip(c_grid[::2], lm_obs[::2])],
        "fit_dense": [float(x) for x in popt_d],
        "fit_moe": [float(x) for x in popt_m],
    }

    # ------------------------------------------------------------------ 2. Sparsity & Granularity tables (pp. 59-60)
    print("\n== 2. MoE Sparsity (p. 59) & Granularity (p. 60) tables ==")
    # (model, n_routed, n_shared, k_routed, printed_sparsity)
    sparsity_rows = [
        ("Mixtral-8x7B", 8, 0, 2, 4.0),
        ("Grok-1", 8, 0, 2, 4.0),
        ("Grok-2", 8, 0, 2, 4.0),
        ("OLMoE-1B-7B-0924", 64, 0, 8, 8.0),
        ("gpt-oss 20b", 32, 0, 4, 8.0),
        ("Step-3", 48, 1, 3, 12.25),
        ("GLM-4.5-Air", 128, 1, 8, 14.3),
        ("Qwen3-30B-A3B", 128, 0, 8, 16.0),
        ("Qwen3-235B-A22B", 128, 0, 8, 16.0),
        ("GLM-4.5", 160, 1, 8, 17.8),
        ("DeepSeek-V2", 160, 2, 6, 20.25),
        ("DeepSeek-V3", 256, 1, 8, 28.6),
        ("gpt-oss 120b", 128, 0, 4, 32.0),
        ("Kimi K2", 384, 1, 8, 42.8),
        ("Qwen3-Next-80B-A3B", 512, 1, 10, 46.6),
    ]
    sp_out = []
    for name, nr, ns, kr, printed in sparsity_rows:
        exact = (nr + ns) / (kr + ns)
        diff = abs(exact - printed)
        sp_out.append({
            "model": name, "n_routed": nr, "n_shared": ns, "k_routed": kr,
            "total": nr + ns, "active": kr + ns,
            "exact_sparsity": round(exact, 4), "printed_sparsity": printed,
        })
        if diff > 0.05:
            print(f"  TRUNCATION p.59: {name} exact={exact:.4f} vs printed={printed} (diff={exact-printed:+.4f})")
    check("p.59 all 15 sparsity ratios verified within 0.1", all(abs(r["exact_sparsity"] - r["printed_sparsity"]) < 0.1 for r in sp_out), "15 models; GLM-4.5 truncates 17.889 -> 17.8")

    # (model, d_model, d_expert, printed_G, year, sparsity_lookup)
    gran_rows = [
        ("Mixtral-8x7B", 4096, 14336, 0.571, 2023, 4.0),
        ("gpt-oss-120b", 2880, 2880, 0.5, 2025, 32.0),
        ("gpt-oss-20b", 2880, 2880, 0.5, 2025, 8.0),
        ("Grok 2", 8192, 16384, 1.0, 2024, 4.0),
        ("StepFun Step-3", 7168, 5120, 2.8, 2025, 12.25),
        ("OLMoE-1B-7B", 2048, 1024, 4.0, 2025, 8.0),
        ("Qwen3-30B-A3B", 2048, 768, 5.3, 2025, 16.0),
        ("Qwen3-235B-A22B", 4096, 1536, 5.3, 2025, 16.0),
        ("GLM-4.5-Air", 4096, 1408, 5.8, 2025, 129 / 9),
        ("DeepSeek V2", 5120, 1536, 6.6, 2024, 20.25),
        ("GLM-4.5", 5120, 1536, 6.6, 2025, 161 / 9),
        ("Kimi K2", 7168, 2048, 7.0, 2025, 385 / 9),
        ("DeepSeek V3", 7168, 2048, 7.0, 2024, 257 / 9),
        ("Qwen3-Next-80B-A3B", 2048, 512, 8.0, 2025, 513 / 11),
    ]
    gr_out = []
    slips_g = []
    for name, dm, de, pg, yr, sp in gran_rows:
        exact_g = 2.0 * dm / de
        flag = abs(exact_g - pg) > 0.1
        if flag:
            slips_g.append((name, exact_g, pg))
            print(f"  SLIP p.60: {name} d_model={dm}, d_expert={de}, exact G={exact_g:.3f} vs printed={pg}")
        elif abs(exact_g - pg) > 0.05:
            print(f"  TRUNCATION p.60: {name} exact G={exact_g:.3f} vs printed={pg}")
        gr_out.append({
            "model": name, "d_model": dm, "d_expert": de,
            "exact_G": round(exact_g, 4), "printed_G": pg, "year": yr,
            "sparsity": round(sp, 3), "slip": flag,
        })
    check("p.60 granularity slips isolated to gpt-oss-20b/120b", len(slips_g) == 2 and all(s[1] == 2.0 and s[2] == 0.5 for s in slips_g), f"{slips_g}")

    cfg_path = find_hf_file("models--openai--gpt-oss-20b", "config.json")
    gpt_oss_cfg = None
    if cfg_path:
        cfg = json.loads(Path(cfg_path).read_text())
        gpt_oss_cfg = {
            "hidden_size": cfg["hidden_size"],
            "intermediate_size": cfg["intermediate_size"],
            "num_local_experts": cfg["num_local_experts"],
            "num_experts_per_tok": cfg["num_experts_per_tok"],
            "num_hidden_layers": cfg["num_hidden_layers"],
        }
        check(
            "Cached openai/gpt-oss-20b config matches d_model=d_expert=2880",
            cfg["hidden_size"] == 2880 and cfg["intermediate_size"] == 2880 and cfg["num_local_experts"] == 32 and cfg["num_experts_per_tok"] == 4,
            f"hidden={cfg['hidden_size']}, inter={cfg['intermediate_size']}, experts={cfg['num_local_experts']}, topk={cfg['num_experts_per_tok']}",
        )

    data["sparsity_table"] = sp_out
    data["granularity_table"] = gr_out
    data["gpt_oss_cfg"] = gpt_oss_cfg

    # ------------------------------------------------------------------ 3. Load balancing simulation (pp. 61-62)
    print("\n== 3. MoE Load-Balancing loss normalization & router simulation (pp. 61-62) ==")
    alpha_t = 0.01
    norm_rows = []
    for nr in [8, 64, 256, 512]:
        with_nr = alpha_t * nr * (nr * (1.0 / nr) * (1.0 / nr))
        without_nr = alpha_t * (nr * (1.0 / nr) * (1.0 / nr))
        norm_rows.append({"n_routed": nr, "with_nr": with_nr, "without_nr": without_nr})
    check(
        "Switch L_bal with N_r is invariant at uniform routing",
        all(abs(r["with_nr"] - alpha_t) < 1e-15 for r in norm_rows),
        f"with_nr={alpha_t} for N_r in [8,64,256,512]; without_nr shrinks to {norm_rows[-1]['without_nr']:.6f} at N_r=512",
    )

    # 240-step 8-expert top-2 router simulation on 4 balanced domains with skewed initial biases
    n_exp, k_act, n_steps, n_tok = 8, 2, 240, 256
    # Ground-truth domain affinity prototypes [4, 8]
    proto = np.array([
        [2.2, 1.4, -0.3, -0.5, -0.6, -0.7, -0.5, -0.6],
        [-0.4, -0.5, 2.0, 1.5, -0.5, -0.6, -0.5, -0.6],
        [-0.6, -0.5, -0.4, -0.5, 1.9, 1.3, -0.4, -0.5],
        [-0.6, -0.7, -0.5, -0.4, -0.5, -0.6, 1.7, 1.2],
    ], dtype=np.float64)
    # Initial collapse-inducing router bias (experts 0,1 favored heavily)
    init_bias_logits = np.array([2.4, 2.1, -0.4, -0.8, -0.9, -1.1, -1.3, -1.5], dtype=np.float64)

    def sim_router(mode: str, alpha: float = 0.10, gamma: float = 0.04, seed: int = 11) -> dict:
        r = np.random.default_rng(seed)
        logits_bias = init_bias_logits.copy()  # learnable logit offset modified by aux loss
        sel_bias = np.zeros(n_exp, dtype=np.float64)  # DeepSeek-V3 selection-only bias
        dom_probs = np.array([0.25, 0.25, 0.25, 0.25])
        hist_max_ratio = []
        hist_cv = []
        hist_spec = []
        hist_gate_ent = []
        final_f = None
        for _step in range(n_steps):
            doms = r.choice(4, size=n_tok, p=dom_probs)
            raw = proto[doms] + r.normal(0.0, 0.55, size=(n_tok, n_exp)) + logits_bias[None, :]
            mx = raw.max(axis=1, keepdims=True)
            probs = np.exp(raw - mx)
            probs /= probs.sum(axis=1, keepdims=True)
            # Selection adds sel_bias to affinity logits; gate probabilities stay unbiased
            scores = raw + sel_bias[None, :] if mode == "bias" else raw
            top_idx = np.argpartition(-scores, k_act, axis=1)[:, :k_act]
            counts = np.bincount(top_idx.ravel(), minlength=n_exp).astype(np.float64)
            f_i = counts / (n_tok * k_act)
            target = 1.0 / n_exp
            ent = float(-(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1).mean())
            dom_loads = np.zeros((4, n_exp))
            for d_id in range(4):
                mask = doms == d_id
                if mask.any():
                    dom_loads[d_id] = np.bincount(top_idx[mask].ravel(), minlength=n_exp) / (mask.sum() * k_act)
            spec_share = float(np.mean([dom_loads[d_id, 2 * d_id:2 * d_id + 2].sum() for d_id in range(4)]))
            max_ratio = float(f_i.max() / target)
            cv = float(f_i.std() / target)
            hist_max_ratio.append(max_ratio)
            hist_cv.append(cv)
            hist_spec.append(spec_share)
            hist_gate_ent.append(ent)
            final_f = f_i
            if mode in ("aux", "aux_heavy"):
                # Exact gradient of L_bal = alpha * N_r * sum_i f_i * P_i w.r.t. logit offset b_j
                coeff = alpha * n_exp * f_i
                grad_p = probs * (coeff[None, :] - (probs * coeff[None, :]).sum(axis=1, keepdims=True))
                logits_bias -= 0.65 * grad_p.mean(axis=0)
            elif mode == "bias":
                # DeepSeek-V3 auxiliary-loss-free update (selection bias only; probs untouched)
                sel_bias += gamma * np.sign(target - f_i)
        active_cnt = int((final_f > 0.01).sum())
        return {
            "mode": mode,
            "final_f": [round(float(x), 4) for x in final_f],
            "final_max_ratio": round(float(hist_max_ratio[-1]), 3),
            "tail_max_ratio": round(float(np.mean(hist_max_ratio[-30:])), 3),
            "tail_cv": round(float(np.mean(hist_cv[-30:])), 3),
            "tail_spec": round(float(np.mean(hist_spec[-30:])), 3),
            "tail_gate_ent": round(float(np.mean(hist_gate_ent[-30:])), 3),
            "active_experts": active_cnt,
            "hist_max_ratio": [round(float(hist_max_ratio[i]), 3) for i in range(0, n_steps, 6)],
            "hist_spec": [round(float(hist_spec[i]), 3) for i in range(0, n_steps, 6)],
            "hist_steps": list(range(0, n_steps, 6)),
            "final_sel_bias": [round(float(x), 4) for x in sel_bias],
            "final_logit_bias": [round(float(x), 4) for x in logits_bias],
        }

    sim_none = sim_router("none")
    sim_aux = sim_router("aux", alpha=0.10)
    sim_aux_heavy = sim_router("aux_heavy", alpha=0.80)
    sim_bias = sim_router("bias", gamma=0.04)
    print(f"  none      : max/mean={sim_none['tail_max_ratio']:.2f}x, CV={sim_none['tail_cv']:.2f}, spec={sim_none['tail_spec']:.3f}, ent={sim_none['tail_gate_ent']:.3f}, active={sim_none['active_experts']}/8")
    print(f"  aux(0.10) : max/mean={sim_aux['tail_max_ratio']:.2f}x, CV={sim_aux['tail_cv']:.2f}, spec={sim_aux['tail_spec']:.3f}, ent={sim_aux['tail_gate_ent']:.3f}, active={sim_aux['active_experts']}/8")
    print(f"  aux(0.80) : max/mean={sim_aux_heavy['tail_max_ratio']:.2f}x, CV={sim_aux_heavy['tail_cv']:.2f}, spec={sim_aux_heavy['tail_spec']:.3f}, ent={sim_aux_heavy['tail_gate_ent']:.3f}, active={sim_aux_heavy['active_experts']}/8")
    print(f"  bias(0.04): max/mean={sim_bias['tail_max_ratio']:.2f}x, CV={sim_bias['tail_cv']:.2f}, spec={sim_bias['tail_spec']:.3f}, ent={sim_bias['tail_gate_ent']:.3f}, active={sim_bias['active_experts']}/8")
    check(
        "Unregularized router collapses (max/mean > 2.5x)",
        sim_none["tail_max_ratio"] > 2.5,
        f"tail_max_ratio={sim_none['tail_max_ratio']:.2f}x, spec={sim_none['tail_spec']:.3f}",
    )
    check(
        "Loss-free logit bias achieves balance (<1.25x), high spec (>0.95), and unchanged gate entropy",
        sim_bias["tail_max_ratio"] < 1.25 and sim_bias["tail_spec"] > 0.95 and abs(sim_bias["tail_gate_ent"] - sim_none["tail_gate_ent"]) < 1e-6,
        f"bias={sim_bias['tail_max_ratio']:.2f}x spec={sim_bias['tail_spec']:.3f} ent={sim_bias['tail_gate_ent']:.3f} vs aux(0.80)={sim_aux_heavy['tail_max_ratio']:.2f}x ent={sim_aux_heavy['tail_gate_ent']:.3f}",
    )

    # Local micro-batch vs global batch routing stats variance (p. 62, Qiu et al., 2025)
    # 8 workers each see 32 tokens drawn with domain skew (Dirichlet) vs global 256 tokens
    local_stds, global_stds = [], []
    for _ in range(200):
        # Each worker happens to get mostly 1-2 domains (narrow micro-batch)
        w_f = []
        total_c = np.zeros(n_exp)
        for _w in range(8):
            w_p = rng.dirichlet(np.full(4, 0.35))
            doms = rng.choice(4, size=32, p=w_p)
            raw = proto[doms] + rng.normal(0.0, 0.4, size=(32, n_exp))
            top = np.argpartition(-raw, k_act, axis=1)[:, :k_act]
            c = np.bincount(top.ravel(), minlength=n_exp).astype(np.float64)
            w_f.append(c / (32 * k_act))
            total_c += c
        local_stds.append(float(np.mean([np.std(f - 1.0 / n_exp) for f in w_f])))
        global_stds.append(float(np.std(total_c / (256 * k_act) - 1.0 / n_exp)))
    loc_m, glob_m = float(np.mean(local_stds)), float(np.mean(global_stds))
    check(
        "Micro-batch routing stats have higher dispersion than global batch (p. 62)",
        loc_m > 2.0 * glob_m,
        f"local_std={loc_m:.4f} vs global_std={glob_m:.4f} (ratio={loc_m/glob_m:.2f}x)",
    )

    data["load_balance"] = {
        "norm_rows": norm_rows,
        "none": sim_none,
        "aux": sim_aux,
        "aux_heavy": sim_aux_heavy,
        "bias": sim_bias,
        "micro_vs_global": {
            "local_std": round(loc_m, 4),
            "global_std": round(glob_m, 4),
            "ratio": round(loc_m / glob_m, 2),
        },
        "init_bias_logits": [round(float(x), 3) for x in init_bias_logits],
        "proto": proto.tolist(),
    }

    # ------------------------------------------------------------------ 4. Linear attention & timing (pp. 63-65)
    print("\n== 4. Linear attention associativity, slips, stability, and CPU timing (pp. 63-65) ==")
    assoc_results = []
    eps64 = torch.finfo(torch.float64).eps
    for n_s, d_s in [(32, 16), (64, 32), (128, 64), (256, 64)]:
        q = torch.randn(n_s, d_s, dtype=torch.float64)
        k = torch.randn(n_s, d_s, dtype=torch.float64)
        v = torch.randn(n_s, d_s, dtype=torch.float64)
        g = torch.full((n_s,), 0.96, dtype=torch.float64)
        out = ex3.linear_attention_compare(q, k, v, gate=g)
        norm_prod = float(q.norm() * k.norm() * v.norm())
        e_bi = float((out["out_quad"] - out["out_lin"]).abs().max())
        e_ca = float((out["out_causal_mat"] - out["out_causal_rec"]).abs().max())
        tol = 1000.0 * eps64 * norm_prod
        assoc_results.append({
            "n": n_s, "d": d_s,
            "err_bi": e_bi, "err_causal": e_ca, "tol": tol,
        })
        check(
            f"Associativity & causal recurrence (n={n_s}, d={d_s})",
            e_bi < tol and e_ca < tol,
            f"bi={e_bi:.2e}, causal={e_ca:.2e}, tol={tol:.2e}",
        )

    # Verify p. 63 transpose flip: S_k = sum k_j v_j^T requires S_k^T q_t, not S_k q_t
    q_t = torch.randn(12, 8, dtype=torch.float64)
    k_t = torch.randn(12, 8, dtype=torch.float64)
    v_t = torch.randn(12, 8, dtype=torch.float64)
    s_kj_vj = torch.zeros(8, 8, dtype=torch.float64)
    for j in range(12):
        s_kj_vj += torch.outer(k_t[j], v_t[j])
    o_ref = sum((torch.dot(q_t[11], k_t[j]) * v_t[j]) for j in range(12))
    err_good_t = float((s_kj_vj.T @ q_t[11] - o_ref).abs().max())
    err_bad_t = float((s_kj_vj @ q_t[11] - o_ref).abs().max())
    check(
        "p.63 transpose flip verified (S^T q matches o_t, S q diverges)",
        err_good_t < 1e-12 and err_bad_t > 1.0,
        f"|S^T q - o_t|={err_good_t:.2e}, |S q - o_t|={err_bad_t:.2f}",
    )

    # Verify p. 64 Q(K V^T) shape error when n != d
    shape_failed = False
    try:
        _ = torch.randn(64, 16) @ (torch.randn(64, 16) @ torch.randn(64, 16).T)
    except RuntimeError:
        shape_failed = True
    check("p.64 Q(K V^T) raises RuntimeError for n=64, d=16", shape_failed, "KV^T is [64,64], cannot left-multiply Q [64,16]")

    # Stability: naive cumulative sum norm growth vs RMSNorm (NormAttention) over n=512, d=64
    q_st = torch.randn(512, 64, dtype=torch.float32) / math.sqrt(64)
    k_st = torch.randn(512, 64, dtype=torch.float32) / math.sqrt(64)
    v_st = torch.randn(512, 64, dtype=torch.float32)
    state_st = torch.zeros(64, 64)
    rms_layer = nn.RMSNorm(64)
    raw_norms, normed_norms = [], []
    for t in range(512):
        state_st = state_st + torch.outer(v_st[t], k_st[t])
        o_t = state_st @ q_st[t]
        raw_norms.append(float(o_t.norm()))
        normed_norms.append(float(rms_layer(o_t).detach().norm()))
    raw_peak_idx = int(np.argmax(raw_norms))
    raw_peak_t = raw_peak_idx + 1
    raw_peak_val = float(raw_norms[raw_peak_idx])
    check(
        "NormAttention bounds output norm as n grows (vs raw linear growth)",
        raw_norms[-1] > 3.0 * raw_norms[15] and abs(normed_norms[-1] - math.sqrt(64)) < 0.05,
        f"raw norm t=16:{raw_norms[15]:.2f} -> peak t={raw_peak_t}:{raw_peak_val:.2f} -> t=512:{raw_norms[-1]:.2f}; RMSNorm t=512:{normed_norms[-1]:.2f} (sqrt(d)=8.00)",
    )

    # Real CPU timing sweep at d=64 (11 repeats after 3 warmup runs)
    d_bench = 64
    ns_bench = [32, 64, 128, 256, 512, 1024, 2048, 4096]
    timing_rows = []
    for nb in ns_bench:
        qb = torch.randn(nb, d_bench, dtype=torch.float32)
        kb = torch.randn(nb, d_bench, dtype=torch.float32)
        vb = torch.randn(nb, d_bench, dtype=torch.float32)
        for _ in range(3):
            _ = (qb @ kb.T) @ vb
            _ = qb @ (kb.T @ vb)
        tq, tl = [], []
        for _ in range(11):
            t0 = time.perf_counter()
            _ = (qb @ kb.T) @ vb
            tq.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter()
            _ = qb @ (kb.T @ vb)
            tl.append((time.perf_counter() - t0) * 1e3)
        mq, ml = float(np.median(tq)), float(np.median(tl))
        iqr_q = float(np.percentile(tq, 75) - np.percentile(tq, 25))
        iqr_l = float(np.percentile(tl, 75) - np.percentile(tl, 25))
        flops_q = 4.0 * nb * nb * d_bench
        flops_l = 4.0 * nb * d_bench * d_bench
        timing_rows.append({
            "n": nb, "d": d_bench,
            "quad_ms": round(mq, 4), "quad_iqr": round(iqr_q, 4),
            "lin_ms": round(ml, 4), "lin_iqr": round(iqr_l, 4),
            "speedup": round(mq / max(ml, 1e-9), 2),
            "flops_quad": flops_q, "flops_lin": flops_l,
        })
        print(f"  n={nb:4d}, d=64: quad={mq:.3f}ms (IQR {iqr_q:.3f}), lin={ml:.3f}ms (IQR {iqr_l:.3f}), speedup={mq/ml:.2f}x")
    check(
        "At n=4096, d=64 linear matmul association is >20x faster on CPU",
        timing_rows[-1]["speedup"] > 20.0,
        f"n=4096 speedup={timing_rows[-1]['speedup']:.1f}x (theory FLOP ratio=64.0x)",
    )

    data["linear_attention"] = {
        "assoc_results": assoc_results,
        "p63_transpose_flip": {"good_err": err_good_t, "bad_err": round(err_bad_t, 3)},
        "norm_growth": {
            "steps": sorted(set(list(range(16, 513, 16)) + [raw_peak_t])),
            "raw": [round(raw_norms[t - 1], 3) for t in sorted(set(list(range(16, 513, 16)) + [raw_peak_t]))],
            "normed": [round(normed_norms[t - 1], 3) for t in sorted(set(list(range(16, 513, 16)) + [raw_peak_t]))],
            "t16": round(raw_norms[15], 2),
            "peak_t": raw_peak_t,
            "peak_val": round(raw_peak_val, 2),
            "t512": round(raw_norms[-1], 2),
        },
        "timing_d64": timing_rows,
    }

    # ------------------------------------------------------------------ 5. Hybrid-lightning benchmarks (pp. 65-67)
    print("\n== 5. Hybrid-lightning printed benchmark bars (pp. 65-67) ==")
    hybrid_bench = {
        "benchmarks": ["PIQA", "H5", "WG", "ARC-E", "ARC-C", "OBQA", "CSR-AVG", "NIAH", "SCR"],
        "scales": ["410M", "1B", "3B", "7B"],
        "hybrid_lightning": {
            "410M": [67.5, 39.6, 51.8, 52.1, 26.2, 30.0, 44.5, 84.2, 10.9],
            "1B":   [70.7, 50.4, 55.8, 59.9, 27.6, 32.8, 49.5, 95.7, 13.3],
            "3B":   [74.2, 61.1, 59.5, 65.0, 34.9, 35.8, 55.2, 98.0, 14.7],
            "7B":   [76.5, 66.3, 62.4, 68.5, 38.9, 37.2, 58.3, 97.7, 15.5],
        },
    }
    # Check CSR-AVG equals mean of PIQA, H5, WG, ARC-E, ARC-C, OBQA within 0.2pp (rounding)
    for sc in hybrid_bench["scales"]:
        vals = hybrid_bench["hybrid_lightning"][sc]
        mean6 = float(np.mean(vals[:6]))
        check(f"CSR-AVG consistency at {sc}", abs(mean6 - vals[6]) < 0.2, f"mean(first 6)={mean6:.2f} vs printed={vals[6]}")
    data["hybrid_bench"] = hybrid_bench

    # ------------------------------------------------------------------ 6. Tokenizers (pp. 71-78)
    print("\n== 6. Tokenizers: p. 77 table, real cached tokenizers & WikiText-2, BPE, 3B emb share ==")
    # Exact 28 rows printed on p. 77
    p77_rows = [
        ("Llama3", 128256, "English", 1.481715, 0.322058),
        ("Llama3", 128256, "Chinese", 1.601615, 0.425918),
        ("Llama3", 128256, "French", 1.728040, 0.482036),
        ("Llama3", 128256, "Spanish", 1.721480, 0.463431),
        ("Llama3", 128256, "Portuguese", 1.865398, 0.491938),
        ("Llama3", 128256, "Italian", 1.811955, 0.541326),
        ("Llama3", 128256, "Arabic", 2.349994, 0.718284),
        ("Gemma3", 262144, "English", 1.412533, 0.260423),
        ("Gemma3", 262144, "Chinese", 1.470705, 0.330617),
        ("Gemma3", 262144, "French", 1.562824, 0.399101),
        ("Gemma3", 262144, "Spanish", 1.586070, 0.407092),
        ("Gemma3", 262144, "Portuguese", 1.905458, 0.460791),
        ("Gemma3", 262144, "Italian", 1.696459, 0.484186),
        ("Gemma3", 262144, "Arabic", 2.253702, 0.700607),
        ("Mistral (S)", 131072, "English", 1.590875, 0.367867),
        ("Mistral (S)", 131072, "Chinese", 1.782379, 0.471219),
        ("Mistral (S)", 131072, "French", 1.686307, 0.465154),
        ("Mistral (S)", 131072, "Spanish", 1.702656, 0.456864),
        ("Mistral (S)", 131072, "Portuguese", 2.013821, 0.496445),
        ("Mistral (S)", 131072, "Italian", 1.816314, 0.534061),
        ("Mistral (S)", 131072, "Arabic", 2.148934, 0.659853),
        ("Qwen3", 151669, "English", 1.543511, 0.328073),
        ("Qwen3", 151669, "Chinese", 1.454369, 0.307489),
        ("Qwen3", 151669, "French", 1.749418, 0.477866),
        ("Qwen3", 151669, "Spanish", 1.757938, 0.468954),
        ("Qwen3", 151669, "Portuguese", 2.064296, 0.500651),
        ("Qwen3", 151669, "Italian", 1.883456, 0.549402),
        ("Qwen3", 151669, "Arabic", 2.255253, 0.660318),
    ]
    # Verify summary table rounding against raw dataframe on p. 77
    summary_check = {
        ("Llama3", "English"): (1.48, 32.2), ("Llama3", "Chinese"): (1.60, 42.6),
        ("Llama3", "French"): (1.73, 48.2), ("Llama3", "Arabic"): (2.35, 71.8),
        ("Mistral (S)", "English"): (1.59, 36.8), ("Mistral (S)", "Chinese"): (1.78, 47.1),
        ("Mistral (S)", "French"): (1.69, 46.5), ("Mistral (S)", "Arabic"): (2.15, 66.0),
        ("Qwen3", "English"): (1.54, 32.8), ("Qwen3", "Chinese"): (1.45, 30.7),
        ("Qwen3", "French"): (1.75, 47.8), ("Qwen3", "Arabic"): (2.26, 66.0),
        ("Gemma3", "English"): (1.41, 26.0), ("Gemma3", "Chinese"): (1.47, 33.1),
        ("Gemma3", "French"): (1.56, 39.9), ("Gemma3", "Arabic"): (2.25, 70.1),
    }
    round_ok = True
    for tname, _v, lang, fert, pcw in p77_rows:
        if (tname, lang) in summary_check:
            sf, sp = summary_check[(tname, lang)]
            if abs(round(fert, 2) - sf) > 1e-9 or abs(round(pcw * 100, 1) - sp) > 1e-9:
                round_ok = False
    check("p.77 raw 28-row dataframe matches p.77 summary rounding", round_ok, "16/16 summary cells match exactly")

    # Toy BPE merge sequence step by step (for Scene 8)
    bpe_corpus = ["low"] * 5 + ["lower"] * 2 + ["newest"] * 6 + ["widest"] * 3
    bpe_trace = []
    # Trace merges 0..8
    for step_m in range(0, 9):
        merges_m, rendered_m = ex3.train_toy_bpe([" ".join(bpe_corpus)], num_merges=step_m)
        total_toks = sum(len(rendered_m[w]) * bpe_corpus.count(w) for w in ["low", "lower", "newest", "widest"])
        # Unique symbol inventory
        sym_set = sorted({sym for w in ["low", "lower", "newest", "widest"] for sym in rendered_m[w]})
        bpe_trace.append({
            "step": step_m,
            "merge": list(merges_m[-1]) if merges_m else None,
            "total_tokens": total_toks,
            "vocab_size": len(sym_set),
            "words": {w: rendered_m[w] for w in ["low", "lower", "newest", "widest"]},
        })
    check(
        "Toy BPE monotonically compresses corpus tokens",
        all(bpe_trace[i]["total_tokens"] >= bpe_trace[i + 1]["total_tokens"] for i in range(8)),
        f"step 0: {bpe_trace[0]['total_tokens']} toks -> step 8: {bpe_trace[8]['total_tokens']} toks",
    )

    # Real offline cached tokenizers on WikiText-2 validation + parallel 7-lang/code/math probe
    from tokenizers import Tokenizer

    cached_specs = [
        ("GPT-2", "models--openai-community--gpt2"),
        ("Llama-3.2", "models--mlx-community--Llama-3.2-1B-Instruct-4bit"),
        ("Qwen3", "models--Qwen--Qwen3-0.6B-Base"),
        ("gpt-oss-20b", "models--openai--gpt-oss-20b"),
        ("XLM-R", "models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2"),
    ]
    loaded_toks = []
    for label, repo in cached_specs:
        tp = find_hf_file(repo, "tokenizer.json")
        if tp:
            tk = Tokenizer.from_file(tp)
            tk.no_truncation()
            loaded_toks.append((label, tk))

    wt_path = find_hf_file("datasets--Salesforce--wikitext", "wikitext-2-raw-v1/validation-*.parquet")
    wt_results = []
    if wt_path and loaded_toks:
        col = pq.read_table(wt_path)["text"].to_pylist()
        prose = [clean_wikitext_line(x) for x in col if len(x.strip()) > 60 and not x.strip().startswith("=")]
        sample_text = "\n".join(prose[:120])
        words_wt = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", sample_text)
        n_words_wt = len(words_wt)
        for label, tok in loaded_toks:
            run_toks = len(tok.encode(sample_text, add_special_tokens=False).ids)
            iso_lens = [len(tok.encode(w, add_special_tokens=False).ids) for w in words_wt]
            iso_f, iso_pcw = ex3.fertility_and_pcw(iso_lens)
            # Leading-space word fertility (simulates mid-sentence BPE tokens)
            sp_lens = [len(tok.encode(" " + w, add_special_tokens=False).ids) for w in words_wt]
            sp_f, sp_pcw = ex3.fertility_and_pcw(sp_lens)
            wt_results.append({
                "tokenizer": label, "vocab": tok.get_vocab_size(),
                "running_ratio": round(run_toks / n_words_wt, 4),
                "iso_fertility": round(iso_f, 4), "iso_pcw": round(iso_pcw, 4),
                "leadsp_fertility": round(sp_f, 4), "leadsp_pcw": round(sp_pcw, 4),
            })
            print(f"  WikiText-2 ({n_words_wt}w) {label:12s} V={tok.get_vocab_size():6d}: run_tok/word={run_toks/n_words_wt:.3f}, iso={iso_f:.3f} (pcw {iso_pcw*100:.1f}%), ' '+w={sp_f:.3f} (pcw {sp_pcw*100:.1f}%)")
        check(
            "WikiText-2 isolated-word vs leading-space fertility difference measured",
            all(r["iso_fertility"] >= r["leadsp_fertility"] - 0.01 for r in wt_results),
            f"GPT-2 iso={wt_results[0]['iso_fertility']:.3f} vs lead-sp={wt_results[0]['leadsp_fertility']:.3f}",
        )

    # Compact fixed parallel multilingual + code + math probe (disclosed as offline probe)
    probe = {
        "English": "The development of large language models has revolutionized artificial intelligence research and applications across multiple domains especially education. Modern transformers rely on self-attention, careful normalization, and high-quality training datasets to generalize across diverse reasoning tasks.",
        "French": "Le développement des grands modèles de langage a révolutionné la recherche en intelligence artificielle et ses applications dans de nombreux domaines, notamment l'éducation. Les transformeurs modernes reposent sur l'auto-attention et des corpus variés.",
        "Spanish": "El desarrollo de grandes modelos de lenguaje ha revolucionado la investigación en inteligencia artificial y sus aplicaciones en múltiples dominios, especialmente la educación. Los transformadores modernos dependen de la autoatención y datos limpios.",
        "Portuguese": "O desenvolvimento de grandes modelos de linguagem revolucionou a pesquisa em inteligência artificial e suas aplicações em vários domínios, especialmente a educação. Os transformadores modernos dependem de autoatenção e dados diversos.",
        "Italian": "Lo sviluppo dei grandi modelli linguistici ha rivoluzionato la ricerca sull'intelligenza artificiale e le sue applicazioni in molti settori, soprattutto l'istruzione. I trasformatori moderni si basano sull'autoattenzione e dati curati.",
        "Chinese": "大型语言模型的发展彻底改变了人工智能研究及其在教育等多个领域的应用。现代变换器依赖自注意力机制、精细的归一化以及高质量的训练数据来完成各种复杂的推理任务。",
        "Arabic": "لقد أحدث تطوير النماذج اللغوية الكبيرة ثورة في مجال أبحاث الذكاء الاصطناعي وتطبيقاته في مجالات متعددة، وخاصة في مجال التعليم.",
        "Python": "def scaled_dot_product(q, k, v, mask=None):\n    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))\n    if mask is not None:\n        scores = scores.masked_fill(~mask, float('-inf'))\n    return torch.softmax(scores, dim=-1) @ v",
        "Math": "Compute 342792 + 184905 = 527697 and 987654 * 123456 = 121931850024. Approximate pi as 3.141592653589793 and e as 2.718281828459045.",
    }
    probe_results = []
    for label, tok in loaded_toks:
        row = {"tokenizer": label, "vocab": tok.get_vocab_size(), "counts": {}, "num_123456": tok.encode("123456", add_special_tokens=False).tokens}
        for lang, txt in probe.items():
            enc = tok.encode(txt, add_special_tokens=False)
            row["counts"][lang] = len(enc.ids)
        probe_results.append(row)
        print(f"  Probe {label:12s}: EN={row['counts']['English']:2d} FR={row['counts']['French']:2d} ZH={row['counts']['Chinese']:2d} AR={row['counts']['Arabic']:3d} Py={row['counts']['Python']:2d} Math={row['counts']['Math']:2d} | 123456->{row['num_123456']}")

    # Check p. 73 English exact count (20 tokens for GPT-2)
    en_p73 = "The development of large language models has revolutionized artificial intelligence research and applications across multiple domains especially education."
    gpt2_p73_en = len(loaded_toks[0][1].encode(en_p73, add_special_tokens=False).ids) if loaded_toks else None
    check("p.73 GPT-2 English sentence exact 20 tokens", gpt2_p73_en == 20, f"got {gpt2_p73_en} tokens")
    # Check Arabic sentence dramatic compression AND exact p. 73 GPT-2 Arabic count (122 tokens)
    ar_counts = {r["tokenizer"]: r["counts"]["Arabic"] for r in probe_results}
    check("p.73 GPT-2 Arabic sentence exact 122 tokens", ar_counts["GPT-2"] == 122, f"got {ar_counts['GPT-2']} tokens")
    check(
        "Arabic probe strongly compressed by multilingual tokenizers vs GPT-2",
        ar_counts["GPT-2"] > 2.5 * ar_counts["XLM-R"] and ar_counts["GPT-2"] > 1.8 * ar_counts["Llama-3.2"],
        f"GPT-2={ar_counts['GPT-2']} vs Llama-3.2={ar_counts['Llama-3.2']}, Qwen3={ar_counts['Qwen3']}, gpt-oss={ar_counts['gpt-oss-20b']}, XLM-R={ar_counts['XLM-R']}",
    )

    # SmolLM3-3B layout parameter accounting (Qwen2.5-3B geometry: L=36, h=2048, d_ff=11008, H_q=16, g=4, V=128256)
    def dense_params(L: int, h: int, d_ff: int, h_q: int, g_kv: int, vocab: int, tied: bool) -> dict:
        d_head = h // h_q
        emb = vocab * h * (1 if tied else 2)
        attn_1 = 2 * h * h + 2 * h * (g_kv * d_head)
        ffn_1 = 3 * h * d_ff
        norms = 2 * L * h + h
        total = emb + L * (attn_1 + ffn_1) + norms
        return {"total": total, "emb": emb, "non_emb": total - emb, "emb_pct": 100.0 * emb / total}

    smol3_configs = []
    for v_name, v_sz in [("GPT-2 (50k)", 50257), ("Llama3 (128k)", 128256), ("Mistral (131k)", 131072), ("Qwen3 (152k)", 151669), ("gpt-oss (200k)", 200019), ("Gemma3 (262k)", 262144)]:
        tied_d = dense_params(36, 2048, 11008, 16, 4, v_sz, True)
        untied_d = dense_params(36, 2048, 11008, 16, 4, v_sz, False)
        smol3_configs.append({
            "name": v_name, "vocab": v_sz,
            "tied_total": tied_d["total"], "tied_emb": tied_d["emb"], "tied_pct": round(tied_d["emb_pct"], 2),
            "untied_total": untied_d["total"], "untied_emb": untied_d["emb"], "untied_pct": round(untied_d["emb_pct"], 2),
        })
        print(f"  3B Qwen2.5-layout {v_name:15s}: tied={tied_d['total']/1e9:.3f}B (emb {tied_d['emb_pct']:.1f}%), untied={untied_d['total']/1e9:.3f}B (emb {untied_d['emb_pct']:.1f}%)")
    check(
        "SmolLM3-3B (Qwen2.5-3B layout, V=128256 tied) matches ~3.08B total",
        3.0e9 < smol3_configs[1]["tied_total"] < 3.15e9,
        f"total={smol3_configs[1]['tied_total']:,}, emb={smol3_configs[1]['tied_emb']:,} ({smol3_configs[1]['tied_pct']:.2f}%)",
    )

    data["tokenizer"] = {
        "p77_rows": [
            {"tokenizer": t, "vocab": v, "lang": l, "fertility": f, "pcw": p}
            for t, v, l, f, p in p77_rows
        ],
        "bpe_trace": bpe_trace,
        "wikitext2": wt_results,
        "probe_results": probe_results,
        "probe_langs": list(probe.keys()),
        "smol3_emb_sweep": smol3_configs,
        "p73_gpt2_en": gpt2_p73_en,
    }

    # ------------------------------------------------------------------ 7. Companion Self-Checks (EX1-EX3)
    print("\n== 7. Companion Self-Check answers (EX1, EX2, EX3) ==")
    # EX1: MoE EL, active budget, load-balancing normalization
    ex1_l0, ex1_ad, ex1_am, ex1_al = 1.10, 2.40, 2.02, 0.11
    ex1_el = (ex1_ad / ex1_am) ** (1.0 / ex1_al)
    ex1_cd_18 = ((ex1_ad / (1.85 - ex1_l0)) ** (1.0 / ex1_al)) * 1e20
    ex1_cm_18 = ((ex1_am / (1.85 - ex1_l0)) ** (1.0 / ex1_al)) * 1e20
    ex1_moe = ex3.moe_swiglu_params(d_model=3072, d_expert=1024, n_routed=64, top_k=4, n_shared=1)
    ex1_g4 = 4.0 * 3072 / 1024
    ex1_act_ratio = (4 + 1) / (64 + 1)
    ex1_bal_8_no = 0.01 / 8
    ex1_bal_64_no = 0.01 / 64
    check("EX1 EL invariance", abs((ex1_cd_18 / ex1_cm_18) - ex1_el) / ex1_el < 1e-12, f"EL={ex1_el:.4f}x")
    print(f"  EX1: EL={ex1_el:.4f}x, C_D(1.85)={ex1_cd_18:.3e}, C_M(1.85)={ex1_cm_18:.3e}")
    print(f"  EX1: sparsity={ex1_moe['sparsity']:.2f}, act_ratio={ex1_act_ratio:.4f}, G(a=2)={ex1_moe['granularity_a2']:.1f}, G(a=4)={ex1_g4:.1f}")
    print(f"  EX1: per_expert={ex1_moe['per_expert']:,}, router={ex1_moe['router']:,}, total={ex1_moe['total']:,}, active={ex1_moe['active']:,} ({100*ex1_moe['active']/ex1_moe['total']:.2f}%)")
    print(f"  EX1: no-N_r uniform loss alpha=0.01 -> N_r=8: {ex1_bal_8_no:.5f}, N_r=64: {ex1_bal_64_no:.6f} (ratio 8.0x)")

    # EX2: Linear attention crossover, KV vs recurrent state memory, transpose check
    ex2_b, ex2_d, ex2_hq, ex2_g, ex2_l, ex2_bytes = 1, 96, 24, 6, 32, 2
    # Exact matmul FLOPs (2 FLOPs per MAC): (Q K^T) V = 2 n^2 d + 2 n^2 d = 4 n^2 d; Q(K^T V) = 2 n d^2 + 2 n d^2 = 4 n d^2
    ex2_n_star = ex2_d
    # KV-cache bytes (GQA with g=6 KV groups): 2 * g * L * d * n * bytes
    ex2_kv_per_tok = 2 * ex2_g * ex2_l * ex2_d * ex2_bytes
    ex2_kv_16k = ex2_kv_per_tok * 16384
    ex2_kv_128k = ex2_kv_per_tok * 131072
    # Recurrent state S_t in R^{d x d} per query head (or per KV head? Compute both cleanly!)
    ex2_state_per_qhead = ex2_hq * ex2_l * ex2_d * ex2_d * ex2_bytes
    ex2_n_mem = ex2_state_per_qhead / ex2_kv_per_tok
    # Verify exact crossover identity: n_mem = (H_q * d) / (2 * g)
    check("EX2 memory crossover exact", abs(ex2_n_mem - (ex2_hq * ex2_d) / (2 * ex2_g)) < 1e-12, f"n_mem={ex2_n_mem:.1f} tokens")
    print(f"  EX2: n*={ex2_n_star} (FLOP crossover); KV/tok={ex2_kv_per_tok:,} B; KV@16k={ex2_kv_16k/1e6:.2f} MB; KV@128k={ex2_kv_128k/1e6:.2f} MB")
    print(f"  EX2: State (H={ex2_hq}, dxd, BF16, L={ex2_l})={ex2_state_per_qhead/1e6:.2f} MB; n_mem={ex2_n_mem:.1f} tokens (ratio KV@128k/State={ex2_kv_128k/ex2_state_per_qhead:.2f}x)")

    # EX3: Vocab size, tied vs untied, 6ND break-even fertility
    ex3_nbody, ex3_h, ex3_w = 2.4e9, 2560, 4.0e12
    ex3_va, ex3_fa = 50000, 1.65
    ex3_vb, ex3_fb = 192000, 1.38
    ex3_rows = {}
    for label, v_sz, f_val, tied in [
        ("A_tied", ex3_va, ex3_fa, True), ("A_untied", ex3_va, ex3_fa, False),
        ("B_tied", ex3_vb, ex3_fb, True), ("B_untied", ex3_vb, ex3_fb, False),
    ]:
        emb = v_sz * ex3_h * (1 if tied else 2)
        ntot = ex3_nbody + emb
        dtok = ex3_w * f_val
        flops = 6.0 * ntot * dtok
        ex3_rows[label] = {"emb": emb, "ntot": ntot, "emb_pct": 100.0 * emb / ntot, "D": dtok, "C": flops}
        print(f"  EX3 {label:8s}: emb={emb/1e6:.1f}M ({100*emb/ntot:.2f}%), N={ntot/1e9:.4f}B, D={dtok/1e12:.2f}T, C={flops:.4e}")
    fb_crit_tied = ex3_fa * ex3_rows["A_tied"]["ntot"] / ex3_rows["B_tied"]["ntot"]
    fb_crit_untied = ex3_fa * ex3_rows["A_untied"]["ntot"] / ex3_rows["B_untied"]["ntot"]
    check(
        "EX3 tying flips which tokenizer wins 6ND training FLOPs",
        ex3_fb < fb_crit_tied and ex3_fb > fb_crit_untied,
        f"F_B^crit tied={fb_crit_tied:.4f} (> {ex3_fb}, B wins), untied={fb_crit_untied:.4f} (< {ex3_fb}, A wins)",
    )

    # The input embedding is a lookup: matmul FLOPs count body + one V x h head, tied or not.
    phys = {t: 6.0 * (ex3_nbody + v * ex3_h) * ex3_w * f for t, v, f in (("A", ex3_va, ex3_fa), ("B", ex3_vb, ex3_fb))}
    check("EX3 without the lookup, B wins whether or not tied", phys["B"] < phys["A"],
          f"C_B/C_A={phys['B'] / phys['A']:.4f}")

    data["selfchecks"] = {
        "ex1": {
            "el": round(ex1_el, 4), "c_d_18": ex1_cd_18, "c_m_18": ex1_cm_18,
            "moe": ex1_moe, "g4": ex1_g4, "act_ratio": round(ex1_act_ratio, 4),
            "bal_8_no": ex1_bal_8_no, "bal_64_no": ex1_bal_64_no,
        },
        "ex2": {
            "n_star": ex2_n_star, "kv_per_tok": ex2_kv_per_tok,
            "kv_16k_mb": round(ex2_kv_16k / 1e6, 2), "kv_128k_mb": round(ex2_kv_128k / 1e6, 2),
            "state_mb": round(ex2_state_per_qhead / 1e6, 2), "n_mem": ex2_n_mem,
            "ratio_128k": round(ex2_kv_128k / ex2_state_per_qhead, 2),
        },
        "ex3": {
            "cases": ex3_rows,
            "fb_crit_tied": round(fb_crit_tied, 4),
            "fb_crit_untied": round(fb_crit_untied, 4),
            "ratio_tied": round(ex3_rows["B_tied"]["C"] / ex3_rows["A_tied"]["C"], 4),
            "ratio_untied": round(ex3_rows["B_untied"]["C"] / ex3_rows["A_untied"]["C"], 4),
        },
    }

    # Write assets/ch03-data.js
    keep_saved(data, __file__, "linear_attention/timing_d64")
    js_body = (
        "/* Generated by checks/ch03_checks.py on " + today + ". Do not edit by hand. */\n"
        "window.CH03 = " + json.dumps(data, indent=2) + ";\n"
    )
    OUT_JS.write_text(js_body)

    print("\n" + "-" * 72)
    print(f"Summary: {PASSED} passed, {FAILED} failed. Wrote {OUT_JS.relative_to(ROOT)}")
    if FAILED > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
