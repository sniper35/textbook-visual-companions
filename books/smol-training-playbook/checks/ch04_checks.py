#!/usr/bin/env python3
"""Deterministic verification suite for The Smol Training Playbook, Ch 4 (pp. 80-94).

Checks:
  1. AdamW decoupled weight decay vs coupled L2 + zero embedding decay.
  2. Muon 5-step quintic Newton-Schulz polynomial, singular-value compression, and micro-MLP run.
  3. LR schedules (Cosine, Multi-Step 80/10/10, DeepSeek V2/V3, WSD 10%/20%) and branch reuse.
  4. Approximate 1B ablation data read from pp. 85-88 PNGs (explicitly labeled approximate).
  5. Mini-batch gradient covariance Cov(g_B) = Sigma / B and sqrt(k) LR scaling with SEs.
  6. Critical batch size Pareto curve (McCandlish et al., 2018) and batch-size warmup milestones.
  7. Synthetic log-log scaling-law fit across p. 91's FLOP budgets (p. 91 plot absent in PDF).
  8. C = 6ND, SmolLM3 H100 cluster sizing (p. 94 & p. 199), Hoffmann et al. (2022) & 6ND + 2NI.
  9. All 3 companion Self-Checks (#ex1-#ex3), checked by two independent routes.

Writes:
  books/smol-training-playbook/assets/ch04-data.js
Run:
  .venv/bin/python books/smol-training-playbook/checks/ch04_checks.py
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import numpy as np
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import ch04_examples as ex  # noqa: E402


def ns5_scalar(s: np.ndarray, steps: int = 5, a: float = 3.4445, b: float = -4.7750, c: float = 2.0315) -> np.ndarray:
    """Apply scalar quintic Newton-Schulz polynomial p(x) = ax + bx^3 + cx^5 `steps` times."""
    x = s.astype(np.float64).copy()
    for _ in range(steps):
        x2 = x * x
        x = a * x + b * x2 * x + c * x2 * x2 * x
    return x


def check_adamw_vs_coupled() -> dict:
    # Single scalar weight at steady state: g = 0.01, theta = 2.0, lr = 1e-3, wd = 0.1.
    theta_val, g_val, lr, wd, eps = 2.0, 0.01, 1e-3, 0.1, 1e-8
    # Decoupled AdamW at steady state (m_hat = g, v_hat = g^2)
    step_adamw = -lr * wd * theta_val - lr * (g_val / (abs(g_val) + eps))
    # Verify against ch04_examples.adamw_step at step=1 (where m_hat=g, v_hat=g^2 exactly).
    p = torch.tensor([theta_val], dtype=torch.float64)
    g = torch.tensor([g_val], dtype=torch.float64)
    m = torch.zeros_like(p)
    v = torch.zeros_like(p)
    ex.adamw_step(p, g, m, v, step=1, lr=lr, wd=wd, eps=eps)
    res_adamw = abs((p.item() - theta_val) - step_adamw)
    # Note: adamw_step applies decay first, then subtracts lr*m_hat/(sqrt(v_hat)+eps).
    assert res_adamw < 1e-12, f"AdamW scalar residual {res_adamw}"

    # Coupled L2 (½λθ² -> gradient g_tilde = g + wd * theta) at steady state.
    # Note: p. 81 omits the 1/2 factor when writing lambda*theta^2.
    g_coupled = g_val + wd * theta_val
    step_coupled = -lr * (g_coupled / (abs(g_coupled) + eps))
    # Verify opposite-sign case too (g = -0.01, theta = 2.0): L2 flips gradient sign when wd*theta > |g|.
    g_opp = -g_val
    step_adamw_opp = -lr * wd * theta_val - lr * (g_opp / (abs(g_opp) + eps))
    p_opp = torch.tensor([theta_val], dtype=torch.float64)
    ex.adamw_step(p_opp, torch.tensor([g_opp], dtype=torch.float64),
                  torch.zeros_like(p_opp), torch.zeros_like(p_opp), step=1, lr=lr, wd=wd, eps=eps)
    res_opp = abs((p_opp.item() - theta_val) - step_adamw_opp)
    assert res_opp < 1e-12, f"AdamW opposite-sign residual {res_opp}"
    gc_opp = g_opp + wd * theta_val
    step_coupled_opp = -lr * (gc_opp / (abs(gc_opp) + eps))
    assert step_coupled_opp < 0 and step_adamw_opp > 0, "expected opposite-sign L2 reversal vs AdamW"
    # Mean decay per step under zero-mean gradient noise of RMS g (theta held fixed). The same noise is
    # run with and without the penalty, so the difference is the decay alone.
    g_sweep = [1e-2, 1e-1, 1.0, 1e1, 1e2]
    sweep_rows = []
    wd_noise = np.random.default_rng(404).standard_normal((3000, 400))
    for gv in g_sweep:
        pens = {}
        for name in ("free", "coupled"):
            pull = wd * theta_val if name == "coupled" else 0.0
            m_t, v_t, acc, cnt = np.zeros(400), np.zeros(400), 0.0, 0
            for t in range(1, 3001):
                gt = gv * wd_noise[t - 1] + pull
                m_t = 0.9 * m_t + 0.1 * gt
                v_t = 0.95 * v_t + 0.05 * gt * gt
                if t > 200:
                    acc += float(np.mean((m_t / (1 - 0.9**t)) / (np.sqrt(v_t / (1 - 0.95**t)) + eps)))
                    cnt += 1
            pens[name] = -lr * acc / cnt
        pen_dec = -lr * wd * theta_val
        pen_cpl = pens["coupled"] - pens["free"]
        sweep_rows.append({
            "g": gv,
            "pen_decoupled": round(pen_dec, 8),
            "pen_coupled": round(pen_cpl, 8),
        })
    print(f"[adamw_l2] same-sign theta={theta_val}, g={g_val}, lr={lr}, wd={wd}: "
          f"AdamW_step={step_adamw:.6f} (res={res_adamw:.2e}), coupled_L2_step={step_coupled:.6f}")
    print(f"[adamw_l2] opp-sign theta={theta_val}, g={g_opp}: "
          f"AdamW_step={step_adamw_opp:.6f} (res={res_opp:.2e}), coupled_L2_step={step_coupled_opp:.6f}")
    assert sweep_rows[0]["pen_coupled"] < 4.5 * sweep_rows[0]["pen_decoupled"] < 0  # tiny gradients: ~5x stronger
    assert sweep_rows[-1]["pen_decoupled"] < 50 * sweep_rows[-1]["pen_coupled"] < 0  # large gradients: far weaker
    print(f"[adamw_l2] mean decay step under noise of RMS g (decoupled {-lr * wd * theta_val:.2e}): "
          + ", ".join(f"g={r['g']:g}: coupled={r['pen_coupled']:.2e}" for r in sweep_rows))
    return {
        "step_adamw": step_adamw, "step_coupled": step_coupled,
        "step_adamw_opp": step_adamw_opp, "step_coupled_opp": step_coupled_opp,
        "sweep": sweep_rows,
    }


def check_muon_and_mlp() -> dict:
    # 1. Scalar Newton-Schulz polynomial curves over [0, 1] for iterations 0..5.
    s_grid = np.linspace(0.0, 1.0, 101)
    ns_curves = {}
    for k in range(1, 6):
        vals = ns5_scalar(s_grid, steps=k)
        ns_curves[str(k)] = [round(float(x), 4) for x in vals]
    # Check contraction band on [0.05, 1.0] after 5 steps.
    s_active = np.linspace(0.05, 1.0, 191)
    y5 = ns5_scalar(s_active, steps=5)
    assert y5.min() > 0.65 and y5.max() < 1.25

    # 2. Matrix 64x48 with 100:1 singular-value decay: compare exact SVD polar factor vs NS5.
    torch.manual_seed(7)
    u, _ = torch.linalg.qr(torch.randn(64, 48))
    v, _ = torch.linalg.qr(torch.randn(48, 48))
    sv_in = torch.logspace(0.0, -2.0, 48)
    G = u @ torch.diag(sv_in) @ v.T
    O_ns = ex.newton_schulz_5(G, steps=5)
    sv_ns = torch.linalg.svdvals(O_ns)
    polar_exact = u @ v.T
    # Measure orthogonality residual ||O^T O - I||_F / sqrt(48) and alignment with polar factor.
    gram_err_exact = torch.norm(polar_exact.T @ polar_exact - torch.eye(48)).item() / math.sqrt(48)
    gram_err_ns = torch.norm(O_ns.T @ O_ns - torch.eye(48)).item() / math.sqrt(48)
    cos_align = (torch.sum(O_ns * polar_exact) / (torch.norm(O_ns) * torch.norm(polar_exact))).item()
    assert gram_err_exact < 1e-5
    assert cos_align > 0.94

    # 3. Also test the exact Frobenius-normalized spectrum (sv_in / ||G||_F) so scalar curve matches matrix!
    g_norm = G.norm().item()
    sv_scaled = (sv_in / g_norm).numpy()
    sv_pred = ns5_scalar(sv_scaled, steps=5)
    sv_diff = float(np.max(np.abs(np.sort(sv_pred)[::-1] - sv_ns.numpy())))
    assert sv_diff < 1e-4, f"scalar vs matrix NS5 mismatch: {sv_diff}"

    # 4. Tiny PyTorch ill-conditioned linear-MLP comparison (CPU, deterministic, < 1 s).
    # Minimize ||W X - Y||_F^2 where X has condition number 50 (anisotropic Hessian!).
    torch.manual_seed(42)
    d_in, d_h, d_out, n_pts = 32, 32, 32, 128
    # Construct anisotropic input covariance.
    q_x, _ = torch.linalg.qr(torch.randn(d_in, d_in))
    eigs_x = torch.logspace(0.0, -1.7, d_in)  # ~50x spread
    X = torch.randn(n_pts, d_in) @ torch.diag(eigs_x) @ q_x.T
    W_true = torch.randn(d_out, d_in) * 0.25
    Y = X @ W_true.T

    def run_opt(kind: str, peak_lr: float, steps: int = 80) -> list[float]:
        torch.manual_seed(123)
        W = nn.Parameter(torch.randn(d_out, d_in) * 0.05)
        m = torch.zeros_like(W)
        vv = torch.zeros_like(W)
        buf = torch.zeros_like(W)
        losses = []
        for t in range(1, steps + 1):
            lr = ex.lr_at_step(t - 1, steps, peak_lr, "wsd", warmup_steps=0, decay_frac=0.25)
            pred = X @ W.T
            loss = ((pred - Y) ** 2).mean()
            losses.append(float(loss.item()))
            loss.backward()
            with torch.no_grad():
                g = W.grad
                if kind == "adamw":
                    ex.adamw_step(W, g, m, vv, step=t, lr=lr, wd=0.0)
                elif kind == "muon":
                    ex.muon_step(W, g, buf, lr=lr, momentum=0.90, nesterov=True, wd=0.0)
                elif kind == "sgd":
                    buf.mul_(0.90).add_(g)
                    W.add_(buf, alpha=-lr)
                W.grad.zero_()
        losses.append(float(((X @ W.T - Y) ** 2).mean().item()))
        return losses

    # Bracket each optimizer fairly across the same logarithmic LR grid under WSD-25% decay.
    lr_grid = [0.02, 0.05, 0.1, 0.2, 0.4, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0, 80.0]
    best_by = {}
    for kind in ("sgd", "adamw", "muon"):
        best_pair = None
        for cand_lr in lr_grid:
            curve = run_opt(kind, cand_lr)
            final = curve[-1]
            if not math.isfinite(final):
                continue
            if best_pair is None or final < best_pair[0]:
                best_pair = (final, cand_lr, curve)
        assert best_pair is not None
        best_by[kind] = {"final": best_pair[0], "lr": best_pair[1], "curve": best_pair[2]}

    l_sgd = best_by["sgd"]["curve"]
    l_adam = best_by["adamw"]["curve"]
    l_muon = best_by["muon"]["curve"]
    # Verify interior optimum (neither min nor max of grid) where applicable; assert real drop.
    for kind in ("sgd", "adamw", "muon"):
        assert best_by[kind]["final"] < l_sgd[0] * 0.01
        assert best_by[kind]["lr"] not in (lr_grid[0], lr_grid[-1]), f"{kind} hit grid edge {best_by[kind]['lr']}"

    # Same comparison at one shared LR, then the tuned ranking on 8 random problems.
    at_002 = {k: run_opt(k, 0.02)[-1] for k in ("sgd", "adamw", "muon")}
    assert at_002["adamw"] < at_002["muon"] < at_002["sgd"]
    X0, Y0, order_ok = X, Y, 0
    for sd in range(8):
        torch.manual_seed(1000 + sd)
        q_s, _ = torch.linalg.qr(torch.randn(d_in, d_in))
        X = torch.randn(n_pts, d_in) @ torch.diag(eigs_x) @ q_s.T
        Y = X @ (torch.randn(d_out, d_in) * 0.25).T
        fin = {}
        for k in ("sgd", "adamw", "muon"):
            finals = [run_opt(k, c)[-1] for c in lr_grid]
            fin[k] = min(f for f in finals if math.isfinite(f))
        order_ok += fin["muon"] < fin["sgd"] < fin["adamw"]
    X, Y = X0, Y0
    assert order_ok == 8, f"tuned order held on {order_ok}/8 problems"
    print(f"[muon_mlp] shared LR 0.02: SGD={at_002['sgd']:.1e}, AdamW={at_002['adamw']:.1e}, "
          f"Muon={at_002['muon']:.1e}; tuned order Muon < SGD < AdamW on {order_ok}/8 random problems")
    s_pk = float(s_grid[np.argmax(ns5_scalar(s_grid, steps=1))])
    print(f"[muon] one iteration peaks at s={s_pk:.2f} with p(s)={float(ns5_scalar(np.array([s_pk]), steps=1)[0]):.3f}")
    print(f"[muon] NS5 64x48 sv_in=[{sv_in.min():.4f}, {sv_in.max():.4f}] (scaled max={sv_scaled.max():.4f}) "
          f"-> sv_ns=[{sv_ns.min():.4f}, {sv_ns.max():.4f}], scalar_vs_mat_err={sv_diff:.2e}")
    print(f"[muon] gram_err_ns={gram_err_ns:.4f}, gram_err_exact={gram_err_exact:.2e}, cos_align_UVT={cos_align:.4f}")
    print(f"[muon_mlp] 80 steps cond~50 (WSD-25%, tuned grid): init={l_sgd[0]:.5f} -> "
          f"SGD(lr={best_by['sgd']['lr']:.2f})={best_by['sgd']['final']:.6f}, "
          f"AdamW(lr={best_by['adamw']['lr']:.2f})={best_by['adamw']['final']:.6f}, "
          f"Muon(lr={best_by['muon']['lr']:.2f})={best_by['muon']['final']:.6f}")

    return {
        "s_grid": [round(float(x), 3) for x in s_grid[::2]],
        "ns_curves": {k: [v[i] for i in range(0, len(v), 2)] for k, v in ns_curves.items()},
        "sv_in_norm": [round(float(x), 5) for x in sv_scaled],
        "sv_out_ns5": [round(float(x), 4) for x in sv_ns.numpy().tolist()],
        "sv_band": [round(float(y5.min()), 4), round(float(y5.max()), 4)],
        "gram_err_ns": round(gram_err_ns, 4),
        "cos_align": round(cos_align, 4),
        "mlp_steps": list(range(0, 81, 2)),
        "mlp_sgd": [round(l_sgd[i], 6) for i in range(0, 81, 2)],
        "mlp_adamw": [round(l_adam[i], 6) for i in range(0, 81, 2)],
        "mlp_muon": [round(l_muon[i], 6) for i in range(0, 81, 2)],
        "mlp_final": {
            "sgd": best_by["sgd"]["final"],
            "adamw": best_by["adamw"]["final"],
            "muon": best_by["muon"]["final"],
            "sgd_lr": best_by["sgd"]["lr"],
            "adamw_lr": best_by["adamw"]["lr"],
            "muon_lr": best_by["muon"]["lr"],
        },
    }


def check_schedules_and_ablations() -> dict:
    T, warmup = 30000, 2000
    kinds = [
        ("cosine", 0.0),
        ("multistep_80_10_10", 0.0),
        ("deepseek_v2", 0.0),
        ("deepseek_v3", 0.0),
        ("wsd_10", 0.10),
        ("wsd_20", 0.20),
    ]
    sample_steps = list(range(0, T + 1, 250))
    curves = {}
    integrals = {}
    for label, df in kinds:
        kind = "wsd" if label.startswith("wsd") else label
        vals = [ex.lr_at_step(s, T, 1.0, kind, warmup_steps=warmup, decay_frac=df) for s in sample_steps]
        curves[label] = [round(v, 4) for v in vals]
        mean_riemann = sum(ex.lr_at_step(s, T, 1.0, kind, warmup_steps=warmup, decay_frac=df) for s in range(T)) / T
        integrals[label] = round(mean_riemann, 4)

    # Analytical integral check for Cosine (floor r=0.1) and WSD-10% (floor 0).
    w_frac = warmup / T
    r_min = 0.10
    cos_exact = 0.5 * w_frac + (1.0 - w_frac) * 0.5 * (1.0 + r_min)
    wsd10_exact = 0.5 * w_frac + (0.90 - w_frac) * 1.0 + 0.10 * 0.5
    wsd20_exact = 0.5 * w_frac + (0.80 - w_frac) * 1.0 + 0.20 * 0.5
    assert abs(integrals["cosine"] - cos_exact) < 5e-4
    assert abs(integrals["wsd_10"] - wsd10_exact) < 5e-4
    assert abs(integrals["wsd_20"] - wsd20_exact) < 5e-4
    print(f"[schedules] T={T}, warmup={warmup}: mean LR/peak: "
          + ", ".join(f"{k}={v:.4f}" for k, v in integrals.items()))
    print(f"[schedules] analytical check: cos={cos_exact:.4f}, wsd10={wsd10_exact:.4f}, wsd20={wsd20_exact:.4f}")

    # Branching illustration (NOT Self-Check 2 numbers): checkpoints at 20B, 32B, 45B with 10% decay.
    br_ill = ex.wsd_branch_tokens([20.0, 32.0, 45.0], 0.10)
    assert abs(br_ill["wsd_total_b"] - (40.5 + 2.0 + 3.2 + 4.5)) < 1e-9
    print(f"[wsd_branch_demo] 20/32/45B (10%): WSD={br_ill['wsd_total_b']:.1f}B vs "
          f"Cosine={br_ill['cosine_total_b']:.1f}B (saved {br_ill['saved_pct']:.1f}%)")

    # Approximate values read visually from PNG plots pp. 85-88 (clearly flagged approximate).
    wsd_loss_approx = {
        "tokens_b": [5, 10, 15, 20, 25, 30, 35, 38, 41, 43, 45.5],
        "cosine":   [2.68, 2.48, 2.40, 2.34, 2.30, 2.26, 2.23, 2.22, 2.21, 2.20, 2.20],
        "wsd_10":   [2.68, 2.49, 2.41, 2.36, 2.33, 2.31, 2.29, 2.28, 2.26, 2.24, 2.20],
        "wsd_20":   [2.68, 2.48, 2.41, 2.36, 2.32, 2.30, 2.28, 2.26, 2.24, 2.21, 2.18],
    }
    wsd_evals_final = [
        {"name": "HellaSwag",  "cosine": 0.502, "wsd_10": 0.509, "wsd_20": 0.510},
        {"name": "MMLU",       "cosine": 0.335, "wsd_10": 0.338, "wsd_20": 0.345},
        {"name": "ARC",        "cosine": 0.478, "wsd_10": 0.478, "wsd_20": 0.486},
        {"name": "PIQA",       "cosine": 0.708, "wsd_10": 0.702, "wsd_20": 0.716},
        {"name": "OpenBookQA", "cosine": 0.313, "wsd_10": 0.328, "wsd_20": 0.332},
        {"name": "WinoGrande", "cosine": 0.506, "wsd_10": 0.507, "wsd_20": 0.514},
    ]
    lr_sweep_approx = {
        "tokens_b": [0.5, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45],
        "lr_1e4": [6.8, 4.4, 3.3, 2.75, 2.55, 2.45, 2.40, 2.36, 2.34, 2.32, 2.30],
        "lr_5e4": [5.8, 3.4, 2.8, 2.52, 2.40, 2.33, 2.28, 2.24, 2.21, 2.19, 2.18],
        "lr_5e3": [5.0, 3.0, 2.75, 2.50, 2.42, 2.36, 2.32, 2.29, 2.27, None, None],
        "lr_5e2": [7.5, 8.6, 8.5, 8.3, 8.2, 8.15, 8.1, 8.08, 8.06, 8.1, 8.3],
    }
    lr_sweep_hs_approx = [
        {"label": "1e-4", "final": 0.430, "end_b": 45, "note": "too slow"},
        {"label": "5e-4", "final": 0.494, "end_b": 45, "note": "baseline"},
        {"label": "5e-3", "final": 0.461, "end_b": 35, "note": "ends ~35B"},
        {"label": "5e-2", "final": 0.258, "end_b": 45, "note": "diverged"},
    ]
    return {
        "T": T,
        "warmup": warmup,
        "steps": sample_steps,
        "curves": curves,
        "integrals": integrals,
        "branch_demo": br_ill,
        "wsd_loss_approx": wsd_loss_approx,
        "wsd_evals_final_approx": wsd_evals_final,
        "lr_sweep_approx": lr_sweep_approx,
        "lr_sweep_hs_approx": lr_sweep_hs_approx,
    }


def check_batch_size_and_pareto() -> dict:
    rows = ex.simulate_batch_variance(batch_sizes=(1, 4, 16, 64), n_draws=8000, lr0=0.01, seed=42)
    base_dw = rows[0]["dw_trace_sqrt"]
    for r in rows:
        rel_grad = abs(r["grad_trace_emp"] - r["grad_trace_th"]) / r["grad_trace_th"]
        assert rel_grad < 0.04, f"B={r['B']} grad trace rel err {rel_grad}"
        # sqrt(k) keeps update variance flat across 64x batch scaling.
        rel_dw = abs(r["dw_trace_sqrt"] - base_dw) / base_dw
        assert rel_dw < 0.06, f"B={r['B']} sqrt-LR dw variance drifted {rel_dw}"
    print("[batch_var] rows:")
    for r in rows:
        print(f"  B={r['B']:2d} k={r['k']:2.0f}: grad_tr emp={r['grad_trace_emp']:.4f} "
              f"(th={r['grad_trace_th']:.4f}), dw_tr const={r['dw_trace_const']:.6f}, "
              f"sqrt={r['dw_trace_sqrt']:.6f}, lin={r['dw_trace_lin']:.6f}")

    # Sample cloud for Scene 7 (2D covariance visualization: 80 points for B=1, 4, 16, 64).
    rng = np.random.default_rng(101)
    true_g = np.array([1.2, -0.6])
    cov = np.array([[2.5, 0.9], [0.9, 1.5]])
    chol = np.linalg.cholesky(cov)
    clouds = {}
    for B in (1, 4, 16, 64):
        z = rng.standard_normal((70, B, 2))
        gbar = true_g + (z @ chol.T).mean(axis=1)
        clouds[str(B)] = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in gbar]

    # Ellipse eigen-decomposition of Sigma for exact 1-sigma contours.
    eigvals, eigvecs = np.linalg.eigh(cov)
    angle = float(math.atan2(eigvecs[1, 1], eigvecs[0, 1]))
    rx, ry = float(math.sqrt(eigvals[1])), float(math.sqrt(eigvals[0]))

    # McCandlish et al. (2018) Pareto curve normalized by (S_min, E_min) with B_crit = 1.0:
    # S / S_min = 1 + B_crit / B  (small B -> many steps),
    # E / E_min = 1 + B / B_crit  (large B -> many wasted examples).
    b_ratios = [float(10 ** x) for x in np.linspace(-1.5, 1.5, 61)]
    pareto_s = [round(1.0 + 1.0 / br, 4) for br in b_ratios]
    pareto_e = [round(1.0 + br, 4) for br in b_ratios]
    return {
        "rows": rows,
        "true_g": [1.2, -0.6],
        "cov": [[2.5, 0.9], [0.9, 1.5]],
        "ellipse": {"rx": round(rx, 4), "ry": round(ry, 4), "angle": round(angle, 4)},
        "clouds": clouds,
        "pareto": {
            "b_over_bcrit": [round(x, 4) for x in b_ratios],
            "steps_norm": pareto_s,
            "tokens_norm": pareto_e,
        },
        "milestones": [
            {"name": "SmolLM3 3B", "batch_m": 2.36, "note": "constant (2M-4M tested)"},
            {"name": "DeepSeek-V3 (early)", "batch_m": 12.6, "note": "first ~469B tokens"},
            {"name": "DeepSeek-V3 (late)", "batch_m": 62.9, "note": "after ~469B tokens"},
            {"name": "MiniMax-01 (final)", "batch_m": 128.0, "note": "LR held fixed"},
        ],
    }


def check_scaling_and_lifecycle() -> dict:
    # 1. Synthetic log-log scaling-law fit at the exact FLOP budgets listed on p. 91.
    # Clearly labeled synthetic illustration because the DeepSeek plot is absent from p. 91 PDF.
    C_pts = np.array([1e17, 5e17, 1e18, 5e18, 1e19, 2e19])
    rng = np.random.default_rng(2025)
    # Power-law exponents chosen purely for illustration (not attributed to DeepSeek's missing plot).
    true_lr_exp, true_bs_exp = -0.15, 0.30
    lr_pts = 0.08 * (C_pts / 1e17) ** true_lr_exp * np.exp(rng.normal(0.0, 0.04, len(C_pts)))
    bs_pts = 32768.0 * (C_pts / 1e17) ** true_bs_exp * np.exp(rng.normal(0.0, 0.04, len(C_pts)))
    logC = np.log10(C_pts)
    m_lr, b_lr = np.polyfit(logC, np.log10(lr_pts), 1)
    m_bs, b_bs = np.polyfit(logC, np.log10(bs_pts), 1)
    r2_lr = 1.0 - np.sum((np.log10(lr_pts) - (m_lr * logC + b_lr)) ** 2) / np.sum((np.log10(lr_pts) - np.mean(np.log10(lr_pts))) ** 2)
    r2_bs = 1.0 - np.sum((np.log10(bs_pts) - (m_bs * logC + b_bs)) ** 2) / np.sum((np.log10(bs_pts) - np.mean(np.log10(bs_pts))) ** 2)
    assert r2_lr > 0.90 and r2_bs > 0.96
    print(f"[synthetic_loglog] p.91 budgets (illustrative, missing PDF fig): "
          f"LR slope={m_lr:.3f} (R2={r2_lr:.4f}), BS slope={m_bs:.3f} (R2={r2_bs:.4f})")

    # 2. Published model positions & SmolLM3 H100 sizing reconciliation (p. 94 vs p. 199).
    models = [
        {"name": "GPT-3 (Kaplan era)", "N_b": 175.0, "D_t": 0.30, "ratio": round(0.30e12 / 175e9, 2), "C": ex.training_flops(175e9, 0.30e12)},
        {"name": "Chinchilla-175B",    "N_b": 175.0, "D_t": 3.70, "ratio": round(3.70e12 / 175e9, 2), "C": ex.training_flops(175e9, 3.70e12)},
        {"name": "SmolLM3 3B",         "N_b": 3.0,   "D_t": 11.0, "ratio": round(11.0e12 / 3e9, 1),   "C": ex.training_flops(3e9, 11e12)},
        {"name": "Qwen3 4B (claimed)", "N_b": 4.0,   "D_t": 36.0, "ratio": round(36.0e12 / 4e9, 1),   "C": ex.training_flops(4e9, 36e12)},
    ]
    for md in models:
        md["L_pred"] = round(ex.chinchilla_loss(md["N_b"] * 1e9, md["D_t"] * 1e12), 4)
        md["C_sci"] = f"{md['C']:.2e}"
    c_smol = ex.training_flops(3e9, 11e12)
    assert abs(c_smol - 1.98e23) < 1e18
    sec_per_day = 86400.0
    days_989 = c_smol / (384 * 989e12 * 0.30 * sec_per_day)
    days_720 = c_smol / (384 * 720e12 * 0.30 * sec_per_day)
    gpus_720_4wk = c_smol / (720e12 * 0.30 * 28 * sec_per_day)
    print(f"[sizing] SmolLM3 3B x 11T: C={c_smol:.3e} FLOPs, D/N={11e12/3e9:.1f} ({(11e12/3e9)/20:.1f}x Chinchilla)")
    print(f"[sizing] 384 H100 @30% MFU: 989 TFLOPS peak -> {days_989:.2f} d; 720 TFLOPS (p.199) -> {days_720:.2f} d ({gpus_720_4wk:.1f} GPUs for 28 d)")

    # 3. SmolLM3 iso-loss Chinchilla baseline & lifecycle crossover across inference demand I.
    l_smol = ex.chinchilla_loss(3e9, 11e12)
    n_ch_s, d_ch_s = ex.solve_chinchilla_for_loss(l_smol, ratio=20.0)
    c_ch_s = ex.training_flops(n_ch_s, d_ch_s)
    # Break-even I* where 6*3B*11T + 2*3B*I* = 6*Nch*Dch + 2*Nch*I*
    i_cross_smol = 3.0 * (3e9 * 11e12 - n_ch_s * d_ch_s) / (n_ch_s - 3e9)
    # Also compute exact compute-optimal (N, D) minimizing Approach 3 L(N, D) for fixed C = 6ND
    # (note: rounded Approach 3 alpha=0.34 > beta=0.28 yields D/N > 20, unlike the 20N heuristic).
    gap_sm = l_smol - ex.CHIN_E
    best_a3 = None
    for f in np.linspace(0.05, 0.95, 4000):
        nv = (ex.CHIN_A / (f * gap_sm)) ** (1.0 / ex.CHIN_ALPHA)
        dv = (ex.CHIN_B / ((1.0 - f) * gap_sm)) ** (1.0 / ex.CHIN_BETA)
        cv = ex.training_flops(nv, dv)
        if best_a3 is None or cv < best_a3[0]:
            best_a3 = (cv, nv, dv)
    c_a3_s, n_a3_s, d_a3_s = best_a3
    i_cross_a3 = 3.0 * (3e9 * 11e12 - n_a3_s * d_a3_s) / (n_a3_s - 3e9)
    print(f"[lifecycle_smol] L_pred={l_smol:.4f}; 20N rule eq-loss: N={n_ch_s/1e9:.2f}B, D={d_ch_s/1e9:.1f}B "
          f"(C={c_ch_s:.2e} vs SmolLM3 {c_smol:.2e}, {c_smol/c_ch_s:.2f}x train FLOPs), I*_20N={i_cross_smol/1e12:.1f}T")
    print(f"[lifecycle_smol] Approach-3 min-C eq-loss: N={n_a3_s/1e9:.2f}B, D={d_a3_s/1e9:.1f}B "
          f"(D/N={d_a3_s/n_a3_s:.1f}, C={c_a3_s:.2e}, I*_A3={i_cross_a3/1e12:.1f}T)")

    # Verify Hoffmann et al. (2022) Approach 3 optimal D/N at C = 1e22, 1e23, 1e24.
    chin_curve = []
    for log_c in [20, 21, 22, 23, 24, 25]:
        C = 10.0 ** log_c
        # Minimize L(N, C/(6N)) over N.
        ns = np.logspace(np.log10(1e7), np.log10(1e12), 4000)
        ds = C / (6.0 * ns)
        ls = ex.chinchilla_loss(ns, ds)
        idx = int(np.argmin(ls))
        chin_curve.append({
            "C": C, "N_b": float(ns[idx] / 1e9), "D_t": float(ds[idx] / 1e12),
            "ratio": round(float(ds[idx] / ns[idx]), 2), "L": round(float(ls[idx]), 4),
        })
    print("[hoffmann_opt] " + ", ".join(f"1e{int(math.log10(c['C']))}: D/N={c['ratio']:.1f}" for c in chin_curve))

    # Iso-loss curve points for SmolLM3 L_pred (for Scene 9).
    gap = l_smol - ex.CHIN_E
    iso_pts = []
    for f in np.linspace(0.08, 0.92, 35):
        n_v = (ex.CHIN_A / (f * gap)) ** (1.0 / ex.CHIN_ALPHA)
        d_v = (ex.CHIN_B / ((1.0 - f) * gap)) ** (1.0 / ex.CHIN_BETA)
        if 0.5e9 <= n_v <= 200e9 and 1e10 <= d_v <= 100e12:
            iso_pts.append([round(n_v / 1e9, 3), round(d_v / 1e12, 4)])

    return {
        "synthetic_sweep": {
            "C": [float(x) for x in C_pts],
            "lr": [round(float(x), 5) for x in lr_pts],
            "bs": [int(round(float(x))) for x in bs_pts],
            "m_lr": round(float(m_lr), 4),
            "b_lr": round(float(b_lr), 4),
            "r2_lr": round(float(r2_lr), 4),
            "m_bs": round(float(m_bs), 4),
            "b_bs": round(float(b_bs), 4),
            "r2_bs": round(float(r2_bs), 4),
        },
        "models": models,
        "sizing": {
            "c_smol": c_smol,
            "days_989": round(days_989, 2),
            "days_720": round(days_720, 2),
            "gpus_720_4wk": round(gpus_720_4wk, 1),
            "l_smol": round(l_smol, 4),
            "n_ch_smol_b": round(n_ch_s / 1e9, 2),
            "d_ch_smol_t": round(d_ch_s / 1e12, 3),
            "c_ch_smol": c_ch_s,
            "i_cross_smol_t": round(i_cross_smol / 1e12, 2),
            "n_a3_smol_b": round(n_a3_s / 1e9, 2),
            "d_a3_smol_t": round(d_a3_s / 1e12, 3),
            "c_a3_smol": c_a3_s,
            "a3_ratio_smol": round(d_a3_s / n_a3_s, 1),
            "i_cross_a3_t": round(i_cross_a3 / 1e12, 2),
        },
        "hoffmann": {
            "E": ex.CHIN_E, "A": ex.CHIN_A, "alpha": ex.CHIN_ALPHA,
            "B": ex.CHIN_B, "beta": ex.CHIN_BETA,
        },
        "chin_curve": chin_curve,
        "iso_smol_pts": iso_pts,
    }


def check_self_checks() -> dict:
    # Self-Check 1: Muon polar factor + NS-5 one-step on B = [[6, -4], [8, 3]], plus AdamW vs coupled L2.
    B_mat = np.array([[6.0, -4.0], [8.0, 3.0]])
    btb = B_mat.T @ B_mat
    assert np.allclose(btb, np.array([[100.0, 0.0], [0.0, 25.0]]))
    U, S, Vt = np.linalg.svd(B_mat)
    polar_svd = U @ Vt
    # Closed-form polar factor: [[3/5, -4/5], [4/5, 3/5]].
    polar_exact = np.array([[0.6, -0.8], [0.8, 0.6]])
    assert np.allclose(polar_svd, polar_exact, atol=1e-12)
    frob = float(np.linalg.norm(B_mat, "fro"))
    assert abs(frob - math.sqrt(125.0)) < 1e-12
    s1_0, s2_0 = 10.0 / frob, 5.0 / frob
    s1_1 = float(ns5_scalar(np.array([s1_0]), steps=1)[0])
    s2_1 = float(ns5_scalar(np.array([s2_0]), steps=1)[0])
    # Cross-check with PyTorch matrix iteration (steps=1). Sorted because p(s) is non-monotone on [0, 1].
    X1 = ex.newton_schulz_5(torch.tensor(B_mat, dtype=torch.float32), steps=1).numpy()
    sv_x1 = np.linalg.svd(X1, compute_uv=False)
    sv_exp = np.sort([s1_1, s2_1])[::-1]
    assert np.allclose(sv_x1, sv_exp, atol=1e-4), f"NS5 sv mismatch: {sv_x1} vs {sv_exp}"
    assert s2_1 > s1_1, "expected singular-value order flip after step 1"
    # Part (b): opposite-sign case theta=3.0, g=-0.02, lr=5e-4, wd=0.2 (distinct from Scene 2!)
    th1, g1, lr1, wd1, eps1 = 3.0, -0.02, 5e-4, 0.2, 1e-8
    dw_adamw = -lr1 * wd1 * th1 - lr1 * (g1 / (abs(g1) + eps1))
    dw_coupled = -lr1 * ((g1 + wd1 * th1) / (abs(g1 + wd1 * th1) + eps1))
    p_chk = torch.tensor([th1], dtype=torch.float64)
    ex.adamw_step(p_chk, torch.tensor([g1], dtype=torch.float64),
                  torch.zeros_like(p_chk), torch.zeros_like(p_chk), step=1, lr=lr1, wd=wd1, eps=eps1)
    res_ex1b = abs((p_chk.item() - th1) - dw_adamw)
    assert res_ex1b < 1e-12
    print(f"[ex1] ||B||_F={frob:.4f}, s0=({s1_0:.4f}, {s2_0:.4f}) -> 1-step NS5=({s1_1:.4f}, {s2_1:.4f}); "
          f"ratio 2.00 -> {s1_1/s2_1:.3f}; dw_adamw={dw_adamw:.6f} (res={res_ex1b:.2e}), dw_coupled={dw_coupled:.6f}")

    # Self-Check 2: WSD branch savings (200B, 350B, 500B, 15% decay) & sqrt(k) LR scaling (k=9).
    br = ex.wsd_branch_tokens([200.0, 350.0, 500.0], 0.15)
    assert abs(br["wsd_total_b"] - 582.5) < 1e-9
    assert abs(br["cosine_total_b"] - 1050.0) < 1e-9
    b0, eta0, tr_sig, k = 512e3, 2.0e-4, 4.0, 9.0
    eta_const = eta0
    eta_sqrt = eta0 * math.sqrt(k)
    eta_lin = eta0 * k
    b1 = b0 * k
    var_0 = (eta0 ** 2) * tr_sig / b0
    var_const = (eta_const ** 2) * tr_sig / b1
    var_sqrt = (eta_sqrt ** 2) * tr_sig / b1
    var_lin = (eta_lin ** 2) * tr_sig / b1
    assert abs(var_sqrt - var_0) / var_0 < 1e-12
    # Mean LR over 20,000 steps with 1,000 warmup steps (Cosine floor 0.10 vs WSD-15% floor 0.00).
    # Distinct from Scene 4's 30k / 2k / WSD-10% table so zero overlap above the fold.
    mean_cos = 0.5 * (1000 / 20000) + (19000 / 20000) * 0.5 * 1.1
    mean_wsd15 = 0.5 * (1000 / 20000) + (16000 / 20000) * 1.0 + (3000 / 20000) * 0.5
    mean_cos_r = sum(ex.lr_at_step(s, 20000, 1.0, "cosine", warmup_steps=1000, min_ratio=0.10) for s in range(20000)) / 20000
    mean_wsd15_r = sum(ex.lr_at_step(s, 20000, 1.0, "wsd", warmup_steps=1000, decay_frac=0.15) for s in range(20000)) / 20000
    assert abs(mean_cos - mean_cos_r) < 5e-4 and abs(mean_wsd15 - mean_wsd15_r) < 5e-4
    print(f"[ex2] WSD 200/350/500B (15%): trunk={br['trunk_b']:.1f}B + decays={br['decays_b']:.1f}B = "
          f"{br['wsd_total_b']:.1f}B vs Cosine={br['cosine_total_b']:.1f}B (saved {br['saved_pct']:.2f}%)")
    print(f"[ex2] 20k/1k mean_lr/peak: cos={mean_cos:.4f}, wsd15={mean_wsd15:.4f} (ratio={mean_wsd15/mean_cos:.3f}); "
          f"k=9: eta_sqrt={eta_sqrt:.2e}, eta_lin={eta_lin:.2e}, var_ratios=({var_const/var_0:.3f}, {var_sqrt/var_0:.3f}, {var_lin/var_0:.3f})")

    # Self-Check 3: 2B x 8T FLOPs & 256 H100s; 1B x 2T vs Chinchilla eq-loss lifecycle crossover I*.
    c_2b8t = ex.training_flops(2e9, 8e12)
    assert abs(c_2b8t - 9.6e22) < 1e16
    days_256_989 = c_2b8t / (256 * 989e12 * 0.32 * 86400.0)
    days_256_720 = c_2b8t / (256 * 720e12 * 0.30 * 86400.0)
    l_star = ex.chinchilla_loss(1e9, 2e12)
    n_eq, d_eq = ex.solve_chinchilla_for_loss(l_star, ratio=20.0)
    assert abs(ex.chinchilla_loss(n_eq, d_eq) - l_star) < 1e-8
    c_over = ex.training_flops(1e9, 2e12)
    c_eq = ex.training_flops(n_eq, d_eq)
    i_star = 3.0 * (1e9 * 2e12 - n_eq * d_eq) / (n_eq - 1e9)
    # Cross-check exact equality at I*.
    tot_1 = ex.lifecycle_flops(1e9, 2e12, i_star)
    tot_2 = ex.lifecycle_flops(n_eq, d_eq, i_star)
    assert abs(tot_1 - tot_2) / tot_1 < 1e-10
    print(f"[ex3] 2B x 8T: C={c_2b8t:.2e} FLOPs, D/N={8e12/2e9:.0f} ({(8e12/2e9)/20:.0f}x Chinchilla), "
          f"256 H100s: 989TF@32%={days_256_989:.2f} d, 720TF@30%={days_256_720:.2f} d")
    print(f"[ex3] 1B x 2T: L*={l_star:.4f}, eq-loss Chinchilla: N={n_eq/1e9:.2f}B, D={d_eq/1e9:.1f}B, "
          f"C_over={c_over:.3e} vs C_eq={c_eq:.3e} ({c_over/c_eq:.2f}x), I*={i_star/1e12:.2f}T tokens")

    return {
        "ex1": {
            "frob": round(frob, 4), "s0": [round(s1_0, 4), round(s2_0, 4)],
            "s1": [round(s1_1, 4), round(s2_1, 4)],
            "dw_adamw": dw_adamw, "dw_coupled": dw_coupled,
        },
        "ex2": {
            "branch": br, "mean_cos": round(mean_cos, 4), "mean_wsd15": round(mean_wsd15, 4),
            "eta_sqrt": eta_sqrt, "eta_lin": eta_lin,
        },
        "ex3": {
            "c_2b8t": c_2b8t, "days_256_989": round(days_256_989, 2), "days_256_720": round(days_256_720, 2),
            "l_star": round(l_star, 4), "n_eq_b": round(n_eq / 1e9, 2), "d_eq_b": round(d_eq / 1e9, 1),
            "c_over": c_over, "c_eq": c_eq, "i_star_t": round(i_star / 1e12, 2),
        },
    }


def main() -> None:
    print("=== The Smol Training Playbook Ch 4 Checks (Apple M3 Max arm64 CPU) ===")
    adamw = check_adamw_vs_coupled()
    muon = check_muon_and_mlp()
    sched = check_schedules_and_ablations()
    batch = check_batch_size_and_pareto()
    scale = check_scaling_and_lifecycle()
    sc = check_self_checks()

    payload = {
        "adamw": adamw,
        "muon": muon,
        "schedules": sched,
        "batch": batch,
        "scaling": scale,
        "self_checks_meta": {
            "note": "Exact self-check answers live in checks/ch04_checks.py stdout and inside folded HTML answers."
        },
    }
    # Assert no NaN or Inf anywhere in serialized payload.
    text = json.dumps(payload, allow_nan=False, indent=2)
    out_path = ROOT / "assets" / "ch04-data.js"
    out_path.write_text(
        "/* Generated by checks/ch04_checks.py: do not edit by hand. */\n"
        f"window.CH04 = {text};\n",
        encoding="utf-8",
    )
    print(f"[wrote] {out_path.relative_to(ROOT.parents[1])} ({len(text)} bytes)")
    print("ALL CH04 CHECKS PASSED")
    # Keep sc referenced so linters stay happy.
    assert "ex1" in sc and "ex2" in sc and "ex3" in sc


if __name__ == "__main__":
    main()
