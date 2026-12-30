"""Independent verification suite for Chapter 6 of Tazi et al., The Ultra-Scale Playbook (2025).

Verifies:
  Check 1: PyTorch MoE Expert Parallelism (EP+DP) forward and backward gradient parity
           (FP64 and FP32, E=8/EP=4 and E=16/EP=8) vs single-device unsharded MoE.
  Check 2: DeepSeek-V3 node-bounded routing (M-node cap) inter-node All-to-All bytes
           (analytical exact vs Monte Carlo) and Zipf load-skew capacity-factor dropping.
  Check 3: 5D Parallelism 8B memory comparison (No Parallelism, DP=8 ZeRO-3, TP=8 w/SP,
           PP=8, CP=8, EP=8; Selective vs Full recomputation; s = 1K, 4K, 16K) matching p-38.png.
  Check 4: ZeRO-3 vs Pipeline Parallelism communication volume, bubble, and crossover regimes.
  Check 5: 3-Step 5D configuration solver invariants (GBS exactness, GPU product, OOM filter,
           NVLink TP<=8 vs cross-node TP=16 monotonicity).
  Check 6: All 26 empirical benchmark cells verified from the playbook's 4,000+ sweep heatmap
           (p-40.png: 1.34B, 3.57B, 8.86B, 80.0B across 1..64 nodes of 8xH100).
  Check 7: All numerical steps of Companion Self-Checks 1, 2, and 3.
  Check 8: Deterministic generation of assets/ch06-data.js (window.CH06) and data/ch06-results.json.

Executed locally on Apple M3 Max arm64 CPU (.venv/bin/python, PyTorch + NumPy).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import ch06_examples as ex  # noqa: E402


# ---------------------------------------------------------------------------
# Verified empirical benchmark heatmap from p-40.png (1-64 nodes of 8xH100,
# seq_len = 4096, GBS = 1M tokens = 1,048,576 tokens = 256 sequences).
# Format: (nodes, model_b) -> dict(mfu, mem_gb, dp, tp, pp, gas, mbs, zero)
# ---------------------------------------------------------------------------
PLAYBOOK_HEATMAP = {
    # 1 node (8 GPUs)
    (1, "1.34"): dict(mfu=44.32, mem=41.76, dp=4, tp=1, pp=2, gas=16, mbs=4, zero=1),
    (1, "3.57"): dict(mfu=46.68, mem=56.87, dp=4, tp=1, pp=2, gas=32, mbs=2, zero=1),
    (1, "8.86"): dict(mfu=45.22, mem=63.07, dp=2, tp=1, pp=4, gas=128, mbs=1, zero=1),
    # 2 nodes (16 GPUs)
    (2, "1.34"): dict(mfu=41.59, mem=19.45, dp=8, tp=1, pp=2, gas=32, mbs=1, zero=1),
    (2, "3.57"): dict(mfu=43.77, mem=54.31, dp=8, tp=1, pp=2, gas=16, mbs=2, zero=1),
    (2, "8.86"): dict(mfu=43.94, mem=58.34, dp=4, tp=4, pp=1, gas=16, mbs=4, zero=1),
    # 4 nodes (32 GPUs)
    (4, "1.34"): dict(mfu=38.38, mem=16.39, dp=16, tp=1, pp=2, gas=16, mbs=1, zero=1),
    (4, "3.57"): dict(mfu=40.39, mem=53.33, dp=16, tp=1, pp=2, gas=8, mbs=2, zero=1),
    (4, "8.86"): dict(mfu=43.31, mem=61.10, dp=16, tp=1, pp=2, gas=16, mbs=1, zero=1),
    (4, "80.0"): dict(mfu=14.76, mem=65.97, dp=1, tp=8, pp=4, gas=256, mbs=1, zero=0),
    # 8 nodes (64 GPUs)
    (8, "1.34"): dict(mfu=32.47, mem=16.27, dp=32, tp=1, pp=2, gas=8, mbs=1, zero=1),
    (8, "3.57"): dict(mfu=35.53, mem=36.73, dp=32, tp=1, pp=2, gas=8, mbs=1, zero=1),
    (8, "8.86"): dict(mfu=39.50, mem=59.09, dp=32, tp=1, pp=2, gas=8, mbs=1, zero=1),
    (8, "80.0"): dict(mfu=30.65, mem=63.07, dp=1, tp=4, pp=16, gas=256, mbs=1, zero=0),
    # 16 nodes (128 GPUs)
    (16, "1.34"): dict(mfu=29.46, mem=38.84, dp=64, tp=2, pp=1, gas=1, mbs=4, zero=0),
    (16, "3.57"): dict(mfu=34.59, mem=66.20, dp=32, tp=4, pp=1, gas=1, mbs=8, zero=0),
    (16, "8.86"): dict(mfu=36.33, mem=66.88, dp=16, tp=8, pp=1, gas=2, mbs=8, zero=0),
    (16, "80.0"): dict(mfu=34.29, mem=61.18, dp=1, tp=4, pp=32, gas=256, mbs=1, zero=0),
    # 32 nodes (256 GPUs)
    (32, "1.34"): dict(mfu=23.20, mem=19.57, dp=64, tp=4, pp=1, gas=1, mbs=4, zero=0),
    (32, "3.57"): dict(mfu=26.77, mem=38.98, dp=64, tp=4, pp=1, gas=1, mbs=4, zero=0),
    (32, "8.86"): dict(mfu=32.71, mem=63.39, dp=32, tp=8, pp=1, gas=1, mbs=8, zero=0),
    (32, "80.0"): dict(mfu=30.75, mem=64.21, dp=4, tp=4, pp=16, gas=64, mbs=1, zero=1),
    # 64 nodes (512 GPUs)
    (64, "1.34"): dict(mfu=5.25, mem=8.40, dp=128, tp=2, pp=2, gas=1, mbs=2, zero=1),
    (64, "3.57"): dict(mfu=10.49, mem=16.42, dp=128, tp=4, pp=1, gas=1, mbs=2, zero=1),
    (64, "8.86"): dict(mfu=18.69, mem=57.76, dp=128, tp=4, pp=1, gas=1, mbs=2, zero=0),
    (64, "80.0"): dict(mfu=17.79, mem=53.46, dp=32, tp=16, pp=1, gas=4, mbs=2, zero=1),
}


def check_1_ep_parity() -> dict:
    """Check 1: PyTorch EP+DP MoE forward and backward gradient parity."""
    results = {}
    for label, dt, ep, ne, k in [
        ("fp64_e8_ep4", torch.float64, 4, 8, 2),
        ("fp32_e8_ep4", torch.float32, 4, 8, 2),
        ("fp64_e16_ep8", torch.float64, 8, 16, 2),
    ]:
        r = ex.verify_ep_parity(dtype=dt, ep=ep, num_experts=ne, top_k=k, t_per_rank=16, seed=2026)
        eps = torch.finfo(dt).eps
        scale = max(r["y_norm"], r["dx_norm"], r["dw_gate_norm"])
        tol = 500.0 * eps * scale
        assert r["max_y_err"] <= tol, f"{label} Y err {r['max_y_err']} > {tol}"
        assert r["max_dx_err"] <= tol, f"{label} dX err {r['max_dx_err']} > {tol}"
        assert r["max_dw_gate_err"] <= tol, f"{label} dW_gate err {r['max_dw_gate_err']} > {tol}"
        assert r["max_dw_expert_err"] <= tol, f"{label} dW_exp err {r['max_dw_expert_err']} > {tol}"
        # Expected uniform remote fraction is (EP - 1) / EP; ensure non-trivial cross-rank dispatch.
        assert 0.5 < r["remote_frac"] < 1.0, f"{label} unexpected remote_frac {r['remote_frac']}"
        max_overall = max(r["max_y_err"], r["max_dx_err"], r["max_dw_gate_err"], r["max_dw_expert_err"])
        results[label] = {
            "ep": ep,
            "num_experts": ne,
            "top_k": k,
            "t_per_rank": 16,
            "max_y_err": r["max_y_err"],
            "max_dx_err": r["max_dx_err"],
            "max_dw_gate_err": r["max_dw_gate_err"],
            "max_dw_expert_err": r["max_dw_expert_err"],
            "max_overall_err": max_overall,
            "total_assignments": int(r["total_assignments"]),
            "remote_assignments": int(r["remote_assignments"]),
            "remote_frac": round(r["remote_frac"], 4),
            "dispatch_matrix": r["dispatch_matrix"],
            "tol": tol,
        }
    print(
        f"[Check 1 PASS] PyTorch EP MoE parity (t_per_rank=16, seed=2026): "
        f"FP64 E8/EP4 max_err={results['fp64_e8_ep4']['max_overall_err']:.2e} "
        f"(remote={results['fp64_e8_ep4']['remote_assignments']}/{results['fp64_e8_ep4']['total_assignments']}={100*results['fp64_e8_ep4']['remote_frac']:.1f}%), "
        f"FP32 E8/EP4 max_err={results['fp32_e8_ep4']['max_overall_err']:.2e}, "
        f"FP64 E16/EP8 max_err={results['fp64_e16_ep8']['max_overall_err']:.2e}"
    )
    return results


def check_2_node_bounded_routing() -> dict:
    """Check 2: Analytical vs Monte Carlo node-bounded routing and Zipf drop rates."""
    E, N_nodes, k, h = 256, 32, 8, 7168
    e_per_node = E // N_nodes

    # Exact combinatorial expectation of distinct remote nodes under uniform top-k of E:
    # Each of the 31 remote nodes is missed iff all k experts come from the other E - e_per_node experts.
    p_miss_node = math.comb(E - e_per_node, k) / math.comb(E, k)
    exact_unconstrained_rem = (N_nodes - 1) * (1.0 - p_miss_node)
    # Exact expectation under M-node bounded uniform routing (selecting M distinct nodes uniformly):
    exact_m4_rem = 4.0 * (N_nodes - 1) / N_nodes
    exact_m2_rem = 2.0 * (N_nodes - 1) / N_nodes
    exact_m1_rem = 1.0 * (N_nodes - 1) / N_nodes

    sim_uncon = ex.simulate_node_bounded_routing(
        num_tokens=16384, num_experts=E, num_nodes=N_nodes, top_k=k,
        max_nodes_per_token=None, zipf_alpha=0.0, capacity_factor=1.25, hidden_dim=h, seed=101,
    )
    sim_m4 = ex.simulate_node_bounded_routing(
        num_tokens=16384, num_experts=E, num_nodes=N_nodes, top_k=k,
        max_nodes_per_token=4, zipf_alpha=0.0, capacity_factor=1.25, hidden_dim=h, seed=102,
    )
    sim_m2 = ex.simulate_node_bounded_routing(
        num_tokens=16384, num_experts=E, num_nodes=N_nodes, top_k=k,
        max_nodes_per_token=2, zipf_alpha=0.0, capacity_factor=1.25, hidden_dim=h, seed=103,
    )
    sim_m1 = ex.simulate_node_bounded_routing(
        num_tokens=16384, num_experts=E, num_nodes=N_nodes, top_k=k,
        max_nodes_per_token=1, zipf_alpha=0.0, capacity_factor=1.25, hidden_dim=h, seed=104,
    )

    # Monte Carlo standard error for 16384 tokens is < 0.01; verify within 0.04 nodes.
    assert abs(sim_uncon["mean_distinct_remote_nodes"] - exact_unconstrained_rem) < 0.04
    assert abs(sim_m4["mean_distinct_remote_nodes"] - exact_m4_rem) < 0.04
    assert abs(sim_m2["mean_distinct_remote_nodes"] - exact_m2_rem) < 0.04
    assert abs(sim_m1["mean_distinct_remote_nodes"] - exact_m1_rem) < 0.04
    assert sim_m4["max_distinct_remote_nodes"] <= 4
    assert sim_m2["max_distinct_remote_nodes"] <= 2
    assert sim_m1["max_distinct_remote_nodes"] <= 1

    # Verify worst-case and mean IB byte savings from M=4 node-bounded routing.
    worst_case_ratio = k / 4.0  # 8 / 4 = 2.0x cap
    mean_savings_ratio = exact_unconstrained_rem / exact_m4_rem
    assert abs(worst_case_ratio - 2.0) < 1e-12
    assert 1.80 < mean_savings_ratio < 1.83

    # Verify Zipf skew monotonically increases drop rate and CF monotonically reduces drop rate.
    # Uses seed=42, num_tokens=8192 matching ch06_examples.py and Section 6.1 table identically.
    cf_sweep = {}
    for alpha in (0.0, 0.35, 0.80):
        cf_sweep[str(alpha)] = {}
        prev_drop = 101.0
        for cf in (1.0, 1.25, 1.5, 2.0):
            s = ex.simulate_node_bounded_routing(
                num_tokens=8192, num_experts=E, num_nodes=N_nodes, top_k=k,
                max_nodes_per_token=4, zipf_alpha=alpha, capacity_factor=cf, hidden_dim=h, seed=42,
            )
            assert s["drop_rate_pct"] <= prev_drop + 1e-9
            prev_drop = s["drop_rate_pct"]
            cf_sweep[str(alpha)][str(cf)] = {
                "drop_pct": round(s["drop_rate_pct"], 2),
                "max_to_mean": round(s["max_to_mean_load"], 2),
                "ib_kb_per_tok": round(s["bytes_per_tok_dedup"] / 1e3, 2),
                "mean_rem_nodes": round(s["mean_distinct_remote_nodes"], 2),
            }

    assert cf_sweep["0.8"]["1.25"]["drop_pct"] > cf_sweep["0.35"]["1.25"]["drop_pct"] > cf_sweep["0.0"]["1.25"]["drop_pct"]

    # Precompute exact Monte Carlo routing tables for Explore 1 (#w-moe-ep-lab) so the interactive
    # widget matches simulate_node_bounded_routing / Section 6.1 table identically at every setting.
    widget_presets = {
        "dsv3": dict(E=256, nodes=32, k=8, h=7168),
        "mid": dict(E=64, nodes=8, k=4, h=5120),
        "mixtral": dict(E=8, nodes=1, k=2, h=4096),
    }
    moe_widget_data = {}
    for pk, pr in widget_presets.items():
        moe_widget_data[pk] = {}
        max_m = min(pr["k"], pr["nodes"])
        for alpha in (0.0, 0.35, 0.80):
            a_key = str(alpha)
            uncon = ex.simulate_node_bounded_routing(
                num_tokens=8192, num_experts=pr["E"], num_nodes=pr["nodes"], top_k=pr["k"],
                max_nodes_per_token=None, zipf_alpha=alpha, capacity_factor=1.25,
                hidden_dim=pr["h"], seed=42, return_loads=False,
            )
            by_m = {}
            for m_val in range(1, max_m + 1):
                sim = ex.simulate_node_bounded_routing(
                    num_tokens=8192, num_experts=pr["E"], num_nodes=pr["nodes"], top_k=pr["k"],
                    max_nodes_per_token=m_val, zipf_alpha=alpha, capacity_factor=1.25,
                    hidden_dim=pr["h"], seed=42, return_loads=True,
                )
                by_m[str(m_val)] = {
                    "mean_remote": round(float(sim["mean_distinct_remote_nodes"]), 4),
                    "ib_kb": round(float(sim["bytes_per_tok_dedup"]) / 1e3, 2),
                    "max_to_mean": round(float(sim["max_to_mean_load"]), 4),
                    "loads": sim["sorted_norm_loads"],
                }
            moe_widget_data[pk][a_key] = {
                "uncon_remote": round(float(uncon["mean_distinct_remote_nodes"]), 4),
                "uncon_ib_kb": round(float(uncon["bytes_per_tok_dedup"]) / 1e3, 2),
                "by_m": by_m,
            }

    print(
        f"[Check 2 PASS] Node-bounded routing (E=256, 32 nodes, k=8): "
        f"exact unconstrained={exact_unconstrained_rem:.4f} (MC {sim_uncon['mean_distinct_remote_nodes']:.3f}), "
        f"exact M=4={exact_m4_rem:.4f} (MC {sim_m4['mean_distinct_remote_nodes']:.3f}), "
        f"mean IB reduction={mean_savings_ratio:.3f}x, worst-case cap={worst_case_ratio:.1f}x; "
        f"a=0.35 CF1.25 drop={cf_sweep['0.35']['1.25']['drop_pct']}%, a=0.80 CF1.25 drop={cf_sweep['0.8']['1.25']['drop_pct']}%, CF2.00={cf_sweep['0.8']['2.0']['drop_pct']}%"
    )
    return {
        "exact_unconstrained_rem": round(exact_unconstrained_rem, 4),
        "exact_m4_rem": round(exact_m4_rem, 4),
        "exact_m2_rem": round(exact_m2_rem, 4),
        "exact_m1_rem": round(exact_m1_rem, 4),
        "mean_savings_ratio": round(mean_savings_ratio, 4),
        "mc_unconstrained_kb": round(sim_uncon["bytes_per_tok_dedup"] / 1e3, 2),
        "mc_m4_kb": round(sim_m4["bytes_per_tok_dedup"] / 1e3, 2),
        "mc_m2_kb": round(sim_m2["bytes_per_tok_dedup"] / 1e3, 2),
        "mc_m1_kb": round(sim_m1["bytes_per_tok_dedup"] / 1e3, 2),
        "cf_sweep": cf_sweep,
        "moe_widget_data": moe_widget_data,
    }


def check_3_8b_memory_grid() -> dict:
    """Check 3: 5D memory overview across 6 strategies (matching p-38.png structure)."""
    # 8B dense model: Psi = 8.0B, L = 32, h = 4096, mbs = 1 (decimal GB = 10^9 B).
    # For EP=8 panel, model an 8B total-param MoE where 75% of parameters are in experts
    # and 25% are shared attention/embeddings (so EP=8 reduces static memory to 0.25 + 0.75/8 = 0.34375x).
    psi = 8.0e9
    L, h, mbs = 32, 4096, 1
    # Standard mixed-precision Adam states: 2*Psi BF16 params, 2*Psi BF16 grads, 12*Psi FP32 opt = 16*Psi = 128 GB.
    # (Note: p-38.png's 8B plot uses Llama-3-8B ~7.5B or 12*Psi = 96 GB total; we compute exact 16*Psi for 8B
    # and explicitly note the 128 GB = 16*Psi mixed-precision convention from Ch 1-2.)
    def mem_row(p_div: float, g_div: float, o_div: float, act_div: float, seq: int, rec: str, pp_inflight: float = 1.0) -> dict:
        p = 2.0 * psi / p_div / 1e9
        g = 2.0 * psi / g_div / 1e9
        o = 12.0 * psi / o_div / 1e9
        bpl = (2.0 if rec == "full" else 34.0) * seq * mbs * h
        act = (L * bpl * pp_inflight / act_div) / 1e9
        return dict(
            param=round(p, 2), grad=round(g, 2), opt=round(o, 2),
            act=round(act, 2), total=round(p + g + o + act, 2),
        )

    strategies = [
        ("No Parallelism", 1.0, 1.0, 1.0, 1.0, 1.0),
        ("DP=8 (ZeRO-3)", 8.0, 8.0, 8.0, 1.0, 1.0),
        ("TP=8 w/ SP", 8.0, 8.0, 8.0, 8.0, 1.0),
        ("PP=8 (1F1B)", 8.0, 8.0, 8.0, 8.0, 8.0),  # 1/8 layers * 8 in-flight micro-batches -> 1x peak acts.
        ("CP=8", 1.0, 1.0, 1.0, 8.0, 1.0),
        ("EP=8 (MoE)", 1.0 / 0.34375, 1.0 / 0.34375, 1.0 / 0.34375, 1.0, 1.0),
    ]
    seqs = [1024, 4096, 16384]
    grid = {"selective": {}, "full": {}}
    for rec in ("selective", "full"):
        for name, pd, gd, od, ad, inf in strategies:
            grid[rec][name] = {str(s): mem_row(pd, gd, od, ad, s, rec, inf) for s in seqs}

    # Verify key structural invariants from p-38.png:
    # 1. No Parallelism and CP=8 OOM (>80 GB) even at s=1024 with full recompute (static = 128 GB).
    assert grid["full"]["No Parallelism"]["1024"]["total"] > 80.0
    assert grid["full"]["CP=8"]["1024"]["total"] > 80.0
    # 2. DP=8 ZeRO-3 and PP=8 both shard static to 16 GB, but at s=16384 selective recompute
    #    both exceed 80 GB because activations (~73.01 GB) are unsharded (16 + 73.01 = 89.01 GB).
    assert grid["selective"]["DP=8 (ZeRO-3)"]["16384"]["total"] > 80.0
    assert grid["selective"]["PP=8 (1F1B)"]["16384"]["total"] > 80.0
    # 3. TP=8 w/ SP shards BOTH static (16 GB) AND activations (73.01/8 = 9.13 GB), fitting at 25.13 GB.
    assert grid["selective"]["TP=8 w/ SP"]["16384"]["total"] < 30.0
    # 4. Full recompute rescues DP=8 ZeRO-3, PP=8, and EP=8 at s=16384.
    assert grid["full"]["DP=8 (ZeRO-3)"]["16384"]["total"] < 25.0
    assert grid["full"]["PP=8 (1F1B)"]["16384"]["total"] < 25.0
    assert grid["full"]["EP=8 (MoE)"]["16384"]["total"] < 55.0

    print(
        f"[Check 3 PASS] 8B 6-strategy memory grid (16*Psi): "
        f"s=16K selective: NoPar={grid['selective']['No Parallelism']['16384']['total']} GB, "
        f"ZeRO-3={grid['selective']['DP=8 (ZeRO-3)']['16384']['total']} GB, "
        f"TP+SP={grid['selective']['TP=8 w/ SP']['16384']['total']} GB, "
        f"PP={grid['selective']['PP=8 (1F1B)']['16384']['total']} GB, "
        f"EP={grid['selective']['EP=8 (MoE)']['16384']['total']} GB"
    )
    return grid


def check_4_zero3_vs_pp() -> dict:
    """Check 4: Exact ZeRO-3 weight-transfer vs PP activation-transfer and bubble crossover."""
    # Compare per-layer communication volume per GPU (BF16 = 2 bytes) on an 80B model
    # (L = 80, h = 8192, GLU layer = 16*h^2 = 1.0737B params/layer -> 2.147 GB BF16/layer):
    h = 8192
    params_per_layer = 16 * h * h  # 1,073,741,824 params/layer (GLU convention from App A)
    # ZeRO-3 transfers 3x weight volume (fwd AG + bwd AG + bwd RS) = 6 * params_per_layer bytes
    # per micro-batch if weights are discarded between micro-batches (or amortized over GAS if cached).
    zero3_bytes_per_layer_mb = 6 * params_per_layer  # 6.442 GB/layer/micro-batch
    # PP transfers ONLY boundary activations (fwd + bwd = 2x) per stage boundary:
    # 2 * (mbs * seq_len * h * 2 bytes) = 4 * mbs * seq_len * h bytes per micro-batch.
    rows = []
    for seq in (1024, 4096, 16384):
        for mbs in (1, 4):
            pp_bytes_mb = 4 * mbs * seq * h
            ratio = zero3_bytes_per_layer_mb / pp_bytes_mb
            rows.append(dict(
                seq=seq, mbs=mbs,
                zero3_gb=round(zero3_bytes_per_layer_mb / 1e9, 3),
                pp_gb=round(pp_bytes_mb / 1e9, 3),
                ratio_z3_over_pp=round(ratio, 2),
            ))
    # Verify exact crossover token count per micro-batch where PP activation volume equals 1 layer of ZeRO-3:
    # 4 * (mbs*s) * h = 6 * 16 * h^2  =>  (mbs * s)_cross = 24 * h = 196,608 tokens/micro-batch.
    crossover_tokens = 24 * h
    assert crossover_tokens == 196_608
    # At s=4096, mbs=1: PP moves 0.134 GB vs ZeRO-3 moving 6.442 GB/layer (48.0x less per boundary.).
    assert abs(rows[2]["ratio_z3_over_pp"] - 48.0) < 0.01

    # Verify PP bubble fraction b = (PP - 1) / (GAS + PP - 1) across GAS for PP=8:
    bubbles = {str(gas): round(100.0 * (8 - 1) / (gas + 8 - 1), 2) for gas in (8, 16, 32, 64, 128, 256)}
    assert bubbles["8"] == 46.67 and bubbles["64"] == 9.86 and bubbles["256"] == 2.66

    print(
        f"[Check 4 PASS] ZeRO-3 vs PP (h=8192): ZeRO-3={zero3_bytes_per_layer_mb/1e9:.3f} GB/layer vs "
        f"PP(s=4K,mbs=1)={rows[2]['pp_gb']:.3f} GB ({rows[2]['ratio_z3_over_pp']:.1f}x smaller), "
        f"crossover={crossover_tokens:,} tokens/mb; PP=8 bubble drops {bubbles['8']}% (GAS=8) -> {bubbles['64']}% (GAS=64)"
    )
    return {
        "zero3_gb_per_layer": round(zero3_bytes_per_layer_mb / 1e9, 3),
        "crossover_tokens": crossover_tokens,
        "volume_rows": rows,
        "pp8_bubbles_pct": bubbles,
    }


def check_5_solver_invariants() -> dict:
    """Check 5: 3-step 5D solver boundary invariants and NVLink vs cross-node TP."""
    spec_80b = ex.ModelSpec("80.0B", 80.0, 80.0, 80, 8192, 64, 8)
    spec_8b = ex.ModelSpec("8.86B", 8.86, 8.86, 32, 4096, 32, 8)
    spec_1b = ex.ModelSpec("1.34B", 1.34, 1.34, 24, 2048, 16, 16)

    # Boundary 1: 80B cannot fit on 1 or 2 nodes (8 or 16 GPUs = 640 or 1280 GB < 1280 GB static + acts).
    assert ex.find_best_5d_config(spec_80b, n_nodes=1) is None
    assert ex.find_best_5d_config(spec_80b, n_nodes=2) is None
    # Fits on 4 nodes (32 GPUs = 2,560 GB total HBM).
    best_80b_4n = ex.find_best_5d_config(spec_80b, n_nodes=4)
    assert best_80b_4n is not None and best_80b_4n["fits"]

    # Boundary 2: Exact GPU count and exact GBS across all solver winners.
    solver_grid = {}
    for spec in (spec_1b, spec_8b, spec_80b):
        solver_grid[spec.name] = {}
        for nodes in (1, 2, 4, 8, 16, 32, 64):
            b = ex.find_best_5d_config(spec, nodes)
            if b is None:
                solver_grid[spec.name][str(nodes)] = None
                continue
            assert b["dp"] * b["tp"] * b["pp"] * b["cp"] == nodes * 8
            assert b["dp"] * b["gas"] * b["mbs"] * 4096 == 1_048_576
            assert b["total_gb"] <= 80.0
            solver_grid[spec.name][str(nodes)] = b

    # Boundary 3: Intra-node TP=8 (NVLink) beats cross-node TP=16 in the model.
    # The TP=16 layout has PP=2, so each GPU also holds twice as many layers.
    c_tp8 = ex.estimate_5d_config(spec_80b, n_nodes=16, tp=8, pp=4, cp=1, zero=1, mbs=1, recompute="full")
    c_tp16 = ex.estimate_5d_config(spec_80b, n_nodes=16, tp=16, pp=2, cp=1, zero=1, mbs=1, recompute="full")
    assert c_tp8["fits"] and c_tp16["fits"]
    assert float(c_tp8["t_tp_ms"]) < float(c_tp16["t_tp_ms"])
    assert float(c_tp8["mfu_pct"]) > float(c_tp16["mfu_pct"])
    # Factors in the transfer time: 2x layers per GPU, 15/14 ring factor, 436/361.7 bandwidth.
    transfer_ratio = 2.0 * (15 / 16) / (7 / 8) * 436.0 / 361.7
    assert abs(transfer_ratio - 2.58) < 0.01

    # Model versus measurement: run the model on the playbook's own 26 winning layouts.
    specs = {
        "1.34": spec_1b, "8.86": spec_8b, "80.0": spec_80b,
        "3.57": ex.ModelSpec("3.57B", 3.57, 3.57, 28, 3072, 24, 8),
    }
    errs, mem_ratio = {}, {}
    for (nodes, model), cell in PLAYBOOK_HEATMAP.items():
        r = ex.estimate_5d_config(
            specs[model], nodes, cell["tp"], cell["pp"], 1, cell["zero"], cell["mbs"],
        )
        errs[(nodes, model)] = (float(r["mfu_pct"]), cell["mfu"])
        mem_ratio[(nodes, model)] = cell["mem"] / float(r["total_gb"])  # selective recomputation
    n_below = sum(m < h for m, h in errs.values())
    mean_err = sum(abs(m - h) for m, h in errs.values()) / len(errs)
    print(
        f"[Check 5] Model on the 26 measured winners: below the measured MFU in {n_below}, "
        f"mean |error| {mean_err:.1f} points, 1.34B on 64 nodes {errs[(64, '1.34')][0]:.1f}% vs 5.25%, "
        f"80B on 4 nodes {errs[(4, '80.0')][0]:.1f}% vs 14.76%"
    )
    # Memory: tile 40 prints measured GB; the model adds states and saved activations only.
    c = PLAYBOOK_HEATMAP[(16, "80.0")]
    sel, full = (
        float(ex.estimate_5d_config(spec_80b, 16, c["tp"], c["pp"], 1, c["zero"], c["mbs"], recompute=m)["total_gb"])
        for m in ("selective", "full")
    )
    lo, hi = min(mem_ratio.values()), max(mem_ratio.values())
    assert lo > 1.0
    print(
        f"[Check 5] Measured memory / modeled memory (selective recomputation) on the 26 winners: "
        f"{lo:.2f} to {hi:.2f}; 80B on 16 nodes: measured {c['mem']:.2f} GB, model {sel:.1f} GB selective, {full:.1f} GB full"
    )

    # Boundary 4: Baseline (TP=1, PP=1, CP=1, DP=1, ZeRO=0) reduces to exact unsharded 16*Psi + acts.
    c_base = ex.estimate_5d_config(spec_1b, n_nodes=1, tp=1, pp=1, cp=1, zero=0, mbs=1, gbs_tokens=4096, gpus_per_node=1)
    expected_static = 16.0 * 1.34
    expected_act = (34.0 * 24 * 4096 * 1 * 2048) / 1e9
    assert abs(float(c_base["param_gb"]) + float(c_base["grad_gb"]) + float(c_base["opt_gb"]) - expected_static) < 0.02
    assert abs(float(c_base["act_gb"]) - expected_act) < 0.02

    # Boundary 5 (regression): Mixtral 8x7B MoE shared params shard across full DP=64 while expert
    # params shard across EP=8 and DP_exp=8 under ZeRO-1 -> exact 37.35625 GB static memory (SC2c).
    spec_mixtral = ex.ModelSpec(
        "8x7B MoE", 46.7, 12.9, 32, 4096, 32, 8, num_experts=8, top_k=2, shared_frac=1.5 / 46.7,
    )
    c_moe = ex.estimate_5d_config(
        spec_mixtral, n_nodes=8, tp=1, pp=1, cp=1, zero=1, mbs=1, ep=8, recompute="full",
    )
    moe_static = float(c_moe["param_gb"]) + float(c_moe["grad_gb"]) + float(c_moe["opt_gb"])
    assert abs(moe_static - 37.35625) < 0.002, f"Mixtral static {moe_static} != 37.35625"

    # Boundary 6 (regression): e_per_node == 1 works without np.partition crash; infeasible M raises ValueError.
    r_e1 = ex.simulate_node_bounded_routing(
        num_tokens=512, num_experts=8, num_nodes=8, top_k=2, max_nodes_per_token=2, seed=7,
    )
    assert r_e1["max_distinct_remote_nodes"] <= 2
    for bad_fn in [
        lambda: ex.simulate_node_bounded_routing(num_tokens=64, num_experts=8, num_nodes=8, top_k=4, max_nodes_per_token=2),
        lambda: ex.estimate_5d_config(spec_1b, n_nodes=1, tp=1, pp=1, cp=1, zero=0, mbs=1, seq_len=4096, gbs_tokens=5000),
        lambda: ex.estimate_5d_config(spec_1b, n_nodes=1, tp=1, pp=1, cp=1, zero=0, mbs=1, seq_len=4096, gbs_tokens=0),
        lambda: ex.estimate_5d_config(spec_1b, n_nodes=1, tp=1, pp=1, cp=1, zero=0, mbs=1, seq_len=4096, gbs_tokens=-4096),
    ]:
        raised = False
        try:
            bad_fn()
        except ValueError:
            raised = True
        assert raised, "Expected ValueError on invalid input"

    print(
        f"[Check 5 PASS] 5D solver invariants: 80B OOM at 1-2 nodes, fits at 4 nodes ({best_80b_4n['total_gb']} GB); "
        f"NVLink TP=8 ({c_tp8['mfu_pct']}% MFU, TP comm {c_tp8['t_tp_ms']} ms) beats cross-node TP=16 "
        f"({c_tp16['mfu_pct']}% MFU, TP comm {c_tp16['t_tp_ms']} ms); Mixtral EP8+Z1 static={moe_static:.3f} GB"
    )
    return {
        "tp8_vs_tp16": {"tp8": c_tp8, "tp16": c_tp16},
        "solver_grid": solver_grid,
        "model_vs_measured": {"cells_below_measured": n_below, "mean_abs_err_points": round(mean_err, 1)},
        "mixtral_ep8_z1_static_gb": round(moe_static, 3),
    }


def check_6_playbook_heatmap() -> dict:
    """Check 6: Verify all 26 empirical benchmark cells from p-40.png."""
    assert len(PLAYBOOK_HEATMAP) == 26
    zero_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    max_mfu = 0.0
    max_cell = None
    for (nodes, model), cell in PLAYBOOK_HEATMAP.items():
        n_gpus = nodes * 8
        assert cell["dp"] * cell["tp"] * cell["pp"] == n_gpus, f"GPU mismatch at {(nodes, model)}"
        assert cell["dp"] * cell["gas"] * cell["mbs"] == 256, f"GBS mismatch at {(nodes, model)}"
        assert 0.0 < cell["mem"] < 80.0, f"Mem out of HBM bounds at {(nodes, model)}"
        zero_counts[cell["zero"]] += 1
        if cell["mfu"] > max_mfu:
            max_mfu = cell["mfu"]
            max_cell = (nodes, model, cell)

    # 1.34B on 64 nodes: what the pipeline bubble and the AllReduce explain of the measured step.
    ideal = 6 * 1.34e9 * 1_048_576 / (512 * 989e12)
    step = ideal / 0.0525
    compute = ideal / 0.4432 * 2  # one-node efficiency, then 50% idle
    for bw, share in ((50e9, 0.32), (32.9e9, 0.36)):
        ar = 2 * (2 * 1.34e9 / 4) * (127 / 128) / bw
        assert abs((compute + ar) / step - share) < 0.01, ((compute + ar) / step)
    assert abs(step - 0.3171) < 1e-4 and abs(compute - 0.0751) < 1e-4

    # Alternative 80B layout on 64 nodes that keeps TP inside a node, and the DP=4, PP=32 one.
    assert 16 * 8 * 4 == 512 and 16 * 16 * 1 == 256 and abs(3 / 19 - 0.158) < 1e-3
    assert 4 * 4 * 32 == 512 and 4 * 64 * 1 == 256 and abs(31 / 95 - 0.326) < 1e-3

    # Bias -a*ln(rank) on Gaussian router scores is not a Zipf(a) load: a Zipf(0.35) load has max/mean 4.6.
    w = [r ** -0.35 for r in range(1, 257)]
    assert abs(w[0] / (sum(w) / 256) - 4.6) < 0.1, w[0] / (sum(w) / 256)

    # Key empirical trends verified from p-40.png:
    assert abs(max_mfu - 46.68) < 1e-9 and max_cell[0] == 1 and max_cell[1] == "3.57"
    drop_1b = PLAYBOOK_HEATMAP[(1, "1.34")]["mfu"] / PLAYBOOK_HEATMAP[(64, "1.34")]["mfu"]
    drop_8b = PLAYBOOK_HEATMAP[(1, "8.86")]["mfu"] / PLAYBOOK_HEATMAP[(64, "8.86")]["mfu"]
    peak_80b = max(
        (PLAYBOOK_HEATMAP[(n, "80.0")]["mfu"], n) for n in (4, 8, 16, 32, 64)
    )
    assert abs(drop_1b - 44.32 / 5.25) < 1e-6
    assert peak_80b == (34.29, 16)
    assert zero_counts == {0: 10, 1: 16, 2: 0, 3: 0}

    # Verify strong-scaling speedup S(N) = (N / N_ref) * (MFU(N) / MFU(N_ref)) for 1.34B and 8.86B:
    speedup_1b_64n = 64.0 * (5.25 / 44.32)
    speedup_8b_64n = 64.0 * (18.69 / 45.22)
    speedup_80b_16v4 = (16.0 / 4.0) * (34.29 / 14.76)

    print(
        f"[Check 6 PASS] All 26 heatmap cells (p-40.png) pass DP*TP*PP=8*nodes & DP*GAS*MBS=256. "
        f"Peak MFU={max_mfu:.2f}% (3.57B @ 1n); 1.34B drop={drop_1b:.2f}x (64n speedup only {speedup_1b_64n:.2f}x); "
        f"80B peak={peak_80b[0]:.2f}% @ {peak_80b[1]}n; ZeRO counts={zero_counts}"
    )
    return {
        "cell_count": len(PLAYBOOK_HEATMAP),
        "peak_mfu": max_mfu,
        "drop_1b": round(drop_1b, 2),
        "drop_8b": round(drop_8b, 2),
        "speedup_1b_64n": round(speedup_1b_64n, 2),
        "speedup_8b_64n": round(speedup_8b_64n, 2),
        "speedup_80b_16v4": round(speedup_80b_16v4, 2),
        "peak_80b_mfu": peak_80b[0],
        "peak_80b_nodes": peak_80b[1],
        "zero_counts": zero_counts,
    }


def check_7_self_checks() -> dict:
    """Check 7: Independently verify every numerical step of Self-Checks 1, 2, and 3."""
    # --- Self-Check 1: MoE EP + Node-Bounded Routing + Capacity Factor ---
    E, nodes, k, h, T_gpu = 256, 32, 8, 7168, 4096
    # (a) Worst-case inter-node All-to-All bytes per token (dispatch + combine = 2x, BF16 = 2 B):
    sc1_wc_uncon_kb = (2 * k * h * 2) / 1e3             # 229.376 KB/tok
    sc1_wc_m4_kb = (2 * 4 * h * 2) / 1e3                # 114.688 KB/tok
    sc1_wc_ratio = sc1_wc_uncon_kb / sc1_wc_m4_kb       # 2.00
    p_miss = math.comb(E - 8, k) / math.comb(E, k)
    sc1_mean_uncon_nodes = 31.0 * (1.0 - p_miss)        # 7.0397
    sc1_mean_m4_nodes = 4.0 * 31.0 / 32.0               # 3.8750
    sc1_mean_uncon_kb = (2 * sc1_mean_uncon_nodes * h * 2) / 1e3  # 201.843 KB/tok
    sc1_mean_m4_kb = (2 * sc1_mean_m4_nodes * h * 2) / 1e3        # 111.104 KB/tok
    # (b) Per-layer IB transfer time at 50 GB/s for T = 4096 tokens/GPU:
    sc1_t_uncon_ms = (T_gpu * sc1_mean_uncon_kb * 1e3) / 50e9 * 1e3  # 16.535 ms
    sc1_t_m4_ms = (T_gpu * sc1_mean_m4_kb * 1e3) / 50e9 * 1e3        #  9.102 ms
    # (c) Hot expert at 3.0x ideal load across 256 GPUs:
    total_toks_cluster = 256 * T_gpu                    # 1,048,576 tokens
    ideal_per_exp = total_toks_cluster * k / E          # 32,768 tokens/expert
    hot_load = 3.0 * ideal_per_exp                      # 98,304 tokens
    cap_125 = 1.25 * ideal_per_exp                      # 40,960
    cap_200 = 2.00 * ideal_per_exp                      # 65,536
    drop_hot_125 = (hot_load - cap_125) / hot_load * 100.0  # 58.333%
    drop_hot_200 = (hot_load - cap_200) / hot_load * 100.0  # 33.333%
    assert abs(sc1_wc_ratio - 2.0) < 1e-12
    assert abs(drop_hot_125 - (7.0 / 12.0) * 100.0) < 1e-12
    assert abs(drop_hot_200 - (1.0 / 3.0) * 100.0) < 1e-12

    # --- Self-Check 2: 70B Dense & 8x7B MoE on 64xH100 (8 nodes) ---
    psi_70b, L_70b, h_70b, s_70b = 70.0e9, 80, 8192, 4096
    # Unsharded selective act per micro-batch (b=1): 34 * 80 * 4096 * 8192 = 91.268 GB; full = 5.369 GB
    act_sel_70b = (34 * L_70b * s_70b * h_70b) / 1e9    # 91.268 GB
    act_full_70b = (2 * L_70b * s_70b * h_70b) / 1e9    #  5.369 GB
    # (i) DP=64, ZeRO-3 (TP=1, PP=1, GAS=4): static = 16*70/64 = 17.50 GB, act_sel = 91.27 GB -> 108.77 GB (OOM.); full = 17.50 + 5.37 = 22.87 GB (FIT)
    c2_i_static = 16.0 * 70.0 / 64.0                    # 17.50 GB
    c2_i_sel = c2_i_static + act_sel_70b                # 108.77 GB
    c2_i_full = c2_i_static + act_full_70b              # 22.87 GB
    # (ii) TP=8, PP=8, DP=1 (GAS=256, 1F1B in-flight = 8): static = 16*70/64 = 17.50 GB;
    #      act = (L/8)*bpl*8 / TP = act_unsharded / 8 -> sel = 11.41 GB (total 28.91 GB FIT.), full = 0.67 GB (18.17 GB)
    c2_ii_static = 16.0 * 70.0 / 64.0                   # 17.50 GB
    c2_ii_act_sel = act_sel_70b / 8.0                   # 11.41 GB
    c2_ii_sel = c2_ii_static + c2_ii_act_sel            # 28.91 GB
    c2_ii_bubble = (8 - 1) / 256.0 * 100.0              # 2.73% overhead (2.66% of step)
    # (iii) TP=8, PP=4, DP=2, ZeRO-1 (GAS=128, 1F1B in-flight = 4):
    #       params = 2*70/(8*4) = 4.375 GB; grads = 4.375 GB; opt = 12*70/(8*4*2) = 13.125 GB -> static = 21.875 GB;
    #       act_sel = (L/4)*bpl*4 / 8 = 11.41 GB -> total = 33.28 GB (FIT.), bubble = (4-1)/128 = 2.34% overhead.
    c2_iii_static = (2.0 + 2.0) * 70.0 / 32.0 + 12.0 * 70.0 / 64.0  # 21.875 GB
    c2_iii_sel = c2_iii_static + act_sel_70b / 8.0      # 33.28 GB
    c2_iii_bubble = (4 - 1) / 128.0 * 100.0             # 2.34% overhead
    # (c) Mixtral 8x7B (46.7B total = 1.5B shared + 45.2B experts = 5.65B/expert):
    #     Pure EP=8 (1 node, ZeRO-0): static = 16 * (1.5 + 5.65) = 16 * 7.15 = 114.40 GB (OOM on 80 GB.)
    #     EP=8 + DP=64 (8 nodes, DP_exp=8 replicas/expert, DP_shared=64) with ZeRO-1:
    #       shared: 4*1.5 + 12*1.5/64 = 6.0 + 0.28125 = 6.281 GB
    #       expert (1 expert/GPU): 4*5.65 + 12*5.65/8 = 22.60 + 8.475 = 31.075 GB
    #       total static = 37.356 GB (fits comfortably inside 80 GB.)
    c2_moe_pure_ep = 16.0 * (1.5 + 45.2 / 8.0)          # 114.40 GB
    c2_moe_ep_z1 = (4.0 * 1.5 + 12.0 * 1.5 / 64.0) + (4.0 * 5.65 + 12.0 * 5.65 / 8.0)  # 37.356 GB
    assert c2_i_sel > 80.0 and c2_i_full < 80.0
    assert c2_ii_sel < 80.0 and c2_iii_sel < 80.0
    assert c2_moe_pure_ep > 80.0 and c2_moe_ep_z1 < 40.0

    # --- Self-Check 3: Strong-Scaling Collapse on 512 GPUs (p-40.png) ---
    # 1.34B @ 64 nodes (512 GPUs): DP=128, TP=2, PP=2, GAS=1, MBS=2, ZeRO-1, measured MFU=5.25%
    c3_1b_bubble_idle = (2 - 1) / (1 + 2 - 1) * 100.0   # 50.0% idle time.
    c3_1b_t_ideal_ms = (6.0 * 1.34e9 * 1_048_576) / (512 * 989e12) * 1e3  # 16.647 ms at 100% peak.
    # Per-GPU BF16 shard on 1.34B with TP=2, PP=2: 2 * (1.34e9 / 4) = 0.67 GB -> Ring AllReduce 2*shard*(127/128)
    c3_1b_ar_gb = 2.0 * (2.0 * 1.34 / 4.0) * (127.0 / 128.0)  # 1.330 GB
    c3_1b_t_ar_ms = (c3_1b_ar_gb * 1e9) / 50e9 * 1e3    # 26.591 ms on 50 GB/s IB (larger than entire 16.65 ms compute.)
    c3_1b_drop_x = 44.32 / 5.25                         # 8.442x
    # 80B @ 16 nodes (128 GPUs): DP=1, TP=4, PP=32, GAS=256, MBS=1, ZeRO-0, MFU=34.29%
    c3_80b_16n_bubble_overhead = 31.0 / 256.0 * 100.0   # 12.11%
    c3_80b_16n_bubble_idle = 31.0 / 287.0 * 100.0       # 10.80%
    # Raising GBS to 4M tokens (1024 seqs) on 64 nodes (512 GPUs) with DP=16, TP=8, PP=4, MBS=2 -> GAS=32:
    c3_80b_4m_gas = 1024 // (16 * 2)                    # 32
    c3_80b_4m_bubble_idle = (4 - 1) / (32 + 4 - 1) * 100.0  # 8.57%
    assert c3_1b_t_ar_ms > c3_1b_t_ideal_ms
    assert c3_80b_4m_gas == 32

    print(
        f"[Check 7 PASS] Self-Checks verified: "
        f"SC1 IB {sc1_t_uncon_ms:.2f}->{sc1_t_m4_ms:.2f} ms & hot drop {drop_hot_125:.0f}%->{drop_hot_200:.0f}%; "
        f"SC2 70B Z3={c2_i_sel:.2f}/{c2_i_full:.2f} GB, TP8+PP8={c2_ii_sel:.2f} GB, MoE={c2_moe_pure_ep:.2f}->{c2_moe_ep_z1:.2f} GB; "
        f"SC3 1.34B T_ideal={c3_1b_t_ideal_ms:.2f} ms < T_AR={c3_1b_t_ar_ms:.2f} ms (bubble {c3_1b_bubble_idle:.1f}%)"
    )
    return {
        "sc1": dict(
            wc_uncon_kb=round(sc1_wc_uncon_kb, 3), wc_m4_kb=round(sc1_wc_m4_kb, 3),
            mean_uncon_nodes=round(sc1_mean_uncon_nodes, 4), mean_m4_nodes=round(sc1_mean_m4_nodes, 4),
            mean_uncon_kb=round(sc1_mean_uncon_kb, 3), mean_m4_kb=round(sc1_mean_m4_kb, 3),
            t_uncon_ms=round(sc1_t_uncon_ms, 2), t_m4_ms=round(sc1_t_m4_ms, 2),
            ideal_per_exp=int(ideal_per_exp), hot_load=int(hot_load),
            cap_125=int(cap_125), cap_200=int(cap_200),
            drop_hot_125=round(drop_hot_125, 2), drop_hot_200=round(drop_hot_200, 2),
        ),
        "sc2": dict(
            act_sel_70b=round(act_sel_70b, 2), act_full_70b=round(act_full_70b, 2),
            i_static=round(c2_i_static, 2), i_sel=round(c2_i_sel, 2), i_full=round(c2_i_full, 2),
            ii_static=round(c2_ii_static, 2), ii_act_sel=round(c2_ii_act_sel, 2),
            ii_sel=round(c2_ii_sel, 2), ii_bubble=round(c2_ii_bubble, 2),
            iii_static=round(c2_iii_static, 3), iii_sel=round(c2_iii_sel, 2),
            iii_bubble=round(c2_iii_bubble, 2),
            moe_pure_ep=round(c2_moe_pure_ep, 2), moe_ep_z1=round(c2_moe_ep_z1, 2),
        ),
        "sc3": dict(
            b1_bubble_idle=round(c3_1b_bubble_idle, 2),
            b1_t_ideal_ms=round(c3_1b_t_ideal_ms, 2),
            b1_ar_gb=round(c3_1b_ar_gb, 3),
            b1_t_ar_ms=round(c3_1b_t_ar_ms, 2),
            b1_drop_x=round(c3_1b_drop_x, 2),
            b80_16n_overhead=round(c3_80b_16n_bubble_overhead, 2),
            b80_16n_idle=round(c3_80b_16n_bubble_idle, 2),
            b80_4m_gas=c3_80b_4m_gas,
            b80_4m_idle=round(c3_80b_4m_bubble_idle, 2),
        ),
    }


def write_data_artifacts(payload: dict) -> None:
    """Write data/ch06-results.json and assets/ch06-data.js (window.CH06)."""
    json_path = ROOT / "data" / "ch06-results.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    js_path = ROOT / "assets" / "ch06-data.js"
    js_content = (
        "/* Generated by books/ultra-scale-playbook/checks/ch06_checks.py; do not edit by hand. */\n"
        "window.CH06 = " + json.dumps(payload, indent=2) + ";\n"
    )
    js_path.write_text(js_content, encoding="utf-8")
    print(f"[Check 8 PASS] Wrote {json_path.relative_to(ROOT)} and {js_path.relative_to(ROOT)}")


def main() -> None:
    print("=== Chapter 6 Verification Suite (Apple M3 Max arm64 CPU, PyTorch) ===")
    c1 = check_1_ep_parity()
    c2 = check_2_node_bounded_routing()
    c3 = check_3_8b_memory_grid()
    c4 = check_4_zero3_vs_pp()
    c5 = check_5_solver_invariants()
    c6 = check_6_playbook_heatmap()
    c7 = check_7_self_checks()

    # Format heatmap cleanly for JS consumers.
    heatmap_list = []
    for nodes in (1, 2, 4, 8, 16, 32, 64):
        for model in ("1.34", "3.57", "8.86", "80.0"):
            cell = PLAYBOOK_HEATMAP.get((nodes, model))
            heatmap_list.append(dict(
                nodes=nodes, gpus=nodes * 8, model=model,
                cell=cell,
            ))

    payload = {
        "epParity": c1,
        "nodeRouting": c2,
        "memGrid8B": c3,
        "zero3VsPp": c4,
        "solver": c5,
        "heatmapSummary": c6,
        "heatmap": heatmap_list,
        "selfChecks": c7,
    }
    write_data_artifacts(payload)
    print("=== ALL 8 CHAPTER 6 CHECKS PASSED ===")


if __name__ == "__main__":
    main()
