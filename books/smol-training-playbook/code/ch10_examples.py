#!/usr/bin/env python3
"""Runnable implementation examples for The Smol Training Playbook, Chapter 10.

Every region between `# [region: <name>]` and `# [end]` is copied verbatim into
books/smol-training-playbook/ch10.html via `python3 tools/listings.py --write`.
Run directly with `.venv/bin/python books/smol-training-playbook/code/ch10_examples.py`.
Executed on Apple M3 Max arm64 CPU (no multi-GPU H100 cluster or remote box server).
"""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np


# [region: storage_checkpoint_model]
def checkpoint_storage_plan(
    ckpt_gib: float,
    bandwidth_gibs: float,
    interval_hours: float,
    run_days: float,
    n_raid_drives: int = 8,
    drive_survival_prob: float = 0.999,
) -> Dict[str, float]:
    """Estimate checkpoint write time, retention volume, and RAID-0 survival."""
    if ckpt_gib <= 0 or bandwidth_gibs <= 0:
        raise ValueError("ckpt_gib and bandwidth_gibs must be positive.")
    if interval_hours <= 0 or run_days <= 0:
        raise ValueError("interval_hours and run_days must be positive.")
    if n_raid_drives < 1:
        raise ValueError("n_raid_drives must be at least 1.")
    if not (0.0 <= drive_survival_prob <= 1.0):
        raise ValueError("drive_survival_prob must lie in [0, 1].")

    # Convert GiB to GB (decimal) only for reporting; divide GiB by GiB/s directly.
    write_time_s = ckpt_gib / bandwidth_gibs
    total_hours = run_days * 24.0
    n_checkpoints = int(math.floor(total_hours / interval_hours))
    total_tib = (n_checkpoints * ckpt_gib) / 1024.0
    write_overhead_frac = write_time_s / (interval_hours * 3600.0)
    raid0_survival = drive_survival_prob ** n_raid_drives
    return {
        "write_time_s": write_time_s,
        "n_checkpoints": float(n_checkpoints),
        "total_tib_retained": total_tib,
        "write_overhead_pct": 100.0 * write_overhead_frac,
        "raid0_survival_prob": raid0_survival,
        "raid0_failure_prob": 1.0 - raid0_survival,
    }
# [end]


# [region: young_daly_goodput]
def young_daly_metrics(
    delta_hours: float,
    mtbf_hours: float,
    restart_hours: float = 0.0,
    tau_hours: float | None = None,
) -> Dict[str, float]:
    """Compute Young (1974) / Daly (2006) optimal interval and exact renewal goodput.

    Assumes Poisson failures with rate 1 / mtbf_hours occurring uniformly across
    work (tau) and checkpoint write (delta), and restart cost R during which no
    secondary failure interrupts recovery.
    """
    if delta_hours <= 0 or mtbf_hours <= 0 or restart_hours < 0:
        raise ValueError("Require delta_hours > 0, mtbf_hours > 0, restart_hours >= 0.")

    tau_young = math.sqrt(2.0 * delta_hours * mtbf_hours)
    # Exact renewal optimum solves (1 - tau / M) * exp((tau + delta) / M) = 1.
    lo = min(1e-6 * mtbf_hours, 0.1 * tau_young)
    hi = mtbf_hours * (1.0 - 1e-9)
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        val = (1.0 - mid / mtbf_hours) * math.exp((mid + delta_hours) / mtbf_hours) - 1.0
        if val > 0.0:
            lo = mid
        else:
            hi = mid
    tau_exact = 0.5 * (lo + hi)

    tau = tau_exact if tau_hours is None else tau_hours
    if tau <= 0:
        raise ValueError("tau_hours must be positive.")

    # Exact renewal expected wall-clock time per cycle completing tau useful hours.
    lam = 1.0 / mtbf_hours
    exp_term = math.expm1(lam * (tau + delta_hours))
    e_cycle = exp_term * (mtbf_hours + restart_hours)
    exact_goodput = tau / e_cycle
    exact_waste = 1.0 - exact_goodput

    # First-order additive waste approximation: delta / tau + (tau / 2 + R) / M.
    approx_waste = delta_hours / tau + (0.5 * tau + restart_hours) / mtbf_hours
    return {
        "tau_young_h": tau_young,
        "tau_exact_h": tau_exact,
        "tau_eval_h": tau,
        "exact_goodput": exact_goodput,
        "exact_waste": exact_waste,
        "approx_waste": approx_waste,
    }
# [end]


# [region: cluster_sizing_amdahl]
def size_gpu_cluster(
    params_b: float,
    tokens_t: float,
    peak_tflops: float,
    mfu_rel: float,
    target_weeks: float,
    gpus_per_node: int = 8,
) -> Dict[str, float]:
    """Size GPU count from C = 6 * N * D and achievable per-GPU throughput."""
    if min(params_b, tokens_t, peak_tflops, mfu_rel, target_weeks) <= 0:
        raise ValueError("All sizing inputs must be strictly positive.")
    if mfu_rel > 1.0:
        raise ValueError("mfu_rel must lie in (0, 1].")
    if gpus_per_node < 1:
        raise ValueError("gpus_per_node must be at least 1.")

    total_flops = 6.0 * (params_b * 1e9) * (tokens_t * 1e12)
    eff_flops_s = (peak_tflops * 1e12) * mfu_rel
    target_s = target_weeks * 7.0 * 24.0 * 3600.0
    flops_per_gpu = eff_flops_s * target_s
    raw_gpus = total_flops / flops_per_gpu
    nodes = int(math.ceil(raw_gpus / gpus_per_node))
    return {
        "total_flops": total_flops,
        "eff_tflops": eff_flops_s / 1e12,
        "target_seconds": target_s,
        "flops_per_gpu": flops_per_gpu,
        "raw_gpus": raw_gpus,
        "rounded_nodes": float(nodes),
        "rounded_gpus": float(nodes * gpus_per_node),
    }


def amdahl_curve(serial_frac: float, gpu_counts: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute strong-scaling speedup S(P) and efficiency E(P) = S(P) / P."""
    if not (0.0 <= serial_frac <= 1.0):
        raise ValueError("serial_frac must lie in [0, 1].")
    p = np.asarray(gpu_counts, dtype=np.float64)
    if np.any(p < 1.0):
        raise ValueError("All GPU counts must be at least 1.")
    speedup = 1.0 / (serial_frac + (1.0 - serial_frac) / p)
    efficiency = speedup / p
    return {"speedup": speedup, "efficiency": efficiency}
# [end]


# [region: parallelism_solver]
def parallelism_memory_and_gbs(
    params_b: float,
    total_gpus: int,
    tp: int,
    pp: int,
    zero_stage: int,
    mbs: int,
    grad_acc: int,
    seqlen: int,
    act_base_gib: float = 21288.0 / 1024.0,
    act_ref_mbs: int = 1,
    act_ref_seqlen: int = 4096,
    vram_gib: float = 80.0,
    overhead_gib: float = 104.0 / 1024.0,
) -> Dict[str, float]:
    """Compute static VRAM breakdown, scaled activations, GBS, and 1F1B bubble.

    Uses the SmolLM3 p. 202 mixed-precision layout before sharding:
      2 B/param BF16 weights, 4 B/param FP32 master, 4 B/param FP32 grads,
      8 B/param FP32 AdamW moments (18 B/param total).
    ZeRO-1 shards master + AdamW moments (12 B) across DP; ZeRO-2 also shards
    FP32 gradients (4 B); ZeRO-3 also shards BF16 weights (2 B).
    """
    if params_b <= 0 or act_base_gib < 0 or vram_gib <= 0 or overhead_gib < 0:
        raise ValueError("Memory parameters must be positive (activations/overhead >= 0).")
    if min(total_gpus, tp, pp, mbs, grad_acc, seqlen) < 1:
        raise ValueError("Grid sizes, batch factors, and seqlen must be >= 1.")
    if zero_stage not in (0, 1, 2, 3):
        raise ValueError("zero_stage must be one of 0, 1, 2, 3.")
    if total_gpus % (tp * pp) != 0:
        raise ValueError(f"total_gpus={total_gpus} is not divisible by tp*pp={tp * pp}.")

    dp = total_gpus // (tp * pp)
    n_params = params_b * 1e9
    gib = 1024.0 ** 3
    shard = tp * pp

    bf16_b = 2.0 / shard / (dp if zero_stage == 3 else 1)
    master_b = 4.0 / shard / (dp if zero_stage >= 1 else 1)
    grad_b = 4.0 / shard / (dp if zero_stage >= 2 else 1)
    adam_b = 8.0 / shard / (dp if zero_stage >= 1 else 1)

    bf16_gib = (n_params * bf16_b) / gib
    master_gib = (n_params * master_b) / gib
    grad_gib = (n_params * grad_b) / gib
    adam_gib = (n_params * adam_b) / gib
    static_gib = bf16_gib + master_gib + grad_gib + adam_gib

    act_scale = (mbs / act_ref_mbs) * (seqlen / act_ref_seqlen) / (tp * pp)
    act_gib = act_base_gib * act_scale
    peak_gib = static_gib + act_gib + overhead_gib

    gbs = dp * mbs * grad_acc * seqlen
    tokens_per_gpu = gbs / total_gpus
    bubble_frac = (pp - 1.0) / (grad_acc + pp - 1.0) if pp > 1 else 0.0
    return {
        "dp": float(dp),
        "bf16_gib": bf16_gib,
        "master_gib": master_gib,
        "grad_gib": grad_gib,
        "adam_gib": adam_gib,
        "static_gib": static_gib,
        "act_gib": act_gib,
        "overhead_gib": overhead_gib,
        "peak_gib": peak_gib,
        "headroom_gib": vram_gib - peak_gib,
        "fits": float(peak_gib <= vram_gib),
        "gbs_tokens": float(gbs),
        "tokens_per_gpu": tokens_per_gpu,
        "pp_bubble_frac": bubble_frac,
    }


def enumerate_factorizations(total_gpus: int, tp_choices: List[int]) -> List[Dict[str, int]]:
    """List valid (TP, PP, DP) factorizations with PP >= 1 and DP >= 1."""
    rows: List[Dict[str, int]] = []
    for tp in tp_choices:
        if tp < 1 or total_gpus % tp != 0:
            continue
        rem = total_gpus // tp
        for pp in range(1, rem + 1):
            if rem % pp == 0:
                rows.append({"tp": tp, "pp": pp, "dp": rem // pp})
    return rows
# [end]


def main() -> None:
    # 14 B/param: BF16 weights, FP32 master, AdamW moments. Gradients (11,730 MiB) are not saved.
    ckpt = checkpoint_storage_plan((52785.0 - 11730.0) / 1024.0, 26.59, 2.0, 24.0, 8, 0.999)
    assert abs(ckpt["write_time_s"] - 1.5078) < 0.01
    assert int(ckpt["n_checkpoints"]) == 288
    print(
        f"[storage] 40.09 GiB to /scratch (26.59 GiB/s): "
        f"{ckpt['write_time_s']:.2f} s, 288 ckpts = {ckpt['total_tib_retained']:.2f} TiB"
    )

    yd = young_daly_metrics(delta_hours=2.0 / 3600.0, mtbf_hours=24.0, restart_hours=5.0 / 60.0)
    assert 0.1 < yd["tau_exact_h"] < 0.2
    assert abs(yd["tau_exact_h"] - yd["tau_young_h"]) / yd["tau_young_h"] < 0.01
    print(
        f"[young-daly] delta=2s, M=24h: tau_young={yd['tau_young_h']*60:.2f} min, "
        f"tau_exact={yd['tau_exact_h']*60:.2f} min, goodput={100*yd['exact_goodput']:.3f}%"
    )

    sz = size_gpu_cluster(3.0, 11.0, 720.0, 0.30, 4.0, 8)
    assert abs(sz["total_flops"] - 1.98e23) < 1e18
    assert abs(sz["raw_gpus"] - 378.913) < 0.01
    assert int(sz["rounded_gpus"]) == 384
    print(
        f"[sizing] SmolLM3 3B x 11T: C={sz['total_flops']:.2e} FLOPs, "
        f"raw={sz['raw_gpus']:.2f} GPUs, rounded={int(sz['rounded_gpus'])} GPUs ({int(sz['rounded_nodes'])} nodes)"
    )

    am = amdahl_curve(0.10, np.array([1, 16, 64, 384, 500]))
    assert abs(am["speedup"][3] - 1.0 / (0.10 + 0.90 / 384.0)) < 1e-12
    print(f"[amdahl] s=0.10, P=384: S={am['speedup'][3]:.3f}x, E={100*am['efficiency'][3]:.2f}%")

    pm = parallelism_memory_and_gbs(
        params_b=(5865.0 * 1024.0 * 1024.0 / 2.0) / 1e9,
        total_gpus=384,
        tp=2,
        pp=1,
        zero_stage=0,
        mbs=3,
        grad_acc=1,
        seqlen=4096,
    )
    assert int(pm["dp"]) == 192
    assert int(pm["gbs_tokens"]) == 2_359_296
    print(
        f"[parallelism] DP={int(pm['dp'])}, TP=2, PP=1, ZeRO-0: "
        f"GBS={int(pm['gbs_tokens']):,} tok, tok/GPU={int(pm['tokens_per_gpu']):,}, "
        f"static={pm['static_gib']:.2f} GiB"
    )
    print("All ch10_examples self-tests passed.")


if __name__ == "__main__":
    main()
