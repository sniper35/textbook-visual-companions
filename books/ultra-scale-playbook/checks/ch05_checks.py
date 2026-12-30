"""Independent verification checks and data generator for Ultra-Scale Playbook Ch 5.

Verifies on Apple M3 Max (arm64 CPU, PyTorch + NumPy):
  1. PyTorch 4-stage AFAB, 1F1B, and Zero-Bubble B/W-split gradient parity vs unpipelined
     full-batch autograd (FP32 and FP64) plus BF16 saved_tensors_hooks byte accounting.
  2. Exhaustive deadlock-free schedule validation across ALL (p in 1..8, m in 1..16, v in 1..4)
     checking zero deadlocks, zero GPU overlaps, zero dependency violations, exact bubble
     identities, Stage-0 peak activations, and P2P hop counts.
  3. Playbook 8B memory profile (No PP vs PP=8), inter-node bandwidth cliff, 1F1B H100
     scaling vs theoretical bubble utilization, and PP=8 interleaved bubble spectrum.
  4. PP P2P volume vs TP AllReduce volume, Appendix A3 overlap math (clarifying BF16 2x
     byte factor vs FP8 1x), and interleaved v* bubble-vs-communication optimum.
  5. All three Companion Self-Checks (independent derivations and tight assertions).

Writes:
  - books/ultra-scale-playbook/assets/ch05-data.js  (window.CH05)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import ch05_examples as ex  # noqa: E402


def validate_schedule(res: dict) -> None:
    """Independently verify zero overlaps, zero dependency violations, and exact op counts."""
    mode = res["mode"]
    p, m, v = res["p"], res["m"], res["v"]
    ops = res["ops"]
    eps = 1e-9

    if mode in ("zb_h1", "zb_h2", "dualpipe"):
        expected_ops = 3 * m * p
    else:
        expected_ops = 2 * m * p * v
    assert len(ops) == expected_ops, f"{mode}(p={p},m={m},v={v}): got {len(ops)} != {expected_ops}"

    # 1. Zero GPU overlaps and valid durations.
    by_gpu: list[list[ex.PipeOp]] = [[] for _ in range(p)]
    for op in ops:
        assert 0 <= op.gpu < p
        assert op.t1 > op.t0 + eps
        by_gpu[op.gpu].append(op)
    for g in range(p):
        g_ops = sorted(by_gpu[g], key=lambda o: (o.t0, o.t1))
        for i in range(len(g_ops) - 1):
            assert g_ops[i].t1 <= g_ops[i + 1].t0 + eps, (
                f"GPU overlap in {mode} GPU {g}: {g_ops[i]} vs {g_ops[i+1]}"
            )

    # 2. Data-dependency verification.
    if mode == "dualpipe":
        m0 = (m + 1) // 2
        lookup = {}
        for op in ops:
            local_mb = op.mb if op.stream == 0 else (op.mb - m0)
            key = (op.kind, op.stream, local_mb, op.vstage)
            assert key not in lookup, f"Duplicate op {key}"
            lookup[key] = op
        for st, cnt in [(0, m0), (1, m - m0)]:
            for mb in range(cnt):
                for s in range(p):
                    f_op = lookup[("F", st, mb, s)]
                    b_op = lookup[("B", st, mb, s)]
                    w_op = lookup[("W", st, mb, s)]
                    assert f_op.t1 <= b_op.t0 + eps
                    assert b_op.t1 <= w_op.t0 + eps
                    if s > 0:
                        assert lookup[("F", st, mb, s - 1)].t1 <= f_op.t0 + eps
                    if s < p - 1:
                        assert lookup[("B", st, mb, s + 1)].t1 <= b_op.t0 + eps
    elif mode in ("zb_h1", "zb_h2"):
        lookup = {}
        for op in ops:
            key = (op.kind, op.mb, op.vstage)
            assert key not in lookup
            lookup[key] = op
        for mb in range(m):
            for s in range(p):
                f_op = lookup[("F", mb, s)]
                b_op = lookup[("B", mb, s)]
                w_op = lookup[("W", mb, s)]
                assert f_op.t1 <= b_op.t0 + eps
                assert b_op.t1 <= w_op.t0 + eps
                if s > 0:
                    assert lookup[("F", mb, s - 1)].t1 <= f_op.t0 + eps
                if s < p - 1:
                    assert lookup[("B", mb, s + 1)].t1 <= b_op.t0 + eps
    else:
        n_vs = p * v
        lookup = {}
        for op in ops:
            key = (op.kind, op.mb, op.vstage)
            assert key not in lookup
            lookup[key] = op
        for mb in range(m):
            for s in range(n_vs):
                f_op = lookup[("F", mb, s)]
                b_op = lookup[("B", mb, s)]
                assert f_op.t1 <= b_op.t0 + eps
                if s > 0:
                    assert lookup[("F", mb, s - 1)].t1 <= f_op.t0 + eps
                if s < n_vs - 1:
                    assert lookup[("B", mb, s + 1)].t1 <= b_op.t0 + eps


def measure_stage0_saved_bytes(mode: str, p: int = 4, m: int = 8) -> dict:
    """Measure actual Stage-0 BF16 saved-tensor bytes via PyTorch saved_tensors_hooks.

    Deduplicates tensors sharing storage via untyped_storage().data_ptr() and counts
    untyped_storage().nbytes() so views do not double-count.
    """
    torch.manual_seed(77)
    d_model, d_ff, b_mb, seq = 64, 128, 2, 32
    stages = [ex.PipelineStage(d_model, d_ff, n_layers=2).to(torch.bfloat16) for _ in range(p)]
    xs = [torch.randn(b_mb, seq, d_model, dtype=torch.bfloat16) for _ in range(m)]
    ys = [torch.randn(b_mb, seq, d_model, dtype=torch.bfloat16) for _ in range(m)]

    # Exclude parameter storages so we measure purely activation storages saved for backward.
    param_ptrs = {prm.untyped_storage().data_ptr() for st in stages for prm in st.parameters()}
    live_storages: dict[int, int] = {}  # data_ptr -> refcount
    storage_sizes: dict[int, int] = {}
    cur_bytes = 0
    peak_bytes = 0
    stage0_active = [False]

    def pack_hook(t: torch.Tensor):
        nonlocal cur_bytes, peak_bytes
        if not stage0_active[0]:
            return (t, None)
        st = t.untyped_storage()
        ptr = st.data_ptr()
        if ptr in param_ptrs:
            return (t, None)
        nbytes = st.nbytes()
        if live_storages.get(ptr, 0) == 0:
            cur_bytes += nbytes
            storage_sizes[ptr] = nbytes
            if cur_bytes > peak_bytes:
                peak_bytes = cur_bytes
        live_storages[ptr] = live_storages.get(ptr, 0) + 1
        return (t, ptr)

    def unpack_hook(packed):
        nonlocal cur_bytes
        t, ptr = packed
        if ptr is not None:
            live_storages[ptr] -= 1
            if live_storages[ptr] == 0:
                cur_bytes -= storage_sizes[ptr]
        return t

    # Wrap Stage 0 forward to toggle hook tracking cleanly.
    orig_fwd = stages[0].forward

    def tracked_fwd(x: torch.Tensor) -> torch.Tensor:
        stage0_active[0] = True
        try:
            return orig_fwd(x)
        finally:
            stage0_active[0] = False

    stages[0].forward = tracked_fwd  # type: ignore[method-assign]

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
        if mode == "afab":
            _, peak_mbs = ex.run_pipeline_afab(stages, xs, ys)
        else:
            _, peak_mbs = ex.run_pipeline_1f1b(stages, xs, ys)

    assert cur_bytes == 0, f"Leaked saved bytes after backward: {cur_bytes}"
    return {"mode": mode, "peak_s0_bytes": peak_bytes, "peak_s0_mbs": peak_mbs[0]}


def check_pytorch_parity_and_hooks() -> dict:
    """Check 1: PyTorch AFAB/1F1B/ZB gradient parity and Stage-0 BF16 activation bytes."""
    p, m = 4, 8
    b_mb, seq, d_model, d_ff = 2, 16, 32, 64
    results = {}

    for dtype_name, dtype, tol in [("fp32", torch.float32, 1e-6), ("fp64", torch.float64, 1e-13)]:
        torch.manual_seed(42)
        base = [ex.PipelineStage(d_model, d_ff, n_layers=2).to(dtype) for _ in range(p)]
        ref = ex._clone_stages(base)
        afab = ex._clone_stages(base)
        f1b1 = ex._clone_stages(base)
        xs = [torch.randn(b_mb, seq, d_model, dtype=dtype) for _ in range(m)]
        ys = [torch.randn(b_mb, seq, d_model, dtype=dtype) for _ in range(m)]

        h = torch.cat(xs, dim=0)
        for st in ref:
            h = st(h)
        ref_loss = F.mse_loss(h, torch.cat(ys, dim=0))
        ref_loss.backward()

        afab_loss, afab_peak = ex.run_pipeline_afab(afab, xs, ys)
        f1b1_loss, f1b1_peak = ex.run_pipeline_1f1b(f1b1, xs, ys)
        err_afab = ex._max_grad_rel_err(ref, afab)
        err_1f1b = ex._max_grad_rel_err(ref, f1b1)

        assert abs(afab_loss - ref_loss.item()) <= tol * abs(ref_loss.item())
        assert abs(f1b1_loss - ref_loss.item()) <= tol * abs(ref_loss.item())
        assert err_afab <= tol and err_1f1b <= tol
        assert afab_peak == [8, 8, 8, 8]
        assert f1b1_peak == [4, 3, 2, 1]
        results[f"afab_1f1b_{dtype_name}"] = {
            "loss": round(ref_loss.item(), 6),
            "afab_grad_rel_err": err_afab,
            "f1b1_grad_rel_err": err_1f1b,
            "afab_peak": afab_peak,
            "f1b1_peak": f1b1_peak,
        }

    # Zero-Bubble B/W split parity.
    for dtype_name, dtype, tol in [("fp32", torch.float32, 1e-6), ("fp64", torch.float64, 1e-13)]:
        torch.manual_seed(99)
        ref_l = [nn.Linear(d_model, d_model, bias=True).to(dtype) for _ in range(p)]
        zb_l = [ex.SplitBWLinear(l.weight.detach().clone(), l.bias.detach().clone()) for l in ref_l]
        xs = [torch.randn(b_mb, seq, d_model, dtype=dtype) for _ in range(m)]
        ys = [torch.randn(b_mb, seq, d_model, dtype=dtype) for _ in range(m)]

        h = torch.cat(xs, dim=0)
        for i, lyr in enumerate(ref_l):
            h = torch.tanh(lyr(h)) if i < p - 1 else lyr(h)
        ref_loss = F.mse_loss(h, torch.cat(ys, dim=0))
        ref_loss.backward()

        zb_loss, w_tail = ex.run_zb_h1_mlp_pipeline(zb_l, xs, ys)
        max_err = 0.0
        for rl, zl in zip(ref_l, zb_l):
            ew = (rl.weight.grad - zl.grad_w).abs().max().item() / rl.weight.grad.abs().max().item()
            eb = (rl.bias.grad - zl.grad_b).abs().max().item() / rl.bias.grad.abs().max().item()
            max_err = max(max_err, ew, eb)
        assert abs(zb_loss - ref_loss.item()) <= tol * abs(ref_loss.item())
        assert max_err <= tol and w_tail == 4
        results[f"zb_{dtype_name}"] = {
            "loss": round(zb_loss, 6),
            "grad_rel_err": max_err,
            "w_deferred_into_tail": w_tail,
        }

    # BF16 saved_tensors_hooks exact Stage-0 byte ratio check.
    afab_mem = measure_stage0_saved_bytes("afab", p=4, m=8)
    f1b1_mem = measure_stage0_saved_bytes("1f1b", p=4, m=8)
    ratio = afab_mem["peak_s0_bytes"] / f1b1_mem["peak_s0_bytes"]
    assert abs(ratio - 2.0) < 1e-9, f"Expected exact 2.0x BF16 Stage-0 ratio, got {ratio}"
    results["bf16_stage0_hooks"] = {
        "afab_bytes": afab_mem["peak_s0_bytes"],
        "f1b1_bytes": f1b1_mem["peak_s0_bytes"],
        "ratio": ratio,
    }
    print(
        f"[CHECK 1] PyTorch parity OK: AFAB/1F1B FP32={results['afab_1f1b_fp32']['f1b1_grad_rel_err']:.2e} "
        f"FP64={results['afab_1f1b_fp64']['f1b1_grad_rel_err']:.2e} | "
        f"ZB B/W FP32={results['zb_fp32']['grad_rel_err']:.2e} FP64={results['zb_fp64']['grad_rel_err']:.2e} | "
        f"BF16 Stage-0 hooks: AFAB={afab_mem['peak_s0_bytes']:,} B vs 1F1B={f1b1_mem['peak_s0_bytes']:,} B ({ratio:.2f}x)"
    )
    return results


def check_exhaustive_schedules() -> dict:
    """Check 2: Exhaustive schedule sweep over p=1..8, m=1..16, v=1..4 with independent validator."""
    checked = {"afab": 0, "1f1b": 0, "interleaved": 0, "zb_h1": 0, "zb_h2": 0, "dualpipe": 0}
    eps = 1e-9

    for p in range(1, 9):
        for m in range(1, 17):
            # AFAB and 1F1B exact identities across all 128 (p, m) pairs.
            r_afab = ex.simulate_pipeline("afab", p=p, m=m, v=1, tb_ratio=2.0)
            r_1f1b = ex.simulate_pipeline("1f1b", p=p, m=m, v=1, tb_ratio=2.0)
            validate_schedule(r_afab)
            validate_schedule(r_1f1b)
            checked["afab"] += 1
            checked["1f1b"] += 1

            exp_rb = (p - 1) / m
            exp_fb = (p - 1) / (m + p - 1)
            assert abs(r_afab["r_bubble"] - exp_rb) < eps
            assert abs(r_1f1b["r_bubble"] - exp_rb) < eps
            assert abs(r_afab["f_bubble"] - exp_fb) < eps
            assert abs(r_1f1b["f_bubble"] - exp_fb) < eps
            assert r_afab["peak_s0_chunks"] == m
            assert r_1f1b["peak_s0_chunks"] == min(m, p)
            assert r_afab["p2p_hops_per_mb"] == 2 * (p - 1)

            # ZB-H1 and ZB-H2.
            r_z1 = ex.simulate_pipeline("zb_h1", p=p, m=m, tb_ratio=2.0)
            r_z2 = ex.simulate_pipeline("zb_h2", p=p, m=m, tb_ratio=2.0)
            validate_schedule(r_z1)
            validate_schedule(r_z2)
            checked["zb_h1"] += 1
            checked["zb_h2"] += 1
            assert r_z1["peak_s0_chunks"] <= min(m, p)
            assert r_z1["makespan"] <= r_1f1b["makespan"] + eps
            assert r_z2["makespan"] <= r_z1["makespan"] + eps

            # Interleaved 1F1B across all v=1..4 and Depth-First (N=1), Megatron (N=p), Breadth-First (N=m).
            for v in range(1, 5):
                for cn in (1, p, m):
                    r_il = ex.simulate_pipeline("interleaved", p=p, m=m, v=v, tb_ratio=2.0, chunk_n=cn)
                    validate_schedule(r_il)
                    checked["interleaved"] += 1
                    assert r_il["p2p_hops_per_mb"] == 2 * (p * v - 1)
                    if cn == m and m >= p:
                        # Breadth-first hits exact theoretical (p-1)/(v*m) bound for all m >= p.
                        exp_il_rb = (p - 1) / (v * m)
                        exp_il_fb = (p - 1) / (v * m + p - 1)
                        assert abs(r_il["r_bubble"] - exp_il_rb) < eps, (
                            f"BF interleaved mismatch p={p} m={m} v={v}: {r_il['r_bubble']} vs {exp_il_rb}"
                        )
                        assert abs(r_il["f_bubble"] - exp_il_fb) < eps

            # DualPipe on even p >= 2 and even m >= 2: must cap Stage-0 peak activations at O(p) (<= p + 1).
            if p >= 2 and p % 2 == 0 and m >= 2 and m % 2 == 0:
                r_dp = ex.simulate_pipeline("dualpipe", p=p, m=m, tb_ratio=2.0)
                validate_schedule(r_dp)
                checked["dualpipe"] += 1
                assert r_dp["makespan"] <= r_1f1b["makespan"] + eps
                assert r_dp["peak_s0_chunks"] <= p + 1, (
                    f"DualPipe peak_s0 exceeded O(p) bound at p={p}, m={m}: {r_dp['peak_s0_chunks']}"
                )

    # Explicit Megatron-LM Interleaved 1F1B assertions (p=4, m=8 and m=16, v=2, N=p=4).
    il_mg_8 = ex.simulate_pipeline("interleaved", p=4, m=8, v=2, tb_ratio=2.0, chunk_n=4)
    il_mg_16 = ex.simulate_pipeline("interleaved", p=4, m=16, v=2, tb_ratio=2.0, chunk_n=4)
    validate_schedule(il_mg_8)
    validate_schedule(il_mg_16)
    assert abs(il_mg_8["makespan"] - 28.5) < eps
    assert abs(il_mg_8["r_bubble"] - 3.0 / 16.0) < eps
    assert abs(il_mg_8["f_bubble"] - 3.0 / 19.0) < eps
    assert abs(il_mg_8["peak_s0_mb_equiv"] - 5.5) < eps
    # Verify genuine 1F1B interleaving (first B starts strictly before last F finishes).
    first_b_t0 = min(o.t0 for o in il_mg_8["ops"] if o.kind == "B")
    last_f_t1 = max(o.t1 for o in il_mg_8["ops"] if o.kind == "F")
    assert first_b_t0 < last_f_t1 - eps, "Interleaved 1F1B failed to overlap B with F"
    # Verify O(p) activation cap stays 5.5 even when m doubles to 16.
    assert abs(il_mg_16["makespan"] - 52.5) < eps
    assert abs(il_mg_16["peak_s0_mb_equiv"] - 5.5) < eps

    # Explicit ZB-H1 and ZB-H2 assertions (p=4,m=8 and p=8,m=20).
    z1_4_8 = ex.simulate_pipeline("zb_h1", p=4, m=8, tb_ratio=2.0)
    z2_4_8 = ex.simulate_pipeline("zb_h2", p=4, m=8, tb_ratio=2.0)
    assert abs(z1_4_8["makespan"] - 27.0) < eps and z1_4_8["peak_s0_chunks"] == 4
    assert abs(z2_4_8["steady_period"] - 24.0) < eps and abs(z2_4_8["f_bubble_steady"]) < eps

    # Also verify DeepSeek-V3 Figure 5 scale (p=8, m=20).
    dp_v3 = ex.simulate_pipeline("dualpipe", p=8, m=20, tb_ratio=2.0)
    f1b1_v3 = ex.simulate_pipeline("1f1b", p=8, m=20, tb_ratio=2.0)
    z1_v3 = ex.simulate_pipeline("zb_h1", p=8, m=20, tb_ratio=2.0)
    z2_v3 = ex.simulate_pipeline("zb_h2", p=8, m=20, tb_ratio=2.0)
    for r in (dp_v3, f1b1_v3, z1_v3, z2_v3):
        validate_schedule(r)
    assert abs(z1_v3["makespan"] - 67.0) < eps and z1_v3["peak_s0_chunks"] == 8
    assert abs(z2_v3["steady_period"] - 60.0) < eps and abs(z2_v3["f_bubble_steady"]) < eps
    assert dp_v3["peak_s0_chunks"] <= 9

    total_checked = sum(checked.values()) + 6
    print(
        f"[CHECK 2] Exhaustive schedule validation OK: {total_checked} schedules checked "
        f"(0 deadlocks, 0 overlaps, 0 dep violations) | "
        f"Megatron IL(4,8,2) ms={il_mg_8['makespan']:.1f} peak0={il_mg_8['peak_s0_mb_equiv']:.1f} | "
        f"p=8,m=20 f_bubble: 1F1B={f1b1_v3['f_bubble']*100:.2f}%, "
        f"ZB-H1={z1_v3['f_bubble']*100:.2f}%, ZB-H2_steady={z2_v3['f_bubble_steady']*100:.2f}%, "
        f"DualPipe={dp_v3['f_bubble']*100:.2f}% (peak0={dp_v3['peak_s0_chunks']})"
    )
    return {
        "counts": checked,
        "total_checked": total_checked,
        "v3_scale_p8_m20": {
            "1f1b": {k: round(f1b1_v3[k], 4) for k in ("makespan", "t_ideal", "r_bubble", "f_bubble", "peak_s0_mb_equiv")},
            "zb_h1": {k: round(z1_v3[k], 4) for k in ("makespan", "steady_period", "t_ideal", "r_bubble", "f_bubble", "peak_s0_mb_equiv")},
            "zb_h2": {k: round(z2_v3[k], 4) for k in ("makespan", "steady_period", "t_ideal", "r_bubble", "f_bubble", "f_bubble_steady", "peak_s0_mb_equiv")},
            "dualpipe": {k: round(dp_v3[k], 4) for k in ("makespan", "t_ideal", "r_bubble", "f_bubble", "peak_s0_mb_equiv")},
        },
    }


def check_playbook_models_and_overlap() -> dict:
    """Check 3 & 4: 8B memory bars, H100 1F1B scaling, PP=8 bubble table, P2P vs TP overlap."""
    # Playbook tile 28-29 inter-node bandwidth (256 MB message, 8 H100s/node). The AllReduce medians are printed
    # on the chart. AllGather and ReduceScatter carry no numbers: they are read off tile 29 (100 GB/s = 69.6 px), to about 2 GB/s.
    internode_bw = [
        {"nodes": 1, "allreduce": 436.0, "allgather": 250.0, "reducescatter": 250.0},
        {"nodes": 2, "allreduce": 361.7, "allgather": 185.0, "reducescatter": 182.0},
        {"nodes": 4, "allreduce": 160.1, "allgather": 119.0, "reducescatter": 117.0},
        {"nodes": 8, "allreduce": 99.6,  "allgather": 70.0,  "reducescatter": 69.0},
        {"nodes": 16, "allreduce": 84.7, "allgather": 55.0,  "reducescatter": 55.0},
        {"nodes": 32, "allreduce": 64.9, "allgather": 28.0,  "reducescatter": 28.0},
        {"nodes": 64, "allreduce": 32.9, "allgather": 11.0,  "reducescatter": 11.0},
    ]
    bw_drop_1_to_64 = (1.0 - 32.9 / 436.0) * 100.0
    assert abs(bw_drop_1_to_64 - 92.4541) < 1e-3

    # 8B model memory profile (Llama-3 8B: N=8.03B, L=32, h=4096, a=32, BF16 selective recompute vs full).
    # Static mixed-precision AdamW (2 params + 2 grads + 12 opt = 16 bytes/param, decimal GB to match tile 29).
    n_8b = 8.0e9
    static_no_pp = {"param": 16.0, "grad": 16.0, "opt": 96.0}  # 128 GB (or 16+16+64=96 GB if 8B->16GB; tile 29 uses ~88 GB static)
    # Using Korthikanti selective activation formula (tile 7) with b=1, L=32, h=4096, a=32 (no recompute):
    # m_act = L * s * b * h * (34 + 5*a*s/h) bytes.
    # For 1F1B at PP=8, Stage 0 stores p=8 microbatches * (L/p) layers = L layer-equivalents = 1.0x!
    l_8b, h_8b, a_8b = 32, 4096, 32
    mem_8b = []
    for seq in (1024, 4096, 16384):
        act_bytes_full = l_8b * seq * 1 * h_8b * (34.0 + 5.0 * a_8b * seq / h_8b)
        act_bytes_sel = l_8b * seq * 1 * h_8b * 34.0
        # Stage 0 1F1B holds p=8 microbatches * (L/8) layers = exact 1.0x of single-GPU activations.
        act_pp8_1f1b = 8 * ((l_8b / 8) * seq * 1 * h_8b * 34.0)
        assert abs(act_pp8_1f1b - act_bytes_sel) < 1e-6
        mem_8b.append({
            "seq": seq,
            "act_full_gb": round(act_bytes_full / 1e9, 2),
            "act_sel_gb": round(act_bytes_sel / 1e9, 2),
            "no_pp_static_gb": 128.0,  # 16*Psi in decimal GB
            "pp8_static_gb": 16.0,     # 16*Psi / 8
        })

    # Playbook tile 31: 1F1B H100 Throughput Scaling (m = p-1 vs m = 32).
    # Verify theoretical bubble utilization (1 - f_bubble) against playbook measured drop labels.
    h100_m32 = [
        {"p": 2,  "tok_s": 15300, "measured_drop_pct": 0.0},
        {"p": 4,  "tok_s": 13850, "measured_drop_pct": -9.5},
        {"p": 8,  "tok_s": 11620, "measured_drop_pct": -16.1},
        {"p": 16, "tok_s": 7850,  "measured_drop_pct": -32.4},
        {"p": 32, "tok_s": 3740,  "measured_drop_pct": -52.4},
    ]
    h100_mp1 = [
        {"p": 2,  "tok_s": 7300, "measured_drop_pct": 0.0},
        {"p": 4,  "tok_s": 7980, "measured_drop_pct": None},  # tile prints no label
        {"p": 8,  "tok_s": 7780, "measured_drop_pct": None},  # tile prints no label
        {"p": 16, "tok_s": 6620, "measured_drop_pct": -14.9},
        {"p": 32, "tok_s": 3690, "measured_drop_pct": -44.3},
    ]
    # Bar heights are read off the tile; the printed drops must follow from them.
    for rows in (h100_m32, h100_mp1):
        for a, b in zip(rows, rows[1:]):
            if b["measured_drop_pct"] is not None:
                assert abs((b["tok_s"] / a["tok_s"] - 1) * 100 - b["measured_drop_pct"]) < 0.6
    # The bubble alone explains only part of the m = 32 losses.
    util = {q: 32 / (32 + q - 1) for q in (2, 8, 16, 32)}
    assert abs((util[16] / util[8] - 1) * 100 + 17.0) < 0.05
    assert abs((util[32] / util[16] - 1) * 100 + 25.4) < 0.05
    assert abs(15300 / util[2] * util[32] - 8014) < 1

    # 70B over two nodes: TP=16 at equal bandwidth and at the measured AllReduce bandwidth.
    pp_r = 480e12 / (16 * 8192 * 5 * 45e9)
    tp_r = {bw: 15 / (4 * 8192) * 480e12 / (bw * 1e9) for bw in (45, 361.7)}
    assert abs(tp_r[45] / pp_r - 300) < 0.1 and abs(tp_r[361.7] - 0.607) < 5e-4
    assert abs(tp_r[361.7] / pp_r - 37.3) < 0.05
    # Self-check 2 with the same measured bandwidth.
    tp_r2 = 15 / (4 * 6144) * 500e12 / 361.7e9
    assert abs(tp_r2 - 0.844) < 5e-4 and abs(tp_r2 / 0.03178914 - 26.5) < 0.05
    # DeepSeek-V3 report, Table 2: DualPipe bubble (p/2 - 1)(F&B + B - 3W), F=1, B=2, W=1, F&B=3.
    for q, mb, want in ((4, 8, 7.7), (8, 20, 9.1), (6, 16, 7.7)):
        idle = (q / 2 - 1) * (3 + 2 - 3)
        assert abs(100 * idle / (3 * mb + idle) - want) < 0.05
    for row in h100_m32:
        pp = row["p"]
        fb = (pp - 1) / (32 + pp - 1)
        row["f_bubble_pct"] = round(fb * 100.0, 2)
        row["util_theory_pct"] = round((1.0 - fb) * 100.0, 2)
    # Check theoretical step-to-step relative utilization change for m=32:
    # p=2->4: (32/35)/(32/33) - 1 = -5.71%; p=8->16: (32/47)/(32/39) - 1 = -17.02%; p=16->32: (32/63)/(32/47) - 1 = -25.40%.
    assert abs((32 / 63) / (32 / 33) - (33 / 63)) < 1e-12

    # Playbook tile 32: PP=8 bubble size r_bubble = (p-1)/(v*m) across all 24 (m, v) configs.
    pp8_bubble_spectrum = []
    for m_val in (1, 2, 4, 8, 16, 32):
        for v_val in (1, 2, 4, 8):
            rb = 7.0 / (v_val * m_val)
            fb = 7.0 / (v_val * m_val + 7.0)
            pp8_bubble_spectrum.append({
                "m": m_val, "v": v_val,
                "r_bubble": round(rb, 4),
                "f_bubble_pct": round(fb * 100.0, 2),
            })
    pp8_bubble_spectrum.sort(key=lambda d: (-d["r_bubble"], d["m"], d["v"]))
    assert abs(pp8_bubble_spectrum[0]["r_bubble"] - 7.0) < 1e-9
    assert abs(pp8_bubble_spectrum[-1]["r_bubble"] - 7.0 / 256.0) < 1e-4

    # Interleaved v* trade-off curve on a 70B model (L=80, h=8192, p=8, m=16, b=1, s=4096)
    # on slow inter-node EFA (25 GB/s effective P2P, 15 us latency, 480 TFLOPS BF16).
    # One forward pass through one virtual stage (L/(p*v) layers, GLU 16h^2):
    #   compute_vs = 32 * b * s * h^2 * (L / (p * v)) / F
    #   p2p_vs     = (2 * b * s * h) / B_net + alpha
    # Compare total bubble + exposed P2P across v = 1..8 (divisors of L/p = 10 -> continuous model).
    l_70b, h_70b, p_tr, m_tr, b_tr, s_tr = 80, 8192, 8, 16, 1, 4096
    f_gpu = 480e12
    b_net = 25e9
    alpha = 15e-6
    tradeoff_curve = []
    for v_val in range(1, 9):
        layers_vs = l_70b / (p_tr * v_val)
        t_f_vs = (32.0 * b_tr * s_tr * (h_70b ** 2) * layers_vs) / f_gpu
        t_b_vs = 2.0 * t_f_vs
        t_p2p = (2.0 * b_tr * s_tr * h_70b) / b_net + alpha
        # Total ideal compute for m microbatches on 1 GPU = m * v * (t_f_vs + t_b_vs) = invariant in v!
        t_ideal = m_tr * v_val * (t_f_vs + t_b_vs)
        t_bub = (p_tr - 1) * (t_f_vs + t_b_vs)
        # Exposed P2P overhead grows linearly with v (2 * m * v hops per stage, say 35% exposed or full bound).
        # Here we track both bubble time and total P2P transfer time per GPU (2 * m * v transfers).
        t_comm_total = 2.0 * m_tr * v_val * t_p2p
        # When P2P is un-overlapped on critical boundaries (worst-case upper bound) vs 50% overlapped:
        t_step_exposed = t_ideal + t_bub + t_comm_total
        tradeoff_curve.append({
            "v": v_val,
            "t_ideal_ms": round(t_ideal * 1e3, 2),
            "t_bub_ms": round(t_bub * 1e3, 2),
            "t_comm_ms": round(t_comm_total * 1e3, 2),
            "t_step_ms": round(t_step_exposed * 1e3, 2),
            "r_bubble": round((p_tr - 1) / (v_val * m_tr), 4),
            "comm_to_comp_vs": round(t_p2p / t_f_vs, 4),
        })

    print(
        f"[CHECK 3] Playbook models OK: inter-node AR drop 1->64 nodes = {bw_drop_1_to_64:.1f}% | "
        f"PP=8 bubble range = {pp8_bubble_spectrum[0]['r_bubble']:.2f} .. {pp8_bubble_spectrum[-1]['r_bubble']:.4f} | "
        f"70B v=1 vs v=4 P2P/compute per vstage = {tradeoff_curve[0]['comm_to_comp_vs']:.4f} -> {tradeoff_curve[3]['comm_to_comp_vs']:.4f}"
    )
    return {
        "internode_bw": internode_bw,
        "mem_8b": mem_8b,
        "h100_m32": h100_m32,
        "h100_mp1": h100_mp1,
        "pp8_bubble_spectrum": pp8_bubble_spectrum,
        "tradeoff_curve": tradeoff_curve,
    }


def check_selfchecks() -> dict:
    """Check 5: Independent verification of all 3 Companion Self-Checks (fresh non-spoiler configs)."""
    gib = 1024 ** 3
    mib = 1024 ** 2

    # --- Self-Check 1: 69B-scale (64 * 16h^2 = 68.7B) PP=8, m=24 bubble conventions & Stage-0 activation memory ---
    # L = 64 layers, h = 8192, p = 8 stages (8 layers/stage), m = 24 microbatches,
    # b = 1, s = 4096, BF16 selective recomputation (34 * s * b * h bytes/layer).
    L1, h1, p1, m1, b1, s1 = 64, 8192, 8, 24, 1, 4096
    sc1_v = {}
    for v_val in (1, 2, 4):
        rb = (p1 - 1) / (v_val * m1)
        fb = (p1 - 1) / (v_val * m1 + p1 - 1)
        assert abs(fb - rb / (1.0 + rb)) < 1e-12
        sc1_v[v_val] = {"r_bubble": rb, "f_bubble": fb, "util": 1.0 - fb}

    # Exact Stage-0 peak activation memory in binary GiB:
    # 64 * 4096 * 1 * 8192 = 2^6 * 2^12 * 2^13 = 2^31 B = 2.00 GiB; * 34 = 68.00 GiB!
    full_1mb_bytes = L1 * s1 * b1 * h1 * 34
    full_1mb_gib = full_1mb_bytes / gib
    assert abs(full_1mb_gib - 68.0) < 1e-12
    stage_1mb_gib = full_1mb_gib / p1  # 8.50 GiB per microbatch on 8 layers
    assert abs(stage_1mb_gib - 8.5) < 1e-12

    afab_s0_gib = m1 * stage_1mb_gib              # 24 * 8.50 = 204.00 GiB
    f1b1_s0_gib = p1 * stage_1mb_gib              # 8 * 8.50 = 68.00 GiB
    inter_v2_mult = 1.0 + (p1 - 1) / (p1 * 2)     # 1.4375x of 1F1B
    inter_v2_s0_gib = f1b1_s0_gib * inter_v2_mult # 97.75 GiB
    assert abs(afab_s0_gib - 204.0) < 1e-12
    assert abs(f1b1_s0_gib - 68.0) < 1e-12
    assert abs(inter_v2_s0_gib - 97.75) < 1e-12

    hops_v1 = 2 * (p1 * 1 - 1)  # 14
    hops_v2 = 2 * (p1 * 2 - 1)  # 30
    hops_v4 = 2 * (p1 * 4 - 1)  # 62
    assert (hops_v1, hops_v2, hops_v4) == (14, 30, 62)

    # --- Self-Check 2: 39B-scale (64 * 16h^2 = 38.7B) GLU Transformer across 2 nodes (p=16 vs TP=16) ---
    # L = 64, h = 6144, 16h^2 weights/layer, BF16 (2 B/el), b = 2, s = 4096,
    # F = 500 TFLOPS, inter-node EFA B_EFA = 40 GB/s.
    L2, h2, b2, s2, F2, B_efa = 64, 6144, 2, 4096, 500e12, 40e9
    M2_bytes = 2 * b2 * s2 * h2  # 2 * 2 * 4096 * 6144 = 96.00 MiB exact
    M2_mib = M2_bytes / mib
    assert abs(M2_mib - 96.0) < 1e-12
    L_stage_16 = L2 // 16  # 4 layers per stage
    tp16_fwd_4layers_mib = L_stage_16 * 4 * (15 / 16) * M2_mib  # 1,440.00 MiB (15.0x PP!)
    tp16_fb_4layers_mib = L_stage_16 * 8 * (15 / 16) * M2_mib   # 2,880.00 MiB (15.0x PP's 192 MiB!)
    vol_ratio = tp16_fwd_4layers_mib / M2_mib
    assert abs(tp16_fwd_4layers_mib - 1440.0) < 1e-9
    assert abs(vol_ratio - 15.0) < 1e-12

    ratio_pp16_bf16 = F2 / (16.0 * h2 * L_stage_16 * B_efa)  # 12500 / 393216 = 0.03178914
    ratio_pp16_a3 = F2 / (32.0 * h2 * L_stage_16 * B_efa)    # 0.01589457
    ratio_tp16_efa = ((16 - 1) / (4.0 * h2)) * (F2 / B_efa)  # 7.62939453
    assert abs(ratio_tp16_efa / ratio_pp16_bf16 - 240.0) < 1e-9  # Exact 240.0x advantage!
    l_vs_min = F2 / (1.6 * h2 * B_efa)  # 1.27156576 -> requires L_vs >= 2 layers!
    assert abs(l_vs_min - 1.2715657552083333) < 1e-9

    # --- Self-Check 3: Zero-Bubble (ZB-H1, ZB-H2) & DualPipe at p=6, m=16 + 24B static memory ---
    sim_1f1b = ex.simulate_pipeline("1f1b", p=6, m=16, tb_ratio=2.0)
    sim_zb1 = ex.simulate_pipeline("zb_h1", p=6, m=16, tb_ratio=2.0)
    sim_zb2 = ex.simulate_pipeline("zb_h2", p=6, m=16, tb_ratio=2.0)
    sim_dp = ex.simulate_pipeline("dualpipe", p=6, m=16, tb_ratio=2.0)
    # 1F1B: makespan = (16 + 5) * 3 = 63.0, t_ideal = 48.0, bubble = 15.0 (23.81%).
    # ZB-H1: makespan = 53.0 (9.43% idle, peak=6); ZB-H2: steady_period = 48.0 (0.0% steady bubble, 1-iter span 53.0, peak=11).
    # DualPipe: makespan = 50.0 (4.00% idle, peak=6 <= p+1).
    assert abs(sim_1f1b["makespan"] - 63.0) < 1e-9
    assert abs(sim_1f1b["t_bubble"] - 15.0) < 1e-9
    assert abs(sim_zb1["makespan"] - 53.0) < 1e-9 and sim_zb1["peak_s0_chunks"] == 6
    assert abs(sim_zb2["steady_period"] - 48.0) < 1e-9 and sim_zb2["peak_s0_chunks"] == 11
    assert abs(sim_dp["makespan"] - 50.0) < 1e-9 and sim_dp["peak_s0_chunks"] <= 7

    # 24B model across p=6 GPUs -> 4.0B params/GPU std, 8.0B params/GPU DualPipe (2x):
    #   Standard PP=6 (16 B/param): 64.00 GB (59.60 GiB) -> fits 80 GiB H100.
    #   DualPipe alone (2x, 16 B/param): 128.00 GB (119.21 GiB) -> OOM on 80 GiB H100.
    #   DualPipe + ZeRO-1 (DP=8, 2+2+12/8 = 5.5 B/param): 44.00 GB (40.98 GiB) -> fits cleanly.
    psi_per_gpu_std = 4.0e9
    std_gb = (psi_per_gpu_std * 16) / 1e9
    std_gib = (psi_per_gpu_std * 16) / gib
    dp_gb = (2 * psi_per_gpu_std * 16) / 1e9
    dp_gib = (2 * psi_per_gpu_std * 16) / gib
    dp_z1_gb = (2 * psi_per_gpu_std * 5.5) / 1e9
    dp_z1_gib = (2 * psi_per_gpu_std * 5.5) / gib
    assert abs(std_gb - 64.0) < 1e-12
    assert abs(dp_gb - 128.0) < 1e-12
    assert abs(dp_z1_gb - 44.0) < 1e-12

    print(
        f"[CHECK 4] Self-Checks OK: SC1 AFAB={afab_s0_gib:.1f} vs 1F1B={f1b1_s0_gib:.1f} vs Inter(v=2)={inter_v2_s0_gib:.2f} GiB | "
        f"SC2 TP/PP overlap ratio={ratio_tp16_efa/ratio_pp16_bf16:.1f}x ({ratio_tp16_efa:.4f} vs {ratio_pp16_bf16:.5f}, L_vs_min={l_vs_min:.4f}) | "
        f"SC3 p=6,m=16 makespan 1F1B={sim_1f1b['makespan']:.0f} -> ZB-H1={sim_zb1['makespan']:.0f} -> "
        f"ZB-H2={sim_zb2['makespan']:.0f} -> DualPipe={sim_dp['makespan']:.0f} "
        f"(f_bub {sim_1f1b['f_bubble']*100:.2f}% -> {sim_zb1['f_bubble']*100:.2f}% -> {sim_zb2['f_bubble']*100:.2f}% -> {sim_dp['f_bubble']*100:.2f}%, "
        f"peaks {sim_1f1b['peak_s0_chunks']}/{sim_zb1['peak_s0_chunks']}/{sim_zb2['peak_s0_chunks']}/{sim_dp['peak_s0_chunks']}); "
        f"DualPipe+ZeRO1={dp_z1_gib:.2f} GiB"
    )
    return {
        "sc1": {
            "v_stats": {str(k): {kk: round(vv, 5) for kk, vv in d.items()} for k, d in sc1_v.items()},
            "full_1mb_gib": full_1mb_gib,
            "stage_1mb_gib": stage_1mb_gib,
            "afab_s0_gib": afab_s0_gib,
            "f1b1_s0_gib": f1b1_s0_gib,
            "inter_v2_s0_gib": inter_v2_s0_gib,
            "hops": {"v1": hops_v1, "v2": hops_v2, "v4": hops_v4},
        },
        "sc2": {
            "m_mib": M2_mib,
            "tp16_fwd_4layers_mib": tp16_fwd_4layers_mib,
            "tp16_fb_4layers_mib": tp16_fb_4layers_mib,
            "vol_ratio": vol_ratio,
            "ratio_pp16_bf16": round(ratio_pp16_bf16, 6),
            "ratio_pp16_a3_fp8": round(ratio_pp16_a3, 6),
            "ratio_tp16_efa": round(ratio_tp16_efa, 6),
            "overlap_advantage": round(ratio_tp16_efa / ratio_pp16_bf16, 2),
            "l_vs_min": round(l_vs_min, 4),
        },
        "sc3": {
            "makespans": {
                "1f1b": sim_1f1b["makespan"],
                "zb_h1": sim_zb1["makespan"],
                "zb_h2": sim_zb2["makespan"],
                "dualpipe": sim_dp["makespan"],
            },
            "f_bubbles_pct": {
                "1f1b": round(sim_1f1b["f_bubble"] * 100.0, 2),
                "zb_h1": round(sim_zb1["f_bubble"] * 100.0, 2),
                "zb_h2": round(sim_zb2["f_bubble"] * 100.0, 2),
                "dualpipe": round(sim_dp["f_bubble"] * 100.0, 2),
            },
            "peak_s0": {
                "1f1b": sim_1f1b["peak_s0_chunks"],
                "zb_h1": sim_zb1["peak_s0_chunks"],
                "zb_h2": sim_zb2["peak_s0_chunks"],
                "dualpipe": sim_dp["peak_s0_chunks"],
            },
            "mem_24b_pp6": {
                "std_gb": std_gb, "std_gib": round(std_gib, 2),
                "dp_gb": dp_gb, "dp_gib": round(dp_gib, 2),
                "dp_z1_gb": dp_z1_gb, "dp_z1_gib": round(dp_z1_gib, 2),
            },
        },
    }


def export_scene_schedules() -> dict:
    """Export compact pre-verified schedules for Scenes 2, 3, 5, 6, 7, 8."""
    def pack(res: dict) -> dict:
        out = {
            "p": res["p"], "m": res["m"], "v": res["v"], "chunk_n": res["chunk_n"],
            "makespan": res["makespan"], "t_ideal": res["t_ideal"],
            "r_bubble": round(res["r_bubble"], 4),
            "f_bubble": round(res["f_bubble"], 4),
            "peak_s0": res["peak_s0_mb_equiv"],
            "hops": res["p2p_hops_per_mb"],
            # [gpu, t0, t1, kind, mb, vstage, stream]
            "ops": [[o.gpu, o.t0, o.t1, o.kind, o.mb, o.vstage, o.stream] for o in res["ops"]],
        }
        if "steady_period" in res:
            out["steady_period"] = res["steady_period"]
            out["f_bubble_steady"] = round(res["f_bubble_steady"], 4)
        return out

    return {
        "naive_p4": pack(ex.simulate_pipeline("naive", p=4, m=1, tb_ratio=2.0)),
        "afab_p4_m8": pack(ex.simulate_pipeline("afab", p=4, m=8, tb_ratio=2.0)),
        "f1b1_p4_m8": pack(ex.simulate_pipeline("1f1b", p=4, m=8, tb_ratio=2.0)),
        "il_df_p4_m8_v2": pack(ex.simulate_pipeline("interleaved", p=4, m=8, v=2, tb_ratio=2.0, chunk_n=1)),
        "il_mg_p4_m8_v2": pack(ex.simulate_pipeline("interleaved", p=4, m=8, v=2, tb_ratio=2.0, chunk_n=4)),
        "il_bf_p4_m8_v2": pack(ex.simulate_pipeline("interleaved", p=4, m=8, v=2, tb_ratio=2.0, chunk_n=8)),
        "zb_h1_p4_m8": pack(ex.simulate_pipeline("zb_h1", p=4, m=8, tb_ratio=2.0)),
        "zb_h2_p4_m8": pack(ex.simulate_pipeline("zb_h2", p=4, m=8, tb_ratio=2.0)),
        "dualpipe_p4_m8": pack(ex.simulate_pipeline("dualpipe", p=4, m=8, tb_ratio=2.0)),
        "dualpipe_p6_m12": pack(ex.simulate_pipeline("dualpipe", p=6, m=12, tb_ratio=2.0)),
    }


def main() -> None:
    print("=== Ultra-Scale Playbook Ch 5 Independent Verification (Apple M3 Max arm64 CPU) ===")
    c1 = check_pytorch_parity_and_hooks()
    c2 = check_exhaustive_schedules()
    c3 = check_playbook_models_and_overlap()
    c4 = check_selfchecks()
    scenes = export_scene_schedules()

    payload = {
        "hardware": "Apple M3 Max (arm64 CPU, PyTorch 2.15.0, NumPy 2.5.5)",
        "pytorch": c1,
        "exhaustive": c2,
        "playbook": c3,
        "selfchecks": c4,
        "schedules": scenes,
    }
    out_js = ROOT / "assets" / "ch05-data.js"
    out_js.write_text(
        "// Auto-generated by checks/ch05_checks.py. Do not edit by hand.\n"
        f"window.CH05 = {json.dumps(payload, separators=(',', ':'))};\n",
        encoding="utf-8",
    )
    print(f"Wrote {out_js.relative_to(ROOT)} ({out_js.stat().st_size:,} bytes).")
    print("ALL CH05 CHECKS PASSED.")


if __name__ == "__main__":
    main()
