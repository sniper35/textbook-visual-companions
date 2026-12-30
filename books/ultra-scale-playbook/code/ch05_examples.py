"""Chapter 5 runnable examples: Pipeline Parallelism (AFAB, 1F1B, Interleaved, Zero-Bubble, DualPipe).

Verified locally on Apple M3 Max (arm64 CPU) using PyTorch and NumPy.
Provides three region-marked listings embedded into ch05.html via tools/listings.py:
  1. afab_1f1b_step            Real PyTorch 4-stage AFAB and 1F1B execution with gradient parity
                               and Stage-0 live activation tracking.
  2. zb_bw_split               Real PyTorch B/W-split linear backward executing a 4-stage
                               Zero-Bubble ZB-H1 schedule with exact autograd parity.
  3. interleaved_dataflow_sim  Deadlock-free discrete-event simulator for Naive, AFAB, 1F1B,
                               Interleaved 1F1B (arbitrary p, m, v, depth/breadth N),
                               ZB-H1, ZB-H2, and bidirectional DualPipe schedules.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# [region: afab_1f1b_step]
class PipelineStage(nn.Module):
    """One pipeline stage holding a contiguous slice of residual MLP blocks."""

    def __init__(self, d_model: int, d_ff: int, n_layers: int = 2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff, bias=True),
                nn.GELU(),
                nn.Linear(d_ff, d_model, bias=True),
            )
            for _ in range(n_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = x + 0.25 * blk(x)
        return x


def run_pipeline_afab(
    stages: list[PipelineStage],
    microbatches: list[torch.Tensor],
    targets: list[torch.Tensor],
) -> tuple[float, list[int]]:
    """All-Forward-All-Backward (AFAB / GPipe) across p stages and m microbatches.

    Returns (mean_loss, peak_live_per_stage). Every stage retains all m activation
    graphs until the backward sweep begins, so peak_live[r] == m for all stages r.
    """
    p, m = len(stages), len(microbatches)
    for st in stages:
        st.zero_grad(set_to_none=True)

    # saved[r] stores (input_leaf, output_tensor) for every in-flight microbatch on stage r.
    saved: list[list[tuple[torch.Tensor, torch.Tensor]]] = [[] for _ in range(p)]
    live = [0] * p
    peak = [0] * p
    losses: list[torch.Tensor] = []

    # Phase 1: All m microbatches run forward across stages 0 .. p-1.
    for mb in range(m):
        act = microbatches[mb]
        for r in range(p):
            inp = act.detach().requires_grad_(r > 0)
            out = stages[r](inp)
            saved[r].append((inp, out))
            live[r] += 1
            peak[r] = max(peak[r], live[r])
            act = out
        losses.append(F.mse_loss(act, targets[mb]) / m)

    # Phase 2: All m microbatches run backward across stages p-1 .. 0.
    total_loss = sum(float(l.item()) for l in losses)
    for mb in range(m):
        inp_last, out_last = saved[p - 1][mb]
        losses[mb].backward()
        grad_in = inp_last.grad
        live[p - 1] -= 1
        for r in range(p - 2, -1, -1):
            inp_r, out_r = saved[r][mb]
            out_r.backward(grad_in)
            grad_in = inp_r.grad
            live[r] -= 1
    return total_loss, peak


def run_pipeline_1f1b(
    stages: list[PipelineStage],
    microbatches: list[torch.Tensor],
    targets: list[torch.Tensor],
) -> tuple[float, list[int]]:
    """One-Forward-One-Backward (1F1B) across p stages and m microbatches.

    Stage r runs warmup_r = min(m, p - r) forwards before entering steady-state 1F1B,
    capping peak live microbatch activations on Stage 0 at min(m, p) instead of m.
    """
    p, m = len(stages), len(microbatches)
    for st in stages:
        st.zero_grad(set_to_none=True)

    # Inter-stage P2P buffers (forward activations going r -> r+1, grads going r+1 -> r).
    fwd_in: list[deque[torch.Tensor]] = [deque() for _ in range(p)]
    bwd_in: list[deque[torch.Tensor]] = [deque() for _ in range(p)]
    saved: list[deque[tuple[torch.Tensor, torch.Tensor]]] = [deque() for _ in range(p)]
    for mb in range(m):
        fwd_in[0].append(microbatches[mb])

    fwd_done = [0] * p
    bwd_done = [0] * p
    peak = [0] * p
    losses: deque[torch.Tensor] = deque()
    total_loss = 0.0

    # Round-robin step simulator executing ready 1F1B transitions on every stage.
    while min(bwd_done) < m:
        progressed = False
        for r in range(p):
            cap = p - r  # Stage r caps in-flight microbatches at p - r.
            can_bwd = (bwd_done[r] < fwd_done[r]) and (r == p - 1 or len(bwd_in[r]) > 0)
            can_fwd = (fwd_done[r] < m) and (len(fwd_in[r]) > 0) and (len(saved[r]) < cap)
            if can_bwd and (len(saved[r]) >= cap or not can_fwd):
                inp_r, out_r = saved[r].popleft()
                if r == p - 1:
                    losses.popleft().backward()
                else:
                    out_r.backward(bwd_in[r].popleft())
                if r > 0:
                    bwd_in[r - 1].append(inp_r.grad)
                bwd_done[r] += 1
                progressed = True
            elif can_fwd:
                act = fwd_in[r].popleft()
                inp = act.detach().requires_grad_(r > 0)
                out = stages[r](inp)
                saved[r].append((inp, out))
                peak[r] = max(peak[r], len(saved[r]))
                if r == p - 1:
                    loss = F.mse_loss(out, targets[fwd_done[r]]) / m
                    total_loss += float(loss.item())
                    losses.append(loss)
                else:
                    fwd_in[r + 1].append(out)
                fwd_done[r] += 1
                progressed = True
        assert progressed, "1F1B scheduler stalled unexpectedly"
    return total_loss, peak
# [end]


# [region: zb_bw_split]
class SplitBWLinear:
    """Linear layer y = x @ W^T + b with explicit B (input-grad) and W (weight-grad) split.

    B computes grad_x = grad_y @ W immediately on the backward critical path so the
    previous pipeline stage can start without waiting for W.
    W computes grad_W = grad_y^T @ x and grad_b = sum(grad_y) asynchronously in any
    later idle pipeline slot before the optimizer step.
    """

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor) -> None:
        self.weight = weight  # (out_f, in_f)
        self.bias = bias      # (out_f,)
        self.grad_w = torch.zeros_like(weight)
        self.grad_b = torch.zeros_like(bias)
        self.w_queue: deque[tuple[torch.Tensor, torch.Tensor]] = deque()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)

    def backward_input(self, x_saved: torch.Tensor, grad_y: torch.Tensor) -> torch.Tensor:
        """Critical-path B step: returns grad_x and enqueues (x_saved, grad_y) for W."""
        self.w_queue.append((x_saved, grad_y))
        return grad_y @ self.weight

    def backward_weight(self) -> None:
        """Off-critical-path W step: accumulates grad_W and grad_b from oldest queued B."""
        x_saved, grad_y = self.w_queue.popleft()
        x2d = x_saved.reshape(-1, x_saved.shape[-1])
        g2d = grad_y.reshape(-1, grad_y.shape[-1])
        self.grad_w += g2d.t() @ x2d
        self.grad_b += g2d.sum(dim=0)


def run_zb_h1_mlp_pipeline(
    layers: list[SplitBWLinear],
    microbatches: list[torch.Tensor],
    targets: list[torch.Tensor],
) -> tuple[float, int]:
    """Execute a p-stage linear+tanh stack with decoupled B (critical path) and deferred W.

    Returns (mean_loss, w_deferred_into_tail) where w_deferred_into_tail counts W steps
    executed after the stage's last B step (filling the cooldown bubble).
    """
    p, m = len(layers), len(microbatches)
    for lyr in layers:
        lyr.grad_w.zero_()
        lyr.grad_b.zero_()
        lyr.w_queue.clear()

    saved_x: list[deque[tuple[torch.Tensor, torch.Tensor]]] = [deque() for _ in range(p)]
    fwd_in: list[deque[torch.Tensor]] = [deque() for _ in range(p)]
    bwd_in: list[deque[torch.Tensor]] = [deque() for _ in range(p)]
    for mb in range(m):
        fwd_in[0].append(microbatches[mb])

    f_done, b_done, w_done = [0] * p, [0] * p, [0] * p
    total_loss = 0.0
    w_in_tail = 0

    while min(w_done) < m:
        progressed = False
        for r in range(p):
            cap = p - r
            live = f_done[r] - w_done[r]
            can_b = (b_done[r] < f_done[r]) and (r == p - 1 or len(bwd_in[r]) > 0)
            can_f = (f_done[r] < m) and (len(fwd_in[r]) > 0) and (live < cap)
            can_w = len(layers[r].w_queue) > 0

            # Priority: critical-path B first, then F within memory cap, then deferred W.
            if can_b:
                x_s, y_s = saved_x[r].popleft()
                if r == p - 1:
                    n_el = y_s.numel()
                    grad_y = (2.0 / (m * n_el)) * (y_s - targets[b_done[r]])
                else:
                    grad_y = bwd_in[r].popleft()
                # Derivative of tanh(z) = 1 - y^2 applied before SplitBWLinear.backward_input.
                grad_z = grad_y * (1.0 - y_s * y_s) if r < p - 1 else grad_y
                grad_x = layers[r].backward_input(x_s, grad_z)
                if r > 0:
                    bwd_in[r - 1].append(grad_x)
                b_done[r] += 1
                progressed = True
            elif can_f:
                x_in = fwd_in[r].popleft()
                z = layers[r].forward(x_in)
                y = torch.tanh(z) if r < p - 1 else z
                saved_x[r].append((x_in, y))
                if r == p - 1:
                    total_loss += float(F.mse_loss(y, targets[f_done[r]]).item()) / m
                else:
                    fwd_in[r + 1].append(y)
                f_done[r] += 1
                progressed = True
            elif can_w:
                layers[r].backward_weight()
                if b_done[r] == m:
                    w_in_tail += 1
                w_done[r] += 1
                progressed = True
        assert progressed, "ZB-H1 split scheduler stalled unexpectedly"
    return total_loss, w_in_tail
# [end]


# [region: interleaved_dataflow_sim]
@dataclass(frozen=True)
class PipeOp:
    """One scheduled pipeline operation on a GPU."""
    gpu: int
    t0: float
    t1: float
    kind: str      # 'F', 'B', 'W', or 'FB'
    mb: int
    vstage: int    # global virtual stage 0 .. p*v - 1
    stream: int = 0  # 0 for forward-direction stream, 1 for reverse stream in DualPipe


def simulate_pipeline(
    mode: str,
    p: int,
    m: int,
    v: int = 1,
    tb_ratio: float = 2.0,
    chunk_n: int | None = None,
) -> dict:
    """Deadlock-free discrete-event pipeline schedule simulator.

    Supported modes:
      'naive'       Single-batch pipeline (equivalent to AFAB with m=1).
      'afab'        All-Forward-All-Backward (GPipe).
      '1f1b'        One-Forward-One-Backward (activation cap = p - r on stage r).
      'interleaved' Interleaved 1F1B with v virtual stages per GPU and Llama 3.1 chunk
                    width chunk_n (1 = depth-first, p = Megatron, m = breadth-first).
                    Handles ALL (p, m, v) including m % p != 0 with zero deadlocks.
      'zb_h1'       Zero-Bubble ZB-H1 (B/W split, same peak activation cap as 1F1B).
      'zb_h2'       Zero-Bubble ZB-H2 (B/W split, relaxed warmup cap for near-zero bubble).
      'dualpipe'    DeepSeek-V3 bidirectional pipeline (p even, m even, 2 streams).
    """
    assert p >= 1 and m >= 1 and v >= 1
    if mode == "naive":
        return simulate_pipeline("afab", p=p, m=1, v=1, tb_ratio=tb_ratio)

    if mode == "dualpipe":
        return _simulate_dualpipe(p=p, m=m, tb_ratio=tb_ratio)

    if mode in ("zb_h1", "zb_h2"):
        return _simulate_zero_bubble(mode=mode, p=p, m=m, tb_ratio=tb_ratio)

    v_eff = v if mode == "interleaved" else 1
    n_vstages = p * v_eff
    tf = 1.0 / v_eff
    tb = tb_ratio / v_eff
    # Llama 3.1 wave size N: default Megatron N = p, clamped to [1, m].
    n_wave = m if mode == "afab" else max(1, min(m, p if chunk_n is None else chunk_n))

    ops_done: dict[tuple[str, int, int], float] = {}
    gpu_busy_until = [0.0] * p
    scheduled: list[PipeOp] = []
    live_mb_chunk: list[set[tuple[int, int]]] = [set() for _ in range(p)]
    peak_live_chunks = [0] * p

    # Wave-ordered per-GPU queues for F (chunks 0..v-1) and B (chunks v-1..0).
    pending_f: list[list[tuple[int, int]]] = [[] for _ in range(p)]
    pending_b: list[list[tuple[int, int]]] = [[] for _ in range(p)]
    n_waves = math.ceil(m / n_wave)
    for g in range(p):
        for w in range(n_waves):
            mbs = range(w * n_wave, min(m, (w + 1) * n_wave))
            for c in range(v_eff):
                s = c * p + g
                for mb in mbs:
                    pending_f[g].append((mb, s))
            for c in range(v_eff - 1, -1, -1):
                s = c * p + g
                for mb in mbs:
                    pending_b[g].append((mb, s))

    total_ops = 2 * m * n_vstages
    eps = 1e-12

    def f_ready(mb: int, s: int, t: float) -> bool:
        if s > 0 and ops_done.get(("F", mb, s - 1), math.inf) > t + eps:
            return False
        if mb > 0 and ops_done.get(("F", mb - 1, s), math.inf) > t + eps:
            return False
        return True

    def b_ready(mb: int, s: int, t: float) -> bool:
        if ops_done.get(("F", mb, s), math.inf) > t + eps:
            return False
        if s < n_vstages - 1 and ops_done.get(("B", mb, s + 1), math.inf) > t + eps:
            return False
        if mb > 0 and ops_done.get(("B", mb - 1, s), math.inf) > t + eps:
            return False
        if mode == "afab" and len(pending_f[s % p]) > 0:
            return False
        return True

    # Exact Megatron-LM Interleaved 1F1B warmup & chunk caps (Narayanan et al., 2021):
    #   N = p (Megatron): warmup_g = (v - 1)*p + 2*(p - 1 - g) + 1 -> exact (p-1)/(vm) & peak 5.5 at p=4,v=2.
    #   N < p (Depth-first): tight cap (p - g)*v holds Stage-0 peak at p microbatch equivalents.
    #   N = m (Breadth-first): runs full wave F before B (O(m) memory).
    if mode == "interleaved":
        if n_wave >= m:
            warmup = [len(pending_f[g]) for g in range(p)]
            chunk_cap = [len(pending_f[g]) for g in range(p)]
        elif n_wave < p:
            warmup = [min(len(pending_f[g]), (p - g) * v_eff) for g in range(p)]
            chunk_cap = [max(v_eff, (p - g) * v_eff) for g in range(p)]
        else:
            warmup = [min(len(pending_f[g]), (v_eff - 1) * p + 2 * (p - 1 - g) + 1) for g in range(p)]
            chunk_cap = [max(v_eff, (v_eff - 1) * p + 2 * (p - 1 - g) + 1) for g in range(p)]
    else:
        warmup = [0] * p
        chunk_cap = [m * v_eff] * p

    f_done_cnt = [0] * p
    last_kind = ["F"] * p

    # Event-driven discrete-event loop: advances to next ready/free timestamp.
    t = 0.0
    events: set[float] = {0.0}
    while len(scheduled) < total_ops:
        t = min(ev for ev in events if ev >= t - eps)
        events.discard(t)

        # Free completed live activations at time t before picking next ops.
        for op in scheduled:
            if op.kind == "B" and abs(op.t1 - t) <= eps:
                live_mb_chunk[op.gpu].discard((op.mb, op.vstage))

        for g in range(p):
            if gpu_busy_until[g] > t + eps:
                continue

            pick_kind = None
            pick_pair = None

            if mode == "afab":
                r_f = [(mb, s) for (mb, s) in pending_f[g] if f_ready(mb, s, t)]
                r_b = [(mb, s) for (mb, s) in pending_b[g] if b_ready(mb, s, t)]
                if r_f:
                    r_f.sort(key=lambda x: (x[1], x[0]))
                    pick_kind, pick_pair = "F", r_f[0]
                elif r_b:
                    r_b.sort(key=lambda x: (-x[1], x[0]))
                    pick_kind, pick_pair = "B", r_b[0]
            elif mode == "1f1b":
                cap = p - g
                r_f = [(mb, s) for (mb, s) in pending_f[g] if f_ready(mb, s, t)]
                r_b = [(mb, s) for (mb, s) in pending_b[g] if b_ready(mb, s, t)]
                if r_b and (len(live_mb_chunk[g]) >= cap or not r_f):
                    r_b.sort(key=lambda x: x[0])
                    pick_kind, pick_pair = "B", r_b[0]
                elif r_f and len(live_mb_chunk[g]) < cap:
                    r_f.sort(key=lambda x: x[0])
                    pick_kind, pick_pair = "F", r_f[0]
            else:
                # Interleaved 1F1B (warmup -> alternating steady 1F1B -> cooldown).
                # Gate only new chunk-0 admissions by chunk_cap so already-in-flight microbatches
                # always reach B (zero deadlocks for all p, m, v, N including m % p != 0).
                b_cand = next((x for x in pending_b[g] if b_ready(x[0], x[1], t)), None)
                f_cand = next(
                    (
                        x for x in pending_f[g]
                        if f_ready(x[0], x[1], t)
                        and not (n_wave < m and x[1] < p and len(live_mb_chunk[g]) >= chunk_cap[g])
                    ),
                    None,
                )
                if f_done_cnt[g] < warmup[g]:
                    if f_cand is not None:
                        pick_kind, pick_pair = "F", f_cand
                    elif b_cand is not None:
                        pick_kind, pick_pair = "B", b_cand
                elif last_kind[g] == "F":
                    if b_cand is not None:
                        pick_kind, pick_pair = "B", b_cand
                    elif f_cand is not None:
                        pick_kind, pick_pair = "F", f_cand
                else:
                    if f_cand is not None:
                        pick_kind, pick_pair = "F", f_cand
                    elif b_cand is not None:
                        pick_kind, pick_pair = "B", b_cand

            if pick_kind is not None and pick_pair is not None:
                mb, s = pick_pair
                dur = tf if pick_kind == "F" else tb
                t1 = round(t + dur, 9)
                scheduled.append(PipeOp(g, round(t, 9), t1, pick_kind, mb, s))
                ops_done[(pick_kind, mb, s)] = t1
                gpu_busy_until[g] = t1
                events.add(t1)
                last_kind[g] = pick_kind
                if pick_kind == "F":
                    pending_f[g].remove((mb, s))
                    f_done_cnt[g] += 1
                    live_mb_chunk[g].add((mb, s))
                    peak_live_chunks[g] = max(peak_live_chunks[g], len(live_mb_chunk[g]))
                else:
                    pending_b[g].remove((mb, s))

        if len(scheduled) < total_ops:
            future = [ev for ev in events if ev > t + eps]
            assert future, f"Deadlock detected in {mode} (p={p}, m={m}, v={v_eff})"
            t = min(future)

    makespan = max(op.t1 for op in scheduled)
    t_ideal = m * (1.0 + tb_ratio)
    t_bubble = max(0.0, makespan - t_ideal)
    r_bubble = t_bubble / t_ideal
    f_bubble = t_bubble / makespan
    # Peak Stage-0 activations measured in full-stage microbatch equivalents (chunks / v).
    peak_s0_mb_equiv = peak_live_chunks[0] / v_eff
    p2p_hops_per_mb = 2 * (n_vstages - 1)  # forward crossings + backward crossings
    return {
        "mode": mode, "p": p, "m": m, "v": v_eff, "chunk_n": n_wave,
        "makespan": makespan, "t_ideal": t_ideal, "t_bubble": t_bubble,
        "r_bubble": r_bubble, "f_bubble": f_bubble,
        "peak_s0_chunks": peak_live_chunks[0],
        "peak_s0_mb_equiv": peak_s0_mb_equiv,
        "peak_per_gpu_chunks": peak_live_chunks,
        "p2p_hops_per_mb": p2p_hops_per_mb,
        "ops": scheduled,
    }


def _simulate_zero_bubble(mode: str, p: int, m: int, tb_ratio: float = 2.0) -> dict:
    """Zero-Bubble ZB-H1 and ZB-H2 discrete-event scheduler (Qi et al., 2024 Fig 3).

    Pending-B activation count (F_done - B_done) is capped at (p - g) in ZB-H1 (matching
    1F1B's forward-to-backward activation bound while deferring W into cooldown bubbles)
    and at (2*p - 1 - g) in ZB-H2 so Stage 0 fills its warmup gap for zero steady-state
    staggered bubble across consecutive iterations.
    """
    tf = 1.0
    tb = tb_ratio / 2.0
    tw = tb_ratio / 2.0
    eps = 1e-12

    ops_done: dict[tuple[str, int, int], float] = {}
    gpu_busy = [0.0] * p
    scheduled: list[PipeOp] = []
    live_fb: list[set[int]] = [set() for _ in range(p)]
    peak_fb = [0] * p

    pending_f = [list(range(m)) for _ in range(p)]
    pending_b = [list(range(m)) for _ in range(p)]
    pending_w = [list(range(m)) for _ in range(p)]
    total_ops = 3 * m * p

    def f_ready(mb: int, g: int, t: float) -> bool:
        if g > 0 and ops_done.get(("F", mb, g - 1), math.inf) > t + eps:
            return False
        if mb > 0 and ops_done.get(("F", mb - 1, g), math.inf) > t + eps:
            return False
        return True

    def b_ready(mb: int, g: int, t: float) -> bool:
        if ops_done.get(("F", mb, g), math.inf) > t + eps:
            return False
        if g < p - 1 and ops_done.get(("B", mb, g + 1), math.inf) > t + eps:
            return False
        if mb > 0 and ops_done.get(("B", mb - 1, g), math.inf) > t + eps:
            return False
        return True

    def w_ready(mb: int, g: int, t: float) -> bool:
        if ops_done.get(("B", mb, g), math.inf) > t + eps:
            return False
        if mb > 0 and ops_done.get(("W", mb - 1, g), math.inf) > t + eps:
            return False
        return True

    t = 0.0
    events: set[float] = {0.0}
    while len(scheduled) < total_ops:
        t = min(ev for ev in events if ev >= t - eps)
        events.discard(t)
        # B frees the full forward activation graph needed for dX; W only retains slim input tensors.
        for op in scheduled:
            if op.kind == "B" and abs(op.t1 - t) <= eps:
                live_fb[op.gpu].discard(op.mb)

        for g in range(p):
            if gpu_busy[g] > t + eps:
                continue
            r_b = [mb for mb in pending_b[g] if b_ready(mb, g, t)]
            r_f = [mb for mb in pending_f[g] if f_ready(mb, g, t)]
            r_w = [mb for mb in pending_w[g] if w_ready(mb, g, t)]

            cap_fb = (p - g) if mode == "zb_h1" else (2 * p - 1 - g)
            pick_kind, pick_mb = None, None
            if r_b:
                pick_kind, pick_mb = "B", r_b[0]
            elif r_f and len(live_fb[g]) < cap_fb:
                pick_kind, pick_mb = "F", r_f[0]
            elif r_w:
                pick_kind, pick_mb = "W", r_w[0]

            if pick_kind is not None and pick_mb is not None:
                dur = tf if pick_kind == "F" else (tb if pick_kind == "B" else tw)
                t1 = round(t + dur, 9)
                scheduled.append(PipeOp(g, round(t, 9), t1, pick_kind, pick_mb, g))
                ops_done[(pick_kind, pick_mb, g)] = t1
                gpu_busy[g] = t1
                events.add(t1)
                if pick_kind == "F":
                    pending_f[g].remove(pick_mb)
                    live_fb[g].add(pick_mb)
                    peak_fb[g] = max(peak_fb[g], len(live_fb[g]))
                elif pick_kind == "B":
                    pending_b[g].remove(pick_mb)
                else:
                    pending_w[g].remove(pick_mb)

        if len(scheduled) < total_ops:
            future = [ev for ev in events if ev > t + eps]
            assert future, f"Deadlock detected in {mode} (p={p}, m={m})"
            t = min(future)

    makespan = max(op.t1 for op in scheduled)
    t_ideal = m * (tf + tb + tw)
    # Staggered iteration period = max_g (t_end(g) - t_start(g)); equals t_ideal (0% steady bubble) in ZB-H2!
    per_gpu_span = [
        max(op.t1 for op in scheduled if op.gpu == g) - min(op.t0 for op in scheduled if op.gpu == g)
        for g in range(p)
    ]
    steady_period = max(per_gpu_span)
    t_bubble = max(0.0, makespan - t_ideal)
    t_bubble_steady = max(0.0, steady_period - t_ideal)
    return {
        "mode": mode, "p": p, "m": m, "v": 1, "chunk_n": 1,
        "makespan": makespan, "steady_period": steady_period,
        "t_ideal": t_ideal, "t_bubble": t_bubble,
        "r_bubble": t_bubble / t_ideal, "f_bubble": t_bubble / makespan,
        "f_bubble_steady": t_bubble_steady / steady_period,
        "peak_s0_chunks": peak_fb[0], "peak_s0_mb_equiv": float(peak_fb[0]),
        "peak_per_gpu_chunks": peak_fb,
        "p2p_hops_per_mb": 2 * (p - 1),
        "ops": scheduled,
    }


def _simulate_dualpipe(p: int, m: int, tb_ratio: float = 2.0) -> dict:
    """Bidirectional DualPipe scheduler (DeepSeek-V3 style, p >= 2, two opposite streams).

    Stream 0 traverses GPUs 0 -> 1 -> ... -> p-1; Stream 1 traverses p-1 -> ... -> 0.
    Each stream caps pending-B activations at (p - s) on stage s, bounding total Stage-0
    peak activations at O(p) (<= p + 1, decoupled from m) while overlapping F, B, and W.
    """
    m0 = (m + 1) // 2
    m1 = m // 2
    tf = 1.0
    tb = tb_ratio / 2.0
    tw = tb_ratio / 2.0
    eps = 1e-12

    def gpu_of(stream: int, stage: int) -> int:
        return stage if stream == 0 else (p - 1 - stage)

    ops_done: dict[tuple[str, int, int, int], float] = {}
    gpu_busy = [0.0] * p
    scheduled: list[PipeOp] = []
    live_fb_stream: list[list[set[int]]] = [[set(), set()] for _ in range(p)]
    peak_fb = [0] * p

    pending_f: list[list[tuple[int, int, int]]] = [[] for _ in range(p)]
    pending_b: list[list[tuple[int, int, int]]] = [[] for _ in range(p)]
    pending_w: list[list[tuple[int, int, int]]] = [[] for _ in range(p)]

    for s in range(p):
        for mb in range(m0):
            g = gpu_of(0, s)
            pending_f[g].append((0, mb, s))
            pending_b[g].append((0, mb, s))
            pending_w[g].append((0, mb, s))
        for mb in range(m1):
            g = gpu_of(1, s)
            pending_f[g].append((1, mb, s))
            pending_b[g].append((1, mb, s))
            pending_w[g].append((1, mb, s))

    total_ops = 3 * (m0 + m1) * p

    def f_ready(st: int, mb: int, s: int, t: float) -> bool:
        if s > 0 and ops_done.get(("F", st, mb, s - 1), math.inf) > t + eps:
            return False
        if mb > 0 and ops_done.get(("F", st, mb - 1, s), math.inf) > t + eps:
            return False
        return True

    def b_ready(st: int, mb: int, s: int, t: float) -> bool:
        if ops_done.get(("F", st, mb, s), math.inf) > t + eps:
            return False
        if s < p - 1 and ops_done.get(("B", st, mb, s + 1), math.inf) > t + eps:
            return False
        if mb > 0 and ops_done.get(("B", st, mb - 1, s), math.inf) > t + eps:
            return False
        return True

    def w_ready(st: int, mb: int, s: int, t: float) -> bool:
        if ops_done.get(("B", st, mb, s), math.inf) > t + eps:
            return False
        if mb > 0 and ops_done.get(("W", st, mb - 1, s), math.inf) > t + eps:
            return False
        return True

    t = 0.0
    events: set[float] = {0.0}
    while len(scheduled) < total_ops:
        t = min(ev for ev in events if ev >= t - eps)
        events.discard(t)
        for op in scheduled:
            if op.kind == "B" and abs(op.t1 - t) <= eps:
                live_fb_stream[op.gpu][op.stream].discard(op.mb)

        for g in range(p):
            if gpu_busy[g] > t + eps:
                continue
            r_b = [x for x in pending_b[g] if b_ready(*x, t)]
            r_f = [
                x for x in pending_f[g]
                if f_ready(*x, t) and len(live_fb_stream[g][x[0]]) < (p - x[2])
            ]
            r_w = [x for x in pending_w[g] if w_ready(*x, t)]

            # Prioritize deeper-stage F/B first so both streams meet at the center fast,
            # deferring W into bubbles; tie-break by local entry stream.
            pref_stream = 0 if g < p // 2 else 1
            pick_kind, pick_item = None, None
            if r_b:
                r_b.sort(key=lambda x: (x[1], -x[2], 0 if x[0] != pref_stream else 1))
                pick_kind, pick_item = "B", r_b[0]
            elif r_f:
                r_f.sort(key=lambda x: (x[1], -x[2], 0 if x[0] == pref_stream else 1))
                pick_kind, pick_item = "F", r_f[0]
            elif r_w:
                r_w.sort(key=lambda x: (x[1], 0 if x[0] == pref_stream else 1))
                pick_kind, pick_item = "W", r_w[0]

            if pick_kind is not None and pick_item is not None:
                st, mb, s = pick_item
                dur = tf if pick_kind == "F" else (tb if pick_kind == "B" else tw)
                t1 = round(t + dur, 9)
                mb_global = mb if st == 0 else (m0 + mb)
                scheduled.append(PipeOp(g, round(t, 9), t1, pick_kind, mb_global, s, st))
                ops_done[(pick_kind, st, mb, s)] = t1
                gpu_busy[g] = t1
                events.add(t1)
                if pick_kind == "F":
                    pending_f[g].remove(pick_item)
                    live_fb_stream[g][st].add(mb_global)
                    tot_live = len(live_fb_stream[g][0]) + len(live_fb_stream[g][1])
                    peak_fb[g] = max(peak_fb[g], tot_live)
                elif pick_kind == "B":
                    pending_b[g].remove(pick_item)
                else:
                    pending_w[g].remove(pick_item)

        if len(scheduled) < total_ops:
            future = [ev for ev in events if ev > t + eps]
            assert future, f"Deadlock detected in dualpipe (p={p}, m={m})"
            t = min(future)

    makespan = max(op.t1 for op in scheduled)
    t_ideal = (m0 + m1) * (tf + tb + tw)
    t_bubble = max(0.0, makespan - t_ideal)
    return {
        "mode": "dualpipe", "p": p, "m": m, "v": 1, "chunk_n": 1,
        "makespan": makespan, "t_ideal": t_ideal, "t_bubble": t_bubble,
        "r_bubble": t_bubble / t_ideal, "f_bubble": t_bubble / makespan,
        "peak_s0_chunks": peak_fb[0], "peak_s0_mb_equiv": float(peak_fb[0]),
        "peak_per_gpu_chunks": peak_fb,
        "p2p_hops_per_mb": 2 * (p - 1),
        "ops": scheduled,
    }
# [end]


def _clone_stages(stages: list[PipelineStage]) -> list[PipelineStage]:
    clones = []
    for st in stages:
        c = PipelineStage(
            d_model=st.blocks[0][0].in_features,
            d_ff=st.blocks[0][0].out_features,
            n_layers=len(st.blocks),
        ).to(dtype=st.blocks[0][0].weight.dtype)
        c.load_state_dict(st.state_dict())
        clones.append(c)
    return clones


def _max_grad_rel_err(ref_stages: list[PipelineStage], test_stages: list[PipelineStage]) -> float:
    max_rel = 0.0
    for rs, ts in zip(ref_stages, test_stages):
        for rp, tp in zip(rs.parameters(), ts.parameters()):
            assert rp.grad is not None and tp.grad is not None
            diff = (rp.grad - tp.grad).abs().max().item()
            scale = max(rp.grad.abs().max().item(), 1e-12)
            max_rel = max(max_rel, diff / scale)
    return max_rel


def main() -> None:
    torch.manual_seed(2025)
    p, m = 4, 8
    b_mb, seq, d_model, d_ff = 2, 16, 32, 64

    print("=== Ch 5 Examples: Pipeline Parallelism (Apple M3 Max arm64 CPU) ===")
    for dtype_name, dtype, tol in [("FP32", torch.float32, 1e-6), ("FP64", torch.float64, 1e-13)]:
        torch.manual_seed(42)
        base_stages = [PipelineStage(d_model, d_ff, n_layers=2).to(dtype) for _ in range(p)]
        ref_stages = _clone_stages(base_stages)
        afab_stages = _clone_stages(base_stages)
        f1b1_stages = _clone_stages(base_stages)

        xs = [torch.randn(b_mb, seq, d_model, dtype=dtype) for _ in range(m)]
        ys = [torch.randn(b_mb, seq, d_model, dtype=dtype) for _ in range(m)]

        # Unpipelined single-device full-batch reference.
        full_x = torch.cat(xs, dim=0)
        full_y = torch.cat(ys, dim=0)
        out = full_x
        for st in ref_stages:
            out = st(out)
        ref_loss = F.mse_loss(out, full_y)
        ref_loss.backward()

        afab_loss, afab_peak = run_pipeline_afab(afab_stages, xs, ys)
        f1b1_loss, f1b1_peak = run_pipeline_1f1b(f1b1_stages, xs, ys)

        err_afab = _max_grad_rel_err(ref_stages, afab_stages)
        err_1f1b = _max_grad_rel_err(ref_stages, f1b1_stages)
        loss_scale = abs(ref_loss.item())
        assert abs(afab_loss - ref_loss.item()) <= tol * loss_scale
        assert abs(f1b1_loss - ref_loss.item()) <= tol * loss_scale
        assert err_afab <= tol and err_1f1b <= tol
        assert afab_peak == [8, 8, 8, 8], f"Unexpected AFAB peak: {afab_peak}"
        assert f1b1_peak == [4, 3, 2, 1], f"Unexpected 1F1B peak: {f1b1_peak}"
        print(
            f"[AFAB/1F1B {dtype_name}] loss={ref_loss.item():.6f} "
            f"AFAB_grad_rel_err={err_afab:.2e} 1F1B_grad_rel_err={err_1f1b:.2e} "
            f"peak_live AFAB={afab_peak} 1F1B={f1b1_peak}"
        )

    # Zero-Bubble B/W split parity test.
    for dtype_name, dtype, tol in [("FP32", torch.float32, 1e-6), ("FP64", torch.float64, 1e-13)]:
        torch.manual_seed(99)
        ref_linears = [nn.Linear(d_model, d_model, bias=True).to(dtype) for _ in range(p)]
        zb_layers = [SplitBWLinear(l.weight.detach().clone(), l.bias.detach().clone()) for l in ref_linears]
        xs = [torch.randn(b_mb, seq, d_model, dtype=dtype) for _ in range(m)]
        ys = [torch.randn(b_mb, seq, d_model, dtype=dtype) for _ in range(m)]

        h = torch.cat(xs, dim=0)
        for idx, lyr in enumerate(ref_linears):
            h = torch.tanh(lyr(h)) if idx < p - 1 else lyr(h)
        ref_loss = F.mse_loss(h, torch.cat(ys, dim=0))
        ref_loss.backward()

        zb_loss, w_tail = run_zb_h1_mlp_pipeline(zb_layers, xs, ys)
        max_err = 0.0
        for rl, zl in zip(ref_linears, zb_layers):
            ew = (rl.weight.grad - zl.grad_w).abs().max().item() / max(rl.weight.grad.abs().max().item(), 1e-12)
            eb = (rl.bias.grad - zl.grad_b).abs().max().item() / max(rl.bias.grad.abs().max().item(), 1e-12)
            max_err = max(max_err, ew, eb)
        assert abs(zb_loss - ref_loss.item()) <= tol * abs(ref_loss.item())
        assert max_err <= tol
        print(
            f"[ZB B/W Split {dtype_name}] loss={zb_loss:.6f} max_grad_rel_err={max_err:.2e} "
            f"w_deferred_into_tail={w_tail}"
        )

    # Discrete-event schedule summary for p=4, m=8.
    print("\n=== Discrete-Event Schedule Summary (p=4, m=8, tb=2*tf) ===")
    configs = [
        ("naive", 4, 1, 1, None),
        ("afab", 4, 8, 1, None),
        ("1f1b", 4, 8, 1, None),
        ("interleaved", 4, 8, 2, 4),
        ("interleaved", 4, 8, 2, 1),
        ("interleaved", 4, 8, 2, 8),
        ("zb_h1", 4, 8, 1, None),
        ("zb_h2", 4, 8, 1, None),
        ("dualpipe", 4, 8, 1, None),
    ]
    for mode, pp, mm, vv, cn in configs:
        res = simulate_pipeline(mode, p=pp, m=mm, v=vv, tb_ratio=2.0, chunk_n=cn)
        tag = f"{mode}(v={vv},N={res['chunk_n']})" if mode == "interleaved" else mode
        print(
            f"  {tag:24s} makespan={res['makespan']:5.1f} ideal={res['t_ideal']:4.1f} "
            f"r_bub={res['r_bubble']:.4f} f_bub={res['f_bubble']*100:5.2f}% "
            f"peak_s0={res['peak_s0_mb_equiv']:.1f} hops={res['p2p_hops_per_mb']}"
        )

    print("\nAll Ch 5 example self-tests passed.")


if __name__ == "__main__":
    main()
