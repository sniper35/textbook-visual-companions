"""Runnable Data Parallelism and ZeRO (Stages 1 to 3 / FSDP) examples for Ch 2.

Executes locally on Apple M3 Max arm64 CPU with PyTorch (no CUDA/NCCL required).
Demonstrates:
  1. Multi-rank Data Parallelism with post-accumulate gradient hooks, contiguous
     gradient bucketing, and a no_sync() context manager for gradient accumulation.
  2. From-scratch mixed-precision (BF16 weights/grads, FP32 master weights + AdamW
     states) ZeRO-1, ZeRO-2, and ZeRO-3 (FSDP) across N_d = 4 and N_d = 8 ranks,
     verifying exact parameter parity, exact per-rank tensor byte footprints, and
     exact finite-ring collective byte counts.
  3. ZeRO-3 layer-wise forward/backward prefetch schedule retaining the last layer
     across the forward-to-backward turnaround (2L - 1 AllGathers per step).
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn


class RingCollectiveSim:
    """In-process ring collective simulator with exact per-rank byte accounting.

    Models ring AllReduce, ReduceScatter, and AllGather across N_d ranks in FP32
    accumulation (matching mixed-precision collective reduction) while recording
    the exact bytes sent per rank on a logical ring:
      - ReduceScatter(tensor of B bytes):  B * (N_d - 1) / N_d bytes per rank
      - AllGather(full tensor of B bytes): B * (N_d - 1) / N_d bytes per rank
      - AllReduce(tensor of B bytes):      2 * B * (N_d - 1) / N_d bytes per rank
    """

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self.bytes_per_rank: float = 0.0
        self.op_counts: Dict[str, int] = {
            "all_reduce": 0,
            "reduce_scatter": 0,
            "all_gather": 0,
        }

    def reset_stats(self) -> None:
        self.bytes_per_rank = 0.0
        for k in self.op_counts:
            self.op_counts[k] = 0

    def all_reduce_avg(self, tensors: List[torch.Tensor]) -> None:
        """Average a list of per-rank tensors in place via ring AllReduce."""
        n = self.world_size
        assert len(tensors) == n
        b = tensors[0].numel() * tensors[0].element_size()
        mean = torch.stack([t.float() for t in tensors], dim=0).mean(dim=0)
        for t in tensors:
            t.copy_(mean.to(t.dtype))
        self.bytes_per_rank += 2.0 * b * (n - 1) / n
        self.op_counts["all_reduce"] += 1

    def reduce_scatter_avg(self, full_tensors: List[torch.Tensor]) -> List[torch.Tensor]:
        """Average across ranks and return rank r's contiguous 1/N_d shard."""
        n = self.world_size
        assert len(full_tensors) == n
        numel = full_tensors[0].numel()
        assert numel % n == 0, "Flat tensor length must divide evenly by world_size."
        shard_len = numel // n
        b = numel * full_tensors[0].element_size()
        dtype = full_tensors[0].dtype
        mean = torch.stack([t.float() for t in full_tensors], dim=0).mean(dim=0).to(dtype)
        shards = [mean[r * shard_len : (r + 1) * shard_len].clone() for r in range(n)]
        self.bytes_per_rank += b * (n - 1) / n
        self.op_counts["reduce_scatter"] += 1
        return shards

    def all_gather(self, shards: List[torch.Tensor]) -> List[torch.Tensor]:
        """Reconstruct the full tensor on every rank from 1/N_d shards."""
        n = self.world_size
        assert len(shards) == n
        full = torch.cat(shards, dim=0)
        b = full.numel() * full.element_size()
        self.bytes_per_rank += b * (n - 1) / n
        self.op_counts["all_gather"] += 1
        return [full.clone() for _ in range(n)]


def tensor_bytes(tensors: Sequence[torch.Tensor]) -> int:
    """Return exact allocated payload bytes across a collection of tensors."""
    return sum(t.numel() * t.element_size() for t in tensors)


# [region: dp_bucket_hook]
class BucketedDPReplica:
    """One DP rank with contiguous gradient buckets and no_sync() control.

    Attaches register_post_accumulate_grad_hook to every trainable parameter in
    reverse traversal order, packs completed gradients into contiguous buckets
    of at most bucket_cap_elems elements, and signals the coordinator when a
    bucket is ready for asynchronous AllReduce.
    """

    def __init__(self, module: nn.Module, bucket_cap_elems: int) -> None:
        self.module = module
        self.require_backward_grad_sync = True
        self.ready_buckets: List[int] = []

        # Partition parameters in reverse order (last layer finishes backward first).
        params = [p for p in module.parameters() if p.requires_grad]
        self.buckets: List[List[nn.Parameter]] = []
        cur: List[nn.Parameter] = []
        cur_elems = 0
        for p in reversed(params):
            if cur and cur_elems + p.numel() > bucket_cap_elems:
                self.buckets.append(cur)
                cur, cur_elems = [], 0
            cur.append(p)
            cur_elems += p.numel()
        if cur:
            self.buckets.append(cur)

        self._buffers = [
            torch.zeros(sum(p.numel() for p in b), dtype=b[0].dtype)
            for b in self.buckets
        ]
        self._pending = [len(b) for b in self.buckets]
        self._handles = []

        # Attach one post-accumulate hook per parameter.
        for b_idx, bucket in enumerate(self.buckets):
            offset = 0
            for p in bucket:
                size = p.numel()
                self._handles.append(
                    p.register_post_accumulate_grad_hook(
                        self._make_hook(b_idx, offset, size)
                    )
                )
                offset += size

    def _make_hook(self, b_idx: int, offset: int, size: int):
        def _hook(param: torch.Tensor) -> None:
            if not self.require_backward_grad_sync:
                return
            self._buffers[b_idx][offset : offset + size].copy_(param.grad.view(-1))
            self._pending[b_idx] -= 1
            if self._pending[b_idx] == 0:
                self.ready_buckets.append(b_idx)
        return _hook

    @contextlib.contextmanager
    def no_sync(self):
        """Disable bucket AllReduce hooks on intermediate accumulation micro-steps."""
        prev = self.require_backward_grad_sync
        self.require_backward_grad_sync = False
        try:
            yield
        finally:
            self.require_backward_grad_sync = prev

    def scatter_bucket_back(self, b_idx: int) -> None:
        """Copy the reduced contiguous bucket buffer back into parameter grads."""
        offset = 0
        for p in self.buckets[b_idx]:
            size = p.numel()
            p.grad.copy_(self._buffers[b_idx][offset : offset + size].view_as(p))
            offset += size
        self._pending[b_idx] = len(self.buckets[b_idx])
# [end]


def build_tiny_mlp(
    n_layers: int = 4, d_model: int = 64, seed: int = 7, dtype: torch.dtype = torch.float32
) -> nn.Sequential:
    """Deterministic bias-free residual-like linear stack (Psi = n_layers * d_model^2)."""
    g = torch.Generator().manual_seed(seed)
    layers: List[nn.Module] = []
    for i in range(n_layers):
        lin = nn.Linear(d_model, d_model, bias=False)
        with torch.no_grad():
            lin.weight.copy_(torch.randn(d_model, d_model, generator=g) * (1.0 / math.sqrt(d_model)))
        layers.append(lin.to(dtype=dtype))
        if i < n_layers - 1:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


def clone_module(src: nn.Module, dtype: torch.dtype | None = None) -> nn.Sequential:
    """Create an exact weight copy of a Sequential MLP."""
    layers: List[nn.Module] = []
    for m in src:
        if isinstance(m, nn.Linear):
            lin = nn.Linear(m.in_features, m.out_features, bias=False)
            with torch.no_grad():
                lin.weight.copy_(m.weight.to(dtype=dtype or m.weight.dtype))
            layers.append(lin.to(dtype=dtype or m.weight.dtype))
        else:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


def flat_params(module: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().view(-1) for p in module.parameters()])


def load_flat_params(module: nn.Module, flat: torch.Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for p in module.parameters():
            n = p.numel()
            p.copy_(flat[offset : offset + n].view_as(p))
            offset += n


def flat_grads(module: nn.Module) -> torch.Tensor:
    return torch.cat([p.grad.detach().view(-1) for p in module.parameters()])


# [region: zero_stages]
@dataclass
class ZeRORankState:
    """Exact per-rank tensor state for mixed-precision AdamW under DP or ZeRO 1/2/3."""
    stage: int                      # 0 = DP, 1 = ZeRO-1, 2 = ZeRO-2, 3 = ZeRO-3
    rank: int
    world_size: int
    bf16_param: torch.Tensor        # Full (stages 0,1,2) or 1/N_d shard (stage 3)
    bf16_grad: torch.Tensor         # Full (stages 0,1) or 1/N_d shard (stages 2,3)
    fp32_master: torch.Tensor       # Full (stage 0) or 1/N_d shard (stages 1,2,3)
    fp32_m: torch.Tensor            # Adam 1st moment (same sharding as fp32_master)
    fp32_v: torch.Tensor            # Adam 2nd moment (same sharding as fp32_master)
    step_count: int = 0

    def persistent_bytes(self) -> Dict[str, int]:
        """Measure actual PyTorch tensor byte storage held by this rank."""
        return {
            "params": tensor_bytes([self.bf16_param]),
            "grads": tensor_bytes([self.bf16_grad]),
            "opt": tensor_bytes([self.fp32_master, self.fp32_m, self.fp32_v]),
        }


def adamw_update_shard(
    state: ZeRORankState,
    lr: float = 1e-3,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.01,
) -> torch.Tensor:
    """Update this rank's owned FP32 master shard and return its BF16 parameter slice."""
    state.step_count += 1
    t = state.step_count
    beta1, beta2 = betas
    shard_len = state.fp32_master.numel()
    if state.stage == 0:
        g = state.bf16_grad.float()
    elif state.stage == 1:
        # ZeRO-1 holds full BF16 grads locally, but updates only its 1/N_d shard.
        start = state.rank * shard_len
        g = state.bf16_grad[start : start + shard_len].float()
    else:
        # ZeRO-2 and ZeRO-3 hold only the 1/N_d reduced BF16 gradient shard.
        g = state.bf16_grad.float()

    w = state.fp32_master
    w.mul_(1.0 - lr * weight_decay)
    state.fp32_m.mul_(beta1).add_(g, alpha=1.0 - beta1)
    state.fp32_v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
    m_hat = state.fp32_m / (1.0 - beta1 ** t)
    v_hat = state.fp32_v / (1.0 - beta2 ** t)
    w.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)

    updated_bf16_shard = w.to(torch.bfloat16)
    if state.stage == 3:
        state.bf16_param.copy_(updated_bf16_shard)
    return updated_bf16_shard
# [end]


def layer_slices(module: nn.Module) -> List[Tuple[int, int]]:
    """Return (start, end) offsets of each parameter tensor inside flat_params(module)."""
    out: List[Tuple[int, int]] = []
    pos = 0
    for p in module.parameters():
        n = p.numel()
        out.append((pos, pos + n))
        pos += n
    return out


def init_zero_cluster(
    base_fp32: nn.Module, stage: int, world_size: int
) -> List[ZeRORankState]:
    """Initialize N_d ranks with exact mixed-precision tensors for stage 0, 1, 2, or 3.

    Stages 1 and 2 shard the flat parameter vector into N_d contiguous chunks.
    Stage 3 (FSDP) shards each layer's parameters evenly across the N_d ranks so
    every layer can be AllGathered and ReduceScattered independently.
    """
    full_fp32 = flat_params(base_fp32).float()
    full_bf16 = full_fp32.to(torch.bfloat16)
    psi = full_fp32.numel()
    assert psi % world_size == 0
    s_len = psi // world_size
    l_slices = layer_slices(base_fp32)

    ranks: List[ZeRORankState] = []
    for r in range(world_size):
        if stage == 3:
            p_parts, m_parts = [], []
            for a, b in l_slices:
                ls = (b - a) // world_size
                assert (b - a) % world_size == 0
                p_parts.append(full_bf16[a + r * ls : a + (r + 1) * ls])
                m_parts.append(full_fp32[a + r * ls : a + (r + 1) * ls])
            bf16_p = torch.cat(p_parts, dim=0).clone()
            master = torch.cat(m_parts, dim=0).clone()
            bf16_g = torch.zeros(s_len, dtype=torch.bfloat16)
        else:
            sl = slice(r * s_len, (r + 1) * s_len)
            bf16_p = full_bf16.clone()
            bf16_g = torch.zeros(s_len if stage >= 2 else psi, dtype=torch.bfloat16)
            master = full_fp32.clone() if stage == 0 else full_fp32[sl].clone()
        m = torch.zeros_like(master)
        v = torch.zeros_like(master)
        ranks.append(ZeRORankState(stage, r, world_size, bf16_p, bf16_g, master, m, v))
    return ranks


def gather_full_fp32_master(ranks: List[ZeRORankState], base: nn.Module) -> torch.Tensor:
    """Reconstruct the full flat FP32 master parameter vector in canonical layer order."""
    stage = ranks[0].stage
    if stage == 0:
        return ranks[0].fp32_master.clone()
    if stage in (1, 2):
        return torch.cat([r.fp32_master for r in ranks], dim=0)
    # Stage 3 stores each rank's 1/N_d slice of every layer in layer order.
    n = len(ranks)
    l_slices = layer_slices(base)
    rebuilt: List[torch.Tensor] = []
    local_pos = 0
    for a, b in l_slices:
        ls = (b - a) // n
        rebuilt.append(
            torch.cat([ranks[r].fp32_master[local_pos : local_pos + ls] for r in range(n)], dim=0)
        )
        local_pos += ls
    return torch.cat(rebuilt, dim=0)


def run_zero_step(
    ranks: List[ZeRORankState],
    template: nn.Module,
    xs: List[torch.Tensor],
    ys: List[torch.Tensor],
    comm: RingCollectiveSim,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    retain_last_layer: bool = False,
) -> Dict[str, float]:
    """Execute one full training step under stage 0 (DP), 1, 2, or 3 and report stats."""
    stage = ranks[0].stage
    n = len(ranks)
    models = [clone_module(template, dtype=torch.bfloat16) for _ in range(n)]
    linear_layers = [[m for m in mod if isinstance(m, nn.Linear)] for mod in models]
    n_layers = len(linear_layers[0])
    ephemeral_peak_bytes = 0

    if stage < 3:
        for r in range(n):
            load_flat_params(models[r], ranks[r].bf16_param)
        # Forward + backward on each rank's micro-batch.
        local_grads = []
        for r in range(n):
            models[r].zero_grad(set_to_none=True)
            out = models[r](xs[r].to(torch.bfloat16))
            loss = ((out - ys[r].to(torch.bfloat16)) ** 2).mean()
            loss.backward()
            local_grads.append(flat_grads(models[r]))

        if stage == 0:
            comm.all_reduce_avg(local_grads)
            for r in range(n):
                ranks[r].bf16_grad.copy_(local_grads[r])
                updated_bf16 = adamw_update_shard(ranks[r], lr=lr, weight_decay=weight_decay)
                ranks[r].bf16_param.copy_(updated_bf16)
        elif stage == 1:
            # ZeRO-1: ReduceScatter gradients into each rank's owned slice of its full
            # gradient buffer, update 1/N_d optimizer states, then AllGather BF16 params.
            shards = comm.reduce_scatter_avg(local_grads)
            s_len = shards[0].numel()
            updated_shards = []
            for r in range(n):
                ranks[r].bf16_grad.copy_(local_grads[r])
                ranks[r].bf16_grad[r * s_len : (r + 1) * s_len].copy_(shards[r])
                updated_shards.append(adamw_update_shard(ranks[r], lr=lr, weight_decay=weight_decay))
            gathered = comm.all_gather(updated_shards)
            for r in range(n):
                ranks[r].bf16_param.copy_(gathered[r])
        else:
            # ZeRO-2: ReduceScatter gradients and discard non-owned grads immediately.
            shards = comm.reduce_scatter_avg(local_grads)
            updated_shards = []
            for r in range(n):
                ranks[r].bf16_grad.copy_(shards[r])
                updated_shards.append(adamw_update_shard(ranks[r], lr=lr, weight_decay=weight_decay))
            gathered = comm.all_gather(updated_shards)
            for r in range(n):
                ranks[r].bf16_param.copy_(gathered[r])
    else:
        # ZeRO-3 / FSDP: per-layer AllGather in forward, per-layer AllGather + ReduceScatter in backward.
        layer_sizes = [lay.weight.numel() for lay in linear_layers[0]]
        offsets = [0]
        for sz in layer_sizes:
            offsets.append(offsets[-1] + sz)
        # Partition each layer's weight across N_d ranks (matches contiguous shard slicing).
        layer_param_shards = [
            [ranks[r].bf16_param[offsets[l] // n : offsets[l + 1] // n] for r in range(n)]
            for l in range(n_layers)
        ]

        # Forward pass: AllGather layer l, compute, immediately flush non-owned weights.
        saved_inputs: List[List[torch.Tensor]] = [[] for _ in range(n)]
        pre_acts: List[List[torch.Tensor]] = [[] for _ in range(n)]
        acts = [xs[r].to(torch.bfloat16) for r in range(n)]
        gelu = nn.GELU()
        for l in range(n_layers):
            full_w = comm.all_gather(layer_param_shards[l])
            ephemeral_peak_bytes = max(ephemeral_peak_bytes, tensor_bytes([full_w[0]]))
            next_acts = []
            for r in range(n):
                w_mat = full_w[r].view_as(linear_layers[r][l].weight)
                saved_inputs[r].append(acts[r].detach())
                z = acts[r] @ w_mat.t()
                pre_acts[r].append(z.detach())
                next_acts.append(gelu(z) if l < n_layers - 1 else z)
            acts = next_acts
            # Flush full_w except optionally the final layer when retain_last_layer=True.
            if not (retain_last_layer and l == n_layers - 1):
                del full_w

        # Backward pass: reverse layer order, AllGather layer l (unless retained), compute
        # dW and dX, flush weights, and ReduceScatter layer l gradients.
        grad_out = [
            (2.0 / acts[r].numel()) * (acts[r] - ys[r].to(torch.bfloat16))
            for r in range(n)
        ]
        layer_grad_shards: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
        for l in reversed(range(n_layers)):
            if not (retain_last_layer and l == n_layers - 1):
                full_w = comm.all_gather(layer_param_shards[l])
            ephemeral_peak_bytes = max(ephemeral_peak_bytes, tensor_bytes([full_w[0]]))
            local_dw = []
            next_grad_out = []
            for r in range(n):
                w_mat = full_w[r].view_as(linear_layers[r][l].weight)
                dz = grad_out[r]
                if l < n_layers - 1:
                    z_req = pre_acts[r][l].clone().requires_grad_(True)
                    gelu(z_req).backward(dz)
                    dz = z_req.grad
                dw = (dz.t() @ saved_inputs[r][l]).to(torch.bfloat16).contiguous().view(-1)
                dx = (dz @ w_mat).to(torch.bfloat16)
                local_dw.append(dw)
                next_grad_out.append(dx)
            del full_w
            layer_grad_shards[l] = comm.reduce_scatter_avg(local_dw)
            grad_out = next_grad_out

        # Assemble per-rank 1/N_d gradient shard and run local AdamW step (no post-step AllGather).
        for r in range(n):
            ranks[r].bf16_grad.copy_(torch.cat([layer_grad_shards[l][r] for l in range(n_layers)]))
            adamw_update_shard(ranks[r], lr=lr, weight_decay=weight_decay)

    mem = ranks[0].persistent_bytes()
    return {
        "params_bytes": mem["params"],
        "grads_bytes": mem["grads"],
        "opt_bytes": mem["opt"],
        "persistent_bytes": mem["params"] + mem["grads"] + mem["opt"],
        "ephemeral_peak_bytes": ephemeral_peak_bytes,
    }


# [region: zero3_prefetch]
def plan_zero3_prefetch_events(n_layers: int) -> List[Tuple[str, str]]:
    """Build the ordered ZeRO-3 prefetch schedule retaining layer L-1 at turnaround.

    Returns (compute_op, overlapped_comm_op) pairs showing 2*L - 1 AllGathers
    and L ReduceScatters per training step.
    """
    events: List[Tuple[str, str]] = [("wait", "AllGather(L0)")]
    for l in range(n_layers):
        comm_op = f"AllGather(L{l + 1})" if l + 1 < n_layers else "retain L_last"
        events.append((f"Forward(L{l})", comm_op))
    for l in reversed(range(n_layers)):
        parts = []
        if l - 1 >= 0:
            parts.append(f"AllGather(L{l - 1})")
        if l + 1 < n_layers:
            parts.append(f"ReduceScatter(L{l + 1})")
        events.append((f"Backward(L{l})", " + ".join(parts) if parts else "none"))
    events.append(("wait", "ReduceScatter(L0)"))
    events.append(("Optimizer(1/N_d)", "none (all shards ready)"))
    return events
# [end]


def test_bucketed_dp_with_no_sync() -> None:
    """Verify multi-rank BucketedDP + no_sync() matches full-batch AdamW to <= 1e-6."""
    world_size, grad_acc, mbs, n_steps = 4, 4, 2, 5
    gbs = world_size * grad_acc * mbs
    base = build_tiny_mlp(n_layers=4, d_model=64, seed=11, dtype=torch.float32)

    # Single-device full-batch reference
    ref_mod = clone_module(base, dtype=torch.float32)
    ref_opt = torch.optim.AdamW(ref_mod.parameters(), lr=1e-3, weight_decay=0.01)

    # Multi-rank BucketedDP replicas (2 layers per bucket -> 2 buckets for 4 layers)
    bucket_cap = 2 * 64 * 64
    replicas = [BucketedDPReplica(clone_module(base, dtype=torch.float32), bucket_cap) for _ in range(world_size)]
    dp_opts = [torch.optim.AdamW(rep.module.parameters(), lr=1e-3, weight_decay=0.01) for rep in replicas]
    comm_nosync = RingCollectiveSim(world_size)
    comm_naive = RingCollectiveSim(world_size)

    gen = torch.Generator().manual_seed(42)
    for _ in range(n_steps):
        x_full = torch.randn(gbs, 64, generator=gen)
        y_full = torch.randn(gbs, 64, generator=gen)

        # Reference full-batch step
        ref_opt.zero_grad(set_to_none=True)
        loss_ref = ((ref_mod(x_full) - y_full) ** 2).mean()
        loss_ref.backward()
        ref_opt.step()

        # DP + gradient accumulation with no_sync() on the first (grad_acc - 1) micro-steps
        for opt in dp_opts:
            opt.zero_grad(set_to_none=True)
        for acc in range(grad_acc):
            is_last = acc == grad_acc - 1
            for r in range(world_size):
                idx0 = (acc * world_size + r) * mbs
                xb = x_full[idx0 : idx0 + mbs]
                yb = y_full[idx0 : idx0 + mbs]
                ctx = contextlib.nullcontext() if is_last else replicas[r].no_sync()
                with ctx:
                    loss = ((replicas[r].module(xb) - yb) ** 2).mean() / grad_acc
                    loss.backward()
            # Track what naive per-microstep sync would have transferred
            for b_idx in range(len(replicas[0].buckets)):
                comm_naive.all_reduce_avg([rep._buffers[b_idx].clone() for rep in replicas])
            if is_last:
                ready = list(replicas[0].ready_buckets)
                assert len(ready) == len(replicas[0].buckets)
                for b_idx in ready:
                    comm_nosync.all_reduce_avg([rep._buffers[b_idx] for rep in replicas])
                    for rep in replicas:
                        rep.scatter_bucket_back(b_idx)
                for rep in replicas:
                    rep.ready_buckets.clear()
        for opt in dp_opts:
            opt.step()

    max_diff = max(
        (flat_params(rep.module) - flat_params(ref_mod)).abs().max().item()
        for rep in replicas
    )
    comm_ratio = comm_naive.bytes_per_rank / comm_nosync.bytes_per_rank
    assert max_diff <= 1e-6, f"BucketedDP mismatch: {max_diff}"
    assert abs(comm_ratio - grad_acc) <= 1e-12
    print(
        f"[DP+Bucket+no_sync] N_d={world_size}, grad_acc={grad_acc}, mbs={mbs}, gbs={gbs}, "
        f"buckets={len(replicas[0].buckets)}, steps={n_steps}: "
        f"max_param_diff={max_diff:.2e}, no_sync_comm_saving={comm_ratio:.1f}x"
    )


def test_zero_stages_parity_and_bytes() -> None:
    """Verify ZeRO-1/2/3 parameter parity, exact byte footprints, and ring volumes."""
    n_layers, d_model, n_steps = 4, 64, 5
    base = build_tiny_mlp(n_layers=n_layers, d_model=d_model, seed=19, dtype=torch.float32)
    psi = flat_params(base).numel()

    for world_size in (4, 8):
        gen = torch.Generator().manual_seed(100 + world_size)
        batches = [
            (
                [torch.randn(2, d_model, generator=gen) for _ in range(world_size)],
                [torch.randn(2, d_model, generator=gen) for _ in range(world_size)],
            )
            for _ in range(n_steps)
        ]

        # Stage 0 (unsharded mixed-precision DP) serves as the exact reference.
        ref_ranks = init_zero_cluster(base, stage=0, world_size=world_size)
        ref_comm = RingCollectiveSim(world_size)
        for xs, ys in batches:
            ref_mem = run_zero_step(ref_ranks, base, xs, ys, ref_comm)
        ref_final = ref_ranks[0].fp32_master.clone()
        ring_factor = (world_size - 1) / world_size
        expected_dp_comm = 4.0 * psi * ring_factor  # 2*Psi BF16 elements = 4*Psi bytes * (N_d-1)/N_d
        assert abs(ref_comm.bytes_per_rank / n_steps - expected_dp_comm) <= 1e-6
        assert ref_mem["persistent_bytes"] == 16 * psi

        print(f"\n[ZeRO verification] Psi={psi} params, N_d={world_size}, steps={n_steps}:")
        print(
            f"  Stage 0 (DP)  : mem={ref_mem['persistent_bytes']:7d} B (theory {16 * psi:7d} B), "
            f"comm/step={ref_comm.bytes_per_rank / n_steps:9.1f} B "
            f"({(ref_comm.bytes_per_rank / n_steps) / (2 * psi * ring_factor):.2f} Psi elems), "
            f"max_diff=0.00e+00"
        )

        expected_mem = {
            1: 4 * psi + (12 * psi) // world_size,
            2: 2 * psi + (14 * psi) // world_size,
            3: (16 * psi) // world_size,
        }
        expected_comm_elems = {1: 2.0, 2: 2.0, 3: 3.0}

        for stage in (1, 2, 3):
            ranks = init_zero_cluster(base, stage=stage, world_size=world_size)
            comm = RingCollectiveSim(world_size)
            for xs, ys in batches:
                mem = run_zero_step(ranks, base, xs, ys, comm, retain_last_layer=False)
            full_fp32 = gather_full_fp32_master(ranks, base)
            max_diff = (full_fp32 - ref_final).abs().max().item()
            comm_per_step = comm.bytes_per_rank / n_steps
            comm_elems = comm_per_step / (2.0 * psi * ring_factor)

            assert mem["persistent_bytes"] == expected_mem[stage], (
                f"Stage {stage} byte mismatch: {mem['persistent_bytes']} vs {expected_mem[stage]}"
            )
            assert abs(comm_elems - expected_comm_elems[stage]) <= 1e-9, (
                f"Stage {stage} comm mismatch: {comm_elems} vs {expected_comm_elems[stage]}"
            )
            assert max_diff <= 1e-6, f"Stage {stage} param diff {max_diff}"

            extra = f", ephemeral_1layer={mem['ephemeral_peak_bytes']} B" if stage == 3 else ""
            print(
                f"  Stage {stage} (ZeRO-{stage}): mem={mem['persistent_bytes']:7d} B "
                f"(theory {expected_mem[stage]:7d} B), "
                f"comm/step={comm_per_step:9.1f} B ({comm_elems:.2f} Psi elems), "
                f"max_diff={max_diff:.2e}{extra}"
            )

        # Verify ZeRO-3 with last-layer retention across fwd->bwd turnaround: (3 - 1/L) Psi elems.
        ranks_ret = init_zero_cluster(base, stage=3, world_size=world_size)
        comm_ret = RingCollectiveSim(world_size)
        for xs, ys in batches:
            run_zero_step(ranks_ret, base, xs, ys, comm_ret, retain_last_layer=True)
        full_ret = gather_full_fp32_master(ranks_ret, base)
        ret_diff = (full_ret - ref_final).abs().max().item()
        ret_elems = (comm_ret.bytes_per_rank / n_steps) / (2.0 * psi * ring_factor)
        assert abs(ret_elems - (3.0 - 1.0 / n_layers)) <= 1e-9
        assert comm_ret.op_counts["all_gather"] == n_steps * (2 * n_layers - 1)
        assert ret_diff <= 1e-6
        print(
            f"  Stage 3 (retain L_last): all_gathers/step={comm_ret.op_counts['all_gather'] // n_steps} "
            f"(2L-1={2 * n_layers - 1}), comm={ret_elems:.2f} Psi elems, max_diff={ret_diff:.2e}"
        )


def main() -> None:
    print(f"Environment: PyTorch {torch.__version__} on CPU (Apple M3 Max arm64)")
    test_bucketed_dp_with_no_sync()
    test_zero_stages_parity_and_bytes()
    events_1 = plan_zero3_prefetch_events(n_layers=1)
    assert events_1[0] == ("wait", "AllGather(L0)")
    assert events_1[-2] == ("wait", "ReduceScatter(L0)")
    assert events_1[-1][0] == "Optimizer(1/N_d)"
    events = plan_zero3_prefetch_events(n_layers=3)
    ag_count = sum("AllGather" in c for _, c in events)
    rs_count = sum("ReduceScatter" in c for _, c in events)
    assert ag_count == 5 and rs_count == 3
    print(f"\n[ZeRO-3 prefetch schedule, L=3] AllGathers={ag_count} (2L-1), ReduceScatters={rs_count} (L):")
    for comp, comm in events:
        print(f"  {comp:<18} || {comm}")
    print("\nAll ch02_examples self-tests passed.")


if __name__ == "__main__":
    main()
