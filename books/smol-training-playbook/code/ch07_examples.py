"""Runnable Chapter 7 implementation examples for Allal et al. (2025), pp. 129-143.

Run locally with:
    .venv/bin/python books/smol-training-playbook/code/ch07_examples.py
"""
from __future__ import annotations

from dataclasses import dataclass

from jinja2 import Environment, nodes
from jinja2.ext import Extension
import torch
import torch.nn.functional as F


# [region: assistant_mask]
class GenerationTagExtension(Extension):
    """Minimal Jinja2 extension implementing {% generation %} ... {% endgeneration %}."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(
            self.call_method("_wrap_gen"), [], [], body
        ).set_lineno(lineno)

    def _wrap_gen(self, caller):
        return f"\x02GEN_START\x03{caller()}\x02GEN_END\x03"


# Compare p. 132 template (header inside generation block) vs header-masked variant.
TEMPLATE_HEADER_SUPERVISED = """{%- for message in messages -%}
{%- if message.role == "user" -%}
{{ "<|im_start|>user\n" + message.content + "<|im_end|>\n" }}
{%- elif message.role == "assistant" -%}
{%- generation -%}
{{ "<|im_start|>assistant\n" + message.content + "<|im_end|>\n" }}
{%- endgeneration -%}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{ "<|im_start|>assistant\n" }}
{%- endif -%}"""

TEMPLATE_HEADER_MASKED = """{%- for message in messages -%}
{%- if message.role == "user" -%}
{{ "<|im_start|>user\n" + message.content + "<|im_end|>\n" }}
{%- elif message.role == "assistant" -%}
{{ "<|im_start|>assistant\n" }}
{%- generation -%}
{{ message.content + "<|im_end|>\n" }}
{%- endgeneration -%}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{ "<|im_start|>assistant\n" }}
{%- endif -%}"""


@dataclass(frozen=True)
class MaskedTurn:
    text: str
    mask: int  # 1 = supervised assistant span, 0 = masked prompt/header


def render_with_spans(messages: list[dict[str, str]], mask_header: bool) -> list[MaskedTurn]:
    """Render ChatML turns using GenerationTagExtension and extract mask spans."""
    env = Environment(extensions=[GenerationTagExtension])
    tmpl = env.from_string(
        TEMPLATE_HEADER_MASKED if mask_header else TEMPLATE_HEADER_SUPERVISED
    )
    marked = tmpl.render(messages=messages, add_generation_prompt=False)
    spans: list[MaskedTurn] = []
    pos = 0
    while pos < len(marked):
        start = marked.find("\x02GEN_START\x03", pos)
        if start == -1:
            if pos < len(marked):
                spans.append(MaskedTurn(marked[pos:], 0))
            break
        if start > pos:
            spans.append(MaskedTurn(marked[pos:start], 0))
        body_start = start + len("\x02GEN_START\x03")
        end = marked.index("\x02GEN_END\x03", body_start)
        spans.append(MaskedTurn(marked[body_start:end], 1))
        pos = end + len("\x02GEN_END\x03")
    return spans


def shifted_sft_loss(
    logits: torch.Tensor,          # (B, T, V)
    input_ids: torch.Tensor,       # (B, T)
    assistant_mask: torch.Tensor,  # (B, T) in {0, 1}
    mask_user: bool = True,
) -> tuple[torch.Tensor, int]:
    """Compute causal next-token cross-entropy with optional user-turn masking."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    shift_mask = assistant_mask[:, 1:].contiguous()
    if mask_user:
        shift_labels = shift_labels.masked_fill(shift_mask == 0, -100)
        n_active = int((shift_mask == 1).sum().item())
    else:
        n_active = int(shift_labels.numel())
    if n_active == 0:
        raise ValueError("shifted_sft_loss requires at least one active token")
    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="mean",
    )
    return loss, n_active
# [end]


# [region: packing_and_mask]
def best_fit_decreasing(lengths: list[int], max_len: int) -> list[list[tuple[int, int]]]:
    """Pack (doc_id, length) items into bins of capacity max_len without splitting."""
    if max_len <= 0:
        raise ValueError(f"max_len must be positive, got {max_len}")
    for doc_id, length in enumerate(lengths):
        if length <= 0:
            raise ValueError(f"doc {doc_id} length must be positive, got {length}")
        if length > max_len:
            raise ValueError(f"doc {doc_id} length {length} exceeds max_len {max_len}")
    items = sorted(enumerate(lengths), key=lambda pair: (-pair[1], pair[0]))
    bins: list[list[tuple[int, int]]] = []
    remaining: list[int] = []
    for doc_id, length in items:
        best_idx = -1
        best_leftover = max_len + 1
        for i, rem in enumerate(remaining):
            if length <= rem and (rem - length) < best_leftover:
                best_idx = i
                best_leftover = rem - length
        if best_idx == -1:
            bins.append([(doc_id, length)])
            remaining.append(max_len - length)
        else:
            bins[best_idx].append((doc_id, length))
            remaining[best_idx] -= length
    return bins


def build_packed_metadata(
    bin_docs: list[tuple[int, int]], max_len: int, pad_doc_id: int = -1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (doc_ids, position_ids, attn_mask_bool) for one packed row.

    attn_mask_bool[q, k] is True iff query q may attend to key k:
    causal (q >= k), same document, and neither position is padding.
    """
    doc_ids = torch.full((max_len,), pad_doc_id, dtype=torch.long)
    pos_ids = torch.zeros((max_len,), dtype=torch.long)
    cursor = 0
    for doc_id, length in bin_docs:
        doc_ids[cursor : cursor + length] = doc_id
        pos_ids[cursor : cursor + length] = torch.arange(length, dtype=torch.long)
        cursor += length
    q_idx = torch.arange(max_len).unsqueeze(1)
    k_idx = torch.arange(max_len).unsqueeze(0)
    same_doc = (doc_ids.unsqueeze(1) == doc_ids.unsqueeze(0)) & (doc_ids.unsqueeze(1) >= 0)
    causal = q_idx >= k_idx
    allow = same_doc & causal
    return doc_ids, pos_ids, allow


def packed_self_attention(
    x: torch.Tensor,             # (T, D)
    w_qkv: torch.Tensor,         # (D, 3*D)
    allow_mask: torch.Tensor,    # (T, T) bool
) -> torch.Tensor:
    """Minimal single-head attention verifying zero cross-document gradient leak."""
    t_len, d_model = x.shape
    q, k, v = (x @ w_qkv).chunk(3, dim=-1)
    scores = (q @ k.T) / (d_model ** 0.5)
    # Use -1e9 only on rows that have at least one valid key; pad rows stay 0.
    valid_row = allow_mask.any(dim=-1, keepdim=True)
    safe_mask = torch.where(valid_row, allow_mask, torch.eye(t_len, dtype=torch.bool))
    masked = scores.masked_fill(~safe_mask, float("-inf"))
    weights = torch.softmax(masked, dim=-1)
    weights = weights * valid_row.to(weights.dtype)
    return weights @ v
# [end]


# [region: distributed_bugs]
def bf16_vs_fp32_master_step(
    w_init: float = 1.0, grad_val: float = 1.0, lr: float = 2e-5, steps: int = 200
) -> tuple[float, float]:
    """Compare native BF16 SGD parameter updates against FP32 master-weight updates."""
    w_bf16 = torch.tensor([w_init], dtype=torch.bfloat16)
    g_bf16 = torch.tensor([grad_val], dtype=torch.bfloat16)
    lr_bf16 = torch.tensor([lr], dtype=torch.bfloat16)
    for _ in range(steps):
        w_bf16 = w_bf16 - lr_bf16 * g_bf16

    w_fp32 = torch.tensor([w_init], dtype=torch.float32)
    g_fp32 = torch.tensor([grad_val], dtype=torch.float32)
    for _ in range(steps):
        w_fp32 = w_fp32 - lr * g_fp32
    return float(w_bf16.item()), float(w_fp32.item())


def compare_rank_loss_reduction(
    rank_logits: list[torch.Tensor],   # each (N_r, V) active supervised tokens on rank r
    rank_targets: list[torch.Tensor],  # each (N_r,)
) -> dict[str, float]:
    """Compare naive mean-of-rank-means against exact global token-weighted reduction."""
    all_logits = torch.cat(rank_logits, dim=0).detach().requires_grad_(True)
    all_targets = torch.cat(rank_targets, dim=0)
    ref_loss = F.cross_entropy(all_logits, all_targets, reduction="mean")
    ref_loss.backward()
    g_ref = all_logits.grad.detach()

    # Buggy DDP pattern: each rank averages locally, then AllReduce averages across K ranks.
    k_ranks = len(rank_logits)
    naive_grads = []
    for logits_r, targets_r in zip(rank_logits, rank_targets):
        lr_clone = logits_r.detach().requires_grad_(True)
        loss_r = F.cross_entropy(lr_clone, targets_r, reduction="mean")
        (loss_r / k_ranks).backward()
        naive_grads.append(lr_clone.grad.detach())
    g_naive = torch.cat(naive_grads, dim=0)

    # Fixed pattern: each rank sums loss and scales by total active tokens across all ranks.
    total_tokens = sum(int(t.numel()) for t in rank_targets)
    fixed_grads = []
    for logits_r, targets_r in zip(rank_logits, rank_targets):
        lr_clone = logits_r.detach().requires_grad_(True)
        loss_sum = F.cross_entropy(lr_clone, targets_r, reduction="sum")
        (loss_sum / total_tokens).backward()
        fixed_grads.append(lr_clone.grad.detach())
    g_fixed = torch.cat(fixed_grads, dim=0)

    eps = torch.finfo(g_ref.dtype).eps
    ref_norm = float(g_ref.norm().item())
    naive_rel_err = float((g_naive - g_ref).norm().item() / ref_norm)
    fixed_rel_err = float((g_fixed - g_ref).norm().item() / ref_norm)
    assert fixed_rel_err <= 200 * eps * max(1.0, ref_norm)
    return {
        "naive_rel_err": naive_rel_err,
        "fixed_rel_err": fixed_rel_err,
        "ref_loss": float(ref_loss.item()),
    }
# [end]


def main() -> None:
    torch.manual_seed(7)

    # 1. Assistant-only mask check
    msgs = [
        {"role": "user", "content": "State one prime above 10."},
        {"role": "assistant", "content": "11 is prime."},
    ]
    spans_sup = render_with_spans(msgs, mask_header=False)
    spans_msk = render_with_spans(msgs, mask_header=True)
    header_chars_sup = sum(len(s.text) for s in spans_sup if s.mask == 1)
    header_chars_msk = sum(len(s.text) for s in spans_msk if s.mask == 1)
    assert header_chars_sup - header_chars_msk == len("<|im_start|>assistant\n")

    logits = torch.randn(1, 10, 32, requires_grad=True)
    ids = torch.randint(0, 32, (1, 10))
    amask = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1, 1]])
    loss_m, n_m = shifted_sft_loss(logits, ids, amask, mask_user=True)
    loss_u, n_u = shifted_sft_loss(logits, ids, amask, mask_user=False)
    assert n_m == 6 and n_u == 9
    print(
        f"Assistant mask: active_tokens masked={n_m} vs unmasked={n_u}, "
        f"loss_masked={loss_m.item():.4f}, loss_unmasked={loss_u.item():.4f}, "
        f"header_chars_removed={header_chars_sup - header_chars_msk}"
    )

    # 2. Packing and block-diagonal isolation check
    lengths = [6, 3, 5, 4, 2]
    bins = best_fit_decreasing(lengths, max_len=8)
    assert len(bins) == 3
    doc_ids, pos_ids, allow = build_packed_metadata(bins[1], max_len=8)
    x = torch.randn(8, 16, requires_grad=True)
    w_qkv = torch.randn(16, 48)
    out = packed_self_attention(x, w_qkv, allow)
    first_len = bins[1][0][1]
    second_start = first_len
    second_end = first_len + bins[1][1][1]
    # Differentiate only doc-0 output; doc-1 input gradient must be exactly zero.
    out[:first_len].sum().backward()
    leak = float(x.grad[second_start:second_end].abs().max().item())
    assert leak == 0.0
    print(
        f"Packing BFD: lengths={lengths}, max_len=8 -> {len(bins)} bins, "
        f"cross_doc_grad_leak={leak:.1e}"
    )

    # 3. BF16 stagnation + uneven-rank reduction check
    w_bf16, w_fp32 = bf16_vs_fp32_master_step(w_init=1.0, grad_val=1.0, lr=2e-5, steps=200)
    assert w_bf16 == 1.0 and abs(w_fp32 - (1.0 - 200 * 2e-5)) < 1e-5
    r0_l = torch.randn(20, 64)
    r1_l = torch.randn(180, 64)
    r0_t = torch.randint(0, 64, (20,))
    r1_t = torch.randint(0, 64, (180,))
    red = compare_rank_loss_reduction([r0_l, r1_l], [r0_t, r1_t])
    assert red["naive_rel_err"] > 0.5 and red["fixed_rel_err"] < 1e-5
    print(
        f"BF16 step (200x lr=2e-5): w_bf16={w_bf16:.6f}, w_fp32={w_fp32:.6f} | "
        f"Rank reduction (20 vs 180 tok): naive_rel_err={red['naive_rel_err']:.4f}, "
        f"fixed_rel_err={red['fixed_rel_err']:.2e}"
    )


if __name__ == "__main__":
    main()
