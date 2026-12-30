#!/usr/bin/env python3
"""Section 3.3: the identities and counts the page states, checked numerically.

    uv run --no-project --with numpy --with torch python books/xiao-zhu-foundations-llm/checks/ch03c_identities.py

1. (3.14)-(3.16). With a minus sign, the sequence-level loss -sum_y Pr^t log Pr^s is the cross-entropy, and it
   differs from KL(P^t || P^s) by the teacher's entropy, which does not depend on theta: same gradient.
   As printed (no minus sign) and minimised as (3.13) says, gradient descent moves the student AWAY from the
   teacher. Both shown on a random distribution over 31 symbols.
2. The trainable-number counts of Scene 6 for the tiny model of code/ch03c_examples.py, by component.
3. The slice [-m-1:] of (3.21) keeps exactly the m + 1 token positions.

Writes data/ch03c-identities-2026-11-29.txt and data/ch03c-identities.json, then rebuilds assets/ch03c-data.js.
"""
import json
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / "code"))
from ch03c_examples import PrefixTuning, PromptTuning, TinyLM, add_lora, trainable  # noqa: E402

DATE = "2026-11-29"
torch.set_num_threads(2)
lines = []


def log(s=""):
    print(s)
    lines.append(s)


def main():
    torch.manual_seed(0)
    out = {}
    log(f"# ch03c identities · {DATE} · torch {torch.__version__}")

    # 1. signs of (3.14) and (3.15)
    V = 31
    t_logits = torch.randn(V, dtype=torch.float64) * 2
    p_t = F.softmax(t_logits, -1)
    H_t = -(p_t * p_t.log()).sum().item()
    s0 = torch.randn(V, dtype=torch.float64)
    worst = 0.0
    for _ in range(20):
        s = torch.randn(V, dtype=torch.float64, requires_grad=True)
        kl = (p_t * (p_t.log() - F.log_softmax(s, -1))).sum()
        ce = -(p_t * F.log_softmax(s, -1)).sum()
        g1, = torch.autograd.grad(kl, s)
        g2, = torch.autograd.grad(ce, s)
        worst = max(worst, (g1 - g2).abs().max().item(), abs(ce.item() - kl.item() - H_t))
    log(f"cross-entropy = KL + teacher entropy, and their gradients agree: largest residual over 20 random students {worst:.1e}")
    out["ce_kl_residual"] = worst

    def descend(sign, steps=50, lr=0.5):
        s = s0.clone().requires_grad_(True)
        for _ in range(steps):
            loss = sign * (p_t * F.log_softmax(s, -1)).sum()       # sign = -1: cross-entropy; +1: as printed
            g, = torch.autograd.grad(loss, s)
            with torch.no_grad():
                s -= lr * g
        return (p_t * (p_t.log() - F.log_softmax(s, -1))).sum().item()
    kl0 = (p_t * (p_t.log() - F.log_softmax(s0, -1))).sum().item()
    kl_fixed, kl_printed = descend(-1), descend(+1)
    log(f"KL(P^t || P^s) at the start {kl0:.3f}; after 50 descent steps on -sum Pr^t log Pr^s: {kl_fixed:.4f};"
        f" on sum Pr^t log Pr^s as printed in (3.14): {kl_printed:.3f}")
    out["kl_start"], out["kl_after_fixed"], out["kl_after_printed"] = kl0, kl_fixed, kl_printed
    assert kl_fixed < kl0 < kl_printed

    # 2. counts for the tiny model
    lm = TinyLM()
    d, L = 64, 2
    parts = {"token embeddings": lm.tok.weight.numel(), "position embeddings": lm.pos.weight.numel(),
             "one layer": sum(p.numel() for p in lm.blocks[0].parameters()),
             "final norm and output layer": sum(p.numel() for p in lm.ln_f.parameters()) + sum(p.numel() for p in lm.head.parameters())}
    total = sum(p.numel() for p in lm.parameters())
    assert total == parts["token embeddings"] + parts["position embeddings"] + L * parts["one layer"] + parts["final norm and output layer"]
    counts = {"total": total, "parts": parts,
              "prompt_n4": trainable(PromptTuning(TinyLM(), 4)), "prefix_n4": trainable(PrefixTuning(TinyLM(), 4)),
              "lora_r4": trainable(add_lora(TinyLM(), 4)), "last_layer": parts["one layer"]}
    out["counts"] = counts
    log(f"tiny model: {total:,} weights = " + " + ".join(f"{k} {v:,}" + (" x 2" if k == "one layer" else "") for k, v in parts.items()))
    log(f"  prompt tuning n=4: {counts['prompt_n4']} (= n d);  prefix tuning n=4: {counts['prefix_n4']} (= L n d);"
        f"  LoRA r=4 on W_q, W_v: {counts['lora_r4']:,} (= L x 2 x r(d + d));  last layer only: {counts['last_layer']:,}")

    # 3. the slice of (3.21)
    n, m = 2, 4                                                   # prefixes p_0..p_n and tokens h_0..h_m
    seq = [f"p{i}" for i in range(n + 1)] + [f"h{i}" for i in range(m + 1)]
    kept = seq[-m - 1:]
    log(f"(3.21) with n = {n}, m = {m}: Layer(H)[-m-1:] of {seq} keeps {kept}")
    assert kept == [f"h{i}" for i in range(m + 1)]
    out["slice"] = {"seq": seq, "kept": kept}

    (BOOK / "data" / "ch03c-identities.json").write_text(json.dumps(out, indent=1))
    (BOOK / "data" / f"ch03c-identities-{DATE}.txt").write_text("\n".join(lines) + "\n")
    subprocess.run([sys.executable, str(BOOK / "checks" / "ch03c_softprompt.py"), "data"], check=True)


if __name__ == "__main__":
    main()
