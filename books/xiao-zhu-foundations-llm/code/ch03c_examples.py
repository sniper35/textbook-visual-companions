#!/usr/bin/env python3
"""Sections 3.3-3.4 (learning to prompt): the code shown on the companion page, runnable.

    uv run --no-project --with numpy --with torch python books/xiao-zhu-foundations-llm/code/ch03c_examples.py
    uv run --no-project --with numpy --with torch --with transformers python books/xiao-zhu-foundations-llm/code/ch03c_examples.py
        (the second form also runs the GPT-2 prompt-shortening example, if GPT-2 is in the local Hugging Face cache)

The page's listings are the regions marked `# [region: name]`, copied in by tools/listings.py.
checks/ch03c_softprompt.py imports this file, so the measured figures on the page ran this code.

The toy world. A character-level model reads "<instruction>:<input>><output>." and is trained to write
the output. Inputs are 3-6 letters from a-h. Four tasks, three instructions each:
    reverse the letters:cafe>efac.        sort it:cafe>acef.        shift each letter:cafe>dbga.
Shapes follow PyTorch: a batch of sequences is (B, T, d). The book writes one sequence as rows h_0 ... h_m.
"""
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

LETTERS = "abcdefgh"
VOCAB = "_ abcdefghijklmnopqrstuvwxyz:>."          # '_' (id 0) is padding
STOI = {ch: i for i, ch in enumerate(VOCAB)}


def encode(s):
    return [STOI[c] for c in s]


def shift(z):
    return "".join(LETTERS[(LETTERS.index(c) + 1) % len(LETTERS)] for c in z)


TASKS = {
    "copy": (lambda z: z, ["copy the letters", "repeat the letters", "copy it"]),
    "reverse": (lambda z: z[::-1], ["reverse the letters", "write it backwards", "reverse it"]),
    "sort": (lambda z: "".join(sorted(z)), ["sort the letters", "put letters in order", "sort it"]),
    "shift": (shift, ["shift each letter", "move letters up one", "shift it"]),
}
NEW_TASK = lambda z: shift(z[::-1])                # never seen in training: reverse, then shift


def random_input(rng):
    return "".join(rng.choice(LETTERS) for _ in range(rng.randint(3, 6)))


def batch(pairs):
    """pairs: [(prefix, output)] -> ids (B, T), loss mask (B, T) that is 1 where the next token is output.

    The model reads prefix + output + '.', and position t predicts token t + 1."""
    seqs = [encode(p + y + ".") for p, y in pairs]
    T = max(map(len, seqs))
    ids = torch.zeros(len(seqs), T, dtype=torch.long)
    mask = torch.zeros(len(seqs), T)
    for i, ((p, _), s) in enumerate(zip(pairs, seqs)):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, len(p) - 1:len(s) - 1] = 1.0
    return ids, mask


# [region: tiny_lm]
class Block(nn.Module):
    """Pre-norm Transformer layer with causal self-attention."""

    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):                                    # x: (B, T, d)
        B, T, d = x.shape
        a = self.ln1(x)
        q, k, v = (f(a).view(B, T, self.heads, -1).transpose(1, 2) for f in (self.q, self.k, self.v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)   # (B, heads, T, d / heads)
        x = x + self.o(y.transpose(1, 2).reshape(B, T, d))
        return x + self.ff(self.ln2(x))


class TinyLM(nn.Module):
    def __init__(self, V=len(VOCAB), d=64, L=2, heads=4, ctx=64):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(L))
        self.ln_f, self.head = nn.LayerNorm(d), nn.Linear(d, V)

    def forward(self, ids, soft=None, prefix=None, start=0):
        """ids: (B, m) tokens.  soft: (n, d) prompt-tuning vectors.  prefix: (L, n, d), one set per layer.
        start: position number of the first token (soft vectors carry no position of their own).

        Returns logits (B, m, V) for the m tokens only: outputs at soft or prefix positions are dropped."""
        B, m = ids.shape
        h = self.tok(ids) + self.pos(torch.arange(start, start + m))
        if soft is not None:                                         # prompt tuning: p_0 ... p_n e_0 ... e_m
            h = torch.cat([soft.expand(B, -1, -1), h], dim=1)
        for l, block in enumerate(self.blocks):
            if prefix is not None:                                   # (3.20): H^l = p^l_0 ... p^l_n h^l_0 ... h^l_m
                h = torch.cat([prefix[l].expand(B, -1, -1), h], dim=1)
            h = block(h)
            if prefix is not None:                                   # (3.21): keep the last m outputs
                h = h[:, -m:]
        return self.head(self.ln_f(h[:, -m:]))
# [end]


# [region: soft_prompt]
START = 16        # the tokens keep the positions they would have after a 16-character instruction


class PromptTuning(nn.Module):
    """n trainable vectors in front of the token embeddings (Lester et al., 2021). The LLM is frozen."""

    def __init__(self, lm, n, init=None, start=START):
        super().__init__()
        self.lm = lm.requires_grad_(False)                           # every original weight stays fixed
        d = lm.tok.embedding_dim
        std = lm.tok.weight.std().item()                             # start at the scale of real embeddings
        self.p = nn.Parameter(init.clone() if init is not None else std * torch.randn(n, d))   # (n, d)
        self.start = start

    def forward(self, ids):
        return self.lm(ids, soft=self.p, start=self.start)


class PrefixTuning(nn.Module):
    """n trainable vectors in front of the input of every layer, as in (3.20)-(3.22)."""

    def __init__(self, lm, n, start=START):
        super().__init__()
        self.lm = lm.requires_grad_(False)
        L, d = len(lm.blocks), lm.tok.embedding_dim
        self.p = nn.Parameter(lm.tok.weight.std().item() * torch.randn(L, n, d))   # (L, n, d): L x n x d numbers
        self.start = start

    def forward(self, ids):
        return self.lm(ids, prefix=self.p, start=self.start)


def trainable(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
# [end]


# [region: lora]
class LoRALinear(nn.Module):
    """y = W x + B A x with W frozen, A (r, d_in) and B (d_out, r) trained (Hu et al., 2021)."""

    def __init__(self, base, r):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))     # B = 0: training starts at the base model

    def forward(self, x):
        return self.base(x) + (x @ self.A.T) @ self.B.T


def add_lora(lm, r):
    """Freeze the model and put rank-r adapters on the query and value maps of every layer."""
    lm.requires_grad_(False)
    for block in lm.blocks:
        block.q, block.v = LoRALinear(block.q, r), LoRALinear(block.v, r)
    return lm
# [end]


# [region: distill]
def distill_loss(student_logits, teacher_logits, mask, kind="kl"):
    """Context distillation, token by token along the teacher's own output y-hat.

    student_logits: (B, T, V) from Pr^s_theta(. | c', z, y-hat_<t);  teacher_logits: (B, T, V) from
    Pr^t(. | c, z, y-hat_<t), computed without gradient;  mask: (B, T), 1 on the positions of y-hat.
      kind="kl"   : KL(P^t || P^s_theta) at each position, the token-level form of (3.16)
      kind="hard" : -log Pr^s_theta(y-hat_t), the hard-target loss (3.15) with its minus sign
    """
    logp_s = F.log_softmax(student_logits, dim=-1)
    if kind == "kl":
        logp_t = F.log_softmax(teacher_logits, dim=-1)
        per_token = (logp_t.exp() * (logp_t - logp_s)).sum(-1)     # sum over the vocabulary
    else:
        y_hat = teacher_logits.argmax(-1, keepdim=True)              # the teacher's greedy token
        per_token = -logp_s.gather(-1, y_hat).squeeze(-1)
    return (per_token * mask).sum() / mask.sum()
# [end]


# [region: search]
def prompt_search(init, score, expand, keep=3, rounds=5):
    """Section 3.3.1: evaluate the pool C, prune it to the best `keep`, expand, repeat.

    score(prompt) -> float, higher is better (here: log-likelihood of the right answers on a validation set).
    expand(C) -> new prompts made from C, the C' = Expand(C, f) of (3.10)."""
    C, seen, history = list(dict.fromkeys(init)), {}, []
    for _ in range(rounds):
        for c in C:
            if c not in seen:
                seen[c] = score(c)                                   # performance estimation
        ranked = sorted(C, key=seen.get, reverse=True)
        history.append([(c, seen[c], i < keep) for i, c in enumerate(ranked)])
        C = ranked[:keep]                                            # pruning
        C = list(dict.fromkeys(C + expand(C)))                       # expansion; the survivors stay in the pool
    best = max(seen, key=seen.get)
    return best, seen[best], history


def edit_expand(words, rng, per=4):
    """Word-level edits of each prompt (delete, insert, substitute, swap), in the spirit of Prasad et al. (2023)."""
    def expand(C):
        out = []
        for c in C:
            for _ in range(per):
                w, op = c.split(), rng.choice(["delete", "insert", "substitute", "swap"])
                i = rng.randrange(len(w))
                if op == "delete" and len(w) > 1:
                    del w[i]
                elif op == "insert" and len(w) < 4:
                    w.insert(rng.randrange(len(w) + 1), rng.choice(words))
                elif op == "swap" and len(w) > 1:
                    j = rng.randrange(len(w))
                    w[i], w[j] = w[j], w[i]
                else:
                    w[i] = rng.choice(words)
                out.append(" ".join(w))
        return out
    return expand
# [end]


# [region: shorten]
def self_information(text, lm, tokenizer):
    """Bits of surprise of every token given the tokens before it, -log2 Pr(x_i | x_<i), from a small causal LM."""
    ids = tokenizer(text, return_tensors="pt").input_ids                  # (1, m)
    with torch.no_grad():
        logp = F.log_softmax(lm(ids).logits[0, :-1], dim=-1)              # (m - 1, V)
    bits = -logp.gather(-1, ids[0, 1:, None])[:, 0] / math.log(2)
    tokens = [tokenizer.decode(int(i)) for i in ids[0]]
    return tokens, [math.inf] + bits.tolist()                             # the first token has no context: keep it


def keep_most_informative(tokens, bits, keep=0.6):
    """Drop the least surprising tokens until a fraction `keep` of them is left, in the original order."""
    k = max(1, round(keep * len(tokens)))
    order = sorted(range(len(tokens)), key=lambda i: -bits[i])[:k]
    return "".join(tokens[i] for i in sorted(order))
# [end]


# ---------------------------------------------------------------------------------------- training helpers
def pretrain(steps=3000, seed=0, B=128, lr=3e-3, log=None):
    """Instruction-follow pre-training on the four tasks: loss on the output tokens only."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    lm = TinyLM()
    opt = torch.optim.AdamW(lm.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    for step in range(steps):
        pairs = []
        for _ in range(B):
            f, instrs = TASKS[rng.choice(list(TASKS))]
            z = random_input(rng)
            pairs.append((rng.choice(instrs) + ":" + z + ">", f(z)))
        ids, mask = batch(pairs)
        loss = masked_ce(lm(ids), ids, mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if log and (step + 1) % 500 == 0:
            log(f"  pretrain step {step + 1}: loss {loss.item():.4f}")
    return lm.eval()


def masked_ce(logits, ids, mask):
    """Mean cross-entropy of the next token at the positions where mask = 1."""
    ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none")
    m = mask[:, :-1].reshape(-1)
    return (ce * m).sum() / m.sum()


@torch.no_grad()
def exact_match(model, pairs, chunk=256):
    """Fraction of examples whose whole output is right under greedy decoding.

    With teacher forcing, every output token being the arg max is the same event as greedy decoding
    producing exactly that output, so one forward pass suffices."""
    good = 0
    for i in range(0, len(pairs), chunk):
        ids, mask = batch(pairs[i:i + chunk])
        pred = model(ids)[:, :-1].argmax(-1)
        ok = (pred == ids[:, 1:]) | (mask[:, :-1] == 0)
        good += int(ok.all(1).sum())
    return good / len(pairs)


@torch.no_grad()
def mean_logprob(model, pairs):
    """Average log-probability per output token (including the final '.')."""
    ids, mask = batch(pairs)
    return -masked_ce(model(ids), ids, mask).item()


@torch.no_grad()
def greedy(model, prefixes, max_new=8):
    """Greedy outputs for prefixes of equal length."""
    ids = torch.tensor([encode(p) for p in prefixes])
    out = [""] * len(prefixes)
    done = [False] * len(prefixes)
    for _ in range(max_new):
        nxt = model(ids)[:, -1].argmax(-1)
        for i, t in enumerate(nxt.tolist()):
            if not done[i]:
                if VOCAB[t] == ".":
                    done[i] = True
                else:
                    out[i] += VOCAB[t]
        ids = torch.cat([ids, nxt[:, None]], 1)
        if all(done):
            break
    return out


# ---------------------------------------------------------------------------------------- self-test
def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    print("# Section 3.3 examples: self-test")

    # 1. The gradient of KL(P^t || P^s) with respect to the student's logits is P^s - P^t, and the
    #    cross-entropy -sum P^t log P^s, (3.14) with its minus sign, has the same gradient.
    t_logits, s_logits = torch.randn(1, 1, 5), torch.randn(1, 1, 5, requires_grad=True)
    one = torch.ones(1, 1)
    g_kl = torch.autograd.grad(distill_loss(s_logits, t_logits, one, "kl"), s_logits)[0]
    ce = -(F.softmax(t_logits, -1) * F.log_softmax(s_logits, -1)).sum()
    g_ce = torch.autograd.grad(ce, s_logits)[0]
    want = F.softmax(s_logits, -1) - F.softmax(t_logits, -1)
    d1, d2 = (g_kl - want).abs().max().item(), (g_ce - g_kl).abs().max().item()
    print(f"KL gradient = P^s - P^t: max diff {d1:.1e};  cross-entropy gradient = KL gradient: max diff {d2:.1e}")
    assert d1 < 1e-6 and d2 < 1e-6

    # 2. Trainable-parameter counts: prompt tuning n x d, prefix tuning L x n x d (book p. 147), LoRA 2 x L x 2 r d.
    lm = TinyLM()
    full = trainable(lm)
    pt, px = PromptTuning(lm, 4), PrefixTuning(lm, 4)
    lo = add_lora(TinyLM(), 4)
    print(f"tiny model: {full:,} weights;  prompt tuning n=4: {trainable(pt)};  prefix tuning n=4: {trainable(px)};  LoRA r=4: {trainable(lo)}")
    assert (full, trainable(pt), trainable(px), trainable(lo)) == (full, 4 * 64, 2 * 4 * 64, 2 * 2 * 4 * (64 + 64))

    # 3. Prompt tuning is a special case of prefix tuning: feed the prompt-tuned model's own outputs at the
    #    soft positions back in as the prefixes of the next layer, and the logits are the same.
    lm = TinyLM().eval()
    ids, n = torch.randint(1, len(VOCAB), (3, 9)), 4
    soft = torch.randn(n, 64)
    h = torch.cat([soft.expand(3, -1, -1), lm.tok(ids) + lm.pos(torch.arange(START, START + 9))], 1)
    pre = [soft]
    for block in lm.blocks[:-1]:
        h = block(h)
        pre.append(h[0, :n])                     # the soft positions see only each other: the same for every row
    a, b = lm(ids, soft=soft, start=START), lm(ids, prefix=torch.stack(pre), start=START)
    print(f"prompt tuning = prefix tuning with p^(l+1) = the layer's own output at the prefix positions: max diff {(a - b).abs().max().item():.1e}")
    assert torch.allclose(a, b, atol=1e-5)

    # 4. The search loop on a stub scorer (no model): the score is minus the number of edits from a target.
    target = "write it backwards".split()

    def stub(c):
        w = c.split()
        return -sum(x != y for x, y in zip(w + [""] * 4, target + [""] * 4))
    rng = random.Random(1)
    best, s, hist = prompt_search(["copy it", "sort the letters"], stub, edit_expand(target + ["copy", "sort"], rng, per=6), rounds=12)
    print(f"stub search: best '{best}' with score {s} after {len(hist)} rounds; round-1 best {hist[0][0][1]}")
    assert s > hist[0][0][1]

    # 5. A short pre-training run, then a 4-vector soft prompt learns 'reverse' with no instruction at all.
    lm = pretrain(steps=1200, seed=0)
    rng = random.Random(7)
    test = [random_input(rng) for _ in range(300)]
    acc_hard = exact_match(lm, [("reverse the letters:" + z + ">", z[::-1]) for z in test])
    pt = PromptTuning(lm, 4)
    opt = torch.optim.Adam(pt.parameters(), lr=0.1)                 # soft prompts need a high learning rate
    before = exact_match(pt, [(":" + z + ">", z[::-1]) for z in test])
    for _ in range(400):
        zs = [random_input(rng) for _ in range(64)]
        ids, mask = batch([(":" + z + ">", z[::-1]) for z in zs])
        loss = masked_ce(pt(ids), ids, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pt.parameters(), 1.0)
        opt.step()
    after = exact_match(pt, [(":" + z + ">", z[::-1]) for z in test])
    print(f"1,200-step model: 'reverse the letters' {acc_hard:.2f};  soft prompt n=4, before {before:.2f}, after 400 steps {after:.2f}"
          f"  ({trainable(pt)} trained numbers, {sum(p.numel() for p in lm.parameters()):,} frozen)")
    assert acc_hard > 0.8 and after > 0.5 and before < 0.3

    # 6. Prompt shortening with GPT-2's self-information, if transformers and GPT-2 are available offline.
    try:
        import os
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import GPT2LMHeadModel, GPT2TokenizerFast
        tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
        gpt2 = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()
    except Exception as e:                                           # noqa: BLE001
        print(f"GPT-2 example skipped ({type(e).__name__})")
        return
    text = "The task involves developing a language model capable of understanding and responding to user inquiries."
    tokens, bits = self_information(text, gpt2, tok)
    short = keep_most_informative(tokens, bits, keep=0.6)
    print(f"GPT-2: {len(tokens)} tokens -> {round(0.6 * len(tokens))}:{short!r}")
    assert len(tok(short).input_ids) <= round(0.6 * len(tokens)) + 2


if __name__ == "__main__":
    main()
