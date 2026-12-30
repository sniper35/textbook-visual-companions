#!/usr/bin/env python3
"""Xiao & Zhu, Foundations of LLMs, Sections 2.1-2.2: the code shown on the companion page, runnable.

    uv run --no-project --with numpy --with torch python books/xiao-zhu-foundations-llm/code/ch02a_examples.py

The page's listings are the regions marked `# [region: name]` below, copied in by tools/listings.py.
checks/ch02a_train.py imports TinyLM from this file, so the measured curves on the page come from
this exact model code.

Shapes. The book writes vectors as rows and a linear map as h W, with W of shape (d_in, d_out).
torch.nn.Linear stores the transpose, (d_out, d_in), and computes h @ W.T: the same map.
Batches come first: H has shape (B, m, d), one row per position, as in the book's H in R^{m x d}.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# [region: attention]
class CausalSelfAttention(nn.Module):
    """Multi-head QKV attention with a causal mask, (2.6)-(2.11).  H: (B, m, d) -> (B, m, d)."""

    def __init__(self, d, n_heads):
        super().__init__()
        assert d % n_heads == 0
        self.tau, self.dh = n_heads, d // n_heads        # tau heads of width d/tau
        self.W_q = nn.Linear(d, d, bias=False)           # the tau matrices W_j^q (d x d/tau), side by side
        self.W_k = nn.Linear(d, d, bias=False)
        self.W_v = nn.Linear(d, d, bias=False)
        self.W_head = nn.Linear(d, d, bias=False)        # (2.7): Merge(head_1..head_tau) W^head

    def forward(self, H):
        B, m, d = H.shape
        split = lambda X: X.view(B, m, self.tau, self.dh).transpose(1, 2)    # (B, tau, m, d/tau)
        Q, K, V = split(self.W_q(H)), split(self.W_k(H)), split(self.W_v(H))  # (2.9)-(2.11)
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.dh)                 # (B, tau, m, m)
        mask = torch.full((m, m), float("-inf"), device=H.device).triu(1)     # row i: 0 for keys k <= i
        alpha = torch.softmax(scores + mask, dim=-1)                          # (2.6), each row sums to 1
        heads = alpha @ V                                                     # (B, tau, m, d/tau)
        return self.W_head(heads.transpose(1, 2).reshape(B, m, d))            # concatenate, then W^head
# [end]


# [region: block]
class Block(nn.Module):
    """One decoder block: an attention sub-layer, then an FFN sub-layer, each wrapped in a residual.

    norm = 'post'    : output = LNorm(F(input) + input)            (2.4)
           'pre'     : output = F(LNorm(input)) + input            the pre-norm the text describes
           'printed' : output = LNorm(F(input)) + input            (2.5) exactly as printed
    """

    def __init__(self, d, n_heads, norm="pre"):
        super().__init__()
        self.attn = CausalSelfAttention(d, n_heads)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))   # (2.25), (2.27)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)                           # (2.23)
        self.norm = norm

    def sublayer(self, F_, ln, x):
        if self.norm == "post":
            return ln(F_(x) + x)
        if self.norm == "pre":
            return F_(ln(x)) + x                      # the residual stream itself is never normalised
        return ln(F_(x)) + x                          # 'printed'

    def forward(self, x):
        x = self.sublayer(self.attn, self.ln1, x)
        return self.sublayer(self.ffn, self.ln2, x)
# [end]


# [region: lm]
class TinyLM(nn.Module):
    """Decoder-only language model of Fig. 2.1.  tokens x: (B, m) integers -> logits: (B, m, |V|)."""

    def __init__(self, vocab, d=64, n_heads=4, n_layers=2, max_len=256, norm="pre"):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)             # token embedding
        self.pos = nn.Embedding(max_len, d)           # learned positional embedding; e_i = tok + pos
        self.blocks = nn.ModuleList(Block(d, n_heads, norm) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d) if norm != "post" else nn.Identity()   # pre-norm needs a last LNorm
        self.W_o = nn.Linear(d, vocab, bias=False)    # (2.12): Softmax(H^L W^o), softmax left to the loss

    def forward(self, x):
        m = x.shape[1]
        h = self.tok(x) + self.pos(torch.arange(m, device=x.device))        # (B, m, d)
        for blk in self.blocks:
            h = blk(h)
        return self.W_o(self.ln_f(h))                                       # H^L W^o: (B, m, |V|)


def lm_loss(model, x):
    """Next-token loss: the negative of (2.13), averaged over the m predicted positions.

    Position i reads x_0..x_i and is scored on x_{i+1}; the last position has nothing to predict.
    """
    logits = model(x[:, :-1])                                             # (B, m, |V|)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
# [end]


# [region: generate]
@torch.no_grad()
def generate_greedy(model, prefix, n_new, max_len=256):
    """Table 2.1: append the arg max token (2.3) and repeat.  prefix: (1, m0) -> (1, m0 + n_new)."""
    x, logp = prefix, 0.0
    for _ in range(n_new):
        logits = model(x[:, -max_len:])[:, -1]           # only the last position's distribution
        lp = torch.log_softmax(logits, dim=-1)           # log Pr(. | x_0 .. x_{i-1})
        nxt = lp.argmax(dim=-1, keepdim=True)            # x_hat_i
        logp += float(lp.gather(-1, nxt))                # running log Pr of the sequence, (2.2)
        x = torch.cat([x, nxt], dim=1)
    return x, logp
# [end]


# [region: sft_loss]
def sft_loss(model, prompt_ids, response_ids):
    """(2.18): -log Pr(y | x), the loss on the response tokens only.

    The whole sequence [x, y] goes through the model as usual. Prompt positions get the label -100,
    which cross_entropy ignores, so no gradient comes from predicting the prompt.
    """
    seq = torch.cat([prompt_ids, response_ids], dim=1)                    # (B, m + n)
    labels = seq[:, 1:].clone()                                           # target at position i is seq[i+1]
    labels[:, : prompt_ids.shape[1] - 1] = -100                           # targets that are prompt tokens
    logits = model(seq[:, :-1])
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
                           ignore_index=-100, reduction="sum") / response_ids.numel()
# [end]


# [region: rm_loss]
class RewardModel(nn.Module):
    """An LM body with a linear head on the last position, R_omega(x, y) of Section 2.1.4."""

    def __init__(self, body: TinyLM):
        super().__init__()
        self.body = body
        self.head = nn.Linear(body.W_o.in_features, 1)

    def forward(self, seq):                               # seq = [x, y, </s>]: (B, m)
        b = self.body
        h = b.tok(seq) + b.pos(torch.arange(seq.shape[1], device=seq.device))
        for blk in b.blocks:
            h = blk(h)
        return self.head(b.ln_f(h)[:, -1]).squeeze(-1)    # (B,): one score per sequence


def ranking_loss(rewards_in_rank_order):
    """(2.19) over every pair of a ranking y_1 > y_2 > ... > y_n.  rewards: (n,) -> scalar.

    A ranking of n outputs gives n(n-1)/2 pairs; each pair adds -log Sigmoid(R(better) - R(worse)).
    """
    r = rewards_in_rank_order
    i, j = torch.triu_indices(len(r), len(r), offset=1)  # all pairs with i ranked above j
    return -F.logsigmoid(r[i] - r[j]).mean()
# [end]


# [region: rmsnorm_swiglu]
class RMSNorm(nn.Module):
    """(2.24) without the bias beta, as LLaMA and its descendants use it.  h: (..., d)."""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.alpha, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, h):
        rms = h.pow(2).mean(-1, keepdim=True).add(self.eps).sqrt()        # sigma_rms, eps inside the root
        return self.alpha * h / rms                                        # re-scale, no re-centring


class SwiGLU(nn.Module):
    """FFN with the SwiGLU activation (2.30), no biases (2.31).  h: (..., d) -> (..., d).

    Three matrices where (2.25) has two, so d_h is cut to about 8d/3 to keep the parameter count.
    """

    def __init__(self, d, d_h=None):
        super().__init__()
        d_h = d_h or int(8 * d / 3)
        self.W_1 = nn.Linear(d, d_h, bias=False)          # the gate, passed through Swish
        self.W_2 = nn.Linear(d, d_h, bias=False)          # the value it multiplies: h W_2
        self.W_f = nn.Linear(d_h, d, bias=False)          # back to width d

    def forward(self, h):
        return self.W_f(F.silu(self.W_1(h)) * self.W_2(h))                # silu(z) = z * Sigmoid(z): c = 1
# [end]


# [region: parallel]
def data_parallel_grad(model_fn, theta, batch, n_workers):
    """(2.33): each worker differentiates the loss summed over its shard; the shards' gradients add."""
    grads = []
    for shard in batch.chunk(n_workers):                  # D^1 .. D^N
        th = theta.detach().requires_grad_(True)
        model_fn(th, shard).sum().backward()              # a sum over samples, so the pieces add up
        grads.append(th.grad)
    return torch.stack(grads).sum(0)                      # in practice: one all-reduce


def tensor_parallel_ffn(h, W_h, W_f, M):
    """(2.34)-(2.35) for the FFN (2.31): split W_h by columns and W_f by rows over M devices.

    Device k holds W_h^k (d x d_h/M) and the matching rows of W_f. Each computes a partial output;
    one sum (an all-reduce) gives the full FFN output, with no communication between the two matmuls.
    """
    parts = []
    for Wh_k, Wf_k in zip(W_h.chunk(M, dim=1), W_f.chunk(M, dim=0)):
        parts.append(F.gelu(h @ Wh_k) @ Wf_k)             # elementwise activation: fine per column block
    return torch.stack(parts).sum(0)
# [end]


# [region: power_law]
def fit_power_law(x, loss, steps=3000):
    """Fit (2.37), L(x) = a x^b + e_inf, by least squares on log L.  x, loss: 1-D tensors.

    Parametrised as a = exp(log_a), e_inf = exp(log_e) so both stay positive; b is free (negative).
    """
    x, y = torch.as_tensor(x, dtype=torch.float64), torch.as_tensor(loss, dtype=torch.float64)
    log_a = torch.tensor(math.log(float(y.max() - y.min()) + 1e-3), dtype=torch.float64, requires_grad=True)
    b = torch.tensor(-0.3, dtype=torch.float64, requires_grad=True)
    log_e = torch.tensor(math.log(float(y.min()) * 0.9), dtype=torch.float64, requires_grad=True)
    scale = x.min()                                      # fit in units of the smallest x: better conditioned
    opt = torch.optim.Adam([log_a, b, log_e], lr=0.02)
    for _ in range(steps):
        opt.zero_grad()
        pred = log_a.exp() * (x / scale) ** b + log_e.exp()
        err = (pred.log() - y.log()).pow(2).mean()
        err.backward()
        opt.step()
    a = float(log_a.exp()) * float(scale) ** (-float(b))  # back to L = a x^b in the original units
    return a, float(b), float(log_e.exp()), float(err.sqrt())
# [end]


# [region: bpe]
def train_bpe(words, n_merges):
    """Byte-pair encoding (Sennrich et al., 2016): repeatedly merge the most frequent adjacent pair.

    words: {word: count}. Returns the merges in order and each word's final segmentation.
    """
    seqs = {w: list(w) + ["</w>"] for w in words}         # start from characters plus an end marker
    merges = []
    for _ in range(n_merges):
        pairs = {}
        for w, s in seqs.items():
            for p in zip(s, s[1:]):
                pairs[p] = pairs.get(p, 0) + words[w]
        if not pairs:
            break
        best = max(pairs, key=lambda p: (pairs[p], [-ord(c) for c in "".join(p)]))   # ties: alphabetical
        merges.append((best, pairs[best]))
        for w, s in seqs.items():                          # apply the merge everywhere
            out, i = [], 0
            while i < len(s):
                if i + 1 < len(s) and (s[i], s[i + 1]) == best:
                    out.append(s[i] + s[i + 1]); i += 2
                else:
                    out.append(s[i]); i += 1
            seqs[w] = out
    return merges, seqs
# [end]


def main():
    torch.manual_seed(0)
    print("# Sections 2.1-2.2 examples, self-test")

    # attention: same as PyTorch's fused kernel, and causal
    torch.set_grad_enabled(False)
    att = CausalSelfAttention(16, 4)
    H = torch.randn(2, 7, 16)
    out = att(H)
    B, m, d = H.shape
    sp = lambda X: X.view(B, m, 4, 4).transpose(1, 2)
    ref = F.scaled_dot_product_attention(sp(att.W_q(H)), sp(att.W_k(H)), sp(att.W_v(H)), is_causal=True)
    ref = att.W_head(ref.transpose(1, 2).reshape(B, m, d))
    diff = float((out - ref).abs().max())
    H2 = H.clone(); H2[:, 5:] = torch.randn(2, 2, 16)      # change the last two tokens
    leak = float((att(H2)[:, :5] - out[:, :5]).abs().max())
    assert diff < 1e-5 and leak == 0.0
    print(f"attention: matches F.scaled_dot_product_attention to {diff:.1e}; changing tokens 5-6 moves outputs 0-4 by {leak}")

    # blocks and loss
    lm = TinyLM(vocab=11, d=16, n_heads=2, n_layers=2)
    x = torch.randint(0, 11, (3, 9))
    loss = lm_loss(lm, x)
    logits = lm(x[:, :-1])
    manual = -torch.log_softmax(logits, -1).gather(-1, x[:, 1:, None]).mean()
    assert abs(float(loss - manual)) < 1e-6 and abs(float(loss) - math.log(11)) < 0.6
    print(f"lm_loss: {float(loss):.4f} = mean of -log Pr(x_i+1 | x_0..x_i) (untrained, log|V| = {math.log(11):.4f})")
    for norm in ("post", "pre", "printed"):
        assert TinyLM(11, 16, 2, 2, norm=norm)(x).shape == (3, 9, 11)

    # greedy generation: the running log-probability equals the chain rule (2.2) recomputed in one pass
    seq, logp = generate_greedy(lm, x[:1, :2], 5)
    lp_all = torch.log_softmax(lm(seq[:, :-1]), -1).gather(-1, seq[:, 1:, None]).squeeze(-1)[0, 1:]
    assert abs(logp - float(lp_all.sum())) < 1e-4
    print(f"generate_greedy: 5 tokens, log Pr = {logp:.4f}; one forward pass over the result gives {float(lp_all.sum()):.4f}")

    # SFT loss counts response tokens only
    p, r = torch.randint(0, 11, (1, 6)), torch.randint(0, 11, (1, 3))
    s = sft_loss(lm, p, r)
    full = torch.cat([p, r], 1)
    lp = torch.log_softmax(lm(full[:, :-1]), -1)
    by_hand = -sum(float(lp[0, 5 + t, r[0, t]]) for t in range(3)) / 3
    assert abs(float(s) - by_hand) < 1e-5
    print(f"sft_loss: {float(s):.4f}, the mean of -log Pr over the 3 response tokens only ({by_hand:.4f} by hand)")

    # ranking loss: 4 outputs, 6 pairs; equal rewards give log 2
    assert len(list(zip(*torch.triu_indices(4, 4, 1)))) == 6
    eq = float(ranking_loss(torch.zeros(4)))
    good = float(ranking_loss(torch.tensor([2.0, 1.0, 0.0, -1.0])))
    bad = float(ranking_loss(torch.tensor([-1.0, 0.0, 1.0, 2.0])))
    by_hand = -(3 * math.log(1 / (1 + math.exp(-1))) + 2 * math.log(1 / (1 + math.exp(-2))) + math.log(1 / (1 + math.exp(-3)))) / 6
    assert abs(eq - math.log(2)) < 1e-6 and abs(good - by_hand) < 1e-6 and bad > eq > good
    print(f"ranking_loss: equal rewards {eq:.4f} (= log 2), right order {good:.4f} (hand {by_hand:.4f}), reversed {bad:.4f}")
    rm = RewardModel(TinyLM(11, 16, 2, 2))
    assert rm(full).shape == (1,)

    # RMSNorm against PyTorch's, SwiGLU parameter count
    h = torch.randn(4, 12)
    n1, n2 = RMSNorm(12), nn.RMSNorm(12, eps=1e-6)
    dn = float((n1(h) - n2(h)).abs().max())
    assert dn < 1e-6
    sw = sum(p.numel() for p in SwiGLU(96).parameters())
    ffn = sum(p.numel() for p in nn.Sequential(nn.Linear(96, 384, bias=False), nn.Linear(384, 96, bias=False)).parameters())
    print(f"RMSNorm: matches torch.nn.RMSNorm to {dn:.1e}; SwiGLU(d=96, d_h=256) has {sw:,} weights, a 4d two-matrix FFN {ffn:,}")
    assert abs(sw - ffn) / ffn < 0.01

    # data and tensor parallelism reproduce the single-device numbers
    torch.set_grad_enabled(True)
    theta = torch.randn(5, dtype=torch.float64)
    batch = torch.randn(8, 5, dtype=torch.float64)
    loss_fn = lambda th, xb: (xb @ th - 1.0) ** 2
    th = theta.clone().requires_grad_(True)
    loss_fn(th, batch).sum().backward()
    g4 = data_parallel_grad(loss_fn, theta, batch, 4)
    dp = float((g4 - th.grad).abs().max())
    hh = torch.randn(3, 8, dtype=torch.float64)
    W_h, W_f = torch.randn(8, 32, dtype=torch.float64), torch.randn(32, 8, dtype=torch.float64)
    tp = float((tensor_parallel_ffn(hh, W_h, W_f, 4) - F.gelu(hh @ W_h) @ W_f).abs().max())
    assert dp < 1e-12 and tp < 1e-12
    print(f"data parallel, 4 workers: gradient differs from one device by {dp:.1e}; tensor parallel FFN, 4 devices: {tp:.1e}")

    # power law fit recovers known parameters
    xs = torch.logspace(4, 9, 12, dtype=torch.float64)
    ys = 30.0 * xs ** -0.25 + 1.7
    a, b, e, rmse = fit_power_law(xs, ys, steps=6000)
    assert abs(b + 0.25) < 0.01 and abs(e - 1.7) < 0.02 and abs(a / 30 - 1) < 0.1
    print(f"fit_power_law: data from 30 x^-0.25 + 1.7 gives a = {a:.2f}, b = {b:.4f}, e_inf = {e:.4f}")

    # BPE on Sennrich et al.'s example
    merges, seg = train_bpe({"low": 5, "lower": 2, "newest": 6, "widest": 3}, 10)
    print("bpe: first merges", [("".join(p), c) for p, c in merges[:4]], "; newest ->", seg["newest"])
    assert merges[0] == (("e", "s"), 9) and merges[1] == (("es", "t"), 9)
    print("all checks passed")


if __name__ == "__main__":
    main()
