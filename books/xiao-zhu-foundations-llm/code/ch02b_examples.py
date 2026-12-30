#!/usr/bin/env python3
"""Xiao & Zhu, Sections 2.3-2.4 (long sequence modeling): the implementation examples on the ch02b page.

    uv run --no-project --with numpy --with torch python books/xiao-zhu-foundations-llm/code/ch02b_examples.py

The page's listings are the regions marked `# [region: name]`, copied in by tools/listings.py, so what
the page shows is what this file runs. main() runs every example and checks it against a second route
(a direct computation, or a number from checks/ch02b_identities.py).

Shapes follow PyTorch: (batch, heads, positions, d_h). Each token is a row, as in the book, so the
book's hW is `h @ W` here and its QK^T is `q @ k.transpose(-2, -1)`.
"""
import math

import torch
import torch.nn.functional as F

torch.manual_seed(0)


# [region: merge]
def partial_attention(q, k, v):
    """One node's share of (2.43)-(2.44): its keys and values only.

    q: (B, H, 1, d)   k, v: (B, H, n_u, d)
    Returns the running max, the sum of exp(score - max) and the unnormalised output.
    """
    s = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])       # (B, H, 1, n_u)  beta_{i,j} of (2.41)
    m = s.amax(-1, keepdim=True)                                # subtract the max before exp: no overflow
    p = torch.exp(s - m)
    return m, p.sum(-1, keepdim=True), p @ v                    # (B,H,1,1), (B,H,1,1), (B,H,1,d)


def merge(parts):
    """Combine the nodes' results. The book sums exp() directly; with a max per node,
    each share must first be rescaled to the global max (the 'online softmax' merge)."""
    M = torch.stack([m for m, _, _ in parts]).amax(0)           # global max over nodes
    den = sum(l * torch.exp(m - M) for m, l, _ in parts)        # the denominator of (2.43)
    num = sum(o * torch.exp(m - M) for m, _, o in parts)        # the sums of (2.44)
    return num / den
# [end]


# [region: linear]
def phi(x):
    return F.elu(x) + 1.0                                       # a positive feature map (Katharopoulos et al., 2020)


def linear_attention_step(q, k, v, state):
    """One decoding step of (2.49)-(2.51). q, k, v: (B, H, d). state = (mu, nu) or None.
    The state has a fixed size, (d x d) + d per head, however long the sequence gets."""
    qp, kp = phi(q), phi(k)
    mu, nu = state if state is not None else (0.0, 0.0)
    mu = mu + kp.unsqueeze(-1) * v.unsqueeze(-2)                # (2.50): k'^T v, an outer product (B, H, d, d)
    nu = nu + kp                                                # (2.51): (B, H, d)
    out = (qp.unsqueeze(-2) @ mu).squeeze(-2) / (qp * nu).sum(-1, keepdim=True)   # (2.49)
    return out, (mu, nu)
# [end]


# [region: window_cache]
class SinkWindowCache:
    """A fixed-size KV cache (2.53) that also keeps the first `sink` tokens as global tokens.

    Memory is sink + window positions per layer, whatever the length of the stream.
    k, v appended one position at a time: (B, H, 1, d).
    """

    def __init__(self, window, sink=0):
        self.window, self.sink = window, sink
        self.k = self.v = None
        self.pos = []                                           # which positions are held, for checking

    def append(self, k, v, t):
        self.k = k if self.k is None else torch.cat([self.k, k], dim=2)
        self.v = v if self.v is None else torch.cat([self.v, v], dim=2)
        self.pos.append(t)
        if self.k.shape[2] > self.sink + self.window:           # evict the oldest non-sink entry (FIFO)
            keep = list(range(self.sink)) + list(range(self.sink + 1, self.k.shape[2]))
            self.k, self.v = self.k[:, :, keep], self.v[:, :, keep]
            self.pos = [self.pos[i] for i in keep]

    def attend(self, q):                                        # q: (B, H, 1, d)
        return F.scaled_dot_product_attention(q, self.k, self.v)
# [end]


# [region: knn_lm]
def knn_lm(h, keys, next_tok, p_lm, k=4, lam=0.25):
    """k-NN language model (2.67)-(2.68), as in Khandelwal et al. (2020).

    h: (d,) hidden state now.   keys: (N, d) stored hidden states.
    next_tok: (N,) the token that followed each.   p_lm: (|V|,) the model's own distribution.
    """
    dist = torch.cdist(h[None], keys)[0] ** 2                   # squared L2 distance to every stored state
    d, idx = dist.topk(k, largest=False)                        # the k nearest
    w = torch.softmax(-d, dim=0)                                # weight of each neighbour
    # neighbours with the same target add up; words no neighbour predicts get 0, not exp(0)
    p_knn = torch.zeros_like(p_lm).index_add_(0, next_tok[idx], w)
    return lam * p_knn + (1 - lam) * p_lm
# [end]


# [region: gqa]
def gqa_attention(x, Wq, Wk, Wv, n_heads, n_kv, causal=True):
    """Grouped-query attention (2.73). x: (B, m, D). Wq: (D, D). Wk, Wv: (D, n_kv * d_h).

    n_kv = n_heads is multi-head attention (2.71); n_kv = 1 is multi-query attention (2.72).
    Only k and v are cached, so the cache holds n_kv heads, not n_heads.
    """
    B, m, D = x.shape
    dh = D // n_heads
    q = (x @ Wq).view(B, m, n_heads, dh).transpose(1, 2)        # (B, H, m, d_h)
    k = (x @ Wk).view(B, m, n_kv, dh).transpose(1, 2)           # (B, n_kv, m, d_h)  <- this is the cache
    v = (x @ Wv).view(B, m, n_kv, dh).transpose(1, 2)
    g = n_heads // n_kv                                         # query heads per group: g(j) = j // g
    k, v = k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    return out.transpose(1, 2).reshape(B, m, D)


def kv_cache_bytes(layers, n_kv, d_h, tokens, bytes_per=2):
    return 2 * layers * n_kv * d_h * tokens * bytes_per         # 2: one K and one V per head
# [end]


# [region: biases]
def t5_bucket(offset, n_b=32, dist_max=128):
    """(2.79) for offsets i - j >= 0, with n_b // 2 one-offset buckets (n_b even, as T5 uses it).
    Buckets n_b//2 .. n_b grow logarithmically; everything from about dist_max on lands in bucket n_b."""
    half = n_b // 2
    log_part = half + (torch.log(offset.clamp(min=1) / half) / math.log(dist_max / half) * half).floor().long()
    return torch.where(offset < half, offset, log_part.clamp(max=n_b))


def alibi_slopes(n_heads):
    """Press et al. (2022): a geometric sequence starting at 2^(-8/n), ratio 2^(-8/n). (Not 1/2^(8/k).)"""
    return torch.tensor([2 ** (-8 * k / n_heads) for k in range(1, n_heads + 1)])


def relative_bias(m, n_heads, kind, u=None):
    """The PE(i, j) added to q_i k_j^T in (2.76): (H, m, m), with -inf above the diagonal."""
    i = torch.arange(m)
    off = (i[:, None] - i[None, :])                             # i - j
    mask = torch.zeros(m, m).masked_fill(off < 0, float("-inf"))
    if kind == "t5":                                            # u: (H, n_b + 1) learned, one per bucket
        return u[:, t5_bucket(off.clamp(min=0))] + mask
    if kind == "alibi":                                         # fixed: -beta_k (i - j), (2.82)
        return -alibi_slopes(n_heads)[:, None, None] * off.clamp(min=0) + mask
    raise ValueError(kind)
# [end]


# [region: rope]
def rope_cos_sin(m, d, base=10000.0, scale=1.0, dtype=torch.float32):
    """Angles i * theta_k for (2.93). theta_k = base^(-2(k-1)/d), (2.97).
    scale < 1 is linear position interpolation (2.100): position i is read as i * scale."""
    theta = base ** (-torch.arange(0, d, 2, dtype=dtype) / d)   # (d/2,)
    ang = (torch.arange(m, dtype=dtype) * scale)[:, None] * theta   # (m, d/2); never in 16-bit

    return ang.cos().repeat_interleave(2, -1), ang.sin().repeat_interleave(2, -1)   # (m, d) each


def apply_rope(x, cos, sin):
    """(2.93): x * cos + [-x2, x1, -x4, x3, ...] * sin. x: (..., m, d), pairs (x1, x2), (x3, x4), ..."""
    rot = torch.stack((-x[..., 1::2], x[..., 0::2]), dim=-1).flatten(-2)
    return x * cos + rot * sin


def ntk_base(base, d, m, m_l):
    """Base scaling (2.102): lambda = (m / m_l)^(d / (d - 2)), so the slowest dimension is interpolated
    by m / m_l while the fastest is left almost unchanged."""
    return base * (m / m_l) ** (d / (d - 2))
# [end]


def main():
    print("# ch02b implementation examples, torch", torch.__version__)

    # merge: three nodes give the same answer as one softmax over all keys, even with large scores
    B, H, m, d = 2, 4, 96, 16
    q, k, v = torch.randn(B, H, 1, d, dtype=torch.float64) * 4, torch.randn(B, H, m, d, dtype=torch.float64) * 4, torch.randn(B, H, m, d, dtype=torch.float64)
    parts = [partial_attention(q, k[:, :, s], v[:, :, s]) for s in (slice(0, 32), slice(32, 64), slice(64, 96))]
    full = F.scaled_dot_product_attention(q, k, v)
    e = float((merge(parts) - full).abs().max())
    print(f"merge of 3 nodes vs one softmax (largest score {float((q @ k.transpose(-2, -1)).max() / 4):.0f}): max |diff| {e:.1e}")
    assert e < 1e-12

    # linear attention: step by step equals the causal parallel form
    m = 40
    Q, K, Vv = torch.randn(B, H, m, d, dtype=torch.float64), torch.randn(B, H, m, d, dtype=torch.float64), torch.randn(B, H, m, d, dtype=torch.float64)
    state, outs = None, []
    for t in range(m):
        o, state = linear_attention_step(Q[:, :, t], K[:, :, t], Vv[:, :, t], state)
        outs.append(o)
    W = torch.tril(phi(Q) @ phi(K).transpose(-2, -1))
    e = float((torch.stack(outs, 2) - (W @ Vv) / W.sum(-1, keepdim=True)).abs().max())
    print(f"linear attention, {m} recurrent steps vs parallel form: max |diff| {e:.1e}; state {d * d + d} numbers per head")
    assert e < 1e-12

    # sliding window with 2 sink tokens equals full attention under the matching mask
    win, sink, m = 6, 2, 30
    Q, K, Vv = (torch.randn(1, 2, m, 8, dtype=torch.float64) for _ in range(3))
    cache, outs = SinkWindowCache(win, sink), []
    for t in range(m):
        cache.append(K[:, :, t:t + 1], Vv[:, :, t:t + 1], t)
        outs.append(cache.attend(Q[:, :, t:t + 1]))
    i = torch.arange(m)
    allowed = (i[None] <= i[:, None]) & ((i[:, None] - i[None] < win) | (i[None] < sink))
    ref = F.scaled_dot_product_attention(Q, K, Vv, attn_mask=allowed)
    e = float((torch.cat(outs, 2) - ref).abs().max())
    print(f"sink+window cache ({sink} + {win}) over {m} steps vs masked full attention: max |diff| {e:.1e}; holds positions {cache.pos}")
    assert e < 1e-12 and cache.pos == [0, 1] + list(range(m - win, m))

    # k-NN LM: the numbers of checks/ch02b_identities.py (two neighbours predict "mat")
    vocab = ["cat", "dog", "mat", "sat", "the", "on"]
    nb_d = torch.tensor([1.0, 1.5, 2.0, 3.0])
    keys = torch.zeros(4, 4)
    keys[:, 0] = nb_d.sqrt()                                     # squared distance from h = 0 equals nb_d
    nxt = torch.tensor([2, 2, 3, 1])
    p_lm = torch.tensor([0.05, 0.10, 0.30, 0.25, 0.20, 0.10])
    p = knn_lm(torch.zeros(4), keys, nxt, p_lm)
    want = [0.0375, 0.0909, 0.4153, 0.2310, 0.15, 0.075]
    print("k-NN LM, lambda 0.25:", "  ".join(f"{w} {x:.3f}" for w, x in zip(vocab, p.tolist())))
    assert max(abs(a - b) for a, b in zip(p.tolist(), want)) < 1e-3 and abs(float(p.sum()) - 1) < 1e-6

    # GQA: n_kv = n_heads reproduces MHA, n_kv = 1 is MQA; group sharing checked against explicit loops
    D, nh = 32, 8
    x = torch.randn(2, 10, D, dtype=torch.float64)
    Wq = torch.randn(D, D, dtype=torch.float64) / D ** 0.5
    for n_kv in (8, 2, 1):
        Wk, Wv = (torch.randn(D, n_kv * D // nh, dtype=torch.float64) / D ** 0.5 for _ in range(2))
        out = gqa_attention(x, Wq, Wk, Wv, nh, n_kv)
        dh, g = D // nh, nh // n_kv
        ref = []
        for j in range(nh):                                      # head j uses key/value group j // g
            qj = x @ Wq[:, j * dh:(j + 1) * dh]
            kj, vj = x @ Wk[:, (j // g) * dh:(j // g + 1) * dh], x @ Wv[:, (j // g) * dh:(j // g + 1) * dh]
            ref.append(F.scaled_dot_product_attention(qj, kj, vj, is_causal=True))
        e = float((out - torch.cat(ref, -1)).abs().max())
        print(f"GQA n_heads={nh} n_kv={n_kv}: vs per-head loop max |diff| {e:.1e}; cache {n_kv}/{nh} of MHA's")
        assert e < 1e-12
    gib = kv_cache_bytes(32, 8, 128, 131072) / 2 ** 30
    print(f"KV cache, 32 layers x 8 KV heads x 128 x 131,072 tokens in bf16: {gib:.1f} GiB (32 KV heads: {4 * gib:.0f} GiB)")
    assert gib == 16.0

    # T5 buckets and ALiBi
    b = t5_bucket(torch.arange(0, 200))
    starts = {int(v): int(torch.nonzero(b == v)[0]) for v in b.unique()}
    print(f"T5 buckets (n_b=32, dist_max=128): first offset of buckets 16..20: {[starts[v] for v in range(16, 21)]}; bucket 32 from {starts[32]}")
    assert [starts[v] for v in range(16)] == list(range(16)) and starts[32] == 128
    print("ALiBi slopes, 8 heads:", [round(s, 4) for s in alibi_slopes(8).tolist()])
    assert torch.allclose(alibi_slopes(8), 0.5 ** torch.arange(1, 9).double().float())
    bias = relative_bias(5, 8, "alibi")
    assert float(bias[0, 4, 0]) == -0.5 * 4 and math.isinf(float(bias[0, 0, 4]))

    # RoPE: q.k depends only on i - j, and on nothing else
    dd = 64
    qv, kv = torch.randn(dd, dtype=torch.float64), torch.randn(dd, dtype=torch.float64)
    spread = {}
    for dt in (torch.float64, torch.float32):
        cos, sin = (t.double() for t in rope_cos_sin(6000, dd, dtype=dt))
        dots = [float(apply_rope(qv, cos[i], sin[i]) @ apply_rope(kv, cos[i - 5], sin[i - 5])) for i in (5, 50, 500, 5000)]
        spread[dt] = max(dots) - min(dots)
        print(f"RoPE q.k at offset 5 for i = 5, 50, 500, 5000, angles in {dt}: {[round(x, 6) for x in dots]}  spread {spread[dt]:.1e}")
    assert spread[torch.float64] < 1e-9 and spread[torch.float32] < 1e-2
    lam = ntk_base(10000.0, 128, 16384, 4096) / 10000.0
    print(f"base scaling for m/m_l = 4, d = 128: lambda = {lam:.4f}")
    assert abs(lam - 4.0890) < 1e-4


if __name__ == "__main__":
    main()
