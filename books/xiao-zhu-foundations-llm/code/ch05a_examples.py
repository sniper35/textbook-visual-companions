#!/usr/bin/env python3
"""Section 5.1 (prefilling and decoding) implementation examples: the code shown on the companion page, runnable.

    uv run --no-project --with numpy --with torch python books/xiao-zhu-foundations-llm/code/ch05a_examples.py

The page's listings are the regions marked `# [region: name]` below, copied in by tools/listings.py.
Shapes follow the book: one token per row, so a sequence of t tokens is a (t, d) matrix and a linear map is
h @ W (nn.Linear stores W transposed, which changes nothing here). One sequence at a time, no batch axis:
serving engines add a batch axis and the paged cache of Section 5.2, and the logic stays the same.
The model is tiny (vocabulary 50, d = 32, 2 layers) and randomly initialised: every check below is about the
algorithms, which do not care whether the weights are trained. main() runs every example and asserts its result.
"""
import math
import time

import torch
import torch.nn as nn


# [region: attention]
class CachedSelfAttention(nn.Module):
    """Single-head causal self-attention that keeps its keys and values: (5.7)-(5.9), (5.13)."""

    def __init__(self, d):
        super().__init__()
        self.Wq, self.Wk, self.Wv, self.Wo = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.d = d

    def forward(self, h, cache):
        # h: (t, d), the t newest positions: t = m + 1 when prefilling, t = 1 when decoding.
        # cache: {"K": (i' - t, d) or None, "V": same}, this layer's share of the KV cache.
        q, k, v = self.Wq(h), self.Wk(h), self.Wv(h)                       # (t, d) each
        K = k if cache["K"] is None else torch.cat([cache["K"], k])  # K = Append(K, k_i')   (5.8)
        V = v if cache["V"] is None else torch.cat([cache["V"], v])  # V = Append(V, v_i')   (5.9)
        cache["K"], cache["V"] = K, V
        scores = q @ K.T / math.sqrt(self.d)  # (t, i'): 2i' products per query
        past = K.shape[0] - h.shape[0]  # positions already in the cache
        visible = torch.ones_like(scores, dtype=torch.bool).tril(past)  # row r sees keys <= past + r
        scores = scores.masked_fill(~visible, float("-inf"))              # the Mask of (5.13)
        return self.Wo(scores.softmax(-1) @ V)                             # (t, d)
# [end]


# [region: model]
class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = CachedSelfAttention(d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, h, cache):
        h = h + self.att(self.ln1(h), cache)  # pre-norm residual blocks
        return h + self.ffn(self.ln2(h))


class TinyLM(nn.Module):
    """Dec(.) of (5.6) and the output layer W^o of (5.5). forward() takes only the new tokens."""

    def __init__(self, vocab=50, d=32, layers=2, max_len=256):
        super().__init__()
        self.emb, self.pos = nn.Embedding(vocab, d), nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList(Block(d) for _ in range(layers))
        self.ln, self.Wo = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)

    def new_cache(self):
        return [{"K": None, "V": None} for _ in self.blocks]  # cache = {cache^1 .. cache^L}  (5.11)

    def forward(self, ids, cache):
        # ids: (t,) ids of the new positions -> logits (t, |V|); the cache grows by t rows per layer.
        start = 0 if cache[0]["K"] is None else cache[0]["K"].shape[0]
        h = self.emb(ids) + self.pos(torch.arange(start, start + len(ids)))
        for block, layer_cache in zip(self.blocks, cache):
            h = block(h, layer_cache)
        return self.Wo(self.ln(h))  # H W^o; softmax is the caller's
# [end]


# [region: generate]
@torch.no_grad()
def generate(model, x, select, max_new=50, eos=None, time_budget=None):
    """Prefill the prompt (5.10), then decode one token per step (5.12) until a stopping rule fires."""
    cache = model.new_cache()
    logits = model(x, cache)[-1]  # prefilling: all m + 1 prompt tokens in one call;
    y, start = [], time.perf_counter()             # the last row already predicts y_1
    while True:
        token = select(logits, y)  # greedy, beam step, top-k, top-p, temperature ...
        y.append(token)
        if token == eos or len(y) == max_new:  # stopping criteria (5.1.3.6): end symbol, length,
            break
        if time_budget and time.perf_counter() - start > time_budget:      # ... or a time limit
            break
        logits = model(torch.tensor([token]), cache)[-1]  # decoding: one row per layer
    return y
# [end]


# [region: score]
@torch.no_grad()
def log_prob(model, x, y):
    """log Pr(y | x) by (5.4) in one pass over [x, y]. Row j predicts token j + 1."""
    xy = torch.cat([x, y])
    logp = model(xy, model.new_cache()).log_softmax(-1)                    # (m + 1 + n, |V|)
    rows = torch.arange(len(x) - 1, len(xy) - 1)  # positions m .. m + n - 1
    return logp[rows, y].sum()
# [end]


# [region: samplers]
def truncated_probs(logits, temperature=1.0, top_k=0, top_p=1.0):
    """What one sampling step draws from: rescale (5.32), keep a pool (5.26)/(5.31), renormalise (5.28)."""
    u = logits / temperature  # temperature first, as engines do
    order = u.argsort(descending=True)
    p_sorted = u[order].softmax(-1)
    n = len(u) if top_k == 0 else min(top_k, len(u))                       # top-k pool size
    n = min(n, int((p_sorted.cumsum(0) < top_p).sum()) + 1)  # smallest pool with mass >= p
    keep = torch.zeros_like(u, dtype=torch.bool)
    keep[order[:n]] = True
    return u.masked_fill(~keep, float("-inf")).softmax(-1)                 # zero outside the pool


def select_token(logits, history=(), temperature=1.0, top_k=0, top_p=1.0,
                 repetition_penalty=1.0, generator=None):
    """One decoding step. temperature == 0 is greedy search (5.19); anything else samples (5.29)."""
    u = logits.clone()
    if repetition_penalty != 1.0 and len(history):  # Keskar et al. (2019): make every
        seen = torch.tensor(sorted(set(history)))  # token already generated less likely
        r = repetition_penalty
        u[seen] = torch.where(u[seen] > 0, u[seen] / r, u[seen] * r)
    if temperature == 0:
        return int(u.argmax())
    p = truncated_probs(u, temperature, top_k, top_p)
    return int(torch.multinomial(p, 1, generator=generator))
# [end]


# [region: beam]
def beam_search(next_logp, K, n_max, eos, length_alpha=0.0):
    """Keep the K best prefixes by accumulated log Pr(y | x), (5.18) and (5.22)-(5.25).

    next_logp(prefix) -> {token: log Pr(token | x, prefix)}; in an LLM, one decoding step per beam.
    """
    beams, done = [((), 0.0)], []  # (prefix, log Pr(prefix | x))
    for _ in range(n_max):
        expanded = [(prefix + (tok,), score + lp)                          # Y_{i-1} x V   (5.15)
                    for prefix, score in beams for tok, lp in next_logp(prefix).items()]
        expanded.sort(key=lambda c: c[1], reverse=True)
        beams = []
        for prefix, score in expanded[:K]:  # Prune: K best of K x |V|   (5.17)
            (done if prefix[-1] == eos else beams).append((prefix, score))
        if not beams:  # every survivor has ended
            break
    final = done + beams
    return sorted(final, key=lambda c: c[1] / len(c[0]) ** length_alpha, reverse=True)
# [end]


# [region: speculative]
@torch.no_grad()
def speculative_step(p_next, q_next, prefix, tau, generator=None):
    """One step of speculative sampling (Leviathan et al., 2023). Returns 1 to tau + 1 new tokens.

    q_next(seq) -> (|V|,)           the draft model's next-token probabilities (called tau times)
    p_next(seq) -> (len(seq), |V|)  the target model's next-token probabilities, every position
    """
    seq, qs = list(prefix), []
    for _ in range(tau):  # draft tau tokens (5.34), sampled
        q = q_next(seq)
        seq.append(int(torch.multinomial(q, 1, generator=generator)))
        qs.append(q)
    P = p_next(seq)[len(prefix) - 1:]  # (tau + 1, |V|), all in parallel
    for t in range(tau):
        y = seq[len(prefix) + t]
        if torch.rand(1, generator=generator) >= P[t, y] / qs[t][y]:  # reject w.p. 1 - p/q (5.35)
            residual = (P[t] - qs[t]).clamp_min(0)  # resample from norm(max(0, p - q))
            fix = int(torch.multinomial(residual / residual.sum(), 1, generator=generator))
            return seq[len(prefix):len(prefix) + t] + [fix]
    bonus = int(torch.multinomial(P[tau], 1, generator=generator))     # all accepted: one more from p
    return seq[len(prefix):] + [bonus]
# [end]


def main():
    torch.manual_seed(0)
    print("# Section 5.1 examples: tiny random LM (vocabulary 50, d = 32, 2 layers), float64")
    model = TinyLM().double().eval()
    x = torch.randint(0, 50, (7,))                                         # x_0 .. x_6, so m = 6
    y = torch.randint(0, 50, (5,))

    # 1. KV cache: token-by-token logits equal one full pass; prefilling in two chunks equals one chunk.
    with torch.no_grad():
        full = model(torch.cat([x, y]), model.new_cache())
        cache = model.new_cache()
        steps = torch.cat([model(x, cache)] + [model(t[None], cache) for t in y])
        chunked_cache = model.new_cache()
        chunks = torch.cat([model(x[:3], chunked_cache), model(x[3:], chunked_cache)])
    d1, d2 = float((full - steps).abs().max()), float((full[:7] - chunks).abs().max())
    print(f"cached decoding vs one full pass: max |logit difference| = {d1:.1e}; prefill in two chunks vs one: {d2:.1e}")
    print(f"cache after [x, y]: {len(cache)} layers x K, V of shape {tuple(cache[0]['K'].shape)}")
    assert d1 < 1e-12 and d2 < 1e-12

    # 2. log Pr(y|x) by (5.4) equals (5.2), the difference of two sequence scores.
    lp54 = float(log_prob(model, x, y))
    lp52 = float(log_prob(model, x[:1], torch.cat([x[1:], y])) - log_prob(model, x[:1], x[1:]))
    print(f"log Pr(y|x): (5.4) {lp54:.10f}   (5.2) {lp52:.10f}   difference {abs(lp54 - lp52):.1e}")
    assert abs(lp54 - lp52) < 1e-10

    # 3. generate(): greedy is deterministic and matches a recompute-everything loop.
    greedy = generate(model, x, lambda logits, hist: select_token(logits, hist, temperature=0), max_new=12)
    seq = x.tolist()
    for _ in range(12):
        seq.append(int(model(torch.tensor(seq), model.new_cache())[-1].argmax()))
    print(f"greedy, 12 tokens with the cache:  {greedy}")
    print(f"greedy, 12 tokens recomputing all: {seq[7:]}")
    assert greedy == seq[7:]
    stop = generate(model, x, lambda logits, hist: select_token(logits, hist, temperature=0), max_new=50, eos=greedy[3])
    assert stop == greedy[:4]
    print(f"with eos = {greedy[3]} the loop stops after {len(stop)} tokens")

    # 4. Samplers on Fig. 5.5's numbers (logits = log Pr, so temperature 1 gives the distribution back).
    p55 = torch.tensor([0.34, 0.32, 0.21, 0.12, 0.01], dtype=torch.float64)
    k3 = truncated_probs(p55.log(), top_k=3)
    p06 = truncated_probs(p55.log(), top_p=0.6)
    print(f"Fig. 5.5(c), top-k with k = 3: {[round(float(v), 4) for v in k3]}")
    print(f"Fig. 5.5(d), top-p with p = 0.6: {[round(float(v), 4) for v in p06]}")
    assert torch.allclose(k3[:3], torch.tensor([0.34, 0.32, 0.21], dtype=torch.float64) / 0.87) and k3[3:].sum() == 0
    assert torch.allclose(p06[:2], torch.tensor([0.34, 0.32], dtype=torch.float64) / 0.66) and p06[2:].sum() == 0
    cold, hot = truncated_probs(p55.log(), temperature=0.1), truncated_probs(p55.log(), temperature=2.0)
    print(f"temperature 0.1: {[round(float(v), 3) for v in cold]}   temperature 2.0: {[round(float(v), 3) for v in hot]}")
    assert abs(float(cold[0]) - 0.644) < 1e-3 and abs(float(hot[0]) - 0.284) < 1e-3   # checks/ch05a_exact.py, temp block
    g = torch.Generator().manual_seed(1)
    draws = torch.tensor([select_token(p55.log(), top_k=3, generator=g) for _ in range(20000)])
    freq = torch.bincount(draws, minlength=5).double() / len(draws)
    print(f"20,000 top-k draws: frequencies {[round(float(v), 3) for v in freq]}")
    assert (freq - k3).abs().max() < 0.015
    pen = select_token(torch.tensor([2.0, 1.9, 0.0]), history=[0], temperature=0, repetition_penalty=1.3)
    print(f"repetition penalty 1.3 on logits [2.0, 1.9, 0.0] after token 0: greedy picks token {pen} (2.0 / 1.3 = 1.54 < 1.9)")
    assert pen == 1

    # 5. Beam search on the toy of checks/ch05a_exact.py: Fig. 5.5 plus one more step.
    step1 = {"cute": 0.34, "on": 0.32, "sick": 0.21, "are": 0.12, ".": 0.01}
    step2 = {"cute": {".": 0.40, "and": 0.25, "but": 0.15, "today": 0.12, "<EOS>": 0.08},
             "on": {"the": 0.90, "a": 0.06, "it": 0.02, "my": 0.01, "<EOS>": 0.01},
             "sick": {".": 0.50, "today": 0.30, "again": 0.10, "and": 0.05, "<EOS>": 0.05},
             "are": {"you": 0.60, "they": 0.30, "we": 0.06, "it": 0.03, "<EOS>": 0.01},
             ".": {"<EOS>": 0.70, "The": 0.20, "It": 0.06, "A": 0.03, "He": 0.01}}

    def next_logp(prefix):
        table = step1 if not prefix else step2[prefix[0]] if len(prefix) == 1 else {"<EOS>": 1.0}
        return {t: math.log(v) for t, v in table.items()}
    for K in (1, 2, 3):
        best, score = beam_search(next_logp, K, n_max=3, eos="<EOS>")[0]
        print(f"beam K = {K}: {' '.join(best)!r}  Pr = {math.exp(score):.4f}")
        assert best[:2] == (("cute", ".") if K == 1 else ("on", "the"))

    # 6. Speculative sampling reproduces the target's distribution over whole sequences.
    V, n_out = 4, 3
    gt = torch.Generator().manual_seed(3)
    Pt = torch.distributions.Dirichlet(torch.full((V,), 0.7)).sample((V,)).double()   # target: Markov table
    Qt = torch.distributions.Dirichlet(torch.full((V,), 0.7)).sample((V,)).double()   # draft: another one
    p_next = lambda seq: Pt[torch.tensor(seq)]
    q_next = lambda seq: Qt[seq[-1]]

    def exact(T):
        return {(a, b, c): float(T[0, a] * T[a, b] * T[b, c]) for a in range(V) for b in range(V) for c in range(V)}
    target, draft = exact(Pt), exact(Qt)
    counts, calls, runs = {}, 0, 20000
    for _ in range(runs):
        out = []
        while len(out) < n_out:
            out += speculative_step(p_next, q_next, [0] + out, tau=2, generator=gt)
            calls += 1
        key = tuple(out[:n_out])
        counts[key] = counts.get(key, 0) + 1
    tv = 0.5 * sum(abs(counts.get(k, 0) / runs - v) for k, v in target.items())
    tv_draft = 0.5 * sum(abs(draft[k] - v) for k, v in target.items())
    noise = 0.5 * sum(math.sqrt(v * (1 - v) / runs) for v in target.values()) * math.sqrt(2 / math.pi)
    print(f"speculative sampling, tau = 2, {runs:,} runs of {n_out} tokens over {V} symbols: total variation from the target "
          f"{tv:.4f} (sampling noise alone ~{noise:.4f}; the draft model itself is {tv_draft:.3f} away); "
          f"{runs * n_out / calls:.2f} tokens per target call")
    assert tv < 3 * noise and tv_draft > 10 * noise
    print("all checks passed")


if __name__ == "__main__":
    main()
