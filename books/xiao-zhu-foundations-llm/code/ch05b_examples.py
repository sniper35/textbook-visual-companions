#!/usr/bin/env python3
"""Xiao & Zhu, Sections 5.2-5.3: the implementation examples shown on the companion page, runnable.

    uv run --no-project --with numpy --with torch python books/xiao-zhu-foundations-llm/code/ch05b_examples.py

The page's listings are the regions marked `# [region: name]` below, copied in by tools/listings.py, so what
the page shows is what this file runs. main() is the self-test: every example is run and its result is asserted
against a hand calculation, an exact recomputation, or a number from checks/ch05b_numbers.py.

Shapes follow PyTorch's convention: one token per row, (positions, heads, head_dim). The book writes vectors as
rows too, so a key matrix K in the book is K here without a transpose.
"""
import hashlib
import json
import math
import random
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent


# [region: tiny_model]
class TinyDecoder(torch.nn.Module):
    """A 2-layer decoder that takes new tokens plus a KV cache and returns logits plus the longer cache.

    tokens: (T,) new token ids.  cache: list over layers of (K, V), each (t_past, heads, dh), or None.
    """

    def __init__(self, vocab=64, d=32, heads=4, layers=2, max_len=256, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.h, self.dh = heads, d // heads
        self.emb, self.pos = torch.nn.Embedding(vocab, d), torch.nn.Embedding(max_len, d)
        self.qkv = torch.nn.ModuleList(torch.nn.Linear(d, 3 * d) for _ in range(layers))
        self.out = torch.nn.ModuleList(torch.nn.Linear(d, d) for _ in range(layers))
        self.mlp = torch.nn.ModuleList(torch.nn.Sequential(torch.nn.Linear(d, 4 * d), torch.nn.GELU(), torch.nn.Linear(4 * d, d))
                                       for _ in range(layers))
        self.head = torch.nn.Linear(d, vocab)

    @torch.no_grad()
    def forward(self, tokens, cache=None):
        past = 0 if cache is None else cache[0][0].shape[0]
        T = tokens.shape[0]
        x = self.emb(tokens) + self.pos(torch.arange(past, past + T))           # (T, d)
        allowed = torch.arange(past + T)[None, :] <= torch.arange(past, past + T)[:, None]   # causal over old + new
        new_cache = []
        for i, (qkv, out, mlp) in enumerate(zip(self.qkv, self.out, self.mlp)):
            q, k, v = qkv(x).view(T, 3, self.h, self.dh).unbind(1)              # each (T, heads, dh)
            if cache is not None:                                               # old keys and values first
                k, v = torch.cat([cache[i][0], k]), torch.cat([cache[i][1], v])
            new_cache.append((k, v))
            s = torch.einsum("thd,shd->hts", q, k) / math.sqrt(self.dh)        # (heads, T, past + T)
            a = s.masked_fill(~allowed, float("-inf")).softmax(-1)
            x = x + out(torch.einsum("hts,shd->thd", a, v).reshape(T, -1))
            x = x + mlp(x)
        return self.head(x), new_cache
# [end]


# [region: prefix_cache]
class PrefixCache:
    """KV caches of prompt prefixes, stored per block of `block` tokens and found by hashing (Section 5.2.1).

    The key of block j hashes the key of block j - 1 together with the block's own tokens, so equal keys mean
    equal prefixes. Least recently used blocks are evicted when more than `capacity` blocks are held.
    """

    def __init__(self, block=4, capacity=64):
        self.block, self.capacity = block, capacity
        self.store = OrderedDict()                       # key -> per-layer (K, V) of this block's tokens only

    def keys(self, tokens):
        h, out = b"", []
        for s in range(0, len(tokens) - len(tokens) % self.block, self.block):
            h = hashlib.sha256(h + np.asarray(tokens[s:s + self.block], np.int64).tobytes()).digest()
            out.append(h)
        return out

    def lookup(self, tokens):
        """Longest cached prefix x_<k, as (k, cache_<k). Keeps at least one token to compute logits for."""
        parts = []
        for key in self.keys(tokens[:-1]):
            if key not in self.store:
                break
            self.store.move_to_end(key)                  # recently used
            parts.append(self.store[key])
        if not parts:
            return 0, None
        cache = [(torch.cat([p[i][0] for p in parts]), torch.cat([p[i][1] for p in parts])) for i in range(len(parts[0]))]
        return len(parts) * self.block, cache

    def insert(self, tokens, cache):
        for j, key in enumerate(self.keys(tokens)):
            if key not in self.store:
                s = slice(j * self.block, (j + 1) * self.block)
                self.store[key] = [(K[s], V[s]) for K, V in cache]
            self.store.move_to_end(key)
        while len(self.store) > self.capacity:
            self.store.popitem(last=False)               # evict the least recently used block


def prefill_with_cache(model, pc, tokens):
    k, cache = pc.lookup(tokens)                          # x'_<k found: start from cache_<k
    logits, cache = model(tokens[k:], cache)              # compute only the remaining tokens x'_>=k
    pc.insert(tokens.tolist(), cache)
    return logits[-1], cache, k
# [end]


# [region: chunked]
def chunked_prefill(model, tokens, chunk):
    """Prefill a prompt `chunk` tokens at a time (Section 5.2.2.4). Each chunk is one forward pass that
    attends to the KV cache of the chunks before it, so an engine can put a decoding step of another
    sequence into every iteration instead of stalling it behind one long prefill."""
    cache = None
    for s in range(0, len(tokens), chunk):
        logits, cache = model(tokens[s:s + chunk], cache)
    return logits[-1], cache
# [end]


# [region: paged]
class PagedKV:
    """One layer's KV cache in fixed-size blocks from a shared pool (PagedAttention, Kwon et al. 2023).

    K, V pools: (n_blocks, block, heads, dh). table[seq] lists the physical blocks of a sequence in order,
    which is all that is needed to read its cache back in logical order.
    """

    def __init__(self, n_blocks, block, heads, dh):
        self.block = block
        self.K = torch.zeros(n_blocks, block, heads, dh)
        self.V = torch.zeros(n_blocks, block, heads, dh)
        self.free = list(range(n_blocks))[::-1]           # any free block will do: they need not be adjacent
        self.table, self.length = {}, {}

    def append(self, seq, k, v):                          # k, v: (heads, dh), one new token
        n = self.length.get(seq, 0)
        if n % self.block == 0:                           # last block full (or none yet): take a new one
            self.table.setdefault(seq, []).append(self.free.pop())
        b, off = self.table[seq][n // self.block], n % self.block
        self.K[b, off], self.V[b, off] = k, v
        self.length[seq] = n + 1

    def gather(self, seq):                                # (length, heads, dh) each, in logical order
        idx, n = torch.tensor(self.table[seq]), self.length[seq]
        return self.K[idx].flatten(0, 1)[:n], self.V[idx].flatten(0, 1)[:n]

    def release(self, seq):                               # a finished sequence returns its blocks
        self.free += self.table.pop(seq)
        del self.length[seq]


def paged_attention(q, kv, seq):                          # q: (heads, dh), one query token
    k, v = kv.gather(seq)
    a = torch.einsum("hd,thd->ht", q, k).div(math.sqrt(q.shape[-1])).softmax(-1)
    return torch.einsum("ht,thd->hd", a, v)
# [end]


# [region: scheduler]
@dataclass
class Req:
    rid: int
    arrive: float                                         # seconds
    prompt: int                                           # prompt tokens to prefill
    out: int                                              # output tokens to generate
    filled: int = 0                                       # prompt tokens prefilled so far
    made: int = 0                                         # output tokens generated so far
    times: list = field(default_factory=list)            # when each output token appeared


def serve(reqs, policy="continuous", max_seqs=8, chunk=None, cost=(0.002, 0.001, 1.5e-5, 3e-5)):
    """Run an engine iteration by iteration and record when every token appears.

    policy "request":    a batch is formed only when the engine is idle; prompts are left-padded to the
                         longest, and finished sequences keep their slot until the whole batch ends (Fig. 5.8b).
    policy "continuous": the scheduler re-forms the batch before every iteration (Figs. 5.10b, 5.11).
    chunk:               with "continuous", prefill at most `chunk` prompt tokens per iteration (Fig. 5.13b).
    cost = (f, a, b, c): one iteration takes max(f, a + b * prefill tokens + c * decoding sequences) seconds;
                         f is the floor of reading every weight once (fitted to GPU timings in checks/).
    The iteration that finishes a prompt also produces its first output token, as engines do.
    """
    f, a, b, c = cost
    arrivals = deque(sorted(reqs, key=lambda r: r.arrive))
    queue, batch, t = deque(), [], 0.0
    while arrivals or queue or batch:
        while arrivals and arrivals[0].arrive <= t:
            queue.append(arrivals.popleft())
        if not queue and not batch:                       # idle: jump to the next arrival
            t = arrivals[0].arrive
            continue
        if policy == "continuous" or not batch:           # admit new requests
            while queue and len(batch) < max_seqs:
                batch.append(queue.popleft())
        budget = chunk if (chunk and policy == "continuous") else math.inf
        plan, P, D = [], 0, 0
        if policy == "request" and any(r.filled < r.prompt for r in batch):
            longest = max(r.prompt for r in batch)        # one padded prefill for the whole batch
            plan, P = [(r, r.prompt) for r in batch], longest * len(batch)
        else:
            for r in batch:
                if r.filled < r.prompt:                   # prefill (a chunk of) this prompt
                    n = min(r.prompt - r.filled, budget)
                    if n > 0:
                        budget -= n
                        P += n
                        plan.append((r, n))
                else:                                     # one decoding step (finished ones still count
                    D += 1                                # under "request": they are padding)
                    plan.append((r, 0))
        t += max(f, a + b * P + c * D)
        for r, n in plan:
            r.filled += n
            if r.filled == r.prompt and r.made < r.out:   # prompt done: every pass yields one token
                r.made += 1
                r.times.append(t)
        if policy == "continuous":
            batch = [r for r in batch if r.made < r.out]  # finished sequences leave at once
        elif all(r.made >= r.out for r in batch):
            batch = []                                    # request-level: the batch ends together
    return reqs


def metrics(reqs):
    ttft = [r.times[0] - r.arrive for r in reqs]
    gaps = [y - x for r in reqs for x, y in zip(r.times, r.times[1:])]
    span = max(r.times[-1] for r in reqs) - min(r.arrive for r in reqs)
    return dict(ttft_mean=float(np.mean(ttft)), ttft_p95=float(np.percentile(ttft, 95)),
                itl_mean=float(np.mean(gaps)), itl_p99=float(np.percentile(gaps, 99)), itl_max=float(max(gaps)),
                throughput=sum(r.out for r in reqs) / span)
# [end]


# [region: select]
def majority_vote(answers):
    """Output ensembling by voting: the most frequent final answer (ties: the first seen)."""
    counts = Counter(a for a in answers if a is not None)
    return max(counts, key=counts.get) if counts else None


def best_of_n(answers, scores):
    """Solution-level search with a verifier (5.39): y_hat = argmax over D_c of V(y)."""
    return answers[int(np.argmax(scores))]


def weighted_vote(answers, scores):
    """Votes weighted by the verifier: each solution adds softmax(V) to its answer's total."""
    w = np.exp(np.asarray(scores) - np.max(scores))
    total = Counter()
    for a, wi in zip(answers, w):
        if a is not None:
            total[a] += wi
    return max(total, key=total.get) if total else None
# [end]


# [region: refine]
def refine_loop(x, llm, feedback, rounds=2):
    """Sequential scaling (5.40): y_{k+1} = Refine(x, y_k, Feedback(y_k))."""
    y = llm(x)                                            # initial solution
    history = [y]
    for _ in range(rounds):
        fb = feedback(x, y)                               # critique: text, a score, or a pass/fail
        if fb is None:                                    # the verifier is satisfied: stop early
            break
        y = llm(x, previous=y, feedback=fb)               # refine
        history.append(y)
    return y, history
# [end]


# [region: step_search]
def step_search(x, propose, verify, is_final, width=1, expand=4, max_steps=20):
    """Step-level search with a verifier (Fig. 5.17), as a beam over partial reasoning paths a_<=i.

    propose(x, path, k) -> k candidate next steps (node expansion by the LLM)
    verify(x, path, step) -> score in [0, 1]; 0 prunes the step (step-level verification)
    Returns the best complete path and the number of steps proposed (the compute spent).
    """
    beam, spent = [((), 1.0)], 0
    for _ in range(max_steps):
        cands = []
        for path, score in beam:
            if path and is_final(path[-1]):
                cands.append((path, score))               # complete paths stay in the beam
                continue
            for step in propose(x, path, expand):
                spent += 1
                v = verify(x, path, step)
                if v > 0:
                    cands.append((path + (step,), score * v))
        if not cands:
            return None, spent                            # everything pruned
        beam = sorted(cands, key=lambda c: -c[1])[:width]
        if all(p and is_final(p[-1]) for p, _ in beam):
            break
    return beam[0][0], spent
# [end]


# ---------------------------------------------------------------------------- a toy reasoning task for the search
# A problem is a start value and a list of operations; step i states "s_i = s_{i-1} op n_i = value". The stub
# "LLM" gets each step right with probability 1 - p and is off by 1 to 3 otherwise. The verifier recomputes the
# step exactly (the book's "symbolic engine" verifier).
def toy_problem(rng, k):
    return (rng.randint(2, 30), [(rng.choice("+-"), rng.randint(2, 15)) for _ in range(k)])


def toy_propose(rng, p):
    def propose(x, path, n):
        start, ops = x
        i, prev = len(path), (path[-1][2] if path else start)
        if i == len(ops):
            return [("answer", None, prev)] * n
        op, m = ops[i]
        true = prev + m if op == "+" else prev - m
        return [(op, m, true if rng.random() >= p else true + rng.choice([-3, -2, -1, 1, 2, 3])) for _ in range(n)]
    return propose


def toy_verify(x, path, step):
    start, ops = x
    prev = path[-1][2] if path else start
    if step[0] == "answer":
        return 1.0
    op, m, val = step
    return 1.0 if val == (prev + m if op == "+" else prev - m) else 0.0


def toy_correct(x, path):
    start, ops = x
    v = start
    for op, m in ops:
        v = v + m if op == "+" else v - m
    return path is not None and path[-1][0] == "answer" and path[-1][2] == v


def toy_rates(p=0.3, k=6, n=4, trials=4000, seed=0):
    """Success rate of one sample, best-of-n with a whole-solution check, and step-level search (expand n)."""
    rng = random.Random(seed)
    one = one_clean = bon = step = 0
    for _ in range(trials):
        x = toy_problem(rng, k)
        prop = toy_propose(rng, p)
        sols = []
        for _ in range(n):                                # n complete solutions, sampled independently
            path = ()
            for _ in range(k + 1):
                path += (prop(x, path, 1)[0],)
            sols.append(path)
        clean = [all(toy_verify(x, s[:i], s[i]) for i in range(len(s))) for s in sols]
        one += toy_correct(x, sols[0])                    # right final answer (errors can cancel)
        one_clean += clean[0]                             # every step right
        ok = [s for s, c in zip(sols, clean) if c]
        bon += bool(ok) and toy_correct(x, ok[0])
        path, _ = step_search(x, prop, toy_verify, lambda a: a[0] == "answer", width=1, expand=n)
        step += toy_correct(x, path)
    return one / trials, one_clean / trials, bon / trials, step / trials


# ---------------------------------------------------------------------------- self-test
def main():
    log = []

    def say(s):
        print(s)
        log.append(s)

    say("# ch05b examples self-test")
    model = TinyDecoder()
    g = torch.Generator().manual_seed(1)
    system = torch.randint(0, 64, (12,), generator=g)                    # a shared 12-token system prompt
    q1, q2 = torch.randint(0, 64, (6,), generator=g), torch.randint(0, 64, (5,), generator=g)

    # prefix cache: the second request reuses the 12 shared tokens (3 blocks of 4)
    pc = PrefixCache(block=4)
    r1 = torch.cat([system, q1])
    l1, _, k1 = prefill_with_cache(model, pc, r1)
    r2 = torch.cat([system, q2])
    l2, _, k2 = prefill_with_cache(model, pc, r2)
    full2, _ = model(r2)
    d = float((l2 - full2[-1]).abs().max())
    say(f"prefix cache: request 1 reused {k1} tokens, request 2 reused {k2} of {len(r2)} and computed {len(r2) - k2}; "
        f"logits vs full recompute max |diff| = {d:.1e}")
    assert k1 == 0 and k2 == 12 and d < 1e-5
    l3, _, k3 = prefill_with_cache(model, pc, r2)                         # the same request again
    assert k3 == 16 and float((l3 - full2[-1]).abs().max()) < 1e-5     # all full blocks but the last token's
    say(f"prefix cache: repeating request 2 reuses {k3} tokens (4 full blocks; the last token is always recomputed)")

    # chunked prefill equals prefill in one go
    long = torch.randint(0, 64, (40,), generator=g)
    one, c_one = model(long)
    for ch in (1, 7, 16):
        last, c = chunked_prefill(model, long, ch)
        dd = max(float((last - one[-1]).abs().max()), max(float((a[0] - b[0]).abs().max()) for a, b in zip(c, c_one)))
        assert dd < 1e-5
    say(f"chunked prefill: chunks of 1, 7 and 16 tokens give the same last logits and KV cache as one pass (max |diff| < 1e-5)")

    # paged KV: two interleaved sequences, attention read through the block table equals contiguous attention
    torch.manual_seed(2)
    kv = PagedKV(n_blocks=8, block=4, heads=2, dh=8)
    seqs = {0: torch.randn(7, 2, 8), 1: torch.randn(9, 2, 8)}             # keys = values here, for brevity
    for t in range(9):
        for s, X in seqs.items():
            if t < len(X):
                kv.append(s, X[t], X[t])
    q = torch.randn(2, 8)
    worst = 0.0
    for s, X in seqs.items():
        ref = torch.einsum("ht,thd->hd", torch.einsum("hd,thd->ht", q, X).div(math.sqrt(8)).softmax(-1), X)
        worst = max(worst, float((paged_attention(q, kv, s) - ref).abs().max()))
    say(f"paged KV: block tables {kv.table}, free {sorted(kv.free)}; attention through the table vs contiguous: {worst:.1e}")
    assert worst < 1e-6 and kv.table == {0: [0, 2], 1: [1, 3, 4]}
    kv.release(0)
    assert sorted(kv.free) == [0, 2, 5, 6, 7]

    # scheduler: the book's Fig. 5.11 story, one time unit per iteration (cost = (1, 0, 0))
    fig = [Req(1, 0, 3, 6), Req(2, 0, 2, 5), Req(3, 3, 2, 4), Req(4, 5, 3, 4), Req(5, 5, 3, 3)]
    serve(fig, "continuous", max_seqs=3, cost=(1.0, 1.0, 0.0, 0.0))
    starts = {r.rid: r.times[0] for r in fig}
    say(f"scheduler, Fig. 5.11 story (capacity 3): first token of x1..x5 after iteration {[int(starts[i]) for i in range(1, 6)]}, "
        f"x2 finishes after iteration {int(fig[1].times[-1])}")
    assert [int(starts[i]) for i in range(1, 6)] == [1, 1, 4, 6, 7] and fig[1].times[-1] == 5

    # scheduler on the workload of checks/ch05b_numbers.py; must reproduce its numbers exactly
    num = json.loads((HERE / "data" / "ch05b-numbers.json").read_text())
    W = num["sched"]["example"]
    for pol in ("request", "continuous", "chunked"):
        reqs = [Req(i, a_, p_, o_) for i, (a_, p_, o_) in enumerate(W["workload"])]
        serve(reqs, "continuous" if pol == "chunked" else pol, max_seqs=W["max_seqs"], chunk=W["chunk"] if pol == "chunked" else None,
              cost=tuple(num["cost"]["abc"]))
        m = metrics(reqs)
        ref = W["metrics"][pol]
        say(f"scheduler, {pol:10s}: TTFT mean {m['ttft_mean']:.3f} s, ITL p99 {1000 * m['itl_p99']:.1f} ms, "
            f"throughput {m['throughput']:.0f} tok/s   (checks: {ref['ttft_mean']:.3f}, {1000 * ref['itl_p99']:.1f}, {ref['throughput']:.0f})")
        assert all(abs(m[k] - ref[k]) <= 1e-9 * max(1, abs(ref[k])) for k in ref), (pol, m, ref)

    # selection rules on the measured GSM8K candidates: must give the accuracies of checks/ch05b_numbers.py at n = 16
    sc = json.loads((HERE / "data" / "ch05b-scaling.json").read_text())
    probs = sc["problems"]
    acc = {"vote": 0, "rm": 0, "wvote": 0, "logp": 0}
    for p in probs:
        ans, gold = p["answers"], p["gold"]
        ok = lambda a: a is not None and abs(a - gold) < 1e-6      # noqa: E731
        acc["vote"] += ok(majority_vote(ans))
        acc["rm"] += ok(best_of_n(ans, p["rm"]))
        acc["wvote"] += ok(weighted_vote(ans, p["rm"]))
        acc["logp"] += ok(best_of_n(ans, p["logp"]))
    acc = {k: v / len(probs) for k, v in acc.items()}
    ref = num["scaling"]["at16"]
    say(f"selection over 16 GSM8K candidates: vote {acc['vote']:.3f}, reward-model best-of-16 {acc['rm']:.3f}, "
        f"weighted vote {acc['wvote']:.3f}, likelihood best-of-16 {acc['logp']:.3f}")
    for k_ in ("rm", "logp", "wvote"):
        assert abs(acc[k_] - ref[k_]) < 1e-9, (k_, acc[k_], ref[k_])
    assert abs(acc["vote"] - ref["vote_first"]) < 1e-9

    # sequential refinement with a stub LLM and a checker that stops when the answer is right
    target = 42
    stub = lambda x, previous=None, feedback=None: 40 if previous is None else previous + 1   # noqa: E731
    y, hist = refine_loop("x", stub, lambda x, y: None if y == target else "too small", rounds=5)
    assert y == 42 and hist == [40, 41, 42]
    say(f"refine loop with a stub: {hist}, stops once the feedback is empty")

    # step-level search on the toy task: predicted by hand, then measured
    p, k, n = 0.3, 6, 4
    pred = ((1 - p) ** k, 1 - (1 - (1 - p) ** k) ** n, (1 - p ** n) ** k)
    final, clean, bon, step = toy_rates(p, k, n)
    say(f"toy search, p = {p}, {k} steps, {n} proposals per step, 4000 problems: one sample with every step right {clean:.3f} "
        f"(predicted {pred[0]:.3f}); best-of-{n} with a whole-solution check {bon:.3f} ({pred[1]:.3f}); step-level search {step:.3f} ({pred[2]:.3f})")
    say(f"toy search: one sample reaches the right final answer {final:.3f} of the time, {final - clean:.3f} more than "
        f"'every step right', because some wrong steps cancel")
    assert all(abs(a_ - b_) < 0.03 for a_, b_ in zip((clean, bon, step), pred)) and final > clean
    say("all examples passed")
    out = HERE / "data" / "ch05b-examples-2026-11-29.txt"
    out.write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
