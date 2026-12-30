#!/usr/bin/env python3
"""Chapter 9 (Rejection sampling) implementation examples: the code shown on the companion page, runnable.

    python3 books/lambert-rlhf/code/ch09_examples.py          # numpy examples + self-test
    uv run --no-project --with numpy --with torch --with "transformers>=4.50" \
        python books/lambert-rlhf/code/ch09_examples.py       # also the PyTorch / transformers pipeline

The page's listings are the regions marked `# [region: name]`, copied in by tools/listings.py, so what the
page shows is what this file runs. Notation follows the book: M prompts x_i, N completions y_ij per prompt,
a reward matrix R of shape (M, N), K pairs kept by top-K-overall selection. Indices are zero-based in code.
"""
import math

import numpy as np


# [region: selection]
def top_per_prompt(R):
    """Eq. (128): for each prompt (row of R), the column of its highest reward. R: (M, N) -> (M,)"""
    return R.argmax(axis=1)                        # ties go to the lowest j, as in the book's example


def top_k_overall(R, K):
    """Eqs. (130)-(131): the K highest rewards anywhere in R, best first, as flat and (i, j) indices."""
    M, N = R.shape
    R_flat = R.reshape(M * N)                      # (M*N,) row after row: eq. (130)
    k = np.argsort(-R_flat, kind="stable")[:K]     # (K,) flat indices, highest reward first, ties by position
    i, j = k // N, k % N                           # (K,), (K,) prompt and completion: the book's map, minus the +1
    return k, i, j


# Gathering the chosen completions, eq. (129), is one fancy index on the (M, N) array of completions Y:
#   Y_chosen = Y[np.arange(M), top_per_prompt(R)]            # (M,)
#   _, i, j = top_k_overall(R, K);  pairs = list(zip(X[i], Y[i, j]))   # K (prompt, completion) pairs
# [end]


def book_example():
    """The worked example of eqs. (132)-(138), p. 128-129."""
    R = np.array([[0.7, 0.3, 0.5, 0.2],
                  [0.4, 0.8, 0.6, 0.5],
                  [0.9, 0.3, 0.4, 0.7],
                  [0.2, 0.5, 0.8, 0.6],
                  [0.5, 0.4, 0.3, 0.6]])
    S = top_per_prompt(R)
    k, i, j = top_k_overall(R, 5)
    return R, S, k, i, j


# [region: argsort_inverse]
# The book's listing (p. 129), with a seeded generator so the printed numbers are fixed.
rng = np.random.default_rng(9)
x = rng.integers(10, size=10)                      # (10,) e.g. rewards
sorted_indices = np.argsort(x)                     # (10,) position in x of the 1st, 2nd, ... smallest value
x_sorted = x[sorted_indices]                       # (10,) ascending

# first way to recover the original array: scatter each rank back to where it came from
i_rev = np.zeros(10, dtype=int)
i_rev[sorted_indices] = np.arange(10)              # i_rev[p] = rank of x[p]
assert np.allclose(x, x_sorted[i_rev])

# second way: the inverse of a permutation is its argsort
assert np.allclose(x, x_sorted[np.argsort(sorted_indices)])
# [end]


# [region: gaussian_selection]
def expected_max_normal(N, grid=20001):
    """e_N = E[max of N independent standard normals], by integrating N z phi(z) Phi(z)^(N-1)."""
    z = np.linspace(-9, 9, grid)
    phi = np.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    Phi = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
    return float(np.trapezoid(N * z * phi * Phi ** (N - 1), z))


def selected_quality(N, rho):
    """Rewards r = rho*q + sqrt(1-rho^2)*noise, with q the true quality (both standard normal).
    Keeping the completion with the highest r out of N gives E[q_kept] = rho * e_N, and E[r_kept] = e_N."""
    return rho * expected_max_normal(N)
# [end]


# [region: toy_rs]
def rs_rounds(rho=0.6, N=8, rounds=6, M=2000, V=32, select="top", lr=1.0, seed=0):
    """Rejection sampling on a toy policy: each of M prompts has V possible answers with true quality q (M, V).
    The policy is a table of logits (M, V). Each round: sample N answers per prompt, score them with a noisy
    reward model r = rho*q + sqrt(1-rho^2)*noise, keep one per prompt ('top' by r, or 'random'),
    and take one SFT step: cross-entropy on the kept answer. Returns E[q] under the policy after each round."""
    g = np.random.default_rng(seed)
    q = g.normal(size=(M, V))                                   # (M, V) true quality, unseen by the method
    logits = np.zeros((M, V))                                   # (M, V) the policy starts uniform
    rows = np.arange(M)

    def probs():
        p = np.exp(logits - logits.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)                      # (M, V)

    history = [float((probs() * q).sum(1).mean())]
    for _ in range(rounds):
        p = probs()
        cdf = p.cumsum(1)
        Y = (g.random((M, N, 1)) > cdf[:, None, :]).sum(-1)     # (M, N) sampled answers: stage 1
        Y = np.minimum(Y, V - 1)
        R = rho * q[rows[:, None], Y] + math.sqrt(1 - rho ** 2) * g.normal(size=(M, N))   # (M, N): stage 2
        S = R.argmax(1) if select == "top" else g.integers(N, size=M)                       # (M,): stage 3
        y_kept = Y[rows, S]                                     # (M,) eq. (129)
        grad = p.copy()
        grad[rows, y_kept] -= 1.0                               # d(cross-entropy)/d(logits) = p - onehot
        logits -= lr * grad                                     # one SFT step on the kept pairs: stage 4
        history.append(float((probs() * q).sum(1).mean()))
    return history
# [end]


# [region: bon_kl]
def bon_distribution(p):
    """Exact distribution of best-of-N over a discrete policy p whose outcomes are sorted by reward
    (index 0 = lowest reward, no ties): P(BoN = y) = F(y)^N - F(y-1)^N, with F the CDF of p."""
    F = np.cumsum(p)

    def at(N):
        return F ** N - np.concatenate([[0.0], F[:-1]]) ** N
    return at


def kl(a, b):
    m = a > 0
    return float((a[m] * np.log(a[m] / b[m])).sum())


def bon_kl_formula(N):
    """The closed form quoted for BoN: KL(pi_BoN || pi) = log N - (N - 1) / N (exact when rewards are continuous)."""
    return math.log(N) - (N - 1) / N
# [end]


# ------------------------------------------------------------------ PyTorch + transformers pipeline
def torch_examples():
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, LlamaConfig

    # [region: generate]
    @torch.no_grad()
    def generate_completions(policy, prompts, N, pad_id, eos_id, max_new_tokens=32, temperature=0.8, top_p=0.95):
        """Stage 1, eqs. (124)-(125): N samples for each of the M prompts. prompts: M lists of token ids
        (in practice tokenizer.apply_chat_template(...)). Returns Y: M lists of N lists of token ids."""
        P = max(len(p) for p in prompts)
        ids = torch.tensor([[pad_id] * (P - len(p)) + p for p in prompts])       # (M, P) left-padded
        mask = (torch.arange(P) >= P - torch.tensor([len(p) for p in prompts])[:, None]).long()
        out = policy.generate(input_ids=ids, attention_mask=mask, do_sample=True, temperature=temperature,
                              top_p=top_p, max_new_tokens=max_new_tokens, num_return_sequences=N,
                              pad_token_id=pad_id, eos_token_id=eos_id)          # (M*N, P + L), grouped by prompt
        Y = []
        for row in out[:, P:].tolist():                                          # completion tokens only
            Y.append(row[: row.index(eos_id) + 1] if eos_id in row else row)     # cut at the first end token
        return [Y[i * N:(i + 1) * N] for i in range(len(prompts))]              # (M, N) nested lists
    # [end]

    # [region: score]
    @torch.no_grad()
    def score_completions(rm, prompts, Y, pad_id, batch_size=8, sort_by_length=True):
        """Stage 2, eqs. (126)-(127): r_ij = R(y_ij | x_i) for every pair, as an (M, N) tensor.
        Sorting by length first (Section 9.2) puts sequences of similar length in one batch."""
        flat = [(i, j, prompts[i] + y) for i, row in enumerate(Y) for j, y in enumerate(row)]   # M*N sequences
        if sort_by_length:
            flat.sort(key=lambda t: len(t[2]))
        R = torch.zeros(len(Y), len(Y[0]))                                       # (M, N)
        padded = 0
        for s in range(0, len(flat), batch_size):
            batch = flat[s:s + batch_size]
            L = max(len(t[2]) for t in batch)
            ids = torch.tensor([[pad_id] * (L - len(t[2])) + t[2] for t in batch])    # (b, L) left-padded
            n = torch.tensor([len(t[2]) for t in batch])
            mask = (torch.arange(L) >= L - n[:, None]).long()                    # (b, L) 1 on real tokens
            padded += int((mask == 0).sum())
            scores = rm(input_ids=ids, attention_mask=mask).logits[:, 0]         # (b,) one scalar per sequence
            for (i, j, _), r in zip(batch, scores.tolist()):
                R[i, j] = r
        return R, padded
    # [end]

    # [region: sft_step]
    def sft_loss(policy, pairs, pad_id):
        """Stage 3: ordinary instruction tuning on the kept (prompt, completion) pairs.
        Prompt tokens and padding get label -100, so only completion tokens are in the loss."""
        L = max(len(x) + len(y) for x, y in pairs)
        ids = torch.full((len(pairs), L), pad_id)                                # (K, L) right-padded
        labels = torch.full((len(pairs), L), -100)                               # (K, L)
        for b, (x, y) in enumerate(pairs):
            ids[b, : len(x) + len(y)] = torch.tensor(x + y)
            labels[b, len(x): len(x) + len(y)] = torch.tensor(y)                 # completion tokens only
        mask = (labels != -100) | (torch.arange(L) < torch.tensor([len(x) for x, _ in pairs])[:, None])
        return policy(input_ids=ids, attention_mask=mask.long(), labels=labels).loss
    # [end]

    # [region: best_of_n]
    def best_of_n(policy, rm, prompt, N, pad_id, eos_id):
        """Section 9.3: N samples for one prompt, return the highest-scoring one. No weights change."""
        Y = generate_completions(policy, [prompt], N, pad_id, eos_id)            # 1 x N completions
        R, _ = score_completions(rm, [prompt], Y, pad_id)                        # (1, N) rewards
        j = int(R[0].argmax())                                                   # eq. (140); top-K with K = 1
        return Y[0][j], R[0]
    # [end]

    torch.manual_seed(0)
    V, pad_id, eos_id = 64, 0, 1
    cfg = dict(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
               num_key_value_heads=2, max_position_embeddings=128, pad_token_id=pad_id, eos_token_id=eos_id,
               bos_token_id=2)
    policy = AutoModelForCausalLM.from_config(LlamaConfig(**cfg)).eval()
    rm = AutoModelForSequenceClassification.from_config(LlamaConfig(num_labels=1, **cfg)).eval()
    g = torch.Generator().manual_seed(1)
    prompts = [torch.randint(3, V, (int(n),), generator=g).tolist() for n in (5, 9, 3, 7)]   # M = 4 prompts
    N = 6

    Y = generate_completions(policy, prompts, N, pad_id, eos_id)
    assert len(Y) == 4 and all(len(row) == N for row in Y)
    lens = [len(y) for row in Y for y in row]
    R, pad_sorted = score_completions(rm, prompts, Y, pad_id, batch_size=4)
    R2, pad_plain = score_completions(rm, prompts, Y, pad_id, batch_size=4, sort_by_length=False)
    diff = float((R - R2).abs().max())
    assert diff < 1e-4, diff                      # left padding with a mask: same score in any batch
    S = top_per_prompt(R.numpy())
    pairs = [(prompts[i], Y[i][S[i]]) for i in range(4)]
    _, ii, jj = top_k_overall(R.numpy(), 4)
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-2)
    policy.train()
    losses = []
    for _ in range(5):
        loss = sft_loss(policy, pairs, pad_id)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    policy.eval()
    torch.manual_seed(5)
    y_best, r_all = best_of_n(policy, rm, prompts[0], 8, pad_id, eos_id)
    r_best, _ = score_completions(rm, [prompts[0]], [[y_best]], pad_id)
    assert abs(float(r_best[0, 0]) - float(r_all.max())) < 1e-5
    print(f"torch: best-of-8 for prompt 0 returned the completion scored {float(r_all.max()):.4f}, the max of "
          f"[{', '.join(f'{v:.3f}' for v in r_all.tolist())}]")
    print(f"torch: generated M=4 x N={N} completions, lengths {min(lens)}-{max(lens)} tokens")
    print(f"torch: scored {4 * N} pairs; padding tokens with length sorting {pad_sorted}, without {pad_plain}; "
          f"max score difference {diff:.1e}")
    print(f"torch: top per prompt S = {S.tolist()}; top-4 overall (i, j) = {list(zip(ii.tolist(), jj.tolist()))}")
    print(f"torch: SFT on the 4 kept pairs, loss {losses[0]:.3f} -> {losses[-1]:.3f} in 5 AdamW steps")
    return dict(pad_sorted=pad_sorted, pad_plain=pad_plain, score_diff=diff, sft_loss=[losses[0], losses[-1]])


def main():
    print("# Chapter 9 examples")
    R, S, k, i, j = book_example()
    print(f"book example: top per prompt S = {S.tolist()}  (1-based: {(S + 1).tolist()}, eq. 135 says [1, 2, 1, 3, 4])")
    print(f"book example: top 5 overall flat k = {k.tolist()}  (eq. 138 says [8, 5, 14, 0, 11])")
    print("book example: (prompt, completion, reward), 1-based: "
          + ", ".join(f"({a + 1}, {b + 1}, {R[a, b]})" for a, b in zip(i, j)))
    assert (S + 1).tolist() == [1, 2, 1, 3, 4] and k.tolist() == [8, 5, 14, 0, 11]
    print(f"argsort listing: x = {x.tolist()}  sorted_indices = {sorted_indices.tolist()}  i_rev = {i_rev.tolist()}")
    assert (i_rev == np.argsort(sorted_indices)).all()

    for N, rho in ((1, 0.6), (8, 0.6), (8, 1.0), (32, 0.6)):
        g = np.random.default_rng(N)
        qq = g.normal(size=(200000, N))
        rr = rho * qq + math.sqrt(1 - rho ** 2) * g.normal(size=(200000, N))
        mc = qq[np.arange(200000), rr.argmax(1)].mean()
        print(f"gaussian selection N={N:2d} rho={rho}: formula {selected_quality(N, rho):.4f}  Monte Carlo {mc:.4f}")
        assert abs(mc - selected_quality(N, rho)) < 0.01

    top = rs_rounds(select="top")
    rnd = rs_rounds(select="random")
    print("toy RS, rho=0.6, N=8: E[q] by round  top: " + " ".join(f"{v:.3f}" for v in top)
          + "   random: " + " ".join(f"{v:.3f}" for v in rnd))
    assert top[-1] > top[0] + 0.3 and abs(rnd[-1] - rnd[0]) < 0.1

    p = np.full(1000, 1 / 1000)
    at = bon_distribution(p)
    for N in (2, 4, 16):
        print(f"BoN KL, N={N:2d}: exact (1,000 equal outcomes) {kl(at(N), p):.4f}  formula log N - (N-1)/N {bon_kl_formula(N):.4f}")
        assert abs(kl(at(N), p) - bon_kl_formula(N)) < 0.01
    try:
        torch_examples()
    except ImportError:
        print("torch/transformers not installed: skipped the pipeline examples (run with uv, see the top of this file)")


if __name__ == "__main__":
    main()
