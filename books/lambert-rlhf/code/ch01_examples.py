#!/usr/bin/env python3
"""Chapter 1 implementation examples: the three losses of the RLHF recipe (Section 1.3), runnable.

    uv run --no-project --with numpy --with torch python books/lambert-rlhf/code/ch01_examples.py

The page's listings are the regions marked `# [region: name]`, copied in by tools/listings.py.
The losses are written the way current trainers write them (PyTorch, the book's variable names:
per_token_logps, completion_mask, rewards_chosen, advantages). The "model" they train is the toy of
checks/ch01_pipeline.py: a lookup table with one row of next-token logits per prefix. The self-test
checks the losses by hand, then reruns all three stages with autograd and sampling and compares the
result with the exact numbers in data/ch01-results.json.
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
HERE = Path(__file__).resolve().parent.parent
TOK = ["A", "W", "B", "L", "M", "E"]
MOVES, END, PROMPT, LMAX = 5, 5, 6, 4          # 5 moves + end token; the prompt is token 6 (never generated)
OFFSET = [0, 1, 6, 31]                          # first row of the table for prefixes of length 0, 1, 2, 3


# ---------------------------------------------------------------- the toy "language model"
class TablePolicy(torch.nn.Module):
    """Next-token logits looked up from a (156, 6) table, one row per prefix of moves.

    forward(input_ids (B, T)) -> logits (B, T, 6), where logits[:, t] predicts input_ids[:, t + 1],
    the same convention as a Hugging Face causal LM.
    """

    def __init__(self, table):
        super().__init__()
        self.table = torch.nn.Parameter(torch.as_tensor(np.asarray(table), dtype=torch.float64).clone())

    def forward(self, input_ids):
        B, T = input_ids.shape
        rows, val, done = [], torch.zeros(B, dtype=torch.long), torch.zeros(B, dtype=torch.bool)
        for t in range(T):
            k = min(t, LMAX - 1)                                   # prefix length (moves after the prompt)
            if t > 0:
                tok = input_ids[:, t]
                done = done | (tok == END)
                val = torch.where(done, val, val * MOVES + tok.clamp(max=MOVES - 1))
            rows.append(torch.where(done, torch.zeros_like(val), OFFSET[k] + val if t < LMAX else torch.zeros_like(val)))
        return self.table[torch.stack(rows, 1)]                    # (B, T, 6)


def generate(policy, n, gen):
    """Sample n responses. Returns input_ids (n, 5) = [PROMPT, 4 tokens] and completion_mask (n, 5)."""
    ids = torch.full((n, LMAX + 1), END, dtype=torch.long)
    ids[:, 0] = PROMPT
    alive = torch.ones(n, dtype=torch.bool)
    with torch.no_grad():
        for t in range(LMAX):
            probs = torch.softmax(policy(ids[:, : t + 1])[:, t], -1)
            nxt = torch.multinomial(probs, 1, generator=gen).squeeze(1)
            ids[:, t + 1] = torch.where(alive, nxt, torch.full_like(nxt, END))
            alive = alive & (nxt != END)
    return ids, completion_mask_of(ids)


def completion_mask_of(ids):
    """1 on generated tokens up to and including the first END, 0 on the prompt and on padding."""
    m = torch.zeros_like(ids, dtype=torch.float64)
    alive = torch.ones(ids.shape[0], dtype=torch.bool)
    for t in range(1, ids.shape[1]):
        m[:, t] = alive.double()
        alive = alive & (ids[:, t] != END)
    return m


def encode(moves):
    ids = [PROMPT] + list(moves) + [END] * (LMAX + 1)
    return ids[: LMAX + 1]


# [region: sft_loss]
def sft_loss(logits, input_ids, completion_mask):
    """Stage 1, instruction tuning: next-token cross-entropy on the response tokens only.

    logits:          (B, T, V)  logits[:, t] predicts input_ids[:, t + 1]
    input_ids:       (B, T)     prompt tokens, then the demonstrated response
    completion_mask: (B, T)     1 on response tokens, 0 on prompt and padding
    """
    logps = torch.log_softmax(logits[:, :-1], dim=-1)         # (B, T-1, V)
    targets = input_ids[:, 1:]                                # (B, T-1) the next token
    per_token_logps = logps.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # (B, T-1)
    mask = completion_mask[:, 1:]                             # prompt carries no loss
    return -(per_token_logps * mask).sum() / mask.sum()       # one target per token
# [end]


# [region: rm_loss]
def reward_model_loss(rewards_chosen, rewards_rejected):
    """Stage 2, reward model: Bradley-Terry loss on preference pairs.

    rewards_chosen, rewards_rejected: (B,) one scalar score per whole completion.
    Only the difference matters: the model learns which completion is better,
    not an absolute score.
    """
    return -F.logsigmoid(rewards_chosen - rewards_rejected).mean()
# [end]


# [region: rl_loss]
def rlhf_loss(per_token_logps, ref_per_token_logps, completion_mask, rewards, beta, G):
    """Stage 3, RL: a REINFORCE-style loss on whole completions, KL penalty to the reference.

    per_token_logps:     (B*G, T) log-probs of the sampled tokens, policy being trained
    ref_per_token_logps: (B*G, T) the same tokens under the frozen reference (SFT model)
    completion_mask:     (B*G, T) 1 on generated tokens
    rewards:             (B*G,)   reward-model score per completion; G per prompt
    """
    seq_logps = (per_token_logps * completion_mask).sum(-1)          # (B*G,) log pi(y|x)
    ref_seq_logps = (ref_per_token_logps * completion_mask).sum(-1)  # (B*G,) log pi_ref
    kl = (seq_logps - ref_seq_logps).detach()                # (B*G,) one-sample KL estimate
    shaped = (rewards - beta * kl).view(-1, G)               # (B, G) reward minus KL penalty
    baseline = (shaped.sum(1, keepdim=True) - shaped) / (G - 1)  # (B, G) mean of the others
    advantages = (shaped - baseline).view(-1)                # (B*G,) better than its group?
    return -(advantages * seq_logps).mean()                  # one score per completion
# [end]


def token_logps(policy, ids):
    """(B, T) log-prob of each token given its prefix, aligned so column t is the logp of ids[:, t]."""
    logits = policy(ids)
    lp = torch.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return F.pad(lp, (1, 0))                                                  # column 0 is the prompt


# ---------------------------------------------------------------- enumeration, to read off exact results of a table
PREFIXES = [p for k in range(LMAX) for p in itertools.product(range(MOVES), repeat=k)]
RESPONSES = [p + (END,) for k in range(LMAX) for p in itertools.product(range(MOVES), repeat=k)] + \
            list(itertools.product(range(MOVES), repeat=LMAX))


def counts(y):
    c = np.zeros(MOVES)
    for t in y:
        if t < MOVES:
            c[t] += 1
    return c


def utility(y):
    nA, nW, nB, nL, nM = counts(y)
    return (2.0 * (nA >= 1) - 0.6 * max(nA - 1, 0) + 1.5 * (nW >= 1) - 0.8 * max(nW - 1, 0)
            + 0.8 * min(nL, 2) - 0.8 * max(nL - 2, 0) - 1.0 * nB - 2.0 * nM)


CNT = torch.tensor(np.array([counts(y) for y in RESPONSES]))
U = torch.tensor([utility(y) for y in RESPONSES])
ALL_IDS = torch.tensor([encode(y[:-1] if y[-1] == END else y) for y in RESPONSES])
ALL_MASK = completion_mask_of(ALL_IDS)


def exact(policy, ref, w):
    """Expected reward, utility, KL and length of a table policy, by summing over all 781 responses."""
    with torch.no_grad():
        lp = (token_logps(policy, ALL_IDS) * ALL_MASK).sum(-1)
        lr = (token_logps(ref, ALL_IDS) * ALL_MASK).sum(-1)
        p = lp.exp()
        return {"r": float(p @ (CNT @ w)), "u": float(p @ U), "kl": float(p @ (lp - lr)), "len": float(p @ CNT.sum(1)),
                "mass": float(p.sum())}


# [region: three_stages]
def three_stages(base, demos, chosen, rejected, beta=0.2, steps=400, B=64, G=8, seed=0):
    gen = torch.Generator().manual_seed(seed)
    # 1. Instruction tuning: imitate written answers, one target per token.
    policy = TablePolicy(base)
    ids = torch.tensor([encode(d) for d in demos])           # (10, 5)
    opt = torch.optim.SGD(policy.parameters(), lr=1.0)
    for _ in range(60):
        opt.zero_grad()
        sft_loss(policy(ids), ids, completion_mask_of(ids)).backward()
        opt.step()
    ref = TablePolicy(policy.table.detach())                  # frozen copy: pi_ref

    # 2. Reward model: one score per completion, fitted to which of two people chose.
    w = torch.zeros(MOVES, requires_grad=True)                # r(y) = w . move counts
    opt = torch.optim.SGD([w], lr=0.5)
    for _ in range(4000):
        opt.zero_grad()
        loss = reward_model_loss(chosen @ w, rejected @ w) + 0.5e-3 * (w * w).sum()
        loss.backward()
        opt.step()
    w = w.detach()

    # 3. RL: sample G completions per prompt, score them, push up the better ones.
    opt = torch.optim.SGD(policy.parameters(), lr=0.5)
    for _ in range(steps):
        ids, mask = generate(policy, B * G, gen)              # (B*G, 5) rollouts
        rewards = move_counts(ids, mask) @ w                  # (B*G,) reward-model score
        with torch.no_grad():
            ref_logps = token_logps(ref, ids)
        opt.zero_grad()
        rlhf_loss(token_logps(policy, ids), ref_logps, mask, rewards, beta, G).backward()
        opt.step()
    return policy, ref, w
# [end]


def move_counts(ids, mask):
    """(B, 5) how many of each move a completion contains: the reward model's input."""
    return (F.one_hot(ids, PROMPT + 1)[..., :MOVES] * mask.unsqueeze(-1)).sum(1).double()


def response_of(row):
    ys = []
    for t in row[1:].tolist():
        ys.append(t)
        if t == END:
            break
    return tuple(ys)


def main():
    R = json.loads((HERE / "data" / "ch01-results.json").read_text())
    print("# Chapter 1 examples: the three losses, checked by hand, then the toy recipe rerun with autograd")
    ok = True

    def check(name, got, want, tol):
        nonlocal ok
        good = abs(got - want) <= tol
        ok &= good
        print(f"  {name:58s} {got:10.5f}   expected {want:10.5f} ± {tol:g}   {'ok' if good else 'FAIL'}")

    # 1. hand checks on tiny tensors
    print("[hand checks]")
    check("reward_model_loss(1.0, 0.0) = log(1 + e^-1)", float(reward_model_loss(torch.tensor([1.0]), torch.tensor([0.0]))), math.log1p(math.exp(-1)), 1e-12)
    check("reward_model_loss shifts both scores by 5: unchanged", float(reward_model_loss(torch.tensor([6.0]), torch.tensor([5.0]))), math.log1p(math.exp(-1)), 1e-12)
    # two response tokens with probabilities 1/2 and 1/4 under a hand-built table; the prompt token is masked
    lg = torch.full((1, 3, 6), -1e9)
    lg[0, 0, :2] = 0.0                                        # after the prompt: p(A) = p(W) = 1/2
    lg[0, 1, :4] = 0.0                                        # after A: four moves at 1/4 each
    ids = torch.tensor([[PROMPT, 0, 3]])
    check("sft_loss, tokens at p = 1/2 and 1/4: (ln 2 + ln 4) / 2", float(sft_loss(lg, ids, torch.tensor([[0.0, 1.0, 1.0]]))), (math.log(2) + math.log(4)) / 2, 1e-12)
    # rlhf_loss gradient: G = 2, rewards 1 and 0, beta = 0 -> advantages +1 and -1
    lp = torch.tensor([[0.0, -1.0], [0.0, -2.0]], requires_grad=True)
    m = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    rlhf_loss(lp, lp.detach(), m, torch.tensor([1.0, 0.0]), 0.0, 2).backward()
    check("rlhf_loss gradient on the better completion (A = +1, mean over 2)", float(lp.grad[0, 1]), -0.5, 1e-12)
    check("rlhf_loss gradient on the worse completion (A = -1)", float(lp.grad[1, 1]), 0.5, 1e-12)

    # 2. the toy recipe with autograd, against the exact numpy run
    U_np = np.array([utility(y) for y in RESPONSES])
    assert abs(U_np.sum() - R["u_check"][0]) < 1e-9 and abs(U_np @ np.arange(len(U_np)) - R["u_check"][1]) < 1e-6, "toy differs from checks/"
    base = np.tile(np.log(np.array(R["base_p"])), (len(PREFIXES), 1))
    demos = [tuple(TOK.index(c) for c in d) for d in R["demos"]]
    ch = CNT[torch.tensor(R["pairs"]["chosen"])]
    rj = CNT[torch.tensor(R["pairs"]["rejected"])]
    print("[the toy recipe, beta = 0.2, 400 RL steps of 64 x 8 sampled completions]")
    policy, ref, w = three_stages(base, demos, ch, rj, beta=0.2)
    check("stage 1: largest |SFT table - exact SFT table|", float((ref.table.detach() - torch.tensor(R["sft_logits"])).abs().max()), 0.0, 1e-5)
    check("stage 2: largest |w - exact w|", float((w - torch.tensor(R["rm"]["w"])).abs().max()), 0.0, 1e-4)
    e = exact(policy, ref, w)
    f = R["rl"]["final"]["0.2"]
    print(f"  stage 3 (sampled):  E[r] {e['r']:.3f}  E[u] {e['u']:.3f}  KL {e['kl']:.3f}  moves {e['len']:.2f}   (probability mass {e['mass']:.6f})")
    print(f"  stage 3 (exact):    E[r] {f['r']:.3f}  E[u] {f['u']:.3f}  KL {f['kl']:.3f}  moves {f['len']:.2f}")
    check("stage 3: E[r], sampled against exact gradient", e["r"], f["r"], 0.15)
    check("stage 3: E[u], sampled against exact gradient", e["u"], f["u"], 0.3)
    check("stage 3: KL to the SFT model", e["kl"], f["kl"], 0.6)
    s1 = R["stage"]["sft"]
    print(f"  for scale: the SFT model has E[r] {exact(ref, ref, w)['r']:.3f}, E[u] {s1['u']:.3f}")
    assert ok, "a check failed"
    print("all checks passed")


if __name__ == "__main__":
    main()
