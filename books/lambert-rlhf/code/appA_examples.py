#!/usr/bin/env python3
"""Appendix A implementation examples: the definitions as the few lines of PyTorch that compute them.

    uv run --no-project --with numpy --with torch python books/lambert-rlhf/code/appA_examples.py

The page's listings are the regions marked `# [region: name]` below, copied in by tools/listings.py.
main() runs every example on tiny tensors and checks it against a hand calculation or against the
numbers of checks/appA_definitions.py (data/appA-results.json). Shapes: B batch, L tokens, V vocabulary,
d hidden size.
"""
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent.parent


# [region: seq_logprob]
def sequence_logprob(logits, input_ids, mask):
    """log P(x) = sum_t log P(x_t | x_<t), eq. 167 in logs.

    logits:    (B, L, V)  the model's output at every position
    input_ids: (B, L)     the tokens themselves
    mask:      (B, L)     1 where a token counts (a completion), 0 for prompt and padding
    """
    logits = logits[:, :-1]             # (B, L-1, V) position t predicts token t+1
    targets = input_ids[:, 1:]          # (B, L-1)    so the targets shift by one
    logps = logits.log_softmax(-1)      # (B, L-1, V) normalise over the vocabulary
    # (B, L-1): pick out the log-probability of the token that came next
    per_token_logps = logps.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    # (B,): a product of probabilities, computed as a sum of logs
    return (per_token_logps * mask[:, 1:]).sum(-1)
# [end]


# [region: lm_loss]
def lm_loss(logits, input_ids, mask):
    """The NLL loss of eq. 168, averaged over the tokens that count."""
    logits, targets = logits[:, :-1], input_ids[:, 1:]                 # same shift as above
    nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)),   # (B*(L-1), V)
                          targets.reshape(-1),                   # (B*(L-1),)
                          reduction="none")                      # -log P(true token)
    m = mask[:, 1:].reshape(-1).float()
    return (nll * m).sum() / m.sum()                             # mean over counted tokens

# Hugging Face models do the same when you pass labels, with -100 marking tokens left out:
#   labels = input_ids.masked_fill(mask == 0, -100);  model(input_ids, labels=labels).loss
# [end]


# [region: heads]
class TwoHeads(nn.Module):
    """One trunk, two heads: next-token logits (an LM) and one score (a reward model)."""

    def __init__(self, trunk, d, V):
        super().__init__()
        self.trunk = trunk                          # maps (B, L) ids -> (B, L, d) states
        self.lm_head = nn.Linear(d, V, bias=False)  # d x V weights: scores over the vocabulary
        self.reward_head = nn.Linear(d, 1)          # d + 1 weights: one number per sequence

    def forward(self, input_ids, attention_mask):
        h = self.trunk(input_ids)                   # (B, L, d)
        logits = self.lm_head(h)                    # (B, L, V)
        last = attention_mask.sum(-1) - 1           # (B,) index of the last real token
        h_last = h[torch.arange(h.size(0)), last]   # (B, d) has read the whole text
        reward = self.reward_head(h_last).squeeze(-1)   # (B,) r(y | x) in the book
        return logits, reward
# [end]


# [region: kl]
def kl_exact(logits_p, logits_q):
    """D_KL(P || Q) = sum_x P(x) log P(x)/Q(x), eq. 169, per position: (..., V) -> (...)."""
    logp, logq = logits_p.log_softmax(-1), logits_q.log_softmax(-1)
    return (logp.exp() * (logp - logq)).sum(-1)


def kl_estimates(logp_sampled, logq_sampled):
    """One-sample estimates from the log-probs of tokens sampled from P.

    k1 = log P - log Q is unbiased and can be negative; k3 = (r - 1) - log r with r = Q/P is
    unbiased and never negative (Schulman, 2020). Shapes: (B, L) -> (B, L).
    """
    log_ratio = logq_sampled - logp_sampled            # log r
    k1 = -log_ratio
    k3 = log_ratio.exp() - 1 - log_ratio
    return k1, k3
# [end]


# [region: values]
def tree_values(pi0, pi1, reward, gamma):
    """V, Q and A on a two-token tree, by backing up from the leaves.

    pi0[a]: P(first token a); pi1[a][b]: P(second token b | a);
    reward[a + b]: paid with the last token. Transitions are deterministic
    (the next state is the text so far), as in a language model.
    """
    # V(s1): the reward arrives with the second token
    V1 = {a: sum(pi1[a][b] * reward[a + b] for b in pi1[a]) for a in pi0}
    Q0 = {a: 0.0 + gamma * V1[a] for a in pi0}     # Q(s0, a) = r_0 + gamma V(s1)
    V0 = sum(pi0[a] * Q0[a] for a in pi0)          # V(s0) = E_{a~pi} Q(s0, a)
    A0 = {a: Q0[a] - V0 for a in pi0}              # A = Q - V
    return V0, Q0, A0, V1
# [end]


# [region: returns]
def discounted_returns(rewards, gamma=1.0):
    """G_t = sum_k gamma^k r_{t+k} for every token, one backward pass: (B, L) -> (B, L)."""
    G = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[:, 0])
    for t in reversed(range(rewards.size(1))):
        running = rewards[:, t] + gamma * running
        G[:, t] = running
    return G

# In RLHF the reward model's score arrives on the last token and a KL penalty
# is charged on every token:
#   rewards = -beta * (logp_policy - logp_ref)      # (B, L) per-token k1 of the KL
#   rewards[torch.arange(B), last] += score         # (B,)   r(y | x) on the last token
# [end]


# [region: kd]
def kd_loss(student_logits, teacher_logits, mask):
    """Eq. 172: cross-entropy of the student against the teacher's next-token distribution.

    student_logits, teacher_logits: (B, L, V) on the same tokens (one shared tokenizer)
    mask: (B, L) tokens that count. The teacher is frozen: no gradient flows into it.
    """
    p_teacher = teacher_logits.detach().softmax(-1)     # (B, L, V) soft targets
    logp_student = student_logits.log_softmax(-1)       # (B, L, V)
    per_token = -(p_teacher * logp_student).sum(-1)     # (B, L) sum over the vocabulary
    return (per_token * mask).sum() / mask.sum()
# [end]


def main():
    torch.manual_seed(0)
    A = json.loads((HERE / "data" / "appA-results.json").read_text())
    print(f"# Appendix A examples  torch {torch.__version__}")

    # sequence_logprob and lm_loss on the page's six-word example ('the cat sat on')
    E = A["nll"]
    logits = torch.tensor(E["logits"] + [[0.0] * 6]).unsqueeze(0)          # (1, 4, 6); the last row predicts nothing
    ids = torch.tensor([[E["vocab"].index(w) for w in E["seq"]]])            # (1, 4)
    ones = torch.ones_like(ids)
    lp = sequence_logprob(logits, ids, ones)
    assert abs(float(lp) - E["logp_total"]) < 1e-6
    loss = lm_loss(logits, ids, ones)
    assert abs(float(loss) - E["nll"]) < 1e-6
    prompt_mask = torch.tensor([[0, 0, 1, 1]])                               # "the cat" is the prompt
    loss_m = lm_loss(logits, ids, prompt_mask)
    assert abs(float(loss_m) - E["nll_masked"]) < 1e-6
    labels = ids.masked_fill(prompt_mask == 0, -100)
    hf = F.cross_entropy(logits[0, :-1], labels[0, 1:], ignore_index=-100)
    assert abs(float(hf) - float(loss_m)) < 1e-6
    print(f"sequence_logprob: log P = {float(lp):.4f} (check script {E['logp_total']:.4f});  lm_loss = {float(loss):.4f};"
          f"  prompt masked = {float(loss_m):.4f} = ignore_index route {float(hf):.4f};  perplexity {math.exp(float(loss)):.4f}")

    # TwoHeads on a toy trunk: shapes, and the reward read at the last real token
    d, V = 8, 6
    model = TwoHeads(nn.Embedding(V, d), d, V)
    ids2 = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    am = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    lg, rw = model(ids2, am)
    assert lg.shape == (2, 4, V) and rw.shape == (2,)
    direct = model.reward_head(model.trunk(torch.tensor([[4, 5]])))[0, -1, 0]
    assert abs(float(direct.detach()) - float(rw[1].detach())) < 1e-6
    n_lm, n_r = sum(p.numel() for p in model.lm_head.parameters()), sum(p.numel() for p in model.reward_head.parameters())
    print(f"TwoHeads: logits {tuple(lg.shape)}, reward {tuple(rw.shape)}; lm_head {n_lm} weights = d*V, reward_head {n_r} = d+1;"
          " reward of a padded sequence equals the reward of the same text unpadded")

    # kl_exact on the page's three outcomes, then the two sampled estimates
    K = A["kl"]
    p, q = torch.tensor(K["p"], dtype=torch.float64), torch.tensor(K["q"], dtype=torch.float64)
    kl = kl_exact(p.log(), q.log())
    assert abs(float(kl) - K["kl"]) < 1e-12
    assert abs(float(F.kl_div(q.log(), p.log(), log_target=True, reduction="sum")) - float(kl)) < 1e-12   # torch's argument order is (Q, P)
    gen = torch.Generator().manual_seed(1)
    x = torch.multinomial(p, 200_000, replacement=True, generator=gen)
    k1, k3 = kl_estimates(p.log()[x], q.log()[x])
    se1, se3 = float(k1.std()) / math.sqrt(len(x)), float(k3.std()) / math.sqrt(len(x))
    assert abs(float(k1.mean()) - K["kl"]) < 4 * se1 and abs(float(k3.mean()) - K["kl"]) < 4 * se3 and float(k3.min()) >= 0
    print(f"kl_exact = {float(kl):.6f} (hand: 0.5 ln 2 + 0.3 ln 1.2 + 0.2 ln 0.4 = 0.218012); F.kl_div(Q, P) agrees;"
          f"  200,000 samples: k1 {float(k1.mean()):.4f} +- {se1:.4f} (sd {float(k1.std()):.3f}),"
          f" k3 {float(k3.mean()):.4f} +- {se3:.4f} (sd {float(k3.std()):.3f}), min k3 {float(k3.min()):.3f}")

    # tree_values against the hand numbers of the page (gamma 0.9 and 1)
    T = A["tree"]
    for g, want in ((0.9, 0.4995), (1.0, 0.555)):
        V0, Q0, A0, V1 = tree_values(T["pi0"], T["pi1"], T["reward"], g)
        assert abs(V0 - want) < 1e-12 and abs(sum(T["pi0"][a] * A0[a] for a in A0)) < 1e-12
        print(f"tree_values gamma={g}: V(s0) = {V0:.4f}  Q(s0,Yes) = {Q0['Yes']:.4f}  A(s0,Yes) = {A0['Yes']:+.4f}  A(s0,No) = {A0['No']:+.4f}")

    # discounted_returns: a 50-token completion with its reward on the last token, plus a KL charge per token
    L, beta = 50, 0.05
    r = torch.zeros(1, L)
    r[0, -1] = 1.0
    for g in (1.0, 0.99):
        G = discounted_returns(r, g)
        assert abs(float(G[0, 0]) - g ** (L - 1)) < 1e-6
    kl_tok = torch.full((1, L), 0.2)
    r2 = -beta * kl_tok
    r2[0, -1] += 1.0
    G2 = discounted_returns(r2, 1.0)
    assert abs(float(G2[0, 0]) - (1.0 - beta * 0.2 * L)) < 1e-6 and abs(float(G2[0, -1]) - (1.0 - beta * 0.2)) < 1e-6
    print(f"discounted_returns: reward 1 on token 50 -> G_0 = {float(discounted_returns(r, 1.0)[0, 0]):.4f} (gamma 1), "
          f"{float(discounted_returns(r, 0.99)[0, 0]):.4f} (gamma 0.99); with a 0.2-nat KL charge per token at beta 0.05, G_0 = {float(G2[0, 0]):.4f}")

    # kd_loss: equals H(teacher) + KL(teacher || student), gradient is p_student - p_teacher
    D = A["kd"]
    s_logits = torch.tensor(D["s_logits"], dtype=torch.float64).view(1, 1, -1).requires_grad_()
    t_logits = torch.tensor(D["t_logits"], dtype=torch.float64).view(1, 1, -1)
    loss = kd_loss(s_logits, t_logits, torch.ones(1, 1, dtype=torch.float64))
    loss.backward()
    loss = loss.detach()
    H = float(-(t_logits.softmax(-1) * t_logits.log_softmax(-1)).sum())
    KLts = float(kl_exact(t_logits, s_logits.detach()).sum())
    assert abs(float(loss) - D["kd"]) < 1e-12 and abs(float(loss) - H - KLts) < 1e-12
    want = s_logits.detach().softmax(-1) - t_logits.softmax(-1)
    assert torch.allclose(s_logits.grad, want, atol=1e-12)
    print(f"kd_loss = {float(loss):.4f} = H(teacher) {H:.4f} + KL {KLts:.4f};  autograd gradient = p_student - p_teacher "
          f"{[round(v, 4) for v in want.flatten().tolist()]}")
    print("all examples passed")


if __name__ == "__main__":
    main()
