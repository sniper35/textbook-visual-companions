#!/usr/bin/env python3
"""Xiao & Zhu, Chapter 4, Sections 4.1-4.3: the implementation examples shown on the ch04a page, runnable.

    uv run --no-project --with numpy --with torch python books/xiao-zhu-foundations-llm/code/ch04a_examples.py

The page's listings are the regions marked `# [region: name]`, copied in by tools/listings.py, so what the page
shows is what this file runs. main() runs every example on tiny models and asserts each result against a hand
calculation or a number from checks/ch04a_identities.py. Shapes follow PyTorch and Hugging Face: a batch of
token ids is (B, L), logits are (B, L, V). The book writes vectors as rows; nothing here depends on that.

At scale the same pieces are Hugging Face `transformers` and `trl` (SFTTrainer, RewardTrainer, PPOTrainer),
OpenRLHF, veRL or similar; the code below is what those libraries compute, without the distributed machinery.
"""
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

IGNORE = -100                             # the label value F.cross_entropy skips (ignore_index)
HERE = Path(__file__).resolve().parent.parent


class TinyLM(torch.nn.Module):
    """A 2-layer causal Transformer standing in for an LLM.
    ids (B, L) -> logits (B, L, V), and hidden states (B, L, d) if asked."""

    def __init__(self, vocab=32, d=32, layers=2, heads=4, max_len=64):
        super().__init__()
        self.emb, self.pos = torch.nn.Embedding(vocab, d), torch.nn.Embedding(max_len, d)
        block = torch.nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.body = torch.nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.head = torch.nn.Linear(d, vocab)

    def forward(self, ids, return_hidden=False):
        L = ids.shape[1]
        causal = torch.triu(torch.full((L, L), float("-inf")), 1)
        h = self.body(self.emb(ids) + self.pos(torch.arange(L)), mask=causal, is_causal=True)
        return (self.head(h), h) if return_hidden else self.head(h)


# [region: sft_loss]
def sft_example(prompt_ids, response_ids):
    """One SFT example: the model reads [x, y], the loss counts only y (4.3)-(4.4), Fig. 4.2.

    prompt_ids:   list[int], x = <s> + instruction + user input
    response_ids: list[int], y = the response, ending in <eos>
    """
    input_ids = prompt_ids + response_ids
    labels = [IGNORE] * len(prompt_ids) + response_ids   # "set to 0": no loss on x
    return torch.tensor(input_ids), torch.tensor(labels)


def sft_loss(model, input_ids, labels):
    """input_ids, labels: (B, L). Returns the mean negative log-likelihood of the response tokens."""
    logits = model(input_ids)                       # (B, L, V); position i predicts token i + 1
    logits, targets = logits[:, :-1], labels[:, 1:]  # shift: compare prediction i with label i + 1
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                           ignore_index=IGNORE)          # averages over the counted tokens only
# [end]


# [region: chat_labels]
def chat_example(turns, bos=1):
    """A whole conversation as one sequence (4.6), Fig. 4.3.

    turns: [("user", ids), ("assistant", ids), ...]; only assistant tokens are trained on.
    Real chat templates also insert role markers such as <|user|>; they belong to the masked side.
    """
    input_ids, labels = [bos], [IGNORE]
    for role, ids in turns:
        input_ids += ids
        labels += ids if role == "assistant" else [IGNORE] * len(ids)
    return torch.tensor(input_ids), torch.tensor(labels)
# [end]


# [region: self_instruct]
def self_instruct(seed_tasks, llm, rounds=100, k=4, max_overlap=0.7):
    """Self-instruct (Wang et al., 2023), Fig. 4.4.
    llm(prompt) -> text is any instruction-following model.

    seed_tasks: [(instruction, sample)] written by hand. Returns the grown pool in the same form.
    Wang et al. measure closeness with ROUGE-L; word overlap stands in for it here.
    """
    pool = list(seed_tasks)
    words = lambda s: set(s.lower().split())
    overlap = lambda a, b: len(words(a) & words(b)) / max(1, min(len(words(a)), len(words(b))))
    for r in range(rounds):
        demos = [pool[(r * 7 + j * 3) % len(pool)] for j in range(k)]  # a few tasks from the pool
        new = llm("You are provided several different instructions for performing some tasks. "
                  "Please generate an instruction based on these.\n"
                  + "".join(f"Task {j + 1}: {ins}\n" for j, (ins, _) in enumerate(demos))
                  + "New Task:").strip()
        sample = llm("You are provided with a set of input-output samples, each composed of an "
                     "instruction, a user input, and an output. Please generate a new sample "
                     "based on these.\n"
                     + "".join(f"Sample {j + 1}: {ins}\n{smp}\n" for j, (ins, smp) in enumerate(demos[:2]))
                     + f"New Sample: {new}\n").strip()
        if new and sample and all(overlap(new, old) < max_overlap for old, _ in pool):  # the filter
            pool.append((new, sample))
    return pool
# [end]


# [region: weak_to_strong]
def pgr(p_weak, p_weak_to_strong, p_ceiling):
    """Performance gap recovered (4.11).
    0 = no better than the weak supervisor, 1 = as good as the ceiling."""
    return max(0.0, (p_weak_to_strong - p_weak) / (p_ceiling - p_weak))


def kd_objective(student_logits, weak_logits, labels, lam=0.5):
    """(4.12)-(4.13) as a loss to minimise: LM loss + lam * KL(Pr_weak || Pr_student),
    per response token.

    student_logits, weak_logits: (B, L, V) for the same input;
    labels: (B, L) with IGNORE on the prompt.
    """
    keep = labels[:, 1:] != IGNORE                                # (B, L-1): response positions
    s = F.log_softmax(student_logits[:, :-1], -1)[keep]             # (N, V) log Pr^s
    w = F.log_softmax(weak_logits[:, :-1], -1)[keep]                # (N, V) log Pr^w
    lm = F.nll_loss(s, labels[:, 1:][keep])
    kd = (w.exp() * (w - s)).sum(-1).mean()           # KL(Pr^w || Pr^s): forward, mode-covering
    return lm + lam * kd
# [end]


# [region: reward_model]
class RewardModel(torch.nn.Module):
    """r(x, y) = h_last W_r (4.34), Fig. 4.8: an LLM body, its last hidden state,
    and one linear map to a scalar."""

    def __init__(self, body):
        super().__init__()
        self.body = body                                # e.g. the SFT model without its LM head
        self.w_r = torch.nn.Linear(body.head.in_features, 1, bias=False)

    def forward(self, ids, lengths):
        """ids: (B, L) right-padded [x, y]; lengths: (B,) real lengths. Returns (B,) rewards."""
        _, h = self.body(ids, return_hidden=True)         # (B, L, d)
        h_last = h[torch.arange(ids.shape[0]), lengths - 1]  # the <eos> position of each sequence
        return self.w_r(h_last).squeeze(-1)


def bradley_terry_loss(r_chosen, r_rejected):
    """(4.36)-(4.37): -log Sigmoid(r(x, y_a) - r(x, y_b)), averaged over the preference pairs."""
    return -F.logsigmoid(r_chosen - r_rejected).mean()  # logsigmoid: no overflow for large differences
# [end]


# [region: advantages]
def advantages(rewards, values, lam=0.0, gamma=1.0):
    """Per-token advantages for one batch of responses.
    rewards, values: (B, T); values[:, t] = V(s_t).

    lam = 0 gives the book's TD error r_t + gamma V(s_t+1) - V(s_t) (4.31);
    lam = 1 gives the reward-to-go minus V(s_t) (4.27). In between is GAE (Schulman et al., 2016).
    """
    B, T = rewards.shape
    adv = torch.zeros_like(rewards)
    running = torch.zeros(B)
    for t in reversed(range(T)):
        v_next = values[:, t + 1] if t + 1 < T else torch.zeros(B)  # V(s_{T+1}) = 0: the response is over
        delta = rewards[:, t] + gamma * v_next - values[:, t]           # TD error
        running = delta + gamma * lam * running
        adv[:, t] = running
    returns = adv + values                                    # regression targets for V, (4.32)
    return adv, returns
# [end]


# [region: ppo_loss]
def rlhf_rewards(score, logp_old, logp_ref, beta):
    """Per-token rewards as RLHF code builds them: -beta * (log pi_old - log pi_ref) on
    every token, plus the reward model's score on the last one.
    score: (B,); logp_*: (B, T) of the sampled tokens."""
    rewards = -beta * (logp_old - logp_ref)  # the penalty (4.56), spread over tokens, as reward
    rewards[:, -1] += score                           # the reward model speaks once, at the end
    return rewards


def ppo_policy_loss(logp, logp_old, adv, eps=0.2):
    """Clipped surrogate per token, (4.49) in the form of Schulman et al. (2017).
    All tensors (B, T).

    logp: log pi_theta(y_t | x, y_<t) under the model being trained (has gradients);
    logp_old: the same under the policy that sampled the batch (no gradients);
    adv: detached advantages.
    """
    ratio = torch.exp(logp - logp_old)                        # the ratio function
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1 - eps, 1 + eps) * adv
    return -torch.min(unclipped, clipped).mean()        # min of the products, not of the ratios


def value_loss(v_pred, returns):
    """(4.32): squared error between V_omega(s_t) and its target. Both (B, T)."""
    return 0.5 * ((v_pred - returns) ** 2).mean()
# [end]


# [region: grpo]
def grpo_advantages(rewards, eps=1e-6):
    """GRPO (Shao et al., 2024): rewards (P, G) for G sampled responses to each of P prompts.
    Each response's advantage is its reward standardised within its own group; no value model."""
    mean, std = rewards.mean(1, keepdim=True), rewards.std(1, keepdim=True)
    return (rewards - mean) / (std + eps)       # (P, G), applied to every token of the response


def k3_penalty(logp, logp_ref):
    """Per-token k3 estimate of the KL, used as a term of the loss:
    rho - log rho - 1 with rho = pi_ref / pi_theta. Always >= 0, zero where the two agree;
    its gradient pulls pi_theta toward pi_ref (block E of the check)."""
    log_rho = logp_ref - logp
    return torch.exp(log_rho) - log_rho - 1


def grpo_loss(logp, logp_old, logp_ref, adv, mask, eps=0.2, beta=0.04):
    """logp*, mask: (N, T) for N = P * G responses; adv: (N,).
    Clipped surrogate + beta * k3, per token."""
    ratio = torch.exp(logp - logp_old)
    a = adv[:, None]                               # one advantage for every token of a response
    surrogate = torch.min(ratio * a, torch.clamp(ratio, 1 - eps, 1 + eps) * a)
    per_token = -surrogate + beta * k3_penalty(logp, logp_ref)
    return ((per_token * mask).sum(1) / mask.sum(1)).mean()  # mean over tokens, then over responses
# [end]


# ------------------------------------------------------------------------------------------------ self-test
def main():
    torch.manual_seed(0)
    out = []
    say = lambda s: (print(s), out.append(s))
    ident = json.loads((HERE / "data" / "ch04a-identities.json").read_text())

    # 1. the SFT loss counts response tokens only, and equals -mean log Pr(y_i | x, y_<i) computed by hand
    m = TinyLM().eval()
    ids, lab = sft_example([1, 5, 6, 7, 8], [9, 10, 11, 2])
    loss = sft_loss(m, ids[None], lab[None])
    with torch.no_grad():
        lp = F.log_softmax(m(ids[None])[0], -1)
        by_hand = -sum(float(lp[i - 1, ids[i]]) for i in range(5, 9)) / 4
    say(f"sft_loss: {float(loss.detach()):.10f}  by hand over the 4 response tokens: {by_hand:.10f}")
    assert abs(float(loss.detach()) - by_hand) < 1e-6

    # 2. chat labels: one pass equals per-round conditional log-probs; compare with checks/ch04a_identities.py
    turns = [("user", [5, 6, 7]), ("assistant", [8, 9]), ("user", [10, 11]), ("assistant", [12, 13, 14])]
    ids, lab = chat_example(turns)
    with torch.no_grad():
        lp = F.log_softmax(m(ids[None])[0], -1)
        one = sum(float(lp[i - 1, ids[i]]) for i in range(1, len(ids)) if lab[i] != IGNORE)
        hist, sep = [1], 0.0
        for role, t in turns:
            if role == "assistant":
                seq = torch.tensor(hist + t)
                lps = F.log_softmax(m(seq[None])[0], -1)
                sep += sum(float(lps[i - 1, seq[i]]) for i in range(len(hist), len(seq)))
            hist += t
    say(f"chat_example: one pass {one:.10f}, one pass per round {sep:.10f}; masked {int((lab == IGNORE).sum())} of {len(lab)} tokens"
        f"  (check script on its own model: residual {ident['sft']['residual']:.1e})")
    assert abs(one - sep) < 1e-5

    # 3. self-instruct with a stub model that sometimes repeats itself: the filter rejects the repeats
    stock = iter(["Write a haiku about rain.", "List three uses of a paperclip.", "Write a haiku about rain today.",
                  "Explain recursion to a child.", "Translate 'good morning' into French.", "List three uses of a brick."] * 3)
    stub = lambda prompt: next(stock) if prompt.startswith("You are provided several") else "Input: (none)\nOutput: ..."
    seeds = [("Summarize this text in three sentences.", "Input: ...\nOutput: ..."),
             ("Classify the email as spam or not spam.", "Input: ...\nOutput: Spam")]
    pool = self_instruct(seeds, stub, rounds=18)
    added = [ins for ins, _ in pool[2:]]
    say(f"self_instruct: 18 rounds, pool grew from 2 to {len(pool)}; added {added}")
    assert len(pool) == 2 + 4 and "Write a haiku about rain today." not in added and "List three uses of a brick." not in added

    # 4. PGR and the KD objective: the KD gradient on the student's logits is lam * (Pr^s - Pr^w) per token
    say(f"pgr(0.60, 0.68, 0.70) = {pgr(0.60, 0.68, 0.70):.2f}")
    assert abs(pgr(0.60, 0.68, 0.70) - 0.8) < 1e-12
    s_log = torch.randn(1, 6, 32, requires_grad=True)
    w_log = torch.randn(1, 6, 32)
    lab = torch.tensor([[IGNORE, IGNORE, IGNORE, 4, 5, 6]])
    kd_only = kd_objective(s_log, w_log, lab, lam=1.0) - kd_objective(s_log, w_log, lab, lam=0.0)
    (g,) = torch.autograd.grad(kd_only, s_log)
    expect = (F.softmax(s_log.detach(), -1) - F.softmax(w_log, -1))[0, 2:5] / 3
    say(f"kd_objective: |grad - (Pr^s - Pr^w)/N|max = {float((g[0, 2:5] - expect).abs().max()):.1e}")
    assert float((g[0, 2:5] - expect).abs().max()) < 1e-6

    # 5. reward model + Bradley-Terry: (4.35)'s three forms agree; shifting every reward changes nothing; it learns
    ra, rb = torch.tensor(1.3), torch.tensor(-0.4)
    forms = [math.exp(1.3) / (math.exp(1.3) + math.exp(-0.4)), math.exp(1.7) / (math.exp(1.7) + 1), float(torch.sigmoid(ra - rb))]
    assert max(forms) - min(forms) < 1e-6 and abs(float(bradley_terry_loss(ra + 7, rb + 7) - bradley_terry_loss(ra, rb))) < 1e-6
    torch.manual_seed(1)
    rmodel = RewardModel(TinyLM())
    opt = torch.optim.Adam(rmodel.parameters(), lr=3e-3)
    def batch(n=64):                                    # preferred responses contain token 7 more often
        x = torch.randint(10, 32, (n, 4))
        ya, yb = torch.randint(10, 32, (n, 5)), torch.randint(10, 32, (n, 5))
        ya[:, torch.randint(0, 4, (1,))] = 7
        L = torch.full((n,), 10)
        return torch.cat([x, ya, torch.full((n, 1), 2)], 1), torch.cat([x, yb, torch.full((n, 1), 2)], 1), L
    for step in range(150):
        a, b, L = batch()
        loss = bradley_terry_loss(rmodel(a, L), rmodel(b, L))
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        a, b, L = batch(1000)
        acc = float((rmodel(a, L) > rmodel(b, L)).float().mean())
    say(f"reward model: (4.35) three forms agree ({forms[0]:.6f}); BT loss shift-invariant; held-out pairwise accuracy {acc:.3f} after 150 steps")
    assert acc > 0.95

    # 6. advantages: lam = 0 is the TD error (4.31), lam = 1 is reward-to-go - V (4.27)
    r = torch.tensor([[0.0, 0.0, 0.0, 1.5], [0.2, -0.1, 0.0, -0.7]])
    v = torch.tensor([[0.3, 0.5, 0.9, 1.2], [0.0, 0.1, -0.2, -0.4]])
    a0, _ = advantages(r, v, lam=0.0)
    a1, ret1 = advantages(r, v, lam=1.0)
    td = r + torch.cat([v[:, 1:], torch.zeros(2, 1)], 1) - v
    togo = r.flip(1).cumsum(1).flip(1)
    say(f"advantages: lam=0 row 1 {[round(float(z), 2) for z in a0[0]]} = TD errors; lam=1 row 1 {[round(float(z), 2) for z in a1[0]]} = 1.5 - V")
    assert torch.allclose(a0, td) and torch.allclose(a1, togo - v) and torch.allclose(ret1, togo)

    # 7. PPO: per-token gradient of the clipped loss w.r.t. the ratio, against the check's table (A = +-1, eps = 0.2)
    rows = {(x["A"], x["r"]): x["dppo"] for x in ident["clip"]["rows"]}
    for A in (1.0, -1.0):
        for rr in (0.5, 1.0, 1.5):
            lp_new = torch.tensor([[math.log(rr)]], requires_grad=True)
            loss = ppo_policy_loss(lp_new, torch.zeros(1, 1), torch.tensor([[A]]))
            (gl,) = torch.autograd.grad(loss, lp_new)
            d_obj_d_ratio = -float(gl) / rr                  # chain rule: d/dlogp = ratio * d/dratio
            assert abs(d_obj_d_ratio - rows[(A, rr)]) < 1e-6, (A, rr, d_obj_d_ratio)
    say("ppo_policy_loss: slope of the objective in the ratio matches checks/ch04a_identities.py block D at A = ±1, r = 0.5, 1, 1.5")
    lo, lr_ = torch.tensor([[-1.0, -2.0]]), torch.tensor([[-1.5, -1.0]])
    rew = rlhf_rewards(torch.tensor([0.8]), lo, lr_, beta=0.1)
    say(f"rlhf_rewards: beta 0.1, log-ratios {[float(z) for z in (lo - lr_)[0]]}, score 0.8 -> {[round(float(z), 3) for z in rew[0]]}")
    assert torch.allclose(rew, torch.tensor([[-0.05, 0.9]]))
    assert abs(float(value_loss(torch.tensor([[1.0, 2.0]]), torch.tensor([[0.0, 0.0]]))) - 1.25) < 1e-12

    # 8. GRPO: group advantages, k3 >= 0 and 0 at equality, and the loss runs with a mask
    adv = grpo_advantages(torch.tensor([[1.0, 0.0, 0.0, 1.0]]))
    say(f"grpo_advantages([1, 0, 0, 1]) = {[round(float(z), 3) for z in adv[0]]}, sum {float(adv.sum()):.1e}")
    assert abs(float(adv.sum())) < 1e-6 and abs(float(adv[0, 0]) - math.sqrt(3) / 2) < 1e-5
    lp = torch.log(torch.tensor([[0.5, 0.2, 0.9]]))
    k3 = k3_penalty(lp, torch.log(torch.tensor([[0.5, 0.4, 0.6]])))
    assert float(k3[0, 0]) == 0.0 and (k3[0, 1:] > 0).all()
    lp_new = lp.clone().requires_grad_(True)
    loss = grpo_loss(lp_new, lp, lp, torch.tensor([1.0]), torch.ones(1, 3))
    loss.backward()
    say(f"k3_penalty: {[round(float(z), 4) for z in k3[0]]}; grpo_loss at ratio 1 with A = 1: {float(loss.detach()):+.3f}, every token's log-prob pushed up")
    assert (lp_new.grad < 0).all()
    say("all examples ran and agree")
    return out


if __name__ == "__main__":
    main()
