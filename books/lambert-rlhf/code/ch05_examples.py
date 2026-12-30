#!/usr/bin/env python3
"""Chapter 5 (Reward modeling) implementation examples: the code shown on the companion page, runnable.

    uv run --no-project --with numpy --with torch python books/lambert-rlhf/code/ch05_examples.py

The page's listings are the regions marked `# [region: name]` below, copied in by tools/listings.py, so what
you read on the page is what this file runs. The book's three model classes (pp. 43-49) are kept in the book's
shape; `TinyLM` stands in for `AutoModelForCausalLM` so that everything runs on a laptop CPU in seconds.
The self-test at the bottom (`main`) checks every example against a hand calculation and prints the numbers
the page quotes. Its log is data/ch05-examples-2026-11-29.txt.
"""
import itertools
import math
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------------- a stand-in LM
class TinyLM(nn.Module):
    """Stand-in for AutoModelForCausalLM: hidden state at t = MLP(mean of the real token embeddings up to t).

    It is causal (position t sees tokens <= t only) and ignores padding, which is all the reward-model classes
    below rely on. It returns `.hidden_states` like a Hugging Face model called with output_hidden_states=True.
    """

    def __init__(self, vocab=16, hidden_size=32):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.emb = nn.Embedding(vocab, hidden_size)
        self.mlp = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.Tanh(),
                                 nn.Linear(hidden_size, hidden_size))

    def forward(self, input_ids, attention_mask=None, output_hidden_states=True, return_dict=True):
        m = torch.ones_like(input_ids, dtype=torch.float) if attention_mask is None else attention_mask.float()
        e = self.emb(input_ids) * m[..., None]                            # (B, L, H), padding zeroed
        prefix_mean = e.cumsum(1) / m.cumsum(1).clamp(min=1)[..., None]   # (B, L, H), causal running mean
        return SimpleNamespace(hidden_states=(e, self.mlp(prefix_mean)))


# --------------------------------------------------------------------------------------------- 5.1 Bradley-Terry
# [region: bt_loss]
# rewards_chosen, rewards_rejected: (B,) one score per sequence, r(y_c | x) and r(y_r | x)
def bt_loss(rewards_chosen, rewards_rejected):
    """Eq. (17): -log sigma(r_c - r_r), averaged over the batch."""
    return -F.logsigmoid(rewards_chosen - rewards_rejected).mean()


def bt_loss_softplus(rewards_chosen, rewards_rejected):
    """Eq. (18): log(1 + exp(r_r - r_c)). The same number, written with softplus."""
    return F.softplus(rewards_rejected - rewards_chosen).mean()
# [end]


# [region: bt_model]
class BradleyTerryRewardModel(nn.Module):
    """The book's scalar reward model (p. 43): an LM plus a linear head on the last token."""

    def __init__(self, base_lm):
        super().__init__()
        self.lm = base_lm                                    # e.g. AutoModelForCausalLM
        self.head = nn.Linear(self.lm.config.hidden_size, 1)

    def _sequence_rep(self, hidden, attention_mask):
        # hidden: (B, L, H); attention_mask: (B, L), 1 = real token, 0 = padding
        lengths = attention_mask.sum(dim=1) - 1              # (B,) last real token
        batch_idx = torch.arange(hidden.size(0), device=hidden.device)   # (B,)
        return hidden[batch_idx, lengths]                    # (B, H), right padding only

    def forward(self, input_ids, attention_mask):
        outputs = self.lm(input_ids=input_ids, attention_mask=attention_mask,
                          output_hidden_states=True, return_dict=True)
        hidden = outputs.hidden_states[-1]                   # (B, L, H)
        seq_repr = self._sequence_rep(hidden, attention_mask)   # (B, H)
        return self.head(seq_repr).squeeze(-1)               # (B,) one reward each
# [end]


# [region: last_token]
def last_token_index(attention_mask):
    """Index of the last real token in each row, for right OR left padding.

    attention_mask.sum(1) - 1 is right only for right padding. Generation pads on
    the left, and a reward model scoring fresh samples then reads a middle token.
    """
    L = attention_mask.size(1)
    pos = torch.arange(L, device=attention_mask.device).expand_as(attention_mask)
    return (pos * attention_mask).argmax(dim=1)              # (B,) last position with 1
# [end]


# [region: bt_train]
def train_reward_model(model, pairs, steps=300, batch_size=32, lr=1e-2, seed=0):
    """Bradley-Terry training. pairs: list of (chosen_ids, rejected_ids) token lists."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    history = []
    for step in range(steps):
        idx = torch.randint(len(pairs), (batch_size,), generator=g)
        ids_c, mask_c = pad_right([pairs[i][0] for i in idx])     # (B, L_c)
        ids_r, mask_r = pad_right([pairs[i][1] for i in idx])     # (B, L_r)
        rewards_chosen = model(ids_c, mask_c)                     # (B,)
        rewards_rejected = model(ids_r, mask_r)                   # (B,)
        loss = bt_loss(rewards_chosen, rewards_rejected)
        opt.zero_grad()
        loss.backward()
        opt.step()
        margin = (rewards_chosen - rewards_rejected).detach()     # (B,)
        acc = (margin > 0).float().mean().item()
        history.append((loss.item(), acc, margin.mean().item()))
    return history                                   # (loss, accuracy, margin) per step
# [end]


def pad_right(seqs, pad_id=0):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return ids, mask


def pad_left(seqs, pad_id=0):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.tensor(s)
        mask[i, L - len(s):] = 1
    return ids, mask


# [region: heldout_eval]
def pairwise_eval(rewards_chosen, rewards_rejected):
    """Held-out preference accuracy with its standard error. Ties count as half right.

    rewards_chosen, rewards_rejected: (N,) scores of N held-out pairs.
    """
    margin = (rewards_chosen - rewards_rejected).float()         # (N,)
    correct = (margin > 0).float() + 0.5 * (margin == 0).float()  # (N,) 1, 0.5 or 0
    n = correct.numel()
    acc = correct.mean().item()
    se = correct.std().item() / math.sqrt(n)                     # ~ sqrt(acc(1-acc)/n)
    return {"n": n, "accuracy": acc, "se": se,
            "mean_margin": margin.mean().item(), "correct": correct}


def paired_difference(correct_a, correct_b):
    """Accuracy of A minus B on the SAME pairs, with the standard error of the gap."""
    d = correct_a - correct_b                                    # (N,) per-pair gaps
    return d.mean().item(), d.std().item() / math.sqrt(d.numel())
# [end]


# --------------------------------------------------------------------------------------------- 5.2 ORM
# [region: orm_model]
class OutcomeRewardModel(nn.Module):
    """The book's ORM (p. 46): one logit per token, trained toward the 0/1 outcome."""

    def __init__(self, base_lm):
        super().__init__()
        self.lm = base_lm
        self.head = nn.Linear(self.lm.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask=None, labels=None):
        # labels: (B, L), -100 on prompt tokens, the outcome on every completion token
        hidden = self.lm(input_ids=input_ids, attention_mask=attention_mask,
                         output_hidden_states=True).hidden_states[-1]   # (B, L, H)
        logits = self.head(hidden).squeeze(-1)               # (B, L) a logit per token
        if labels is None:
            return None, logits
        mask = labels != -100                                # (B, L) completion only
        loss = F.binary_cross_entropy_with_logits(           # eq. (19)
            logits[mask], labels[mask].float())
        return loss, logits
# [end]


# [region: orm_aggregate]
def aggregate_orm(p, how="mean", m=3, tau=0.5):
    """Pool per-token correctness probabilities p: (T,) into one score (p. 51)."""
    if how == "mean":
        return p.mean()
    if how == "min":                                         # tail risk
        return p.min()
    if how == "product":                                     # = exp(sum log p_t)
        return torch.exp(torch.log(p).sum())
    if how == "last_m":
        return p[-m:].mean()
    if how == "flag":                                        # 1 if any p_t < tau
        return (p < tau).any().float()
    raise ValueError(how)


def orm_sequence_prob(logits):
    """Eq. (20): sigma of the MEAN logit, not the mean of the probabilities."""
    return torch.sigmoid(logits.mean())
# [end]


# --------------------------------------------------------------------------------------------- 5.3 PRM
# [region: prm_labels]
def prm_labels(steps_ids, step_labels, separator_ids):
    """TRL-style packing (p. 48): each step's grade sits on its separator's last token.

    steps_ids: one token list per step; step_labels: -1, 0 or +1 per step.
    Returns flat input_ids and labels, -100 everywhere but the step boundaries.
    """
    to_class = {-1: 0, 0: 1, 1: 2}                           # the book's map, p. 49
    input_ids, labels = [], []
    for ids, lab in zip(steps_ids, step_labels):
        step = ids + separator_ids
        input_ids += step
        labels += [-100] * (len(step) - 1) + [to_class[lab]]
    return input_ids, labels
# [end]


# [region: prm_model]
class ProcessRewardModel(nn.Module):
    """The book's PRM (p. 49): a 3-class head on every token, trained at step ends."""

    def __init__(self, base_lm, num_classes=3):
        super().__init__()
        self.lm = base_lm
        self.head = nn.Linear(self.lm.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask=None, labels=None):
        hidden = self.lm(input_ids=input_ids, attention_mask=attention_mask,
                         output_hidden_states=True).hidden_states[-1]   # (B, L, H)
        logits = self.head(hidden)                           # (B, L, 3)
        if labels is None:
            return None, logits
        mask = labels != -100                                # (B, L) boundaries only
        loss = F.cross_entropy(logits[mask], labels[mask])   # (n, 3) against (n,)
        return loss, logits
# [end]


# --------------------------------------------------------------------------------------------- 5.5 variants
# [region: margin_loss]
def margin_loss(rewards_chosen, rewards_rejected, margin):
    """Eq. (22), Llama 2: the chosen score must lead by `margin` before the loss eases.

    margin: (B,), e.g. the gap in 1-5 ratings, so ratings 5 and 2 give margin 3.
    """
    return -F.logsigmoid(rewards_chosen - rewards_rejected - margin).mean()
# [end]


# [region: grouped_pairs]
def grouped_bt_loss(scores_per_prompt, rankings):
    """Eq. (23), InstructGPT: average a prompt's C(K, 2) pairs, so each prompt counts once.

    scores_per_prompt: list of (K_i,) reward tensors; rankings: index lists, best first.
    """
    per_prompt = []
    for r, order in zip(scores_per_prompt, rankings):
        pairs = list(itertools.combinations(order, 2))       # (better, worse) pairs
        better = torch.tensor([a for a, _ in pairs])
        worse = torch.tensor([b for _, b in pairs])
        per_prompt.append(-F.logsigmoid(r[better] - r[worse]).mean())   # 1 / C(K, 2)
    return torch.stack(per_prompt).mean()                    # every prompt weight 1
# [end]


# [region: plackett_luce]
def plackett_luce_nll(scores, ranking):
    """Eq. (24), Starling: -log P(ranking). Pick the best of the rest, remove it, repeat.

    scores: (K,) rewards; ranking: indices, most preferred first.
    """
    r = scores[torch.tensor(ranking)]                        # (K,) in ranked order
    # stage k: log-softmax over the items still in the pool, at the item chosen
    tail_lse = torch.logcumsumexp(r.flip(0), dim=0).flip(0)  # (K,) logsumexp of r[k:]
    return -(r - tail_lse).sum()
# [end]


# --------------------------------------------------------------------------------------------- 5.6 LLM judge
# [region: judge]
JUDGE_TEMPLATE = (
    "[System]\nPlease act as an impartial judge and evaluate the quality of the "
    "responses provided by two AI assistants to the user question displayed below. "
    "... Output your final verdict by strictly following this format: \"[[A]]\" if "
    "assistant A is better, \"[[B]]\" if assistant B is better, and \"[[C]]\" for a tie.\n"
    "[User Question]\n{question}\n"
    "[The Start of Assistant A's Answer]\n{answer_a}\n[The End of Assistant A's Answer]\n"
    "[The Start of Assistant B's Answer]\n{answer_b}\n[The End of Assistant B's Answer]"
)


def parse_verdict(text):
    """The last [[A]], [[B]] or [[C]] in the judge's reply; None if it never commits."""
    pos, v = max((text.rfind(f"[[{v}]]"), v) for v in "ABC")
    return v if pos >= 0 else None


def judge_pair(llm, question, y1, y2):
    """Ask twice with the answers swapped. Agreeing verdicts win; anything else ties.

    llm(prompt) -> str is any chat model at temperature 0.
    Returns +1 if y1 wins, -1 if y2 wins, 0 for a tie.
    """
    ask = lambda a, b: parse_verdict(llm(JUDGE_TEMPLATE.format(
        question=question, answer_a=a, answer_b=b)))
    s1 = {"A": 1, "B": -1}.get(ask(y1, y2), 0)               # y1 shown as A
    s2 = {"A": -1, "B": 1}.get(ask(y2, y1), 0)               # y1 shown as B
    return s1 if s1 == s2 else 0
# [end]


# --------------------------------------------------------------------------------------------- self-test
def toy_preferences(n, seed, noise_free=False):
    """Token sequences over a 16-word vocabulary. True reward = 12 x (share of token 3 - share of token 5).

    Labels follow the Bradley-Terry model itself: y1 is chosen with probability sigma(r*(y1) - r*(y2)).
    Also returns the best accuracy any model can reach on these labels, E[max(p, 1 - p)].
    """
    g = torch.Generator().manual_seed(seed)

    def sample():
        L = int(torch.randint(5, 11, (1,), generator=g))
        return torch.randint(1, 16, (L,), generator=g).tolist()

    def r_star(s):
        return 12.0 * (s.count(3) - s.count(5)) / len(s)

    pairs, ceiling = [], 0.0
    for _ in range(n):
        a, b = sample(), sample()
        p = 1 / (1 + math.exp(-(r_star(a) - r_star(b))))
        a_wins = p > 0.5 if noise_free else float(torch.rand(1, generator=g)) < p
        pairs.append((a, b) if a_wins else (b, a))
        ceiling += max(p, 1 - p)
    return pairs, ceiling / n


def main():
    torch.manual_seed(0)
    print("# Chapter 5 examples: self-test (CPU, seconds)")

    # 1. Eq. (17) and eq. (18) are one function; only the difference of the scores matters.
    d = torch.linspace(-20, 20, 4001, dtype=torch.float64)
    a, b = -F.logsigmoid(d), F.softplus(-d)
    print(f"eq17 vs eq18 over delta in [-20, 20]: max |diff| = {float((a - b).abs().max()):.1e}")
    assert float((a - b).abs().max()) < 1e-12
    rc, rr = torch.tensor([1.2]), torch.tensor([0.4])
    l0, l1 = bt_loss(rc, rr).item(), bt_loss(rc + 3.0, rr + 3.0).item()
    print(f"r_c = 1.2, r_r = 0.4: P = sigma(0.8) = {torch.sigmoid(torch.tensor(0.8)).item():.4f}, loss = {l0:.4f}; "
          f"both shifted by +3: loss = {l1:.4f}")
    assert abs(l0 - l1) < 1e-6 and abs(l0 - math.log(1 + math.exp(-0.8))) < 1e-6
    assert abs(bt_loss_softplus(rc, rr).item() - l0) < 1e-6
    rc.requires_grad_(True)
    bt_loss(rc, rr).backward()
    print(f"d loss / d r_c = {rc.grad.item():.4f} = -(1 - sigma(0.8)) = {-(1 - torch.sigmoid(torch.tensor(0.8))).item():.4f}")

    # 2. The book's model picks the last real token with right padding, and the wrong one with left padding.
    torch.manual_seed(1)
    rm = BradleyTerryRewardModel(TinyLM())
    seqs = [[4, 7, 3, 9, 2], [8, 3]]
    ids_r, mask_r = pad_right(seqs)
    ids_l, mask_l = pad_left(seqs)
    with torch.no_grad():
        alone = torch.stack([rm(*pad_right([s])) for s in seqs]).squeeze(-1)
        right = rm(ids_r, mask_r)
        left_book = rm(ids_l, mask_l)
        idx_book = mask_l.sum(1) - 1
        idx_fix = last_token_index(mask_l)
        hidden = rm.lm(input_ids=ids_l, attention_mask=mask_l).hidden_states[-1]
        left_fixed = rm.head(hidden[torch.arange(2), idx_fix]).squeeze(-1)
    print(f"right padding: rewards {[round(v, 4) for v in right.tolist()]} = each sequence alone {[round(v, 4) for v in alone.tolist()]}")
    print(f"left padding, mask.sum(1) - 1 reads positions {idx_book.tolist()} (last real tokens are at {idx_fix.tolist()}): "
          f"rewards {[round(v, 4) for v in left_book.tolist()]}")
    print(f"left padding with last_token_index: rewards {[round(v, 4) for v in left_fixed.tolist()]}")
    assert torch.allclose(right, alone, atol=1e-6) and torch.allclose(left_fixed, alone, atol=1e-6)
    assert idx_fix.tolist() == [4, 4] and idx_book.tolist() == [4, 1] and not torch.allclose(left_book, alone)
    assert last_token_index(mask_r).tolist() == (mask_r.sum(1) - 1).tolist()

    # 3. Train the book's model on a toy preference task, then a 200-pair held-out eval.
    train, _ = toy_preferences(4000, seed=10)
    test, ceiling = toy_preferences(200, seed=11)
    torch.manual_seed(2)
    rm = BradleyTerryRewardModel(TinyLM())
    hist = train_reward_model(rm, train, steps=300)
    with torch.no_grad():
        ic, mc = pad_right([c for c, _ in test])
        ir, mr = pad_right([r for _, r in test])
        ev = pairwise_eval(rm(ic, mc), rm(ir, mr))
    first, last = hist[:20], hist[-20:]
    mean = lambda h, k: sum(x[k] for x in h) / len(h)
    print(f"toy BT training, 300 steps of 32 pairs: train loss {mean(first, 0):.3f} -> {mean(last, 0):.3f}, "
          f"margin {mean(first, 2):.3f} -> {mean(last, 2):.3f}")
    print(f"held-out eval on 200 pairs: accuracy {ev['accuracy']:.3f} +- {ev['se']:.3f}; "
          f"the noisy labels cap any model at E[max(p, 1-p)] = {ceiling:.3f}")
    assert ev["accuracy"] > 0.6 and ev["accuracy"] < ceiling + 3 * ev["se"]
    rand = BradleyTerryRewardModel(TinyLM())
    with torch.no_grad():
        ev0 = pairwise_eval(rand(ic, mc), rand(ir, mr))
    diff, se = paired_difference(ev["correct"], ev0["correct"])
    print(f"untrained model on the same pairs: {ev0['accuracy']:.3f}; trained minus untrained = {diff:.3f} +- {se:.3f}")

    # 4. ORM: eq. (19) by hand, and eq. (20) against the mean of the probabilities (fig. 16 numbers).
    p16 = torch.tensor([0.92, 0.88, 0.95, 0.99, 0.97, 0.94], dtype=torch.float64)
    w16 = torch.log(p16 / (1 - p16))
    print(f"fig. 16 probabilities: mean = {p16.mean().item():.4f}; logits {[round(v, 2) for v in w16.tolist()]}; "
          f"eq. 20 sigma(mean logit) = {orm_sequence_prob(w16).item():.4f}")
    print("aggregations of the fig. 16 tokens: " + ", ".join(
        f"{h} {aggregate_orm(p16, h).item():.4f}" for h in ["mean", "min", "product", "last_m"]))
    torch.manual_seed(3)
    orm = OutcomeRewardModel(TinyLM())
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 9, 9, 10, 0, 0]])
    att = torch.tensor([[1] * 8, [1] * 6 + [0, 0]])
    labels = torch.tensor([[-100, -100, -100, 1, 1, 1, 1, 1], [-100, -100, -100, 0, 0, 0, -100, -100]])
    loss, logits = orm(ids, att, labels)
    p = torch.sigmoid(logits)
    by_hand = -torch.cat([torch.log(p[0, 3:]), torch.log(1 - p[1, 3:6])]).mean()
    print(f"ORM loss {loss.item():.6f} = BCE written out by hand {by_hand.item():.6f} (8 completion tokens)")
    assert abs(loss.item() - by_hand.item()) < 1e-6

    # 5. PRM: labels land on the separator, CE at the boundaries only.
    steps = [[11, 12, 13], [14, 15], [16]]
    sep = [99, 98]                                                         # e.g. the two tokens of "\n\n"
    flat, lab = prm_labels(steps, [1, 0, -1], sep)
    print(f"PRM packing: ids {flat}\n             labels {lab}")
    assert lab == [-100] * 4 + [2] + [-100] * 3 + [1] + [-100] * 2 + [0]
    torch.manual_seed(4)
    prm = ProcessRewardModel(TinyLM(vocab=100))
    loss, logits = prm(torch.tensor([flat]), torch.ones(1, len(flat), dtype=torch.long), torch.tensor([lab]))
    at = [i for i, v in enumerate(lab) if v != -100]
    by_hand = -torch.stack([torch.log_softmax(logits[0, i], -1)[lab[i]] for i in at]).mean()
    print(f"PRM loss {loss.item():.6f} = mean CE at the {len(at)} boundaries {by_hand.item():.6f}")
    assert abs(loss.item() - by_hand.item()) < 1e-6

    # 6. Margin loss (5 vs 2 -> m = 3), grouped pairs (eq. 23), Plackett-Luce (eq. 24).
    zero = torch.tensor([0.0])
    print(f"margin loss at r_c - r_r = 2: m = 0 -> {margin_loss(torch.tensor([2.0]), zero, zero).item():.4f}, "
          f"m = 3 -> {margin_loss(torch.tensor([2.0]), zero, torch.tensor([3.0])).item():.4f}")
    r4, r9 = torch.randn(4), torch.randn(9)
    g = grouped_bt_loss([r4, r9], [list(range(4)), list(range(9))])
    flat_pairs = [(r4, p) for p in itertools.combinations(range(4), 2)] + [(r9, p) for p in itertools.combinations(range(9), 2)]
    naive = torch.stack([-F.logsigmoid(r[a] - r[b]) for r, (a, b) in flat_pairs]).mean()
    print(f"K = 4 and K = 9 prompts: {math.comb(4, 2)} and {math.comb(9, 2)} pairs; naive shuffling weights the "
          f"second prompt {math.comb(9, 2) / math.comb(4, 2):.0f}x; grouped loss {g.item():.4f}, naive {naive.item():.4f}")
    s = torch.tensor([2.0, 1.0, 0.5, -1.0], dtype=torch.float64)
    total = sum(math.exp(-plackett_luce_nll(s, list(perm)).item()) for perm in itertools.permutations(range(4)))
    print(f"Plackett-Luce, scores {s.tolist()}: P(ranking 0>1>2>3) = {math.exp(-plackett_luce_nll(s, [0, 1, 2, 3]).item()):.4f}; "
          f"sum over all 24 rankings = {total:.12f}")
    assert abs(total - 1) < 1e-12
    k2 = plackett_luce_nll(s[:2], [0, 1]).item()
    print(f"K = 2: -log P = {k2:.6f} = Bradley-Terry loss {bt_loss(s[:1], s[1:2]).item():.6f}")
    assert abs(k2 - bt_loss(s[:1], s[1:2]).item()) < 1e-12

    # 7. A judge that always says [[A]] is caught by the swap.
    biased = lambda prompt: "Assistant A is more detailed. [[A]]"
    fair = lambda prompt: "[[A]]" if prompt.index("good answer") < prompt.index("weak answer") else "[[B]]"
    print(f"judge_pair: always-[[A]] judge -> {judge_pair(biased, 'q', 'good answer', 'weak answer')} (tie), "
          f"consistent judge -> {judge_pair(fair, 'q', 'good answer', 'weak answer')}, "
          f"swapped inputs -> {judge_pair(fair, 'q', 'weak answer', 'good answer')}")
    assert judge_pair(biased, "q", "x", "y") == 0 and judge_pair(fair, "q", "good answer", "weak answer") == 1
    print("all checks passed")


if __name__ == "__main__":
    main()
