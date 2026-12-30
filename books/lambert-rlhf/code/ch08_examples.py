#!/usr/bin/env python3
"""Chapter 8 (Direct alignment algorithms) implementation examples: the code shown on the companion page, runnable.

    uv run --no-project --with numpy --with torch python books/lambert-rlhf/code/ch08_examples.py

The page's listings are the regions marked `# [region: name]` below, copied in by tools/listings.py, so what you
read on the page is what this file runs. The book prints one listing for this chapter (p. 121): the DPO loss from
four tensors of sequence log-probabilities. The regions around it supply what that listing assumes (how the four
tensors are made, a training step, the cached reference) and the variant losses of Section 8.2. `TinyLM` stands in
for `AutoModelForCausalLM` so that everything runs on a laptop CPU in a few seconds. The self-test (`main`) checks
every example against a hand calculation or a second route and prints the numbers the page quotes. Its log is
data/ch08-examples-2026-11-29.txt.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------------- a stand-in LM
class TinyLM(nn.Module):
    """Stand-in for AutoModelForCausalLM: embedding -> GRU -> vocabulary logits. Causal, returns `.logits`."""

    def __init__(self, vocab=12, hidden=32):
        super().__init__()
        self.emb, self.rnn, self.head = nn.Embedding(vocab, hidden), nn.GRU(hidden, hidden, batch_first=True), nn.Linear(hidden, vocab)

    def forward(self, input_ids, attention_mask=None):
        h, _ = self.rnn(self.emb(input_ids))
        return type("Out", (), {"logits": self.head(h)})


# [region: seq_logps]
def sequence_logps(model, input_ids, completion_mask):
    """Sum of log pi(token | everything before it) over the completion tokens of each sequence.

    input_ids:        (B, L)  prompt + completion + padding
    completion_mask:  (B, L)  1 on completion tokens, 0 on prompt and padding
    returns:          (B,)    log pi(y | x), the number the DPO listing calls *_logps
    """
    logits = model(input_ids).logits[:, :-1, :]                       # (B, L-1, V) position t predicts token t+1
    labels = input_ids[:, 1:]                                         # (B, L-1)
    mask = completion_mask[:, 1:].float()                             # (B, L-1)
    per_token_logps = torch.gather(logits.log_softmax(-1), 2, labels.unsqueeze(-1)).squeeze(-1)   # (B, L-1)
    return (per_token_logps * mask).sum(-1)                           # (B,) prompt and padding contribute 0
# [end]


# [region: dpo_loss]
def dpo_loss(policy_chosen_logps, policy_rejected_logps,
             reference_chosen_logps, reference_rejected_logps, beta=0.1):
    """The book's listing (p. 121) as a function. Every argument is (B,): one summed log-prob per completion."""
    # Log-probability gaps for the policy and the frozen reference model
    pi_logratios = policy_chosen_logps - policy_rejected_logps        # (B,)
    ref_logratios = reference_chosen_logps - reference_rejected_logps  # (B,)

    # Difference of log-ratios: positive when the policy has shifted toward the chosen completion
    logits = pi_logratios - ref_logratios                             # (B,)

    # DPO loss (eq. 94): negative log-sigmoid widens the gap between chosen and rejected
    losses = -F.logsigmoid(beta * logits)                             # (B,)

    # Implicit rewards (eq. 95, without the beta log Z(x) that cancels): for logging only
    chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps).detach()
    rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps).detach()
    return losses, chosen_rewards, rejected_rewards
# [end]


# [region: dpo_step]
def dpo_step(policy, reference, optimizer, batch, beta=0.1):
    """One DPO update. batch holds chosen and rejected sequences, (B, L) each, and their completion masks."""
    ids = torch.cat([batch["chosen_ids"], batch["rejected_ids"]])        # (2B, L) one forward pass for both
    mask = torch.cat([batch["chosen_mask"], batch["rejected_mask"]])     # (2B, L)
    B = batch["chosen_ids"].shape[0]

    policy_logps = sequence_logps(policy, ids, mask)                     # (2B,) with gradient
    with torch.no_grad():                                                # the reference is frozen
        reference_logps = sequence_logps(reference, ids, mask)           # (2B,)

    losses, chosen_rewards, rejected_rewards = dpo_loss(
        policy_logps[:B], policy_logps[B:], reference_logps[:B], reference_logps[B:], beta)
    optimizer.zero_grad()
    losses.mean().backward()
    optimizer.step()
    return {"loss": losses.mean().item(),
            "accuracy": (chosen_rewards > rejected_rewards).float().mean().item(),   # what trainers log
            "margins": (chosen_rewards - rejected_rewards).mean().item(),
            "chosen_rewards": chosen_rewards.mean().item(), "rejected_rewards": rejected_rewards.mean().item()}
# [end]


# [region: ref_cache]
@torch.no_grad()
def cache_reference_logps(reference, dataset):
    """Section 8.3: score every pair with the reference once, before training, then free the reference.

    dataset: list of batches as in dpo_step. Returns one (B,) tensor pair per batch, a few bytes per example.
    """
    cache = []
    for batch in dataset:
        cache.append((sequence_logps(reference, batch["chosen_ids"], batch["chosen_mask"]),
                      sequence_logps(reference, batch["rejected_ids"], batch["rejected_mask"])))
    return cache          # training now calls dpo_loss(..., *cache[i]) and never loads the reference
# [end]


# [region: variants]
def ipo_loss(pi_logratios, ref_logratios, beta=0.1):
    """IPO (Azar et al., 2023): regress the log-ratio gap onto the fixed target 1 / (2 beta)."""
    h = pi_logratios - ref_logratios                                  # (B,)
    return (h - 1 / (2 * beta)) ** 2


def cdpo_loss(pi_logratios, ref_logratios, beta=0.1, eps=0.1):
    """Conservative DPO: assume a fraction eps of the labels are flipped (label smoothing)."""
    h = beta * (pi_logratios - ref_logratios)
    return -(1 - eps) * F.logsigmoid(h) - eps * F.logsigmoid(-h)


def simpo_loss(avg_chosen_logps, avg_rejected_logps, beta=2.0, gamma=0.5):
    """SimPO (Meng et al., 2024): per-token average log-probs, no reference model, a target margin.

    gamma here is the gamma/beta ratio, as in the companion code's config, so the shift inside is beta * gamma.
    """
    return -F.logsigmoid(beta * (avg_chosen_logps - avg_rejected_logps - gamma))


def orpo_loss(avg_chosen_logps, avg_rejected_logps, chosen_nll, lam=0.1):
    """ORPO (Hong et al., 2024): SFT loss on the chosen completion plus a log-odds-ratio penalty. No reference.

    odds(y) = p / (1 - p) with p = exp(average token log-prob); log(1 - p) is computed as log(-expm1(log p)).
    """
    log_odds = (avg_chosen_logps - avg_rejected_logps) - (
        torch.log(-torch.expm1(avg_chosen_logps)) - torch.log(-torch.expm1(avg_rejected_logps)))
    return chosen_nll - lam * F.logsigmoid(log_odds)
# [end]


# ------------------------------------------------------------------------------------------------ self-test
def make_pairs(n, gen, L=8, vocab=12, good=3):
    """Synthetic preference pairs: 3 prompt tokens, then 5 completion tokens. Chosen completions contain the
    'good' token more often than rejected ones. Padding is not needed: every sequence has length L."""
    batch = {k: [] for k in ("chosen_ids", "rejected_ids", "chosen_mask", "rejected_mask")}
    for _ in range(n):
        prompt = torch.randint(4, vocab, (3,), generator=gen)
        a = torch.randint(4, vocab, (L - 3,), generator=gen)
        b = a.clone()
        a[torch.randint(0, L - 3, (2,), generator=gen)] = good           # chosen: the good token twice
        mask = torch.tensor([0, 0, 0] + [1] * (L - 3))
        batch["chosen_ids"].append(torch.cat([prompt, a]))
        batch["rejected_ids"].append(torch.cat([prompt, b]))
        batch["chosen_mask"].append(mask)
        batch["rejected_mask"].append(mask)
    return {k: torch.stack(v) for k, v in batch.items()}


def main():
    torch.manual_seed(0)
    print("# Chapter 8 examples (PyTorch", torch.__version__ + ")")

    # 1. The listing on the batch of three pairs that Scene 7 animates. Hand values on the page.
    pc, pr = torch.tensor([-12.0, -20.5, -8.0]), torch.tensor([-14.0, -19.0, -9.5])
    rc, rr = torch.tensor([-12.5, -20.0, -8.4]), torch.tensor([-13.0, -18.0, -9.0])
    losses, cr, rj = dpo_loss(pc, pr, rc, rr, beta=0.1)
    hand_h = [1.5, 0.5, 0.9]                                          # (pc - pr) - (rc - rr), by hand
    hand = [math.log1p(math.exp(-0.1 * h)) for h in hand_h]
    assert torch.allclose(losses, torch.tensor(hand), atol=1e-6), losses
    assert torch.allclose(cr, torch.tensor([0.05, -0.05, 0.04]), atol=1e-6) and torch.allclose(rj, torch.tensor([-0.10, -0.10, -0.05]), atol=1e-6)
    print(f"listing on 3 pairs: logits {hand_h}, losses {[round(v, 4) for v in losses.tolist()]}, mean {losses.mean():.4f}")
    print(f"  chosen_rewards {[round(v, 3) for v in cr.tolist()]}  rejected_rewards {[round(v, 3) for v in rj.tolist()]}  "
          f"accuracy {(cr > rj).float().mean():.3f}")
    assert abs(dpo_loss(pc, pc, pc, pc)[0][0].item() - math.log(2)) < 1e-6           # policy = reference: loss is log 2
    print(f"policy = reference: loss = log 2 = {math.log(2):.4f} for every pair")

    # 2. Gradient of the loss (eq. 123) against autograd, on a TinyLM and one pair.
    model = TinyLM()
    gen = torch.Generator().manual_seed(1)
    data = make_pairs(4, gen)
    ref = TinyLM(); ref.load_state_dict(model.state_dict())
    with torch.no_grad():                                             # move the policy off the reference first
        for p in model.parameters():
            p.add_(0.3 * torch.randn_like(p))
    beta = 0.5
    c, r = data["chosen_ids"][:1], data["rejected_ids"][:1]
    m = data["chosen_mask"][:1]
    with torch.no_grad():
        u = beta * ((sequence_logps(model, c, m) - sequence_logps(ref, c, m)) - (sequence_logps(model, r, m) - sequence_logps(ref, r, m)))
    model.zero_grad(); dpo_loss(sequence_logps(model, c, m), sequence_logps(model, r, m), sequence_logps(ref, c, m).detach(),
                                sequence_logps(ref, r, m).detach(), beta)[0].sum().backward()
    auto = torch.cat([p.grad.flatten() for p in model.parameters()])
    model.zero_grad(); sequence_logps(model, c, m).sum().backward(); gc = torch.cat([p.grad.flatten() for p in model.parameters()])
    model.zero_grad(); sequence_logps(model, r, m).sum().backward(); gr = torch.cat([p.grad.flatten() for p in model.parameters()])
    eq123 = -beta * torch.sigmoid(-u) * (gc - gr)                     # -beta sigma(r_hat_r - r_hat_c) [grad log pi(y_c) - grad log pi(y_r)]
    err = (auto - eq123).abs().max().item()
    assert err < 1e-6, err
    print(f"eq. 123 against autograd on {auto.numel()} TinyLM weights: max |difference| {err:.1e}, weight w = sigma(-u) = {torch.sigmoid(-u).item():.4f}")

    # 3. Shared prefix: tokens that chosen and rejected share before their first difference add nothing to the margin.
    ids_c = torch.tensor([[5, 6, 7, 8, 9, 10, 3, 4]]); ids_r = torch.tensor([[5, 6, 7, 8, 9, 10, 11, 4]])
    mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]])
    with torch.no_grad():
        def per_tok(mod, ids):
            lp = mod(ids).logits[:, :-1].log_softmax(-1)
            return torch.gather(lp, 2, ids[:, 1:, None]).squeeze(-1)[0] * mask[0, 1:]
        contrib = (per_tok(model, ids_c) - per_tok(ref, ids_c)) - (per_tok(model, ids_r) - per_tok(ref, ids_r))
    assert contrib[:5].abs().max() == 0 and contrib[5:].abs().min() > 0
    print(f"shared prefix: per-token contributions to the margin {[round(v, 3) for v in contrib.tolist()]} (zero until the first different token)")

    # 4. A short DPO run on synthetic pairs, with the reference cached. Train/held-out accuracy and the two log-probs.
    torch.manual_seed(0)
    policy, reference = TinyLM(), TinyLM()
    reference.load_state_dict(policy.state_dict())
    train = [make_pairs(32, gen) for _ in range(8)]
    held = make_pairs(256, gen)
    cache = cache_reference_logps(reference, train)
    opt = torch.optim.Adam(policy.parameters(), lr=3e-3)
    first = None
    for epoch in range(6):
        for i, batch in enumerate(train):
            out = dpo_step(policy, reference, opt, batch, beta=0.1)
            if first is None:
                first = out
            with torch.no_grad():                                     # the cache gives the same reference numbers
                live = sequence_logps(reference, batch["chosen_ids"], batch["chosen_mask"])
                assert torch.equal(live, cache[i][0])
    with torch.no_grad():
        hc = sequence_logps(policy, held["chosen_ids"], held["chosen_mask"]) - sequence_logps(reference, held["chosen_ids"], held["chosen_mask"])
        hr = sequence_logps(policy, held["rejected_ids"], held["rejected_mask"]) - sequence_logps(reference, held["rejected_ids"], held["rejected_mask"])
    acc = (hc > hr).float().mean().item()
    assert abs(first["loss"] - math.log(2)) < 1e-5 and acc > 0.85, (first, acc)
    print(f"TinyLM DPO, 48 steps: first loss {first['loss']:.4f} (log 2), last train accuracy {out['accuracy']:.2f}, "
          f"held-out accuracy {acc:.3f}; held-out mean change in log-prob: chosen {hc.mean():+.2f}, rejected {hr.mean():+.2f}")

    # 5. Variant losses at margin 0 and their slopes, against hand values.
    z = torch.zeros(1, requires_grad=True)
    assert abs(ipo_loss(z, torch.zeros(1), 0.1).item() - 25.0) < 1e-6                   # (0 - 1/(2*0.1))^2 = 25
    assert abs(cdpo_loss(z, torch.zeros(1)).item() - math.log(2)) < 1e-6
    assert abs(simpo_loss(torch.tensor([-1.0]), torch.tensor([-1.0])).item() - math.log1p(math.e)) < 1e-6   # -log sigma(-1)
    o = orpo_loss(torch.tensor([-0.5]), torch.tensor([-0.5]), torch.tensor([0.5]), lam=0.1).item()
    assert abs(o - (0.5 + 0.1 * math.log(2))) < 1e-6
    print(f"variants at margin 0: IPO 25.0 (= (1/(2 beta))^2 at beta 0.1), cDPO {math.log(2):.4f}, SimPO {math.log1p(math.e):.4f} "
          f"(= -log sigma(-beta gamma) = -log sigma(-1)), ORPO {o:.4f} (= NLL 0.5 + 0.1 log 2)")
    print("all checks passed")


if __name__ == "__main__":
    main()
