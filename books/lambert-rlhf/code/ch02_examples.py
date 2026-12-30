#!/usr/bin/env python3
"""Chapter 2 implementation examples: the core of each historical method, in today's PyTorch.

    uv run --no-project --with numpy --with torch python books/lambert-rlhf/code/ch02_examples.py

The page's listings are the regions marked `# [region: name]` below, copied in by tools/listings.py,
so what you read on the page is what this file runs. main() checks every example against numbers
worked by hand on the page (Scenes 3 and 4) and against checks/ch02_toys.py.
"""
import math

import torch
import torch.nn.functional as F


# [region: pref_loss]
def segment_preference_loss(reward_model, seg_a, seg_b, mu, p_random=0.1):
    """Christiano et al. (2017): learn a reward predictor r_hat from a human's choice between two clips.

    seg_a, seg_b: (B, T, D) features of the T (observation, action) steps of each clip
    mu:           (B,) 1.0 if the human preferred clip a, 0.0 if clip b, 0.5 if judged equal
    """
    sum_a = reward_model(seg_a).squeeze(-1).sum(-1)     # (B,) S_a: predicted reward summed over clip a
    sum_b = reward_model(seg_b).squeeze(-1).sum(-1)     # (B,) S_b
    p_a = torch.sigmoid(sum_a - sum_b)                  # (B,) P(a > b) = exp S_a / (exp S_a + exp S_b)
    p_a = (1 - p_random) * p_a + p_random / 2           # the paper assumes a 10% chance of a random answer
    return -(mu * p_a.log() + (1 - mu) * (1 - p_a).log()).mean()
# [end]


# [region: best_of_four]
def best_of_k_loss(rewards, chosen):
    """Ziegler et al. (2019): a labeller picks the best of four samples for one prompt.

    rewards: (B, 4) reward-model scores r(x, y_i); chosen: (B,) index of the labeller's pick
    """
    return F.cross_entropy(rewards, chosen)   # mean of -log softmax(rewards)[chosen]
# [end]


# [region: kl_reward]
def kl_shaped_reward(scores, logprobs, ref_logprobs, completion_mask, beta):
    """Ziegler et al. (2019): R(x, y) = r(x, y) - beta * log( pi(y|x) / pi_ref(y|x) ).

    scores:                 (B,)   reward-model score of each completion
    logprobs, ref_logprobs: (B, L) per-token log-probs under the policy and the frozen reference
    completion_mask:        (B, L) 1 on completion tokens, 0 on prompt and padding
    """
    log_ratio = ((logprobs - ref_logprobs) * completion_mask).sum(-1)   # (B,) log pi(y|x) - log pi_ref(y|x)
    return scores - beta * log_ratio                                    # (B,) what PPO maximises
# [end]


# [region: adaptive_kl]
class AdaptiveKLController:
    """Ziegler et al. (2019): move beta so the measured KL approaches a target, a few percent per step."""

    def __init__(self, beta=0.1, target=6.0, k_beta=0.1):
        self.beta, self.target, self.k_beta = beta, target, k_beta

    def update(self, kl):
        error = min(max((kl - self.target) / self.target, -0.2), 0.2)   # proportional error, clipped
        self.beta *= 1 + self.k_beta * error                            # too much KL -> larger beta
        return self.beta
# [end]


# [region: best_of_n]
def best_of_n(scores):
    """Keep the highest-scoring of n samples per prompt. scores: (B, n) -> (B,) index of the kept sample."""
    return scores.argmax(-1)


def best_of_n_kl(n):
    """KL(best-of-n || reference) in nats when the score has no ties; an upper bound in general."""
    return math.log(n) - (n - 1) / n
# [end]


def kl_dial(beta, reward, pi_ref):
    """The optimum of E[r] - beta KL(pi || pi_ref) over one prompt's completions: pi_ref exp(r / beta) / Z."""
    p = torch.softmax(torch.log(pi_ref) + reward / beta, dim=0)
    return p, float((p * (p / pi_ref).log()).sum())


def main():
    torch.manual_seed(0)
    print("# Chapter 2 examples: hand-worked numbers from the page, recomputed")

    # Scene 3: clip a has predicted rewards [0.2, 0.5, -0.1, 0.4] (S_a = 1.0), clip b [0.1, -0.3, 0.2, 0.0] (S_b = 0.0);
    # the human prefers clip b (mu = 0). A "reward model" that returns its input lets us read gradients per step.
    ra = torch.tensor([[0.2, 0.5, -0.1, 0.4]], requires_grad=True)
    rb = torch.tensor([[0.1, -0.3, 0.2, 0.0]], requires_grad=True)
    ident = lambda x: x
    mu = torch.tensor([0.0])
    loss0 = segment_preference_loss(ident, ra, rb, mu, p_random=0.0)
    loss0.backward()
    p = torch.sigmoid(torch.tensor(1.0)).item()
    print(f"clip pair: P(a > b) = {p:.4f}; loss without the random-answer term {loss0.item():.4f}; "
          f"d loss / d r_hat on each step of a = {ra.grad[0, 0].item():+.4f}, of b = {rb.grad[0, 0].item():+.4f}")
    assert abs(p - 0.7311) < 1e-4 and abs(loss0.item() - 1.3133) < 1e-4
    assert torch.allclose(ra.grad, torch.full_like(ra, p)) and torch.allclose(rb.grad, torch.full_like(rb, -p))
    ra.grad = rb.grad = None
    loss1 = segment_preference_loss(ident, ra, rb, mu)
    loss1.backward()
    print(f"with the 10% random-answer term: P = {0.9 * p + 0.05:.4f}, loss {loss1.item():.4f}, gradient per step {ra.grad[0, 0].item():+.4f}")
    assert abs(loss1.item() - 1.2308) < 1e-4 and abs(ra.grad[0, 0].item() - 0.9 * p * (1 - p) / (1 - (0.9 * p + 0.05))) < 1e-6
    lr = 0.5
    new_a, new_b = (ra - lr * p).sum().item(), (rb + lr * p).sum().item()
    print(f"one step at lr {lr}: S_a {new_a:+.3f}, S_b {new_b:+.3f}, P(a > b) now {torch.sigmoid(torch.tensor(new_a - new_b)).item():.3f}")
    assert abs(torch.sigmoid(torch.tensor(new_a - new_b)).item() - 0.127) < 1e-3

    # A real reward predictor: an MLP on (B, T, D) features, trained on synthetic comparisons; it must learn to order clips.
    D, T = 6, 10
    w_true = torch.randn(D)
    rm = torch.nn.Sequential(torch.nn.Linear(D, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
    opt = torch.optim.Adam(rm.parameters(), lr=1e-2)
    for _ in range(300):
        a, b = torch.randn(2, 64, T, D)
        mu = ((a @ w_true).sum(-1) > (b @ w_true).sum(-1)).float()
        loss = segment_preference_loss(rm, a, b, mu)
        opt.zero_grad(); loss.backward(); opt.step()
    a, b = torch.randn(2, 2000, T, D)
    with torch.no_grad():
        agree = (((rm(a).sum((1, 2)) > rm(b).sum((1, 2))) == ((a @ w_true).sum(-1) > (b @ w_true).sum(-1))).float().mean().item())
    print(f"MLP reward predictor after 300 batches of 64 comparisons: orders {100 * agree:.1f}% of 2,000 held-out clip pairs correctly")
    assert agree > 0.9

    # Scene 4: four completions of one prompt.
    scores = torch.tensor([2.0, 1.5, 0.3, -0.5])
    logp = torch.tensor([-3.0, -4.0, -5.0, -7.0])
    ref = torch.tensor([-6.0, -4.2, -4.5, -7.0])
    # Spread each sequence log-prob over 3 tokens, add a padding token that the mask must ignore.
    lp_tok = torch.cat([logp[:, None].repeat(1, 3) / 3, torch.full((4, 1), -9.0)], 1)
    ref_tok = torch.cat([ref[:, None].repeat(1, 3) / 3, torch.full((4, 1), -1.0)], 1)
    mask = torch.tensor([[1, 1, 1, 0]] * 4).float()
    R = kl_shaped_reward(scores, lp_tok, ref_tok, mask, beta=0.5)
    print(f"KL-shaped reward, beta 0.5: {[round(v, 3) for v in R.tolist()]}")
    assert torch.allclose(R, torch.tensor([0.5, 1.4, 0.55, -0.5]), atol=1e-5)
    rw = scores.clone().requires_grad_(True)
    l4 = best_of_k_loss(rw[None], torch.tensor([1]))
    l4.backward()
    print(f"best-of-4 loss when the labeller picks y2: {l4.item():.4f}; gradient {[round(v, 3) for v in rw.grad.tolist()]}")
    assert abs(l4.item() - 1.1266) < 1e-4 and abs(rw.grad.sum().item()) < 1e-6

    # The adaptive controller on the page's KL dial (the "true reward" toy of checks/ch02_toys.py, part C).
    pi_ref = torch.tensor([0.30, 0.20, 0.15, 0.12, 0.10, 0.07, 0.05, 0.01])
    reward = torch.tensor([0.6, 1.0, 0.2, -0.3, 1.4, 0.4, -0.8, -1.0])
    _, kl01 = kl_dial(0.1, reward, pi_ref)
    assert abs(kl01 - 2.116) < 1e-3                    # the same number as the check script's log
    ctl = AdaptiveKLController(beta=0.1, target=0.5)
    hist = []
    for step in range(400):
        _, kl = kl_dial(ctl.beta, reward, pi_ref)       # here the policy reaches its optimum at once; in PPO it lags
        hist.append((step, ctl.beta, kl))
        ctl.update(kl)
    first = next(s for s, _, k in hist if abs(k - 0.5) < 0.01)
    print(f"adaptive KL from beta 0.1 (KL {hist[0][2]:.2f}) to target 0.5: within 0.01 nats after {first} updates, "
          f"beta {hist[first][1]:.3f}; after 400 updates beta {hist[-1][1]:.4f}, KL {hist[-1][2]:.4f}")
    assert abs(hist[-1][2] - 0.5) < 1e-3

    # Best-of-n with the page's toy reward model (checks/ch02_toys.py, part A), 4,000 prompts at n = 43.
    n, B = 43, 4000
    q, l = torch.randn(2, B, n)
    k = best_of_n(q + l)
    qk, lk = q.gather(1, k[:, None])[:, 0], l.gather(1, k[:, None])[:, 0]
    true = (qk + 0.5 * lk - 0.5 * lk ** 2)
    se = true.std().item() / math.sqrt(B)
    print(f"best-of-{n}: KL {best_of_n_kl(n):.2f} nats; true reward {true.mean().item():.3f} +- {se:.3f} (exact 0.818)")
    assert abs(true.mean().item() - 0.818) < 4 * se
    print("all examples ok")


if __name__ == "__main__":
    main()
