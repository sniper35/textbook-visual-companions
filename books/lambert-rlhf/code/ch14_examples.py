#!/usr/bin/env python3
"""Chapter 14 (Over-optimization) implementation examples: the code shown on the companion page, runnable.

    python3 books/lambert-rlhf/code/ch14_examples.py                     # numpy examples + self-test
    uv run --no-project --with numpy --with torch python books/lambert-rlhf/code/ch14_examples.py   # also PyTorch

The chapter has no listing of its own. What a practitioner writes for it is instrumentation and mitigation:
measure how far the policy has moved (KL from log-probs), watch a held-out reward model, fit the over-optimisation
curve to predict where gold reward peaks, and aggregate an ensemble of reward models conservatively. The page's
listings are the regions marked `# [region: name]`, copied in by tools/listings.py. Numbers checked here come from
checks/ch14_overopt.py (data/ch14-results.json) or from exact computation.
"""
import json
import math
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "data" / "ch14-results.json"


# [region: bon_kl]
def bon_kl_exact(scores):
    """KL(best-of-N || pi_ref) for pi_ref uniform over a pool of M completions with distinct scores.

    Completion of rank i (1 = worst) is chosen by best-of-N with probability (i/M)^N - ((i-1)/M)^N.
    Returns a function N -> KL in nats.
    """
    M = len(scores)
    i = np.arange(1, M + 1)                          # ranks: only the order of scores matters

    def kl(N):
        p = (i / M) ** N - ((i - 1) / M) ** N             # (M,) selection probability of each rank
        p = p[p > 0]
        return float(np.sum(p * np.log(p * M)))           # sum p log(p / (1/M))
    return kl


def bon_kl_formula(N):
    """log N - (N - 1)/N: exact for a continuous pi_ref, an upper bound in general."""
    return math.log(N) - (N - 1) / N
# [end]


# [region: gao_fit]
def fit_bon_curve(d, gold):
    """Fit Gao et al. (2023)'s best-of-N form R(d) = d (alpha - beta d), d = sqrt(KL).

    d, gold: (P,) measured points (gold = held-out or human-judged score, centred so R(0) = 0).
    Returns alpha, beta and the predicted peak (d*, R*) = (alpha / 2 beta, alpha^2 / 4 beta).
    """
    d, gold = np.asarray(d, float), np.asarray(gold, float)
    ok = (d > 0) & np.isfinite(gold)
    A = np.stack([d[ok], -d[ok] ** 2], axis=1)       # (P, 2): R is linear in (alpha, beta)
    (alpha, beta), *_ = np.linalg.lstsq(A, gold[ok], rcond=None)
    return alpha, beta, alpha / (2 * beta), alpha ** 2 / (4 * beta)


def fit_rl_curve(d, gold):
    """Gao et al.'s RL form  R(d) = d (alpha - beta log d).  Peak where log d = alpha / beta - 1."""
    d, gold = np.asarray(d, float), np.asarray(gold, float)
    ok = (d > 0) & np.isfinite(gold)
    A = np.stack([d[ok], -d[ok] * np.log(d[ok])], axis=1)
    (alpha, beta), *_ = np.linalg.lstsq(A, gold[ok], rcond=None)
    d_star = math.exp(alpha / beta - 1)
    return alpha, beta, d_star, beta * d_star
# [end]


# [region: monitor]
def overopt_alarm(sqrt_kl, train_rm, heldout_rm, gap_tol=0.1, drop_tol=0.05):
    """Index of the first logged step where optimisation against the training RM stops transferring.

    Fires when the held-out RM (other preference data, never optimised against) falls drop_tol
    below its best so far, or trails the training RM's gain by more than gap_tol. None if never.
    All three inputs are (T,) logs, centred so each RM scores the starting policy as 0.
    """
    best = -np.inf
    for t, (tr, ho) in enumerate(zip(train_rm, heldout_rm)):
        best = max(best, ho)
        if ho < best - drop_tol or tr - ho > gap_tol:
            return t
    return None
# A held-out RM shares the training RM's blind spots when both learned the same flawed features; it
# catches estimation error (quirks one RM overfit), not approximation error. Keep a gold check.
# [end]


def torch_examples():
    import torch

    # [region: kl_from_logprobs]
    def sequence_kl(per_token_logps, ref_per_token_logps, completion_mask):
        """Per-completion KL(pi_theta || pi_ref) estimates from tokens sampled by pi_theta.

        per_token_logps, ref_per_token_logps: (B, L) log-prob of each sampled token under each model
        completion_mask: (B, L) 1 on completion tokens, 0 on prompt and padding
        Returns k1, k3: (B,) summed over each completion's tokens.
        """
        log_ratio = (per_token_logps - ref_per_token_logps) * completion_mask  # (B, L)
        k1 = log_ratio.sum(-1)                              # (B,) unbiased, can be negative
        r = torch.exp(-log_ratio)                           # (B, L) pi_ref / pi
        k3 = ((r - 1) - torch.log(r)) * completion_mask     # (B, L) >= 0, unbiased
        return k1, k3.sum(-1)

    # Log the batch mean every step; plot reward against sqrt(mean KL), not against steps:
    #   k1, k3 = sequence_kl(logps, ref_logps, mask)
    #   wandb.log({"kl": k3.mean(), "sqrt_kl": k3.mean().sqrt()})
    # [end]

    # Self-test: a policy and a reference that pick each of L = 6 tokens independently from a 5-word vocabulary.
    g = torch.Generator().manual_seed(0)
    V, L, B = 5, 6, 200_000
    logits_pi = torch.randn(L, V, generator=g)
    logits_ref = logits_pi + 0.5 * torch.randn(L, V, generator=g)
    lp_pi, lp_ref = torch.log_softmax(logits_pi, -1), torch.log_softmax(logits_ref, -1)
    exact = float((lp_pi.exp() * (lp_pi - lp_ref)).sum())
    tokens = torch.multinomial(lp_pi.exp(), B, replacement=True, generator=g).T          # (B, L) sampled from pi
    pos = torch.arange(L).expand(B, L)
    mask = torch.ones(B, L)
    mask[:, :2] = 0                                                                       # first two are "prompt"
    exact_masked = float((lp_pi[2:].exp() * (lp_pi[2:] - lp_ref[2:])).sum())
    k1, k3 = sequence_kl(lp_pi[pos, tokens], lp_ref[pos, tokens], mask)
    se1, se3 = float(k1.std() / math.sqrt(B)), float(k3.std() / math.sqrt(B))
    print(f"torch KL: exact over the 4 completion tokens {exact_masked:.4f} (all 6: {exact:.4f}); "
          f"k1 {float(k1.mean()):.4f} ± {se1:.4f}; k3 {float(k3.mean()):.4f} ± {se3:.4f}; "
          f"per-sample spread k1 {float(k1.std()):.3f}, k3 {float(k3.std()):.3f}; min k3 {float(k3.min()):.4f}")
    assert abs(float(k1.mean()) - exact_masked) < 4 * se1 and abs(float(k3.mean()) - exact_masked) < 4 * se3
    assert float(k3.min()) >= 0

    # [region: ensemble]
    def ensemble_reward(rewards, mode="uwo", lam=0.5):
        """Combine K reward models' scores for B completions (Coste et al., 2024).

        rewards: (K, B), each row already centred on the reference policy's completions.
        mean: average. wco (worst case): the lowest member. uwo (uncertainty-weighted):
        mean - lam * variance, so completions the members disagree about score lower.
        """
        if mode == "mean":
            return rewards.mean(0)                                   # (B,)
        if mode == "wco":
            return rewards.min(0).values                             # (B,)
        return rewards.mean(0) - lam * rewards.var(0, unbiased=False)   # (B,)
    # [end]

    r = torch.tensor([[1.0, 0.2, 2.6],
                      [0.8, 0.3, -0.4],
                      [1.2, 0.1, 1.4]])                              # K = 3 models, B = 3 completions
    m, w, u = ensemble_reward(r, "mean"), ensemble_reward(r, "wco"), ensemble_reward(r, "uwo", 0.5)
    # By hand: completion 3 has mean (2.6 - 0.4 + 1.4)/3 = 1.2 and variance (1.4^2 + 1.6^2 + 0.2^2)/3 = 1.52.
    assert torch.allclose(m, torch.tensor([1.0, 0.2, 1.2])) and torch.allclose(w, torch.tensor([0.8, 0.1, -0.4]))
    assert abs(float(u[2]) - (1.2 - 0.5 * 1.52)) < 1e-6
    assert int(m.argmax()) == 2 and int(w.argmin()) == 2 and int(u.argmax()) == 0
    print(f"torch ensemble: mean {[round(float(x), 3) for x in m]}, worst-case {[round(float(x), 3) for x in w]}, "
          f"uncertainty-weighted {[round(float(x), 3) for x in u]}; completion 3 is first by the mean, second after the variance penalty, last by the worst case")


def main():
    print("# Chapter 14 examples")
    R = json.loads(RESULTS.read_text())

    # 1. best-of-N KL on a finite pool against the formula; world 0 of checks/ch14_overopt.py logged the same numbers
    pool = np.random.default_rng(0).normal(size=20000)
    kl = bon_kl_exact(pool)
    for N in (4, 64, 1024, 8192):
        print(f"BoN KL N={N:5d}: exact over 20,000 completions {kl(N):.4f}   formula {bon_kl_formula(N):.4f}")
    w0 = R["world0"]["bon"]
    for N, k in zip(w0["N"], w0["kl"]):
        assert abs(k - kl(N)) < 1e-3, (N, k, kl(N))            # depends only on ranks, so it matches the check exactly
    assert abs(kl(4) - bon_kl_formula(4)) < 1e-6 and kl(8192) < bon_kl_formula(8192)
    print("BoN KL: matches checks/ch14_overopt.py world 0 for every N; the formula overstates it once N is a sizeable fraction of the pool")

    # 2. Gao et al. functional form on the measured mean gold curve (30 worlds, proxy from 4,000 pairs)
    dg = np.array(R["meta"]["dgrid"])
    gold = np.array([np.nan if v is None else v for v in R["sweep"]["lin_4000"]["bon"]["gold"]])
    a, b, d_star, g_star = fit_bon_curve(dg, gold)
    ref = R["gao"]["lin_4000_bon"]
    assert abs(a - ref["alpha"]) < 2e-3 and abs(b - ref["beta"]) < 2e-3      # the JSON curve is rounded to 4 decimals
    measured = dg[int(np.nanargmax(gold))], float(np.nanmax(gold))
    print(f"BoN fit d(alpha - beta d): alpha {a:.3f}, beta {b:.3f}; predicted peak {g_star:+.3f} at sqrt(KL) {d_star:.2f}; "
          f"measured {measured[1]:+.3f} at {measured[0]:.2f}")
    early = np.where(dg <= 1.0, gold, np.nan)
    a1, b1, d1, g1 = fit_bon_curve(dg, early)
    print(f"advance prediction from sqrt(KL) <= 1.0 only (N <= 6): peak {g1:+.3f} at sqrt(KL) {d1:.2f}")
    gold_rl = np.array([np.nan if v is None else v for v in R["sweep"]["lin_4000"]["beta"]["gold"]])
    ar, br, dr, gr = fit_rl_curve(dg, gold_rl)
    print(f"RL-form fit d(alpha - beta log d) to the KL-regularised curve: alpha {ar:.3f}, beta {br:.3f}; "
          f"predicted peak {gr:+.3f} at sqrt(KL) {dr:.2f}; measured {np.nanmax(gold_rl):+.3f} at {dg[int(np.nanargmax(gold_rl))]:.2f}")
    # hand check of the algebra: exact points of a known curve are recovered
    dd = np.linspace(0.1, 3, 30)
    a2, b2, d2, g2 = fit_bon_curve(dd, dd * (1.7 - 0.6 * dd))
    assert abs(a2 - 1.7) < 1e-12 and abs(b2 - 0.6) < 1e-12 and abs(d2 - 1.7 / 1.2) < 1e-12

    # 3. the held-out-RM alarm on the Fig. 45 analogue (mean of 30 worlds)
    f = R["fig45"]
    t = overopt_alarm(dg, f["train"], f["test"])
    tg = int(np.argmax(f["gold"]))
    print(f"held-out alarm fires at sqrt(KL) {dg[t]:.2f}" if t is not None else "held-out alarm never fires",
          f"; gold peaked at sqrt(KL) {dg[tg]:.2f} ({f['gold'][tg]:+.3f}); gold where the alarm fires "
          f"{f['gold'][t]:+.3f}" if t is not None else "")
    assert overopt_alarm([0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 1.95, 1.5]) == 3      # held-out drops 0.45 below its best
    assert overopt_alarm([0, 1, 2], [0, 1, 2], [0, 0.95, 1.8]) == 2      # gap 0.2 > 0.1

    try:
        torch_examples()
    except ImportError:
        print("torch not installed: skipped the PyTorch examples (run with uv, see the top of this file)")


if __name__ == "__main__":
    main()
