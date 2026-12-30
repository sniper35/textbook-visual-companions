#!/usr/bin/env python3
"""Appendix B (Beyond "just style") implementation examples: the code shown on the companion page, runnable.

    python3 books/lambert-rlhf/code/appB_examples.py                                   # numpy examples + self-test
    uv run --no-project --with numpy --with torch python books/lambert-rlhf/code/appB_examples.py   # also PyTorch

The page's listings are the regions marked `# [region: name]`, copied in by tools/listings.py, so what the page
shows is what this file runs. Four things a practitioner writes when style and length get in the way of an
evaluation or a preference-tuning run:
  style_features      count the "chattiness" of an answer (length, Markdown, lists, emojis)
  lc_win_rate         AlpacaEval 2.0's length-controlled win rate (Dubois et al., 2024), minus its instruction term
  wildbench_reward    WildBench's rule that a slight win by a much longer answer is a tie (Lin et al., 2024)
  bt_style_control    Bradley-Terry ratings with style covariates, the idea of Arena's style control (LMSYS, 2024)
  r_dpo_loss          DPO with a length term in the margin (length-regularised DPO, Park et al., 2024), PyTorch
"""
import math
import re

import numpy as np

# [region: style_features]
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
LIST_ITEM = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s")         # "- x", "* x", "1. x", "2) x"; not "**bold"
HEADER = re.compile(r"^\s*#{1,6}\s")                         # "# Title" ... "###### Title"
BOLD = re.compile(r"\*\*[^*\n]+\*\*|__[^_\n]+__")


def style_features(text):
    """The 'chattiness' Appendix B names, as counts: length, Markdown, bulleted lists, emojis."""
    prose = re.sub(r"```.*?(?:```|$)", "", text, flags=re.S)      # a "# comment" in a code block is not a header
    lines = prose.splitlines()
    return {
        "words": len(text.split()),                                   # whitespace-separated words
        "paragraphs": len([b for b in re.split(r"\n\s*\n", text) if b.strip()]),
        "list_items": sum(bool(LIST_ITEM.match(l)) for l in lines),
        "bold": len(BOLD.findall(prose)),
        "headers": sum(bool(HEADER.match(l)) for l in lines),
        "emojis": len(EMOJI.findall(text)),
    }
# [end]


# [region: lc_win_rate]
def lc_win_rate(prefs, len_model, len_base, iters=25):
    """Length-controlled win rate in the form of AlpacaEval 2.0 (Dubois et al., 2024).

    prefs: (n,) the judge's probability that the model's answer beats the baseline's, one per instruction
    len_model, len_base: (n,) answer lengths in characters
    Fits  logit P(win) = theta + phi * tanh(dlen / std(dlen))  by maximum likelihood, then reports the win
    rate with the length term switched off: the same answers, judged as if they were as long as the baseline's.
    (AlpacaEval also fits an instruction-difficulty term; it is left out here.)
    """
    dlen = len_model - len_base                                  # (n,) characters
    z = np.tanh(dlen / dlen.std())                               # (n,) bounded length feature
    X = np.stack([np.ones_like(z), z], axis=1)                   # (n, 2): [model term, length term]
    w = np.zeros(2)                                              # [theta, phi]
    for _ in range(iters):                                       # Newton steps on the logistic log-likelihood
        p = 1 / (1 + np.exp(-X @ w))                             # (n,) fitted P(win)
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2)
        w -= np.linalg.solve(H, X.T @ (p - prefs))
    raw = prefs.mean()                                           # the plain win rate
    lc = 1 / (1 + np.exp(-w[0]))                                 # length term set to zero
    return raw, lc, w[1]
# [end]


# [region: wildbench_reward]
WB = {"A>>B": 1.0, "A>B": 0.5, "A=B": 0.0, "B>A": -0.5, "B>>A": -1.0}


def wildbench_reward(verdict, len_a, len_b, K=500):
    """WB-Reward for answer A against a reference answer B (Lin et al., 2024), with its length rule:
    a *slight* win by an answer more than K characters longer is counted as a tie. Clear wins stand."""
    reward = WB[verdict]
    if verdict == "A>B" and len_a - len_b > K:
        reward = 0.0                                             # A won slightly, but it is much longer
    if verdict == "B>A" and len_b - len_a > K:
        reward = 0.0                                             # same rule for the reference answer
    return reward
# [end]


# [region: bt_style_control]
def bt_style_control(a, b, a_won, style_a, style_b, n_models, iters=30, ridge=1e-4):
    """Bradley-Terry ratings with style covariates, in the spirit of Arena's style control (LMSYS, 2024).

    a, b: (n,) model indices of each battle; a_won: (n,) 1.0, 0.0 or 0.5 for a tie
    style_a, style_b: (n, F) style counts of the two answers (e.g. words, headers, bold, list items)
    Returns (n_models,) strengths on the logit scale and (F,) style coefficients.
    """
    n = len(a)
    X = np.zeros((n, n_models))                                  # (n, M) +1 for model a, -1 for model b
    X[np.arange(n), a], X[np.arange(n), b] = 1.0, -1.0
    tot = style_a + style_b
    S = np.where(tot > 0, (style_a - style_b) / np.maximum(tot, 1e-9), 0.0)   # (n, F) normalised difference
    S = (S - S.mean(0)) / (S.std(0) + 1e-9)                      # (n, F) standardised, so coefficients compare
    Z = np.hstack([X, S])                                        # (n, M + F)
    w = np.zeros(Z.shape[1])
    for _ in range(iters):                                       # Newton steps, a small ridge pins the scale
        p = 1 / (1 + np.exp(-Z @ w))
        H = Z.T @ (Z * (p * (1 - p))[:, None]) + ridge * np.eye(len(w))
        w -= np.linalg.solve(H, Z.T @ (p - a_won) + ridge * w)
    strength = w[:n_models] - w[:n_models].mean()
    return strength, w[n_models:]
# [end]


def simulate_judge(n, quality_gap, dlen_sd, len_ratio, length_bias, rng):
    """A judge on n instructions: logit P(model wins) = quality_gap + length_bias * tanh(dlen / dlen_sd)."""
    base = rng.lognormal(np.log(1400), 0.4, n)                   # baseline lengths, characters
    model = base * len_ratio * rng.lognormal(0, 0.3, n)
    logit = quality_gap + rng.normal(0, 1.0, n) + length_bias * np.tanh((model - base) / dlen_sd)
    return 1 / (1 + np.exp(-logit)), model, base


def torch_examples():
    import torch
    import torch.nn.functional as F

    # [region: r_dpo_loss]
    def r_dpo_loss(policy_chosen_logps, policy_rejected_logps,
                   reference_chosen_logps, reference_rejected_logps,
                   chosen_lengths, rejected_lengths, beta=0.1, alpha=0.01):
        """DPO with a length term in the margin (length-regularised DPO, Park et al., 2024).
        Log-probs are (B,) summed over each completion's tokens; lengths are (B,) token counts."""
        pi_logratios = policy_chosen_logps - policy_rejected_logps         # (B,)
        ref_logratios = reference_chosen_logps - reference_rejected_logps  # (B,)
        logits = pi_logratios - ref_logratios                              # (B,) DPO's implicit-reward gap / beta
        length_gap = (chosen_lengths - rejected_lengths).float()           # (B,) > 0 when the winner is longer
        # The labelers' taste for length is credited to the length term, not to the policy:
        # a win by a longer answer needs less policy shift, a win by a shorter one needs more.
        losses = -F.logsigmoid(beta * logits + alpha * length_gap)         # (B,)
        return losses
    # [end]

    z = torch.zeros(2)
    lens_c, lens_r = torch.tensor([300, 100]), torch.tensor([100, 300])
    pc = torch.zeros(2, requires_grad=True)
    loss = r_dpo_loss(pc, z, z, z, lens_c, lens_r, beta=0.1, alpha=0.01)
    loss.sum().backward()
    l0 = -F.logsigmoid(torch.tensor(2.0)).item()                 # winner 200 tokens longer: margin starts at +2
    l1 = -F.logsigmoid(torch.tensor(-2.0)).item()                # winner 200 tokens shorter: margin starts at -2
    assert abs(loss[0].item() - l0) < 1e-6 and abs(loss[1].item() - l1) < 1e-6
    g = pc.grad.tolist()                                         # d loss / d policy_chosen_logps = -beta * sigmoid(-margin)
    assert abs(g[0] + 0.1 * (1 - 1 / (1 + math.exp(-2)) )) < 1e-6 and abs(g[1] + 0.1 / (1 + math.exp(-2))) < 1e-6
    print(f"r_dpo_loss at zero policy shift: longer winner {loss[0].item():.4f} (grad {g[0]:.4f}), "
          f"shorter winner {loss[1].item():.4f} (grad {g[1]:.4f}); plain DPO gives {math.log(2):.4f} (grad -0.0500) for both")


def main():
    print("# Appendix B examples")
    # style_features on a tiny Markdown answer whose counts are known by eye
    demo = "**Short answer:** yes.\n\n## Why\n\n1. **Speed:** it is fast.\n2. Cheap.\n- one more point 🙂\n\nDone."
    f = style_features(demo)
    assert f == {"words": 18, "paragraphs": 4, "list_items": 3, "bold": 2, "headers": 1, "emojis": 1}, f
    print("style_features(demo) =", f)

    # lc_win_rate: equal quality, answers 1.8x longer, a judge with a length bias
    rng = np.random.default_rng(0)
    prefs, lm, lb = simulate_judge(805, 0.0, 1000.0, 1.8, 1.2, rng)
    raw, lc, phi = lc_win_rate(prefs, lm, lb)
    print(f"lc_win_rate: equal quality, 1.8x longer, judge bias 1.2: raw {100 * raw:.1f}%, LC {100 * lc:.1f}%, phi {phi:.2f}")
    assert raw > 0.6 and abs(lc - 0.5) < 0.04, (raw, lc)
    # the same model prompted to be concise and verbose: the raw rate swings, the LC rate should not
    rs = []
    for ratio in (0.7, 1.0, 1.8):
        p, m, b = simulate_judge(805, 0.4, 1000.0, ratio, 1.2, np.random.default_rng(1))
        rs.append(lc_win_rate(p, m, b)[:2])
    swing_raw = 100 * (rs[2][0] - rs[0][0]); swing_lc = 100 * (rs[2][1] - rs[0][1])
    print(f"  quality +0.4, lengths x0.7 / x1.0 / x1.8: raw {', '.join(f'{100 * r:.1f}' for r, _ in rs)}; "
          f"LC {', '.join(f'{100 * l:.1f}' for _, l in rs)}  (swing raw {swing_raw:+.1f}, LC {swing_lc:+.1f})")
    assert swing_raw > 15 and abs(swing_lc) < 5

    # wildbench_reward
    assert wildbench_reward("A>B", 2600, 1500) == 0.0 and wildbench_reward("A>B", 1700, 1500) == 0.5
    assert wildbench_reward("A>>B", 2600, 1500) == 1.0 and wildbench_reward("B>A", 900, 2000) == 0.0
    print("wildbench_reward: A>B with A 1,100 chars longer -> 0.0; with A 200 longer -> 0.5; A>>B stays 1.0")

    # bt_style_control: model 3 is exactly as good as model 1 but writes long, bold, bulleted answers.
    # Answer length also varies from prompt to prompt, which is what lets the fit tell style from strength.
    rng = np.random.default_rng(2)
    quality = np.array([0.0, 0.5, 1.0, 0.5])
    words = np.array([250, 300, 320, 700]); bold = np.array([1, 2, 2, 9]); lists = np.array([2, 3, 3, 12])
    n = 20000
    a = rng.integers(0, 4, n); b = (a + rng.integers(1, 4, n)) % 4
    scale = rng.lognormal(0, 0.6, n)                             # (n,) how long this prompt's answers run
    def sty(m):
        w = words[m] * scale * rng.lognormal(0, 0.4, n)
        return np.stack([w, rng.poisson(bold[m] * scale), rng.poisson(lists[m] * scale)], 1).astype(float)
    sa, sb = sty(a), sty(b)
    nd = lambda u, v: np.where(u + v > 0, (u - v) / np.maximum(u + v, 1e-9), 0.0)
    true_style = 1.5 * nd(sa[:, 0], sb[:, 0]) + 0.5 * nd(sa[:, 2], sb[:, 2])    # the judge likes length and lists
    a_won = (rng.random(n) < 1 / (1 + np.exp(-(quality[a] - quality[b] + true_style)))).astype(float)
    plain, _ = bt_style_control(a, b, a_won, np.zeros((n, 1)), np.zeros((n, 1)), 4)
    ctrl, coef = bt_style_control(a, b, a_won, sa, sb, 4)
    print(f"bt_style_control: true strengths {np.round(quality - quality.mean(), 2).tolist()}; plain BT {np.round(plain, 2).tolist()}; "
          f"style-controlled {np.round(ctrl, 2).tolist()}; style coefs (words, bold, lists) {np.round(coef, 2).tolist()}")
    assert plain[3] > plain[1] + 0.3 and abs(ctrl[3] - ctrl[1]) < 0.1 and plain.argmax() == 3 and ctrl.argmax() == 2
    assert np.abs(ctrl - (quality - quality.mean())).max() < 0.1

    try:
        torch_examples()
    except ImportError:
        print("torch not installed: skipped the PyTorch example (run with uv, see the top of this file)")
    print("all checks passed")


if __name__ == "__main__":
    main()
