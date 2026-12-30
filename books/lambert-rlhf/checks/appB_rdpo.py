#!/usr/bin/env python3
"""Appendix B, p. 246: "these models are trained to match the average preferences of many data labelers,
so RLHF tends to make models more verbose". A tabular toy that measures it, and the length term that undoes it.

    uv run --no-project --with numpy --with torch python books/lambert-rlhf/checks/appB_rdpo.py

Setup (one prompt, everything enumerable):
  * K = 40 candidate completions, quality q ~ N(0, 1) and length l ~ U(1, 9) (hundreds of tokens), independent.
  * The reference policy is uniform over the 40. A preference set of 5,000 pairs is drawn from it.
  * Each pair is labelled by one labeler from a pool: 60% "like long" (P(a > b) = sigma(dq + 0.6 dl)),
    40% "like short" (sigma(dq - 0.4 dl)). Nobody is told about the other group.
  * A tabular policy (40 logits) is trained by DPO (beta = 1) and by DPO with the length term
    alpha * (l_chosen - l_rejected) inside the sigmoid (code/appB_examples.py: r_dpo_loss), alpha = 0 ... 0.4.
Measured per run: E_pi[length], E_pi[quality], and each labeler group's gain E_pi[q + kappa_g l] - E_ref[...].
Ten seeds (new candidates and labels each); mean and standard error over seeds. Prediction checked against it:
the alpha that leaves length unchanged should be close to the length coefficient a Bradley-Terry fit on
(dq, dl) finds in the pooled labels, because DPO's optimum sets beta*log(pi/pi_ref) = fitted reward - alpha*l.
Writes data/appB-rdpo.json; print the log into data/appB-rdpo-2026-11-29.txt.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent.parent
K, NPAIRS, BETA, STEPS = 40, 5000, 1.0, 600
GROUPS = [(0.6, 0.6), (0.4, -0.4)]            # (share of labelers, their weight on length per 100 tokens)
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4]


def one_seed(seed):
    rng = np.random.default_rng(seed)
    q, l = rng.normal(0, 1, K), rng.uniform(1, 9, K)
    a, b = rng.integers(0, K, NPAIRS), rng.integers(0, K, NPAIRS)
    keep = a != b; a, b = a[keep], b[keep]
    g = rng.random(len(a)) < GROUPS[0][0]
    kappa = np.where(g, GROUPS[0][1], GROUPS[1][1])
    p = 1 / (1 + np.exp(-(q[a] - q[b] + kappa * (l[a] - l[b]))))
    a_wins = rng.random(len(a)) < p
    ch, rj = np.where(a_wins, a, b), np.where(a_wins, b, a)
    longer_won = float(np.mean(l[ch] > l[rj]))
    # Bradley-Terry fit of the pooled labels on (dq, dl): the length taste a reward model would learn
    X = np.stack([q[ch] - q[rj], l[ch] - l[rj]], 1); w = np.zeros(2)
    for _ in range(30):
        s = 1 / (1 + np.exp(-X @ w))
        H = X.T @ (X * (s * (1 - s))[:, None]); w -= np.linalg.solve(H, X.T @ (s - 1))
    out = {"longer_won": longer_won, "bt_q": w[0], "bt_l": w[1], "ref_len": l.mean(), "ref_q": q.mean(), "runs": {}}
    chT, rjT = torch.tensor(ch), torch.tensor(rj)
    lT, qT = torch.tensor(l, dtype=torch.float64), torch.tensor(q, dtype=torch.float64)
    for alpha in ALPHAS:
        torch.manual_seed(seed)
        theta = torch.zeros(K, dtype=torch.float64, requires_grad=True)      # policy logits; reference = 0
        opt = torch.optim.Adam([theta], lr=0.05)
        for _ in range(STEPS):
            logp = theta - torch.logsumexp(theta, 0)                          # (K,) log pi; log pi_ref is constant
            logits = logp[chT] - logp[rjT]                                    # (N,) pi_logratios - ref_logratios
            loss = -F.logsigmoid(BETA * logits + alpha * (lT[chT] - lT[rjT])).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        pi = torch.softmax(theta.detach(), 0).numpy()
        gains = [float(pi @ (q + k * l) - (q + k * l).mean()) for _, k in GROUPS]
        out["runs"][alpha] = {"len": float(pi @ l), "q": float(pi @ q), "gain_long": gains[0], "gain_short": gains[1],
                              "maxp": float(pi.max())}
    return out


def ms(v):
    m = float(np.mean(v)); return m, float(np.std(v, ddof=1) / math.sqrt(len(v)))


def main():
    res = [one_seed(s) for s in range(10)]
    print(f"# Toy: K={K} completions, {NPAIRS} labelled pairs, beta={BETA}, Adam 0.05 x {STEPS} steps, 10 seeds")
    print(f"labelers: {GROUPS[0][0]:.0%} weight {GROUPS[0][1]:+.1f} on length (per 100 tokens), "
          f"{GROUPS[1][0]:.0%} weight {GROUPS[1][1]:+.1f}")
    lw, bq, bl = ms([r["longer_won"] for r in res]), ms([r["bt_q"] for r in res]), ms([r["bt_l"] for r in res])
    print(f"longer answer chosen in {100 * lw[0]:.1f}% ± {100 * lw[1]:.1f}% of pairs")
    print(f"Bradley-Terry fit on pooled labels: quality weight {bq[0]:.3f} ± {bq[1]:.3f}, length weight {bl[0]:.3f} ± {bl[1]:.3f} "
          f"(a linear average of the two groups would be {sum(s * k for s, k in GROUPS):.2f})")
    rl, rq = ms([r["ref_len"] for r in res]), ms([r["ref_q"] for r in res])
    print(f"reference (uniform): length {100 * rl[0]:.0f} tokens, quality {rq[0]:+.3f}")
    up = ms([r["runs"][0.0]["len"] - r["ref_len"] for r in res])
    print(f"plain DPO minus reference, paired by seed: length {100 * up[0]:+.0f} ± {100 * up[1]:.0f} tokens")
    table = {}
    print(f"\n{'alpha':>6s} {'length (tokens)':>18s} {'quality':>15s} {'gain, like-long':>17s} {'gain, like-short':>18s}  paired length change vs DPO")
    for alpha in ALPHAS:
        L = [r["runs"][alpha]["len"] for r in res]; Q = [r["runs"][alpha]["q"] for r in res]
        gl = [r["runs"][alpha]["gain_long"] for r in res]; gs = [r["runs"][alpha]["gain_short"] for r in res]
        dl = [r["runs"][alpha]["len"] - r["runs"][0.0]["len"] for r in res]
        row = {"len": ms(L), "q": ms(Q), "gain_long": ms(gl), "gain_short": ms(gs), "dlen": ms(dl)}
        table[alpha] = row
        print(f"{alpha:6.1f} {100 * row['len'][0]:10.0f} ± {100 * row['len'][1]:3.0f} {row['q'][0]:8.3f} ± {row['q'][1]:.3f} "
              f"{row['gain_long'][0]:10.2f} ± {row['gain_long'][1]:.2f} {row['gain_short'][0]:10.2f} ± {row['gain_short'][1]:.2f}"
              f"   {100 * row['dlen'][0]:+6.0f} ± {100 * row['dlen'][1]:.0f}")
    # where does length come back to the reference? linear interpolation between alphas
    d = [table[a]["len"][0] - rl[0] for a in ALPHAS]
    cross = next((ALPHAS[i] + (ALPHAS[i + 1] - ALPHAS[i]) * d[i] / (d[i] - d[i + 1]) for i in range(len(d) - 1) if d[i] > 0 >= d[i + 1]), None)
    print(f"\nalpha at which the trained policy is as long as the reference: {cross:.3f} (prediction from the BT fit: {bl[0]:.3f})")
    json.dump({"groups": GROUPS, "longer_won": lw, "dpo_up": up, "bt_q": bq, "bt_l": bl, "ref_len": rl, "ref_q": rq, "cross": cross,
               "alphas": ALPHAS, "table": {str(a): v for a, v in table.items()}}, open(HERE / "data/appB-rdpo.json", "w"), indent=1)


if __name__ == "__main__":
    main()
