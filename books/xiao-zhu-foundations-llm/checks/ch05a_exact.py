#!/usr/bin/env python3
"""Xiao & Zhu, Section 5.1: the hand-checkable numbers on the page, by exact arithmetic and enumeration.

    python3 books/xiao-zhu-foundations-llm/checks/ch05a_exact.py | tee books/xiao-zhu-foundations-llm/data/ch05a-exact-2026-11-29.txt

numpy only, deterministic, under a second. Writes data/ch05a-exact.json.

  fig55     Fig. 5.5's one decoding step: the greedy pick, the beam, the top-k pool (k = 3) and the top-p pool
            (p = 0.6), each renormalised by (5.27). Compares with the numbers printed in the figure.
  toy       a two-step toy model that extends Fig. 5.5 by one more token. Greedy, beam search (K = 1..5) and
            exhaustive search over every two-token output, with log Pr(y|x) for each (Scene 5 reads this).
  temp      (5.32) on Fig. 5.5's distribution, with logits u = log Pr: beta -> 0 gives greedy, beta = 1 gives
            the distribution back, large beta flattens it.
  spec      one step of speculative decoding, its output distribution computed exactly for 2,000 random
            pairs (p, q) over 8 tokens: (a) Leviathan et al. (2023): sample the draft from q, accept with
            probability min(1, p/q), otherwise resample from norm(max(0, p - q)); (b) the rule as printed in
            (5.34)-(5.36): arg max draft, accept with probability min(1, p/q), otherwise arg max of p.
            Reports how far each output distribution is from p (sampling) and from arg max p (greedy).
  cost      the attention cost of Section 5.1.1 counted: 2i' vector products at context length i',
            summed over a whole generation, with and without a KV cache.
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
R = {"meta": {"numpy": np.__version__, "date": "2026-11-29"}}

# ---------------------------------------------------------------------------------------------- fig55
print("== fig55: Fig. 5.5, one decoding step after 'is'")
words = ["cute", "on", "sick", "are", "."]
p = np.array([0.34, 0.32, 0.21, 0.12, 0.01])
print("Pr:", dict(zip(words, p)), " sum", p.sum())
order = np.argsort(-p)
topk = order[:3]
pk = p[topk] / p[topk].sum()
csum = np.cumsum(p[order])
kp = int(np.searchsorted(csum, 0.6) + 1)                     # smallest pool whose mass reaches p = 0.6
pp = p[order[:kp]] / p[order[:kp]].sum()
print(f"greedy: {words[order[0]]}   beam K = 3: {[words[i] for i in order[:3]]}")
print(f"top-k (k = 3) renormalised: {np.round(pk, 4).tolist()}   printed in Fig. 5.5(c): [0.39, 0.36, 0.25]")
print(f"top-p (p = 0.6): cumulative {np.round(csum, 2).tolist()} -> k_p = {kp}; renormalised {np.round(pp, 4).tolist()}   printed: [0.51, 0.49]")
R["fig55"] = {"words": words, "p": p.tolist(), "topk": pk.tolist(), "topk_printed": [0.39, 0.36, 0.25], "kp": kp,
              "topp": pp.tolist(), "topp_printed": [0.51, 0.49], "cum": csum.tolist()}

# ---------------------------------------------------------------------------------------------- toy
print("\n== toy: Fig. 5.5 extended by one more step (second-step distributions are invented for the example)")
step2 = {  # Pr(y2 | x, 'is', y1): four continuations each plus <EOS>, summing to 1
    "cute": {".": 0.40, "and": 0.25, "but": 0.15, "today": 0.12, "<EOS>": 0.08},
    "on": {"the": 0.90, "a": 0.06, "it": 0.02, "my": 0.01, "<EOS>": 0.01},
    "sick": {".": 0.50, "today": 0.30, "again": 0.10, "and": 0.05, "<EOS>": 0.05},
    "are": {"you": 0.60, "they": 0.30, "we": 0.06, "it": 0.03, "<EOS>": 0.01},
    ".": {"<EOS>": 0.70, "The": 0.20, "It": 0.06, "A": 0.03, "He": 0.01},
}
for w, d in step2.items():
    assert abs(sum(d.values()) - 1) < 1e-12, w
p1 = dict(zip(words, p))
everything = sorted(((math.log(p1[a]) + math.log(pb), f"{a} {b}") for a in words for b, pb in step2[a].items()), reverse=True)
g1 = max(words, key=p1.get)
g2 = max(step2[g1], key=step2[g1].get)
greedy = (math.log(p1[g1]) + math.log(step2[g1][g2]), f"{g1} {g2}")
beams = {}
for K in range(1, 6):
    Y1 = sorted(words, key=lambda w: -p1[w])[:K]                             # (5.22)-(5.25) at step 1
    cand = [(math.log(p1[a]) + math.log(pb), f"{a} {b}") for a in Y1 for b, pb in step2[a].items()]
    beams[K] = sorted(cand, reverse=True)[:K]                                # keep the K best of K x |V| expansions
    print(f"beam K = {K}: best {beams[K][0][1]!r} log Pr = {beams[K][0][0]:.4f} (Pr = {math.exp(beams[K][0][0]):.4f}); "
          f"expansions scored {len(cand)}")
print(f"greedy: {greedy[1]!r} log Pr = {greedy[0]:.4f} (Pr = {math.exp(greedy[0]):.4f})")
print(f"exhaustive over all {len(everything)} two-token outputs: {everything[0][1]!r} Pr = {math.exp(everything[0][0]):.4f}; "
      f"runner-up {everything[1][1]!r} Pr = {math.exp(everything[1][0]):.4f}")
assert beams[1][0][1] == greedy[1]
R["toy"] = {"step1": dict(zip(words, p.tolist())), "step2": step2, "greedy": {"y": greedy[1], "logp": greedy[0]},
            "beam": {str(K): [{"y": y, "logp": l} for l, y in b] for K, b in beams.items()},
            "best": {"y": everything[0][1], "logp": everything[0][0]}, "n_outputs": len(everything)}

# ---------------------------------------------------------------------------------------------- temp
print("\n== temp: (5.32) on Fig. 5.5's distribution, logits u = log Pr")
u = np.log(p)
R["temp"] = {}
for beta in (0.05, 0.1, 0.5, 0.8, 1.0, 2.0, 10.0):
    z = np.exp((u - u.max()) / beta)
    q = z / z.sum()
    R["temp"][str(beta)] = q.tolist()
    print(f"beta = {beta:5}: {np.round(q, 3).tolist()}")

# ---------------------------------------------------------------------------------------------- spec
print("\n== spec: one speculative step, output distribution computed exactly, 2,000 random (p, q) over 8 tokens")
rng = np.random.default_rng(5)
V, trials = 8, 2000
res_lev, tv_book_p, tv_book_greedy, book_not_greedy, tv_lev_q = [], [], [], 0, []
for _ in range(trials):
    pt = rng.dirichlet(np.full(V, 0.6))
    qt = rng.dirichlet(np.full(V, 0.6))
    acc = np.minimum(1.0, pt / qt)
    # (a) Leviathan et al.: emit y if drafted (q) and accepted, or if rejected and resampled from norm(max(0, p - q)).
    resid = np.maximum(0.0, pt - qt)
    out_a = qt * acc + (1 - (qt * acc).sum()) * resid / resid.sum()
    res_lev.append(np.abs(out_a - pt).max())
    tv_lev_q.append(0.5 * np.abs(qt - pt).sum())
    # (b) as printed: draft = arg max q; accept with prob min(1, p/q); else arg max p (5.36).
    yq, yp = int(qt.argmax()), int(pt.argmax())
    out_b = np.zeros(V)
    out_b[yq] += acc[yq]
    out_b[yp] += 1 - acc[yq]
    greedy_p = np.eye(V)[yp]
    tv_book_p.append(0.5 * np.abs(out_b - pt).sum())
    tv_book_greedy.append(0.5 * np.abs(out_b - greedy_p).sum())
    book_not_greedy += int(out_b[yp] < 1 - 1e-12)
R["spec"] = {"trials": trials, "V": V, "lev_max_residual": float(max(res_lev)), "q_tv_mean": float(np.mean(tv_lev_q)),
             "book_tv_p_mean": float(np.mean(tv_book_p)), "book_tv_greedy_mean": float(np.mean(tv_book_greedy)),
             "book_not_greedy_frac": book_not_greedy / trials}
print(f"(a) Leviathan et al.: largest |output - p| over all trials and tokens = {max(res_lev):.1e} "
      f"(the draft q itself is {np.mean(tv_lev_q):.3f} from p in total variation, on average)")
print(f"(b) as printed: mean total variation from p = {np.mean(tv_book_p):.3f}, from greedy arg max p = {np.mean(tv_book_greedy):.3f}; "
      f"differs from greedy in {100 * book_not_greedy / trials:.1f}% of trials")
# A worked example for the page: one pair where (b) can emit a token that is neither sampled from p nor greedy.
pe = np.array([0.50, 0.30, 0.20])
qe = np.array([0.20, 0.70, 0.10])
acc_e = min(1, pe[1] / qe[1])
R["spec"]["example"] = {"p": pe.tolist(), "q": qe.tolist(), "accept_draft": acc_e}
print(f"example p = {pe.tolist()}, q = {qe.tolist()}: as printed, the draft is token 2 (q's arg max), accepted with "
      f"probability {acc_e:.3f}, so the output is token 2 with probability {acc_e:.3f} although p's arg max is token 1 "
      f"and sampling from p would give token 2 with probability {pe[1]:.2f}")

# ---------------------------------------------------------------------------------------------- cost
print("\n== cost: vector products in self-attention, one layer (Section 5.1.1)")
R["cost"] = []
for m, n in ((100, 100), (1000, 100), (1000, 1000), (8000, 1000)):
    with_cache = sum(2 * ip for ip in range(m + 1, m + n + 1))                    # each new token: 2 i' products
    no_cache = sum(sum(2 * j for j in range(1, ip + 1)) for ip in range(m + 1, m + n + 1))   # recompute every position
    R["cost"].append({"m": m, "n": n, "with_cache": with_cache, "no_cache": no_cache})
    print(f"prompt {m:5d}, output {n:5d}: with a KV cache {with_cache:,} products; recomputing everything {no_cache:,} "
          f"({no_cache / with_cache:.0f}x)")

(HERE / "data" / "ch05a-exact.json").write_text(json.dumps(R, separators=(",", ":")), encoding="utf-8")
print("\nwrote data/ch05a-exact.json")
