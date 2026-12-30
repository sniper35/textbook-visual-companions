#!/usr/bin/env python3
"""Chapter 1 (Pre-training), Xiao & Zhu: the derived numbers on the companion page.

    python3 books/xiao-zhu-foundations-llm/checks/ch01_numbers.py > books/xiao-zhu-foundations-llm/data/ch01-numbers-2026-11-29.txt

Writes data/ch01-numbers.json. Each block predicts a number by hand first, then measures or recomputes it.
  1. BERT's 15% / 80-10-10 corruption: per-token rates, predicted and measured on ten million tokens.
  2. BERT-base and BERT-large parameter counts from the layer formula (code/ch01_examples.py counts
     the same models built from PyTorch modules; both must agree).
  3. Fig. 1.3: the three attention masks built from a prediction order, against the figure cell by cell.
  4. The span-prediction example of the page's Explore figure: (1.25) by brute force for every length limit.
"""
import json
import math
from pathlib import Path

import numpy as np

BOOK = Path(__file__).resolve().parent.parent
out = {}

# ---------------------------------------------------------------- 1. masking rates
print("# 1. BERT corruption rates, 10,000,000 non-special tokens, seed 0")
V = 30522
pred = {"selected": 0.15, "mask": 0.15 * 0.8, "random": 0.15 * 0.1 * (1 - 1 / V), "unchanged": 0.15 * (0.1 + 0.1 / V),
        "altered": 0.15 * (0.8 + 0.1 * (1 - 1 / V))}
rng = np.random.default_rng(0)
n = 10_000_000
x = rng.integers(0, V, n)
sel = rng.random(n) < 0.15
u = rng.random(n)
rand_tok = rng.integers(0, V, n)
xbar = np.where(sel & (u < 0.8), -1, np.where(sel & (u < 0.9), rand_tok, x))
meas = {"selected": sel.mean(), "mask": (xbar == -1).mean(), "random": (sel & (xbar != -1) & (xbar != x)).mean(),
        "unchanged": (sel & (xbar == x)).mean(), "altered": (xbar != x).mean()}
rates = {}
for k in pred:
    se = math.sqrt(pred[k] * (1 - pred[k]) / n)
    z = (meas[k] - pred[k]) / se
    print(f"  {k:10s} predicted {pred[k]:.6f}  measured {meas[k]:.6f}  s.e. {se:.6f}  z {z:+.2f}")
    assert abs(z) < 4, k
    rates[k] = {"pred": pred[k], "meas": float(meas[k]), "se": se}
# Of the positions the loss is computed on, what fraction show the model the true token?
share_true = pred["unchanged"] / pred["selected"]
print(f"  of the scored positions, {100 * share_true:.3f}% show the true token (10% kept + 10%/|V| random hits)")
out["masking"] = {"rates": rates, "n": n, "V": V, "share_true": share_true}

# ---------------------------------------------------------------- 2. parameter counts
print("\n# 2. Parameter counts (vocabulary 30,522, 512 positions, 2 segments; pooler counted, MLM head not)")


def bert_params(V=30522, d=768, L=12, d_ffn=3072, P=512, S=2):
    emb = V * d + P * d + S * d + 2 * d                      # three embedding tables + LayerNorm
    attn = 4 * d * d + 4 * d                                 # W_Q, W_K, W_V, W_O with biases
    ffn = 2 * d * d_ffn + d_ffn + d                          # two linear maps with biases
    norms = 2 * 2 * d                                        # two LayerNorms per layer (post-norm)
    layer = attn + ffn + norms
    pooler = d * d + d                                       # the tanh layer on h_cls used for NSP
    return {"embeddings": emb, "per_layer": layer, "attention": attn, "ffn": ffn, "norms": norms,
            "layers": L * layer, "pooler": pooler, "total": emb + L * layer + pooler,
            "mlm_head_extra": d * d + d + 2 * d + V}         # transform + LN + output bias (W tied to embeddings)


base, large = bert_params(), bert_params(d=1024, L=24, d_ffn=4096)
for name, b, book in (("BERT-base", base, 110e6), ("BERT-large", large, 340e6)):
    print(f"  {name}: embeddings {b['embeddings']:,}  per layer {b['per_layer']:,}  pooler {b['pooler']:,}  total {b['total']:,}"
          f"  (book: {book / 1e6:.0f}M)  embeddings are {100 * b['embeddings'] / b['total']:.1f}% of it")
assert base["total"] == 109_482_240 and large["total"] == 335_141_888
out["params"] = {"base": base, "large": large}

# ---------------------------------------------------------------- 3. Fig. 1.3
print("\n# 3. Fig. 1.3 from the prediction order (row i reads column j when rank[j] <= rank[i])")


def mask_from_order(order, strict=False):
    rank = np.empty(len(order), int)
    rank[order] = np.arange(len(order))
    return (rank[None, :] < rank[:, None]) if strict else (rank[None, :] <= rank[:, None])


fig = {"causal": np.tril(np.ones((5, 5), int)),
       "permuted": np.array([[1, 0, 0, 0, 0], [1, 1, 1, 0, 1], [1, 0, 1, 0, 1], [1, 1, 1, 1, 1], [1, 0, 0, 0, 1]])}
assert (mask_from_order([0, 1, 2, 3, 4]).astype(int) == fig["causal"]).all()
assert (mask_from_order([0, 4, 2, 1, 3]).astype(int) == fig["permuted"]).all()
print("  order 0,1,2,3,4 gives Fig. 1.3(a); order 0,4,2,1,3 gives Fig. 1.3(c); 25 of 25 cells each")
print(f"  query stream for 0,4,2,1,3 (diagonal removed): {mask_from_order([0, 4, 2, 1, 3], strict=True).astype(int).tolist()}")

# ---------------------------------------------------------------- 4. span example
print("\n# 4. Span prediction example (1.25)")
ctx = "Einstein was born on 14 March 1879 in Ulm , Germany .".split()
beg = [1.0, -1.0, -0.5, 0.2, 3.0, 1.2, 2.1, -1.0, 0.6, -1.5, -0.5, -2.0]
end = [0.5, -1.0, 3.2, -0.5, 0.4, 2.0, 2.9, -1.0, 1.0, -1.5, 1.4, -0.8]
lb = np.array(beg) - np.log(np.exp(beg).sum())
le = np.array(end) - np.log(np.exp(end).sum())
ib, ie = int(lb.argmax()), int(le.argmax())
print(f"  separate argmaxes: begin '{ctx[ib]}' ({ib}), end '{ctx[ie]}' ({ie}) -> {'invalid, end before begin' if ie < ib else 'valid'}")
spans = {}
for L in range(1, len(ctx) + 1):
    best = max((lb[i] + le[j], i, j) for i in range(len(ctx)) for j in range(i, min(len(ctx), i + L)))
    spans[L] = {"j1": best[1], "j2": best[2], "score": best[0], "text": " ".join(ctx[best[1]:best[2] + 1])}
    print(f"  max length {L:2d}: '{spans[L]['text']}' score {best[0]:.3f}  p_beg {math.exp(lb[best[1]]):.3f} p_end {math.exp(le[best[2]]):.3f}")
assert ie < ib and spans[12]["text"] == "14 March 1879"
out["span"] = {"ctx": ctx, "query": "When was Einstein born ?", "beg": beg, "end": end,
               "p_beg": np.exp(lb).tolist(), "p_end": np.exp(le).tolist(), "argmax": [ib, ie], "best": spans}

(BOOK / "data" / "ch01-numbers.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("\nwrote data/ch01-numbers.json")
