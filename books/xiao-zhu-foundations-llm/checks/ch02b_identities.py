#!/usr/bin/env python3
"""Xiao & Zhu, Sections 2.3-2.4 (long sequence modeling): every derived number on the ch02b page.

    python3 books/xiao-zhu-foundations-llm/checks/ch02b_identities.py | tee books/xiao-zhu-foundations-llm/data/ch02b-identities-2026-11-29.txt

Writes data/ch02b-identities.json. checks/ch02b_data.py merges it with the extrapolation run into
assets/ch02b-data.js. Deterministic (fixed seeds), numpy only, runs in well under a second.

Each block checks one equation or figure of the book against a second route: a direct computation,
a closed form, or the book's own figure. Residuals are printed; an assertion fails the script if a
residual is larger than rounding error.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
R = {"meta": {"numpy": np.__version__, "python": sys.version.split()[0], "date": "2026-11-29"}}


def log(*a):
    print(*a, flush=True)


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


# ---------------------------------------------------------------- 2.3.1 sequence parallelism (2.40)-(2.44)
def seq_parallel():
    log("## (2.43)-(2.44) attention with K and V split across n_u nodes")
    rng = np.random.default_rng(0)
    m, d, nu = 12, 8, 3
    q, K, V = rng.normal(size=d), rng.normal(size=(m, d)), rng.normal(size=(m, d))
    beta = K @ q / math.sqrt(d)                                  # (2.41), no mask: the query sees all 12 keys
    full = softmax(beta) @ V                                     # (2.40) with (2.42)
    parts = np.array_split(np.arange(m), nu)
    sums = [np.exp(beta[p]).sum() for p in parts]                # each node: its share of the denominator
    nums = [np.exp(beta[p]) @ V[p] for p in parts]               # each node: its share of (2.44), unnormalised
    naive = sum(nums) / sum(sums)                                # all-reduce both, then divide: the book's recipe
    res = float(np.abs(naive - full).max())
    log(f"m={m} d={d} n_u={nu}: book's partial sums vs full softmax   max |diff| = {res:.1e}")
    assert res < 1e-12

    # The same recipe in half precision with realistic logit sizes: exp overflows. Every engine subtracts a max.
    big = beta * 9.0                                             # scores of order 10-30, common in trained models
    with np.errstate(over="ignore", invalid="ignore"):
        h = [np.exp(big[p].astype(np.float16)) for p in parts]
        naive16 = sum((hh.astype(np.float16)[:, None] * V[p].astype(np.float16)).sum(0) for hh, p in zip(h, parts)) / sum(hh.sum() for hh in h)
    # stable merge: each node sends (max, sum, unnormalised output) and the merge rescales
    ms = [big[p].max() for p in parts]
    M = max(ms)
    s = sum(np.exp(big[p] - M).sum() for p in parts)
    o = sum(np.exp(big[p] - M) @ V[p] for p in parts)
    stable = o / s
    ref = softmax(big) @ V
    overflow = int(np.isnan(naive16).sum() + np.isinf(naive16).sum())
    res_s = float(np.abs(stable - ref).max())
    log(f"scores x9 (largest score {big.max():.1f}; float16 exp overflows above {math.log(65504):.2f}):")
    log(f"   naive float16 partial sums: {overflow} of {d} outputs are inf/nan;  max-subtracted merge: max |diff| = {res_s:.1e}")
    assert res_s < 1e-12 and overflow > 0
    # a small worked example for the scene: 6 scores over 3 nodes
    ex_beta = np.array([1.2, -0.3, 2.1, 0.4, 0.9, -1.0])
    ex_v = np.array([1.0, 0.0, 2.0, -1.0, 0.5, 3.0])            # one value per key, so outputs are numbers
    ex_parts = [[0, 1], [2, 3], [4, 5]]
    loc = [{"max": float(ex_beta[p].max()), "sum": float(np.exp(ex_beta[p]).sum()), "num": float(np.exp(ex_beta[p]) @ ex_v[p])} for p in ex_parts]
    out = sum(l["num"] for l in loc) / sum(l["sum"] for l in loc)
    direct = float(softmax(ex_beta) @ ex_v)
    log(f"worked example (6 keys, 3 nodes): node sums {[round(l['sum'], 4) for l in loc]}  "
        f"node numerators {[round(l['num'], 4) for l in loc]}  -> {out:.6f}; direct softmax {direct:.6f}")
    R["seqpar"] = {"m": m, "d": d, "nu": nu, "residual": res, "fp16_bad": overflow, "stable_residual": res_s,
                   "fp16_limit": math.log(65504), "fp32_limit": math.log(np.finfo(np.float32).max),
                   "example": {"beta": ex_beta.tolist(), "v": ex_v.tolist(), "parts": ex_parts, "nodes": loc, "out": out, "direct": direct}}


# ---------------------------------------------------------------- 2.3.2 sparse and linear attention
def sparse_linear():
    log("\n## (2.48) sparse attention renormalises over G, so every kept weight grows")
    rng = np.random.default_rng(1)
    i, d = 9, 4
    q, K = rng.normal(size=d), rng.normal(size=(i + 1, d))
    a = softmax(K @ q / math.sqrt(d))
    G = [0, i - 2, i - 1, i]                                     # first token plus a window of 3
    a2 = softmax((K @ q / math.sqrt(d))[G])
    ratio = a2 / a[G]
    log(f"i={i}, G={G}: kept weights {np.round(a[G], 4).tolist()} -> {np.round(a2, 4).tolist()}; each multiplied by 1/{a[G].sum():.4f} = {ratio[0]:.4f}")
    assert np.allclose(ratio, 1 / a[G].sum()) and (a2 > a[G]).all()
    R["sparse"] = {"G": G, "before": a[G].tolist(), "after": a2.tolist(), "kept_mass": float(a[G].sum())}

    log("\n## (2.49)-(2.51) linear attention: the recurrence equals the causal parallel form")
    m, d = 50, 8
    Q, K, V = rng.normal(size=(m, d)), rng.normal(size=(m, d)), rng.normal(size=(m, d))
    phi = lambda x: np.where(x > 0, x + 1.0, np.exp(x))         # elu(x) + 1, Katharopoulos et al. (2020)
    Qp, Kp = phi(Q), phi(K)
    mu, nu, rec = np.zeros((d, d)), np.zeros(d), []
    for t in range(m):
        mu = mu + np.outer(Kp[t], V[t])                          # (2.50): k'_i^T v_i is d x d with row vectors
        nu = nu + Kp[t]                                          # (2.51)
        rec.append((Qp[t] @ mu) / (Qp[t] @ nu))                  # (2.49)
    rec = np.array(rec)
    W = np.tril(Qp @ Kp.T)                                       # causal, no softmax
    par = (W @ V) / W.sum(1, keepdims=True)
    res = float(np.abs(rec - par).max())
    log(f"m={m}, d={d}, phi = elu+1: recurrent vs parallel   max |diff| = {res:.1e}; state size {d * d + d} numbers at every step")
    assert res < 1e-10
    R["linear"] = {"m": m, "d": d, "residual": res, "state": d * d + d}

    log("\n## (2.57) the cumulative average as a recursion")
    kv = rng.normal(size=(20, 3))
    mem = kv[0].copy()
    for t in range(1, 20):
        mem = (kv[t] + t * mem) / (t + 1)
    res = float(np.abs(mem - kv.mean(0)).max())
    log(f"20 steps: recursion vs mean of all 20   max |diff| = {res:.1e}")
    assert res < 1e-12
    R["cumavg_residual"] = res


# ---------------------------------------------------------------- 2.3.3 k-NN LM (2.67)-(2.68)
def knn_lm():
    log("\n## (2.67)-(2.68) the k-NN distribution, as printed and as in Khandelwal et al. (2020)")
    vocab = ["cat", "dog", "mat", "sat", "the", "on"]
    # k = 4 neighbours of h_i in the datastore: (distance, next token). Two of them predict "mat".
    nbrs = [(1.0, "mat"), (1.5, "mat"), (2.0, "sat"), (3.0, "dog")]
    lm = np.array([0.05, 0.10, 0.30, 0.25, 0.20, 0.10])
    # as printed: d_v is the distance when w_j equals the v-th word, 0 otherwise; one d per word (we take the nearest)
    d_book = np.zeros(len(vocab))
    for dist, w in sorted(nbrs, reverse=True):
        d_book[vocab.index(w)] = dist
    p_book = softmax(-d_book)
    # Khandelwal et al.: p_kNN(y) proportional to the sum of exp(-d) over the neighbours whose target is y; 0 otherwise
    p_knn = np.zeros(len(vocab))
    for dist, w in nbrs:
        p_knn[vocab.index(w)] += math.exp(-dist)
    p_knn /= p_knn.sum()
    lam = 0.25
    mix = lam * p_knn + (1 - lam) * lm
    mix_book = lam * p_book + (1 - lam) * lm
    fmt = lambda p: "  ".join(f"{w} {x:.3f}" for w, x in zip(vocab, p))
    log("neighbours (distance, target):", nbrs)
    log("as printed  :", fmt(p_book))
    log("paper       :", fmt(p_knn))
    log("LM          :", fmt(lm))
    log(f"mix lambda={lam}:", fmt(mix), f"  (with the as-printed form: {fmt(mix_book)})")
    assert p_book[vocab.index("cat")] > p_book[vocab.index("mat")]   # the slip: an unretrieved word beats the nearest
    R["knn"] = {"vocab": vocab, "nbrs": nbrs, "lm": lm.tolist(), "p_book": p_book.tolist(), "p_knn": p_knn.tolist(),
                "lam": lam, "mix": mix.tolist(), "mix_book": mix_book.tolist()}


# ---------------------------------------------------------------- 2.3.4 KV cache sizes
def kv_cache():
    log("\n## 2.3.4 KV-cache size: 2 (K and V) x L x n_kv x d_h x m x bytes")
    # Published configurations (config.json of each release). n_kv = number of key/value heads.
    cfgs = [
        ("Llama 2 7B (MHA)", 32, 32, 32, 128, None),
        ("Llama 2 70B (GQA)", 80, 64, 8, 128, None),
        ("Llama 3 8B (GQA)", 32, 32, 8, 128, None),
        ("Llama 3 70B (GQA)", 80, 64, 8, 128, None),
        ("Mistral 7B (GQA, window 4096)", 32, 32, 8, 128, 4096),
    ]
    out = []
    for name, L, tau, nkv, dh, win in cfgs:
        per_tok = 2 * L * nkv * dh * 2                           # bf16: 2 bytes
        row = {"name": name, "L": L, "tau": tau, "nkv": nkv, "dh": dh, "window": win, "per_token_bytes": per_tok,
               "gib_at_32k": per_tok * 32768 / 2**30, "gib_at_128k": per_tok * 131072 / 2**30,
               "mha_gib_at_128k": 2 * L * tau * dh * 2 * 131072 / 2**30}
        out.append(row)
        log(f"{name:32s} L={L:3d} tau={tau:3d} n_kv={nkv:3d} d_h={dh}: {per_tok / 1024:6.0f} KiB/token  "
            f"{row['gib_at_32k']:6.1f} GiB at 32K  {row['gib_at_128k']:6.1f} GiB at 128K (MHA would be {row['mha_gib_at_128k']:.0f})")
    R["kv"] = out


# ---------------------------------------------------------------- 2.3.5.1 T5 buckets (2.79), Figs 2.10 and 2.11
def t5_buckets():
    log("\n## (2.79) T5 buckets against Fig. 2.11(a) (n_b = 3, dist_max = 5) and Fig. 2.10 (n_b = 32, dist_max = 1024)")

    def b(o, nb, dmax, half, mult):
        if o < half:
            return o
        return min(nb, half + math.floor((math.log(o) - math.log(half)) / (math.log(dmax) - math.log(half)) * mult))

    def ranges(f, hi=4000):
        r = {}
        for o in range(hi):
            r.setdefault(f(o), []).append(o)
        return {k: [v[0], v[-1]] for k, v in r.items()}

    fig211 = [0, 1, 2, 2, 3, 3, 3]                               # read from the figure: u0 u1 u2 u2 u3 u3 u3
    got = [b(o, 3, 5, 2, 2) for o in range(7)]
    log(f"n_b=3: (n_b+1)/2 = 2 exactly. offsets 0..6 -> buckets {got}; Fig. 2.11(a) shows {fig211}")
    assert got == fig211
    fig210 = {16: [16, 20], 17: [21, 26], 18: [27, 33], 32: [802, None]}
    variants = {"half 16, factor 16 (n_b/2 both places)": (16, 16), "half 16, factor 16.5": (16, 16.5),
                "half 16.5, factor 16.5 (as printed)": (16.5, 16.5), "half 16, factor 17": (16, 17)}
    R["t5"] = {"fig211": got, "fig210": {"16": "16-20", "17": "21-26", "18": "27-33", "32": "802-inf"}, "variants": {}}
    for name, (half, mult) in variants.items():
        r = ranges(lambda o: b(o, 32, 1024, half, mult))
        keys = sorted(k for k in r if k >= 16)
        show = {str(k): r[k] for k in keys[:3] + keys[-1:]}
        match = (r.get(16) == fig210[16] and r.get(17) == fig210[17] and r.get(18) == fig210[18] and r.get(32, [0])[0] == 802)
        log(f"n_b=32 {name:42s}: {show}  {'MATCHES Fig. 2.10' if match else ''}")
        R["t5"]["variants"][name] = {"ranges": show, "match": match, "last_start": r[max(r)][0]}
    # T5's own code (unidirectional case): num_buckets = 32, max_exact = 16, buckets 0..31, max_distance = 128.
    def t5_code(o, num_buckets=32, max_distance=128):
        max_exact = num_buckets // 2
        if o < max_exact:
            return o
        val = max_exact + int(math.log(o / max_exact) / math.log(max_distance / max_exact) * (num_buckets - max_exact))
        return min(val, num_buckets - 1)
    same = all(t5_code(o) == b(o, 31, 128, 16, 16) for o in range(5000))
    log(f"T5 code (32 buckets 0..31, max_distance 128) vs (2.79) with n_b = 31, dist_max = 128 over offsets 0..4999: {'identical' if same else 'DIFFERENT'}")
    assert same
    R["t5"]["t5_code_is_nb31"] = same
    # the full table for the widget's default setting, as the formula reads with n_b/2 in both places
    R["t5"]["table_32_1024"] = {str(k): v for k, v in ranges(lambda o: b(o, 32, 1024, 16, 16)).items()}


# ---------------------------------------------------------------- 2.3.5.2 ALiBi slopes (2.84)
def alibi():
    log("\n## (2.84) ALiBi slopes: as printed, 1/2^(8/k), against Press et al. (2022), 2^(-8k/n)")
    R["alibi"] = {}
    for n in (8, 16):
        book = [2 ** (-8 / k) for k in range(1, n + 1)]
        paper = [2 ** (-8 * k / n) for k in range(1, n + 1)]
        ratios = [book[k + 1] / book[k] for k in range(n - 1)]
        log(f"n_head={n}: book {[round(x, 4) for x in book]}")
        log(f"          paper {[round(x, 4) for x in paper]}")
        log(f"          book's ratios between neighbours {round(min(ratios), 3)}..{round(max(ratios), 3)} (not constant); paper's ratio {2 ** (-8 / n):.4f}")
        R["alibi"][str(n)] = {"book": book, "paper": paper}


# ---------------------------------------------------------------- 2.3.5.3 RoPE (2.86)-(2.94)
def rope():
    log("\n## (2.86)-(2.94) rotary embeddings")
    rng = np.random.default_rng(3)

    def Rm(a):                                                   # the book's row-vector rotation matrix (2.86)
        return np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])

    x, y = rng.normal(size=2), rng.normal(size=2)
    th = 0.3
    worst = 0.0
    for t, s in [(2, 4), (9, 11), (100, 102), (7, 3), (1000, 998)]:
        lhs = (x @ Rm(t * th)) @ (y @ Rm(s * th))
        rhs = x @ Rm((t - s) * th) @ y
        cx, cy = complex(*x) * np.exp(1j * t * th), complex(*y) * np.exp(1j * s * th)
        herm = (cx * np.conj(cy)).real                           # (2.89): the real part is the dot product
        worst = max(worst, abs(lhs - rhs), abs(lhs - herm))
    log(f"2-D: x R_t (y R_s)^T vs x R_(t-s) y^T vs Re<C(x,t), C(y,s)> over 5 position pairs   max |diff| = {worst:.1e}")
    assert worst < 1e-12

    d, b = 64, 10000.0
    theta = b ** (-2 * np.arange(d // 2) / d)                    # (2.97) with k-1 = 0..d/2-1

    def ro_block(v, t):                                          # (2.92)
        out = np.empty_like(v)
        for k in range(d // 2):
            out[2 * k:2 * k + 2] = v[2 * k:2 * k + 2] @ Rm(t * theta[k])
        return out

    def ro_elem(v, t):                                           # (2.93)
        c, s_ = np.repeat(np.cos(t * theta), 2), np.repeat(np.sin(t * theta), 2)
        rot = np.empty_like(v)
        rot[0::2], rot[1::2] = -v[1::2], v[0::2]
        return v * c + rot * s_

    q, k = rng.normal(size=d), rng.normal(size=d)
    e1 = max(float(np.abs(ro_block(q, t) - ro_elem(q, t)).max()) for t in (0, 1, 17, 500))
    dots = [float(ro_elem(q, t) @ ro_elem(k, t - 5)) for t in (5, 50, 500, 5000)]
    e2 = max(dots) - min(dots)
    log(f"d={d}: (2.92) block form vs (2.93) element-wise form   max |diff| = {e1:.1e}")
    log(f"d={d}: q.k at offset 5, query at positions 5, 50, 500, 5000: {[round(v, 10) for v in dots]}  spread {e2:.1e}")
    norms = [np.linalg.norm(ro_elem(q, t)) - np.linalg.norm(q) for t in (1, 100, 10000)]
    log(f"norm change after rotating to positions 1, 100, 10000: {max(map(abs, norms)):.1e}")
    assert e1 < 1e-12 and e2 < 1e-9
    R["rope"] = {"residual_2d": worst, "block_vs_elem": e1, "offset_spread": e2, "dots": dots}

    # Fig. 2.12(c): cat at 2 and sleeping at 4, cat at 9 and sleeping at 11: same angle between them
    R["rope"]["fig212"] = {"theta": th}


# ---------------------------------------------------------------- 2.3.5.4 position interpolation (2.97)-(2.104)
def interpolation():
    log("\n## (2.97)-(2.104) linear position interpolation and base scaling")
    d, b, ml, m = 128, 10000.0, 4096, 16384
    s = m / ml
    k = np.arange(1, d // 2 + 1)
    T = 2 * math.pi * b ** (2 * (k - 1) / d)                     # (2.98)
    T_pi = s * T                                                 # (2.99)
    lam = s ** (d / (d - 2))                                     # (2.102)
    T_ntk = 2 * math.pi * (lam * b) ** (2 * (k - 1) / d)         # periods of theta' (2.104)
    log(f"d={d}, b={b:g}, m_l={ml}, m={m}: lambda = (m/m_l)^(d/(d-2)) = {lam:.4f}")
    log(f"last dimension k=d/2: base-scaled period {T_ntk[-1]:.1f} vs interpolated period {T_pi[-1]:.1f}  (equal by construction of (2.101))")
    assert abs(T_ntk[-1] / T_pi[-1] - 1) < 1e-12
    stretch = T_ntk / T
    log(f"period stretch per dimension, base scaling: k=1 {stretch[0]:.3f}, k=16 {stretch[15]:.3f}, k=32 {stretch[31]:.3f}, k=48 {stretch[47]:.3f}, k=64 {stretch[-1]:.3f};"
        f" interpolation stretches every dimension by {s:g}")
    n_long = int((T > ml).sum())
    log(f"dimensions whose period exceeds m_l = {ml} (never complete a cycle in training): {n_long} of {d // 2}; smallest period {T[0]:.2f} positions")
    # the gap between neighbouring positions: interpolation shrinks it by s in the fastest dimension
    log(f"angle step in the fastest dimension: {1.0:.3f} rad per position; after interpolation {1 / s:.3f} rad")
    R["interp"] = {"d": d, "b": b, "ml": ml, "m": m, "lam": lam, "stretch": stretch.tolist(), "periods": T.tolist(), "n_long": n_long}

    # Long-term decay (Su et al. 2024, Sec. 3.4.3): mean over dimensions of cos((i-j) theta_k), q = k = all ones
    dist = np.unique(np.round(np.geomspace(1, 65536, 400)).astype(int))
    th = b ** (-2 * np.arange(d // 2) / d)
    decay = [float(np.cos(np.outer(dist, th)).mean(1)[i]) for i in range(len(dist))]
    R["interp"]["decay"] = {"dist": dist.tolist(), "y": decay}


def main():
    seq_parallel()
    sparse_linear()
    knn_lm()
    kv_cache()
    t5_buckets()
    alibi()
    rope()
    interpolation()
    out = HERE / "data" / "ch02b-identities.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(R, separators=(",", ":")), encoding="utf-8")
    log(f"\nwrote data/ch02b-identities.json ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
