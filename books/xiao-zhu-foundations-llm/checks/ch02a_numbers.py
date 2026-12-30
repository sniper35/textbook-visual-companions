#!/usr/bin/env python3
"""Every computed number on the ch02a page that does not come from training a model.

    python3 books/xiao-zhu-foundations-llm/checks/ch02a_numbers.py            # uses the cached configs
    python3 books/xiao-zhu-foundations-llm/checks/ch02a_numbers.py --refresh  # re-fetch config.json files

1. Table 2.2: parameter counts recomputed from each model's published config.json (cached in
   data/ch02a-configs.json, fetched 2026-11-29 from huggingface.co; mirrors named where the original is
   gated), once with the book's KV-head numbers and once with the config's.
2. (2.36)-(2.39): Kaplan's L(N), L(D) and Chinchilla's L(N, D) at the sizes of Table 2.2, and the
   compute-optimal split of Chinchilla's law in closed form, checked against a numerical search.
3. The worked numbers of the scenes (chain rule, causal attention, LayerNorm and RMSNorm, data
   parallelism, pipeline bubbles, the ranking loss), computed a second way.
4. Floating-point addition in float16 is not associative (Section 2.2.3).
Log: data/ch02a-numbers-2026-11-29.txt.  Results: data/ch02a-numbers.json -> assets/ch02a-data.js.
"""
import json
import math
import sys
import urllib.request
from itertools import combinations
from pathlib import Path

import numpy as np

BOOK = Path(__file__).resolve().parents[1]
DATE = "2026-11-29"
CACHE = BOOK / "data/ch02a-configs.json"
OUT = []


def log(s=""):
    print(s)
    OUT.append(s)


# ----------------------------------------------------------------------------------- 1. Table 2.2
# name, nominal size (B), book's L, d, heads "Q/KV", config repo (None: from the paper), FFN kind, tied embeddings
TABLE = [
    ("GPT-1", 0.117, 12, 768, "12/12", "openai-community/openai-gpt", "plain", True),
    ("GPT-2", 1.5, 48, 1600, "25/25", "openai-community/gpt2-xl", "plain", True),
    ("GPT-3", 175, 96, 12288, "96/96", None, "plain", True),
    ("LLaMA2-7B", 7, 32, 4096, "32/32", "NousResearch/Llama-2-7b-hf", "gated", False),
    ("LLaMA2-13B", 13, 40, 5120, "40/40", "NousResearch/Llama-2-13b-hf", "gated", False),
    ("LLaMA2-70B", 70, 80, 8192, "64/64", "NousResearch/Llama-2-70b-hf", "gated", False),
    ("LLaMA3.1-8B", 8, 32, 4096, "32/8", "NousResearch/Meta-Llama-3.1-8B", "gated", False),
    ("LLaMA3.1-70B", 70, 80, 8192, "64/8", "unsloth/Meta-Llama-3.1-70B", "gated", False),
    ("LLaMA3.1-405B", 405, 126, 16384, "128/8", "unsloth/Meta-Llama-3.1-405B-Instruct-bnb-4bit", "gated", False),
    ("Gemma2-2B", 2, 26, 2304, "8/4", "unsloth/gemma-2-2b", "gated", True),
    ("Gemma2-9B", 9, 42, 3584, "16/8", "unsloth/gemma-2-9b", "gated", True),
    ("Gemma2-27B (book: 37B)", 27, 46, 4608, "32/16", "unsloth/gemma-2-27b", "gated", True),
    ("Qwen2.5-0.5B", 0.5, 24, 896, "14/2", "Qwen/Qwen2.5-0.5B", "gated", True),
    ("Qwen2.5-7B", 7, 28, 3584, "28/4", "Qwen/Qwen2.5-7B", "gated", False),
    ("Qwen2.5-72B", 72, 80, 8192, "64/8", "Qwen/Qwen2.5-72B", "gated", False),
    ("Falcon-7B", 7, 32, 4544, "71/71", "tiiuae/falcon-7b", "plain", True),
    ("Falcon-40B", 40, 60, 8192, "128/128", "tiiuae/falcon-40b", "plain", True),
    ("Falcon-180B", 180, 80, 14848, "232/232", None, "plain", True),
    ("Mistral-7B", 7, 32, 4096, "32/32", "mistralai/Mistral-7B-v0.1", "gated", False),
]
# Configs not available as a public file: from the papers.
PAPER = {
    "GPT-3": dict(hidden_size=12288, num_hidden_layers=96, num_attention_heads=96, num_key_value_heads=96,
                  intermediate_size=4 * 12288, vocab_size=50257, n_positions=2048, src="Brown et al. 2020, Table 2.1"),
    "Falcon-180B": dict(hidden_size=14848, num_hidden_layers=80, num_attention_heads=232, num_key_value_heads=8,
                        intermediate_size=4 * 14848, vocab_size=65024, src="Almazrouei et al. 2023 (config file is gated)"),
}
# Training tokens reported by each paper (for the Chinchilla map). None: not disclosed.
TOKENS = {"GPT-3": 300e9, "LLaMA2-7B": 2e12, "LLaMA2-13B": 2e12, "LLaMA2-70B": 2e12, "LLaMA3.1-8B": 15e12,
          "LLaMA3.1-70B": 15e12, "LLaMA3.1-405B": 15.6e12, "Gemma2-2B": 2e12, "Gemma2-9B": 8e12, "Gemma2-27B (book: 37B)": 13e12,
          "Qwen2.5-0.5B": 18e12, "Qwen2.5-7B": 18e12, "Qwen2.5-72B": 18e12, "Falcon-7B": 1.5e12, "Falcon-40B": 1e12,
          "Falcon-180B": 3.5e12}


def fetch(repo):
    url = f"https://huggingface.co/{repo}/resolve/main/config.json"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "companion-check"}), timeout=20) as r:
        return json.load(r)


def norm_cfg(c):
    g = lambda *ks, default=None: next((c[k] for k in ks if k in c), default)
    d, nh = g("hidden_size", "n_embd"), g("num_attention_heads", "n_head")
    kv = g("num_key_value_heads", "num_kv_heads", "n_head_kv")
    if kv is None:
        kv = 1 if c.get("multi_query") else nh
    return dict(d=d, L=g("num_hidden_layers", "n_layer"), nh=nh, kv=kv, hd=g("head_dim", default=d // nh),
                ff=g("intermediate_size", default=4 * d), V=g("vocab_size"), pos=g("n_positions", default=0))


def params(c, kind, tied, kv=None):
    kv = c["kv"] if kv is None else kv
    d, hd = c["d"], c["hd"]
    attn = d * c["nh"] * hd * 2 + 2 * d * kv * hd          # W_q, W_head; W_k, W_v
    ffn = (3 if kind == "gated" else 2) * d * c["ff"]
    emb = c["V"] * d * (1 if tied else 2) + c["pos"] * d
    return c["L"] * (attn + ffn) + emb, c["L"] * (attn + ffn)


def table22(refresh):
    cache = json.loads(CACHE.read_text()) if CACHE.exists() and not refresh else {}
    if refresh or not cache:
        for name, *_r, repo, _k, _t in TABLE:
            if repo:
                try:
                    cache[repo] = fetch(repo)
                except Exception as e:  # noqa: BLE001
                    log(f"  fetch failed for {repo}: {e}")
        CACHE.write_text(json.dumps(cache, indent=1))
    log("1. Table 2.2 recomputed. Weights of every matrix and embedding; norms and biases left out (< 0.1%).")
    log(f"{'model':24s} {'nominal':>8s} {'book Q/KV':>10s} {'config Q/KV':>11s} {'params, config':>15s} {'params, book KV':>16s}  source")
    rows = []
    for name, nominal, L, d, heads, repo, kind, tied in TABLE:
        raw = cache.get(repo) if repo else PAPER[name]
        c = norm_cfg(raw)
        bq, bkv = (int(v) for v in heads.split("/"))
        p_cfg, p_nonemb = params(c, kind, tied)
        p_book, _ = params(c, kind, tied, kv=bkv)
        agree = (c["L"], c["d"], c["nh"]) == (L, d, bq)
        src = f"huggingface.co/{repo}" if repo else raw["src"]
        log(f"{name:24s} {nominal:>7}B {heads:>10s} {c['nh']:>5d}/{c['kv']:<5d} {p_cfg / 1e9:>14.2f}B {p_book / 1e9:>15.2f}B  {src}"
            f"{'' if agree else '   L/d/heads DIFFER'}{'' if bkv == c['kv'] else '   <- KV heads differ'}")
        rows.append(dict(name=name, nominal=nominal, L=c["L"], d=c["d"], q=c["nh"], kv=c["kv"], book_kv=bkv, hd=c["hd"],
                         params=p_cfg, params_book=p_book, nonemb=p_nonemb, tokens=TOKENS.get(name), src=src,
                         kv_bytes_per_token=2 * c["L"] * c["kv"] * c["hd"] * 2))
    return rows


# Current open-weight families for "Since the book": (name, released, repo).
CURRENT = [("Qwen3-8B", "2025-04", "Qwen/Qwen3-8B"), ("Qwen3-235B-A22B", "2025-04", "Qwen/Qwen3-235B-A22B"),
           ("Gemma 3 27B", "2025-03", "unsloth/gemma-3-27b-pt"), ("Llama 4 Maverick", "2025-04", "unsloth/Llama-4-Maverick-17B-128E-Instruct"),
           ("gpt-oss-120b", "2025-08", "openai/gpt-oss-120b"), ("DeepSeek-V3", "2024-12", "deepseek-ai/DeepSeek-V3")]


def current(refresh):
    cache = json.loads(CACHE.read_text())
    for _n, _d, repo in CURRENT:
        if refresh or repo not in cache:
            cache[repo] = fetch(repo)
    CACHE.write_text(json.dumps(cache, indent=1))
    log()
    log("1b. Current open-weight families (config.json as fetched; text_config where the model is multimodal)")
    rows = []
    for name, date, repo in CURRENT:
        c = cache[repo].get("text_config", cache[repo])
        n = norm_cfg(c)
        experts = c.get("num_experts") or c.get("num_local_experts") or c.get("n_routed_experts")
        act = c.get("num_experts_per_tok")
        row = dict(name=name, date=date, L=n["L"], d=n["d"], q=n["nh"], kv=n["kv"], hd=n["hd"], V=n["V"],
                   experts=experts, active=act, mla=c.get("kv_lora_rank"), act_fn=c.get("hidden_act") or c.get("hidden_activation"),
                   src=f"huggingface.co/{repo}")
        rows.append(row)
        log(f"  {name:18s} {date}  L={n['L']:3d} d={n['d']:5d} heads {n['nh']}/{n['kv']} head_dim {n['hd']}  |V|={n['V']:,}"
            f"  experts {experts or '-'} (active {act or '-'})  {'MLA latent ' + str(row['mla']) if row['mla'] else ''}  {row['act_fn']}")
    return rows


# ----------------------------------------------------------------------------------- 2. scaling laws
def kaplan_N(N):
    return (N / 8.8e13) ** -0.076


def kaplan_D(D):
    return (D / 5.4e13) ** -0.095


CH = dict(A=406.4, B=410.7, E=1.69, alpha=0.34, beta=0.28)             # (2.39), Hoffmann et al. 2022
BES = dict(A=482.01, B=2085.43, E=1.8172, alpha=0.3478, beta=0.3658)   # Besiroglu et al. 2024 refit


def chin(N, D, p=CH):
    return p["E"] + p["A"] / N ** p["alpha"] + p["B"] / D ** p["beta"]


def optimum(C, p=CH):
    """Minimise L(N, D) subject to 6 N D = C. Setting dL/dN = 0 along D = C/(6N) gives
    alpha A N^-alpha = beta B D^-beta, so N = G (C/6)^(beta/(alpha+beta)) with G = (alpha A / (beta B))^(1/(alpha+beta))."""
    a, b = p["alpha"], p["beta"]
    G = (a * p["A"] / (b * p["B"])) ** (1 / (a + b))
    N = G * (C / 6) ** (b / (a + b))
    return N, C / (6 * N)


def scaling(rows):
    log()
    log("2. Scaling laws (2.36)-(2.39)")
    for C in (1e21, 5.76e23, 3.8e25):
        N, D = optimum(C)
        grid = np.logspace(math.log10(N) - 2, math.log10(N) + 2, 400001)
        Nn = grid[np.argmin(chin(grid, C / (6 * grid)))]
        N2, D2 = optimum(C, BES)
        log(f"  C = {C:.2e} FLOPs: (2.39) optimum N = {N / 1e9:.2f}B, D = {D / 1e9:.0f}B, D/N = {D / N:.1f}"
            f"  (grid search N = {Nn / 1e9:.2f}B, rel. diff {abs(Nn / N - 1):.1e});  Besiroglu refit: N = {N2 / 1e9:.1f}B, D/N = {D2 / N2:.1f}")
    log(f"  exponent of N_opt in C: (2.39) {CH['beta'] / (CH['alpha'] + CH['beta']):.3f}; refit {BES['beta'] / (BES['alpha'] + BES['beta']):.3f}")
    log("  Table 2.2 models on (2.39), with each paper's training tokens:")
    for r in rows:
        if r["tokens"]:
            r["chin_loss"] = chin(r["params"], r["tokens"])
            r["tpp"] = r["tokens"] / r["params"]
            r["kaplan_loss"] = kaplan_N(r["nonemb"])
            log(f"    {r['name']:24s} N = {r['params'] / 1e9:7.2f}B  D = {r['tokens'] / 1e12:5.2f}T  D/N = {r['tpp']:7.1f}"
                f"  L(N,D) = {r['chin_loss']:.3f}  Kaplan L(N_non-emb) = {r['kaplan_loss']:.3f}")
    # Kaplan's formulas at a few points, and the book's Fig 2.4 axis values
    for N in (1e5, 1e7, 1e9):
        log(f"  Kaplan L(N = {N:.0e}) = {kaplan_N(N):.3f}")
    for D in (1e8, 1e9):
        log(f"  Kaplan L(D = {D:.0e}) = {kaplan_D(D):.3f}")
    return dict(chinchilla=CH, besiroglu=BES)


# ----------------------------------------------------------------------------------- 3. scene numbers
def scenes():
    log()
    log("3. Worked numbers in the scenes")
    out = {}
    # Scene 1: chain rule, Table 2.1
    steps = [0.4, 0.5, 0.6, 0.7]
    prod, logsum = 1.0, 0.0
    for p in steps:
        prod *= p
        logsum += math.log(p)
    log(f"  chain rule: 1 x 0.4 x 0.5 x 0.6 x 0.7 = {prod:.4f};  sum of logs {logsum:.4f}, exp {math.exp(logsum):.4f}")
    out["chain"] = dict(prod=prod, logsum=logsum)
    # Scene 2: causal attention, one head, m = 4, d = 2
    Q = np.array([[1, 1], [2, 0], [0, 2], [1, -1]], float)
    K = np.array([[1, 0], [0, 1], [1, 1], [-1, 1]], float)
    V = np.array([[1, 0], [0, 1], [1, 1], [2, 0]], float)
    S = Q @ K.T / math.sqrt(2)
    M = np.triu(np.full((4, 4), -np.inf), 1)
    A = np.exp(S + M - (S + M).max(1, keepdims=True))
    A /= A.sum(1, keepdims=True)
    O = A @ V
    # a second route: one query at a time, over its own prefix only
    O2 = np.array([[sum(w * V[k] for k, w in enumerate(np.exp(S[i, :i + 1]) / np.exp(S[i, :i + 1]).sum()))][0] for i in range(4)])
    log("  attention scores QK^T/sqrt(2):\n" + "\n".join("    " + " ".join(f"{v:7.3f}" for v in row) for row in S))
    log("  weights alpha (row = query i):\n" + "\n".join("    " + " ".join(f"{v:7.3f}" for v in row) for row in A))
    log("  output alpha V:\n" + "\n".join("    " + " ".join(f"{v:7.3f}" for v in row) for row in O))
    log(f"  prefix-by-prefix route agrees to {np.abs(O - O2).max():.1e}")
    out["attention"] = dict(S=S.round(4).tolist(), A=A.round(4).tolist(), O=O.round(4).tolist())
    # Scene: LayerNorm and RMSNorm of h = (2, 4, 6, 12), alpha = 1, beta = 0, eps = 0
    h = np.array([2.0, 4.0, 6.0, 12.0])
    mu, sd, rms = h.mean(), h.std(), math.sqrt((h ** 2).mean())
    log(f"  LayerNorm: mean {mu}, sd {sd:.4f} -> {np.round((h - mu) / sd, 3)};  RMSNorm: rms {rms:.4f} -> {np.round(h / rms, 3)}")
    out["norm"] = dict(mu=mu, sd=sd, rms=rms)
    # Scene: data parallelism. theta = 1, loss (theta x - y)^2 summed, x = 1..4, y = 2, 3, 7, 8
    x, y, th = np.array([1, 2, 3, 4.0]), np.array([2, 3, 7, 8.0]), 1.0
    g = 2 * (th * x - y) * x
    eps = 1e-6
    num = (((th + eps) * x - y) ** 2).sum() - (((th - eps) * x - y) ** 2).sum()
    log(f"  data parallel: per-sample gradients {g}; worker 1 {g[:2].sum()}, worker 2 {g[2:].sum()}, total {g.sum()}"
        f"  (central difference {num / (2 * eps):.4f});  lr 0.01 -> theta {th - 0.01 * g.sum():.2f}")
    out["dp"] = dict(g=g.tolist())
    # Pipeline bubbles: GPipe-style schedule, L workers, k micro-batches, equal slot lengths
    log("  pipeline idle fraction (L - 1)/(k + L - 1), checked by laying out the schedule slot by slot:")
    pipe = {}
    for L in (4,):
        for k in (1, 3, 8, 12, 32):
            busy, T = 0, 2 * (k + L - 1)
            for w in range(L):
                fw = set(range(w, w + k))
                bw = set(range(T - 1 - w - (k - 1), T - w))
                busy += len(fw) + len(bw)
            frac = 1 - busy / (L * T)
            assert abs(frac - (L - 1) / (k + L - 1)) < 1e-12
            pipe[k] = frac
            log(f"    L = {L}, k = {k:2d}: {frac:.3f}")
    out["pipe"] = pipe
    # Ranking loss for y1 > y4 > y2 > y3 with rewards r1..r4
    r = {"y1": 1.2, "y4": 0.7, "y2": 0.1, "y3": -0.5}
    order = ["y1", "y4", "y2", "y3"]
    pairs = [(a, b, -math.log(1 / (1 + math.exp(-(r[a] - r[b]))))) for a, b in combinations(order, 2)]
    tot = sum(p[2] for p in pairs) / len(pairs)
    log("  ranking loss, y1 > y4 > y2 > y3, rewards " + ", ".join(f"{k} {v}" for k, v in r.items()))
    for a, b, l in pairs:
        log(f"    {a} > {b}: -log Sigmoid({r[a] - r[b]:+.1f}) = {l:.4f}")
    log(f"    mean over the 6 pairs {tot:.4f}")
    out["rank"] = dict(r=r, mean=tot)
    return out


def fp16():
    log()
    log("4. float16 accumulation depends on the order of the additions")
    rng = np.random.default_rng(0)
    g = rng.normal(0, 1e-2, 4096).astype(np.float16)
    exact = float(g.astype(np.float64).sum())
    res = {}
    for name, idx in [("in order", np.arange(4096)), ("reversed", np.arange(4096)[::-1]), ("shuffled", rng.permutation(4096))]:
        s = np.float16(0)
        for v in g[idx]:
            s = np.float16(s + v)
        res[name] = float(s)
    tree = g.copy()
    while len(tree) > 1:
        tree = (tree[0::2] + tree[1::2]).astype(np.float16)
    res["pairwise (tree)"] = float(tree[0])
    s32 = np.float32(0)
    for v in g:
        s32 = np.float32(s32 + np.float32(v))
    res["float32 accumulator"] = float(s32)
    for k, v in res.items():
        log(f"  {k:20s} {v: .6f}   error {v - exact: .2e}")
    log(f"  exact (float64)      {exact: .6f}")
    return dict(sums=res, exact=exact)


if __name__ == "__main__":
    log(f"# checks/ch02a_numbers.py   numpy {np.__version__}   {DATE}")
    rows = table22("--refresh" in sys.argv)
    res = dict(table22=rows, current=current("--refresh" in sys.argv))
    res["scaling"] = scaling(rows)
    res["scenes"] = scenes()
    res["fp16"] = fp16()
    (BOOK / f"data/ch02a-numbers-{DATE}.txt").write_text("\n".join(OUT) + "\n")
    (BOOK / "data/ch02a-numbers.json").write_text(json.dumps(res, indent=1, default=float))
    merged = {f.stem.replace("ch02a-", ""): json.loads(f.read_text()) for f in sorted((BOOK / "data").glob("ch02a-*.json"))
              if f.stem != "ch02a-configs"}
    (BOOK / "assets/ch02a-data.js").write_text("/* Generated by checks/ch02a_*.py from data/ch02a-*.json. Do not edit by hand. */\n"
                                               "window.CH02A = " + json.dumps(merged, separators=(",", ":"), default=float) + ";\n")
