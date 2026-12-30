#!/usr/bin/env python3
"""Appendix A (Definitions): every hand-sized number on the companion page, each computed two ways.

    python3 books/lambert-rlhf/checks/appA_definitions.py

The small examples in the scenes (a six-word vocabulary, a three-outcome KL, a two-token decision tree,
a five-token distillation) are defined here, computed by the obvious route and again by a second route,
and the residual is printed. The real-model measurements come from checks/appA_models.py (run on the
box); if data/appA-models.json exists it is merged in. Writes data/appA-results.json and
assets/appA-data.js (window.APPA), which the page reads, so captions are built from these numbers.
"""
import json
import math
import time
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
R = {"meta": {"numpy": np.__version__, "date": time.strftime("%Y-%m-%d")}}
worst = {}
log = lambda *a: print(*a, flush=True)


def check(name, a, b, tol=1e-12):
    r = float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))
    worst[name] = r
    assert r < tol, (name, r)
    return r


def softmax(z):
    z = np.asarray(z, float)
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def log_softmax(z):
    z = np.asarray(z, float)
    m = z.max(-1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(-1, keepdims=True))


r4 = lambda v: [round(float(x), 6) for x in np.ravel(v)]


def main():
    log(f"# Appendix A hand-sized examples  numpy={np.__version__}  {time.strftime('%Y-%m-%d %H:%M')}")

    # ------------------------------------------------------------ eq. 168: the loss on a six-word vocabulary
    vocab = ["the", "cat", "sat", "on", "mat", "."]
    seq = ["the", "cat", "sat", "on"]
    ids = [vocab.index(w) for w in seq]
    logits = np.array([[0.0, 2.0, 0.5, -1.0, 1.0, -1.0],      # after "the"          -> should say "cat"
                       [-1.0, 0.0, 2.5, 0.5, -0.5, 0.0],      # after "the cat"      -> "sat"
                       [0.5, -1.0, -1.0, 1.5, 0.0, 1.0]])     # after "the cat sat"  -> "on"
    labels = np.array(ids[1:])
    P = softmax(logits)
    lp = log_softmax(logits)
    tok_lp = lp[np.arange(3), labels]
    # route 2: logit of the label minus log-sum-exp of the row, written out
    tok_lp2 = logits[np.arange(3), labels] - np.log(np.exp(logits).sum(-1))
    check("nll: gather vs logit - logsumexp", tok_lp, tok_lp2)
    nll = -tok_lp.mean()
    mask = np.array([0, 1, 1])                                # "the cat" is the prompt: only "sat" and "on" count
    nll_masked = -(tok_lp * mask).sum() / mask.sum()
    check("nll: product of probabilities", math.exp(tok_lp.sum()), np.prod(P[np.arange(3), labels]))
    R["nll"] = {"vocab": vocab, "seq": seq, "logits": logits.tolist(), "labels": labels.tolist(), "probs": [r4(p) for p in P],
                "tok_p": r4(np.exp(tok_lp)), "tok_logp": r4(tok_lp), "logp_total": float(tok_lp.sum()), "p_total": float(np.exp(tok_lp.sum())),
                "nll": float(nll), "ppl": float(np.exp(nll)), "mask": mask.tolist(), "nll_masked": float(nll_masked)}
    log("\n## eq. 168 on a six-word vocabulary: 'the cat sat on'")
    for t in range(3):
        log(f"  after {' '.join(seq[:t + 1])!r:16} probs " + " ".join(f"{vocab[v]}:{P[t, v]:.3f}" for v in range(6))
            + f"   -> P({seq[t + 1]}) = {P[t, labels[t]]:.4f}, log = {tok_lp[t]:.4f}")
    log(f"  log P = {tok_lp.sum():.4f}  P = {np.exp(tok_lp.sum()):.4f}  NLL (mean of 3) = {nll:.4f}  perplexity = {np.exp(nll):.4f}"
        f"  masked NLL (last 2) = {nll_masked:.4f}")

    # ------------------------------------------------------------ A.1: one trunk, two heads
    h = np.array([0.8, -0.5, 1.2, 0.3])
    W = np.array([[1, 0, 0, -1], [0, 1, 1, 0], [-1, 0, 1, 1], [0, -1, 0, 1], [1, 1, -1, 0], [0, 0, -1, 0]], float)   # (V=6, d=4)
    w, b = np.array([0.5, -1.0, 0.25, 2.0]), 0.1
    lm_logits = W @ h
    lm_loop = [sum(W[v, j] * h[j] for j in range(4)) for v in range(6)]
    check("heads: W h vs loop", lm_logits, lm_loop)
    rew = float(w @ h + b)
    check("heads: reward", rew, sum(w[j] * h[j] for j in range(4)) + b)
    cfg = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base"
    real = None
    for c in cfg.glob("snapshots/*/config.json"):
        j = json.loads(c.read_text())
        real = {"model": "Qwen/Qwen3-0.6B-Base", "d": j["hidden_size"], "V": j["vocab_size"], "tied": j.get("tie_word_embeddings"),
                "layers": j["num_hidden_layers"]}
    R["heads"] = {"vocab": vocab, "h": h.tolist(), "W": W.tolist(), "w": w.tolist(), "b": b, "lm_logits": r4(lm_logits),
                  "lm_probs": r4(softmax(lm_logits)), "reward": rew, "real": real}
    log(f"\n## A.1 heads: h = {h.tolist()}  LM logits = {r4(lm_logits)}  probs = {[round(float(v), 3) for v in softmax(lm_logits)]}  reward = {rew:.4f}")
    if real:
        log(f"  Qwen3-0.6B-Base: d = {real['d']}, V = {real['V']}, LM head {real['d'] * real['V']:,} weights (tied to the embedding: {real['tied']}),"
            f" a reward head d + 1 = {real['d'] + 1:,}")

    # ------------------------------------------------------------ eq. 169: KL on three outcomes
    p, q = np.array([0.5, 0.3, 0.2]), np.array([0.25, 0.25, 0.5])
    terms = p * np.log(p / q)
    kl = terms.sum()
    kl2 = -(p * np.log(q)).sum() - (-(p * np.log(p)).sum())            # cross-entropy minus entropy
    check("kl: sum vs CE - H", kl, kl2)
    rterms = q * np.log(q / p)
    rng = np.random.default_rng(169)
    draws = rng.choice(3, size=20, p=p)
    k1 = np.log(p / q)[draws]
    big = rng.choice(3, size=1_000_000, p=p)
    lr = np.log(q / p)[big]
    k1_big, k3_big = -lr, np.exp(lr) - 1 - lr
    R["kl"] = {"p": p.tolist(), "q": q.tolist(), "terms": r4(terms), "kl": float(kl), "rterms": r4(rterms), "rkl": float(rterms.sum()),
               "draws": draws.tolist(), "k1": r4(k1), "running": r4(np.cumsum(k1) / np.arange(1, 21)),
               "mc": {"n": len(big), "k1_mean": float(k1_big.mean()), "k1_sd": float(k1_big.std()), "k3_mean": float(k3_big.mean()), "k3_sd": float(k3_big.std())}}
    log(f"\n## eq. 169  P = {p.tolist()}  Q = {q.tolist()}")
    log(f"  terms P log(P/Q) = {r4(terms)}  KL(P||Q) = {kl:.6f}   (CE - H route: residual {worst['kl: sum vs CE - H']:.1e})")
    log(f"  terms Q log(Q/P) = {r4(rterms)}  KL(Q||P) = {rterms.sum():.6f}")
    log(f"  20 draws from P: {draws.tolist()}  running mean of log P/Q after 20 = {k1.mean():.4f}")
    log(f"  1e6 draws: k1 mean {k1_big.mean():.4f} sd {k1_big.std():.4f};  k3 mean {k3_big.mean():.4f} sd {k3_big.std():.4f}  (exact {kl:.4f})")
    assert abs(k1_big.mean() - kl) < 4 * k1_big.std() / 1000 and abs(k3_big.mean() - kl) < 4 * k3_big.std() / 1000

    # ------------------------------------------------------------ A.3: a preference pair
    pair = {"prompt": "Name a primary colour.", "yc": ["Red", "."], "yr": ["Pur", "ple", "."],
            "pc": [0.40, 0.90], "pr": [0.05, 0.95, 0.90], "rc": 1.3, "rr": -0.4}
    pair["pi_c"], pair["pi_r"] = float(np.prod(pair["pc"])), float(np.prod(pair["pr"]))
    check("pair: product vs exp sum log", pair["pi_c"], math.exp(sum(map(math.log, pair["pc"]))))
    pair["pref"] = 1 / (1 + math.exp(-(pair["rc"] - pair["rr"])))
    check("pair: sigmoid vs softmax of two", pair["pref"], softmax([pair["rc"], pair["rr"]])[0])
    R["pair"] = pair
    log(f"\n## A.3 pair: pi(y_c|x) = {pair['pi_c']:.4f}  pi(y_r|x) = {pair['pi_r']:.5f}  P(y_c > y_r | x) = sigma({pair['rc'] - pair['rr']:.1f}) = {pair['pref']:.4f}")

    # ------------------------------------------------------------ A.4: V, Q, A on a two-token tree
    pi0 = {"Yes": 0.7, "No": 0.3}
    pi1 = {"Yes": {".": 0.8, "!": 0.2}, "No": {".": 0.5, "!": 0.5}}
    rew_end = {("Yes", "."): 1.0, ("Yes", "!"): 0.5, ("No", "."): 0.0, ("No", "!"): -0.5}
    tree = {}
    for gamma in (0.9, 1.0):
        V1 = {a: sum(pi1[a][b] * rew_end[(a, b)] for b in pi1[a]) for a in pi0}           # reward arrives with the second token
        Q1 = {(a, b): rew_end[(a, b)] for a in pi0 for b in pi1[a]}
        Q0 = {a: 0.0 + gamma * V1[a] for a in pi0}                                         # no reward on the first token
        V0 = sum(pi0[a] * Q0[a] for a in pi0)
        A0 = {a: Q0[a] - V0 for a in pi0}
        A1 = {f"{a}{b}": Q1[(a, b)] - V1[a] for a in pi0 for b in pi1[a]}
        # route 2: enumerate every trajectory, P(tau | pi) times its discounted return
        J = 0.0
        trajs = []
        for a, b in product(pi0, [".", "!"]):
            P_tau = 1.0 * pi0[a] * 1.0 * pi1[a][b] * 1.0          # p(s0) = 1, deterministic transitions
            G = 0.0 * gamma ** 0 + rew_end[(a, b)] * gamma ** 1
            J += P_tau * G
            trajs.append({"a0": a, "a1": b, "P": P_tau, "G": G})
        check(f"values: backward recursion vs enumeration (gamma={gamma})", V0, J)
        check(f"values: E[A] = 0 (gamma={gamma})", sum(pi0[a] * A0[a] for a in pi0), 0.0)
        tree[str(gamma)] = {"V1": V1, "Q0": Q0, "V0": V0, "A0": A0, "A1": A1, "trajs": trajs}
        log(f"\n## A.4 tree, gamma = {gamma}: V(Yes) = {V1['Yes']:.4f}  V(No) = {V1['No']:.4f}  Q(s0,Yes) = {Q0['Yes']:.4f}  Q(s0,No) = {Q0['No']:.4f}"
            f"  V(s0) = {V0:.4f}  A(s0,Yes) = {A0['Yes']:+.4f}  A(s0,No) = {A0['No']:+.4f}   J by enumeration = {J:.4f}")
        log("   trajectories: " + "  ".join(f"{t['a0']}{t['a1']} P={t['P']:.2f} G={t['G']:+.2f}" for t in trajs))
    # Monte Carlo third route at gamma = 0.9
    rng = np.random.default_rng(170)
    n = 200_000
    a0 = rng.random(n) < pi0["Yes"]
    u = rng.random(n)
    a1dot = np.where(a0, u < 0.8, u < 0.5)
    G = 0.9 * np.where(a0, np.where(a1dot, 1.0, 0.5), np.where(a1dot, 0.0, -0.5))
    tree["mc"] = {"n": n, "mean": float(G.mean()), "se": float(G.std() / math.sqrt(n))}
    log(f"   Monte Carlo, {n} trajectories at gamma 0.9: mean return {G.mean():.4f} +- {G.std() / math.sqrt(n):.4f}")
    R["tree"] = {"pi0": pi0, "pi1": pi1, "reward": {f"{a}{b}": v for (a, b), v in rew_end.items()}, "by_gamma": tree}

    # ------------------------------------------------------------ discounting a completion's reward
    T, r_end = 50, 1.0
    gam = {}
    for g in (1.0, 0.99, 0.95, 0.9):
        rewards = np.zeros(T)
        rewards[-1] = r_end
        G0 = sum(g ** t * rewards[t] for t in range(T))
        check(f"gamma: loop vs closed form ({g})", G0, g ** (T - 1) * r_end)
        gam[str(g)] = G0
    R["gamma"] = {"T": T, "G0": gam}
    log(f"\n## discounting: reward 1 on token {T}: G_0 = " + "  ".join(f"gamma {k}: {v:.4f}" for k, v in gam.items()))

    # ------------------------------------------------------------ eq. 172: distillation at one position
    kv = ["Paris", "Lyon", "Rome", "the", "a"]
    t_logits = np.array([3.0, 1.0, 0.3, 1.0, 0.3])
    s_logits = np.array([1.5, 1.2, 1.0, 0.2, 0.0])
    label = 0
    pt, ps = softmax(t_logits), softmax(s_logits)
    lps, lpt = log_softmax(s_logits), log_softmax(t_logits)
    nll1 = -lps[label]
    kd = -(pt * lps).sum()
    H = -(pt * lpt).sum()
    KL = (pt * (lpt - lps)).sum()
    check("kd: CE = H + KL", kd, H + KL)
    g_kd, g_nll = ps - pt, ps - np.eye(5)[label]
    eps = 1e-6
    fd = np.array([(-(pt * log_softmax(s_logits + eps * np.eye(5)[i])).sum() - (-(pt * log_softmax(s_logits - eps * np.eye(5)[i])).sum())) / (2 * eps) for i in range(5)])
    check("kd: gradient p_s - p_t vs finite differences", g_kd, fd, 1e-8)
    R["kd"] = {"vocab": kv, "context": "The capital of France is", "label": label, "t_logits": t_logits.tolist(), "s_logits": s_logits.tolist(),
               "pt": r4(pt), "ps": r4(ps), "nll": float(nll1), "kd": float(kd), "H": float(H), "KL": float(KL), "g_kd": r4(g_kd), "g_nll": r4(g_nll)}
    log(f"\n## eq. 172 at one position: teacher {r4(pt)}  student {r4(ps)}")
    log(f"  NLL of the label = {nll1:.4f}   KD = {kd:.4f} = H(teacher) {H:.4f} + KL {KL:.4f}")
    log(f"  gradient wrt student logits: KD {r4(g_kd)}   NLL {r4(g_nll)}   (finite-difference residual {worst['kd: gradient p_s - p_t vs finite differences']:.1e})")

    # ------------------------------------------------------------ merge the real-model measurements
    mpath = HERE / "data" / "appA-models.json"
    if mpath.exists():
        R["models"] = json.loads(mpath.read_text())
        log(f"\nmerged {mpath.relative_to(HERE)}")

    log("\n## residuals (largest |route 1 - route 2|)")
    for k, v in worst.items():
        log(f"  {k:52s} {v:.1e}")
    R["residuals"] = worst
    out = HERE / "data" / "appA-results.json"
    text = json.dumps(R, separators=(",", ":"))
    out.write_text(text, encoding="utf-8")
    (HERE / "assets" / "appA-data.js").write_text(
        "/* Generated by checks/appA_definitions.py from data/appA-results.json. Do not edit. */\nwindow.APPA = " + text + ";\n", encoding="utf-8")
    log(f"wrote {out.relative_to(HERE)} and assets/appA-data.js")


if __name__ == "__main__":
    main()
