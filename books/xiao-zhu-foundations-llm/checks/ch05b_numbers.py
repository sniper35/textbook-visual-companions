#!/usr/bin/env python3
"""Xiao & Zhu, Sections 5.2-5.3: every number on the ch05b page that is not measured on the GPU directly.

    python3 books/xiao-zhu-foundations-llm/checks/ch05b_numbers.py

Reads   data/ch05b-gpu.json       (checks/ch05b_gpu.py on the box: iteration times on an RTX 5080)
        data/ch05b-scaling.json   (checks/ch05b_scaling.py on the box: 16 GSM8K solutions per problem, scored)
Writes  data/ch05b-numbers.json, assets/ch05b-data.js (window.CH05B), and prints the log kept as
        data/ch05b-numbers-2026-11-29.txt.

Parts
  cost      fit one iteration's time as a + b*P + c*D (P prefill tokens, D decoding sequences) to the GPU timings
  sched     request-level vs continuous vs chunked-prefill batching on random Poisson workloads, simulated with that
            cost (an implementation of its own, written separately from code/ch05b_examples.py, whose self-test
            must reproduce the numbers of the example workload exactly)
  paged     share of reserved KV memory that holds real tokens: contiguous reservation vs paged blocks
  memory    KV cache bytes per token and concurrent sequences for real model shapes (Section 5.2.4 calculator)
  scaling   accuracy against the number of candidates for four selection rules, with standard errors
  refine    accuracy over rounds of self-refinement, with paired flips
  toy       the step-level search toy: closed forms
Deterministic: seeded numpy generators throughout.
"""
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
LOG = []


def say(s=""):
    print(s)
    LOG.append(s)


# ---------------------------------------------------------------------------- cost model
def fit_cost(gpu):
    """t = max(f, a + b*P + c*D): a floor f (every iteration reads all the weights once, however small the batch)
    and a straight line above it. Fitted to the configurations the simulator uses (at most 2,048 prefill tokens and
    128 sequences) by minimising the mean squared relative error: a grid over f and a in steps of 0.02 ms, and
    weighted least squares for b and c at each grid point. Returns (f, a, b, c) in seconds."""
    rows = [r for r in gpu["mixed"] + gpu["decode"] + gpu["prefill"] if r["P"] <= 2048 and r["D"] <= 128]
    P = np.array([r["P"] for r in rows], float)
    Dd = np.array([r["D"] for r in rows], float)
    y = np.array([r["ms"] for r in rows])
    X = np.stack([P, Dd], 1)
    best = None
    for f in np.arange(1.0, 5.0, 0.02):
        for a in np.arange(0.0, 5.0, 0.02):
            bc, *_ = np.linalg.lstsq(X / y[:, None], (y - a) / y, rcond=None)
            rel = (np.maximum(f, a + X @ bc) - y) / y
            obj = float(np.mean(rel ** 2))
            if best is None or obj < best[0]:
                best = (obj, f, a, bc, np.abs(rel))
    _, f, a, bc, rel = best
    return np.array([f / 1000, a / 1000, bc[0] / 1000, bc[1] / 1000]), rows, rel


# ---------------------------------------------------------------------------- scheduler, written independently
def simulate(arrive, prompt, out, policy, max_seqs, chunk, abc):
    """Event loop over engine iterations. Arrays indexed by request; returns per-request token times."""
    f, a, b, c = abc
    n = len(arrive)
    order = sorted(range(n), key=lambda i: (arrive[i], i))
    filled, made = [0] * n, [0] * n
    times = [[] for _ in range(n)]
    nxt, queue, batch, t = 0, [], [], 0.0
    while nxt < n or queue or batch:
        while nxt < n and arrive[order[nxt]] <= t:
            queue.append(order[nxt])
            nxt += 1
        if not queue and not batch:
            t = arrive[order[nxt]]
            continue
        if policy != "request" or not batch:
            take = max_seqs - len(batch)
            batch += queue[:take]
            queue = queue[take:]
        P = D = 0
        work = {}
        if policy == "request" and any(filled[i] < prompt[i] for i in batch):
            P = max(prompt[i] for i in batch) * len(batch)
            work = {i: prompt[i] for i in batch}
        else:
            left = chunk if (policy == "chunked") else math.inf
            for i in batch:
                if filled[i] < prompt[i]:
                    k = min(prompt[i] - filled[i], left)
                    if k > 0:
                        left -= k
                        P += k
                        work[i] = k
                else:
                    D += 1
                    work[i] = 0
        t += max(f, a + b * P + c * D)
        for i, k in work.items():
            filled[i] += k
            if filled[i] == prompt[i] and made[i] < out[i]:
                made[i] += 1
                times[i].append(t)
        if policy == "request":
            if all(made[i] >= out[i] for i in batch):
                batch = []
        else:
            batch = [i for i in batch if made[i] < out[i]]
    return times


def summarise(arrive, out, times):
    ttft = [ts[0] - a for ts, a in zip(times, arrive)]
    gaps = [y - x for ts in times for x, y in zip(ts, ts[1:])]
    span = max(ts[-1] for ts in times) - min(arrive)
    e2e = [ts[-1] - a for ts, a in zip(times, arrive)]
    return dict(ttft_mean=float(np.mean(ttft)), ttft_p95=float(np.percentile(ttft, 95)),
                itl_mean=float(np.mean(gaps)), itl_p99=float(np.percentile(gaps, 99)), itl_max=float(max(gaps)),
                throughput=float(sum(out) / span), e2e_mean=float(np.mean(e2e)))


def workload(rng, n, rate):
    gaps = rng.exponential(1.0 / rate, n)
    arrive = np.cumsum(gaps) - gaps[0]
    prompt = np.clip(rng.lognormal(math.log(300), 0.9, n), 16, 3000).astype(int)
    out = np.clip(rng.lognormal(math.log(120), 0.8, n), 4, 600).astype(int)
    return [float(x) for x in arrive], [int(x) for x in prompt], [int(x) for x in out]


# ---------------------------------------------------------------------------- paged memory
def kv_utilisation(prompt, out, mode, block=16, reserve=2048, max_new=512):
    """Time-averaged share of the KV memory a sequence holds that contains real tokens, over its decoding steps."""
    used = held = 0
    for p, o in zip(prompt, out):
        for s in range(1, o + 1):                        # after the s-th output token the cache holds p + s tokens
            u = p + s
            if mode == "max":
                h = reserve
            elif mode == "max_new":
                h = p + max_new
            elif mode == "pow2":
                h = 2 ** math.ceil(math.log2(p + max_new))
            else:
                h = block * math.ceil(u / block)
            used += u
            held += h
    return used / held


# ---------------------------------------------------------------------------- KV memory arithmetic
MODELS = {   # layers, KV heads, head dim, parameters (billions): from the models' config.json files
    "Qwen2.5-0.5B": (24, 2, 64, 0.494),
    "Llama-3.1-8B": (32, 8, 128, 8.03),
    "Llama-3.1-70B": (80, 8, 128, 70.6),
}


def kv_bytes_per_token(L, kvh, dh, bytes_per=2):
    return 2 * L * kvh * dh * bytes_per                  # keys and values, every layer


# ---------------------------------------------------------------------------- selection rules
def expected_vote(ans, ok, idx):
    """Accuracy of a majority vote over the candidates idx, with ties broken uniformly at random."""
    counts = {}
    for i in idx:
        if ans[i] is not None:
            counts[ans[i]] = counts.get(ans[i], 0) + 1
    if not counts:
        return 0.0
    top = max(counts.values())
    win = [a for a, c in counts.items() if c == top]
    return sum(ok(a) for a in win) / len(win)


def curves(problems, S=400, seed=0):
    rng = np.random.default_rng(seed)
    K = len(problems[0]["answers"])
    rules = ("oracle", "vote", "rm", "wvote", "logp")
    per = {r: np.zeros((len(problems), K)) for r in rules}
    for pi, p in enumerate(problems):
        ans, g = p["answers"], p["gold"]
        okv = np.array([a is not None and abs(a - g) < 1e-6 for a in ans])
        ok = lambda a: a is not None and abs(a - g) < 1e-6   # noqa: E731
        rm, lp = np.array(p["rm"]), np.array(p["logp"])
        c = int(okv.sum())
        for n in range(1, K + 1):
            per["oracle"][pi, n - 1] = 1 - math.comb(K - c, n) / math.comb(K, n)       # exact
            subs = [tuple(range(K))] if n == K else [tuple(rng.choice(K, n, replace=False)) for _ in range(S)]
            if n == 1:
                subs = [(i,) for i in range(K)]                                         # exact for n = 1
            v = r_ = w = l_ = 0.0
            for idx in subs:
                idx = list(idx)
                v += expected_vote(ans, ok, idx)
                r_ += okv[idx[int(np.argmax(rm[idx]))]]
                l_ += okv[idx[int(np.argmax(lp[idx]))]]
                wt = np.exp(rm[idx] - rm[idx].max())
                tot = {}
                for i, wi in zip(idx, wt):
                    if ans[i] is not None:
                        tot[ans[i]] = tot.get(ans[i], 0.0) + wi
                w += ok(max(tot, key=tot.get)) if tot else 0.0
            m = len(subs)
            per["vote"][pi, n - 1], per["rm"][pi, n - 1], per["logp"][pi, n - 1], per["wvote"][pi, n - 1] = v / m, r_ / m, l_ / m, w / m
    return per


def auc_within(problems, key):
    """Probability that a correct solution outscores an incorrect one of the same problem (ties count half)."""
    num = den = 0.0
    for p in problems:
        okv = [a is not None and abs(a - p["gold"]) < 1e-6 for a in p["answers"]]
        s = p[key]
        good = [x for x, o in zip(s, okv) if o]
        bad = [x for x, o in zip(s, okv) if not o]
        for x in good:
            for y in bad:
                num += 1.0 if x > y else 0.5 if x == y else 0.0
                den += 1
    return num / den


def main():
    gpu = json.loads((HERE / "data" / "ch05b-gpu.json").read_text())
    sc = json.loads((HERE / "data" / "ch05b-scaling.json").read_text())
    R = {"meta": {"numpy": np.__version__, "python": sys.version.split()[0], "date": "2026-11-29"}}
    say("# ch05b numbers, 2026-11-29")

    # ---- cost model
    abc, rows, rel = fit_cost(gpu)
    say(f"\n## Iteration cost on {gpu['gpu']} ({gpu['model']}, CUDA graphs, median of 30)")
    say(f"fit: t = max({1000 * abc[0]:.2f} ms, {1000 * abc[1]:.2f} ms + {1e6 * abc[2]:.2f} us x prefill tokens + {1e6 * abc[3]:.2f} us x decoding sequences)")
    say(f"fit over {len(rows)} configurations: median relative error {100 * np.median(rel):.1f}%, largest {100 * rel.max():.1f}%")
    dec = gpu["decode"]
    for r in dec:
        say(f"  decode D={r['D']:4d} ctx 512: {r['ms']:.3f} ms (eager {r['eager_ms']:.3f} ms)  {r['D'] / r['ms'] * 1000:8.0f} tokens/s")
    for r in gpu["prefill"]:
        say(f"  prefill P={r['P']:4d}: {r['ms']:.3f} ms  {r['P'] / r['ms'] * 1000:8.0f} tokens/s")
    for r in gpu["decode_ctx"]:
        say(f"  decode D=64 ctx {r['ctx']:4d}: {r['ms']:.3f} ms")
    ratios = {}
    for name in ("busy1", "busy2"):
        rep = json.loads((HERE / "data" / f"ch05b-gpu-{name}.json").read_text())
        ratio = [b["ms"] / a["ms"] for a, b in zip(gpu["decode"] + gpu["prefill"], rep["decode"] + rep["prefill"])]
        ratios[name] = [float(min(ratio)), float(np.median(ratio)), float(max(ratio))]
        say(f"run on a GPU shared with another job ({name}): {min(ratio):.2f}x to {max(ratio):.2f}x the times above (median {np.median(ratio):.2f}x)")
    say(f"GPU state before the main run: {gpu['gpu_state_before']!r}")
    R["cost"] = {"abc": [float(x) for x in abc], "median_rel": float(np.median(rel)), "max_rel": float(rel.max()), "n_fit": len(rows),
                 "busy_ratio": ratios}
    R["gpu"] = gpu

    # ---- scheduler
    say("\n## Scheduling (simulated with the fitted cost; 300 requests per run, 10 seeds per rate)")
    say("prompt ~ lognormal(median 300, sigma 0.9) in [16, 3000]; output ~ lognormal(median 120, sigma 0.8) in [4, 600]")
    MAXS, CHUNK = 64, 512
    rates = [2, 4, 8, 12, 16, 24, 32, 40, 48]
    pols = ("request", "continuous", "chunked")
    sweep = {p: {k: [] for k in ("ttft_mean", "ttft_p95", "itl_mean", "itl_p99", "itl_max", "throughput", "e2e_mean")} for p in pols}
    sweep_se = {p: {k: [] for k in sweep[p]} for p in pols}
    for lam in rates:
        vals = {p: [] for p in pols}
        for seed in range(10):
            rng = np.random.default_rng(1000 * lam + seed)
            A, Pp, O = workload(rng, 300, lam)
            for p in pols:
                vals[p].append(summarise(A, O, simulate(A, Pp, O, p, MAXS, CHUNK, abc)))
        line = f"rate {lam:3d}/s"
        for p in pols:
            for k in sweep[p]:
                xs = np.array([v[k] for v in vals[p]])
                sweep[p][k].append(float(xs.mean()))
                sweep_se[p][k].append(float(xs.std(ddof=1) / math.sqrt(len(xs))))
            line += f" | {p[:5]}: TTFT {sweep[p]['ttft_mean'][-1]:6.3f} s, ITL p99 {1000 * sweep[p]['itl_p99'][-1]:5.1f} max {1000 * sweep[p]['itl_max'][-1]:5.1f} ms, {sweep[p]['throughput'][-1]:5.0f} tok/s"
        say(line)
    # paired comparison at one rate
    lam0 = 32
    diffs = {"ttft": [], "itl_p99": [], "itl_max": []}
    for seed in range(10):
        rng = np.random.default_rng(1000 * lam0 + seed)
        A, Pp, O = workload(rng, 300, lam0)
        c1 = summarise(A, O, simulate(A, Pp, O, "continuous", MAXS, CHUNK, abc))
        c2 = summarise(A, O, simulate(A, Pp, O, "chunked", MAXS, CHUNK, abc))
        diffs["ttft"].append(c2["ttft_mean"] - c1["ttft_mean"])
        diffs["itl_p99"].append(c2["itl_p99"] - c1["itl_p99"])
        diffs["itl_max"].append(c2["itl_max"] - c1["itl_max"])
    pd = {k: (float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(len(v)))) for k, v in diffs.items()}
    say(f"paired, same 10 workloads at {lam0}/s, chunked - continuous: TTFT {pd['ttft'][0]:+.3f} +- {pd['ttft'][1]:.3f} s, "
        f"ITL p99 {1000 * pd['itl_p99'][0]:+.2f} +- {1000 * pd['itl_p99'][1]:.2f} ms, longest gap {1000 * pd['itl_max'][0]:+.2f} +- {1000 * pd['itl_max'][1]:.2f} ms")
    # one example workload, small, reproduced exactly by code/ch05b_examples.py
    rng = np.random.default_rng(7)
    A, Pp, O = workload(rng, 40, 8)
    ex = {"workload": [[a, p, o] for a, p, o in zip(A, Pp, O)], "max_seqs": 16, "chunk": CHUNK, "metrics": {}}
    for p in pols:
        m = summarise(A, O, simulate(A, Pp, O, p, 16, CHUNK, abc))
        m.pop("e2e_mean")
        ex["metrics"][p] = m
        say(f"example workload (40 requests at 8/s, 16 slots), {p}: {m}")
    R["sched"] = {"rates": rates, "max_seqs": MAXS, "chunk": CHUNK, "mean": sweep, "se": sweep_se, "paired16": pd, "example": ex}

    # ---- paged memory
    say("\n## KV memory: share of the memory held that contains real tokens (time-averaged over decoding)")
    rng = np.random.default_rng(3)
    _, Pp, O = workload(rng, 1000, 1)
    Pp = [min(p, 1536) for p in Pp]                      # so that prompt + max_new fits the 2048 reservation
    O = [min(o, 512) for o in O]
    util = {"max": kv_utilisation(Pp, O, "max"), "pow2": kv_utilisation(Pp, O, "pow2"), "max_new": kv_utilisation(Pp, O, "max_new")}
    for B in (1, 8, 16, 32, 64, 128, 256):
        util[f"paged{B}"] = kv_utilisation(Pp, O, "paged", block=B)
    for k, v in util.items():
        say(f"  {k:10s} {100 * v:5.1f}%")
    mean_len = float(np.mean([p + o / 2 for p, o in zip(Pp, O)]))
    R["paged"] = {"util": util, "mean_len": mean_len, "prompt": Pp[:200], "out": O[:200]}

    say("\n## KV cache size per token (keys and values, 16-bit) and sequences of 4,096 tokens in 40 GB of cache")
    mem = {}
    for name, (L, kvh, dh, nb) in MODELS.items():
        bpt = kv_bytes_per_token(L, kvh, dh)
        mem[name] = {"L": L, "kvh": kvh, "dh": dh, "params_b": nb, "bytes_per_token": bpt}
        say(f"  {name:14s} {bpt / 1024:7.1f} KiB/token   {40e9 / (bpt * 4096):7.1f} sequences")
    R["memory"] = mem

    # ---- scaling
    probs = sc["problems"]
    N, K = len(probs), sc["samples"]
    say(f"\n## Parallel scaling: {N} GSM8K test problems, {K} solutions each from {sc['generator']} at T = {sc['temperature']}, "
        f"verifier {sc['verifier']} ({sc['gpu']}, {sc['seconds']} s)")
    per = curves(probs)
    cur = {k: [float(x) for x in v.mean(0)] for k, v in per.items()}
    se = {k: [float(x) for x in v.std(0, ddof=1) / math.sqrt(N)] for k, v in per.items()}
    for n in (1, 2, 4, 8, 16):
        say(f"  n={n:2d}  " + "  ".join(f"{k} {100 * cur[k][n - 1]:5.1f} +- {100 * se[k][n - 1]:.1f}" for k in cur))
    d16 = per["rm"][:, -1] - per["vote"][:, -1]
    dw = per["wvote"][:, -1] - per["vote"][:, -1]
    say(f"  paired at n=16: rm - vote {100 * d16.mean():+.1f} +- {100 * d16.std(ddof=1) / math.sqrt(N):.1f} points; "
        f"weighted vote - vote {100 * dw.mean():+.1f} +- {100 * dw.std(ddof=1) / math.sqrt(N):.1f}")
    # the code example's tie rule (first seen) at n = 16
    def first_vote(p):
        cnt = {}
        for a in p["answers"]:
            if a is not None:
                cnt[a] = cnt.get(a, 0) + 1
        if not cnt:
            return 0.0
        best = max(cnt, key=cnt.get)
        return float(abs(best - p["gold"]) < 1e-6)
    at16 = {"rm": cur["rm"][-1], "logp": cur["logp"][-1], "wvote": cur["wvote"][-1], "vote": cur["vote"][-1],
            "oracle": cur["oracle"][-1], "vote_first": float(np.mean([first_vote(p) for p in probs]))}
    auc = {"rm": auc_within(probs, "rm"), "logp": auc_within(probs, "logp")}
    say(f"  within-problem AUC (correct vs incorrect solution): reward model {auc['rm']:.3f}, mean log-prob {auc['logp']:.3f}")
    allc = sum(all(a is not None and abs(a - p["gold"]) < 1e-6 for a in p["answers"]) for p in probs)
    nonec = sum(not any(a is not None and abs(a - p["gold"]) < 1e-6 for a in p["answers"]) for p in probs)
    def right(a, g):
        return a is not None and abs(a - g) < 1e-6
    miss = sum(any(right(a, p["gold"]) for a in p["answers"]) and not right(p["answers"][int(np.argmax(p["rm"]))], p["gold"])
               for p in probs)
    say(f"  problems with every solution right {allc}, none right {nonec}; some right but the reward model's pick wrong {miss}")
    lens = np.array([l_ for p in probs for l_ in p["lens"]])
    capped = float((lens >= sc["max_new"]).mean())
    budgets = [64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768]
    okall = np.array([a is not None and abs(a - p["gold"]) < 1e-6 for p in probs for a in p["answers"]])
    budget_acc = [float((okall & (lens <= B_)).mean()) for B_ in budgets]
    say(f"  solution length: median {int(np.median(lens))} tokens, {100 * capped:.1f}% hit the {sc['max_new']}-token cap")
    say("  accuracy of one sample if generation were cut at a token budget: " +
        ", ".join(f"{b_}: {100 * a_:.1f}%" for b_, a_ in zip(budgets, budget_acc)))
    R["scaling"] = {"n": N, "K": K, "generator": sc["generator"], "verifier": sc["verifier"], "temperature": sc["temperature"],
                    "gpu": sc["gpu"], "seconds": sc["seconds"], "curve": cur, "se": se, "at16": at16,
                    "paired16": {"rm_vote": [float(d16.mean()), float(d16.std(ddof=1) / math.sqrt(N))],
                                 "wvote_vote": [float(dw.mean()), float(dw.std(ddof=1) / math.sqrt(N))]},
                    "auc": auc, "all_right": allc, "none_right": nonec, "rm_miss": miss, "median_len": int(np.median(lens)),
                    "capped": capped, "budgets": budgets, "budget_acc": budget_acc, "instruction": sc["instruction"]}
    # The example for Scene 10: of the problems whose texts were kept (the first three), the first where the
    # majority vote over all 16 is wrong (every tied answer wrong) and the reward model's pick is right.
    def vote_wrong(p):
        cnt = {}
        for a in p["answers"]:
            if a is not None:
                cnt[a] = cnt.get(a, 0) + 1
        top = max(cnt.values()) if cnt else 0
        return not any(right(a, p["gold"]) for a, c in cnt.items() if c == top)
    ei = next(i for i in range(len(sc["questions_head"]))
              if vote_wrong(probs[i]) and right(probs[i]["answers"][int(np.argmax(probs[i]["rm"]))], probs[i]["gold"]))
    ex = probs[ei]
    say(f"  example for Scene 10: problem {ei + 1} of the test set (vote wrong, reward model right)")
    R["scaling"]["example"] = {"index": ei, "question": sc["questions_head"][ei], "gold": ex["gold"], "answers": ex["answers"],
                               "rm": ex["rm"], "logp": ex["logp"]}

    # ---- refinement
    gold = np.array([p["gold"] for p in probs])
    okr = [np.array([a is not None and abs(a - g) < 1e-6 for a, g in zip(r_, gold)]) for r_ in sc["refine"]]
    accs = [float(o.mean()) for o in okr]
    ses = [float(o.std(ddof=1) / math.sqrt(N)) for o in okr]
    w2r = int((~okr[0] & okr[-1]).sum())
    r2w = int((okr[0] & ~okr[-1]).sum())
    dd = okr[-1].astype(float) - okr[0].astype(float)
    say("\n## Sequential scaling: greedy solution, then two rounds of critique-and-refine by the same model")
    say("  rounds: " + ", ".join(f"{i}: {100 * a_:.1f}% +- {100 * s_:.1f}" for i, (a_, s_) in enumerate(zip(accs, ses))))
    say(f"  round 2 vs round 0: wrong->right {w2r}, right->wrong {r2w}, paired change {100 * dd.mean():+.1f} +- {100 * dd.std(ddof=1) / math.sqrt(N):.1f} points")
    R["refine"] = {"acc": accs, "se": ses, "w2r": w2r, "r2w": r2w, "diff": [float(dd.mean()), float(dd.std(ddof=1) / math.sqrt(N))],
                   "prompt": sc["refine_prompt"]}

    # ---- toy step search, closed forms
    toy = {}
    for p_ in (0.1, 0.2, 0.3, 0.4):
        k_, n_ = 6, 4
        toy[str(p_)] = [(1 - p_) ** k_, 1 - (1 - (1 - p_) ** k_) ** n_, (1 - p_ ** n_) ** k_]
    say("\n## Toy step-level search (6 steps, 4 proposals per step): one sample, best-of-4, step search")
    for k_, v in toy.items():
        say(f"  p = {k_}: " + ", ".join(f"{x:.3f}" for x in v))
    R["toy"] = toy

    (HERE / "data" / "ch05b-numbers.json").write_text(json.dumps(R))
    small = {k: v for k, v in R.items() if k != "gpu"}
    small["gpu"] = {k: gpu[k] for k in ("model", "params", "gpu", "torch", "decode", "decode_ctx", "prefill", "mixed", "gpu_state_before", "gpu_state_after")}
    (HERE / "assets" / "ch05b-data.js").write_text(
        "/* Generated by checks/ch05b_numbers.py from data/ch05b-gpu.json and data/ch05b-scaling.json. Do not edit. */\n"
        "window.CH05B = " + json.dumps(small, separators=(",", ":")) + ";\n", encoding="utf-8")
    (HERE / "data" / "ch05b-numbers-2026-11-29.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
