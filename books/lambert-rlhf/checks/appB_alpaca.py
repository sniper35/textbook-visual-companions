#!/usr/bin/env python3
"""Appendix B: what length does to an LLM-as-a-judge leaderboard, measured on the public AlpacaEval 2.0 board.

    python3 books/lambert-rlhf/checks/appB_alpaca.py

Input: the leaderboard CSV of the alpaca_eval repository (weighted GPT-4 Turbo annotator), fetched once from
  https://raw.githubusercontent.com/tatsu-lab/alpaca_eval/main/src/alpaca_eval/leaderboards/data_AlpacaEval_2/
  weighted_alpaca_eval_gpt4_turbo_leaderboard.csv
and kept as data/appB-alpacaeval2-leaderboard-2026-11-29.csv (its sha256 is printed). Columns used: win_rate and
length_controlled_winrate (percent against GPT-4 Turbo on 805 instructions), avg_length (characters), mode.

Prints: correlation of each win rate with log(length) over all models; the three models the AlpacaEval authors
re-ran with a "be verbose" / "be concise" system prompt; and how many models beat GPT-4 (0314) only before the
length correction. Writes data/appB-alpaca.json for the page.
"""
import csv
import hashlib
import json
import math
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
CSV = HERE / "data/appB-alpacaeval2-leaderboard-2026-11-29.csv"
URL = ("https://raw.githubusercontent.com/tatsu-lab/alpaca_eval/main/src/alpaca_eval/leaderboards/"
       "data_AlpacaEval_2/weighted_alpaca_eval_gpt4_turbo_leaderboard.csv")


def pearson(x, y):
    n = len(x); mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def boot_ci(x, y, f, n=2000, seed=0):
    """Percentile bootstrap over models (resampling rows), 95%."""
    import random
    rnd = random.Random(seed); m = len(x); vals = []
    for _ in range(n):
        idx = [rnd.randrange(m) for _ in range(m)]
        vals.append(f([x[i] for i in idx], [y[i] for i in idx]))
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def main():
    if not CSV.exists():
        CSV.write_bytes(urllib.request.urlopen(URL, timeout=30).read())
    raw = CSV.read_bytes()
    print(f"# AlpacaEval 2.0 leaderboard (weighted GPT-4 Turbo judge), {CSV.name}, sha256 {hashlib.sha256(raw).hexdigest()[:16]}")
    rows = list(csv.DictReader(raw.decode().splitlines()))
    M = []
    for r in rows:
        if not r["length_controlled_winrate"] or not r["avg_length"]:
            continue
        M.append({"name": r[""], "wr": float(r["win_rate"]), "lc": float(r["length_controlled_winrate"]),
                  "len": int(r["avg_length"]), "mode": r["mode"]})
    null = [m for m in M if m["name"] == "NullModel"]
    M = [m for m in M if m["name"] != "NullModel"]
    print(f"{len(M)} models with both win rates (NullModel, an adversarial submission, set aside: "
          f"WR {null[0]['wr']:.1f}, LC {null[0]['lc']:.1f}, {null[0]['len']} chars)")
    L = [math.log(m["len"]) for m in M]
    out = {"n": len(M), "null": null[0]}
    for key in ("wr", "lc"):
        y = [m[key] for m in M]
        p = pearson(L, y); s = pearson(ranks(L), ranks(y))
        lo, hi = boot_ci(L, y, pearson)
        print(f"corr(log length, {key.upper()}): Pearson {p:.3f} (95% bootstrap {lo:.3f} to {hi:.3f}), Spearman {s:.3f}")
        out[f"pearson_{key}"] = p; out[f"spearman_{key}"] = s; out[f"ci_{key}"] = [lo, hi]
    gap = [m["wr"] - m["lc"] for m in M]
    b = pearson(L, gap) * (sum((g - sum(gap) / len(gap)) ** 2 for g in gap) / sum((l - sum(L) / len(L)) ** 2 for l in L)) ** 0.5
    print(f"WR - LC against log length: slope {b:.2f} points per unit of log length "
          f"({b * math.log(2):.2f} points per doubling of length), corr {pearson(L, gap):.3f}")
    out["gap_per_doubling"] = b * math.log(2)

    print("\nThe same model with a 'be concise' / no / 'be verbose' system prompt:")
    trip = []
    for base in ("gpt4_0613", "Mixtral-8x7B-Instruct-v0.1", "gpt-3.5-turbo-1106"):
        t = {}
        for suf in ("_concise", "", "_verbose"):
            m = next(x for x in M if x["name"] == base + suf)
            t[suf or "_default"] = m
            print(f"  {base + suf:36s} length {m['len']:5d}   WR {m['wr']:5.1f}   LC {m['lc']:5.1f}")
        dwr = t["_verbose"]["wr"] - t["_concise"]["wr"]; dlc = t["_verbose"]["lc"] - t["_concise"]["lc"]
        print(f"  verbose minus concise: length x{t['_verbose']['len'] / t['_concise']['len']:.2f}, WR {dwr:+.1f}, LC {dlc:+.1f}")
        trip.append({"base": base, "pts": [t[k] for k in ("_concise", "_default", "_verbose")], "dwr": dwr, "dlc": dlc})
    out["triplets"] = trip

    g4 = next(m for m in M if m["name"] == "gpt4_0314")
    only_raw = [m for m in M if m["wr"] > g4["wr"] and m["lc"] < g4["lc"]]
    both = [m for m in M if m["wr"] > g4["wr"] and m["lc"] > g4["lc"]]
    only_lc = [m for m in M if m["wr"] < g4["wr"] and m["lc"] > g4["lc"]]
    print(f"\nGPT-4 0314: WR {g4['wr']:.1f}, LC {g4['lc']:.1f}, length {g4['len']}")
    print(f"models above it on WR but below on LC: {len(only_raw)}; above on both: {len(both)}; above on LC only: {len(only_lc)}")
    print(f"  median length of the 'WR only' group {sorted(m['len'] for m in only_raw)[len(only_raw) // 2]}, "
          f"of all models {sorted(m['len'] for m in M)[len(M) // 2]}")
    out["gpt4"] = g4; out["only_raw"] = len(only_raw); out["both"] = len(both); out["only_lc"] = len(only_lc)
    out["models"] = [[m["name"], m["len"], round(m["wr"], 2), round(m["lc"], 2), m["mode"]] for m in M]
    json.dump(out, open(HERE / "data/appB-alpaca.json", "w"), indent=1)


if __name__ == "__main__":
    main()
