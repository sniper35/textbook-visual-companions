#!/usr/bin/env python3
"""Chapter 9 (Rejection sampling), Lambert RLHF: every number on the page that needs no GPU.

    python3 books/lambert-rlhf/checks/ch09_selection.py > books/lambert-rlhf/data/ch09-selection-2026-11-29.txt

Writes data/ch09-selection.json. checks/ch09_rs_analysis.py merges it with the box results into assets/ch09-data.js.
Parts:
  1. The worked example of eqs. (132)-(138): both selection rules, and what eq. (131) returns taken literally.
  2. The argsort listing of p. 129 on 10,000 random arrays.
  3. Selection under a noisy reward model: E[q of the kept sample] = rho * e_N, formula against Monte Carlo.
  4. Best-of-N: exact KL against the formula log N - (N-1)/N, including a policy with few outcomes.
  5. Classical rejection sampling from pi* ~ pi_ref exp(r / beta) (the RSO view): acceptance and accuracy.
  6. Toy rejection-sampling rounds (code/ch09_examples.py rs_rounds): reward-selected against random, 8 seeds.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "code"))
from ch09_examples import (bon_distribution, bon_kl_formula, expected_max_normal, kl, rs_rounds,  # noqa: E402
                           top_k_overall, top_per_prompt)

OUT = {}


def part1():
    R = np.array([[0.7, 0.3, 0.5, 0.2], [0.4, 0.8, 0.6, 0.5], [0.9, 0.3, 0.4, 0.7], [0.2, 0.5, 0.8, 0.6], [0.5, 0.4, 0.3, 0.6]])
    S = top_per_prompt(R)
    k, i, j = top_k_overall(R, 5)
    flat = R.reshape(-1)
    literal = {kind: np.argsort(flat, kind=kind)[-5:].tolist() for kind in ("quicksort", "stable")}
    print("## 1. Worked example, eqs. (132)-(138)")
    print(f"top per prompt, 0-based {S.tolist()}, 1-based {(S + 1).tolist()}; rewards {R[np.arange(5), S].tolist()}")
    print(f"top 5 overall (highest first, ties by position): {k.tolist()} -> (prompt, completion) 1-based "
          f"{[(int(a) + 1, int(b) + 1) for a, b in zip(i, j)]}, rewards {flat[k].tolist()}")
    print(f"eq. (131) taken literally, argsort(R_flat)[-5:]: {literal} (ascending: lowest of the five first)")
    per_prompt_mean, overall_mean = R[np.arange(5), S].mean(), flat[k].mean()
    print(f"mean reward kept: per prompt {per_prompt_mean:.3f}, top-5 overall {overall_mean:.3f}; per prompt keeps one "
          f"completion of every prompt, top-5 overall keeps prompts {sorted(set((i + 1).tolist()))} (prompt 3 twice, prompt 5 never)")
    assert (S + 1).tolist() == [1, 2, 1, 3, 4] and k.tolist() == [8, 5, 14, 0, 11]
    OUT["example"] = {"R": R.tolist(), "S": S.tolist(), "k": k.tolist(), "literal": literal,
                      "mean_per_prompt": per_prompt_mean, "mean_overall": overall_mean}


def part2():
    g = np.random.default_rng(1)
    bad = 0
    for _ in range(10000):
        x = g.integers(10, size=10)
        si = np.argsort(x)
        xs = x[si]
        i_rev = np.zeros(10, dtype=int)
        i_rev[si] = np.arange(10)
        bad += int(not (np.allclose(x, xs[i_rev]) and np.allclose(x, xs[np.argsort(si)]) and (i_rev == np.argsort(si)).all()))
    print("\n## 2. The p. 129 listing on 10,000 random arrays")
    print(f"arrays where either recovery failed, or i_rev != argsort(sorted_indices): {bad}")
    assert bad == 0
    OUT["listing_failures"] = bad


def part3():
    print("\n## 3. Keep the best of N by a reward with correlation rho to the true quality q (both standard normal)")
    Ns = [1, 2, 4, 8, 16, 32, 64]
    eN = {N: expected_max_normal(N) for N in range(1, 65)}
    print("e_N = E[max of N standard normals]: " + ", ".join(f"N={N}: {eN[N]:.4f}" for N in Ns))
    rows = []
    worst = 0.0
    for rho in (0.3, 0.6, 0.9, 1.0):
        for N in Ns:
            g = np.random.default_rng(1000 * N + int(100 * rho))
            q = g.normal(size=(100000, N))
            r = rho * q + math.sqrt(1 - rho * rho) * g.normal(size=(100000, N))
            kept = q[np.arange(100000), r.argmax(1)]
            mc, se = kept.mean(), kept.std() / math.sqrt(100000)
            worst = max(worst, abs(mc - rho * eN[N]) / se)
            rows.append({"rho": rho, "N": N, "formula": rho * eN[N], "mc": float(mc), "se": float(se)})
            print(f"rho={rho:.1f} N={N:2d}: formula rho*e_N = {rho * eN[N]:.4f}   Monte Carlo {mc:.4f} +- {se:.4f}")
    print(f"largest |formula - Monte Carlo| in standard errors: {worst:.2f}")
    assert worst < 4
    OUT["eN"] = [eN[N] for N in range(1, 65)]
    OUT["gauss_mc"] = rows


def part4():
    print("\n## 4. Best-of-N against the base policy: exact KL and the formula log N - (N-1)/N")
    rows = []
    for V, name in ((10000, "10,000 equally likely outcomes"), (4, "4 equally likely outcomes"), (2, "2 equally likely outcomes")):
        p = np.full(V, 1 / V)
        at = bon_distribution(p)
        for N in (2, 4, 8, 16, 64):
            ex, fo = kl(at(N), p), bon_kl_formula(N)
            rows.append({"V": V, "N": N, "exact": ex, "formula": fo})
            print(f"{name:32s} N={N:2d}: exact {ex:.4f}  formula {fo:.4f}  ratio {ex / fo:.3f}")
    # a skewed policy: the exact value depends only on the CDF steps; check that it never exceeds the formula
    g = np.random.default_rng(3)
    over = 0
    for _ in range(2000):
        p = g.dirichlet(np.full(int(g.integers(2, 40)), 0.3))
        at = bon_distribution(p)
        N = int(g.integers(2, 65))
        over += int(kl(at(N), p) > bon_kl_formula(N) + 1e-12)
    print(f"2,000 random discrete policies (2-39 outcomes, Dirichlet(0.3)), random N: exact KL above the formula in {over} cases")
    assert over == 0
    OUT["bon_kl"] = rows
    OUT["bon_kl_formula"] = [bon_kl_formula(N) for N in range(1, 65)]


def part5():
    print("\n## 5. Classical rejection sampling from pi*(y) ~ pi_ref(y) exp(r(y)/beta)  (the target of RSO)")
    g = np.random.default_rng(5)
    V = 50
    pref = g.dirichlet(np.ones(V))
    r = g.normal(size=V)
    rows = []
    for beta in (2.0, 1.0, 0.5, 0.25, 0.1):
        target = pref * np.exp(r / beta)
        target /= target.sum()
        # proposal pi_ref, envelope constant: accept y with probability exp((r(y) - max r) / beta)
        acc_prob = np.exp((r - r.max()) / beta)
        exact_rate = float((pref * acc_prob).sum())
        n = 400000
        y = g.choice(V, size=n, p=pref)
        keep = g.random(n) < acc_prob[y]
        emp = np.bincount(y[keep], minlength=V) / keep.sum()
        tv = 0.5 * np.abs(emp - target).sum()
        rows.append({"beta": beta, "rate": exact_rate, "measured_rate": float(keep.mean()), "tv": float(tv),
                     "kl": kl(target, pref), "reward": float((target * r).sum())})
        print(f"beta={beta:4.2f}: acceptance {exact_rate:.4f} (measured {keep.mean():.4f}), "
              f"TV(kept, pi*) = {tv:.4f}, KL(pi*||pi_ref) = {kl(target, pref):.3f}, E_pi*[r] = {(target * r).sum():.3f}")
    print(f"E_pi_ref[r] = {(pref * r).sum():.3f}; max r = {r.max():.3f}")
    OUT["rso"] = rows


def part6():
    print("\n## 6. Toy rejection-sampling rounds (code/ch09_examples.py rs_rounds), M=2000 prompts, V=32 answers")
    res = {}
    for sel in ("top", "random"):
        for rho in (0.0, 0.3, 0.6, 0.9):
            for N in (2, 8, 32):
                runs = np.array([rs_rounds(rho=rho, N=N, rounds=8, select=sel, seed=s) for s in range(8)])
                m, se = runs.mean(0), runs.std(0, ddof=1) / math.sqrt(8)
                res[f"{sel}_{rho}_{N}"] = {"mean": m.round(4).tolist(), "se": se.round(4).tolist()}
                if sel == "random" and N != 8:
                    continue
                print(f"{sel:6s} rho={rho:.1f} N={N:2d}: E[q] by round " + " ".join(f"{v:.3f}" for v in m)
                      + f"   (s.e. at the end {se[-1]:.3f})")
    # paired difference at the end, rho=0.6, N=8 (same seeds -> same q)
    a = np.array([rs_rounds(rho=0.6, N=8, rounds=8, select="top", seed=s)[-1] for s in range(8)])
    b = np.array([rs_rounds(rho=0.6, N=8, rounds=8, select="random", seed=s)[-1] for s in range(8)])
    d = a - b
    print(f"rho=0.6 N=8 after 8 rounds: top - random = {d.mean():.3f} +- {d.std(ddof=1) / math.sqrt(8):.3f} (paired, 8 seeds)")
    OUT["toy"] = res


if __name__ == "__main__":
    np.set_printoptions(precision=4)
    print("# checks/ch09_selection.py  (numpy " + np.__version__ + ")")
    for f in (part1, part2, part3, part4, part5, part6):
        f()
    (HERE / "data" / "ch09-selection.json").write_text(json.dumps(OUT, separators=(",", ":")))
    print("\nwrote data/ch09-selection.json")
