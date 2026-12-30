"""Quantitative verification suite and data generator for Smol Playbook Chapter 6.

Generates books/smol-training-playbook/assets/ch06-data.js (window.CH06) and prints a
deterministic audit log saved to books/smol-training-playbook/data/ch06-checks-2026-12-21.txt.
Runs offline on CPU using .venv/bin/python (no GPU or network calls).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from ch06_examples import (  # noqa: E402
    DEFAULT_SYSTEM,
    avg_at_k_se,
    lint_rendered_chat,
    ngram_overlap,
    normalize_tokens,
    pass_at_k_naive,
    pass_at_k_unbiased,
    render_hybrid_chat,
)

EPS = sys.float_info.epsilon


def main() -> None:
    rng = np.random.default_rng(20261221)
    passed = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal passed
        if not cond:
            raise AssertionError(f"Check failed: {msg}")
        passed += 1

    print("Smol Playbook Ch 6 quantitative checks (Apple M3 Max arm64 CPU)")
    print("=" * 68)

    # 1. Base-model Pareto scatter digitized from p-113.png (12 LLM benchmarks).
    base_models = [
        {"name": "Qwen3 1.7B Base", "params_b": 1.70, "win_pct": 2.12, "pareto": True, "group": "other"},
        {"name": "SmolLM3 3B Base", "params_b": 3.00, "win_pct": 4.00, "pareto": True, "group": "smol"},
        {"name": "Qwen2.5 3B", "params_b": 3.10, "win_pct": 3.12, "pareto": False, "group": "other"},
        {"name": "Llama3.2 3B", "params_b": 3.20, "win_pct": 2.30, "pareto": False, "group": "other"},
        {"name": "Qwen3 4B Base", "params_b": 4.00, "win_pct": 4.91, "pareto": True, "group": "other"},
        {"name": "Gemma3 4B Base", "params_b": 4.30, "win_pct": 4.49, "pareto": False, "group": "other"},
    ]
    # Independently recompute Pareto optimality (smaller params AND higher win rate dominates).
    for m in base_models:
        dominated = any(
            o["params_b"] <= m["params_b"]
            and o["win_pct"] >= m["win_pct"]
            and (o["params_b"] < m["params_b"] or o["win_pct"] > m["win_pct"])
            for o in base_models
        )
        check((not dominated) == m["pareto"], f"Pareto flag mismatch for {m['name']}")
    print(f"[1] Base-model Pareto frontier (p. 113 digitized): {sum(m['pareto'] for m in base_models)}/6 models on frontier")
    for m in base_models:
        tag = "Pareto" if m["pareto"] else "dominated"
        print(f"    {m['name']:18s}: N={m['params_b']:.2f}B, win={m['win_pct']:.2f}% ({tag})")

    # 2. SmolLM3 post-training eval suite (p. 118 table) and sampling SE breakdown.
    eval_suite = [
        {"name": "AIME25", "cat": "Competitive math", "n_val": 30, "n_full": 30, "k_val": 64, "metric": "avg@64"},
        {"name": "LiveCodeBench", "cat": "Competitive code", "n_val": 100, "n_full": 268, "k_val": 16, "metric": "avg@16"},
        {"name": "GPQA Diamond", "cat": "Graduate reasoning", "n_val": 198, "n_full": 198, "k_val": 8, "metric": "avg@8"},
        {"name": "IFEval", "cat": "Instruction follow", "n_val": 541, "n_full": 541, "k_val": 1, "metric": "accuracy"},
        {"name": "MixEval Hard", "cat": "Alignment", "n_val": 1000, "n_full": 1000, "k_val": 1, "metric": "accuracy"},
        {"name": "BFCL v3", "cat": "Tool use", "n_val": 4441, "n_full": 4441, "k_val": 1, "metric": "mixed"},
        {"name": "Global MMLU", "cat": "Multilingual Q&A", "n_val": 6400, "n_full": 590000, "k_val": 1, "metric": "accuracy"},
        {"name": "GSMPlus", "cat": "Robustness", "n_val": 2400, "n_full": 10000, "k_val": 1, "metric": "accuracy"},
        {"name": "RULER", "cat": "Long context", "n_val": 6500, "n_full": 6500, "k_val": 1, "metric": "accuracy"},
    ]
    # Compute worst-case Bernoulli (p=0.5) conditional within-problem SE at k=1 vs k=k_val,
    # and compare against between-problem SE at p_i in {0.0, 1.0} (max problem variance 0.25/N).
    eval_se_rows = []
    for ev in eval_suite:
        n_q = ev["n_val"]
        k_v = ev["k_val"]
        se1 = avg_at_k_se([0.5] * n_q, 1)["se_within"]
        sek = avg_at_k_se([0.5] * n_q, k_v)["se_within"]
        se_between_max = math.sqrt(0.25 / n_q)
        check(abs(sek - se1 / math.sqrt(k_v)) <= 64 * EPS, f"sqrt(k) scaling failed for {ev['name']}")
        eval_se_rows.append({
            "name": ev["name"],
            "n_val": n_q,
            "k_val": k_v,
            "se_k1_pp": round(100 * se1, 3),
            "se_kval_pp": round(100 * sek, 3),
            "ci95_k1_pp": round(100 * 1.96 * se1, 2),
            "ci95_kval_pp": round(100 * 1.96 * sek, 2),
            "se_between_max_pp": round(100 * se_between_max, 2),
        })
    print("\n[2] Evaluation suite conditional within-problem SE at p=0.5 (p. 118):")
    for r in eval_se_rows[:5]:
        print(
            f"    {r['name']:14s} N={r['n_val']:4d}, k={r['k_val']:2d}: "
            f"SE(avg@1)={r['se_k1_pp']:.2f} pp, SE(avg@k)={r['se_kval_pp']:.2f} pp, "
            f"max between-prompt SE={r['se_between_max_pp']:.2f} pp"
        )

    # 3. Exact unbiased pass@k vs naive plug-in, cross-checked against Monte Carlo subsampling.
    n_demo, c_demo = 16, 2
    passk_demo = []
    # Pool of 16 samples with 2 correct; draw 60,000 random subsets of size k without replacement.
    pool = np.array([1] * c_demo + [0] * (n_demo - c_demo), dtype=np.int8)
    mc_trials = 60000
    max_mc_z = 0.0
    for k in range(1, n_demo + 1):
        unb = pass_at_k_unbiased(n_demo, c_demo, k)
        nai = pass_at_k_naive(n_demo, c_demo, k)
        exact_comb = 1.0 - math.comb(n_demo - c_demo, k) / math.comb(n_demo, k) if n_demo - c_demo >= k else 1.0
        check(abs(unb - exact_comb) <= 256 * EPS, f"pass@{k} product != exact comb")
        if k == 1:
            check(abs(unb - nai) <= 64 * EPS, "pass@1 must agree with naive")
        else:
            check(unb > nai, f"naive should underestimate pass@{k} when c={c_demo}")
        # Monte Carlo check via vectorised random choice per trial (k=4,8,12,16).
        mc_est = None
        if k in (1, 4, 8, 12, 16):
            # Sample k indices without replacement via argsort of uniform matrix (mc_trials, n_demo).
            scores = rng.random((mc_trials, n_demo))
            idx = np.argpartition(scores, k - 1, axis=1)[:, :k]
            hits = (pool[idx].sum(axis=1) > 0).astype(float)
            mc_est = float(hits.mean())
            mc_se = math.sqrt(unb * (1.0 - unb) / mc_trials)
            if mc_se > 0:
                z = abs(mc_est - unb) / mc_se
                max_mc_z = max(max_mc_z, z)
                check(z < 4.5, f"MC mismatch at k={k}: z={z:.2f}")
            else:
                check(mc_est == unb, f"Exact boundary MC mismatch at k={k}")
        passk_demo.append({
            "k": k,
            "unbiased": round(unb, 6),
            "naive": round(nai, 6),
            "gap": round(unb - nai, 6),
            "mc": round(mc_est, 5) if mc_est is not None else None,
        })
    # Large-n overflow guard check (n=1000, c=40, k=50).
    unb_big = pass_at_k_unbiased(1000, 40, 50)
    exact_big = 1.0 - math.comb(960, 50) / math.comb(1000, 50)
    check(abs(unb_big - exact_big) <= 512 * EPS, "Large-n pass@k drifted from exact comb")
    # Short check at c=0 and c=n.
    check(pass_at_k_unbiased(16, 0, 8) == 0.0, "c=0 must give 0")
    check(pass_at_k_unbiased(16, 16, 1) == 1.0, "c=n must give 1")
    print(f"\n[3] pass@k verification (n={n_demo}, c={c_demo}; MC {mc_trials} draws, max |z|={max_mc_z:.2f}):")
    for row in [passk_demo[0], passk_demo[3], passk_demo[7], passk_demo[11], passk_demo[15]]:
        print(
            f"    k={row['k']:2d}: unbiased={row['unbiased']:.4f}, naive={row['naive']:.4f}, "
            f"gap={row['gap']:+.4f}, MC={row['mc']:.4f}"
        )

    # Unbiasedness over repeated experiments: average both estimators over c ~ Binomial(16, 0.125).
    p_t, n_t, k_t = 0.125, 16, 12
    w = [math.comb(n_t, c) * p_t**c * (1 - p_t) ** (n_t - c) for c in range(n_t + 1)]
    ub = [pass_at_k_unbiased(n_t, c, k_t) for c in range(n_t + 1)]
    truth = 1 - (1 - p_t) ** k_t
    mean_u = sum(a * b for a, b in zip(w, ub))
    mean_n = sum(a * pass_at_k_naive(n_t, c, k_t) for c, a in enumerate(w))
    sd_u = math.sqrt(sum(a * (b - mean_u) ** 2 for a, b in zip(w, ub)))
    check(abs(mean_u - truth) < 1e-12 and mean_n < truth - 0.1, "pass@k expectation check failed")
    print(f"    True p={p_t}, n={n_t}, k={k_t}: truth={truth:.3f}, E[unbiased]={mean_u:.3f} (SD {sd_u:.2f}), E[naive]={mean_n:.3f}")

    # 4. N-gram decontamination benchmark (synthetic 40-doc corpus with 4 distinct classes).
    bench_prompts = [
        "Calculate the sum of all positive integers strictly less than one hundred that are divisible by three or five.",
        "Given a sorted array of distinct integers find the index of a target value using binary search in logarithmic time.",
        "A fair six sided die is rolled three independent times what is the probability that the total equals twelve.",
        "Prove that for every positive integer n the sum of the first n odd integers equals the square of n.",
        "Write a Python function that merges two sorted linked lists into a single ascending linked list without extra nodes.",
        "Find the shortest path distance from source vertex zero to every other vertex in a graph with nonnegative edge weights.",
        "Explain why cosine learning rate decay cools parameters more gently near the end of training than a sudden step drop.",
        "Compute the determinant of a three by three matrix by expanding along the first row and simplifying every cofactor.",
        "Determine the expected number of coin flips needed to observe two consecutive heads when tossing a fair balanced coin.",
        "Implement a stack data structure that supports push pop top and retrieving the minimum element in constant time.",
    ]
    # 10 exact/wrapper leaks, 10 lightly edited leaks, 10 semantic paraphrases, 10 clean negatives.
    exact_leaks = [
        f"Practice problem sheet: {p} Show every intermediate derivation clearly." for p in bench_prompts
    ]
    edited_leaks = [
        "Calculate the sum of all positive integers strictly below one hundred that are multiples of three or five.",
        "Given a sorted list of unique integers find the position of a target value using binary search in logarithmic time.",
        "A fair six sided die is tossed three independent times what is the chance that the sum equals twelve.",
        "Prove that for every positive integer m the total of the first m odd integers equals the square of m.",
        "Write a Python helper that merges two sorted linked lists into one ascending linked list without extra memory.",
        "Find the shortest path length from source node zero to every other node in a graph with nonnegative edge weights.",
        "Explain why cosine learning rate schedule cools weights more gently near the end of training than a sharp step drop.",
        "Compute the determinant of a three by three array by expanding across the first row and reducing every cofactor.",
        "Determine the expected count of coin flips required to observe two consecutive heads when flipping a fair balanced coin.",
        "Implement a stack container that supports push pop peek and returning the minimum element in constant time.",
    ]
    paraphrases = [
        "Total all natural numbers under 100 divisible by 3 or 5.",
        "Locate a key inside an ordered integer vector in O(log n) steps via halving.",
        "Roll three standard cubes; compute odds their faces add to 12.",
        "Show by induction that adding 1 + 3 + ... + (2k-1) always gives k squared.",
        "Splice a pair of ordered singly linked chains into one ordered chain in place.",
        "Run Dijkstra relaxation from vertex 0 across non-negative weighted edges.",
        "Contrast smooth cosine annealing tail gradients against abrupt milestone LR drops.",
        "Evaluate det(A) for a 3x3 grid using row-one Laplace cofactor expansion.",
        "Average toss count until HH appears for an unbiased coin.",
        "Design a LIFO buffer supporting O(1) push, pop, top, and getMin queries.",
    ]
    clean_negatives = [
        "Calculate the sum of all monthly utility bills recorded in the spreadsheet for the northern warehouse office.",
        "Given a sorted catalog of botanical specimens record the shelf code and greenhouse humidity for every fern sample.",
        "A fair trade coffee roaster packs beans in three distinct bag sizes roasted every Tuesday and Thursday morning.",
        "Prove your hiking club membership by uploading a photograph taken at the summit cabin before the autumn equinox.",
        "Write a Python script that parses municipal rainfall CSV files and prints the wettest week of each calendar year.",
        "Find the shortest bicycle commute route between the public library and the ferry terminal avoiding steep cobblestone hills.",
        "Explain why ceramic kiln operators lower burner power slowly during annealing to stop stoneware glazes from cracking.",
        "Compute the grocery subtotal for three baking trays of sourdough loaves including flour yeast water and sea salt.",
        "Determine the expected shelf life of homemade yogurt stored inside a glass jar at four degrees Celsius.",
        "Implement a checklist routine for inspecting bicycle tire pressure brake pads chain tension and headlamp battery charge.",
    ]

    decontam_docs = []
    for cls, arr in [
        ("exact", exact_leaks),
        ("edited", edited_leaks),
        ("paraphrase", paraphrases),
        ("clean", clean_negatives),
    ]:
        for i, text in enumerate(arr):
            decontam_docs.append({"cls": cls, "bench_idx": i, "text": text})

    n_grid = [3, 5, 8, 10, 13]
    thresholds = [round(x, 2) for x in np.linspace(0.05, 1.00, 20)]
    # Precompute pairwise max containment matrix (doc vs matched bench) for Widget 1 instant updates.
    decontam_curves = {}
    max_scores_by_n = {}
    for n_val in n_grid:
        scores = []
        for d in decontam_docs:
            best = max(float(ngram_overlap(p, d["text"], n=n_val, normalize=True)["containment"]) for p in bench_prompts)
            scores.append(best)
        max_scores_by_n[str(n_val)] = scores
        roc = []
        for th in thresholds:
            tp_exact = sum(1 for d, sc in zip(decontam_docs, scores) if d["cls"] == "exact" and sc >= th)
            tp_edit = sum(1 for d, sc in zip(decontam_docs, scores) if d["cls"] == "edited" and sc >= th)
            tp_para = sum(1 for d, sc in zip(decontam_docs, scores) if d["cls"] == "paraphrase" and sc >= th)
            fp_clean = sum(1 for d, sc in zip(decontam_docs, scores) if d["cls"] == "clean" and sc >= th)
            roc.append({
                "tau": th,
                "tp_exact": tp_exact,
                "tp_edit": tp_edit,
                "tp_para": tp_para,
                "fp_clean": fp_clean,
                "tpr_all": round((tp_exact + tp_edit + tp_para) / 30.0, 4),
                "tpr_lex": round((tp_exact + tp_edit) / 20.0, 4),
                "fpr": round(fp_clean / 10.0, 4),
            })
        decontam_curves[str(n_val)] = roc

    # Verify expected qualitative behavior: exact leaks hit 1.0 at n=8, paraphrases evade n=8.
    check(decontam_curves["8"][9]["tp_exact"] == 10, "Exact leaks must be caught at n=8, tau=0.50")
    check(decontam_curves["8"][9]["tp_para"] == 0, "Semantic paraphrases must evade n=8, tau=0.50")
    check(decontam_curves["8"][9]["fp_clean"] == 0, "Clean negatives must have 0 FP at n=8, tau=0.50")
    print("\n[4] N-gram decontamination corpus (40 docs, synthetic stand-in):")
    for tau_show in (0.05, 0.10, 0.50):
        print(f"    -- tau={tau_show:.2f} --")
        for n_val in n_grid:
            row_t = [r for r in decontam_curves[str(n_val)] if abs(r["tau"] - tau_show) < 0.01][0]
            print(
                f"    n={n_val:2d}: exact={row_t['tp_exact']:2d}/10, edited={row_t['tp_edit']:2d}/10, "
                f"paraphrase={row_t['tp_para']:2d}/10, clean FP={row_t['fp_clean']:2d}/10"
            )
    # Showcase pairs for Widget 1 highlight strip.
    showcase_pairs = [
        {"id": "exact", "label": "Exact + wrapper", "bench": bench_prompts[0], "train": exact_leaks[0]},
        {"id": "edited", "label": "Lightly edited", "bench": bench_prompts[0], "train": edited_leaks[0]},
        {"id": "paraphrase", "label": "Semantic paraphrase", "bench": bench_prompts[0], "train": paraphrases[0]},
        {"id": "clean", "label": "Clean shared opener", "bench": bench_prompts[0], "train": clean_negatives[0]},
    ]
    # Verify exact showcase n=5 and n=8 scores match Python.
    for sp in showcase_pairs:
        ov5 = ngram_overlap(sp["bench"], sp["train"], n=5, normalize=True)
        ov8 = ngram_overlap(sp["bench"], sp["train"], n=8, normalize=True)
        print(f"    pair [{sp['id']:10s}]: 5-gram={ov5['containment']:.3f} ({ov5['shared']}/{ov5['bench_ngrams']}), 8-gram={ov8['containment']:.3f} ({ov8['shared']}/{ov8['bench_ngrams']})")

    # 5. Framework matrix (p. 119) and chat-template matrix (p. 124).
    frameworks = [
        {"name": "TRL", "SFT": 1, "PO": 1, "RL": 1, "MM": 1, "FullFT": 1, "LoRA": 1, "Dist": 1},
        {"name": "Axolotl", "SFT": 1, "PO": 1, "RL": 1, "MM": 1, "FullFT": 1, "LoRA": 1, "Dist": 1},
        {"name": "OpenInstruct", "SFT": 1, "PO": 1, "RL": 1, "MM": 0, "FullFT": 1, "LoRA": 1, "Dist": 1},
        {"name": "Unsloth", "SFT": 1, "PO": 1, "RL": 1, "MM": 1, "FullFT": 1, "LoRA": 1, "Dist": 1},
        {"name": "vERL", "SFT": 1, "PO": 0, "RL": 1, "MM": 1, "FullFT": 1, "LoRA": 1, "Dist": 1},
        {"name": "Prime RL", "SFT": 1, "PO": 0, "RL": 1, "MM": 0, "FullFT": 1, "LoRA": 1, "Dist": 1},
        {"name": "PipelineRL", "SFT": 0, "PO": 0, "RL": 1, "MM": 0, "FullFT": 1, "LoRA": 1, "Dist": 1},
        {"name": "ART", "SFT": 0, "PO": 0, "RL": 1, "MM": 0, "FullFT": 0, "LoRA": 1, "Dist": 0},
        {"name": "TorchForge", "SFT": 1, "PO": 0, "RL": 1, "MM": 0, "FullFT": 1, "LoRA": 0, "Dist": 1},
        {"name": "NemoRL", "SFT": 1, "PO": 1, "RL": 1, "MM": 0, "FullFT": 1, "LoRA": 0, "Dist": 1},
        {"name": "OpenRLHF", "SFT": 1, "PO": 1, "RL": 1, "MM": 0, "FullFT": 1, "LoRA": 1, "Dist": 1},
    ]
    full_stack_all7 = [f["name"] for f in frameworks if sum(f[c] for c in ("SFT", "PO", "RL", "MM", "FullFT", "LoRA", "Dist")) == 7]
    check(full_stack_all7 == ["TRL", "Axolotl", "Unsloth"], f"Unexpected 7/7 frameworks: {full_stack_all7}")
    rl_capable = sum(f["RL"] for f in frameworks)
    check(rl_capable == 11, "All 11 frameworks on p. 119 support RL")
    print(f"\n[5] Frameworks (p. 119): {len(frameworks)} listed, {rl_capable}/11 support RL, {len(full_stack_all7)}/11 cover all 7 features ({', '.join(full_stack_all7)})")

    chat_templates = [
        {"name": "ChatML", "sys": 1, "tools": 1, "reason": 0, "infer": 1},
        {"name": "Qwen3", "sys": 1, "tools": 1, "reason": 1, "infer": 1},
        {"name": "DeepSeek-R1", "sys": 0, "tools": 0, "reason": 1, "infer": 1},
        {"name": "Llama 3", "sys": 1, "tools": 1, "reason": 0, "infer": 1},
        {"name": "Gemma 3", "sys": 1, "tools": 0, "reason": 0, "infer": 0},
        {"name": "Command A Reason.", "sys": 1, "tools": 1, "reason": 1, "infer": 0},
        {"name": "GPT-OSS", "sys": 1, "tools": 1, "reason": 1, "infer": 1},
    ]
    all4 = [t["name"] for t in chat_templates if t["sys"] + t["tools"] + t["reason"] + t["infer"] == 4]
    check(all4 == ["Qwen3", "GPT-OSS"], f"Unexpected 4/4 templates: {all4}")
    print(f"    Chat templates (p. 124): 2/7 support all 4 columns ({', '.join(all4)})")

    # 6. Hybrid reasoning baseline data mixture (p. 123 table) and arithmetic slip audit.
    mix_rows = [
        {"name": "Everyday Conv.", "mode": "/no_think", "examples": 2260, "pct_ex": 2.3, "tok_m": 0.6, "pct_tok": 0.8, "avg_tok": 260.2},
        {"name": "SystemChats 30k", "mode": "/no_think", "examples": 33997, "pct_ex": 35.2, "tok_m": 21.5, "pct_tok": 28.2, "avg_tok": 631.9},
        {"name": "Tulu 3 Personas IF", "mode": "/no_think", "examples": 29970, "pct_ex": 31.0, "tok_m": 13.3, "pct_tok": 17.5, "avg_tok": 444.5},
        {"name": "Everyday Conv. (Q3)", "mode": "/think", "examples": 2057, "pct_ex": 2.1, "tok_m": 3.1, "pct_tok": 4.1, "avg_tok": 1522.4},
        {"name": "SystemChats (Q3)", "mode": "/think", "examples": 27436, "pct_ex": 28.4, "tok_m": 29.4, "pct_tok": 38.6, "avg_tok": 1070.8},
        {"name": "s1k-1.1", "mode": "/think", "examples": 835, "pct_ex": 0.9, "tok_m": 8.2, "pct_tok": 10.8, "avg_tok": 8859.3},
    ]
    tot_ex = sum(r["examples"] for r in mix_rows)
    tot_tok_m = round(sum(r["tok_m"] for r in mix_rows), 1)
    unweighted_mean = sum(r["avg_tok"] for r in mix_rows) / len(mix_rows)
    weighted_mean_tok = (tot_tok_m * 1e6) / tot_ex
    weighted_mean_rows = sum(r["examples"] * r["avg_tok"] for r in mix_rows) / tot_ex
    nothink_ex_pct = 100 * sum(r["examples"] for r in mix_rows if r["mode"] == "/no_think") / tot_ex
    nothink_tok_pct = sum(r["pct_tok"] for r in mix_rows if r["mode"] == "/no_think")
    think_ex_pct = 100 * sum(r["examples"] for r in mix_rows if r["mode"] == "/think") / tot_ex
    think_tok_pct = sum(r["pct_tok"] for r in mix_rows if r["mode"] == "/think")
    s1k_implied_tok_m = mix_rows[-1]["examples"] * mix_rows[-1]["avg_tok"] / 1e6
    s1k_ratio_jump = mix_rows[-1]["pct_tok"] / mix_rows[-1]["pct_ex"]
    check(tot_ex == 96555, "Total examples mismatch")
    check(abs(tot_tok_m - 76.1) < 1e-9, "Total tokens mismatch")
    check(abs(unweighted_mean - 2131.5) < 0.05, "Unweighted mean != printed 2131.5")
    print("\n[6] Hybrid baseline data mixture audit (p. 123):")
    print(f"    Total examples={tot_ex:,}, total tokens={tot_tok_m:.1f}M")
    print(f"    Printed avg (unweighted mean of 6 rows) = {unweighted_mean:.1f} tok/ex")
    print(f"    True weighted mean (76.1M / 96,555)     = {weighted_mean_tok:.1f} tok/ex (inflation {unweighted_mean/weighted_mean_tok:.2f}x)")
    print(f"    Row-weighted mean (sum n_i*a_i / sum n) = {weighted_mean_rows:.1f} tok/ex")
    print(f"    s1k-1.1 jump: {mix_rows[-1]['pct_ex']:.1f}% ex -> {mix_rows[-1]['pct_tok']:.1f}% tok ({s1k_ratio_jump:.1f}x); 835*8859.3={s1k_implied_tok_m:.3f}M vs 8.2M (+{8.2e6/835 - 8859.3:.1f} tok/ex)")
    print(f"    Mode split: /no_think = {nothink_ex_pct:.1f}% ex / {nothink_tok_pct:.1f}% tok; /think = {think_ex_pct:.1f}% ex / {think_tok_pct:.1f}% tok")

    # 7. Baby-baseline /no_think bars digitized from p-126.png (frozen dropdown state).
    baby_bars = [
        {"bench": "AIME25", "instruct": 2.1, "hybrid": 2.1},
        {"bench": "GPQA-D", "instruct": 27.1, "hybrid": 28.7},
        {"bench": "LCB v4", "instruct": 9.2, "hybrid": 13.1},
        {"bench": "IFEval", "instruct": 65.6, "hybrid": 67.2},
        {"bench": "Global MMLU", "instruct": 45.2, "hybrid": 39.4},
    ]
    # Sampling SE of (hybrid - instruct) at the plotted rates, one run each, N and k from p. 118.
    for b, (n_q, k_q) in zip(baby_bars, [(30, 64), (198, 8), (100, 16), (541, 1), (6400, 1)]):
        b["se_diff"] = 100 * math.sqrt(sum(v / 100 * (1 - v / 100) for v in (b["instruct"], b["hybrid"])) / (n_q * k_q))
    print("\n[7] Baby baseline /no_think digitized from p-126.png (Thinking tab hidden in PDF):")
    for b in baby_bars:
        print(f"    {b['bench']:12s}: Instruct={b['instruct']:.1f}%, Hybrid={b['hybrid']:.1f}%, delta={b['hybrid']-b['instruct']:+.1f} pp (SE of difference {b['se_diff']:.1f})")

    # 8. Real Jinja2 hybrid chat template + bug linter tests.
    msgs_3 = [
        {
            "role": "user",
            "content": "Compute 17 * 24 quickly.",
        },
        {
            "role": "assistant",
            "thinking": "17 * 20 = 340 and 17 * 4 = 68. Sum is 340 + 68 = 408.",
            "content": "17 times 24 equals 408.",
        },
        {
            "role": "user",
            "content": "Now subtract 59 from that result.",
        },
        {
            "role": "assistant",
            "thinking": "408 - 60 = 348, then add 1 back to get 349.",
            "content": "408 minus 59 equals 349.",
        },
        {
            "role": "user",
            "content": "Divide 349 by 5 and give the remainder.",
        },
        {
            "role": "assistant",
            "thinking": "5 * 69 = 345, and 349 - 345 = 4.",
            "content": "Quotient 69 with remainder 4.",
        },
    ]
    ret_str, ret_spans = render_hybrid_chat(
        msgs_3, enable_thinking=True, custom_instructions="You are a concise math tutor.", strip_prior_thinking=False
    )
    strp_str, strp_spans = render_hybrid_chat(
        msgs_3, enable_thinking=True, custom_instructions="You are a concise math tutor.", strip_prior_thinking=True
    )
    check(ret_str.count("<think>") == 3, "Retained 3-turn chat must keep 3 <think> blocks")
    check(strp_str.count("<think>") == 1, "Stripped 3-turn chat must keep only 1 <think> block")
    check(len(strp_str) < len(ret_str), "Stripped chat must be shorter than retained chat")
    check(lint_rendered_chat(ret_str, enable_thinking=True, expected_custom_instructions="You are a concise math tutor.", bos_token="", expected_assistant_turns=3) == [], "Clean retained chat triggered lint")

    # Test all 6 bug classes explicitly.
    msgs_vamp = [
        {"role": "user", "content": "I am trying to set up my phone, can you help?"},
        {"role": "assistant", "thinking": None, "content": "Of course, even as a vampire, setup can be tricky."},
    ]
    b_none, _ = render_hybrid_chat(msgs_vamp, enable_thinking=False, custom_instructions=None)
    issues_none = lint_rendered_chat(b_none, enable_thinking=False, expected_custom_instructions="You are a vampire technologist", bos_token="")
    check(issues_none == ["custom_instructions_dropped"], f"custom_instructions=None missed: {issues_none}")
    # Also verify missing system header is caught even without DEFAULT_SYSTEM present.
    b_nosys = ret_str.replace("<|im_start|>system", "<|im_start|>other", 1)
    issues_nosys = lint_rendered_chat(b_nosys, enable_thinking=True, expected_custom_instructions="You are a concise math tutor.", bos_token="", expected_assistant_turns=3)
    check("custom_instructions_dropped" in issues_nosys, f"missing system header missed: {issues_nosys}")
    # Also verify trailing EOS whitespace and Unicode accented tokenization.
    b_eos_ws = ret_str.replace("<|im_end|>\n", "<|im_end|>  \n", 1)
    issues_eos_ws = lint_rendered_chat(b_eos_ws, enable_thinking=True, expected_custom_instructions="You are a concise math tutor.", bos_token="", expected_assistant_turns=3)
    check("trailing_eos_whitespace" in issues_eos_ws, f"trailing eos whitespace missed: {issues_eos_ws}")
    check(normalize_tokens("Résoudre l'équation!") == ["résoudre", "l", "équation"], "Unicode normalization failed")

    msgs_empty_think = [
        {"role": "user", "content": "Explain why sky is blue."},
        {"role": "assistant", "thinking": "", "content": "Rayleigh scattering favours shorter blue wavelengths."},
    ]
    b_emp, _ = render_hybrid_chat(msgs_empty_think, enable_thinking=True, custom_instructions="Be precise.")
    issues_emp = lint_rendered_chat(b_emp, enable_thinking=True, expected_custom_instructions="Be precise.", bos_token="")
    check("empty_think_in_think_mode" in issues_emp, f"empty think missed: {issues_emp}")

    b_bos = "<|begin_of_text|><|begin_of_text|>" + b_emp
    issues_bos = lint_rendered_chat(b_bos, enable_thinking=True, expected_custom_instructions="Be precise.", bos_token="<|begin_of_text|>")
    check("duplicate_bos" in issues_bos, f"duplicate bos missed: {issues_bos}")

    b_no_eos = ret_str[:-len("<|im_end|>")]
    issues_eos = lint_rendered_chat(b_no_eos, enable_thinking=True, expected_custom_instructions="You are a concise math tutor.", bos_token="", expected_assistant_turns=3)
    check("missing_eos" in issues_eos, f"missing eos missed: {issues_eos}")

    b_ws = ret_str.replace("<|im_start|>assistant\n", "<|im_start|>assistant  \n", 1)
    issues_ws = lint_rendered_chat(b_ws, enable_thinking=True, expected_custom_instructions="You are a concise math tutor.", bos_token="", expected_assistant_turns=3)
    check("trailing_role_whitespace" in issues_ws, f"trailing whitespace missed: {issues_ws}")

    b_unclosed = ret_str.replace("</think>", "", 1)
    issues_unc = lint_rendered_chat(b_unclosed, enable_thinking=True, expected_custom_instructions="You are a concise math tutor.", bos_token="", expected_assistant_turns=3)
    check("unclosed_think_tag" in issues_unc, f"unclosed think missed: {issues_unc}")

    print("\n[8] Jinja2 hybrid chat template and 6-bug linter checks:")
    print(f"    3-turn /think chars: retained={len(ret_str)}, stripped={len(strp_str)}, saved={len(ret_str)-len(strp_str)} ({100*(1-len(strp_str)/len(ret_str)):.1f}%)")
    print(f"    All 6 bug injectors detected cleanly: custom_drop, empty_think, dup_bos, missing_eos, trailing_ws, unclosed_think")
    check(DEFAULT_SYSTEM in b_none, "Default system prompt must appear when custom_instructions is None")

    # 9. Three Companion Self-Checks (distinct numbers, zero overlap with scenes/widgets!).
    # Self-Check 1: n=12, c=3, k in {1, 4, 8, 12} + N=25 problems at mean p=0.40.
    ex1_ks = [1, 4, 8, 12]
    ex1_passk = []
    for k in ex1_ks:
        u = pass_at_k_unbiased(12, 3, k)
        nv = pass_at_k_naive(12, 3, k)
        ex1_passk.append({"k": k, "unbiased": u, "naive": nv, "gap": u - nv})
    ex1_hom_k1 = avg_at_k_se([0.40] * 25, 1)
    ex1_hom_k16 = avg_at_k_se([0.40] * 25, 16)
    ex1_hom_k64 = avg_at_k_se([0.40] * 25, 64)
    # Bimodal: 12 problems at p=0.10, 12 at p=0.70, 1 at p=0.40 -> exact mean 0.40.
    bimodal_p = [0.10] * 12 + [0.70] * 12 + [0.40]
    check(abs(sum(bimodal_p) / len(bimodal_p) - 0.40) <= 16 * EPS, "Bimodal mean must equal 0.40")
    ex1_bi_k1 = avg_at_k_se(bimodal_p, 1)
    ex1_bi_k16 = avg_at_k_se(bimodal_p, 16)
    ex1_bi_k64 = avg_at_k_se(bimodal_p, 64)
    print("\n[9a] Self-Check 1 (n=12, c=3; N=25, mean p=0.40):")
    for r in ex1_passk:
        print(f"    pass@{r['k']:2d}: unbiased={r['unbiased']:.6f}, naive={r['naive']:.6f}, gap={r['gap']:+.6f}")
    print(f"    Homogeneous p=0.40: SE_within(k=1)={100*ex1_hom_k1['se_within']:.3f} pp, (k=16)={100*ex1_hom_k16['se_within']:.3f} pp, (k=64)={100*ex1_hom_k64['se_within']:.3f} pp")
    print(f"    Bimodal (12@0.1, 12@0.7, 1@0.4): SE_between={100*ex1_bi_k16['se_between']:.3f} pp, SE_within(k=1)={100*ex1_bi_k1['se_within']:.3f} pp, (k=16)={100*ex1_bi_k16['se_within']:.3f} pp, (k=64)={100*ex1_bi_k64['se_within']:.3f} pp")
    print(f"    Bimodal SE_total: k=1->{100*ex1_bi_k1['se_total']:.3f} pp, k=16->{100*ex1_bi_k16['se_total']:.3f} pp, k=64->{100*ex1_bi_k64['se_total']:.3f} pp")

    # Self-Check 2: 4-dataset mixture + 12-word prompt 5-gram edit.
    sc2_rows = [
        ("D1 Chat", 1200, 300),
        ("D2 Instruct", 20000, 500),
        ("D3 Reason-S", 15000, 800),
        ("D4 Reason-L", 500, 7200),
    ]
    sc2_ex = sum(e for _, e, _ in sc2_rows)
    sc2_tok = sum(e * a for _, e, a in sc2_rows)
    sc2_unw = sum(a for _, _, a in sc2_rows) / len(sc2_rows)
    sc2_wt = sc2_tok / sc2_ex
    p_orig = "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12"
    p_edit = "w1 w2 w3 w4 x5 w6 w7 w8 x9 w10 w11 w12"
    ov_sc2 = ngram_overlap(p_orig, p_edit, n=5, normalize=True)
    # 12 words -> 8 5-grams; changing positions 5 and 9 breaks all 8! Check explicitly:
    # starts 0:[1..5], 1:[2..6], 2:[3..7], 3:[4..8], 4:[5..9], 5:[6..10], 6:[7..11], 7:[8..12]
    # Pos 5 hits starts 0,1,2,3,4; pos 9 hits starts 4,5,6,7 -> ALL 8 break!
    # Wait: let us pick positions 5 and 6 so 2 survive? Or 5 and 9 is an AWESOME surprise! Let us verify both:
    check(ov_sc2["bench_ngrams"] == 8 and ov_sc2["shared"] == 0, "Expected 0/8 surviving 5-grams for edits at pos 5 and 9")
    print("\n[9b] Self-Check 2 (4-dataset mix & 5-gram edit):")
    for nm, e, a in sc2_rows:
        print(f"    {nm:12s}: {e:6d} ex ({100*e/sc2_ex:5.2f}%), {e*a/1e6:5.2f}M tok ({100*e*a/sc2_tok:5.2f}%)")
    print(f"    Total: {sc2_ex:,} ex, {sc2_tok/1e6:.2f}M tok; unweighted={sc2_unw:.2f}, weighted={sc2_wt:.2f}, ratio={sc2_unw/sc2_wt:.3f}x")
    print(f"    12-word 5-gram edit at positions 5 & 9: shared={ov_sc2['shared']}/{ov_sc2['bench_ngrams']}, containment={ov_sc2['containment']:.4f}, jaccard={ov_sc2['jaccard']:.4f}")

    # Self-Check 3: 5-turn hybrid dialogue token budget & loss-mask share.
    T_turns = 5
    s_sys = 160
    u_tok = 120
    r_tok = 900
    a_tok = 200
    h_u = 12     # masked user wrapper (<|im_start|>user\n + <|im_end|>\n)
    h_a = 10     # masked assistant start tag (<|im_start|>assistant\n)
    e_a = 2      # supervised assistant EOS + newline
    tag_think = 4  # <think>\n + \n</think>\n (counted inside r_tok or separately? Keep explicit: included in r_tok!)
    ret_total = s_sys + T_turns * (h_u + u_tok + h_a + r_tok + a_tok + e_a)
    strp_total = s_sys + T_turns * (h_u + u_tok + h_a + a_tok + e_a) + r_tok
    saved_tok = ret_total - strp_total
    ret_sup = T_turns * (r_tok + a_tok + e_a)
    strp_sup = T_turns * (a_tok + e_a) + r_tok
    check(saved_tok == (T_turns - 1) * r_tok, "Stripping savings must equal (T-1)*r")
    print("\n[9c] Self-Check 3 (5-turn hybrid dialogue, s=160, u=120, r=900, a=200, h_u=12, h_a=10, e_a=2):")
    print(f"    Retained total={ret_total} tok, supervised={ret_sup} tok ({100*ret_sup/ret_total:.2f}%)")
    print(f"    Stripped total={strp_total} tok, supervised={strp_sup} tok ({100*strp_sup/strp_total:.2f}%)")
    print(f"    Saved by stripping={saved_tok} tok ({100*saved_tok/ret_total:.2f}% of retained context)")

    print(f"\nAll {passed} assertions passed.")

    # Export clean compact window.CH06 bundle for scenes and widgets.
    data = {
        "meta": {
            "source": "Allal et al., The Smol Training Playbook (Hugging Face, Oct. 2025), Ch 6, pp. 113-129",
            "hardware": "Apple M3 Max arm64 CPU (Python 3.13.9, Jinja2 3.1.6, NumPy 2.5.5)",
        },
        "baseModels": base_models,
        "evalSuite": eval_suite,
        "evalSE": eval_se_rows,
        "passkDemo": {"n": n_demo, "c": c_demo, "rows": passk_demo},
        "decontam": {
            "nGrid": n_grid,
            "thresholds": thresholds,
            "curves": decontam_curves,
            "docClasses": [d["cls"] for d in decontam_docs],
            "maxScoresByN": max_scores_by_n,
            "showcase": showcase_pairs,
        },
        "frameworks": frameworks,
        "chatTemplates": chat_templates,
        "mixRows": mix_rows,
        "mixSummary": {
            "totalExamples": tot_ex,
            "totalTokensM": tot_tok_m,
            "printedAvgTok": 2131.5,
            "unweightedMean": round(unweighted_mean, 1),
            "weightedMeanTok": round(weighted_mean_tok, 1),
            "weightedMeanRows": round(weighted_mean_rows, 1),
            "nothinkExPct": round(nothink_ex_pct, 1),
            "nothinkTokPct": round(nothink_tok_pct, 1),
            "thinkExPct": round(think_ex_pct, 1),
            "thinkTokPct": round(think_tok_pct, 1),
            "s1kJumpX": round(s1k_ratio_jump, 1),
        },
        "babyBars": baby_bars,
        "chatDemo": {
            "retainedChars": len(ret_str),
            "strippedChars": len(strp_str),
            "savedPct": round(100 * (1 - len(strp_str) / len(ret_str)), 1),
            "defaultSystem": DEFAULT_SYSTEM,
        },
    }
    out_js = ROOT / "assets" / "ch06-data.js"
    out_js.write_text(
        "/* Generated by checks/ch06_checks.py. Do not edit by hand. */\n"
        f"window.CH06 = {json.dumps(data, indent=2)};\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
