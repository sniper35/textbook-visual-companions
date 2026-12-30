#!/usr/bin/env python3
"""Section 3.1: the arithmetic in the book's prompts, checked, and the page's data file.

    python3 books/xiao-zhu-foundations-llm/checks/ch03a_numbers.py

1. The few-shot pattern of p. 101: (a + b) / (a x b) for each demonstration, exactly (fractions) and
   rounded, against the printed values; and the answer the user's case 19 73 asks for.
2. The MMLU question of p. 114: the identity and inverse of a * b = a + b + 1, found by search over
   integers and by algebra, and every option evaluated under both readings of "(2+a)*-1".
3. The GSM8K demonstrations and answer of p. 114: every <<expression=value>> recomputed.
4. Folds data/ch03a-prompting.json (the GPU run of checks/ch03a_prompting.py) and this script's
   results into assets/ch03a-data.js as window.CH03A.
Log: data/ch03a-numbers-2026-11-29.txt.
"""
import ast
import json
import operator
import re
from fractions import Fraction
from pathlib import Path

BOOK = Path(__file__).resolve().parents[1]
DATE = "2026-11-29"
OUT = []
RES = {}


def log(s=""):
    print(s)
    OUT.append(s)


# ----------------------------------------------------------------------------------- 1. p. 101
log("== 1. The pattern of p. 101: (a + b) / (a x b) ==")
printed = [(12, 5, "0.283"), (3, 1, "1.33"), (-9, 4, "0.138"), (15, 15, "0.133")]
rows = []
for a, b, shown in printed:
    exact = Fraction(a + b, a * b)
    dec = len(shown.split(".")[1])
    rounded = f"{float(exact):.{dec}f}"
    truncated = f"{int(float(exact) * 10 ** dec) / 10 ** dec:.{dec}f}"
    ok = rounded == shown
    rows.append({"a": a, "b": b, "num": a + b, "den": a * b, "exact": float(exact), "printed": shown, "rounded": rounded, "ok": ok})
    log(f"  {a:3d} {b:3d}: ({a + b})/({a * b}) = {exact} = {float(exact):.6f}; rounded to {dec} places {rounded}, "
        f"truncated {truncated}; printed {shown}  {'ok' if ok else 'DIFFERS: the printed value is truncated'}")
q = Fraction(19 + 73, 19 * 73)
log(f"  the user's case 19 73: (92)/(1387) = {float(q):.6f} -> 0.0663")
RES["pattern"] = {"rows": rows, "query": {"a": 19, "b": 73, "num": 92, "den": 1387, "exact": float(q)}}
assert [r["ok"] for r in rows] == [True, True, False, True]

# ----------------------------------------------------------------------------------- 2. p. 114 MMLU
log("\n== 2. The MMLU question of p. 114: a * b = a + b + 1 on the integers ==")
op = lambda a, b: a + b + 1
e = [x for x in range(-50, 51) if all(op(a, x) == a for a in range(-20, 21))]
assert e == [-1]
inv = {a: [b for b in range(-200, 201) if op(a, b) == -1] for a in range(-20, 21)}
assert all(v == [-a - 2] for a, v in inv.items())
log("  identity by search over -50..50: e = -1 (algebra: a + e + 1 = a)")
log("  inverse by search for a in -20..20: b = -a - 2 every time (algebra: a + b + 1 = -1)")
opts = {}
for a in (0, 1, 5):
    vals = {"A": 0, "B": -2, "C": a - 2, "D as (2+a) times -1": (2 + a) * -1, "D as (2+a) * (-1) in the group": op(2 + a, -1)}
    opts[a] = vals
    log(f"  a = {a}: inverse {-a - 2}; options " + ", ".join(f"{k} = {v}" for k, v in vals.items()))
RES["mmlu"] = {"identity": -1, "inverse": "-a-2", "options": {str(a): v for a, v in opts.items()}}
log("  D is the inverse when * in the option means ordinary multiplication; read as the group operation it is 2 + a,")
log("  which is not the inverse. As formulas in a, (A) equals -a - 2 only at a = -2, (B) and (C) only at a = 0.")
log("  The book's underlined D is MMLU's key.")

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def exact(expr):
    """Evaluate + - * / on integers exactly, with fractions, by walking the syntax tree."""
    def ev(n):
        if isinstance(n, ast.Constant):
            return Fraction(n.value)
        if isinstance(n, ast.BinOp):
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        raise ValueError(ast.dump(n))
    return ev(ast.parse(expr, mode="eval").body)


# ----------------------------------------------------------------------------------- 3. p. 114 GSM8K
log("\n== 3. GSM8K, p. 114: every annotation recomputed ==")
texts = {
    "Jerry (demo)": "<<8*2=16>> <<16*2=32>> <<8*4=32>> <<32*2=64>> <<32+64=96>> #### 96",
    "Mary (demo)": "<<8/2=4>> <<6-4=2>> #### 2",
    "Boris (the model's answer)": "<<100-10=90>> <<100-23=77>> <<77+10=87>> <<90-87=3>> #### 3",
}
ann = {}
for k, t in texts.items():
    items = re.findall(r"<<([^=]+)=([^>]+)>>", t)
    bad = [(x, v) for x, v in items if exact(x) != Fraction(v)]
    ann[k] = {"n": len(items), "bad": bad}
    log(f"  {k}: {len(items)} annotations, {len(bad)} wrong")
    assert not bad
log("  Boris: 100 - 10 = 90 apples for Boris, 100 - 23 + 10 = 87 for Beck, 90 - 87 = 3. GSM8K's key is 3.")
log("  Mary: the demonstration's question never says how many trees she planted, yet its solution starts")
log("  'She planted eight trees'. The item is printed exactly as it is in GSM8K's training set")
log("  (openai/gsm8k, main, train), so the flaw is the dataset's, copied faithfully by the book.")
RES["gsm8k_demo_annotations"] = {k: v["n"] for k, v in ann.items()}

# ----------------------------------------------------------------------------------- 3b. p. 100 token cost
log("\n== 3b. The task line that p. 100 repeats in every demonstration, in Qwen3 tokens ==")
try:
    from transformers import AutoTokenizer
    tq = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")       # the Qwen3 tokenizer, the same for every Qwen3 size
    task = "You will be provided with a sentence in English. The task is to output the correct sentence."
    n_task = len(tq(task + "\n", add_special_tokens=False).input_ids)
    RES["task_line_tokens"] = n_task
    log(f"  '{task}' + newline: {n_task} tokens")
except Exception as e:                                   # noqa: BLE001 - optional: needs a tokenizer in the HF cache
    log(f"  skipped ({type(e).__name__}: {e})")

# ----------------------------------------------------------------------------------- 4. data file
gpu = BOOK / "data/ch03a-prompting.json"
data = {"numbers": RES}
if gpu.exists():
    G = json.loads(gpu.read_text())
    # Keep what the page draws; drop the demonstration texts and long completions.
    keep = {k: G.get(k) for k in ("quick", "p100_tokens", "chat", "book_sentence", "fixed4", "fixed4_draw", "gsm8k", "versions", "seconds")}
    keep["models"] = {}
    for name, R in G["models"].items():
        keep["models"][name] = {k: R[k] for k in ("readout", "kshot", "k16_minus_k0", "orders", "formats", "book_math", "book_words", "mmlu")}
    data["gpu"] = keep
    log(f"\nfolded {gpu.name} ({len(G['models'])} models) into assets/ch03a-data.js")
else:
    log("\ndata/ch03a-prompting.json not found: run checks/ch03a_prompting.py on the box first")
sym = BOOK / "data/ch03a-symbols.json"
if sym.exists():
    S = json.loads(sym.read_text())
    data["symbols"] = {"quick": S["quick"], "symbols": S["symbols"],
                       "models": {m: {k: R[k] for k in ("symbols", "words", "just_answer_mapped")} for m, R in S["models"].items()}}
    log(f"folded {sym.name} into assets/ch03a-data.js")
(BOOK / "assets/ch03a-data.js").write_text("/* Generated by checks/ch03a_numbers.py from data/ch03a-prompting.json and data/ch03a-symbols.json. Do not edit by hand. */\n"
                                           "window.CH03A = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
(BOOK / f"data/ch03a-numbers-{DATE}.txt").write_text("\n".join(OUT) + "\n")
