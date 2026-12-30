#!/usr/bin/env python3
"""Chapter 13: the book's orchestration loop (p. 171) run for real, with the book's three movie tools (pp. 169-170).

    uv run --no-project --with numpy --with torch --with transformers python books/lambert-rlhf/checks/ch13_qwen_tools.py
    ... --quick      # 3 tasks x 2 samples, to test the script
    ... --model Qwen/Qwen2.5-1.5B-Instruct --device cuda    # a larger model, on the box (bfloat16); writes *-qwen2.5-1.5b-instruct.json
    ... --model Qwen/Qwen3-1.7B --device cuda --no-think    # Qwen3 with its thinking switched off

Model: Qwen2.5-0.5B-Instruct from the local Hugging Face cache (no download), on the CPU, seeded. Its chat template
renders tools in <tools></tools> and expects calls as <tool_call>{"name": ..., "arguments": ...}</tool_call>.
The tools run against a small fixed movie table, so every task has one right answer.

Measures, and writes to data/ch13-qwen-tools.json (log: data/ch13-qwen-tools-YYYY-MM-DD.txt):
  1. per tool call: well-formed JSON, a known tool name, arguments valid against the tool's JSON Schema;
  2. per trajectory: task success (the final answer contains every expected fact);
  3. per task: c successes out of n samples -> unbiased pass@k and pass^k for k = 1..n;
  4. the loss mask of each successful trajectory: tokens in the prompt, the model's own tokens, the tool outputs;
  5. what the mask removes: the model's per-token loss on tool-output digits against its own tokens, on 40 transcripts
     of the p. 171 calculator example (figure 42) with random 3-digit products.
"""
import json
import math
import re
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "code"))
from ch13_examples import validate_args, pass_at_k, pass_hat_k, parse_tool_calls  # noqa: E402

QUICK = "--quick" in sys.argv
ARG = lambda name, default: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
MODEL = ARG("--model", "Qwen/Qwen2.5-0.5B-Instruct")
DEVICE = ARG("--device", "cpu")
TAG = "" if MODEL.endswith("0.5B-Instruct") else "-" + MODEL.split("/")[1].lower()     # "-qwen2.5-3b-instruct"
THINK = "--no-think" not in sys.argv              # Qwen3 only: --no-think renders with enable_thinking=False
N_SAMPLES = 2 if QUICK else 8
TEMP = 0.7
MAX_TURNS = 4
MAX_NEW = 160
torch.set_num_threads(4)

# ---- the book's three tools, schemas as printed on pp. 169-170 -------------------------------------------------
TOOLS = [
    {"name": "search_movies", "description": "Search for movies by title and return matching results with IDs.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "The search string for the movie title."}},
                    "required": ["query"]}},
    {"name": "get_movie_details", "description": "Fetch detailed information about a movie including cast, runtime, and synopsis.",
     "parameters": {"type": "object", "properties": {"movie_id": {"type": "string", "description": "The unique identifier for the movie."}},
                    "required": ["movie_id"]}},
    {"name": "get_showtimes", "description": "Get movie showtimes for a given location and date.",
     "parameters": {"type": "object", "properties": {
         "movie_id": {"type": "string", "description": "The unique identifier for the movie."},
         "zip_code": {"type": "string", "description": "ZIP code for theater location."},
         "date": {"type": "string", "description": "Date for showtimes in YYYY-MM-DD format."}},
         "required": ["movie_id", "zip_code"]}},
]
SCHEMA = {t["name"]: t["parameters"] for t in TOOLS}

MOVIES = {
    "m101": ("Star Wars", 121, "Mark Hamill, Harrison Ford, Carrie Fisher"),
    "m102": ("Star Wars: The Empire Strikes Back", 124, "Mark Hamill, Harrison Ford, Carrie Fisher"),
    "m201": ("Dune", 155, "Timothee Chalamet, Rebecca Ferguson, Oscar Isaac"),
    "m202": ("Dune: Part Two", 166, "Timothee Chalamet, Zendaya, Austin Butler"),
    "m301": ("Arrival", 116, "Amy Adams, Jeremy Renner, Forest Whitaker"),
    "m401": ("Inception", 148, "Leonardo DiCaprio, Joseph Gordon-Levitt, Elliot Page"),
    "m501": ("Interstellar", 169, "Matthew McConaughey, Anne Hathaway, Jessica Chastain"),
    "m601": ("Paddington 2", 103, "Ben Whishaw, Hugh Grant, Sally Hawkins"),
}
TIMES = ["13:15", "15:40", "18:05", "19:30", "20:45", "21:50"]


def showtimes(movie_id, zip_code, day):
    h = sum(map(ord, movie_id + str(zip_code) + str(day)))
    i = h % (len(TIMES) - 1)
    return [TIMES[i], TIMES[i + 1]]


def run_tool(name, args):
    if name == "search_movies":
        q = str(args.get("query", "")).lower()
        return [{"movie_id": k, "title": v[0]} for k, v in MOVIES.items() if q and q in v[0].lower()]
    if name == "get_movie_details":
        m = MOVIES.get(str(args.get("movie_id")))
        if not m:
            return {"error": f"unknown movie_id {args.get('movie_id')!r}"}
        return {"title": m[0], "runtime_minutes": m[1], "cast": m[2]}
    if name == "get_showtimes":
        mid = str(args.get("movie_id"))
        if mid not in MOVIES:
            return {"error": f"unknown movie_id {mid!r}"}
        day = args.get("date", "2026-12-01")
        return {"movie_id": mid, "zip_code": str(args.get("zip_code")), "date": day, "times": showtimes(mid, args.get("zip_code"), day)}
    return {"error": f"unknown tool {name!r}"}


# ---- tasks: the facts a correct final answer must contain ----------------------------------------------------
TASKS = [
    ("Search for movies with 'Dune' in the title and tell me their IDs.", ["m201", "m202"], "1 call"),
    ("What movie has the ID m601? Give me its title.", ["Paddington"], "1 call"),
    ("Who is in the cast of movie m301?", ["Amy Adams"], "1 call"),
    ("What are the showtimes for movie m401 in ZIP code 94103 on 2026-12-05?", showtimes("m401", "94103", "2026-12-05"), "1 call"),
    ("How long is Inception, in minutes?", ["148"], "2 calls"),
    ("Who stars in Arrival?", ["Amy Adams"], "2 calls"),
    ("How long is the movie Interstellar?", ["169"], "2 calls"),
    ("I want to see Paddington 2 in ZIP code 10001 on 2026-12-03. What times is it showing?", showtimes("m601", "10001", "2026-12-03"), "2 calls"),
    ("When is Arrival playing near ZIP 60614 on 2026-12-07?", showtimes("m301", "60614", "2026-12-07"), "2 calls"),
    ("Find showtimes for Inception in ZIP code 94103 on 2026-12-05.", showtimes("m401", "94103", "2026-12-05"), "2 calls"),
    ("Which is longer, Dune or Arrival? Give both runtimes.", ["155", "116"], "3+ calls"),   # 4: two searches, two details
    ("Is Dune: Part Two longer than the first Dune? Give both runtimes in minutes.", ["155", "166"], "3+ calls"),   # 3: one search finds both
]
if QUICK:
    TASKS = TASKS[3:6]
SYSTEM = "You are a function-calling AI model. Use the tools to look up facts; do not guess IDs, runtimes or showtimes."


def answer_ok(text, facts):
    t = text.lower()
    return all(f.lower() in t for f in facts)


def main():
    t_start = time.time()
    log = []
    say = lambda *a: (print(*a), log.append(" ".join(str(x) for x in a)))
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.padding_side = "left"
    dtype = torch.float32 if DEVICE == "cpu" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, torch_dtype=dtype).to(DEVICE).eval()
    tools = [{"type": "function", "function": t} for t in TOOLS]
    say(f"model {MODEL}, {DEVICE} {str(dtype).split('.')[1]}, {N_SAMPLES} samples per task at temperature {TEMP}, at most {MAX_TURNS} model turns, "
        f"{MAX_NEW} new tokens per turn; thinking {'on' if THINK else 'off'}; torch {torch.__version__}")

    def generate(convs, sample, seed):
        kw = {} if THINK else {"enable_thinking": False}
        texts = [tok.apply_chat_template(c, tools=tools, tokenize=False, add_generation_prompt=True, **kw) for c in convs]
        enc = tok(texts, return_tensors="pt", padding=True).to(DEVICE)
        torch.manual_seed(seed)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=sample, temperature=TEMP if sample else None,
                                 top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        return [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True) for o in out]

    def rollout(task, n, sample, seed):
        """Run the book's loop for n copies of one task at once. Returns one record per copy."""
        convs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}] for _ in range(n)]
        recs = [{"calls": [], "final": None, "turns": 0} for _ in range(n)]
        live = list(range(n))
        for turn in range(MAX_TURNS):
            if not live:
                break
            outs = generate([convs[i] for i in live], sample, seed * 100 + turn)
            nxt = []
            for i, text in zip(live, outs):
                recs[i]["turns"] += 1
                calls, bad = parse_tool_calls(text)
                if not calls and not bad:                      # no tool call: the loop returns the text
                    recs[i]["final"] = text.strip()
                    convs[i].append({"role": "assistant", "content": text.strip()})
                    continue
                msg = {"role": "assistant", "content": "", "tool_calls": []}
                results = []
                for raw in bad:                                # a block that is not JSON: tell the model
                    recs[i]["calls"].append({"raw": raw[:200], "json": False, "name_ok": False, "args_ok": False})
                    results.append(json.dumps({"error": "tool call is not valid JSON"}))
                for c in calls:
                    name, args = c.get("name"), c.get("arguments", {})
                    name_ok = name in SCHEMA
                    errs = validate_args(args, SCHEMA[name]) if name_ok else ["unknown tool"]
                    recs[i]["calls"].append({"name": name, "args": args, "json": True, "name_ok": name_ok, "args_ok": not errs, "errors": errs})
                    msg["tool_calls"].append({"type": "function", "function": {"name": str(name), "arguments": args if isinstance(args, dict) else {}}})
                    res = run_tool(name, args if isinstance(args, dict) else {}) if not errs else {"error": "; ".join(errs)}
                    results.append(json.dumps(res))
                convs[i].append(msg)
                for r in results:
                    convs[i].append({"role": "tool", "content": r})
                nxt.append(i)
            live = nxt
        for i in range(n):
            recs[i]["conv"] = convs[i]
        return recs

    per_task, all_calls, mask_stats, examples = [], [], [], []
    for ti, (task, facts, kind) in enumerate(TASKS):
        greedy = rollout(task, 1, False, 7 + ti)[0]
        samples = rollout(task, N_SAMPLES, True, 1000 + ti)
        succ = []
        for r in samples:
            ok = r["final"] is not None and answer_ok(r["final"], facts)
            succ.append(ok)
            all_calls.extend(r["calls"])
            if ok:
                mask_stats.append(loss_mask_counts(tok, tools, r["conv"]))
        g_ok = greedy["final"] is not None and answer_ok(greedy["final"], facts)
        c = sum(succ)
        per_task.append({"task": task, "kind": kind, "facts": facts, "c": c, "n": N_SAMPLES, "greedy": g_ok,
                         "mean_calls": float(np.mean([len(r["calls"]) for r in samples]))})
        say(f"task {ti + 1:2d} [{kind:8s}] greedy {'pass' if g_ok else 'fail'} | samples {c}/{N_SAMPLES} | {task}")
        if ti in (4, 10) or (QUICK and ti == 1):
            examples.append({"task": task, "greedy_conv": greedy["conv"][1:], "greedy_ok": g_ok})
        for r in samples[:2]:
            if r["final"] is None or not answer_ok(r["final"], facts):
                say("    a failed sample:", json.dumps([{k: v for k, v in c.items() if k != 'errors'} for c in r["calls"]])[:300], "| final:", repr((r["final"] or "")[:160]))
                break

    n = N_SAMPLES
    ks = list(range(1, n + 1))
    pk = [float(np.mean([pass_at_k(n, t["c"], k) for t in per_task])) for k in ks]
    phk = [float(np.mean([pass_hat_k(n, t["c"], k) for t in per_task])) for k in ks]
    say("\nk        " + " ".join(f"{k:6d}" for k in ks))
    say("pass@k   " + " ".join(f"{v:6.3f}" for v in pk))
    say("pass^k   " + " ".join(f"{v:6.3f}" for v in phk))
    say(f"greedy success {sum(t['greedy'] for t in per_task)}/{len(per_task)}")
    nc = len(all_calls)
    js = sum(c["json"] for c in all_calls); nm = sum(c["name_ok"] for c in all_calls); ar = sum(c["args_ok"] for c in all_calls)
    say(f"\ntool calls in sampled trajectories: {nc}; well-formed JSON {js} ({js / nc:.1%}); known name {nm} ({nm / nc:.1%}); "
        f"schema-valid arguments {ar} ({ar / nc:.1%})")
    err_kinds = {}
    for c in all_calls:
        for e in c.get("errors", []) or (["not JSON"] if not c["json"] else []):
            key = re.sub(r"'[^']*'", "'…'", e)
            err_kinds[key] = err_kinds.get(key, 0) + 1
    say("error kinds:", json.dumps(err_kinds))
    ms = np.array([[m["prompt"], m["model"], m["tool"]] for m in mask_stats]) if mask_stats else np.zeros((1, 3))
    tot = ms.sum(1, keepdims=True)
    frac = (ms / tot).mean(0)
    say(f"\nloss mask over {len(mask_stats)} successful trajectories (mean share of tokens): prompt {frac[0]:.1%}, "
        f"model-written (in the loss) {frac[1]:.1%}, tool output (masked) {frac[2]:.1%}; mean tokens {ms.mean(0).round(1).tolist()}")

    nll = masked_nll_experiment(tok, model, say) if not TAG else None
    out = {"model": MODEL, "samples": n, "temperature": TEMP, "tasks": per_task, "k": ks, "pass_at_k": pk, "pass_hat_k": phk,
           "calls": {"total": nc, "json": js, "name_ok": nm, "args_ok": ar, "errors": err_kinds},
           "mask": {"trajectories": len(mask_stats), "share": frac.tolist(), "mean_tokens": ms.mean(0).tolist()},
           "nll": nll, "examples": examples, "seconds": round(time.time() - t_start, 1)}
    say(f"\nwall time {out['seconds']} s")
    if not QUICK:
        (HERE / "data" / f"ch13-qwen-tools{TAG}.json").write_text(json.dumps(out, indent=1))
        (HERE / "data" / f"ch13-qwen-tools{TAG}-{date.today().isoformat()}.txt").write_text("\n".join(log) + "\n")


def loss_mask_counts(tok, tools, conv):
    """Token counts of one finished conversation by role: what SFT on it would put in the loss."""
    ids, labels = build_ids(tok, tools, conv)
    prompt_len = len(tok.apply_chat_template(conv[:2], tools=tools, tokenize=True, add_generation_prompt=True))
    model_tok = sum(1 for l in labels if l != -100)
    return {"prompt": prompt_len, "model": model_tok, "tool": len(ids) - prompt_len - model_tok}


def build_ids(tok, tools, conv):
    """Render the conversation one message at a time; label only assistant messages (the book's masking, p. 173)."""
    ids, labels = [], []
    for j in range(1, len(conv) + 1):
        full = tok.apply_chat_template(conv[:j], tools=tools, tokenize=True)
        new = full[len(ids):]
        is_model = conv[j - 1]["role"] == "assistant"
        ids.extend(new)
        labels.extend(new if is_model else [-100] * len(new))
    return ids, labels


def masked_nll_experiment(tok, model, say):
    """Figure 42's calculator transcript with 40 random 3-digit products. Mean per-token loss of the model on
    (a) its own tool-call tokens, (b) the tool-output digits, (c) the digits of its final answer, which copy (b)."""
    rng = np.random.default_rng(42)
    calc = [{"type": "function", "function": {"name": "calculator", "description": "Evaluate an arithmetic expression.",
                                              "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}}]
    parts = {"call": [], "tool": [], "answer": []}
    for _ in range(10 if QUICK else 40):
        a, b = int(rng.integers(100, 1000)), int(rng.integers(100, 1000))
        p = str(a * b)
        conv = [{"role": "user", "content": f"What's {a} * {b}?"},
                {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "calculator", "arguments": {"expression": f"{a}*{b}"}}}]},
                {"role": "tool", "content": p},
                {"role": "assistant", "content": f"{a} * {b} = {p}."}]
        ids = tok.apply_chat_template(conv, tools=calc, tokenize=True)
        with torch.no_grad():
            logits = model(torch.tensor([ids])).logits[0]
        logp = torch.log_softmax(logits[:-1].float(), -1)
        nll = -logp.gather(1, torch.tensor(ids[1:])[:, None])[:, 0]             # nll[i] is the loss on token i+1
        lens = [len(tok.apply_chat_template(conv[:j], tools=calc, tokenize=True)) for j in range(1, 5)]
        text = tok.decode(ids)
        # (a) the assistant's tool-call message: tokens lens[0]..lens[1]
        parts["call"].extend(nll[lens[0] - 1:lens[1] - 1].tolist())
        # (b) the digits of the tool output, and (c) the digits of the product in the final answer
        offs = tok(text, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
        tool_at = text.index("<tool_response>\n" + p) + len("<tool_response>\n")
        ans_at = text.rindex(f"= {p}.") + 2
        for name, start in (("tool", tool_at), ("answer", ans_at)):
            idx = [i for i, (s, e) in enumerate(offs) if s >= start and e <= start + len(p) and e > s]
            parts[name].extend(nll[[i - 1 for i in idx]].tolist())
    res = {k: {"mean": float(np.mean(v)), "se": float(np.std(v, ddof=1) / math.sqrt(len(v))), "tokens": len(v)} for k, v in parts.items()}
    say("\nper-token loss (nats) on 40 calculator transcripts, figure 42 style:")
    for k, v in res.items():
        say(f"  {k:7s} mean {v['mean']:.3f} ± {v['se']:.3f} over {v['tokens']} tokens")
    return res


if __name__ == "__main__":
    main()
