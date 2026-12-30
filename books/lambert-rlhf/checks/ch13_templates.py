#!/usr/bin/env python3
"""Chapter 13.5: tool calls through real chat templates (tokenizers only, no model weights).

    uv run --no-project --with 'transformers>=4.57' --with jinja2 python books/lambert-rlhf/checks/ch13_templates.py

Downloads only tokenizer files from the Hugging Face Hub (Qwen2.5-0.5B-Instruct is read from the local cache).
  1. Qwen2.5-0.5B-Instruct: the movie conversation of the orchestration-loop scene, rendered; token counts by role,
     and the figure 42 calculator exchange, with the tokens a loss mask keeps.
  2. "Reasoning token continuity" (p. 174): one conversation with a reasoning trace before a tool call and another
     before the answer, then a follow-up question. Rendered by Qwen3-0.6B's and gpt-oss-20b's templates at two
     moments: mid-turn (tool result just arrived) and after the next user message. Which traces survive?
Writes data/ch13-templates.json and data/ch13-templates-YYYY-MM-DD.txt.
"""
import json
import sys
from datetime import date
from pathlib import Path

import transformers
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "code"))
sys.path.insert(0, str(HERE / "checks"))
from ch13_examples import build_sft_example  # noqa: E402

LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
                                             "parameters": {"type": "object", "properties": props, "required": req}}}


MOVIE_TOOLS = [
    fn("search_movies", "Search for movies by title and return matching results with IDs.", {"query": {"type": "string"}}, ["query"]),
    fn("get_showtimes", "Get movie showtimes for a given location and date.",
       {"movie_id": {"type": "string"}, "zip_code": {"type": "string"}, "date": {"type": "string"}}, ["movie_id", "zip_code"]),
]
CALC = [fn("calculator", "Evaluate an arithmetic expression.", {"expression": {"type": "string"}}, ["expression"])]
WEATHER = [fn("get_weather", "Current weather in a city.", {"city": {"type": "string"}}, ["city"])]


def call(name, args):
    return {"type": "function", "function": {"name": name, "arguments": args}}


def ids_of(tok, ms, tools, gen=False):
    """Token ids of a rendered conversation (render to text, then tokenize: the same in transformers 4 and 5)."""
    text = tok.apply_chat_template(ms, tools=tools, tokenize=False, add_generation_prompt=gen)
    return tok(text, add_special_tokens=False)["input_ids"]


def spans(tok, conv, tools):
    """Each message's rendered text, by rendering prefixes (the same trick as build_sft_example)."""
    out, prev = [], ""
    for j in range(1, len(conv) + 1):
        full = tok.apply_chat_template(conv[:j], tools=tools, tokenize=False)
        out.append({"role": conv[j - 1]["role"], "text": full[len(prev):]})
        prev = full
    return out


def main():
    say(f"transformers {transformers.__version__}")
    out = {}
    # ---- 1. Qwen2.5 -----------------------------------------------------------------------------------------
    q25 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    conv = [
        {"role": "system", "content": "You are a function-calling AI model."},
        {"role": "user", "content": "When is Star Wars playing near 94103 on 2026-12-05?"},
        {"role": "assistant", "content": "", "tool_calls": [call("search_movies", {"query": "Star Wars"})]},
        {"role": "tool", "content": json.dumps([{"movie_id": "m101", "title": "Star Wars"}, {"movie_id": "m102", "title": "Star Wars: The Empire Strikes Back"}])},
        {"role": "assistant", "content": "", "tool_calls": [call("get_showtimes", {"movie_id": "m101", "zip_code": "94103", "date": "2026-12-05"})]},
        {"role": "tool", "content": json.dumps({"movie_id": "m101", "zip_code": "94103", "date": "2026-12-05", "times": ["20:45", "21:50"]})},   # get_showtimes of checks/ch13_qwen_tools.py
        {"role": "assistant", "content": "Star Wars plays near 94103 on 2026-12-05 at 20:45 and 21:50."},
    ]
    render = lambda ms: ids_of(q25, ms, MOVIE_TOOLS)
    ids, labels = build_sft_example(render, conv)
    sp = spans(q25, conv, MOVIE_TOOLS)
    by_role = {}
    for s in sp:
        by_role[s["role"]] = by_role.get(s["role"], 0) + len(q25(s["text"], add_special_tokens=False)["input_ids"])
    in_loss = sum(l != -100 for l in labels)
    say(f"\nQwen2.5 movie conversation: {len(ids)} tokens; by role {by_role}; in the loss (assistant turns) {in_loss} = {in_loss / len(ids):.1%}")
    out["movie"] = {"tokens": len(ids), "by_role": by_role, "in_loss": in_loss, "spans": sp}

    calc = [{"role": "user", "content": "What's 123 * 456?"},
            {"role": "assistant", "content": "", "tool_calls": [call("calculator", {"expression": "123*456"})]},
            {"role": "tool", "content": "56088"},
            {"role": "assistant", "content": "123 * 456 = 56,088."}]
    ids, labels = build_sft_example(lambda ms: ids_of(q25, ms, CALC), calc)
    prompt_len = len(ids_of(q25, calc[:1], CALC))
    pieces = [(q25.decode([t]), l != -100) for t, l in zip(ids[prompt_len:], labels[prompt_len:])]
    tool_tokens = [p for p, keep in pieces if not keep]
    say(f"Qwen2.5 figure 42 exchange: {len(ids)} tokens, {prompt_len} of them system prompt + tool list + question; "
        f"after the question {len(pieces)} tokens, {sum(k for _, k in pieces)} in the loss, {len(tool_tokens)} masked: {''.join(tool_tokens)!r}")
    say("  after the question: " + " ".join(("" if k else "[") + repr(p)[1:-1] + ("" if k else "]") for p, k in pieces))
    out["calc"] = {"tokens": len(ids), "prompt": prompt_len, "pieces": pieces}

    # ---- 2. reasoning continuity --------------------------------------------------------------------------
    T1, T2 = "The user wants Lisbon's weather. I should call get_weather.", "The tool says 17 C and sunny. Answer briefly."
    def conv_for(key):
        return [
            {"role": "user", "content": "What's the weather in Lisbon?"},
            {"role": "assistant", "content": "", key: T1, "tool_calls": [call("get_weather", {"city": "Lisbon"})]},
            {"role": "tool", "content": "{\"city\": \"Lisbon\", \"celsius\": 17, \"sky\": \"sunny\"}"},
            {"role": "assistant", "content": "It is 17 C and sunny in Lisbon.", key: T2},
            {"role": "user", "content": "And in Oslo?"},
        ]
    out["reasoning"] = {}
    for model, key in (("Qwen/Qwen3-0.6B", "reasoning_content"), ("openai/gpt-oss-20b", "thinking")):
        tok = AutoTokenizer.from_pretrained(model)
        c = conv_for(key)
        mid = tok.apply_chat_template(c[:3], tools=WEATHER, tokenize=False, add_generation_prompt=True)
        nxt = tok.apply_chat_template(c, tools=WEATHER, tokenize=False, add_generation_prompt=True)
        n_mid, n_nxt = len(tok(mid, add_special_tokens=False)["input_ids"]), len(tok(nxt, add_special_tokens=False)["input_ids"])
        row = {"mid": mid, "next": nxt, "mid_tokens": n_mid, "next_tokens": n_nxt,
               "t1_mid": T1 in mid, "t1_next": T1 in nxt, "t2_next": T2 in nxt,
               "t1_tokens": len(tok(T1, add_special_tokens=False)["input_ids"]), "t2_tokens": len(tok(T2, add_special_tokens=False)["input_ids"])}
        out["reasoning"][model] = row
        say(f"\n{model}: mid-turn render keeps trace 1: {row['t1_mid']} ({n_mid} tokens). After the next user message: "
            f"trace 1 kept {row['t1_next']}, trace 2 kept {row['t2_next']} ({n_nxt} tokens)")
        say("  mid-turn tail: " + repr(mid[-420:]))
        say("  next-turn tail: " + repr(nxt[-520:]))
    (HERE / "data" / "ch13-templates.json").write_text(json.dumps(out, indent=1))
    (HERE / "data" / f"ch13-templates-{date.today().isoformat()}.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
