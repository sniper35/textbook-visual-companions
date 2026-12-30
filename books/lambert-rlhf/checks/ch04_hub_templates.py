#!/usr/bin/env python3
"""Chapter 4: the chat templates of real tokenizers, rendered with `transformers` (p. 36 and "Since the book").

    cd rlhf-book/code && .venv/bin/python /path/to/ch04_hub_templates.py --out ch04-hub-templates.json

Downloads only tokenizer files from the Hugging Face Hub. For each model it renders the book's pirate
conversation (pp. 35-36) and compares Zephyr's and Tulu's output with what the book prints on p. 36. For
two 2025 templates it also renders a conversation with a tool definition, a tool call, a tool result and a
reasoning trace, to show what a current template carries that ChatML did not.
"""
import argparse
import json

import transformers
from transformers import AutoTokenizer

SYSTEM = "You are a friendly chatbot who always responds in the style of a pirate"
Q1 = "How many helicopters can a human eat in one sitting?"
PIRATE = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": Q1}]
TULU = [{"role": "user", "content": "How are you doing?"},
        {"role": "assistant", "content": "I'm just a computer program, so I don't have feelings, but I'm functioning as expected. How can I assist you today?"}]
BOOK_ZEPHYR = f"<|system|>\n{SYSTEM}</s>\n<|user|>\n{Q1}</s>\n<|assistant|>\n"
BOOK_TULU = ("<|user|>\nHow are you doing?\n<|assistant|>\nI'm just a computer program, so I don't have feelings, but I'm "
             "functioning as expected. How can I assist you today?<|endoftext|>")

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current temperature in a city, in Celsius.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
AGENT = [
    {"role": "user", "content": "Is it warmer in Lisbon or Oslo right now?"},
    {"role": "assistant", "reasoning_content": "I need both temperatures. Call the tool twice.", "content": "",
     "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Lisbon"}}},
                    {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}]},
    {"role": "tool", "content": "{\"city\": \"Lisbon\", \"celsius\": 17}"},
    {"role": "tool", "content": "{\"city\": \"Oslo\", \"celsius\": -3}"},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"transformers": transformers.__version__, "models": {}}
    for name in ("HuggingFaceH4/zephyr-7b-beta", "allenai/OLMo-2-0425-1B-SFT", "Qwen/Qwen3-0.6B", "openai/gpt-oss-20b"):
        tok = AutoTokenizer.from_pretrained(name)
        r = {"chars": len(tok.chat_template or ""), "special": [t for t in tok.all_special_tokens][:12]}
        r["pirate"] = tok.apply_chat_template(PIRATE, tokenize=False, add_generation_prompt=True)
        r["pirate_tokens"] = len(tok.apply_chat_template(PIRATE, tokenize=True, add_generation_prompt=True, return_dict=False))
        if "zephyr" in name:
            r["matches_book"] = r["pirate"] == BOOK_ZEPHYR
        if "OLMo" in name:
            r["tulu"] = tok.apply_chat_template(TULU, tokenize=False)
            r["matches_book"] = r["tulu"] == BOOK_TULU
            r["matches_book_without_bos"] = r["tulu"].removeprefix(tok.bos_token or "") == BOOK_TULU
            r["bos"] = tok.bos_token
        if "Qwen3" in name or "gpt-oss" in name:
            try:
                r["agent"] = tok.apply_chat_template(AGENT, tools=[WEATHER], tokenize=False, add_generation_prompt=True)
            except Exception as e:                       # record what the template refuses
                r["agent_error"] = repr(e)
            if "Qwen3" in name:
                r["no_think"] = tok.apply_chat_template(PIRATE, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        out["models"][name] = r
        print(f"== {name}: template {r['chars']} chars; pirate prompt {r['pirate_tokens']} tokens; matches book: {r.get('matches_book')}")
        print(r["pirate"])
        if "tulu" in r:
            print(repr(r["tulu"]))
        if "agent" in r:
            print(r["agent"])
        if "no_think" in r:
            print(repr(r["no_think"][-80:]))
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
