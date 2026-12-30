#!/usr/bin/env python3
"""Section 3.3.3: how much of the book's long task description a small LM finds predictable.

    uv run --no-project --with numpy --with torch --with transformers python books/xiao-zhu-foundations-llm/checks/ch03c_selfinfo.py

GPT-2 small (124M, openai-community/gpt2, from the local Hugging Face cache, offline) scores every token of the
book's example prompt (p. 152) by its self-information, -log2 Pr(x_i | x_<i). The book's two shortened versions
(the hand deletion and the paraphrase) are tokenised the same way for comparison. For each keep ratio, the
tokens left by keep_most_informative() of code/ch03c_examples.py are recorded, and we measure which of the
book's deleted words the scorer also drops.

Writes data/ch03c-selfinfo-2026-11-29.txt and data/ch03c-selfinfo.json, then rebuilds assets/ch03c-data.js.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import GPT2LMHeadModel, GPT2TokenizerFast  # noqa: E402

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / "code"))
from ch03c_examples import keep_most_informative, self_information  # noqa: E402

DATE = "2026-11-29"
torch.set_num_threads(2)

# Read from the page image of book p. 152 (PDF 159).
FULL = ("The task involves developing a language model capable of understanding and responding to user inquiries "
        "across various domains, with a particular emphasis on healthcare and finance. Considering the broad range of "
        "potential queries, from the specifics of medical diagnoses to the nuances of financial regulations, the model "
        "must ensure a comprehensive understanding and accurate responses.")
DELETED = ["across various domains, with a particular emphasis",
           "Considering the broad range of potential queries, from the specifics of medical diagnoses to the nuances of financial regulations,"]
HAND = ("The task involves developing a language model capable of understanding and responding to user inquiries "
        "on healthcare and finance. The model must ensure a comprehensive understanding and accurate responses.")
PARA = ("The task involves developing a language model focused on healthcare and finance, capable of understanding "
        "and accurately responding to a wide range of user inquiries.")
QUESTION = "What are the best practices for using artificial intelligence in diagnosing cardiovascular diseases?"


def main():
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
    lm = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()
    log(f"# ch03c selfinfo · {DATE} · GPT-2 small (124M) · torch {torch.__version__} · transformers {transformers.__version__}")
    tokens, bits = self_information(FULL, lm, tok)
    n = len(tokens)
    counts = {"full": n, "hand": len(tok(HAND).input_ids), "paraphrase": len(tok(PARA).input_ids), "question": len(tok(QUESTION).input_ids)}
    log(f"GPT-2 tokens: full description {counts['full']}, the book's deletion {counts['hand']}, the book's paraphrase {counts['paraphrase']}, the question {counts['question']}")
    finite = [b for b in bits if b != float("inf")]
    log(f"self-information per token: mean {sum(finite) / len(finite):.2f} bits, min {min(finite):.2f}, max {max(finite):.2f}")
    log("tokens with their bits:")
    log("  " + " ".join(f"{t.strip() or repr(t)}:{'inf' if b == float('inf') else f'{b:.1f}'}" for t, b in zip(tokens, bits)))

    # Which tokens fall inside the book's deleted spans?
    pos, inside = 0, []
    spans = [(FULL.index(d), FULL.index(d) + len(d)) for d in DELETED]
    for t in tokens:
        a, b = pos, pos + len(t)
        inside.append(any(s <= a + (len(t) - len(t.lstrip())) < e for s, e in spans))
        pos = b
    assert pos == len(FULL), "tokens do not reassemble the text"
    ratios = {}
    for keep in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
        k = max(1, round(keep * n))
        kept = sorted(sorted(range(n), key=lambda i: -bits[i])[:k])
        dropped = [i for i in range(n) if i not in kept]
        agree = sum(inside[i] for i in dropped)
        text = keep_most_informative(tokens, bits, keep)
        ratios[str(keep)] = {"k": k, "text": text, "dropped_in_book_spans": agree, "dropped": len(dropped)}
        log(f"keep {keep:.1f} ({k} of {n}): {len(dropped)} dropped, {agree} of them inside the book's deleted spans ({sum(inside)} tokens there)")
        log(f"    {text!r}")
    out = {"model": "GPT-2 small (124M)", "tokens": tokens, "bits": [None if b == float("inf") else b for b in bits],
           "in_book_deletion": inside, "counts": counts, "ratios": ratios}
    (BOOK / "data" / "ch03c-selfinfo.json").write_text(json.dumps(out, indent=1))
    (BOOK / "data" / f"ch03c-selfinfo-{DATE}.txt").write_text("\n".join(lines) + "\n")
    subprocess.run([sys.executable, str(BOOK / "checks" / "ch03c_softprompt.py"), "data"], check=True)


if __name__ == "__main__":
    main()
