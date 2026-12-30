#!/usr/bin/env python3
"""Chapter 16 (Evaluation): the code shown on the companion page, runnable.

    python3 books/lambert-rlhf/code/ch16_examples.py            # numpy examples + self-test
    uv run --no-project --managed-python --with numpy --with torch --with 'transformers>=4.51' \
        python books/lambert-rlhf/code/ch16_examples.py --json
        # also log-likelihood scoring: on a toy model checked by hand, then on Qwen3-0.6B-Base (local cache, CPU);
        # --json saves the numbers the page's scenes use to data/ch16-examples.json
    uv run --no-project --managed-python --with numpy --with inspect-ai python books/lambert-rlhf/code/ch16_examples.py --inspect
        # the book's MMLU question as an Inspect AI task, answered by Inspect's built-in mock model (no API key)

The page's listings are the regions marked `# [region: name]`, copied in by tools/listings.py, so what the page
shows is what this file runs. checks/ch16_box_mmlu.py imports fewshot_prompt, continuation_logprobs and the
extractors to score Qwen3-0.6B on MMLU; checks/ch16_rollouts.py imports the statistics and the decontamination
code. The self-test output is saved as data/ch16-examples-YYYY-MM-DD.txt.
"""
import math
import re
import sys
from dataclasses import dataclass

import numpy as np

try:
    import torch
except ImportError:                       # the numpy part of the self-test still runs
    torch = None


# [region: fewshot]
LETTERS = "ABCDEFGHIJ"


def format_question(question, choices):
    return "\n".join([f"Q: {question}", "Choices:"] + [f"({LETTERS[i]}) {c}" for i, c in enumerate(choices)])


def fewshot_prompt(shots, question, choices, answer="letter"):
    """The book's few-shot MMLU format (pp. 194-195).

    shots: [(question, choices, index of the right choice)]; [] gives the zero-shot prompt.
    answer="letter" ends each example with 'Correct Answer: (A)'; "text" with the answer's words.
    """
    parts = ["Below are examples of MMLU-style questions and answers:", ""] if shots else []
    for k, (q, ch, a) in enumerate(shots, 1):
        shown = f"({LETTERS[a]})" if answer == "letter" else ch[a]
        parts += [f"### Example {k}", format_question(q, ch), "", f"Correct Answer: {shown}", ""]
    if shots:
        parts += ["### Now answer the new question in the same style:", ""]
    return "\n".join(parts + [format_question(question, choices), "", "Correct Answer:"])
# [end]


# [region: loglik]
def continuation_logprobs(model, tok, context, continuations):
    """log P(continuation | context), summed over the continuation's tokens, for each candidate: (n,).

    Context and continuation are tokenized separately and joined, so every candidate is scored on
    exactly the same context tokens (the boundary rule lm-eval-harness uses).
    """
    ctx = tok(context, add_special_tokens=False).input_ids                  # Lc token ids
    conts = [tok(c, add_special_tokens=False).input_ids for c in continuations]
    L = len(ctx) + max(map(len, conts))
    pad = tok.pad_token_id or 0
    ids = torch.tensor([ctx + c + [pad] * (L - len(ctx) - len(c)) for c in conts])   # (n, L), padded on the right
    keep = L - len(ctx) + 1                                                  # positions Lc-1 .. L-1 predict the continuation
    with torch.no_grad():
        logits = model(ids.to(model.device), logits_to_keep=keep).logits    # (n, keep, V): skip the context's logits
    logp = torch.log_softmax(logits.float(), dim=-1).cpu()                  # (n, keep, V)
    return torch.stack([logp[i, torch.arange(len(c)), torch.tensor(c)].sum()  # row j predicts continuation token j
                        for i, c in enumerate(conts)])                       # (n,)


def pick(logprobs, continuations, normalize=False):
    """The chosen answer. normalize=True divides by the continuation's length in bytes (lm-eval's acc_norm)."""
    if normalize:
        logprobs = logprobs / torch.tensor([len(c.encode()) for c in continuations])
    return int(logprobs.argmax())
# [end]


# [region: extract]
PHRASE = re.compile(r"Therefore, the answer is \(([A-J])\)")    # what the p. 197 prompt tells the model to write
PREFIX = re.compile(r"\s*\(([A-J])\)")                          # the few-shot format: the reply starts with (X)
ANY = re.compile(r"\(([A-J])\)")                                # any letter in parentheses


def extract_choice(text, rule):
    """The letter a generated reply commits to, or None. None is scored as wrong, like a wrong letter."""
    if rule == "phrase":
        m = PHRASE.search(text)
        return m.group(1) if m else None
    if rule == "prefix":
        m = PREFIX.match(text)
        return m.group(1) if m else None
    hits = ANY.findall(text)                                    # rule == "any": the last one, because
    return hits[-1] if hits else None                           # the reasoning may mention other letters


def last_boxed(text):
    """Contents of the last \\boxed{...}, with nested braces (\\boxed{\\frac{1}{2}})."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    depth, j = 1, i + len("\\boxed{")
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j:k]
    return None                                                 # unclosed: the reply was cut off


def extract_math(text, style):
    """The two answer conventions of p. 199: NuminaMath's \\boxed{XYZ} and MetaMath's 'The answer is: XYZ'."""
    if style == "boxed":
        return last_boxed(text)
    hits = re.findall(r"The answer is:?\s*([^\n]+)", text)
    return hits[-1].strip().rstrip(".") if hits else None
# [end]


# [region: stats]
def score_se(correct):
    """A benchmark score and its standard error over questions: one 0/1 result per question."""
    c = np.asarray(correct, float)
    return c.mean(), c.std(ddof=1) / math.sqrt(len(c))


def rerun_sd(pass_rates):
    """How much the score moves between reruns with a new sampling seed, same N questions.

    Question i is a coin that comes up right with probability p_i; the score is the mean of N coins,
    so its variance is sum p_i (1 - p_i) / N^2. Questions the model always or never solves add nothing.
    """
    p = np.asarray(pass_rates, float)
    return math.sqrt((p * (1 - p)).sum()) / len(p)


def paired_diff(correct_a, correct_b):
    """Model A minus model B on the same questions, with the standard error of the difference.

    Pairing cancels what both runs share (which questions are easy), so this is far tighter
    than combining the two separate standard errors.
    """
    d = np.asarray(correct_a, float) - np.asarray(correct_b, float)
    return d.mean(), d.std(ddof=1) / math.sqrt(len(d))
# [end]


# [region: decontam]
def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())              # lower-case words; punctuation dropped


def ngrams(text, n=8):
    w = words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def build_index(train_texts, n=8):
    """Every n-gram of the training prompts, mapped to one prompt that contains it."""
    index = {}
    for j, text in enumerate(train_texts):
        for g in ngrams(text, n):
            index.setdefault(g, j)
    return index


def contaminated(test_texts, index, n=8):
    """Test items that share at least one n-gram with the training data: [(test i, train j, the n-gram)]."""
    hits = []
    for i, text in enumerate(test_texts):
        shared = sorted(g for g in ngrams(text, n) if g in index)
        if shared:
            hits.append((i, index[shared[0]], " ".join(shared[0])))
    return hits
# [end]


# [region: harness]
@dataclass
class Sample:
    question: str
    choices: list
    target: str                                                 # "A", "B", ...


def run_eval(samples, generate, template, rule, seeds=(0, 1, 2)):
    """One evaluation is a dataset, a prompt template, a model call and a scorer. Each is a choice
    that moves the number, so a report should name all four, and the spread over seeds."""
    scores = []
    for seed in seeds:
        right = [extract_choice(generate(template(s), seed), rule) == s.target for s in samples]
        scores.append(float(np.mean(right)))
    return float(np.mean(scores)), float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
# [end]


def inspect_example():
    """Inspect AI (UK AI Security Institute), the first tool on the book's list (p. 202)."""
    # [region: inspect]
    from inspect_ai import Task, eval as inspect_eval            # Inspect's runner, not Python's eval
    from inspect_ai.dataset import Sample
    from inspect_ai.model import ModelOutput, get_model
    from inspect_ai.scorer import choice
    from inspect_ai.solver import multiple_choice

    question = Sample(
        input="Which theorem states that if a function f is continuous on a closed interval [a,b], "
              "then f must attain both a maximum and a minimum on that interval?",
        choices=["The Mean Value Theorem", "The Intermediate Value Theorem",
                 "The Extreme Value Theorem", "Rolle's Theorem"],
        target="C")
    task = Task(dataset=[question], solver=multiple_choice(), scorer=choice())   # dataset, prompt, scorer

    # A stand-in model that always replies "ANSWER: C"; swap in e.g. "openai/gpt-4.1" or "vllm/Qwen/Qwen3-0.6B".
    mock = get_model("mockllm/model", custom_outputs=[
        ModelOutput.from_content(model="mockllm/model", content="ANSWER: C")])
    log = inspect_eval(task, model=mock, display="none", log_dir=".inspect-logs")[0]
    # [end]
    acc = log.results.scores[0].metrics["accuracy"].value
    return acc, log.samples[0].messages[0].content if log.samples else None


# ----------------------------------------------------------------------------- self-test
SELFTEST = {}                                                   # numbers the page's scenes use: data/ch16-examples.json
BOOK_SHOTS = [("A right triangle has legs of lengths 3 and 4. What is the length of its hypotenuse?", ["5", "6", "7", "8"], 0),
              ("Which of the following is the chemical symbol for Sodium?", ["Na", "S", "N", "Ca"], 0)]
BOOK_Q = ("Which theorem states that if a function f is continuous on a closed interval [a,b], "
          "then f must attain both a maximum and a minimum on that interval?")
BOOK_CHOICES = ["The Mean Value Theorem", "The Intermediate Value Theorem", "The Extreme Value Theorem", "Rolle's Theorem"]


def torch_selftest(say):
    """continuation_logprobs on a bigram toy whose answer can be worked out by hand, then on a real model."""
    from types import SimpleNamespace

    class CharTok:                                              # one token per character
        pad_token_id = 0

        def __call__(self, text, add_special_tokens=False):
            return SimpleNamespace(input_ids=[1 + (ord(ch) % 40) for ch in text])

    class Bigram(torch.nn.Module):                             # next-token logits depend on the current token only
        def __init__(self, V=41):
            super().__init__()
            self.W = torch.nn.Parameter(torch.randn(V, V, generator=torch.Generator().manual_seed(0)))
            self.device = torch.device("cpu")

        def forward(self, ids, logits_to_keep=0):
            logits = self.W[ids]                                # (n, L, V)
            return SimpleNamespace(logits=logits[:, -logits_to_keep:] if logits_to_keep else logits)

    tok, model = CharTok(), Bigram()
    ctx, conts = "Correct Answer:", [" (A)", " (B)", " (C)", " (D)", " (C) Extreme"]
    got = continuation_logprobs(model, tok, ctx, conts)
    W = model.W.detach()
    for c, g in zip(conts, got):                               # by hand: sum over tokens of log softmax(W[prev])[next]
        seq = tok(ctx + c).input_ids
        hand = sum(torch.log_softmax(W[seq[t - 1]], 0)[seq[t]].item() for t in range(len(tok(ctx).input_ids), len(seq)))
        assert abs(hand - g.item()) < 1e-5, (c, hand, g.item())
    say(f"toy bigram: continuation_logprobs matches the chain rule by hand for {len(conts)} candidates "
        f"(max error < 1e-5); padding to {len(ctx) + max(map(len, conts))} tokens does not change any score")

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        name = "Qwen/Qwen3-0.6B-Base"
        tk = AutoTokenizer.from_pretrained(name, local_files_only=True)
        lm = AutoModelForCausalLM.from_pretrained(name, local_files_only=True, torch_dtype=torch.float32).eval()
    except Exception as e:                                      # no transformers, or the model is not cached
        say(f"(skipped the Qwen3-0.6B-Base part: {type(e).__name__})")
        return
    torch.manual_seed(0)
    out = SELFTEST.setdefault("qwen_base", {})
    prompt = fewshot_prompt(BOOK_SHOTS, BOOK_Q, BOOK_CHOICES)
    ctx = tk(prompt, add_special_tokens=False).input_ids
    out["ctx_tokens"], out["ctx_tail"] = len(ctx), [tk.decode([t]) for t in ctx[-6:]]
    out["per_token"] = []
    for L in "ABCD":                                            # the same sum, one token at a time, for the scene
        ids = tk(f" ({L})", add_special_tokens=False).input_ids
        with torch.no_grad():
            lp = torch.log_softmax(lm(torch.tensor([ctx + ids])).logits[0].float(), -1)
        toks = [(tk.decode([t]), lp[len(ctx) - 1 + j, t].item()) for j, t in enumerate(ids)]
        out["per_token"].append(toks)
        say(f"  per token, ({L}): " + "  ".join(f"{t!r} {v:.3f}" for t, v in toks) + f"  sum {sum(v for _, v in toks):.3f}")
    for shots, label in ((BOOK_SHOTS, "book's 2-shot prompt"), ([], "zero-shot")):
        prompt = fewshot_prompt(shots, BOOK_Q, BOOK_CHOICES)
        letters = [f" ({L})" for L in "ABCD"]
        lp = continuation_logprobs(lm, tk, prompt, letters)
        p = torch.softmax(lp, 0)
        out["letters_" + ("book" if shots else "zero")] = {"logp": lp.tolist(), "p": p.tolist()}
        say(f"Qwen3-0.6B-Base, {label}, letters: " + "  ".join(f"{L.strip()} {q:.3f}" for L, q in zip(letters, p))
            + f"  -> {letters[pick(lp, letters)].strip()}")
    texts = [" " + c for c in BOOK_CHOICES]
    prompt = fewshot_prompt([(q, c, a) for q, c, a in BOOK_SHOTS], BOOK_Q, BOOK_CHOICES, answer="text")
    lp = continuation_logprobs(lm, tk, prompt, texts)
    ntok = [len(tk(t, add_special_tokens=False).input_ids) for t in texts]
    say("Qwen3-0.6B-Base, 2-shot, answer texts: " + "  ".join(
        f"{t.strip()!r} sum {v:.2f} ({n} tokens) per byte {v / len(t.encode()):.3f}" for t, v, n in zip(texts, lp.tolist(), ntok)))
    out["texts"] = {"text": [t.strip() for t in texts], "logp": lp.tolist(), "tokens": ntok, "bytes": [len(t.encode()) for t in texts]}
    say(f"  acc picks {texts[pick(lp, texts)].strip()!r}; acc_norm picks {texts[pick(lp, texts, normalize=True)].strip()!r}")


def main():
    lines = []

    def say(*a):
        print(*a)
        lines.append(" ".join(map(str, a)))

    # 1. The book's prompt, rebuilt.
    prompt = fewshot_prompt(BOOK_SHOTS, BOOK_Q, BOOK_CHOICES)
    assert prompt.startswith("Below are examples") and prompt.endswith("Correct Answer:")
    assert prompt.count("### Example") == 2 and "(C) The Extreme Value Theorem" in prompt
    say(f"fewshot_prompt: the book's p. 195 prompt, {len(prompt.splitlines())} lines, {len(prompt)} characters")

    # 2. Extractors: the same reply, three rules.
    replies = [("Therefore, the answer is (C)", ("C", "C", None)),           # expected: phrase, any, prefix
               (" (C)\n\n### Example 3", (None, "C", "C")),
               ("The Extreme Value Theorem guarantees this. (C)", (None, "C", None)),
               ("It is not (A) or (B); the answer is (C).", (None, "C", None)),
               ("C", (None, None, None))]
    for text, want in replies:
        got = (extract_choice(text, "phrase"), extract_choice(text, "any"), extract_choice(text, "prefix"))
        say(f"extract_choice {text!r:52} phrase {got[0]!s:5} any {got[1]!s:5} prefix {got[2]!s:5}")
        assert got == want, (text, got)
    for text, boxed, ans in [("so x = \\boxed{\\frac{1}{2}}.", "\\frac{1}{2}", None),
                             ("Adding them gives 18.\nThe answer is: 18", None, "18"),
                             ("The answer is: 18, so \\boxed{18}", "18", "18, so \\boxed{18}")]:
        b, a = extract_math(text, "boxed"), extract_math(text, "answer_is")
        say(f"extract_math {text!r:44} boxed {b!s:14} answer_is {a!s}")
        assert (b, a) == (boxed, ans)

    # 3. Rerun spread: the formula against 20,000 simulated reruns.
    rng = np.random.default_rng(0)
    p = rng.beta(0.6, 0.4, 500)                                 # 500 questions, many near 0 or 1
    sims = (rng.random((20000, 500)) < p).mean(1)
    pred = rerun_sd(p)
    say(f"rerun_sd: 500 questions, formula {100 * pred:.3f} points, 20,000 simulated reruns {100 * sims.std():.3f} points")
    assert abs(sims.std() / pred - 1) < 0.02
    flat = rerun_sd(np.full(500, p.mean()))
    say(f"  the same mean accuracy {p.mean():.3f} with every question equally hard: {100 * flat:.3f} points")
    assert flat > pred

    # 4. Paired against unpaired: two models that share which questions are easy.
    ease = rng.normal(0, 1.5, 1000)
    a = rng.random(1000) < 1 / (1 + np.exp(-(ease + 0.25)))
    b = rng.random(1000) < 1 / (1 + np.exp(-ease))
    (ma, sa), (mb, sb), (d, sd) = score_se(a), score_se(b), paired_diff(a, b)
    unpaired = math.hypot(sa, sb)
    say(f"paired_diff: A {100 * ma:.1f} ± {100 * sa:.2f}, B {100 * mb:.1f} ± {100 * sb:.2f}; "
        f"A − B = {100 * d:.2f} ± {100 * sd:.2f} paired, ± {100 * unpaired:.2f} unpaired")
    assert sd < unpaired

    # 5. Decontamination: an exact copy, a copy with new numbers, and an unrelated question.
    test = ["Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins "
            "for her friends every day with four. She sells the remainder at the farmers' market daily for $2 "
            "per fresh duck egg. How much in dollars does she make every day at the farmers' market?"]
    train = [test[0].replace("16", "21").replace("$2", "$3"),
             "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?"]
    idx = build_index(train, 8)
    hits = contaminated(test, idx, 8)
    say(f"decontam: {len(ngrams(test[0]))} 8-grams in the duck question; with two numbers changed it still shares "
        f"{len(ngrams(test[0]) & ngrams(train[0]))}; flagged: {hits[0][2]!r}")
    assert hits and hits[0][1] == 0
    assert not contaminated([test[0]], build_index([train[1]], 8), 8)

    # 6. The harness: a model that always knows the answer, but 30% of the time words its last line differently.
    samples = [Sample(BOOK_Q, BOOK_CHOICES, "C")] * 200
    def generate(prompt, seed, _r={}):
        r = _r.setdefault(seed, np.random.default_rng(seed))
        return "Therefore, the answer is (C)" if r.random() < 0.7 else "So the answer is (C)."
    template = lambda s: format_question(s.question, s.choices)
    for rule in ("phrase", "any"):
        m, s = run_eval(samples, generate, template, rule)
        say(f"run_eval rule={rule:6}: {100 * m:.1f}% ± {100 * s:.1f} over 3 seeds")

    if torch is not None:
        torch_selftest(say)
    else:
        say("(torch not installed: run under uv to check continuation_logprobs)")
    return lines


if __name__ == "__main__":
    if "--inspect" in sys.argv:
        acc, shown = inspect_example()
        print(f"Inspect AI, mockllm answering 'ANSWER: C': accuracy {acc}")
        print("the prompt Inspect's multiple_choice() solver sent:\n" + (shown or ""))
        assert acc == 1.0
    else:
        main()
        if "--json" in sys.argv and SELFTEST:
            import json
            from pathlib import Path
            path = Path(__file__).resolve().parent.parent / "data" / "ch16-examples.json"
            path.write_text(json.dumps(SELFTEST, indent=1), encoding="utf-8")
            print("wrote", path.name)
