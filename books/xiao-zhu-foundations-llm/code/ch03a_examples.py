#!/usr/bin/env python3
"""Section 3.1 implementation examples: the code shown on the ch03a companion page, runnable.

    python3 books/xiao-zhu-foundations-llm/code/ch03a_examples.py         # everything except the model
    uv run --no-project --managed-python --with numpy --with torch --with "transformers>=4.56" --with jinja2 \
        python books/xiao-zhu-foundations-llm/code/ch03a_examples.py    # also the model (Qwen3-0.6B-Base, CPU)

The page's listings are the regions marked `# [region: name]` below, copied in by tools/listings.py.
Prompting code is string handling around one model call, so most of this file needs no model at all:
a scripted stand-in plays the model where the control flow is the point (the calculator loop), and
the label-scoring example loads Qwen3-0.6B-Base from the Hugging Face cache and checks its numbers
against the ones checks/ch03a_prompting.py measured on a GPU.
"""
import ast
import json
import operator
import re
from pathlib import Path
from string import Formatter

BOOK = Path(__file__).resolve().parents[1]


# [region: template]
class Template:
    """A prompt template (3.1.1): text with named slots. The book writes a slot {*premise*}; Python writes {premise}."""

    def __init__(self, text):
        self.text = text
        self.slots = [name for _, name, _, _ in Formatter().parse(text) if name]

    def __call__(self, **values):
        missing = set(self.slots) - set(values)
        if missing:                                   # a prompt with an empty slot is a silent bug: fail loudly
            raise KeyError(f"unfilled slots: {sorted(missing)}")
        return self.text.format(**values)


weekend = Template("If {premise}, what are your suggestions for a fun weekend.")
similar = Template("Here is a sentence\n{sentence1}\nHere is another sentence\n{sentence2}\n"
                   "Compute the semantic similarity between the two sentences")

# The attribute-style specification of p. 98 is a dict; the footnote's JSON is json.dumps of it.
spec = {"Task": "Translation", "Source language": "English", "Target language": "Chinese",
        "Style": "Formal text", "Template": "Translate the following sentence: {sentence}"}
# [end]


# [region: fewshot]
def few_shot(system, task, demos, query):
    """The SYSTEM / DEMO / USER prompt of p. 100 as one string: zero-shot when demos is empty."""
    parts = [system]
    for x, y in demos:                                # each demonstration repeats the task, then shows one answer
        parts.append(f"{task}\nInput: {x}\nOutput: {y}")
    parts.append(f"{task}\nInput: {query}\nOutput:")  # the user's case ends where the answer should start
    return "\n\n".join(parts)


def few_shot_messages(system, task, demos, query):
    """The same prompt for a chat model: demonstrations become earlier user/assistant turns."""
    msgs = [{"role": "system", "content": system}]
    for x, y in demos:
        msgs += [{"role": "user", "content": f"{task}\nInput: {x}"},
                 {"role": "assistant", "content": f"Output: {y}"}]
    msgs.append({"role": "user", "content": f"{task}\nInput: {query}"})
    return msgs
# [end]


# [region: chat]
def render_chatml(messages, add_generation_prompt=True):
    """What a chat model actually reads: the messages flattened with role markers (ChatML, used by Qwen).

    In practice call tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
    which runs the Jinja template shipped with the model. Every model family has its own markers.
    """
    out = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    if add_generation_prompt:
        out += "<|im_start|>assistant\n"               # the model's turn: generation starts here
    return out
# [end]


# [region: label_scores]
def label_probs(model, tok, prompt, labels):
    """Equation (3.1): score each label word y in Y as a continuation of the prompt x;
    take the arg max.

    Returns Pr(y | x) for every y (not renormalised) and the label with the highest one. A label of
    several tokens gets the sum of its tokens' log-probabilities (the chain rule), so it is not favoured
    or penalised for being one token.
    """
    import torch
    p = tok(prompt, add_special_tokens=False).input_ids
    logp = []
    with torch.no_grad():
        for y in labels:
            c = tok(" " + y, add_special_tokens=False).input_ids  # as the model would write it
            x = torch.tensor([p + c])                     # (1, len(p) + len(c))
            logits = model(x).logits[0, len(p) - 1:-1]    # (len(c), |V|): predicts c
            lp = torch.log_softmax(logits.float(), dim=-1)
            logp.append(lp[torch.arange(len(c)), torch.tensor(c)].sum())  # log Pr(c | x)
    pr = torch.stack(logp).exp()
    return {y: float(v) for y, v in zip(labels, pr)}, labels[int(pr.argmax())]
# [end]


# [region: parse_entities]
LINE = re.compile(r"^\s*\d+\.\s*(.+?)\s+-\s+(.+?)\s*$")       # "1. Tom Jenkins - Person Name"


def parse_entities(reply):
    """Turn the numbered list of p. 109 into records. Lines that do not fit the pattern are dropped."""
    return [{"entity": m[1], "type": m[2]} for m in map(LINE.match, reply.splitlines()) if m]


def parse_entities_json(reply, types=("Person", "Organization", "Location", "Date")):
    """The robust version: ask for JSON, then check it, so a malformed reply fails here and not downstream."""
    start, end = reply.find("["), reply.rfind("]")      # tolerate text around the array
    items = json.loads(reply[start:end + 1])
    for it in items:
        if set(it) != {"entity", "type"} or it["type"] not in types:
            raise ValueError(f"bad record: {it}")
    return items
# [end]


# [region: calculator]
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
FINAL = re.compile(r"####\s*(-?[\d,]*\.?\d+)")


def calc(expr):
    """Evaluate + - * / and brackets by walking the syntax tree. Anything else returns None (never eval())."""
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        raise ValueError("not arithmetic")
    try:
        v = ev(ast.parse(expr.replace(",", "").strip(), mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None
    return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.4f}".rstrip("0").rstrip(".")


def generate_with_calculator(lm, prompt, use_calc=True, max_steps=400):
    """Footnote 4 of p. 115: when the model writes '=' inside << >>, the calculator writes the value."""
    text = ""
    for _ in range(max_steps):
        chunk = lm(prompt + text)                     # the model's next token (here: a word or so)
        if chunk is None:
            break
        text += chunk
        inside = text.rfind("<<") > text.rfind(">>")  # an annotation is open
        if use_calc and inside and text.endswith("="):
            value = calc(text[text.rfind("<<") + 2:-1])
            if value is not None:
                text += value + ">>"                  # the model continues after the closed annotation
        if FINAL.search(text) and text.endswith("\n"):
            break
    return text
# [end]


class ScriptedLM:
    """A stand-in for the model in the calculator example. It writes a fixed solution, one piece at a time,
    with its own arithmetic (which can be wrong). After an annotation it copies the value inside << >>, as
    trained models do, so a value the calculator wrote is carried forward."""

    def __init__(self, pieces):
        self.pieces = pieces          # list of (text up to and including '=', own value, text after '>>')

    def __call__(self, text):
        done = text.count(">>") - self.prompt_annotations
        opened = text.count("<<") - self.prompt_annotations_open
        if opened > done:                                      # inside an annotation: write own value
            return self.pieces[done][1] + ">>"
        if done < len(self.pieces):
            last = re.findall(r"<<[^<>=]+=([^<>]*)>>", text)[-1] if done else ""
            before = self.pieces[done - 1][2].format(last=last) if done else ""
            return before + self.pieces[done][0].format(last=last)
        if done == len(self.pieces) and not text.endswith("\n"):
            last = re.findall(r"<<[^<>=]+=([^<>]*)>>", text)[-1]
            return self.pieces[-1][2].format(last=last) + "\n"
        return None

    def start(self, prompt):
        self.prompt_annotations, self.prompt_annotations_open = prompt.count(">>"), prompt.count("<<")
        return self


BORIS = [  # The book's p. 114 answer, with one slip of the model's own: 77 + 10 written as 86.
    (" Boris gives Beck 10 apples, leaving him with 100 - 10 = <<100-10=", "90", "{last} apples."),
    (" Beck starts with 100 - 23 = <<100-23=", "77", "{last} apples."),
    (" After receiving 10 apples, Beck has 77 + 10 = <<77+10=", "86", "{last} apples."),
    (" So Beck has 90 - {last} = <<90-{last}=", "4", "{last} fewer apples than Boris.\n#### {last}"),
]


def main():
    out = []

    def say(s):
        print(s)
        out.append(s)

    say("# Section 3.1 implementation examples")
    # templates
    p = weekend(premise="the weather is nice this weekend")
    assert p == "If the weather is nice this weekend, what are your suggestions for a fun weekend."
    assert similar.slots == ["sentence1", "sentence2"]
    try:
        similar(sentence1="A cat sat.")
        raise AssertionError("an unfilled slot should raise")
    except KeyError as e:
        say(f"template: filled {weekend.slots}; an unfilled slot raises {e}")
    js = json.dumps(spec, indent=1)
    assert json.loads(js)["Target language"] == "Chinese"
    say("template: the p. 98 specification round-trips through JSON")

    # few-shot assembly, p. 100
    SYS = "You are a helpful assistant, and are great at grammar correction."
    TASK = "You will be provided with a sentence in English. The task is to output the correct sentence."
    DEMOS = [("There is many reasons to celebrate.", "There are many reasons to celebrate."),
             ("Me and my friend goes to the gym every day.", "My friend and I go to the gym every day.")]
    zero, one, two = (few_shot(SYS, TASK, DEMOS[:k], "She don't like going to the park.") for k in (0, 1, 2))
    assert zero.count("Input:") == 1 and one.count("Input:") == 2 and two.count("Output:") == 3
    assert two.endswith("Input: She don't like going to the park.\nOutput:")
    say(f"few-shot: {len(zero)}, {len(one)}, {len(two)} characters for 0, 1, 2 demonstrations")

    # chat rendering against the measured template output
    msgs = few_shot_messages(SYS, TASK, DEMOS, "She don't like going to the park.")
    mine = render_chatml(msgs)
    R = json.loads((BOOK / "data/ch03a-prompting.json").read_text())
    ref = R["chat"]["qwen3_nothink"]
    assert R["chat"]["messages"] == msgs, "the check script used other messages"
    assert ref == mine + "<think>\n\n</think>\n\n", "ChatML rendering differs from Qwen3's template"
    say("chat: render_chatml matches Qwen3's own template exactly, apart from the empty <think> block it adds")
    try:
        from transformers import AutoTokenizer
        q25 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
        assert q25.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) == mine
        no_sys = q25.apply_chat_template(msgs[1:], tokenize=False, add_generation_prompt=True)
        say("chat: identical to Qwen2.5-0.5B-Instruct's apply_chat_template; without a system message that "
            f"template inserts its own: {no_sys.splitlines()[1]!r}")
    except (ImportError, OSError) as e:
        say(f"chat: transformers or the Qwen2.5 tokenizer not available, compared with the stored Qwen3 output only ({type(e).__name__})")

    # entity parsing, p. 109
    reply = ("1. Tom Jenkins - Person Name\n2. European Tourism Organisation - Organization\n3. UK - Location\n"
             "4. Europe - Location\n5. 2024 - Date")
    ents = parse_entities(reply)
    assert len(ents) == 5 and ents[1] == {"entity": "European Tourism Organisation", "type": "Organization"}
    good = parse_entities_json('Here you go: [{"entity": "Tom Jenkins", "type": "Person"}]')
    assert good[0]["entity"] == "Tom Jenkins"
    try:
        parse_entities_json('[{"entity": "UK", "type": "Country"}]')
        raise AssertionError("a type outside the schema should raise")
    except ValueError:
        pass
    say(f"entities: {len(ents)} records parsed from the book's reply; the JSON parser rejects a type outside the schema")

    # the calculator, footnote 4
    assert calc("8*2") == "16" and calc("8/2") == "4" and calc("(15+15)/(15*15)") == "0.1333" and calc("__import__('os')") is None
    prompt = "Q: Boris has 100 apples. Beck has 23 fewer apples than Boris. If Boris gives Beck 10 apples, how many fewer apples does Beck have than Boris now?\nA:"
    off = generate_with_calculator(ScriptedLM(BORIS).start(prompt), prompt, use_calc=False)
    on = generate_with_calculator(ScriptedLM(BORIS).start(prompt), prompt, use_calc=True)
    a_off, a_on = FINAL.search(off).group(1), FINAL.search(on).group(1)
    assert (a_off, a_on) == ("4", "3"), (off, on)
    say(f"calculator: the scripted model alone answers #### {a_off}; with the calculator #### {a_on} (the book's answer)")
    say("  " + on.strip().replace("\n", " | "))

    # label scoring with a real model
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        say("label scores: torch/transformers not installed, skipped (run with uv, see the top of this file)")
    else:
        name = "Qwen/Qwen3-0.6B-Base"
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
        B = R["book_sentence"]
        pr, best = label_probs(model, tok, B["prompt_cloze"], ["negative", "neutral", "positive"])
        gpu = B["models"][name]["labels"]
        worst = max(abs(pr[k] - gpu[k]) for k in pr)
        say("label scores: " + ", ".join(f"Pr({k}) = {v:.4f}" for k, v in pr.items()) + f"; arg max = {best}")
        say(f"label scores: largest difference from the GPU run in checks/ = {worst:.1e}")
        assert best == max(gpu, key=gpu.get) and worst < 2e-3
    (BOOK / "data/ch03a-examples-2026-11-29.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
