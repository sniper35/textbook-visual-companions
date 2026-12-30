#!/usr/bin/env python3
"""Xiao & Zhu, Foundations of LLMs, Section 3.2 (advanced prompting): the code shown on the companion page.

    uv run --no-project --with numpy --with torch python books/xiao-zhu-foundations-llm/code/ch03b_examples.py

The page's listings are the regions marked `# [region: name]` below, copied in by tools/listings.py.

Every method in Section 3.2 is control flow around calls to a language model. Here the model is a
function `llm(prompt: str) -> str`. In the self-test a scripted stand-in answers from a table, so what
runs is the control flow; in practice `llm` wraps an API client or `model.generate`. The one example
that needs real next-token distributions, token-level ensembling (3.7), uses a tiny PyTorch model.
The measured numbers on the page come from checks/ch03b_gsm8k.py, which ran real models on a GPU.
"""
import ast
import itertools
import math
import operator
import random
import re
from collections import Counter

import numpy as np


class ScriptedLLM:
    """Stand-in for an LLM: returns the reply of the first rule whose pattern occurs in the prompt.

    It records every prompt it receives, so the self-test can check what each method sent.
    """

    def __init__(self, rules):
        self.rules, self.prompts = rules, []

    def __call__(self, prompt, stop=None):
        self.prompts.append(prompt)
        for pattern, reply in self.rules:
            if re.search(pattern, prompt, re.S):
                return reply(prompt) if callable(reply) else reply
        raise KeyError("no rule for prompt ending: " + prompt[-80:])


# [region: cot_prompts]
def qa_block(q, a=None):
    return f"Q: {q}\nA:" + (f" {a}" if a is not None else "")


def few_shot_prompt(question, demos):
    """demos: list of (question, answer). With reasoning in the answers this is few-shot CoT."""
    return "\n\n".join([qa_block(q, a) for q, a in demos] + [qa_block(question)])


def zero_shot_cot(llm, question, trigger="Let's think step by step."):
    """Kojima et al. (2022): one call to reason, a second call to pull out the answer."""
    first = qa_block(question, trigger)
    reasoning = llm(first)
    second = f"{first}\n{reasoning}\nTherefore, the answer (arabic numerals) is"
    return reasoning, llm(second).strip()


NUM = r"-?\d[\d,]*(?:\.\d+)?(?:/-?\d[\d,]*(?:\.\d+)?)?"


def extract_answer(text):
    """The number (or fraction such as 3/8) after 'The answer is', else the last one in the text."""
    m = re.search(r"answer is[:\s$]*(" + NUM + ")", text, re.I)
    nums = [m.group(1)] if m else re.findall(NUM, text)
    if not nums:
        return None
    val = nums[-1].replace(",", "")
    if "/" in val:
        num, den = val.split("/", 1)
        return float(num) / float(den) if float(den) != 0 else None
    return float(val)
# [end]


# [region: least_to_most]
def least_to_most(llm, p0, decompose_demos):
    """Least-to-most prompting (Zhou et al., 2023): decompose once, then solve in order."""
    # (3.2)  {p_1, ..., p_n} = G(p0): one call that lists the sub-problems
    reply = llm(few_shot_prompt(p0, decompose_demos))
    subs = re.findall(r"“([^”]+\?)”", reply.split("we need to know:")[-1])
    context = [p0]                                   # grows to {p0, p_<i, a_<i}
    for p_i in subs:
        # (3.3)  a_i = S_i(p_i, {p0, p_<i, a_<i}): earlier answers are in the prompt
        a_i = llm("\n".join(context + [qa_block(p_i)]))
        context.append(qa_block(p_i, a_i))
    # (3.4)  a0 = S_0(p0, {p_<=n, a_<=n})
    question = re.findall(r"[^.]*\?$", p0)[0].strip()
    return llm("\n".join(context + [qa_block(question)])), subs, context
# [end]


# [region: dynamic]
def dynamic_decomposition(llm, solvers, p0, max_steps=6):
    """Successive prompting (3.5): p_i = G_i(p0, {p_<i, a_<i}), one sub-problem at a time.

    solvers maps a tag to a solver S_i: the LLM itself, or a search engine, a calculator...
    The generator replies 'DONE' when the history is enough to answer p0.
    """
    history = []                                     # [(p_i, a_i), ...]
    for _ in range(max_steps):
        past = "\n".join(qa_block(p, a) for p, a in history)
        step = llm(f"Problem: {p0}\n{past}\nNext sub-question (or DONE):").strip()
        if step == "DONE":
            break
        tag, p_i = step.split(":", 1) if ":" in step else ("llm", step)
        a_i = solvers[tag.strip()](p_i.strip())      # S_i need not be an LLM
        history.append((p_i.strip(), a_i))
    past = "\n".join(qa_block(p, a) for p, a in history)
    return llm(f"Problem: {p0}\n{past}\nFinal answer:").strip(), history
# [end]


# [region: self_refine]
def self_refine(llm, task, max_rounds=3):
    """Predict, then alternate feedback and refinement (Madaan et al., 2024)."""
    y = llm(f"{task}\nResponse:")                                        # 1. prediction
    log = [y]
    for _ in range(max_rounds):
        fb = llm(f"{task}\nResponse:\n{y}\nGive feedback, or say NO ISSUES.\nFeedback:")   # 2. feedback
        if "NO ISSUES" in fb:                                            # a stopping rule is needed:
            break                                                        # the book leaves it open
        y = llm(f"{task}\nResponse:\n{y}\nFeedback:\n{fb}\n"             # 3. refinement
                "Now refine the response based on the feedback.\nRefined Response:")
        log.append(y)
    return y, log
# [end]


# [region: self_consistency]
def self_consistency(sample, prompt, n=16, rng=None):
    """Wang et al. (2022): sample n reasoning paths, vote on the extracted answers.

    sample(prompt) -> one reasoning path, drawn at temperature > 0.
    Ties are broken uniformly at random among the most frequent answers.
    """
    rng = rng or random.Random(0)
    answers = [extract_answer(sample(prompt)) for _ in range(n)]
    counts = Counter(a for a in answers if a is not None)
    if not counts:
        return None, counts
    top = max(counts.values())
    return rng.choice([a for a, c in counts.items() if c == top]), counts
# [end]


# [region: mbr]
def mbr_select(outputs, probs, risk):
    """Footnote 8, (3.9): pick the output with the lowest expected risk against the others.

    outputs: candidate set Omega; probs[r]: Pr(y_r | x); risk(y, y_r): cost of y if y_r is right.
    """
    def expected_risk(y):
        return sum(risk(y, y_r) * p for y_r, p in zip(outputs, probs))
    return min(outputs, key=expected_risk)


zero_one = lambda y, y_r: float(y != y_r)            # with this risk, MBR = majority vote
# [end]


# [region: rag]
class TfidfIndex:
    """A toy retriever: TF-IDF vectors and cosine similarity, all in numpy."""

    def __init__(self, docs):
        self.docs = docs
        toks = [self.tokens(d) for d in docs]
        self.vocab = {w: i for i, w in enumerate(sorted({w for t in toks for w in t}))}
        df = np.zeros(len(self.vocab))
        for t in toks:
            for w in set(t):
                df[self.vocab[w]] += 1
        self.idf = np.log((1 + len(docs)) / (1 + df)) + 1           # smoothed idf
        self.M = np.stack([self.vector(t) for t in toks])            # (n_docs, |vocab|), unit rows

    @staticmethod
    def tokens(text):
        return re.findall(r"[a-z0-9]+", text.lower())

    def vector(self, toks):
        v = np.zeros(len(self.vocab))
        for w in toks:
            if w in self.vocab:
                v[self.vocab[w]] += 1
        v *= self.idf
        return v / (np.linalg.norm(v) or 1.0)

    def search(self, query, k=2):
        scores = self.M @ self.vector(self.tokens(query))            # cosine similarities, (n_docs,)
        top = np.argsort(-scores)[:k]
        return [(self.docs[i], float(scores[i])) for i in top]


def rag_answer(llm, index, question, k=2, min_score=0.2):
    hits = [(d, s) for d, s in index.search(question, k) if s >= min_score]
    texts = "\n".join(f"Relevant Text {i + 1}:\n{d}" for i, (d, _) in enumerate(hits))
    prompt = ("Your task is to answer the following question. To help you with this, relevant texts "
              "are provided. Please base your answer on these texts.\nPlease note that your answers need "
              "to be as accurate as possible and faithful to the facts. If the information provided is "
              f'insufficient for an accurate response, you may simply output "No answer!".\n'
              f"Question:\n{question}\n{texts}\n")
    return llm(prompt), hits
# [end]


# [region: calculator]
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


def calculator(expression):
    """Evaluate +, -, *, /, ** on numbers. Never eval() model output: it is untrusted input."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("not arithmetic: " + ast.dump(node)[:40])
    v = ev(ast.parse(expression, mode="eval").body)
    return str(int(v)) if float(v).is_integer() else f"{v:.6g}"
# [end]


# [region: tool_markers]
MARKER = re.compile(r"\{tool:\s*([\w-]+),\s*(?:expression|query):\s*\"?([^}\"]*)\"?\}")


def generate_with_tools(llm, prompt, tools, max_calls=8):
    """The book's inline markers (Toolformer style): stop at each '}', run the tool, splice the result.

    llm(text, stop='}') returns the continuation up to and including the next '}' (or to the end).
    """
    text = ""
    for _ in range(max_calls + 1):
        text += llm(prompt + text, stop="}")
        m = MARKER.search(text)
        if m is None:                                   # no pending call: generation finished
            return text
        name, arg = m.group(1), m.group(2).strip()
        result = tools[name](arg)                       # run the tool outside the model
        text = text[:m.start()] + result + text[m.end():]   # the result replaces the marker
    raise RuntimeError("too many tool calls")
# [end]


# [region: function_calling]
import json

TOOLS = [{"name": "calculator",
          "description": "Evaluate an arithmetic expression.",
          "parameters": {"type": "object",
                         "properties": {"expression": {"type": "string"}},
                         "required": ["expression"]}}]


def agent_loop(chat, messages, impl, max_turns=8):
    """Function calling as in current chat APIs: the model returns a structured call, not a marker.

    chat(messages, tools) -> {"content": str} or {"tool_call": {"name": str, "arguments": json str}}
    """
    for _ in range(max_turns):
        reply = chat(messages, TOOLS)
        messages.append({"role": "assistant", **reply})
        if "tool_call" not in reply:
            return reply["content"]
        call = reply["tool_call"]
        args = json.loads(call["arguments"])            # validate against the schema in production
        messages.append({"role": "tool", "name": call["name"], "content": impl[call["name"]](**args)})
    raise RuntimeError("no final answer")
# [end]


# [region: token_ensemble]
import torch


@torch.no_grad()
def ensemble_greedy(model, prompts, n_new, pad_id=0):
    """Token-level prompt ensembling (3.7): at each step sum log Pr(y_j | x_k, y_<j) over the K prompts.

    model(ids, attention_mask) -> logits (K, T, |V|), the interface of a Hugging Face causal LM.
    prompts: K lists of token ids, left-padded so that every row's next position is the last column.
    """
    K, T = len(prompts), max(len(p) for p in prompts)
    ids = torch.full((K, T), pad_id, dtype=torch.long)
    attn = torch.zeros((K, T), dtype=torch.long)       # 1 = real token, 0 = padding
    for k, p in enumerate(prompts):
        ids[k, T - len(p):] = torch.tensor(p)
        attn[k, T - len(p):] = 1
    out = []
    for _ in range(n_new):
        logits = model(ids, attention_mask=attn)[:, -1]          # (K, |V|): one distribution per prompt
        y_j = int(torch.log_softmax(logits, -1).sum(0).argmax())  # (3.7): sum the log-probs, then arg max
        out.append(y_j)
        ids = torch.cat([ids, torch.full((K, 1), y_j)], dim=1)   # the same y_j extends every prompt
        attn = torch.cat([attn, torch.ones((K, 1), dtype=torch.long)], dim=1)
    return out
# [end]


class TinyLM(torch.nn.Module):
    """A small untrained causal model, enough to give real, prompt-dependent distributions.

    Like a Hugging Face model it takes an attention mask: padded keys are hidden from real tokens, and
    positions count real tokens only, so a left-padded row computes what the unpadded prompt would.
    """

    def __init__(self, V=50, d=32, n_heads=4, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.h = n_heads
        self.emb = torch.nn.Embedding(V, d)
        layer = torch.nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout=0.0, batch_first=True)
        self.body = torch.nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = torch.nn.Linear(d, V)
        self.pos = torch.nn.Parameter(torch.randn(64, d) * 0.3)

    def forward(self, ids, attention_mask=None):
        K, T = ids.shape
        am = torch.ones_like(ids) if attention_mask is None else attention_mask
        pos = (am.cumsum(1) - 1).clamp(min=0)                            # position among real tokens
        causal = torch.ones(T, T, dtype=torch.bool).tril()
        allowed = causal & (am[:, None, :].bool() | torch.eye(T, dtype=torch.bool))   # (K, T, T)
        mask = torch.zeros(K, T, T).masked_fill(~allowed, float("-inf"))
        mask = mask.repeat_interleave(self.h, dim=0)                    # (K * heads, T, T)
        return self.head(self.body(self.emb(ids) + self.pos[pos], mask=mask))


# ----------------------------------------------------------------------------------- self-test
def test_prompts():
    demo = ("Please calculate the average of the numbers 1, 3, 5, and 7.",
            "Calculate 1 + 3 + 5 + 7, which equals 16. There are four numbers. 16/4 = 4. The answer is 4.")
    p = few_shot_prompt("Please calculate the average of the numbers 2, 4, and 9.", [demo])
    assert p.count("Q:") == 2 and p.endswith("A:")
    llm = ScriptedLLM([
        (r"Therefore, the answer", " 5"),
        (r"step by step\.$", "We have three numbers: 2, 4, and 9. 2 + 4 + 9 = 15. 15/3 = 5."),
    ])
    reasoning, ans = zero_shot_cot(llm, "Please calculate the average of the numbers 2, 4, and 9.")
    assert ans == "5" and len(llm.prompts) == 2 and reasoning in llm.prompts[1]
    assert extract_answer("so 15/3 = 5. The answer is 5.") == 5.0
    assert extract_answer("They make 9 x $2 = $18 every day.") == 18.0
    assert extract_answer("The answer is $1,250.") == 1250.0
    print("cot: few-shot prompt has 2 Q/A blocks; zero-shot CoT used 2 calls and extracted 5")


def test_least_to_most():
    p0 = ("The environmental study conducted from 2015 to 2020 revealed that the average temperature in the "
          "region increased by 2.3 degrees Celsius. What was the duration of the environmental study?")
    llm = ScriptedLLM([
        (r"we need to know[\s\S]*What was the duration[^\n]*\nA:$",
         ' To answer the question “What was the duration of the environmental study?”, we need to know: '
         '“When did the environmental study start?”, “When did the environmental study end?”.'),
        (r"start\?\nA:$", "The environmental study started in 2015."),
        (r"end\?\nA:$", "The environmental study ended in 2020."),
        (r"duration of the environmental study\?\nA:$", "The duration of the environmental study was 5 years."),
    ])
    demos = [("Alice, Bob, and Charlie brought beads ... how many beads can they use for their craft project?",
              "To answer the question “How many beads can they use for their craft project?”, we need to know: "
              "“How many beads does Bob have?”, “How many beads does Alice have?”.")]
    a0, subs, ctx = least_to_most(llm, p0, demos)
    assert subs == ["When did the environmental study start?", "When did the environmental study end?"], subs
    assert a0.endswith("5 years.") and len(llm.prompts) == 4
    assert "2015" in llm.prompts[2] and "2015" in llm.prompts[3] and "2020" in llm.prompts[3]   # context grows
    print(f"least-to-most: 1 decomposition call + {len(subs)} sub-problem calls + 1 final call -> {a0!r}")

    gen = ScriptedLLM([
        (r"Final answer:$", "Berlin"),
        (r"capital of Germany\?\nA: Berlin\nNext", "DONE"),
        (r"born\?\nA: Ulm, Germany\nNext", "search: What is the capital of Germany?"),
        (r"Next sub-question", "search: Where was Albert Einstein born?"),
    ])
    facts = {"Where was Albert Einstein born?": "Ulm, Germany", "What is the capital of Germany?": "Berlin"}
    ans, hist = dynamic_decomposition(gen, {"search": facts.get},
                                      "What is the capital of the country where Albert Einstein was born?")
    assert ans == "Berlin" and [p for p, _ in hist] == list(facts)
    print(f"dynamic decomposition: second sub-question written after the first answer; {len(hist)} steps -> {ans}")


def test_refine():
    task = 'Generate a response to the question: "What are some major environmental concerns today?"'
    llm = ScriptedLLM([
        (r"Refined Response:$", "Key concerns include climate change, evidenced by rising temperatures; ..."),
        (r"Key concerns[\s\S]*Feedback:$", "NO ISSUES"),
        (r"Feedback:$", "Accurate but general. 1. Include specific examples. 2. Add major pollutants."),
        (r"Response:$", "Major environmental concerns today include climate change, air and water pollution."),
    ])
    y, log = self_refine(llm, task)
    assert len(log) == 2 and y.startswith("Key concerns") and len(llm.prompts) == 4
    print(f"self-refine: predict, feedback, refine, feedback (no issues): {len(llm.prompts)} calls, {len(log) - 1} refinement")


def test_voting():
    assert extract_answer("There are 3 such outcomes out of 8 total, giving a probability of 3/8.") == 0.375
    assert extract_answer("ratio 3/0") is None
    paths = iter(["... There are 3 such outcomes out of 8 total, giving a probability of 3/8.",
                  "... = 3 * 0.5 * 0.25 = 0.375.",
                  "... they might conclude that the probability of exactly one head is 1/3 = 0.333."])
    ans, counts = self_consistency(lambda p: next(paths), "Q: three coins ...", n=3)
    assert ans == 0.375 and counts[0.375] == 2
    print(f"self-consistency on the book's three coin paths: votes {dict(counts)} -> {ans}")
    rng = random.Random(7)
    worst = 0.0
    for _ in range(2000):
        outs = [rng.choice("abcd") for _ in range(rng.randint(1, 9))]
        uniq = sorted(set(outs))
        probs = [outs.count(u) / len(outs) for u in uniq]           # empirical Pr(y_r | x) over Omega
        pick = mbr_select(uniq, probs, zero_one)
        top = max(probs)
        worst = max(worst, top - probs[uniq.index(pick)])
    assert worst == 0.0
    print("MBR with 0-1 risk picks a most frequent answer in 2,000 random pools: largest gap 0.0")


def test_rag():
    docs = ["The 2028 Summer Olympics, officially the Games of the XXXIV Olympiad and commonly known as Los Angeles "
            "2028 or LA28, is an upcoming international multi-sport event scheduled for July 14-30, 2028.",
            "In 2028, Los Angeles will become the third city, following London and Paris, to host three Olympics.",
            "The 2024 Summer Olympics, officially the Games of the XXXIII Olympiad and branded as Paris 2024, "
            "were an international multi-sport event.",
            "A swimming pool 10 meters long, 4 meters wide and 2 meters deep holds 80 cubic meters of water.",
            "Hamsters are prey animals. Prey are food for predators."]
    # The stand-in answers only when a retrieved text names the host city; the faithfulness line lets it refuse.
    llm = ScriptedLLM([(r"Relevant Text \d:\n[^\n]*Los Angeles", "The 2028 Olympics will be held in Los Angeles."),
                       (r"No answer!", "No answer!")])
    ans, hits = rag_answer(llm, TfidfIndex(docs), "Where will the 2028 Olympics be held?")
    assert "Los Angeles" in ans and "2028" in hits[0][0]
    ans2, hits2 = rag_answer(llm, TfidfIndex(docs[2:]), "Where will the 2028 Olympics be held?")
    assert ans2 == "No answer!" and "Paris 2024" in hits2[0][0] and hits2[0][1] > hits[0][1]
    print(f"rag: top hits {hits[0][1]:.3f}, {hits[1][1]:.3f} (both 2028 texts) -> {ans!r}; without them the Paris 2024 "
          f"text scores {hits2[0][1]:.3f}, passes the 0.2 threshold, and only the prompt's refusal line stops it -> {ans2!r}")


def test_tools():
    assert calculator("10 * 4 * 2") == "80" and calculator("80*1000") == "80000" and calculator("15/3") == "5"
    for bad in ["__import__('os').system('ls')", "open('x')", "(lambda: 1)()"]:
        try:
            calculator(bad)
            raise AssertionError("accepted " + bad)
        except ValueError:
            pass
    script = iter(["Therefore, The volume is 10 m x 4 m x 2 m = {tool: calculator, expression: 10 * 4 * 2}",
                   " m3. Thus, 80 x 1000 = {tool: calculator, expression: 80*1000}",
                   " liters."])
    seen = []

    def llm(text, stop=None):
        seen.append(text)
        return next(script)
    out = generate_with_tools(llm, "Problem: A swimming pool ...\nSolution:\n", {"calculator": calculator})
    assert "= 80 m3" in out and "= 80000 liters." in out and "{tool" not in out
    assert seen[1].endswith("2 m = 80")                # the result is in the context of the next call
    print(f"tool markers: 2 calls spliced -> ...{out[-40:]!r}")

    turns = iter([{"tool_call": {"name": "calculator", "arguments": '{"expression": "10 * 4 * 2"}'}},
                  {"tool_call": {"name": "calculator", "arguments": '{"expression": "80 * 1000"}'}},
                  {"content": "The pool needs 80000 liters."}])
    msgs = [{"role": "user", "content": "How many liters fill a 10 x 4 x 2 m pool?"}]
    ans = agent_loop(lambda m, t: next(turns), msgs, {"calculator": calculator})
    assert ans.endswith("80000 liters.") and [m["role"] for m in msgs] == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    print(f"function calling: {sum(m['role'] == 'tool' for m in msgs)} tool messages, final {ans!r}")


def test_token_ensemble():
    model = TinyLM().eval()

    def by_hand(prompts, n):
        """Each prompt run on its own, unpadded; log-probs added in a Python loop."""
        seqs, out = [list(p) for p in prompts], []
        with torch.no_grad():
            for _ in range(n):
                tot = sum(torch.log_softmax(model(torch.tensor([q]))[0, -1], -1) for q in seqs)
                out.append(int(tot.argmax()))
                for q in seqs:
                    q.append(out[-1])
        return out
    ragged = [[3, 17, 9, 22], [5, 41, 9], [12, 8, 30, 2, 19]]
    batched, ref = ensemble_greedy(model, ragged, 6), by_hand(ragged, 6)
    assert batched == ref, (batched, ref)
    single = ensemble_greedy(model, [ragged[0]], 6)
    q, greedy = list(ragged[0]), []
    with torch.no_grad():
        for _ in range(6):
            greedy.append(int(model(torch.tensor([q]))[0, -1].argmax()))
            q.append(greedy[-1])
    assert single == greedy
    # What the mask is for: the same batch with the padding left visible gives different tokens.
    unmasked = model.forward
    model.forward = lambda ids, attention_mask=None: unmasked(ids)
    wrong = ensemble_greedy(model, ragged, 6)
    model.forward = unmasked
    differ = sum(x != y for x, y in zip(wrong, ref))
    print(f"token ensemble (3.7): batched, left-padded run equals the per-prompt sum {ref}; K = 1 is greedy; "
          f"without the attention mask {differ}/6 tokens change")


def majority_accuracy(p, r, n):
    """Exact chance that a majority vote over n samples is correct.

    Each sample is correct with prob p, the most common wrong answer with prob r, and otherwise a wrong
    answer that never repeats. Ties are broken uniformly at random. Used to check the page's widget.
    """
    s_ = 1.0 - p - r
    tot = 0.0
    for c in range(n + 1):
        for w in range(n - c + 1):
            s = n - c - w
            pr = math.comb(n, c) * math.comb(n - c, w) * p ** c * r ** w * s_ ** s
            top = max(c, w, 1 if s else 0)
            if c == top and c > 0:
                tied = (w == top) + (s > 0 and top == 1) * s + 1
                tot += pr / tied
    return tot


def test_vote_formula():
    rng = random.Random(3)
    for p, r, n in [(0.4, 0.2, 5), (0.3, 0.35, 9), (0.6, 0.1, 1), (0.25, 0.1, 15)]:
        hits, trials = 0.0, 20000
        for _ in range(trials):
            draws = []
            for i in range(n):
                u = rng.random()
                draws.append("c" if u < p else "w" if u < p + r else f"s{i}")
            cnt = Counter(draws)
            top = max(cnt.values())
            winners = [a for a, c in cnt.items() if c == top]
            hits += ("c" in winners) / len(winners)
        mc, ex = hits / trials, majority_accuracy(p, r, n)
        assert abs(mc - ex) < 4 * math.sqrt(ex * (1 - ex) / trials) + 1e-9, (p, r, n, mc, ex)
    print(f"majority-vote formula agrees with 20,000-trial simulation at 4 settings; "
          f"p=0.4, r=0.2: n=1 {majority_accuracy(0.4, 0.2, 1):.3f}, n=15 {majority_accuracy(0.4, 0.2, 15):.3f}; "
          f"p=0.3, r=0.35: n=15 {majority_accuracy(0.3, 0.35, 15):.3f}")


def main():
    print("# Chapter 3.2 examples: control flow with a scripted LLM; a tiny PyTorch model for (3.7)")
    test_prompts()
    test_least_to_most()
    test_refine()
    test_voting()
    test_rag()
    test_tools()
    test_token_ensemble()
    test_vote_formula()
    print("all examples passed")


if __name__ == "__main__":
    main()
