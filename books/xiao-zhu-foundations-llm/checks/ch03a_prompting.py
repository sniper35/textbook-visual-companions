#!/usr/bin/env python3
"""Section 3.1 (General Prompt Design): every measured number on the ch03a page that needs a real model.

Run on a CUDA machine (one RTX 5080):

    CUDA_VISIBLE_DEVICES=1 uv run --no-project --with torch --with transformers --with datasets \
        python ch03a_prompting.py [--quick] > ch03a-prompting-2026-11-29.txt

With --gsm-only it reruns section 6 alone and merges it into the existing JSON (done once on 2026-11-29 to
add the classification of flips; the accuracies came out identical, greedy decoding being deterministic).

Writes ch03a-prompting.json next to itself; both files are copied into data/, and
checks/ch03a_numbers.py folds the JSON into assets/ch03a-data.js.

Models: Qwen/Qwen3-1.7B-Base (pre-trained only) and Qwen/Qwen3-1.7B (the same base after Qwen's
post-training), plus Qwen/Qwen3-0.6B-Base for the book's example sentence and for GSM8K. Bulk runs use
bfloat16; the book-sentence numbers use float32 so the laptop self-test can reproduce them.

1. The book's sentence (p. 106-108): next-token distribution after the cloze prompt, Pr(y|x) on the
   label words Y (3.1), and the free continuations of the p. 106 and p. 107 prompts.
2. Reading out a label (p. 106-108) on 300 tweets (tweet_eval sentiment, 100 per class): free text plus
   label mapping, the cloze prompt with argmax over Y, "Just answer", and the detailed definitions.
3. In-context learning (3.1.2): accuracy against the number of demonstrations k, 8 random demo sets
   per k, the same 300 test tweets for every condition (paired).
4. Prompt format (3.1.3): one set of 4 demonstrations in all 24 orders, and in 4 formats.
5. The book's other few-shot prompts (p. 101, p. 114): word translation, the (a+b)/(ab) pattern, the
   MMLU question.
6. GSM8K with the book's two demonstrations (p. 114) and the calculator of footnote 4, on and off.
7. Token counts of the zero-, one- and few-shot prompts of p. 100, and two chat templates.
"""
import ast
import itertools
import json
import operator
import math
import random
import re
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

QUICK = "--quick" in sys.argv
GSM_ONLY = "--gsm-only" in sys.argv
HERE = Path(__file__).resolve().parent
DEV = "cuda"
T0 = time.time()
RES = {"quick": QUICK}


def log(*a):
    print(*a, flush=True)


BASE, POST, SMALL = "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B-Base"
LABELS = ["negative", "neutral", "positive"]          # tweet_eval's label order
INSTR = "Analyze the polarity of the following text and classify it as positive, negative, or neutral."
DETAILED = (INSTR[:-1] + ". Here's what each category represents:\n"
            "Positive: This indicates that the text conveys a positive emotion or attitude. For example, texts "
            "expressing happiness, satisfaction, excitement, or admiration are considered positive.\n"
            "Negative: This refers to a text that expresses a negative emotion or attitude. It encompasses "
            "feelings of sadness, anger, frustration, or criticism.\n"
            "Neutral: Neutral sentiment is used to describe texts that do not exhibit clear positive or negative "
            "emotions but instead convey informational, factual, or indifferent tones.")
BOOK_TEXT = "The service at the restaurant was slower than expected, which was a bit frustrating."


def load(name, dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(DEV).eval()
    return tok, model


def ids(tok, s):
    return tok(s, add_special_tokens=False).input_ids


@torch.no_grad()
def score(tok, model, prompts, conts, max_tokens=6000):
    """log Pr(cont | prompt) summed over the continuation's tokens, for every prompt and continuation.

    prompts: list of str; conts: list of str (the same for every prompt). Returns a (len(prompts), len(conts))
    tensor on the CPU. Prompt and continuation are tokenised separately and concatenated, as lm-eval does.
    """
    P = [ids(tok, p) for p in prompts]
    Cs = [ids(tok, c) for c in conts]
    out = torch.empty(len(P), len(Cs))
    single = all(len(c) == 1 for c in Cs)
    order = sorted(range(len(P)), key=lambda i: len(P[i]))
    i = 0
    while i < len(order):
        L = len(P[order[i]]) + max(len(c) for c in Cs)
        per = max(1, max_tokens // (L * (1 if single else len(Cs))))
        group = order[i:i + per]
        L = max(len(P[g]) for g in group) + (0 if single else max(len(c) for c in Cs))
        seqs = [P[g] for g in group] if single else [P[g] + c for g in group for c in Cs]
        x = torch.full((len(seqs), L), tok.pad_token_id)
        m = torch.zeros((len(seqs), L), dtype=torch.long)
        for r, s in enumerate(seqs):                     # right padding: prompt positions are the same in every row
            x[r, :len(s)] = torch.tensor(s)
            m[r, :len(s)] = 1
        pos = torch.arange(L).expand(len(seqs), L)
        h = model.model(input_ids=x.to(DEV), attention_mask=m.to(DEV), position_ids=pos.to(DEV)).last_hidden_state
        if single:
            last = torch.tensor([len(P[g]) - 1 for g in group], device=DEV)
            lp = torch.log_softmax(model.lm_head(h[torch.arange(len(group), device=DEV), last]).float(), -1)
            out[group] = lp[:, [c[0] for c in Cs]].cpu()
        else:
            r = 0
            for g in group:
                for j, c in enumerate(Cs):
                    n = len(P[g])
                    lp = torch.log_softmax(model.lm_head(h[r, n - 1:n - 1 + len(c)]).float(), -1)
                    out[g, j] = lp[torch.arange(len(c)), torch.tensor(c, device=DEV)].sum().cpu()
                    r += 1
        i += len(group)
    return out


@torch.no_grad()
def generate(tok, model, prompts, max_new=24, stop=None, bs=16):
    """Greedy continuations, cut at the first occurrence of `stop` (a string) if given."""
    res = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for k in range(0, len(order), bs):
        grp = order[k:k + bs]
        enc = tok([prompts[g] for g in grp], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for r, gi in enumerate(grp):
            s = tok.decode(g[r, enc.input_ids.shape[1]:], skip_special_tokens=True)
            if stop and stop in s:
                s = s[:s.index(stop)]
            res[gi] = s
    return res


def first_label(s):
    """Label mapping (p. 106): the label word that appears first in the text, or None."""
    low, best = s.lower(), None
    for lab in LABELS:
        j = low.find(lab)
        if j >= 0 and (best is None or j < best[0]):
            best = (j, lab)
    return best[1] if best else None


def clean(t):
    return " ".join(t.split())


# ----------------------------------------------------------------------------------- data
tw = load_dataset("cardiffnlp/tweet_eval", "sentiment")
rng = random.Random(0)
by = {c: [i for i, l in enumerate(tw["test"]["label"]) if l == c] for c in range(3)}
n_per = 20 if QUICK else 100
test_idx = sorted(sum((rng.sample(by[c], n_per) for c in range(3)), []))
TEST = [(clean(tw["test"][i]["text"]), tw["test"][i]["label"]) for i in test_idx]
pool = [(clean(r["text"]), r["label"]) for r in tw["train"] if len(r["text"]) <= 160]
GOLD = torch.tensor([y for _, y in TEST])
log(f"tweet_eval sentiment: {len(TEST)} test tweets ({n_per} per class, seed 0); demo pool {len(pool)} train tweets of <= 160 characters")


def acc_of(scores):
    pred = scores.argmax(1)
    return float((pred == GOLD).float().mean()), [int((pred == c).sum()) for c in range(3)], pred


def demo_block(demos, fmt):
    f = FORMATS[fmt]
    return "".join(f[0].format(t=t, l=LABELS[y]) for t, y in demos)


# format: (demonstration, query, continuation prefix)
FORMATS = {
    "book": ("Text: {t}\nThe polarity of the text is {l}\n\n", "Text: {z}\nThe polarity of the text is", " "),
    "input-output": ("Input: {t}\nOutput: {l}\n\n", "Input: {z}\nOutput:", " "),
    "code-style": ("[Text] = [{t}]\n[Polarity] = [{l}]\n\n", "[Text] = [{z}]\n[Polarity] = [", ""),
    "arrow": ("{t} → {l}\n", "{z} →", " "),
}


def kshot_prompts(demos, fmt="book"):
    f = FORMATS[fmt]
    head = INSTR + "\n\n" + demo_block(demos, fmt)
    return [head + f[1].format(z=z) for z, _ in TEST], [f[2] + l for l in LABELS]


def run_scores(tok, model, prompts, conts):
    s = score(tok, model, prompts, conts)
    a, dist, pred = acc_of(s)
    return a, dist, pred


def early_sections():
    """Sections 7 and 1-5. Skipped with --gsm-only, which reruns section 6 into the existing JSON."""
    global FIXED4
    # ----------------------------------------------------------------------------------- 7. token counts and chat templates (tokenizer only)
    tq = AutoTokenizer.from_pretrained(BASE)
    SYS = "You are a helpful assistant, and are great at grammar correction."
    TASK = "You will be provided with a sentence in English. The task is to output the correct sentence."
    DEMOS_GC = [("There is many reasons to celebrate.", "There are many reasons to celebrate."),
                ("Me and my friend goes to the gym every day.", "My friend and I go to the gym every day.")]
    USER = "She don't like going to the park."
    fields = {"system": SYS}
    for j, (i_, o_) in enumerate(DEMOS_GC):
        fields[f"demo{j + 1}"] = f"{TASK}\nInput: {i_}\nOutput: {o_}"
    fields["user"] = f"{TASK}\nInput: {USER}\nOutput:"
    RES["p100_tokens"] = {k: len(ids(tq, v)) for k, v in fields.items()}
    log("\n== 7. Token counts, p. 100 prompts (Qwen3 tokenizer) ==")
    log(json.dumps(RES["p100_tokens"]))
    msgs = [{"role": "system", "content": SYS}]
    for i_, o_ in DEMOS_GC:
        msgs += [{"role": "user", "content": f"{TASK}\nInput: {i_}"}, {"role": "assistant", "content": f"Output: {o_}"}]
    msgs.append({"role": "user", "content": f"{TASK}\nInput: {USER}"})
    tpost = AutoTokenizer.from_pretrained(POST)
    RES["chat"] = {"messages": msgs,
                   "qwen3_nothink": tpost.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False),
                   "qwen3_think": tpost.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)}
    log(RES["chat"]["qwen3_nothink"])

    # ----------------------------------------------------------------------------------- 1. the book's sentence, float32
    log("\n== 1. The book's sentence (p. 106-108), float32 ==")
    book = {}
    P_CLOZE = f"{INSTR}\n\nText:\n{BOOK_TEXT}\n\nThe polarity of the text is"
    P_FREE = f"{INSTR}\n\nText:\n{BOOK_TEXT}\n\n"
    P_JUST = f"{INSTR}\n\nText:\n{BOOK_TEXT}\n\nWhat is the polarity of the text?\nJust answer: positive, negative, or neutral.\n\n"
    for name in (SMALL, BASE, POST):
        tok, model = load(name, torch.float32)
        with torch.no_grad():
            x = torch.tensor([ids(tok, P_CLOZE)], device=DEV)
            lp = torch.log_softmax(model(x).logits[0, -1].float(), -1)
        top = torch.topk(lp, 12)
        lab = score(tok, model, [P_CLOZE], [" " + l for l in LABELS])[0]
        pr = lab.exp()
        rec = {"top": [[tok.decode([int(i)]), float(math.exp(v))] for v, i in zip(top.values.tolist(), top.indices.tolist())],
               "labels": {l: float(pr[j]) for j, l in enumerate(LABELS)},
               "label_mass": float(pr.sum()),
               "free": generate(tok, model, [P_FREE], 40)[0], "just": generate(tok, model, [P_JUST], 12)[0],
               "cloze_free": generate(tok, model, [P_CLOZE], 8)[0]}
        book[name] = rec
        log(name)
        log("  top next tokens:", ", ".join(f"{t!r} {p:.4f}" for t, p in rec["top"]))
        log("  Pr(label word):", {l: round(v, 5) for l, v in rec["labels"].items()}, f"sum {rec['label_mass']:.4f}")
        log("  free p.106:", repr(rec["free"]))
        log("  just p.107:", repr(rec["just"]))
        log("  cloze, free continuation:", repr(rec["cloze_free"]))
        del model
        torch.cuda.empty_cache()
    RES["book_sentence"] = {"prompt_cloze": P_CLOZE, "prompt_free": P_FREE, "prompt_just": P_JUST, "models": book}

    # ----------------------------------------------------------------------------------- 2-5 per model
    KS = [0, 1, 2, 4, 8, 16]
    DRAWS = 3 if QUICK else 8
    drng = random.Random(1)
    demo_sets = {k: [drng.sample(pool, k) for _ in range(DRAWS)] for k in KS if k > 0}
    RES["demo_sets"] = {str(k): [[[t, y] for t, y in d] for d in v] for k, v in demo_sets.items()}
    # The order and format experiments use the first 4-demonstration set (in draw order) that has all three labels.
    FIXED4 = next(d for d in demo_sets[4] if len({y for _, y in d}) == 3)
    RES["fixed4_draw"] = demo_sets[4].index(FIXED4)
    RES["fixed4"] = [[t, LABELS[y]] for t, y in FIXED4]

    MATH = "12 5 → (12+5)/(12×5) = 0.283\n3 1 → (3+1)/(3×1) = 1.33\n-9 4 → (-9+4)/(-9×4) = 0.138\n15 15 → (15+15)/(15×15) = 0.133\n19 73 →"
    WORDS = "现在 → now\n来 → come\n去 → go\n男孩 → boy\n女孩 →"
    MMLU = ("(Z,*) is a group with a*b = a+b+1 for all a, b in Z. The inverse of a is\n"
            "(A) 0\n(B) -2\n(C) a-2\n(D) (2+a)*-1\nAnswer:")

    per_model = {}
    for name in (BASE, POST):
        tok, model = load(name)
        R = {}
        log(f"\n== 2. Reading out the label, {name}, {len(TEST)} tweets ==")
        zs = [z for z, _ in TEST]
        ro = {}
        # free text + label mapping (p. 106)
        outs = generate(tok, model, [f"{INSTR}\n\nText:\n{z}\n\n" for z in zs], 40)
        m = [first_label(o) for o in outs]
        ro["free_mapping"] = {"acc": sum(mm == LABELS[y] for mm, (_, y) in zip(m, TEST)) / len(TEST),
                              "unmapped": sum(mm is None for mm in m) / len(TEST), "examples": outs[:6]}
        # cloze + argmax over Y (3.1)
        a, d, _ = run_scores(tok, model, [f"{INSTR}\n\nText:\n{z}\n\nThe polarity of the text is" for z in zs], [" " + l for l in LABELS])
        ro["cloze_argmax"] = {"acc": a, "dist": d}
        # cloze, free next words + mapping: how often the free continuation leaves Y
        outs = generate(tok, model, [f"{INSTR}\n\nText:\n{z}\n\nThe polarity of the text is" for z in zs], 4)
        m = [first_label(o.split(".")[0]) for o in outs]
        ro["cloze_free"] = {"acc": sum(mm == LABELS[y] for mm, (_, y) in zip(m, TEST)) / len(TEST),
                            "unmapped": sum(mm is None for mm in m) / len(TEST), "examples": outs[:6]}
        # "Just answer" (p. 107), free generation
        outs = generate(tok, model, [f"{INSTR}\n\nText:\n{z}\n\nWhat is the polarity of the text?\nJust answer: positive, negative, or neutral.\n\n" for z in zs], 6)
        first = [o.strip().split()[0].strip(".,!:").lower() if o.strip() else "" for o in outs]
        ro["just_answer"] = {"acc": sum(f == LABELS[y] for f, (_, y) in zip(first, TEST)) / len(TEST),
                             "outside": sum(f not in LABELS for f in first) / len(TEST), "examples": outs[:6]}
        # detailed definitions (p. 108) + the cloze readout
        a, d, _ = run_scores(tok, model, [f"{DETAILED}\n\nText:\n{z}\n\nThe polarity of the text is" for z in zs], [" " + l for l in LABELS])
        ro["detailed_argmax"] = {"acc": a, "dist": d}
        if name == POST:     # the same question through the model's own chat template
            chats = [tok.apply_chat_template([{"role": "user", "content": f"{INSTR}\n\nText:\n{z}\n\nWhat is the polarity of the text?\nJust answer: positive, negative, or neutral."}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False) for z in zs]
            outs = generate(tok, model, chats, 6)
            first = [o.strip().split()[0].strip(".,!:").lower() if o.strip() else "" for o in outs]
            ro["chat_just_answer"] = {"acc": sum(f == LABELS[y] for f, (_, y) in zip(first, TEST)) / len(TEST),
                                      "outside": sum(f not in LABELS for f in first) / len(TEST), "examples": outs[:6]}
        for k, v in ro.items():
            log(f"  {k:18s} acc {v['acc']:.3f}" + (f"  unmapped {v['unmapped']:.3f}" if "unmapped" in v else "")
                + (f"  outside Y {v['outside']:.3f}" if "outside" in v else "") + (f"  predicted (neg, neu, pos) {v['dist']}" if "dist" in v else ""))
        R["readout"] = ro

        log(f"\n== 3. Accuracy against k, {name} ({DRAWS} demo sets per k) ==")
        ks = {}
        preds = {}
        for k in KS:
            sets = [[]] if k == 0 else demo_sets[k]
            accs, dists = [], []
            for j, dset in enumerate(sets):
                p, c = kshot_prompts(dset)
                a, d, pr = run_scores(tok, model, p, c)
                accs.append(a)
                dists.append(d)
                preds[(k, j)] = pr
            mean = sum(accs) / len(accs)
            sd = (sum((a - mean) ** 2 for a in accs) / max(1, len(accs) - 1)) ** 0.5
            ks[str(k)] = {"acc": accs, "dist": dists, "mean": mean, "sd": sd}
            log(f"  k={k:2d}  mean {mean:.3f}  sd {sd:.3f}  min {min(accs):.3f}  max {max(accs):.3f}   " + " ".join(f"{a:.3f}" for a in accs))
        # paired standard error of (k = 16 mean) - (k = 0): per test tweet, average correctness over the 8 sets
        c0 = (preds[(0, 0)] == GOLD).float()
        ck = torch.stack([(preds[(16, j)] == GOLD).float() for j in range(DRAWS)]).mean(0)
        diff = ck - c0
        R["k16_minus_k0"] = {"mean": float(diff.mean()), "se": float(diff.std() / math.sqrt(len(diff)))}
        log(f"  k=16 (mean over sets) - k=0: {diff.mean():+.3f} +- {diff.std() / math.sqrt(len(diff)):.3f} (paired s.e. over tweets)")
        R["kshot"] = ks

        log(f"\n== 4. One set of 4 demonstrations, 24 orders and 4 formats, {name} ==")
        lab4 = [LABELS[y] for _, y in FIXED4]
        orders = []
        for perm in itertools.permutations(range(4)):
            p, c = kshot_prompts([FIXED4[i] for i in perm])
            a, d, _ = run_scores(tok, model, p, c)
            orders.append({"perm": list(perm), "labels": [lab4[i] for i in perm], "acc": a, "dist": d})
        accs = [o["acc"] for o in orders]
        log(f"  orders: min {min(accs):.3f}  max {max(accs):.3f}  mean {sum(accs) / 24:.3f}")
        for o in sorted(orders, key=lambda o: o["acc"]):
            log(f"    {o['perm']} {'/'.join(o['labels'])}: {o['acc']:.3f}  predicted {o['dist']}")
        fm = {}
        for fmt in FORMATS:
            p, c = kshot_prompts(FIXED4, fmt)
            a, d, _ = run_scores(tok, model, p, c)
            fm[fmt] = {"acc": a, "dist": d}
            log(f"  format {fmt:13s} acc {a:.3f}  predicted {d}")
        R["orders"], R["formats"] = orders, fm

        log(f"\n== 5. The book's other prompts, {name} ==")
        R["book_math"] = generate(tok, model, [MATH], 30, stop="\n")[0]
        R["book_words"] = generate(tok, model, [WORDS], 8, stop="\n")[0]
        lp = score(tok, model, [MMLU], [" A", " B", " C", " D"])[0]
        R["mmlu"] = {l: float(v) for l, v in zip("ABCD", torch.softmax(lp, 0).tolist())}
        log("  19 73 →", repr(R["book_math"]))
        log("  女孩 →", repr(R["book_words"]))
        log("  MMLU letter probabilities:", {k: round(v, 3) for k, v in R["mmlu"].items()})
        per_model[name] = R
        del model
        torch.cuda.empty_cache()
        log(f"  [{time.time() - T0:.0f} s]")
    RES["models"] = per_model


if GSM_ONLY:
    RES.update({k: v for k, v in json.loads((HERE / "ch03a-prompting.json").read_text()).items() if k not in ("gsm8k", "gsm8k_head", "seconds", "versions")})
else:
    early_sections()

# ----------------------------------------------------------------------------------- 6. GSM8K with and without the calculator
gsm = load_dataset("openai/gsm8k", "main")
demo_q = [r for r in gsm["train"] if r["question"].startswith("Jerry’s two daughters") or r["question"].startswith("Mary bought six apples")]
demo_q.sort(key=lambda r: 0 if r["question"].startswith("Jerry") else 1)
HEAD = "".join(f"Q: {r['question']}\nA: {r['answer']}\n\n" for r in demo_q)
N_GSM = 40 if QUICK else 400
probs = list(gsm["test"])[:N_GSM]
FINAL = re.compile(r"####\s*(-?[\d,]*\.?\d+)")
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def calc(expr):
    """The calculator: evaluate + - * / and brackets on numbers by walking the syntax tree; None otherwise."""
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        raise ValueError(ast.dump(n))
    try:
        v = ev(ast.parse(expr.replace("×", "*").replace(",", "").strip(), mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None
    return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.4f}".rstrip("0").rstrip(".")


class Stopper(StoppingCriteria):
    """Stop a row when its text ends inside an open <<...= (a calculation to fill in) or when its answer is done.

    tails[r] is the text that row had generated before this round, so an annotation opened in an earlier
    round is still seen as open."""

    def __init__(self, tok, start, tails):
        self.tok, self.start, self.tails = tok, start, tails

    def __call__(self, input_ids, scores, **kw):
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for r in range(input_ids.shape[0]):
            s = self.tails[r] + self.tok.decode(input_ids[r, self.start:], skip_special_tokens=True)
            if (s.endswith("=") and s.rfind("<<") > s.rfind(">>")) or (FINAL.search(s) and s.endswith("\n")) or "\n\nQ:" in s:
                done[r] = True
        return done


@torch.no_grad()
def solve(tok, model, use_calc, budget=320, bs=25):
    texts = [""] * len(probs)
    active = list(range(len(probs)))
    rounds = 0
    used = [0] * len(probs)
    while active:
        rounds += 1
        nxt = []
        for k in range(0, len(active), bs):
            grp = active[k:k + bs]
            prompts = [HEAD + f"Q: {probs[i]['question']}\nA:" + texts[i] for i in grp]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
            room = max(1, min(budget - used[i] for i in grp))
            st = Stopper(tok, enc.input_ids.shape[1], [texts[i] for i in grp])
            g = model.generate(**enc, max_new_tokens=room, do_sample=False, pad_token_id=tok.pad_token_id,
                               stopping_criteria=StoppingCriteriaList([st]))
            for r, i in enumerate(grp):
                new = g[r, enc.input_ids.shape[1]:]
                new = new[new != tok.pad_token_id]
                used[i] += len(new)
                s = tok.decode(new, skip_special_tokens=True)
                texts[i] += s
                t = texts[i]
                if len(new) == 0 or (len(new) < room and not (t.endswith("=") and t.rfind("<<") > t.rfind(">>"))
                                     and not (FINAL.search(t) and t.endswith("\n")) and "\n\nQ:" not in t):
                    continue     # ended on end-of-text: finished
                if "\n\nQ:" in t:
                    texts[i] = t[:t.index("\n\nQ:")]
                    continue
                if FINAL.search(t) and t.endswith("\n"):
                    continue
                if used[i] >= budget:
                    continue
                if t.endswith("=") and t.rfind("<<") > t.rfind(">>"):
                    if use_calc:
                        v = calc(t[t.rfind("<<") + 2:-1])
                        if v is not None:
                            texts[i] += v + ">>"
                    nxt.append(i)
                    continue
                nxt.append(i)    # stopped for another reason (rare): keep going
        active = nxt
        if rounds > 30:
            break
    return texts


NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def extract(t):
    """The final answer: after '####' if the model used the demonstrations' format, else after 'answer is',
    else the last number in the text."""
    m = FINAL.search(t)
    if m:
        return m.group(1)
    m = re.search(r"answer is\s*\$?(-?[\d,]*\.?\d+)", t)
    if m:
        return m.group(1)
    nums = NUM.findall(t)
    return nums[-1] if nums else None


def grade(texts):
    out = []
    for t, r in zip(texts, probs):
        gold = float(r["answer"].split("####")[-1].strip().replace(",", ""))
        a = extract(t)
        try:
            out.append(a is not None and abs(float(a.replace(",", "").rstrip(".")) - gold) < 1e-6)
        except ValueError:
            out.append(False)
    return out


def wrong_value(e, v):
    """True when <<e=v>> has a value that differs from the expression (v may be a chain; its last link counts)."""
    c, w = calc(e), calc(v.split("=")[-1])
    return c is not None and (w is None or abs(float(c) - float(w)) > 1e-3 * max(1.0, abs(float(c))))


def annotations(texts):
    """Every <<expr=value>> the model wrote, and how many have a value that is not the expression's."""
    n = wrong = 0
    for t in texts:
        for e, v in re.findall(r"<<([^<>=]+)=([^<>]*)>>", t):
            c = calc(e)
            if c is None:
                continue
            n += 1
            w = calc(v.split("=")[-1])        # the written value: the last link of a chain such as 1/2*2/3=1/3
            if w is None or abs(float(c) - float(w)) > 1e-3 * max(1.0, abs(float(c))):
                wrong += 1
    return n, wrong


log(f"\n== 6. GSM8K, first {N_GSM} test problems, the book's two demonstrations, greedy ==")
gres = {}
for name in (SMALL, BASE):
    tok, model = load(name)
    off = solve(tok, model, False)
    on = solve(tok, model, True)
    go, gn = grade(off), grade(on)
    fixed = sum((not a) and b for a, b in zip(go, gn))
    broken = sum(a and (not b) for a, b in zip(go, gn))
    d = [int(b) - int(a) for a, b in zip(go, gn)]
    md = sum(d) / len(d)
    se = (sum((x - md) ** 2 for x in d) / (len(d) - 1)) ** 0.5 / math.sqrt(len(d))
    na, wa = annotations(off)
    ex = None
    for t_off, t_on in zip(off, on):
        hits = [(e, v) for e, v in re.findall(r"<<([^<>=]+)=([^<>]*)>>", t_off)
                if wrong_value(e, v)]
        if hits and ex is None:
            ex = {"off": t_off, "on": t_on, "wrong": hits[0], "right": calc(hits[0][0])}
    # A flip is a problem graded differently with the calculator on. It is "caused by a correction" when the
    # calculator-off solution contains an annotation with a wrong value; otherwise the two runs parted for another
    # reason (the text after an injected value is tokenized afresh, so even an identical value can change what follows).
    flips = [{"q": probs[i]["question"], "gold": probs[i]["answer"].split("####")[-1].strip(), "off": off[i], "on": on[i],
              "fixed": gn[i], "off_wrong": sum(wrong_value(e, v) for e, v in re.findall(r"<<([^<>=]+)=([^<>]*)>>", off[i]))}
             for i in range(N_GSM) if go[i] != gn[i]]
    fx_w = sum(1 for f in flips if f["fixed"] and f["off_wrong"]); br_w = sum(1 for f in flips if not f["fixed"] and f["off_wrong"])
    solved_wrong = sum(1 for i in range(N_GSM) if any(wrong_value(e, v) for e, v in re.findall(r"<<([^<>=]+)=([^<>]*)>>", off[i])))
    gres[name] = {"n": N_GSM, "acc_off": sum(go) / N_GSM, "acc_on": sum(gn) / N_GSM, "fixed": fixed, "broken": broken,
                  "diff": md, "diff_se": se, "annotations": na, "wrong_annotations": wa,
                  "no_final": sum(FINAL.search(t) is None for t in off), "with_annotation": sum("<<" in t for t in off),
                  "example": ex, "flips": flips, "fixed_with_wrong_value": fx_w, "broken_with_wrong_value": br_w,
                  "solutions_with_wrong_value": solved_wrong, "first_off": off[0], "first_on": on[0],
                  "correct_off": [int(x) for x in go], "correct_on": [int(x) for x in gn]}
    log(f"  {name}: calculator off {sum(go)}/{N_GSM} = {sum(go) / N_GSM:.3f}; on {sum(gn)}/{N_GSM} = {sum(gn) / N_GSM:.3f}; "
        f"fixed {fixed}, broken {broken}; paired difference {md:+.3f} +- {se:.3f}")
    log(f"     annotations written with the calculator off: {na} (in {gres[name]['with_annotation']} of {N_GSM} solutions), of which {wa} have a wrong value")
    log(f"     of the {fixed} fixed, {fx_w} had a wrong value in the calculator-off solution; of the {broken} broken, {br_w}")
    log(f"     calculator-off solutions with at least one wrong value: {solved_wrong}")
    log(f"     solutions without the demonstrations' '####' line: {gres[name]['no_final']} (graded by 'answer is', else the last number)")
    if ex:
        log(f"     example wrong annotation: <<{ex['wrong'][0]}={ex['wrong'][1]}>>, calculator gives {ex['right']}")
    del model
    torch.cuda.empty_cache()
    log(f"  [{time.time() - T0:.0f} s]")
RES["gsm8k"] = gres
RES["gsm8k_head"] = HEAD

RES["seconds"] = time.time() - T0
RES["versions"] = {"torch": torch.__version__, "transformers": __import__("transformers").__version__,
                   "gpu": torch.cuda.get_device_name(0)}
(HERE / ("ch03a-prompting-quick.json" if QUICK else "ch03a-prompting.json")).write_text(json.dumps(RES, indent=1, ensure_ascii=False))
log(f"\ndone in {time.time() - T0:.0f} s; {RES['versions']}")
