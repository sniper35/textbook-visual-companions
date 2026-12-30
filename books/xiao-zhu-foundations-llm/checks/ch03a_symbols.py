#!/usr/bin/env python3
"""Section 3.1.2, a supplement to ch03a_prompting.py: in-context learning on a task the model cannot already know.

The tweet sentiment task of ch03a_prompting.py is one the models have seen in pre-training, and the
demonstrations add nothing measurable to it. Here the same 300 tweets get label words with no meaning:
negative -> foo, neutral -> bar, positive -> baz. The instruction names the three words but not which is
which, so without demonstrations the best a model can do is chance (1/3), and anything above that has
been learned from the demonstrations in the prompt. The matched control uses the same layout with the
real label words.

Also: for the "Just answer" prompt of p. 107, the accuracy after label mapping (ch03a_prompting.py
records only whether the reply starts with a label word).

    CUDA_VISIBLE_DEVICES=3 uv run --no-project --with torch --with transformers --with datasets \
        python ch03a_symbols.py > ch03a-symbols-2026-11-29.txt          # writes ch03a-symbols.json
Same test tweets (seed 0) and the same demonstration draws (seed 1) as ch03a_prompting.py.
"""
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

QUICK = "--quick" in sys.argv
HERE = Path(__file__).resolve().parent
DEV = "cuda"
T0 = time.time()
BASE, POST = "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-1.7B"
LABELS = ["negative", "neutral", "positive"]
SYMBOLS = ["foo", "bar", "baz"]
INSTR = "Analyze the polarity of the following text and classify it as positive, negative, or neutral."


def log(*a):
    print(*a, flush=True)


def clean(t):
    return " ".join(t.split())


tw = load_dataset("cardiffnlp/tweet_eval", "sentiment")
rng = random.Random(0)
by = {c: [i for i, l in enumerate(tw["test"]["label"]) if l == c] for c in range(3)}
n_per = 20 if QUICK else 100
test_idx = sorted(sum((rng.sample(by[c], n_per) for c in range(3)), []))
TEST = [(clean(tw["test"][i]["text"]), tw["test"][i]["label"]) for i in test_idx]
pool = [(clean(r["text"]), r["label"]) for r in tw["train"] if len(r["text"]) <= 160]
GOLD = torch.tensor([y for _, y in TEST])
KS = [0, 1, 2, 4, 8, 16]
DRAWS = 3 if QUICK else 8
drng = random.Random(1)
demo_sets = {k: [drng.sample(pool, k) for _ in range(DRAWS)] for k in KS if k > 0}   # identical to ch03a_prompting.py


def ids(tok, s):
    return tok(s, add_special_tokens=False).input_ids


@torch.no_grad()
def next_logp(tok, model, prompts, cand, max_tokens=6000):
    """log Pr(first token of each candidate | prompt); every candidate here is one token (checked)."""
    C = [ids(tok, c) for c in cand]
    assert all(len(c) == 1 for c in C), C
    P = [ids(tok, p) for p in prompts]
    out = torch.empty(len(P), len(C))
    order = sorted(range(len(P)), key=lambda i: len(P[i]))
    i = 0
    while i < len(order):
        per = max(1, max_tokens // (len(P[order[i]]) + 1))
        grp = order[i:i + per]
        L = max(len(P[g]) for g in grp)
        x = torch.full((len(grp), L), tok.pad_token_id)
        m = torch.zeros((len(grp), L), dtype=torch.long)
        for r, g in enumerate(grp):
            x[r, :len(P[g])] = torch.tensor(P[g])
            m[r, :len(P[g])] = 1
        h = model.model(input_ids=x.to(DEV), attention_mask=m.to(DEV), position_ids=torch.arange(L).expand(len(grp), L).to(DEV)).last_hidden_state
        last = torch.tensor([len(P[g]) - 1 for g in grp], device=DEV)
        lp = torch.log_softmax(model.lm_head(h[torch.arange(len(grp), device=DEV), last]).float(), -1)
        out[grp] = lp[:, [c[0] for c in C]].cpu()
        i += len(grp)
    return out


def prompts_for(demos, words):
    head = f"Classify each text as {words[0]}, {words[1]}, or {words[2]}.\n\n" if words is SYMBOLS else \
        "Classify each text as negative, neutral, or positive.\n\n"
    head += "".join(f"Text: {t}\nLabel: {words[y]}\n\n" for t, y in demos)
    return [head + f"Text: {z}\nLabel:" for z, _ in TEST]


def first_label(s):
    low, best = s.lower(), None
    for lab in LABELS:
        j = low.find(lab)
        if j >= 0 and (best is None or j < best[0]):
            best = (j, lab)
    return best[1] if best else None


RES = {"quick": QUICK, "symbols": dict(zip(LABELS, SYMBOLS)), "models": {}}
for name in (BASE, POST):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(DEV).eval()
    R = {}
    for tag, words in (("symbols", SYMBOLS), ("words", LABELS)):
        log(f"\n== {name}: label words {words}, {len(TEST)} tweets, {DRAWS} demonstration sets per k ==")
        ks, per_tweet = {}, {}
        for k in KS:
            sets = [[]] if k == 0 else demo_sets[k]
            accs = []
            for j, d in enumerate(sets):
                pred = next_logp(tok, model, prompts_for(d, words), [" " + w for w in words]).argmax(1)
                accs.append(float((pred == GOLD).float().mean()))
                per_tweet[(k, j)] = (pred == GOLD).float()
            mean = sum(accs) / len(accs)
            ks[str(k)] = {"acc": accs, "mean": mean}
            log(f"  k={k:2d}  mean {mean:.3f}  min {min(accs):.3f}  max {max(accs):.3f}   " + " ".join(f"{a:.3f}" for a in accs))
        c0 = per_tweet[(0, 0)]
        c16 = torch.stack([per_tweet[(16, j)] for j in range(DRAWS)]).mean(0)
        d = c16 - c0
        ks["k16_minus_k0"] = {"mean": float(d.mean()), "se": float(d.std() / math.sqrt(len(d)))}
        log(f"  k=16 (mean over sets) - k=0: {d.mean():+.3f} +- {d.std() / math.sqrt(len(d)):.3f} (paired s.e. over tweets)")
        R[tag] = ks
    # "Just answer" (p. 107): label mapping on the free reply, raw text, as in ch03a_prompting.py
    P = [f"{INSTR}\n\nText:\n{z}\n\nWhat is the polarity of the text?\nJust answer: positive, negative, or neutral.\n\n" for z, _ in TEST]
    outs = []
    with torch.no_grad():
        for b in range(0, len(P), 16):
            enc = tok(P[b:b + 16], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
            g = model.generate(**enc, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id)
            outs += [tok.decode(r[enc.input_ids.shape[1]:], skip_special_tokens=True) for r in g]
    m = [first_label(o) for o in outs]
    R["just_answer_mapped"] = {"acc": sum(mm == LABELS[y] for mm, (_, y) in zip(m, TEST)) / len(TEST),
                               "unmapped": sum(mm is None for mm in m) / len(TEST), "examples": outs[:8]}
    log(f"  'Just answer' + label mapping: acc {R['just_answer_mapped']['acc']:.3f}, no label word {R['just_answer_mapped']['unmapped']:.3f}")
    for o in outs[:4]:
        log("    " + repr(o))
    RES["models"][name] = R
    del model
    torch.cuda.empty_cache()
    log(f"  [{time.time() - T0:.0f} s]")
RES["seconds"] = time.time() - T0
(HERE / ("ch03a-symbols-quick.json" if QUICK else "ch03a-symbols.json")).write_text(json.dumps(RES, indent=1, ensure_ascii=False))
log(f"done in {time.time() - T0:.0f} s")
