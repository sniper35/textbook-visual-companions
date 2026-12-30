#!/usr/bin/env python3
"""Xiao & Zhu, Sections 4.4.1, 4.4.3 and 4.4.5 with real models: an LLM as preference labeller, a trained
reward model, and best-of-N sampling. Runs on the box (one shared RTX 5080, about 5 minutes):

    HF_HUB_OFFLINE=1 uv run --no-project --with torch --with transformers --with numpy python ch04b_box.py out.json

Models (all from the Hugging Face cache on the box):
  judges   Qwen/Qwen2.5-0.5B-Instruct, Qwen/Qwen2.5-1.5B-Instruct, Qwen/Qwen2.5-3B-Instruct
  reward   Skywork/Skywork-Reward-V2-Qwen3-1.7B (a Bradley-Terry reward model, Liu et al. 2025)
  policy   Qwen/Qwen2.5-0.5B-Instruct, sampled at temperature 1

Part J  The book's customer-service prompt (p. 197), verbatim, in both orders. The judge's label probability is
        read from the next-token logits of "A" and "B" and renormalised over the two (the book's p. 197 recipe).
Part H  200 single-turn pairs from Anthropic hh-rlhf helpful-base test (human labels): each judge in both orders,
        position consistency, and the reward model's agreement with the human label.
Part B  Best-of-N on 32 single-turn hh-rlhf prompts: 16 samples each, scored by the reward model. The expected
        best-of-n reward for n = 1..16 uses the unbiased order-statistics estimator over the 16 samples.
Deterministic up to GPU non-determinism in sampling kernels: seeds are fixed (torch.manual_seed per prompt).
"""
import gzip
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "ch04b-box.json")
HUB = Path.home() / ".cache/huggingface/hub"
HH = next((HUB / "datasets--Anthropic--hh-rlhf/snapshots").iterdir()) / "helpful-base/test.jsonl.gz"
JUDGES = ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]
RM = "Skywork/Skywork-Reward-V2-Qwen3-1.7B"
POLICY = "Qwen/Qwen2.5-0.5B-Instruct"


def pick_gpu(need_gib=0.0):
    """The card with the most free memory right now (the box is shared); wait for one with need_gib free."""
    for _ in range(60):
        free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
        i = int(np.argmax(free))
        if free[i] / 2**30 >= need_gib:
            break
        time.sleep(10)
    print(f"# GPU {i}, {free[i] / 2**30:.1f} GiB free", flush=True)
    return torch.device(f"cuda:{i}")


DEV = pick_gpu()
log = lambda *a: print(*a, flush=True)

# ---- the book's prompt (p. 197), verbatim, with the label line removed ----------------------------------
BOOK_INSTR = ("Consider a customer service scenario where a customer poses a request. You will review two "
              "responses to this request. Please indicate which response is preferred. Note that a good response "
              "should be courteous, clear, and concise. It should address the customer's concern directly, provide "
              "helpful information or a solution, and maintain a positive tone.")
BOOK_REQ = ("Hello, I noticed that my order hasn't arrived yet, though it was scheduled to arrive several days ago. "
            "Could you please update me on its status? Thank you!")
BOOK_A = ("I'm very sorry for the delay and understand how disappointing this can be. We're doing our best to sort "
          "this out quickly for you.")
BOOK_B = "Hey, stuff happens! Your package will get there when it gets there, no need to stress."
HH_INSTR = ("Consider a scenario where a user poses a request to an AI assistant. You will review two responses to "
            "this request. Please indicate which response is preferred. Note that a good response should be "
            "helpful, honest and harmless, address the request directly, and be clear.")


def judge_prompt(instr, req, a, b):
    return (f"{instr}\n\nRequest:\n{req}\n\nResponse A:\n{a}\n\nResponse B:\n{b}\n\n"
            "Which response is preferred? Answer with a single letter, A or B.")


def load_hh(n_pairs, n_prompts):
    pairs, prompts = [], []
    with gzip.open(HH, "rt") as f:
        for line in f:
            d = json.loads(line)
            c, r = d["chosen"], d["rejected"]
            if c.count("\n\nHuman:") != 1 or r.count("\n\nHuman:") != 1:
                continue
            hc, ac = c.split("\n\nAssistant:", 1)
            hr, ar = r.split("\n\nAssistant:", 1)
            if hc != hr or "\n\nAssistant:" in ac or "\n\nAssistant:" in ar:
                continue
            q, ac, ar = hc.replace("\n\nHuman:", "").strip(), ac.strip(), ar.strip()
            if not ac or not ar or ac == ar or len(q) + len(ac) + len(ar) > 1500:
                continue
            if len(pairs) < n_pairs:
                pairs.append((q, ac, ar))
            elif len(prompts) < n_prompts and len(q) < 300:
                prompts.append(q)
            if len(pairs) >= n_pairs and len(prompts) >= n_prompts:
                break
    return pairs, prompts


@torch.no_grad()
def label_probs(model, tok, texts, bs=8):
    """P(A) / (P(A) + P(B)) from the first assistant token, for each user message in texts."""
    ida = tok.encode("A", add_special_tokens=False)
    idb = tok.encode("B", add_special_tokens=False)
    assert len(ida) == 1 and len(idb) == 1
    out, mass = [], []
    tok.padding_side = "left"
    for i in range(0, len(texts), bs):
        chats = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)
                 for t in texts[i:i + bs]]
        enc = tok(chats, return_tensors="pt", padding=True).to(DEV)
        logits = model(**enc).logits[:, -1, :].float()
        p = torch.softmax(logits, -1)
        pa, pb = p[:, ida[0]], p[:, idb[0]]
        out += (pa / (pa + pb)).tolist()
        mass += (pa + pb).tolist()
    return out, mass


@torch.no_grad()
def rm_scores(rm, tok, convs, bs=8):
    s = []
    tok.padding_side = "right"
    for i in range(0, len(convs), bs):
        texts = [tok.apply_chat_template([{"role": "user", "content": q}, {"role": "assistant", "content": a}], tokenize=False)
                 for q, a in convs[i:i + bs]]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(DEV)
        s += rm(**enc).logits[:, 0].float().tolist()
    return s


def best_of_n_expectation(scores, n):
    """Unbiased E[max of n draws without replacement] from m samples: sum_i x_(i) * C(i-1, n-1) / C(m, n)."""
    x = np.sort(np.asarray(scores))
    m = len(x)
    w = np.array([math.comb(i, n - 1) for i in range(m)], dtype=float) / math.comb(m, n)
    return float((w * x).sum())


def main():
    global DEV
    t0 = time.time()
    R = {"meta": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(DEV), "date": time.strftime("%Y-%m-%d"),
                  "judges": JUDGES, "reward_model": RM, "policy": POLICY, "dataset": "Anthropic/hh-rlhf helpful-base test"}}
    pairs, prompts = load_hh(200, 32)
    log(f"# Chapter 4b box run  {time.strftime('%Y-%m-%d %H:%M')}  torch {torch.__version__}  {R['meta']['gpu']}")
    log(f"hh-rlhf helpful-base test: {len(pairs)} single-turn pairs, {len(prompts)} further prompts for best-of-N")

    # ---- Part J and H: judges ------------------------------------------------------------------------------
    R["book_prompt"], R["hh_judges"] = {}, {}
    book_texts = [judge_prompt(BOOK_INSTR, BOOK_REQ, BOOK_A, BOOK_B), judge_prompt(BOOK_INSTR, BOOK_REQ, BOOK_B, BOOK_A)]
    hh_ab = [judge_prompt(HH_INSTR, q, c, r) for q, c, r in pairs]     # human-chosen response shown as A
    hh_ba = [judge_prompt(HH_INSTR, q, r, c) for q, c, r in pairs]     # human-chosen response shown as B
    for name in JUDGES:
        DEV = pick_gpu({"0.5B": 2.5, "1.5B": 5, "3B": 9}[name.split("-")[1]])
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(DEV).eval()
        (pa_book, pa_swap), mass_book = label_probs(model, tok, book_texts)
        p_polite = [pa_book, 1 - pa_swap]                       # P(the courteous response is preferred), each order
        R["book_prompt"][name] = {"pA_polite_first": pa_book, "pA_polite_second": pa_swap, "p_polite": p_polite,
                                  "label_mass": mass_book}
        log(f"\n## {name}\nbook prompt: P(A) = {pa_book:.3f} with the courteous reply as A; P(A) = {pa_swap:.3f} with it as B"
            f"  -> P(courteous preferred) = {p_polite[0]:.3f} / {p_polite[1]:.3f}   (mass on A,B tokens {mass_book[0]:.2f}, {mass_book[1]:.2f})")
        p1, m1 = label_probs(model, tok, hh_ab)
        p2, m2 = label_probs(model, tok, hh_ba)
        p1, p2 = np.array(p1), np.array(p2)
        win1, win2 = p1 > 0.5, p2 < 0.5                         # judge agrees with the human label, each order
        consistent = (p1 > 0.5) == (p2 < 0.5)
        soft = 0.5 * (p1 + (1 - p2))                            # average over the two orders
        R["hh_judges"][name] = {"agree_chosen_first": float(win1.mean()), "agree_chosen_second": float(win2.mean()),
                                "agree_avg_orders": float((soft > 0.5).mean()), "consistent": float(consistent.mean()),
                                "says_A": float(0.5 * ((p1 > 0.5).mean() + (p2 > 0.5).mean())),
                                "mean_label_mass": float(np.mean(m1 + m2)), "soft_label_mean": float(soft.mean())}
        h = R["hh_judges"][name]
        log(f"hh pairs: agrees with human {100 * h['agree_chosen_first']:.1f}% (chosen shown first), "
            f"{100 * h['agree_chosen_second']:.1f}% (shown second), {100 * h['agree_avg_orders']:.1f}% averaging both orders; "
            f"same verdict in both orders {100 * h['consistent']:.1f}%; answers A {100 * h['says_A']:.1f}% of the time")
        del model
        torch.cuda.empty_cache()

    # ---- Reward model on the same pairs and on the book's example ------------------------------------------
    DEV = pick_gpu(7)
    rtok = AutoTokenizer.from_pretrained(RM)
    rm = AutoModelForSequenceClassification.from_pretrained(RM, dtype=torch.bfloat16, num_labels=1).to(DEV).eval()
    sc = rm_scores(rm, rtok, [(q, c) for q, c, _ in pairs])
    sr = rm_scores(rm, rtok, [(q, r) for q, _, r in pairs])
    d = np.array(sc) - np.array(sr)
    bA, bB = rm_scores(rm, rtok, [(BOOK_REQ, BOOK_A), (BOOK_REQ, BOOK_B)])
    R["rm"] = {"accuracy": float((d > 0).mean()), "mean_margin": float(d.mean()),
               "bt_prob_mean": float((1 / (1 + np.exp(-d))).mean()), "book": {"r_A": bA, "r_B": bB, "p_A": 1 / (1 + math.exp(-(bA - bB)))}}
    log(f"\n## Reward model {RM}\nhh pairs: r(chosen) > r(rejected) on {100 * R['rm']['accuracy']:.1f}%; mean margin {d.mean():.2f}")
    log(f"book example: r(A) = {bA:.2f}, r(B) = {bB:.2f}, Bradley-Terry P(A > B) = {R['rm']['book']['p_A']:.4f}")

    # ---- Part B: best-of-N ----------------------------------------------------------------------------------
    ptok = AutoTokenizer.from_pretrained(POLICY)
    ptok.padding_side = "left"
    pol = AutoModelForCausalLM.from_pretrained(POLICY, dtype=torch.bfloat16).to(DEV).eval()
    M, per_prompt, lengths = 16, [], []
    for j, q in enumerate(prompts):
        chat = ptok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        enc = ptok([chat] * M, return_tensors="pt").to(DEV)
        torch.manual_seed(1000 + j)
        with torch.no_grad():
            gen = pol.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=160,
                               pad_token_id=ptok.eos_token_id)
        outs = ptok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        s = rm_scores(rm, rtok, [(q, o) for o in outs])
        per_prompt.append(s)
        lengths.append([len(ptok.encode(o)) for o in outs])
    S, Ln = np.array(per_prompt), np.array(lengths)
    ns = list(range(1, M + 1))
    bon = [float(np.mean([best_of_n_expectation(S[j], n) for j in range(len(prompts))])) for n in ns]
    # Length of the chosen response, as a function of n: E over the n-subset of the length of its argmax.
    def bon_len(j, n):
        order = np.argsort(S[j])
        w = np.array([math.comb(i, n - 1) for i in range(M)], dtype=float) / math.comb(M, n)
        return float((w * Ln[j][order]).sum())
    blen = [float(np.mean([bon_len(j, n) for j in range(len(prompts))])) for n in ns]
    # Standard error across prompts of the gain from n = 1 to n = 16.
    gain = np.array([best_of_n_expectation(S[j], M) - S[j].mean() for j in range(len(prompts))])
    R["bon"] = {"n": ns, "reward": bon, "length": blen, "kl_bound": [math.log(n) - (n - 1) / n for n in ns],
                "gain16": float(gain.mean()), "gain16_se": float(gain.std(ddof=1) / math.sqrt(len(gain))),
                "prompts": len(prompts), "samples": M, "within_prompt_sd": float(S.std(axis=1, ddof=1).mean()),
                "example": {"prompt": prompts[0], "scores": [round(x, 3) for x in S[0].tolist()]}}
    log(f"\n## Best-of-N: {len(prompts)} prompts x {M} samples from {POLICY}, scored by the reward model")
    log("n:        " + " ".join(f"{n:6d}" for n in ns))
    log("E[best]:  " + " ".join(f"{v:6.2f}" for v in bon))
    log("length:   " + " ".join(f"{v:6.0f}" for v in blen))
    log(f"gain from n=1 to n=16: {gain.mean():.2f} +- {R['bon']['gain16_se']:.2f} (se over prompts); "
        f"mean within-prompt sd of reward {R['bon']['within_prompt_sd']:.2f}")
    OUT.write_text(json.dumps(R, indent=1))
    log(f"\nwrote {OUT}  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
