#!/usr/bin/env python3
"""Appendix A (Definitions): the definitions measured on real language models.

    uv run --no-project --with torch --with transformers --with numpy python checks/appA_models.py out.json

Run on the box (it has the three checkpoints cached), on the CPU in float32, so the numbers do not
depend on GPU kernels. Four measurements, each one a definition of the appendix:

  factor  eq. 167-168  one sentence under Qwen3-0.6B-Base: P(x_t | x_<t) for every token, the top
                       candidates at each position, log P(x), the NLL and the perplexity.
  kl      eq. 169      a post-trained policy (Qwen3-0.6B) against the checkpoint it started from
                       (Qwen3-0.6B-Base) as the reference: exact KL over the whole vocabulary at every
                       token of a sampled completion, and the one-sample estimates RLHF code uses.
  kd      eq. 172      teacher Qwen3-1.7B, student Qwen3-0.6B on one paragraph: hard-label NLL, the KD
                       loss over the vocabulary, the teacher's entropy and KL(teacher || student).
  icl     A.6          in-context learning: log P(correct answer) for 40 additions, zero-shot against
                       three-shot, paired over the same questions.
Everything is seeded; generation uses torch.manual_seed per sample.
"""
import json
import math
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)
torch.set_num_threads(8)
DEV = "cpu"
OUT = sys.argv[1] if len(sys.argv) > 1 else "appA-models.json"
R = {"meta": {"torch": torch.__version__, "date": time.strftime("%Y-%m-%d"), "device": DEV, "dtype": "float32"}}
log = lambda *a: print(*a, flush=True)


def load(name):
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(DEV).eval()
    log(f"loaded {name} in {time.time() - t0:.0f}s  vocab(logits)={model.config.vocab_size}")
    return tok, model


def logprobs(model, ids):
    """(L,) ids -> (L-1, V) log-probabilities of the next token at each position 1..L-1."""
    logits = model(ids[None]).logits[0].float()           # (L, V)
    return logits[:-1].log_softmax(-1)                     # row t predicts ids[t+1]


def show(tok, i):
    s = tok.decode([int(i)])
    return s.replace("\n", "\\n")


def main():
    log(f"# Appendix A measurements on real models  torch={torch.__version__}  {time.strftime('%Y-%m-%d %H:%M')}")

    # ------------------------------------------------------------ eq. 167-168 on one sentence
    tok, base = load("Qwen/Qwen3-0.6B-Base")
    R["meta"]["base_bos"] = tok.bos_token
    text = "The capital of France is Paris, and the capital of Italy is Rome."
    ids = tok(text, return_tensors="pt").input_ids[0]
    lp = logprobs(base, ids)                               # (L-1, V)
    tgt = ids[1:]
    tok_lp = lp.gather(-1, tgt[:, None]).squeeze(-1)       # (L-1,)
    rows = []
    for t in range(len(tgt)):
        top = lp[t].topk(5)
        rows.append({"tok": show(tok, tgt[t]), "p": round(float(tok_lp[t].exp()), 5), "logp": round(float(tok_lp[t]), 5),
                     "rank": int((lp[t] > tok_lp[t]).sum()) + 1,
                     "top": [[show(tok, i), round(float(v.exp()), 5)] for v, i in zip(top.values, top.indices)]})
    total = float(tok_lp.sum())
    R["factor"] = {"model": "Qwen/Qwen3-0.6B-Base", "text": text, "first": show(tok, ids[0]), "n_tokens": len(ids),
                   "rows": rows, "logp_total": total, "nll_mean": -total / len(tgt), "ppl": math.exp(-total / len(tgt)),
                   "p_total": math.exp(total)}
    # second route: torch's own cross-entropy on the shifted labels
    ce = torch.nn.functional.cross_entropy(base(ids[None]).logits[0, :-1].float(), tgt, reduction="sum")
    R["factor"]["residual_ce"] = abs(float(ce) + total)
    log(f"\n## eq. 167-168  '{text}'  ({len(ids)} tokens; no BOS token: the first token '{show(tok, ids[0])}' is context only)")
    for r in rows:
        log(f"  {r['tok']!r:>12}  p={r['p']:.4f}  log p={r['logp']:+.3f}  rank {r['rank']}   top: " + ", ".join(f"{a!r} {b:.3f}" for a, b in r["top"][:3]))
    log(f"log P(x | first token) = {total:.4f}   P = {math.exp(total):.3e}   NLL/token = {-total / len(tgt):.4f}   "
        f"perplexity = {math.exp(-total / len(tgt)):.3f}   |sum - F.cross_entropy| = {R['factor']['residual_ce']:.2e}")

    # ------------------------------------------------------------ eq. 169: policy against reference, token by token
    ptok, pol = load("Qwen/Qwen3-0.6B")
    assert ptok.get_vocab() == tok.get_vocab(), "policy and reference must share a tokenizer"
    prompt_msgs = [{"role": "user", "content": "Give me one tip for sleeping better. Answer in two sentences."}]
    prompt = ptok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p_ids = ptok(prompt, return_tensors="pt").input_ids[0]
    NS, MAXNEW = 16, 48
    samples = []
    for k in range(NS):
        torch.manual_seed(1000 + k)
        out = pol.generate(p_ids[None], do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=MAXNEW,
                           pad_token_id=ptok.eos_token_id)[0]
        ids_k = out
        lp_pol = logprobs(pol, ids_k)[len(p_ids) - 1:]     # rows predicting the completion tokens
        lp_ref = logprobs(base, ids_k)[len(p_ids) - 1:]
        y = ids_k[len(p_ids):]
        exact = (lp_pol.exp() * (lp_pol - lp_ref)).sum(-1)                   # KL(pi || pi_ref) at each position
        rev = (lp_ref.exp() * (lp_ref - lp_pol)).sum(-1)                      # KL(pi_ref || pi), for the asymmetry
        a = lp_pol.gather(-1, y[:, None]).squeeze(-1)
        b = lp_ref.gather(-1, y[:, None]).squeeze(-1)
        k1 = a - b                                                             # log pi - log pi_ref of the sampled token
        lr = b - a
        k3 = lr.exp() - 1 - lr                                                 # Schulman's k3, never negative
        samples.append({"tokens": [show(ptok, i) for i in y], "exact": exact.tolist(), "reverse": rev.tolist(),
                        "k1": k1.tolist(), "k3": k3.tolist(), "logp_pol": a.tolist(), "logp_ref": b.tolist(),
                        "text": ptok.decode(y, skip_special_tokens=True)})
    seq = lambda key: np.array([sum(s[key]) for s in samples])
    se = lambda v: float(v.std(ddof=1) / math.sqrt(len(v)))
    summ = {key: {"mean": float(seq(key).mean()), "se": se(seq(key))} for key in ("exact", "reverse", "k1", "k3")}
    tok_all = {key: np.concatenate([np.array(s[key]) for s in samples]) for key in ("exact", "k1", "k3")}
    R["kl"] = {"policy": "Qwen/Qwen3-0.6B", "reference": "Qwen/Qwen3-0.6B-Base", "prompt": prompt_msgs[0]["content"],
               "n_samples": NS, "max_new": MAXNEW, "sample0": samples[0], "seq": summ,
               "seq_values": {key: [round(float(v), 4) for v in seq(key)] for key in ("exact", "k1", "k3")},
               "per_token": {key: {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "min": float(v.min()), "max": float(v.max())}
                             for key, v in tok_all.items()},
               "n_tokens": int(len(tok_all["exact"])), "lengths": [len(s["tokens"]) for s in samples]}
    log(f"\n## eq. 169  KL(pi || pi_ref), pi = Qwen3-0.6B, pi_ref = Qwen3-0.6B-Base, {NS} sampled completions (T=1, <= {MAXNEW} tokens)")
    log(f"sample 0: {samples[0]['text']!r}")
    for i, (t, e, k) in enumerate(zip(samples[0]["tokens"], samples[0]["exact"], samples[0]["k1"])):
        log(f"  {i:2d} {t!r:>14}  exact KL {e:7.4f}   k1 {k:+8.4f}")
    for key, v in summ.items():
        log(f"sequence-level {key:8s} mean {v['mean']:.3f} +- {v['se']:.3f} (se over {NS} completions)")
    paired = {}
    for key in ("k1", "k3"):
        dd = seq(key) - seq("exact")
        paired[key] = {"mean": float(dd.mean()), "se": se(dd)}
        log(f"paired, per completion: {key} - exact = {dd.mean():+.3f} +- {se(dd):.3f}")
    R["kl"]["paired"] = paired
    for key, v in R["kl"]["per_token"].items():
        log(f"per token     {key:8s} mean {v['mean']:.4f}  sd {v['sd']:.4f}  min {v['min']:+.4f}  max {v['max']:.4f}  (n={R['kl']['n_tokens']})")

    # ------------------------------------------------------------ eq. 172: knowledge distillation, teacher 1.7B, student 0.6B
    del base
    ttok, teacher = load("Qwen/Qwen3-1.7B")
    assert ttok.get_vocab() == ptok.get_vocab()
    para = ("Knowledge distillation trains a small student model to match the next-token distribution of a larger "
            "teacher. The student sees every token the teacher thought was plausible, not only the one in the text.")
    ids = ptok(para, return_tensors="pt").input_ids[0]
    lp_s, lp_t = logprobs(pol, ids), logprobs(teacher, ids)
    y = ids[1:]
    p_t = lp_t.exp()
    nll = -lp_s.gather(-1, y[:, None]).squeeze(-1)
    kd = -(p_t * lp_s).sum(-1)                     # eq. 172, per position
    ent = -(p_t * lp_t).sum(-1)                    # teacher entropy
    kl = (p_t * (lp_t - lp_s)).sum(-1)             # KL(teacher || student)
    resid = float((kd - ent - kl).abs().max())
    R["kd"] = {"teacher": "Qwen/Qwen3-1.7B", "student": "Qwen/Qwen3-0.6B", "text": para,
               "tokens": [show(ptok, i) for i in y], "nll": nll.tolist(), "kd": kd.tolist(), "ent": ent.tolist(), "kl": kl.tolist(),
               "mean": {"nll": float(nll.mean()), "kd": float(kd.mean()), "ent": float(ent.mean()), "kl": float(kl.mean())},
               "residual": resid,
               "teacher_nll": float(-lp_t.gather(-1, y[:, None]).mean())}
    log(f"\n## eq. 172  KD on one paragraph ({len(y)} predicted tokens), teacher Qwen3-1.7B, student Qwen3-0.6B")
    log("means per token: " + "  ".join(f"{k} {v:.4f}" for k, v in R["kd"]["mean"].items()) + f"   teacher's own NLL {R['kd']['teacher_nll']:.4f}")
    log(f"max |KD - H(teacher) - KL(teacher||student)| over positions = {resid:.2e}")
    del teacher

    # ------------------------------------------------------------ A.6 in-context learning, paired over 40 questions
    tok, base = load("Qwen/Qwen3-0.6B-Base")
    rng = np.random.default_rng(7)
    qs = [(int(a), int(b)) for a, b in rng.integers(10, 90, size=(46, 2))]
    shots, test = qs[:3], qs[3:43]
    shot_txt = "".join(f"Q: What is {a} + {b}?\nA: {a + b}\n\n" for a, b in shots)

    def answer_logp(prefix, ans):
        ids_p = tok(prefix, return_tensors="pt").input_ids[0]
        ids_a = tok(" " + str(ans), return_tensors="pt").input_ids[0]
        full = torch.cat([ids_p, ids_a])
        lp_full = logprobs(base, full)[len(ids_p) - 1:]
        lpa = lp_full.gather(-1, ids_a[:, None]).squeeze(-1)
        greedy = bool((lp_full.argmax(-1) == ids_a).all())
        return float(lpa.sum()), len(ids_a), greedy, [show(tok, i) for i in ids_a], lpa.tolist()

    zs, fs = [], []
    for a, b in test:
        q = f"Q: What is {a} + {b}?\nA:"
        zs.append(answer_logp(q, a + b))
        fs.append(answer_logp(shot_txt + q, a + b))
    z, f = np.array([v[0] for v in zs]), np.array([v[0] for v in fs])
    d = f - z
    R["icl"] = {"model": "Qwen/Qwen3-0.6B-Base", "n": len(test), "shots": shots, "example": test[0],
                "answer_tokens": zs[0][1],
                "zero": {"mean_logp": float(z.mean()), "se": se(z), "mean_p": float(np.exp(z).mean()), "greedy_acc": float(np.mean([v[2] for v in zs]))},
                "few": {"mean_logp": float(f.mean()), "se": se(f), "mean_p": float(np.exp(f).mean()), "greedy_acc": float(np.mean([v[2] for v in fs]))},
                "diff": {"mean": float(d.mean()), "se": se(d), "n_better": int((d > 0).sum())},
                "zero_logp": [round(float(v), 4) for v in z], "few_logp": [round(float(v), 4) for v in f],
                "answer_pieces": zs[0][3],
                "zero_first": float(np.mean([v[4][0] for v in zs])), "few_first": float(np.mean([v[4][0] for v in fs])),
                "zero_rest": float(np.mean([sum(v[4][1:]) for v in zs])), "few_rest": float(np.mean([sum(v[4][1:]) for v in fs])),
                "first_piece": [v[3][0] for v in zs][:3]}
    log(f"\n## A.6 in-context learning, Qwen3-0.6B-Base, {len(test)} two-digit additions; the first answer, ' {sum(test[0])}', is {zs[0][1]} tokens")
    for key in ("zero", "few"):
        v = R["icl"][key]
        log(f"{key:5s}: mean log P(answer) {v['mean_logp']:.3f} +- {v['se']:.3f}   mean P {v['mean_p']:.3f}   greedy exact {100 * v['greedy_acc']:.0f}%")
    I = R["icl"]
    log(f"answer pieces of the first question: {zs[0][3]}; mean log-prob of the first piece: zero-shot {I['zero_first']:.3f}, "
        f"three-shot {I['few_first']:.3f}; of the remaining (digit) pieces together: zero-shot {I['zero_rest']:.3f}, three-shot {I['few_rest']:.3f}")
    log(f"paired difference (3-shot - 0-shot): {d.mean():+.3f} +- {se(d):.3f}; 3-shot higher on {(d > 0).sum()} of {len(test)}")

    with open(OUT, "w") as fh:
        json.dump(R, fh, separators=(",", ":"))
    log(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
