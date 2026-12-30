#!/usr/bin/env python3
"""Xiao & Zhu, Section 5.1 (prefilling and decoding): every number the page measures on a real model.

    HF_HUB_OFFLINE=1 uv run --no-project --with numpy --with torch --with transformers \
        python books/xiao-zhu-foundations-llm/checks/ch05a_gpt2.py \
        | tee books/xiao-zhu-foundations-llm/data/ch05a-gpt2-2026-11-29.txt
    ... ch05a_gpt2.py --quick      # fewer prompts and repeats: tests the script in a minute

Model: GPT-2 small (124M parameters, 12 layers, d = 768, |V| = 50,257; Radford et al. 2019), the
`openai-community/gpt2` checkpoint, on the laptop CPU with 4 threads, float32. Seeded and deterministic
except for wall-clock timings, which are medians of repeated runs and depend on the machine and its load.

Blocks (each prints a section of the log and adds a key to data/ch05a-gpt2.json):
  score     log Pr(y|x) three ways: (5.2) difference of two sequence scores, (5.4) one pass over [x, y],
            and (5.7)-(5.9) token by token with a KV cache. Residuals between the routes.
  temp      Fig. 5.6 redrawn from GPT-2's logits after "The cat sat on the": the top-7 pool at
            beta = 0.1, 0.8, 2.0 (5.32), plus the top-12 logits for the page's interactive figure.
  timing    prefill time against prompt length; time per decoded token with and without the KV cache;
            decode throughput against batch size. Gives TTFT and ITL for Section 5.1.4.
  decode    greedy, beam (K = 4), top-k, top-p and penalised greedy on 20 prompts x 40 new tokens:
            log Pr(y|x) per token and the fraction of repeated 4-grams (Section 5.1.3).
Speculative decoding is measured by checks/ch05a_spec.py on the box (it needs GPT-2 large).
"""
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

HERE = Path(__file__).resolve().parent.parent
QUICK = "--quick" in sys.argv
torch.set_num_threads(4)
torch.manual_seed(0)
NAME = "openai-community/gpt2"
tok = GPT2TokenizerFast.from_pretrained(NAME)
model = GPT2LMHeadModel.from_pretrained(NAME).eval()
EOS = tok.eos_token_id                      # <|endoftext|> plays the role of x0 = <SOS>
R = {"meta": {"model": "GPT-2 small (openai-community/gpt2)", "torch": torch.__version__,
              "transformers": transformers.__version__, "threads": torch.get_num_threads(),
              "date": "2026-11-29", "quick": QUICK}}


def enc(text):
    return [EOS] + tok(text).input_ids


@torch.no_grad()
def logprobs(ids, net=None):
    """log Pr(token j | tokens < j) for j = 1 .. len-1 (one forward pass, causal mask)."""
    x = torch.tensor([ids])
    lp = (net or model)(x).logits[0].double().log_softmax(-1)
    return lp[:-1].gather(1, x[0, 1:, None])[:, 0].double().numpy()


# ---------------------------------------------------------------------------------------------- score
@torch.no_grad()
def block_score():
    print("\n== score: log Pr(y|x) three ways (5.2), (5.4), (5.8)-(5.9); float64 copy of the model")
    net = GPT2LMHeadModel.from_pretrained(NAME).eval().double()
    x_text, y_text = "The cat sat on the", " mat and looked out of the window."
    x, y = enc(x_text), tok(y_text).input_ids
    xy = x + y
    m = len(x) - 1                                          # x = x0 .. xm
    lp_xy = logprobs(xy, net)                               # positions 1 .. m+n
    lp_x = logprobs(x, net)
    route52 = lp_xy.sum() - lp_x.sum()                      # log Pr([x,y]) - log Pr(x), Pr(x0) = 1
    route54 = lp_xy[m:].sum()                               # sum over the n output tokens only
    # Token by token with the cache: prefill x, then feed one token at a time.
    out = net(torch.tensor([x]), use_cache=True)
    past, logits = out.past_key_values, out.logits[0, -1]
    route_kv, per_tok = 0.0, []
    for t in y:
        l = float(logits.log_softmax(-1)[t])
        per_tok.append(l)
        route_kv += l
        out = net(torch.tensor([[t]]), past_key_values=past, use_cache=True)
        past, logits = out.past_key_values, out.logits[0, -1]
    toks = [tok.decode([t]) for t in y]
    xtoks = ["<|endoftext|>"] + [tok.decode([t]) for t in x[1:]]
    print(f"x = {xtoks}  (m = {m})")
    print(f"y = {toks}  (n = {len(y)})")
    for s, l in zip(toks, per_tok):
        print(f"   log Pr({s!r:>10} | x, y<i) = {l:8.4f}")
    print(f"(5.2) log Pr([x,y]) - log Pr(x) = {lp_xy.sum():.6f} - ({lp_x.sum():.6f}) = {route52:.6f}")
    print(f"(5.4) one pass, output positions = {route54:.6f}")
    print(f"KV cache, token by token         = {route_kv:.6f}")
    print(f"residuals: |5.2 - 5.4| = {abs(route52 - route54):.2e}   |5.4 - cache| = {abs(route54 - route_kv):.2e}")
    R["score"] = {"x": xtoks, "y": toks, "logp_y": per_tok, "logp_x": lp_x.tolist(), "m": m, "n": len(y),
                  "r52": route52, "r54": route54, "rkv": route_kv, "res_52_54": abs(route52 - route54),
                  "res_54_kv": abs(route54 - route_kv)}


# ---------------------------------------------------------------------------------------------- temp
@torch.no_grad()
def block_temp():
    print("\n== temp: Fig. 5.6 from GPT-2 logits after 'The cat sat on the'")
    ids = enc("The cat sat on the")
    u = model(torch.tensor([ids])).logits[0, -1].double()
    top = torch.topk(u, 12)
    words = [tok.decode([int(i)]) for i in top.indices]
    full = u.softmax(-1)
    out = {"words": words, "logits": top.values.tolist(), "p_full": full[top.indices].tolist(), "beta": {}}
    for beta in (0.1, 0.8, 2.0):
        pool = top.values[:7] / beta
        p = pool.softmax(-1)
        full_b = (u / beta).softmax(-1)
        ent = float(-(full_b * full_b.clamp_min(1e-300).log()).sum())
        srt = full_b.sort(descending=True).values.cumsum(0)
        kp = int((srt < 0.9).sum()) + 1
        out["beta"][str(beta)] = {"pool7": p.tolist(), "entropy_full": ent, "nucleus90": kp}
        print(f"beta {beta}: top-7 pool {[round(float(v), 3) for v in p]}   full-vocab entropy {ent:.2f} nats   "
              f"tokens to reach p = 0.9: {kp}")
    print("top-12 words:", words)
    print("full-vocab probabilities at beta = 1:", [round(float(v), 4) for v in full[top.indices]])
    R["temp"] = out


# ---------------------------------------------------------------------------------------------- timing
def median_time(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


@torch.no_grad()
def block_timing():
    print("\n== timing: prefill and decode on the CPU (medians; wall clock, so machine- and load-dependent)")
    reps = 3 if QUICK else 7
    g = torch.Generator().manual_seed(1)
    base = torch.randint(0, 50000, (1, 1024), generator=g)
    lens = [16, 32, 64, 128, 256, 512, 1000]
    rows = []
    for m in lens:
        ids = base[:, :m]
        t_pre = median_time(lambda: model(ids, use_cache=True), reps)
        # Decode 16 tokens from the prefilled cache and take the median step.
        steps = []
        o = model(ids, use_cache=True)
        pk = o.past_key_values
        for j in range(16):
            t0 = time.perf_counter()
            o = model(base[:, m + j:m + j + 1], past_key_values=pk, use_cache=True)
            steps.append(time.perf_counter() - t0)
            pk = o.past_key_values
        t_dec = statistics.median(steps)
        t_nocache = median_time(lambda: model(base[:, :m + 1]), reps)
        rows.append({"m": m, "prefill_s": t_pre, "decode_s": t_dec, "nocache_s": t_nocache})
        print(f"m = {m:5d}: prefill {1e3 * t_pre:8.1f} ms ({m / t_pre:8.0f} tokens/s)   decode with cache "
              f"{1e3 * t_dec:6.1f} ms/token   without cache {1e3 * t_nocache:7.1f} ms/token")
    batch = []
    m = 128
    for B in (1, 2, 4, 8, 16, 32):
        ids = base[:, :m].repeat(B, 1)
        o = model(ids, use_cache=True)
        pk, steps = o.past_key_values, []
        for j in range(12):
            t0 = time.perf_counter()
            o = model(base[:, m + j:m + j + 1].repeat(B, 1), past_key_values=pk, use_cache=True)
            steps.append(time.perf_counter() - t0)
            pk = o.past_key_values
        t = statistics.median(steps)
        batch.append({"B": B, "step_s": t, "tps": B / t})
        print(f"decode, context 128, batch {B:3d}: {1e3 * t:6.1f} ms/step = {B / t:7.0f} tokens/s")
    R["timing"] = {"rows": rows, "batch": batch, "threads": torch.get_num_threads()}


# ---------------------------------------------------------------------------------------------- decode
PROMPTS = ["The history of the city begins", "In the morning she opened the door and", "Scientists have discovered that",
           "The best way to learn a language is", "He looked at the old photograph and", "The company announced on Monday that",
           "Once upon a time there was a", "The main problem with the new policy is", "After the storm, the village",
           "My favourite thing about winter is", "The engine would not start, so", "In 1850 the railway reached",
           "The recipe calls for two cups of", "According to the report, the number of", "She had never seen the ocean before",
           "The meeting was postponed because", "Most people do not realise that", "The river runs through the valley and",
           "When the music stopped, everyone", "The new library will open next year with"]


def rep4(ids):
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    return 1 - len(set(grams)) / max(1, len(grams))


@torch.no_grad()
def block_decode():
    print("\n== decode: five decoding rules on 20 prompts x 40 new tokens (Hugging Face generate)")
    prompts = PROMPTS[:6] if QUICK else PROMPTS
    N = 40
    rules = {
        "greedy": dict(do_sample=False),
        "beam K=4": dict(do_sample=False, num_beams=4, early_stopping=False, length_penalty=1.0),
        "top-k 40": dict(do_sample=True, top_k=40, top_p=1.0, temperature=1.0),
        "top-p 0.9": dict(do_sample=True, top_k=0, top_p=0.9, temperature=1.0),
        "greedy + penalty 1.3": dict(do_sample=False, repetition_penalty=1.3),
    }
    out = {}
    for name, kw in rules.items():
        lps, reps, samples = [], [], []
        for k, p in enumerate(prompts):
            torch.manual_seed(1000 + k)
            x = torch.tensor([enc(p)])
            g = model.generate(x, max_new_tokens=N, min_new_tokens=N, pad_token_id=EOS, eos_token_id=None,
                               attention_mask=torch.ones_like(x), **kw)
            y = g[0, x.shape[1]:].tolist()
            lp = logprobs(x[0].tolist() + y)[x.shape[1] - 1:]
            lps.append(float(lp.mean()))
            reps.append(rep4(y))
            if k < 2:
                samples.append(tok.decode(y))
        out[name] = {"logp_tok": statistics.mean(lps), "logp_se": statistics.stdev(lps) / math.sqrt(len(lps)),
                     "rep4": statistics.mean(reps), "rep4_se": statistics.stdev(reps) / math.sqrt(len(reps)),
                     "samples": samples, "per_prompt_logp": lps, "per_prompt_rep4": reps}
        print(f"{name:22s} mean log Pr per token {out[name]['logp_tok']:7.3f} ± {out[name]['logp_se']:.3f}   "
              f"repeated 4-grams {100 * out[name]['rep4']:5.1f}% ± {100 * out[name]['rep4_se']:.1f}")
        print(f"   {prompts[0]!r} ->{samples[0]!r}")
    d = np.array(out["beam K=4"]["per_prompt_logp"]) - np.array(out["greedy"]["per_prompt_logp"])
    out["beam_minus_greedy"] = {"mean": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(len(d))),
                                "wins": int((d > 1e-9).sum()), "ties": int((abs(d) <= 1e-9).sum()), "n": len(d)}
    print(f"beam - greedy, paired: {d.mean():.3f} ± {d.std(ddof=1) / math.sqrt(len(d)):.3f} nats/token; "
          f"beam higher on {(d > 1e-9).sum()} of {len(d)} prompts, equal on {(abs(d) <= 1e-9).sum()}")
    R["decode"] = {"N": N, "prompts": len(prompts), "rules": out}


if __name__ == "__main__":
    t0 = time.time()
    print(f"# ch05a_gpt2.py  {R['meta']}")
    block_score()
    block_temp()
    block_timing()
    block_decode()
    R["meta"]["seconds"] = time.time() - t0
    (HERE / "data" / "ch05a-gpt2.json").write_text(json.dumps(R, separators=(",", ":")), encoding="utf-8")
    print(f"\nwrote data/ch05a-gpt2.json in {time.time() - t0:.0f} s")
