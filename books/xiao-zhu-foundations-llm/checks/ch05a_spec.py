#!/usr/bin/env python3
"""Xiao & Zhu, Section 5.1.3.5: speculative decoding with real models, counted in verification calls.

Runs on the box (it needs GPT-2 medium, large and XL from the Hugging Face cache there):

    scp books/xiao-zhu-foundations-llm/checks/ch05a_spec.py box:/tmp/
    ssh box 'cd /tmp && HF_HUB_OFFLINE=1 ~/.local/bin/uv run --no-project --with numpy --with torch \
        --with transformers==4.43.3 python ch05a_spec.py --tok /tmp/ch05a_gpt2tok' > books/xiao-zhu-foundations-llm/data/ch05a-spec-2026-11-29.txt
    (the script prints its JSON result between the lines BEGIN JSON and END JSON; ch05a_data.py extracts it)

Draft model Pr_q: GPT-2 small (124M). Verification model Pr_p: GPT-2 medium (355M), large (774M), XL (1.5B).
All four share one tokenizer, which speculative decoding requires. Sampling is at temperature 1 with no
truncation, as in Leviathan et al. (2023).

  alpha     the expected acceptance rate alpha = E[sum_y min(p(y), q(y))] along sequences sampled from the
            target, for each pair; also the rate at which the two models' arg max tokens agree.
  sweep     speculative sampling (Leviathan et al., Algorithm 1) for tau = 1 .. 8 with GPT-2 small -> large:
            tokens produced per verification call, measured, against (1 - alpha^(tau+1)) / (1 - alpha).
  greedy    the temperature-0 case: draft by arg max, accept a draft token if it equals the target's
            arg max, else take the target's arg max. Checks that the output is identical, token for token,
            to plain greedy decoding with the target, and counts calls.

Wall-clock speed is not measured: the box's GPUs were shared with other jobs when this ran, so a time
would say more about the other jobs than about the method. Calls to the verification model are the
hardware-independent quantity.
"""
import json
import statistics
import sys
import time

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

QUICK = "--quick" in sys.argv
def pick_device():
    """The GPU with the most free memory if it has 9 GB free (other jobs share the box), else the CPU."""
    if not torch.cuda.is_available():
        return "cpu"
    free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
    i = max(range(len(free)), key=free.__getitem__)
    return f"cuda:{i}" if free[i] > 9e9 else "cpu"


dev = pick_device()
torch.set_num_threads(8)
torch.manual_seed(0)
# The box's cache holds GPT-2's weights but not its tokenizer files; they are copied there from the laptop's cache.
TOK = sys.argv[sys.argv.index("--tok") + 1] if "--tok" in sys.argv else "openai-community/gpt2"
tok = GPT2TokenizerFast.from_pretrained(TOK)
EOS = tok.eos_token_id
load = lambda n: GPT2LMHeadModel.from_pretrained(f"openai-community/{n}").eval().to(dev)
PROMPTS = ["The history of the city begins", "In the morning she opened the door and", "Scientists have discovered that",
           "The best way to learn a language is", "He looked at the old photograph and", "The company announced on Monday that",
           "Once upon a time there was a", "The main problem with the new policy is", "After the storm, the village",
           "My favourite thing about winter is", "The engine would not start, so", "In 1850 the railway reached"]
prompts = PROMPTS[:3] if QUICK else PROMPTS
N = 24 if QUICK else 64
R = {"meta": {"device": torch.cuda.get_device_name(dev) if dev != "cpu" else "cpu", "torch": torch.__version__,
              "date": "2026-11-29", "prompts": len(prompts), "new_tokens": N, "quick": QUICK}}
enc = lambda p: torch.tensor([[EOS] + tok(p).input_ids], device=dev)


@torch.no_grad()
def probs(net, ids):
    return net(ids).logits[0].float().softmax(-1)


@torch.no_grad()
def main():
    t0 = time.time()
    draft = load("gpt2")
    print(f"# ch05a_spec.py on {R['meta']['device']}, {len(prompts)} prompts x {N} new tokens")
    print("\n== alpha: expected acceptance rate along target samples")
    R["alpha"] = {}
    target = None
    for name in ("gpt2-medium", "gpt2-xl", "gpt2-large"):           # large last: it is kept for the sweep
        net = load(name)
        acc, agree = [], []
        for k, p in enumerate(prompts):
            x = enc(p)
            torch.manual_seed(100 + k)
            g = net.generate(x, max_new_tokens=N, do_sample=True, top_k=0, pad_token_id=EOS, attention_mask=torch.ones_like(x))
            P, Q = probs(net, g)[x.shape[1] - 1:-1], probs(draft, g)[x.shape[1] - 1:-1]
            acc += torch.minimum(P, Q).sum(-1).tolist()
            agree += (P.argmax(-1) == Q.argmax(-1)).float().tolist()
        a = statistics.mean(acc)
        R["alpha"][name] = {"alpha": a, "se": statistics.stdev(acc) / len(acc) ** 0.5, "argmax_agree": statistics.mean(agree), "positions": len(acc)}
        print(f"draft gpt2 -> target {name:12s}: alpha = {a:.3f} ± {R['alpha'][name]['se']:.3f}   "
              f"arg max agreement {statistics.mean(agree):.3f}   ({len(acc)} positions)")
        if name == "gpt2-large":
            target = net
        else:
            del net
            if dev != "cpu":
                torch.cuda.empty_cache()
    a = R["alpha"]["gpt2-large"]["alpha"]

    print("\n== sweep: speculative sampling, gpt2 -> gpt2-large")
    gen = torch.Generator(device=dev).manual_seed(7)
    R["sweep"] = []
    for tau in (1, 2, 3, 4, 5, 6, 8):
        made = calls = accepted = proposed = 0
        for k, p in enumerate(prompts):
            gen.manual_seed(3000 + 31 * k + tau)
            ids = enc(p)
            start = ids.shape[1]
            while ids.shape[1] - start < N:
                cur, seq, qs = ids.shape[1], ids, []
                for _ in range(tau):                                     # draft tau tokens by sampling from q
                    q = probs(draft, seq)[-1]
                    t = torch.multinomial(q, 1, generator=gen)
                    qs.append(q)
                    seq = torch.cat([seq, t[None]], 1)
                P = probs(target, seq)[cur - 1:]                         # tau + 1 target distributions, one call
                calls += 1
                n_ok = 0
                for t in range(tau):
                    y = int(seq[0, cur + t])
                    r = torch.rand(1, generator=gen, device=dev).item()
                    if r < min(1.0, float(P[t, y] / qs[t][y])):
                        n_ok += 1
                    else:
                        break
                proposed += tau
                accepted += n_ok
                if n_ok < tau:
                    resid = (P[n_ok] - qs[n_ok]).clamp_min(0)
                    extra = torch.multinomial(resid / resid.sum(), 1, generator=gen)
                else:
                    extra = torch.multinomial(P[tau], 1, generator=gen)
                ids = torch.cat([seq[:, :cur + n_ok], extra[None]], 1)
                made += n_ok + 1
        pred = (1 - a ** (tau + 1)) / (1 - a)
        R["sweep"].append({"tau": tau, "tokens_per_call": made / calls, "predicted": pred, "accept_rate": accepted / proposed,
                           "calls": calls, "tokens": made, "draft_calls": proposed})
        print(f"tau = {tau}: {made} tokens in {calls} target calls = {made / calls:.2f} per call "
              f"(predicted {pred:.2f}); drafts accepted {100 * accepted / proposed:.1f}%; draft calls {proposed}")

    print("\n== greedy: temperature 0, gpt2 -> gpt2-large, compared with plain greedy decoding of gpt2-large")
    tau, same, made, calls = 4, 0, 0, 0
    for p in prompts:
        x = enc(p)
        ref = target.generate(x, max_new_tokens=N, do_sample=False, pad_token_id=EOS, attention_mask=torch.ones_like(x))[0, x.shape[1]:]
        ids = x
        while ids.shape[1] - x.shape[1] < N:
            cur, seq = ids.shape[1], ids
            for _ in range(tau):
                seq = torch.cat([seq, probs(draft, seq)[-1].argmax()[None, None]], 1)
            best = probs(target, seq)[cur - 1:].argmax(-1)              # target's arg max at tau + 1 positions
            calls += 1
            n_ok = 0
            while n_ok < tau and int(seq[0, cur + n_ok]) == int(best[n_ok]):
                n_ok += 1
            ids = torch.cat([seq[:, :cur + n_ok], best[n_ok][None, None]], 1)
            made += n_ok + 1
        out = ids[0, x.shape[1]:x.shape[1] + N]
        same += int(torch.equal(out, ref[:N]))
    R["greedy"] = {"tau": tau, "identical": same, "prompts": len(prompts), "tokens_per_call": made / calls}
    print(f"tau = {tau}: output identical to plain greedy on {same} of {len(prompts)} prompts; {made / calls:.2f} tokens per target call")
    R["meta"]["seconds"] = time.time() - t0
    print("\nBEGIN JSON")
    print(json.dumps(R, separators=(",", ":")))
    print("END JSON")


if __name__ == "__main__":
    main()
