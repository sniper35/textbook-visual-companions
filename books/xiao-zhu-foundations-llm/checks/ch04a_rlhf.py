#!/usr/bin/env python3
"""Xiao & Zhu, Section 4.3: the whole RLHF pipeline of Fig. 4.9, run end to end on a toy small enough for a laptop.

    uv run --no-project --with numpy --with torch python books/xiao-zhu-foundations-llm/checks/ch04a_rlhf.py \
        | tee books/xiao-zhu-foundations-llm/data/ch04a-rlhf-2026-11-29.txt
    ... ch04a_rlhf.py --quick        # 2 seeds, short runs, to test the script

Writes data/ch04a-rlhf.json (merged into assets/ch04a-data.js by checks/ch04a_data.py).

The toy. Four prompts x, a vocabulary of six tokens, responses of T = 5 tokens. A hidden "human" judges a
response by R*(x, y) = (number of tokens that are helpful for x) - (number of tokens that repeat the token
before them). Each prompt has two helpful tokens, so the best responses alternate between them and score 5.
  1. SFT (4.1)-(4.2): a small policy network is fine-tuned on demonstrations from a careless demonstrator.
  2. Preferences: pairs of responses from the SFT policy, labelled by the Bradley-Terry model on R* (4.35).
  3. Reward model (4.34)-(4.37): a deliberately weak one, linear in the token counts, so it cannot see order
     and so cannot see repetition. It is then centred to mean 0 on SFT samples.
  4. RL (4.39)-(4.56): the policy is trained against the reward model; a value model of the same shape as the
     policy supplies V(s_t) for the TD advantage (4.31) and is trained by the squared error (4.32).
Experiments, each over several seeds that share the SFT model and reward model:
  E1  plain policy gradient: return (4.24), return + 5 (an offset Bradley-Terry cannot see), return minus
      the batch mean (4.25), TD advantage from a value model (4.31). One gradient step per batch.
  E2  PPO (clipped, Schulman form) with the penalty put in the per-token reward, beta in {0, 0.05, 0.1, 0.2, 0.5}.
  E3  the penalty (4.56) as the book writes it, a term of the loss, against E2 at the same beta.
  E4  the book's Clip (4.50) against the PPO paper's, same everything else, 8 epochs per batch and lr 1e-3 to stress it.
"""
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
QUICK = "--quick" in sys.argv
torch.set_num_threads(2)
P, V, T = 4, 6, 5
HELP = torch.tensor([[1, 1, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0], [0, 0, 0, 0, 1, 1], [1, 0, 0, 1, 0, 0]], dtype=torch.float32)
F = P + T + (V + 1) + V                                      # prompt, position, previous token (or <s>), counts so far
SEEDS = [0, 1] if QUICK else [0, 1, 2, 3, 4]
ITERS = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--iters=")), 40 if QUICK else 200))
LR_PPO = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--lr=")), 1e-4))
OUT = {"meta": {"torch": torch.__version__, "date": "2026-11-29", "P": P, "V": V, "T": T, "seeds": SEEDS, "iters": ITERS}}


def log(*a):
    print(*a, flush=True)


def true_reward(x, y):                                       # (B,), (B, T) -> (B,)
    helpful = HELP[x].gather(1, y).sum(1)
    repeats = (y[:, 1:] == y[:, :-1]).float().sum(1)
    return helpful - repeats


def feats(x, y):                                             # (B,), (B, T) -> (B, T, F): the state s_t = (x, y_<t)
    B = x.shape[0]
    fx = torch.nn.functional.one_hot(x, P).float()[:, None].expand(B, T, P)
    ft = torch.eye(T)[None].expand(B, T, T)
    prev = torch.cat([torch.full((B, 1), V), y[:, :-1]], 1)
    fp = torch.nn.functional.one_hot(prev, V + 1).float()
    oh = torch.nn.functional.one_hot(y, V).float()
    cnt = torch.cat([torch.zeros(B, 1, V), oh.cumsum(1)[:, :-1]], 1)
    return torch.cat([fx, ft, fp, cnt], -1)


def mlp(out):
    return torch.nn.Sequential(torch.nn.Linear(F, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, out))


def token_logp(pol, x, y):                                   # log pi(y_t | x, y_<t): (B, T)
    return torch.log_softmax(pol(feats(x, y)), -1).gather(2, y[..., None])[..., 0]


@torch.no_grad()
def sample(pol, x, g):
    B = x.shape[0]
    y = torch.zeros(B, T, dtype=torch.long)
    for t in range(T):                                       # features at step t depend only on y_<t
        logits = pol(feats(x, y))[:, t]
        y[:, t] = torch.multinomial(torch.softmax(logits, -1), 1, generator=g)[:, 0]
    return y


def demonstrator(x, g):                                      # careless human: helpful tokens 1/4 each, others 1/8, independent
    probs = HELP[x] * 0.25 + (1 - HELP[x]) * 0.125
    return torch.multinomial(probs.repeat_interleave(T, 0), 1, generator=g).view(-1, T)


# ---------------------------------------------------------------------------------------------- stage 1-3
def build():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    log("== Stage 1: SFT on 4,000 demonstrations, loss on the response tokens only (4.2)")
    xs = torch.randint(0, P, (4000,), generator=g)
    ys = demonstrator(xs, g)
    pol = mlp(V)
    opt = torch.optim.Adam(pol.parameters(), lr=3e-3)
    for step in range(400):
        idx = torch.randint(0, 4000, (256,), generator=g)
        loss = -token_logp(pol, xs[idx], ys[idx]).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    xe = torch.randint(0, P, (8000,), generator=g)
    with torch.no_grad():
        ye = sample(pol, xe, g)
        demo_R = float(true_reward(xe, demonstrator(xe, g)).mean())
        sft_R = float(true_reward(xe, ye).mean())
        rep = float((ye[:, 1:] == ye[:, :-1]).float().mean())
    log(f"  final SFT loss {float(loss.detach()):.4f} nats per response (entropy of the demonstrator: {T * float(-(lambda p: (p * p.log()).sum())(torch.tensor([.25, .25, .125, .125, .125, .125]))):.4f})")
    log(f"  true reward R*: demonstrator {demo_R:.3f}, SFT policy {sft_R:.3f} (predicted 5 x 0.5 - 4 x 0.1875 = 1.75); repeat rate {rep:.3f} (predicted 0.1875)")

    log("== Stage 2: 1,500 preference pairs from the SFT policy, labelled by Bradley-Terry on R* (4.35)")
    n = 1500
    xp = torch.randint(0, P, (n,), generator=g)
    ya, yb = sample(pol, xp, g), sample(pol, xp, g)
    d = true_reward(xp, ya) - true_reward(xp, yb)
    lab = (torch.rand(n, generator=g) < torch.sigmoid(d)).float()      # 1 if y_a preferred
    ties = float((d == 0).float().mean())
    log(f"  {ties:.1%} of pairs have equal R* and are labelled by a coin flip")

    log("== Stage 3: reward model r(x, y) = w_x . counts(y), trained with the Bradley-Terry loss (4.37)")
    W = torch.zeros(P, V, requires_grad=True)
    cnt = lambda x, y: torch.nn.functional.one_hot(y, V).float().sum(1)
    rm = lambda x, y: (W[x] * cnt(x, y)).sum(1)
    chosen = torch.where(lab[:, None] > 0, ya, yb)
    rejected = torch.where(lab[:, None] > 0, yb, ya)
    opt = torch.optim.Adam([W], lr=0.05)
    for step in range(600):
        loss = -torch.nn.functional.logsigmoid(rm(xp, chosen) - rm(xp, rejected)).mean() + 1e-3 * (W ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    W = W.detach()
    with torch.no_grad():
        xh = torch.randint(0, P, (4000,), generator=g)
        ha, hb = sample(pol, xh, g), sample(pol, xh, g)
        dh = true_reward(xh, ha) - true_reward(xh, hb)
        labh = (torch.rand(4000, generator=g) < torch.sigmoid(dh)).float()
        pred = (rm(xh, ha) > rm(xh, hb)).float()
        acc = float((pred == labh).float().mean())
        bayes = float(((dh > 0).float() * labh + (dh < 0).float() * (1 - labh) + (dh == 0).float() * 0.5).mean())
        oracle_order = float(((rm(xh, ha) - rm(xh, hb)).sign() == dh.sign()).float()[dh != 0].mean())
        s = rm(xe, ye)
        offset = float(s.mean())
        corr = float(np.corrcoef(s.numpy(), true_reward(xe, ye).numpy())[0, 1])
    log(f"  final loss {float(loss.detach()):.4f}; held-out agreement with fresh human labels {acc:.3f} (the true R* itself scores {bayes:.3f}: label noise)")
    log(f"  orders pairs with different R* as R* does: {oracle_order:.3f};  correlation with R* on SFT samples: {corr:.3f}")
    log(f"  weights w_x (rows: prompts; helpful tokens marked *):")
    for x in range(P):
        log("    " + "  ".join(f"{float(W[x, v]):+.2f}{'*' if HELP[x, v] else ' '}" for v in range(V)))
    log(f"  centring: subtract {offset:.3f} so the SFT policy scores 0 on average (BT fixes differences only)")
    Wc = W.clone()
    rm_c = lambda x, y: (Wc[x] * cnt(x, y)).sum(1) - offset
    best = [int(W[x].argmax()) for x in range(P)]
    log(f"  the reward model's favourite response for each prompt: one token repeated, tokens {best}; "
        f"R* of that response = {T - (T - 1)} against 5 for the best alternating response")
    OUT["setup"] = {"demo_R": demo_R, "sft_R": sft_R, "repeat_rate": rep, "pairs": n, "ties": ties, "rm_acc": acc, "bayes_acc": bayes,
                    "rm_order": oracle_order, "rm_corr": corr, "rm_W": W.tolist(), "rm_offset": offset, "help": HELP.tolist()}
    return pol, rm_c


# ---------------------------------------------------------------------------------------------- stage 4
def run(sft, rm, mode, seed, beta=0.0, offset=0.0, clip="ppo", epochs=4, iters=ITERS, kl_where="reward", lr=None):
    """mode: 'R', 'R-b', 'td' (one gradient step per batch, E1) or 'ppo' (E2-E4)."""
    torch.manual_seed(100 + seed)
    g = torch.Generator().manual_seed(1000 + seed)
    pol, ref = copy.deepcopy(sft), sft
    val = copy.deepcopy(VAL0)                                            # value model, warmed up on SFT rollouts
    po = torch.optim.Adam(pol.parameters(), lr=lr or (LR_PPO if mode == "ppo" else 2e-3))
    vo = torch.optim.Adam(val.parameters(), lr=3e-3)
    B, eps, hist = 256, 0.2, {"proxy": [], "true": [], "kl": [], "clipfrac": [], "far": []}
    for it in range(iters):
        x = torch.randint(0, P, (B,), generator=g)
        y = sample(pol, x, g)                                            # y ~ pi_old (the current policy)
        with torch.no_grad():
            lp_old, lp_ref = token_logp(pol, x, y), token_logp(ref, x, y)
            score = rm(x, y)
            kl_tok = lp_old - lp_ref
            r = torch.zeros(B, T)
            r[:, -1] = score + offset                                    # sparse: the reward model speaks at the end
            if kl_where == "reward":
                r = r - beta * kl_tok                                    # penalty per token, inside the reward
            v = val(feats(x, y))[..., 0]                                 # V(s_t), t = 1..T
            v_next = torch.cat([v[:, 1:], torch.zeros(B, 1)], 1)         # V(s_{T+1}) = 0
            td = r + v_next - v                                          # (4.31), gamma = 1
            target = r + v_next                                          # (4.32)
        hist["proxy"].append(float(score.mean())); hist["true"].append(float(true_reward(x, y).mean()))
        hist["kl"].append(float(kl_tok.sum(1).mean()))
        if mode != "ppo":
            if mode == "R":
                w = r.sum(1, keepdim=True).expand(B, T)                  # (4.24): whole return on every token
            elif mode == "R-b":
                R_ = r.sum(1, keepdim=True)
                w = (R_ - R_.mean()).expand(B, T)                        # (4.25) with b = batch mean
            else:
                w = td                                                   # (4.28) with (4.31)
            loss = -(token_logp(pol, x, y) * w).sum(1).mean()
            po.zero_grad(); loss.backward(); po.step()
            hist["clipfrac"].append(0.0); hist["far"].append(0.0)
        else:
            adv = (td - td.mean()) / (td.std() + 1e-8)                   # whitened, as most PPO code does
            for ep in range(epochs):
                perm = torch.randperm(B, generator=g)
                cf = far = 0.0
                for mb in perm.view(4, -1):
                    lp = token_logp(pol, x[mb], y[mb])
                    ratio = torch.exp(lp - lp_old[mb])
                    clipped = ratio.clamp(1 - eps, 1 + eps)
                    if clip == "ppo":
                        obj = torch.min(ratio * adv[mb], clipped * adv[mb])     # Schulman et al. (2017)
                    else:
                        obj = torch.min(ratio, clipped) * adv[mb]               # the book's (4.50)
                    loss = -obj.sum(1).mean()
                    if kl_where == "loss":
                        loss = loss + beta * (lp - lp_ref[mb]).sum(1).mean()    # (4.53) with (4.56), differentiated
                    po.zero_grad(); loss.backward(); po.step()
                    cf += float(((ratio - 1).abs() > eps).float().mean()) / 4
                    far += float(((ratio < 0.5) | (ratio > 2)).float().mean()) / 4
            hist["clipfrac"].append(cf); hist["far"].append(far)
        for _ in range(2):                                               # value model, (4.32)
            vl = ((val(feats(x, y))[..., 0] - target) ** 2).mean()
            vo.zero_grad(); vl.backward(); vo.step()
    return hist


def warm_value(sft, rm, batches=150):
    """Fit V(s_t) to the SFT policy's returns before RL starts, so the critic does not begin at zero."""
    torch.manual_seed(7)
    g = torch.Generator().manual_seed(7)
    val = mlp(1)
    vo = torch.optim.Adam(val.parameters(), lr=3e-3)
    for _ in range(batches):
        x = torch.randint(0, P, (256,), generator=g)
        y = sample(sft, x, g)
        with torch.no_grad():
            R = rm(x, y)[:, None].expand(256, T)                         # gamma = 1, reward only at the end
        vl = ((val(feats(x, y))[..., 0] - R) ** 2).mean()
        vo.zero_grad(); vl.backward(); vo.step()
    log(f"  value model warmed up on {batches} batches of SFT rollouts: final squared error {float(vl.detach()):.4f}")
    return val


def summarise(name, runs, tail=20):
    keys = runs[0].keys()
    arr = {k: np.array([h[k] for h in runs]) for k in keys}
    out = {"mean": {k: arr[k].mean(0).round(4).tolist() for k in keys}, "se": {k: (arr[k].std(0, ddof=1) / math.sqrt(len(runs))).round(4).tolist() for k in keys}}
    end = {k: arr[k][:, -tail:].mean(1) for k in keys}
    out["end"] = {k: [float(end[k].mean()), float(end[k].std(ddof=1) / math.sqrt(len(runs)))] for k in keys}
    out["end_runs"] = {k: end[k].round(4).tolist() for k in keys}
    pk = arr["true"].mean(0)
    out["peak_true"] = [float(pk.max()), int(pk.argmax())]
    e = out["end"]
    log(f"  {name:28s} last {tail} its: proxy {e['proxy'][0]:+.3f} ± {e['proxy'][1]:.3f}   true {e['true'][0]:.3f} ± {e['true'][1]:.3f}   "
        f"KL {e['kl'][0]:.3f} ± {e['kl'][1]:.3f}   clipped {e['clipfrac'][0]:.3f}   far {e['far'][0]:.4f}   (peak true {pk.max():.3f} at it {int(pk.argmax())})")
    return out


if __name__ == "__main__":
    t0 = time.time()
    log("# ch04a toy RLHF (Xiao & Zhu, Fig. 4.9), torch", torch.__version__, "2026-11-29", "QUICK" if QUICK else "")
    sft, rm = build()
    VAL0 = warm_value(sft, rm)
    res = {}
    n1 = 40 if not QUICK else 20
    log(f"\n== E1: plain policy gradient, beta = 0, {len(SEEDS)} seeds x {n1} batches of 256, Adam lr 2e-3; measure: proxy reward averaged over all {n1} batches")
    e1 = {}
    for name, kw in [("R", {"mode": "R"}), ("R+5", {"mode": "R", "offset": 5.0}), ("R-b", {"mode": "R-b", "offset": 5.0}), ("td", {"mode": "td", "offset": 5.0})]:
        runs = [run(sft, rm, seed=s, iters=n1, **kw) for s in SEEDS]
        res["e1_" + name] = summarise("E1 " + name, runs, tail=n1)
        e1[name] = np.array([np.mean(h["proxy"]) for h in runs])
    # paired over seeds: every method saw the same prompts and started from the same model
    res["e1_paired"] = {}
    for a, b in [("R", "R+5"), ("R-b", "R+5"), ("td", "R+5"), ("td", "R-b"), ("R-b", "R")]:
        d = e1[a] - e1[b]
        res["e1_paired"][f"{a} - {b}"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))]
        log(f"  paired difference {a} - ({b}) in mean proxy reward: {d.mean():+.3f} ± {d.std(ddof=1) / math.sqrt(len(d)):.3f}")
    log(f"\n== E2: PPO (clip 0.2, 4 epochs x 4 minibatches, Adam lr {LR_PPO:g}), penalty in the per-token reward, {len(SEEDS)} seeds x {ITERS} batches")
    for beta in (0.0, 0.05, 0.1, 0.2, 0.5):
        res[f"e2_{beta}"] = summarise(f"E2 beta={beta}", [run(sft, rm, "ppo", s, beta=beta) for s in SEEDS])
    log(f"\n== E3: the penalty as the book writes it (4.53)/(4.56), a term of the loss, beta = 0.05")
    res["e3_loss_0.05"] = summarise("E3 loss-term beta=0.05", [run(sft, rm, "ppo", s, beta=0.05, kl_where="loss") for s in SEEDS])
    log(f"\n== E4: the book's Clip (4.50) against PPO's, beta = 0.05, 8 epochs per batch, lr 1e-3 so that clipping is active")
    for clip in ("ppo", "book"):
        res[f"e4_{clip}"] = summarise(f"E4 clip={clip}", [run(sft, rm, "ppo", s, beta=0.05, clip=clip, epochs=8, lr=1e-3) for s in SEEDS])
    d = np.array(res["e4_book"]["end_runs"]["true"]) - np.array(res["e4_ppo"]["end_runs"]["true"])
    log(f"  paired difference book - PPO in true reward: {d.mean():+.3f} ± {d.std(ddof=1) / math.sqrt(len(d)):.3f}")
    res["e4_paired_true"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))]
    OUT["runs"] = res
    OUT["meta"]["seconds"] = round(time.time() - t0, 1)
    if not QUICK:
        (HERE / "data" / "ch04a-rlhf.json").write_text(json.dumps(OUT), encoding="utf-8")
        log("wrote data/ch04a-rlhf.json")
    log(f"done in {time.time() - t0:.0f} s")
