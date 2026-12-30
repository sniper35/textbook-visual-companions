#!/usr/bin/env python3
"""Appendix C (Practical issues), Lambert RLHF: a small post-training run whose sweeps, seeds and merges are measured.

    uv run --no-project --with numpy --with torch python books/lambert-rlhf/checks/appC_toy.py           # ~2 minutes, CPU
    uv run --no-project --with numpy --with torch python books/lambert-rlhf/checks/appC_toy.py --quick   # smoke test

It is an analogue, labelled as such on the page: a 2-hidden-layer MLP stands in for the language model.

* "Pretraining": the MLP (trunk 20-256-256 + a 10-way head A) learns task A, labels from a fixed random teacher
  network. Task A accuracy plays the part of a knowledge benchmark such as MMLU: post-training should not move it.
* "Post-training": the trunk and a new 2-way head B are trained with Adam on 800 examples of task B, a rule that
  reuses part of the teacher's hidden features plus a new nonlinearity. Head A is frozen and only the shared trunk
  can disturb task A. Every run starts from the same weights (head B too); the seed sets only the minibatch order.
* Evaluations: task B on a large test set (20,000; the "true" quality of a run), task B on a small dev set
  (300 examples resampled from a 6,000-example pool; the noisy evaluation people select on), task A on 20,000.

Measured: a coarse learning-rate sweep (10 rates, 1e-5..1e-1, 3 seeds), a fine sweep in the best window
(6 rates, 5 seeds), 24 seeds at the best rate (the seed spread tau, selection by the dev set and the winner's
curse, checked against the closed form), the uniform weight average ("soup") of those seeds against its
ingredients, a control merge of two runs from different pretraining seeds, and how far task A falls at each rate.
Writes data/appC-toy.json; log in data/appC-toy-<date>.txt (run with | tee).
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent.parent
QUICK = "--quick" in sys.argv
torch.set_num_threads(2)
D_IN, H = 20, 256
N_PRE, N_B, N_TEST, N_DEVPOOL, N_DEV = 60000, 800, 20000, 6000, 300
PRE_STEPS = 600 if QUICK else 4000
FT_STEPS, FT_BATCH = 300, 32
COARSE = np.geomspace(1e-5, 1e-1, 10)
N_SEEDS_BEST = 6 if QUICK else 24


def teacher(seed=1234):
    g = torch.Generator().manual_seed(seed)
    W1 = torch.randn(D_IN, 64, generator=g) / math.sqrt(D_IN)
    W2 = torch.randn(64, 10, generator=g) / math.sqrt(64)
    WB = torch.randn(D_IN, 32, generator=g) / math.sqrt(D_IN)
    u = torch.randn(32, generator=g) / math.sqrt(32)
    v = torch.randn(64, generator=g) / math.sqrt(64)

    def label_a(x):
        return (torch.tanh(x @ W1 * 2.0) @ W2).argmax(1)

    def score_b(x):
        return torch.tanh(x @ WB * 2.0) @ u + 0.8 * torch.tanh(x @ W1 * 2.0) @ v
    return label_a, score_b


LABEL_A, SCORE_B = teacher()
_cal = SCORE_B(torch.randn(50000, D_IN, generator=torch.Generator().manual_seed(7)))
B_THRESH = float(_cal.median())


def data(n, seed):
    x = torch.randn(n, D_IN, generator=torch.Generator().manual_seed(seed))
    return x, LABEL_A(x), (SCORE_B(x) > B_THRESH).long()


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(D_IN, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())
        self.head_a = nn.Linear(H, 10)
        self.head_b = nn.Linear(H, 2)


def acc(logits, y):
    return float((logits.argmax(1) == y).float().mean())


def pretrain(seed):
    torch.manual_seed(seed)
    net = Net()
    x, ya, _ = data(N_PRE, 100 + seed)
    opt = torch.optim.Adam(list(net.trunk.parameters()) + list(net.head_a.parameters()), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(PRE_STEPS):
        idx = torch.randint(0, N_PRE, (256,), generator=g)
        loss = nn.functional.cross_entropy(net.head_a(net.trunk(x[idx])), ya[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    return net


XB, _, YB = data(N_B, 2)                   # the post-training set
XT, YTA, YTB = data(N_TEST, 3)             # large test set: task A and task B truth
XD, _, YD = data(N_DEVPOOL, 4)             # pool the small dev sets are drawn from


def finetune(base, lr, seed):
    """Post-train a copy of `base`: trunk + a fresh head B, Adam, FT_STEPS minibatches. Head A frozen."""
    net = Net()
    net.load_state_dict(base.state_dict())
    torch.manual_seed(10_000)
    net.head_b.reset_parameters()          # head B starts from the same weights in every run, as an LLM does
    opt = torch.optim.Adam(list(net.trunk.parameters()) + list(net.head_b.parameters()), lr=lr)
    g = torch.Generator().manual_seed(20_000 + seed)   # the seed decides only the minibatch order
    for _ in range(FT_STEPS):
        idx = torch.randint(0, N_B, (FT_BATCH,), generator=g)
        loss = nn.functional.cross_entropy(net.head_b(net.trunk(XB[idx])), YB[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    return net


@torch.no_grad()
def evaluate(net):
    ht, hd = net.trunk(XT), net.trunk(XD)
    dev_correct = (net.head_b(hd).argmax(1) == YD).numpy()
    return {"testB": acc(net.head_b(ht), YTB), "testA": acc(net.head_a(ht), YTA), "dev_correct": dev_correct,
            "devB_full": float(dev_correct.mean())}


@torch.no_grad()
def soup(nets):
    m = Net()
    sd = {k: torch.stack([n.state_dict()[k] for n in nets]).mean(0) for k in nets[0].state_dict()}
    m.load_state_dict(sd)
    return m


def main():
    t0 = time.time()
    print(f"# Appendix C toy post-training run · torch {torch.__version__} · numpy {np.__version__} · quick={QUICK}")
    base = pretrain(0)
    with torch.no_grad():
        a0 = acc(base.head_a(base.trunk(XT)), YTA)
        # task B from the pretrained features with a linear probe is the "before post-training" score: report chance
    print(f"pretrained: task A test accuracy {a0:.4f} ({time.time() - t0:.0f}s)")
    res = {"meta": {"quick": QUICK, "torch": torch.__version__, "numpy": np.__version__, "date": time.strftime("%Y-%m-%d"),
                    "n_pre": N_PRE, "n_b": N_B, "n_test": N_TEST, "n_dev": N_DEV, "n_devpool": N_DEVPOOL,
                    "ft_steps": FT_STEPS, "ft_batch": FT_BATCH, "pre_steps": PRE_STEPS, "baseA": a0}}

    # ---- coarse sweep: 10 learning rates over four decades, 3 seeds each
    coarse = []
    for lr in COARSE:
        row = []
        for s in range(3):
            e = evaluate(finetune(base, float(lr), s))
            row.append({"testB": e["testB"], "testA": e["testA"], "dev": float(e["dev_correct"][:N_DEV].mean())})
        coarse.append({"lr": float(lr), "runs": row})
        print(f"coarse lr {lr:.2e}: testB " + " ".join(f"{r['testB']:.4f}" for r in row) +
              f" | dev(300) " + " ".join(f"{r['dev']:.3f}" for r in row) + f" | taskA " + " ".join(f"{r['testA']:.4f}" for r in row))
    means = [np.mean([r["dev"] for r in c["runs"]]) for c in coarse]
    ib = int(np.argmax(means))
    print(f"coarse best by mean dev score: lr {COARSE[ib]:.2e} (index {ib}); edge of range: {ib in (0, len(COARSE) - 1)}")
    lo, hi = COARSE[max(ib - 1, 0)], COARSE[min(ib + 1, len(COARSE) - 1)]
    FINE = np.geomspace(lo, hi, 6)
    fine = []
    for lr in FINE:
        row = []
        for s in range(5):
            e = evaluate(finetune(base, float(lr), 100 + s))
            row.append({"testB": e["testB"], "testA": e["testA"], "dev": float(e["dev_correct"][:N_DEV].mean())})
        fine.append({"lr": float(lr), "runs": row})
        tb = [r["testB"] for r in row]
        print(f"fine   lr {lr:.2e}: testB mean {np.mean(tb):.4f} sd {np.std(tb, ddof=1):.4f} | dev(300) mean {np.mean([r['dev'] for r in row]):.4f}")
    fmeans = [np.mean([r["dev"] for r in f["runs"]]) for f in fine]
    jb = int(np.argmax(fmeans))
    best_lr = float(FINE[jb])
    ftrue = [np.mean([r["testB"] for r in f["runs"]]) for f in fine]
    print(f"fine best by mean dev: lr {best_lr:.2e}; best by large test set: lr {FINE[int(np.argmax(ftrue))]:.2e}")
    res.update(coarse=coarse, fine=fine, best_lr=best_lr, coarse_best=float(COARSE[ib]))

    # ---- many seeds at the chosen rate
    nets, seeds = [], []
    for s in range(N_SEEDS_BEST):
        n = finetune(base, best_lr, 1000 + s)
        nets.append(n); seeds.append(evaluate(n))
    tb = np.array([e["testB"] for e in seeds]); ta = np.array([e["testA"] for e in seeds])
    dev_c = np.stack([e["dev_correct"] for e in seeds])          # (seeds, devpool) 0/1
    tau = float(tb.std(ddof=1))
    p_dev = dev_c.mean(1)
    print(f"{N_SEEDS_BEST} seeds at lr {best_lr:.2e}: test B mean {tb.mean():.4f}, seed sd tau {tau:.4f} "
          f"(range {tb.min():.4f}..{tb.max():.4f}); task A mean {ta.mean():.4f} (pretrained {a0:.4f})")
    # how often two seeds disagree on a dev example: shared errors cancel when seeds are compared
    agree = float(np.mean([np.mean(dev_c[i] == dev_c[j]) for i in range(N_SEEDS_BEST) for j in range(i)]))
    print(f"two seeds give the same right/wrong verdict on {100 * agree:.1f}% of dev examples")

    # ---- the winner's curse, measured by resampling dev sets and seed subsets
    rng = np.random.default_rng(0)
    R, N_PICK = 20000 if not QUICK else 2000, 5
    e_max5 = float(np.mean(np.max(rng.standard_normal((400000, N_PICK)), 1)))
    curse = []
    for n_dev in (300, 1200, 4800):
        obs_gain, true_gain, resid = np.empty(R), np.empty(R), np.empty(R)
        for r in range(R):
            pick = rng.choice(N_SEEDS_BEST, N_PICK, replace=False)
            dev_idx = rng.integers(0, N_DEVPOOL, n_dev)          # a fresh dev set: bootstrap from the pool
            dev = dev_c[pick][:, dev_idx].mean(1)
            w = int(np.argmax(dev))
            obs_gain[r] = dev[w] - dev.mean()
            true_gain[r] = tb[pick][w] - tb[pick].mean()
            e = dev - tb[pick]
            resid[r] = np.var(e - e.mean(), ddof=1)              # the part of the dev error that differs between seeds
        sig_eff = float(math.sqrt(resid.mean()))
        sig_bin = float(np.sqrt(np.mean(p_dev * (1 - p_dev)) / n_dev))
        tot = math.sqrt(tau ** 2 + sig_eff ** 2)
        c = {"n_dev": n_dev, "sigma_binomial": sig_bin, "sigma_eff": sig_eff,
             "obs": float(obs_gain.mean()), "true": float(true_gain.mean()),
             "obs_se": float(obs_gain.std(ddof=1) / math.sqrt(R)), "true_se": float(true_gain.std(ddof=1) / math.sqrt(R)),
             "pred_obs": e_max5 * tot, "pred_true": e_max5 * tau ** 2 / tot, "share_pred": tau ** 2 / tot ** 2,
             "share": float(true_gain.mean() / obs_gain.mean())}
        curse.append(c)
        print(f"winner's curse, dev set of {n_dev}: one model's binomial sd {sig_bin:.4f}; the noise that differs between "
              f"seeds {sig_eff:.4f}. Best of {N_PICK} by dev: dev gain {c['obs']:.5f} ± {c['obs_se']:.5f}, true gain "
              f"{c['true']:.5f} ± {c['true_se']:.5f}, real share {c['share']:.3f}; closed form {c['pred_obs']:.4f}, "
              f"{c['pred_true']:.4f}, share {c['share_pred']:.3f}")
    print(f"E[max of 5 N(0,1)] = {e_max5:.4f} (Monte Carlo, 400,000 draws; exact 1.1630)")

    # ---- merging: a uniform soup of the seeds, and a control from two different pretraining seeds
    m = evaluate(soup(nets)); m5 = evaluate(soup(nets[:5]))
    print(f"soup of all {N_SEEDS_BEST} seeds: test B {m['testB']:.4f}, task A {m['testA']:.4f}; "
          f"soup of first 5: test B {m5['testB']:.4f}; ingredients: mean {tb.mean():.4f}, best {tb.max():.4f}, first-5 mean {tb[:5].mean():.4f}")
    base2 = pretrain(1)
    other = finetune(base2, best_lr, 1000)
    ctrl = evaluate(soup([nets[0], other]))
    o = evaluate(other)
    print(f"control: average of two runs from different pretraining seeds: test B {ctrl['testB']:.4f}, task A {ctrl['testA']:.4f} "
          f"(the two runs alone: {seeds[0]['testB']:.4f} and {o['testB']:.4f})")

    res.update(seeds={"lr": best_lr, "testB": tb.tolist(), "testA": ta.tolist(), "dev300_first": [float(x) for x in dev_c[:, :N_DEV].mean(1)],
                      "tau": tau},
               curse={"R": R, "n_pick": N_PICK, "e_max5": e_max5, "agree": agree, "by_dev": curse},
               merge={"soup_all": m["testB"], "soup_all_A": m["testA"], "soup5": m5["testB"], "mean": float(tb.mean()),
                      "best": float(tb.max()), "mean5": float(tb[:5].mean()), "ctrl": ctrl["testB"], "ctrl_A": ctrl["testA"],
                      "ctrl_parts": [seeds[0]["testB"], o["testB"]]})
    out = HERE / "data/appC-toy.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"wrote {out.relative_to(HERE)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
