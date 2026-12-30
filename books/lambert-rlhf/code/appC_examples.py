#!/usr/bin/env python3
"""Appendix C (Practical issues) implementation examples: the code shown on the companion page, runnable.

    python3 books/lambert-rlhf/code/appC_examples.py                                   # numpy examples + self-test
    uv run --no-project --with numpy --with torch python books/lambert-rlhf/code/appC_examples.py   # also the PyTorch one

The page's listings are the regions marked `# [region: name]`, copied in by tools/listings.py, so what the page
shows is what this file runs. The small tools a post-training team writes around its runs:
  gpu_hours          the compute accounting of C.1, from the Olmo 3 numbers the book quotes
  eval_stats         a benchmark score with its two standard errors: rerun noise and prompt-sampling noise (C.2)
  paired_diff        is model B better than model A on the same prompts? (C.2, C.3)
  dot_orders         why batch size and parallel layout change generations: float32 sums depend on order (C.2)
  coarse_to_fine     the learning-rate sweep of C.3: a wide log grid, then a tight window, with seeds
  selection_gain     how much of "the best seed" is real and how much is evaluation noise (C.3)
  soup               uniform weight averaging of runs from the same start (C.3, merging), PyTorch
  stable_eval_alarm  flag a broken training job from evaluations that post-training should not move (C.4)
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent


# [region: gpu_hours]
def gpu_hours(jobs, gpus, hours):
    """Compute of a stage: parallel jobs x GPUs per job x wall-clock hours."""
    return jobs * gpus * hours

# Olmo 3 Think 32B, as quoted on p. 247 (Olmo Team, 2025)
sft = gpu_hours(jobs=4, gpus=256, hours=36)          # 4 learning rates in parallel: 36,864 GPU-h
dpo_one_job = gpu_hours(jobs=1, gpus=64, hours=18)   # one sweep job; the number of jobs is not given
olmo31 = gpu_hours(jobs=1, gpus=224, hours=21 * 24)  # the extra RL for Olmo 3.1: 112,896 GPU-h
cluster = gpu_hours(jobs=1, gpus=1024, hours=56 * 24)  # the whole project's cluster time (report)
cost_usd = 2.0 * cluster                             # at $2 per H100-hour: about $2.75M
# [end]


# [region: eval_stats]
def eval_stats(correct):
    """correct: (n_prompts, k) array of 0/1 (or scores in [0, 1]), k samples per prompt (Avg@k).

    Returns the score in points and two standard errors, which answer different questions:
      se_rerun   - spread if you rerun the same prompts (sampling, temperature > 0). What Table 10 measures.
      se_prompts - spread if the benchmark had been a different draw of n prompts from the same source.
                   The one to use when claiming a model is better at the task (Miller, 2024).
    """
    correct = np.asarray(correct, float)
    n, k = correct.shape
    p_hat = correct.mean(axis=1)                         # (n,) per-prompt solve rate
    score = 100 * p_hat.mean()
    if k > 1:                                            # unbiased estimate of p(1 - p) from k samples
        within = p_hat * (1 - p_hat) * k / (k - 1)
    else:                                                # k = 1: rerun noise is not identifiable
        within = np.full(n, np.nan)
    se_rerun = 100 * math.sqrt(within.sum() / k) / n
    se_prompts = 100 * p_hat.std(ddof=1) / math.sqrt(n)  # CLT over prompts (includes the rerun noise)
    return score, se_rerun, se_prompts
# [end]


# [region: paired_diff]
def paired_diff(a, b):
    """Two models scored on the SAME prompts. a, b: (n,) per-prompt scores in [0, 1].

    Pairing cancels the part of the noise that comes from which prompts are easy: compare the
    standard error of the paired difference with the one you would get treating the runs as independent.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a                                            # (n,) per-prompt difference
    n = len(d)
    diff = 100 * d.mean()
    se_paired = 100 * d.std(ddof=1) / math.sqrt(n)
    se_unpaired = 100 * math.sqrt(a.var(ddof=1) / n + b.var(ddof=1) / n)
    return diff, se_paired, se_unpaired                  # call it a win only if |diff| > ~2 * se_paired
# [end]


# [region: nondeterminism]
def dot_orders(x, w):
    """One logit, x . w in float32, reduced in three orders, the way different kernels or batch sizes do it."""
    prod = (x * w).astype(np.float32)                    # (d,)
    seq = np.float32(0)
    for v in prod:                                       # left to right, one element at a time
        seq = np.float32(seq + v)
    split = np.float32(sum(np.float32(c.sum(dtype=np.float32)) for c in np.split(prod, 16)))   # 16 partial sums
    exact = float(np.dot(x.astype(np.float64), w.astype(np.float64)))
    return float(seq), float(split), exact
# [end]


# [region: coarse_to_fine]
def coarse_to_fine(train_and_eval, lo=1e-7, hi=1e-3, n_coarse=10, n_fine=6, seeds=3):
    """C.3: a wide log grid first, then a tight window around the best, with several seeds there.

    train_and_eval(lr, seed) -> score on the dev set (higher is better).
    """
    coarse = np.geomspace(lo, hi, n_coarse)
    c_scores = np.array([train_and_eval(lr, seed=0) for lr in coarse])
    i = int(np.argmax(c_scores))
    if i in (0, n_coarse - 1):                           # best at the edge: the grid did not bracket the optimum
        raise ValueError(f"best learning rate {coarse[i]:.1e} is at the edge of [{lo:.0e}, {hi:.0e}]; widen it")
    fine = np.geomspace(coarse[i - 1], coarse[i + 1], n_fine)   # the two neighbours bound the window
    f_scores = np.array([[train_and_eval(lr, seed=s) for s in range(seeds)] for lr in fine])   # (n_fine, seeds)
    j = int(np.argmax(f_scores.mean(axis=1)))            # choose on the seed mean, not on the luckiest seed
    return fine[j], {"coarse": (coarse, c_scores), "fine": (fine, f_scores)}
# [end]


# [region: selection_gain]
def selection_gain(tau, sigma, n_runs, e_max=None):
    """Pick the best of n_runs by a noisy evaluation. Normal model:
       true quality of a run ~ N(mu, tau^2)  (training seeds), measured = true + N(0, sigma^2)  (evaluation noise).
    Returns (gain you will see on the dev evaluation, gain that is real), both above the average run.
    """
    if e_max is None:                                    # E[max of n standard normals], by quadrature
        z = np.linspace(-8, 8, 20001)
        pdf, cdf = np.exp(-z * z / 2) / math.sqrt(2 * math.pi), 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
        e_max = float(np.sum(z * n_runs * pdf * cdf ** (n_runs - 1)) * (z[1] - z[0]))
    total = math.sqrt(tau ** 2 + sigma ** 2)
    seen = e_max * total                                 # the winner's measured lead
    real = e_max * tau ** 2 / total                      # its expected true lead: shrunk by tau^2 / (tau^2 + sigma^2)
    return seen, real
# [end]


# [region: stable_eval_alarm]
# Run-to-run standard deviation of each evaluation, in points (Table 10, p. 248).
EVAL_SD = {"MMLU": 0.22, "PopQA": 0.16, "MATH": 0.25, "GPQA": 1.48, "IFEval": 0.88}
VERY_STABLE = {"MMLU", "PopQA", "MATH"}                  # hard to move with post-training

def stable_eval_alarm(before, after, z=6.0, min_points=5.0):
    """C.4: a checkpoint whose knowledge-heavy evaluations fell far beyond their noise is probably broken.

    before, after: {eval name: score in points}. Returns the evaluations that trip the alarm.
    """
    alarms = {}
    for name in VERY_STABLE & before.keys() & after.keys():
        drop = before[name] - after[name]
        noise = math.sqrt(2) * EVAL_SD[name]             # sd of a difference of two runs
        if drop > max(z * noise, min_points):            # far outside the noise AND big enough to matter
            alarms[name] = {"drop": round(drop, 2), "in_sd": round(drop / noise, 1)}
    return alarms
# [end]


def torch_soup_example():
    import torch
    import torch.nn as nn

    # [region: soup]
    @torch.no_grad()
    def soup(state_dicts, weights=None):
        """Weighted average of models fine-tuned from the SAME starting checkpoint (a "model soup").

        Averaging only works when the runs share a start: their weights stay in one basin. Two models
        from different pretraining runs have permuted hidden units and their average is broken.
        """
        w = torch.tensor(weights or [1.0] * len(state_dicts), dtype=torch.float64)
        w = w / w.sum()
        out = {}
        for key, ref in state_dicts[0].items():
            if not torch.is_floating_point(ref):         # integer buffers (counters, ids): keep the first
                out[key] = ref.clone()
                continue
            stacked = torch.stack([sd[key].to(torch.float64) for sd in state_dicts])   # (runs, *shape)
            out[key] = torch.einsum("r,r...->...", w, stacked).to(ref.dtype)
        return out

    # Usage: model.load_state_dict(soup([run1.state_dict(), run2.state_dict(), run3.state_dict()]))
    # [end]

    torch.manual_seed(0)
    base = nn.Linear(4, 2)
    runs = []
    for s in range(3):                                   # three "fine-tunes" from the same start
        m = nn.Linear(4, 2)
        m.load_state_dict(base.state_dict())
        with torch.no_grad():
            m.weight.add_(0.1 * torch.randn(2, 4, generator=torch.Generator().manual_seed(s)))
        runs.append(m.state_dict())
    merged = soup(runs)
    mean_w = torch.stack([r["weight"] for r in runs]).mean(0)
    assert torch.allclose(merged["weight"], mean_w, atol=1e-6)
    same = soup([base.state_dict()] * 4)
    assert all(torch.equal(same[k], base.state_dict()[k]) for k in same)
    # Convex loss: by Jensen the soup's loss is at most the average of the ingredients' losses.
    x = torch.randn(256, 4, generator=torch.Generator().manual_seed(9))
    y = x @ torch.tensor([[1.0, -1.0], [0.5, 0.0], [0.0, 2.0], [-1.0, 1.0]])
    def mse(sd):
        return float(((x @ sd["weight"].T + sd["bias"] - y) ** 2).mean())
    lm, li = mse(merged), [mse(r) for r in runs]
    assert lm <= np.mean(li) + 1e-9
    print(f"torch soup: averaged weights equal the mean (max diff {float((merged['weight'] - mean_w).abs().max()):.1e}); "
          f"convex-loss check: soup MSE {lm:.4f} <= mean of ingredients {np.mean(li):.4f}")


def main():
    print("# Appendix C examples: self-test")
    # gpu_hours: the hand arithmetic of the page (and of checks/appC_evalnoise.py)
    print(f"gpu_hours: SFT {sft:,}, one DPO job {dpo_one_job:,}, Olmo 3.1 RL {olmo31:,}, cluster {cluster:,} GPU-h = ${cost_usd / 1e6:.3f}M")
    assert (sft, dpo_one_job, olmo31, cluster) == (36864, 1152, 112896, 1376256) and abs(cost_usd - 2.75e6) < 1e4

    # eval_stats: the 30-prompt benchmark of Scene 2, Avg@32. checks/appC_evalnoise.py gives 0.6333 for its rerun sd.
    ev = json.loads((HERE / "data/appC-evalnoise.json").read_text())
    p = np.array(ev["scene"]["p"])
    rng = np.random.default_rng(1)
    reruns = [eval_stats(rng.random((30, 32)) < p[:, None]) for _ in range(4000)]
    scores = np.array([r[0] for r in reruns])
    est = np.mean([r[1] for r in reruns])
    print(f"eval_stats on Scene 2's benchmark, Avg@32: score {scores.mean():.2f}; rerun sd measured over 4,000 reruns "
          f"{scores.std(ddof=1):.4f}, estimated from a single run {est:.4f} on average, closed form {ev['scene']['sd32']:.4f}; "
          f"prompt-sampling SE {np.mean([r[2] for r in reruns]):.2f} points")
    assert abs(scores.std(ddof=1) - ev["scene"]["sd32"]) < 0.03 and abs(est - ev["scene"]["sd32"]) < 0.03

    # paired_diff: two correlated models on 500 prompts; B is truly 2 points better
    diffs = []
    for s in range(400):
        g = np.random.default_rng(100 + s)
        difficulty = g.random(500)                       # shared: which prompts are easy
        a = (g.random(500) < np.clip(difficulty + 0.00, 0, 1)).astype(float)
        b = (g.random(500) < np.clip(difficulty + 0.02, 0, 1)).astype(float)
        diffs.append(paired_diff(a, b))
    d = np.array(diffs)
    print(f"paired_diff (500 prompts, true gap 2 points, 400 replications): mean gap {d[:, 0].mean():.2f}, sd of the gap "
          f"{d[:, 0].std(ddof=1):.2f}; paired SE {d[:, 1].mean():.2f}, unpaired SE {d[:, 2].mean():.2f}")
    assert abs(d[:, 1].mean() - d[:, 0].std(ddof=1)) < 0.3 and d[:, 1].mean() < d[:, 2].mean()

    # nondeterminism: a hidden size of 4,096, one logit, many random vectors
    g = np.random.default_rng(7)
    gaps = []
    for _ in range(200):
        x, w = g.standard_normal(4096).astype(np.float32), (g.standard_normal(4096) / 64).astype(np.float32)
        seq, split, exact = dot_orders(x, w)
        gaps.append(abs(seq - split))
    gaps = np.array(gaps)
    print(f"dot_orders (d = 4096, 200 logits): the two float32 orders differ on {100 * np.mean(gaps > 0):.0f}% of logits, "
          f"by {np.median(gaps):.1e} at the median and {gaps.max():.1e} at most (logits are about 1 in size)")
    assert np.mean(gaps > 0) > 0.5 and gaps.max() < 1e-4

    # coarse_to_fine on a known curve: dev score peaks at lr = 3e-5, plus seed noise
    def fake_run(lr, seed):
        g = np.random.default_rng(int(1e6 * lr) * 7 + seed)
        return 80 - 3 * (math.log10(lr) - math.log10(3e-5)) ** 2 + 0.3 * g.standard_normal()
    best, log = coarse_to_fine(fake_run)
    print(f"coarse_to_fine: coarse best {log['coarse'][0][np.argmax(log['coarse'][1])]:.1e}, chosen {best:.2e} (true optimum 3.0e-05)")
    assert 1e-5 < best < 1e-4

    # selection_gain against checks/appC_toy.py and a Monte Carlo
    toy = json.loads((HERE / "data/appC-toy.json").read_text())
    tau = toy["seeds"]["tau"]
    for c in toy["curse"]["by_dev"]:
        seen, real = selection_gain(tau, c["sigma_eff"], 5)
        assert abs(seen - c["pred_obs"]) < 1e-4 and abs(real - c["pred_true"]) < 1e-4
    g = np.random.default_rng(3)
    t = g.normal(0, 1.0, (200000, 5)); m = t + g.normal(0, 2.0, (200000, 5))
    w = m.argmax(1)
    mc_seen, mc_real = float(np.mean(m.max(1) - m.mean(1))), float(np.mean(t[np.arange(len(t)), w] - t.mean(1)))
    seen, real = selection_gain(1.0, 2.0, 5)
    print(f"selection_gain(tau=1, sigma=2, 5 runs): closed form seen {seen:.3f}, real {real:.3f}; Monte Carlo {mc_seen:.3f}, {mc_real:.3f}")
    assert abs(seen - mc_seen) < 0.02 and abs(real - mc_real) < 0.02

    # stable_eval_alarm on the toy run of checks/appC_toy.py: task A plays MMLU
    base = 100 * toy["meta"]["baseA"]
    good = 100 * float(np.mean(toy["seeds"]["testA"]))
    broken = 100 * float(np.mean([r["testA"] for r in toy["coarse"][6]["runs"]]))   # lr 4.6e-3
    ok = stable_eval_alarm({"MMLU": base, "GPQA": 40.0}, {"MMLU": good, "GPQA": 43.0})
    bad = stable_eval_alarm({"MMLU": base, "GPQA": 40.0}, {"MMLU": broken, "GPQA": 41.0})
    print(f"stable_eval_alarm: chosen run ({base:.1f} -> {good:.1f}) {ok or 'no alarm'}; lr 4.6e-3 run ({base:.1f} -> {broken:.1f}) {bad}")
    assert not ok and "MMLU" in bad

    try:
        torch_soup_example()
    except ImportError:
        print("torch not installed: skipped the PyTorch example (run with uv, see the top of this file)")


if __name__ == "__main__":
    main()
