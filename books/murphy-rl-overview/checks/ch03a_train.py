"""Train the deterministic actor-critic methods of Section 3.2.6 on a problem with a known optimum. Slow part of the ch03a checks.

    .venv/bin/python books/murphy-rl-overview/checks/ch03a_train.py            # writes data/ch03a-td3-2026-12-22.json, a few minutes with two processes
    imported by ch03a_checks.py, which reruns one short setting and compares

World: s' = s + a, reward -(s^2 + a^2) + noise, gamma = 0.9, start s ~ U(-1.5, 1.5), |a| <= 2. The best controller is a = -k* s with
k* = 0.588; it never reaches the action limit from these starts, so the limit does not change the optimum.
All runs of a setting train at the same time: every parameter tensor has a leading axis for the run, and runs do not interact.
"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / 'code'))
import ch03a_examples as ex  # noqa: E402

GAMMA, LIMIT, NOISE_R, NOISE_A, HIDDEN, BATCH = 0.9, 2.0, 0.5, 0.3, 32, 64
STARTS = torch.linspace(-1.5, 1.5, 31)
OUT = BOOK / 'data' / 'ch03a-td3-2026-12-22.json'


def mlp(runs, n_in, gen):
    """Two hidden layers. The last layer starts small, so that outputs start near 0."""
    out = []
    for a, b, scale in ((n_in, HIDDEN, 1.0), (HIDDEN, HIDDEN, 1.0), (HIDDEN, 1, 0.1)):
        bound = scale / a ** 0.5
        out += [(torch.rand(runs, a, b, generator=gen) * 2 - 1) * bound, (torch.rand(runs, 1, b, generator=gen) * 2 - 1) * bound]
    return [p.requires_grad_() for p in out]


def forward(p, x):                                         # x: [runs, batch, n_in]
    h = torch.relu(x @ p[0] + p[1])
    h = torch.relu(h @ p[2] + p[3])
    return (h @ p[4] + p[5])[..., 0]


def actor_of(p):
    return lambda s: LIMIT * torch.tanh(forward(p, s[..., None]))


def critic_of(p):
    return lambda s, a: forward(p, torch.stack([s, a], dim=-1))


def clone(p):
    return [q.detach().clone() for q in p]


def true_value(actor, starts, steps=120):
    """Discounted return of the deterministic policy from each start, without reward noise."""
    with torch.no_grad():
        s, total = starts.clone(), torch.zeros_like(starts)
        for t in range(steps):
            a = actor(s)
            total += GAMMA ** t * -(s ** 2 + a ** 2)
            s = s + a
    return total


def optimum():
    k = np.linspace(0.3, 0.9, 600001)
    P = ex.cost_to_go(k, GAMMA)
    return float(k[P.argmin()]), float(P.min())


def train(kind, runs, steps, seed, marks):
    """kind: 'ddpg', 'td3', or 'printed' (TD3 with the squared objective of Algorithm 8, line 26)."""
    torch.manual_seed(seed)                                # used by td3_target
    gen = torch.Generator().manual_seed(seed)
    theta, w = mlp(runs, 1, gen), [mlp(runs, 2, gen), mlp(runs, 2, gen)]
    theta_bar, w_bar = clone(theta), [clone(q) for q in w]
    opt_a = torch.optim.Adam(theta, lr=1e-3)
    opt_c = [torch.optim.Adam(q, lr=3e-3) for q in w]
    buf = torch.zeros(4, steps, runs)
    s = torch.rand(runs, generator=gen) * 3 - 1.5
    start = STARTS.expand(runs, -1)
    _, P = optimum()
    row = torch.arange(runs)[:, None]
    out = {'gap': [], 'bias': []}
    for n in range(steps):
        with torch.no_grad():
            a = actor_of(theta)(s[:, None])[:, 0]
            a = (a + NOISE_A * torch.randn(runs, generator=gen)).clamp(-LIMIT, LIMIT)
            r = -(s ** 2 + a ** 2) + NOISE_R * torch.randn(runs, generator=gen)
            s2 = s + a
        buf[:, n] = torch.stack([s, a, r, s2])
        # a time limit of 10 steps restarts the world. It is a cut and not an end, so the target still bootstraps from s2.
        s = torch.rand(runs, generator=gen) * 3 - 1.5 if n % 10 == 9 else s2
        if n >= BATCH:
            for g in range(2):                             # G = 2 critic updates per environment step
                i = torch.randint(0, n + 1, (runs, BATCH), generator=gen)
                bs, ba, br, bs2 = (buf[j].T[row, i] for j in range(4))
                if kind == 'ddpg':
                    with torch.no_grad():
                        y = br + GAMMA * critic_of(w_bar[0])(bs2, actor_of(theta_bar)(bs2))
                else:
                    y = ex.td3_target(br, bs2, actor_of(theta_bar), [critic_of(q) for q in w_bar], GAMMA, 0.2, 0.5, LIMIT)
                for c in range(1 if kind == 'ddpg' else 2):
                    loss = ((critic_of(w[c])(bs, ba) - y) ** 2).mean(1).sum()
                    opt_c[c].zero_grad(); loss.backward(); opt_c[c].step()
                    ex.ema(w_bar[c], w[c], 0.99)
                if kind == 'ddpg' or g == 1:               # DDPG moves the actor after every critic update, TD3 after the last
                    if kind == 'printed':
                        loss = -(critic_of(w[0])(bs, actor_of(theta)(bs)) ** 2).mean(1).sum()
                    else:
                        loss = runs * ex.actor_loss(bs, actor_of(theta), critic_of(w[0]))
                    opt_a.zero_grad(); loss.backward(); opt_a.step()
                    ex.ema(theta_bar, theta, 0.99)
        if n + 1 in marks:
            V = true_value(actor_of(theta), start)
            with torch.no_grad():
                q = critic_of(w[0])(start, actor_of(theta)(start))
            out['gap'].append(((-P * start ** 2) - V).mean(1).tolist())
            out['bias'].append((q - V).mean(1).tolist())
    return out


MARKS = [100, 200, 300, 500, 1000, 2000, 3000]
RUNS, SEEDS, PRINTED = 40, [*range(8), 101, 202, 303], [0, 1, 101]      # eleven batches of 40 runs, all reported; three of them for the printed objective


def batch(seed):
    """One batch of 40 runs of each method. The two methods share the seed, so run i has the same first weights and starts."""
    torch.set_num_threads(3)
    kinds = ('ddpg', 'td3') + (('printed',) if seed in PRINTED else ())
    return seed, {kind: train(kind, RUNS, max(MARKS), seed, MARKS) for kind in kinds}


def main():
    k, P = optimum()
    t0 = time.time()
    with mp.get_context('spawn').Pool(2, maxtasksperchild=1) as pool:
        parts = dict(pool.imap_unordered(batch, SEEDS, chunksize=1))
    res = {'marks': MARKS, 'runs_per_seed': RUNS, 'seeds': SEEDS, 'printed_seeds': PRINTED, 'k': k, 'P': P, 'wall_seconds': round(time.time() - t0)}
    for kind in ('ddpg', 'td3', 'printed'):                  # [mark][run], the runs of the seeds one after the other
        seeds = PRINTED if kind == 'printed' else SEEDS
        res[kind] = {key: [[float(f'{v:.6g}') for q in seeds for v in parts[q][kind][key][m]] for m in range(len(MARKS))] for key in ('gap', 'bias')}
    OUT.write_text(json.dumps(res))
    print(f'k* = {k:.4f}, P* = {P:.4f}; wrote {OUT.relative_to(BOOK)} in {res["wall_seconds"]} s')


if __name__ == '__main__':
    main()
