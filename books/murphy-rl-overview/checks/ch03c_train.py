"""Algorithm 11 (soft actor-critic) on a one-dimensional problem whose exact answer is known from dynamic programming.

    .venv/bin/python books/murphy-rl-overview/checks/ch03c_train.py

Twenty independent runs are trained side by side as batched networks, once with two critics and once with one. The two
versions share seeds: the same initial actor and first critic, the same exploration, model and minibatch noise. Writes
data/ch03c-sac-2026-12-22.json. The checks script reruns a few seeds with train() and compares.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / 'code'))
import ch03c_examples as ex  # noqa: E402

# The problem: stand on the segment [-1, 1], push with a in (-1, 1), be paid for standing near 0.5. Ours.
GAMMA, ALPHA, PUSH, WIND, NOISE = 0.9, 0.1, 0.5, 0.1, 0.5
CFG = dict(steps=4000, batch=64, hidden=32, lr_q=2e-3, lr_pi=1e-3, rho=0.98, warm=200, marks=[0, 250, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000])


def reward(s, a):
    return -(s - 0.5) ** 2 - 0.05 * a ** 2


# ---------------------------------------------------------------- exact answers on a fine grid
S = np.linspace(-1, 1, 101)
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(9)
GH_W = GH_W / GH_W.sum()
E_X, E_W = np.polynomial.hermite_e.hermegauss(48)
E_W = E_W / E_W.sum()


def expected_next(V, a):
    """E[V(s2)] for actions a[len(S), K], linear interpolation between grid states."""
    s2 = np.clip(S[:, None, None] + PUSH * a[:, :, None] + WIND * GH_X, -1, 1)
    return np.interp(s2, S, V) @ GH_W


def optimal(alpha=ALPHA, K=800, tol=1e-9):
    """Soft value iteration over all densities on (-1, 1), midpoint rule in the action."""
    a = np.broadcast_to((np.arange(K) + 0.5) / K * 2 - 1, (len(S), K))
    V = np.zeros(len(S))
    while True:
        Q = reward(S[:, None], a) + GAMMA * expected_next(V, a)
        top = Q.max(axis=1)
        new = top + alpha * np.log(np.exp((Q - top[:, None]) / alpha).sum(axis=1) * 2 / K)
        if np.abs(new - V).max() < tol:
            return new, a[0], np.exp((Q - new[:, None]) / alpha)
        V = new


def squashed(mu, log_std):
    u = mu[:, None] + np.exp(log_std)[:, None] * E_X
    a = np.tanh(u)
    logp = -0.5 * E_X ** 2 - log_std[:, None] - 0.5 * math.log(2 * math.pi) - 2 * (math.log(2) - u - np.logaddexp(0, -2 * u))
    return a, logp


def evaluate(mu, log_std, alpha=ALPHA, tol=1e-9):
    """Soft value of the squashed Gaussian policy with these parameters at every grid state; also Q at its 48 nodes."""
    a, logp = squashed(mu, log_std)
    r = reward(S[:, None], a)
    V = np.zeros(len(S))
    while True:
        Q = r + GAMMA * expected_next(V, a)
        new = (Q - alpha * logp) @ E_W
        if np.abs(new - V).max() < tol:
            return new, Q, a, logp
        V = new


# ---------------------------------------------------------------- training
def train(seeds, n_critics, cfg=CFG):
    B, H = len(seeds), cfg['hidden']
    gens = [torch.Generator().manual_seed(1000 + s) for s in seeds]
    rand = lambda *shape: torch.stack([torch.randn(*shape, generator=g) for g in gens])

    def nets(d_in, d_out, tag):
        n = ex.Nets(B, d_in, d_out, H, torch.Generator().manual_seed(0))
        with torch.no_grad():
            for k, w in enumerate(n.W):
                for b, s in enumerate(seeds):
                    w[b] = torch.randn(w.shape[1:], generator=torch.Generator().manual_seed(10_000 * s + 100 * tag + k)) / math.sqrt(w.shape[1])
            if tag == 0:
                n.W[2].mul_(0.1)
        return n
    actor, critics, targets = nets(1, 2, 0), [nets(2, 1, 1 + i) for i in range(n_critics)], [nets(2, 1, 1 + i) for i in range(n_critics)]
    opt_pi = torch.optim.Adam(actor.parameters(), lr=cfg['lr_pi'])
    opt_q = torch.optim.Adam([w for c in critics for w in c.parameters()], lr=cfg['lr_q'])
    T = cfg['steps']
    buf = torch.zeros(B, T, 4)
    s = torch.zeros(B, 1, 1)
    out = {'gap': [], 'bias': [], 'mu': [], 'std': []}
    grid = torch.tensor(S, dtype=torch.float32)[None, :, None].expand(B, -1, 1)
    vstar = optimal()[0]

    def record():
        with torch.no_grad():
            mu, ls = [z.squeeze(-1).double().numpy() for z in actor(grid).chunk(2, -1)]
        gaps, biases = [], []
        for b in range(B):
            V, Q, a, _ = evaluate(mu[b], ls[b])
            x = torch.tensor(np.stack([np.repeat(S, a.shape[1]), a.ravel()], 1), dtype=torch.float32)[None].expand(B, -1, -1)
            with torch.no_grad():
                qh = torch.stack([c(x)[b, :, 0] for c in critics]).mean(0).double().numpy().reshape(a.shape)
            gaps.append(np.mean(vstar - V))
            biases.append(np.mean((qh - Q) @ E_W))
        out['gap'].append(gaps); out['bias'].append(biases)
        out['mu'].append(mu[0].tolist()); out['std'].append(np.exp(ls[0]).tolist())
    for t in range(T):
        if t in cfg['marks']:
            record()
        z = rand(4, 1)                                       # exploration, wind, reward noise, restart
        with torch.no_grad():
            mu, ls = actor(s).chunk(2, -1)
            a, _ = ex.sample_action(mu, ls, z[:, 0:1])
        r = reward(s, a) + NOISE * z[:, 2:3]
        s2 = (s + PUSH * a + WIND * z[:, 1:2]).clamp(-1, 1)
        buf[:, t] = torch.cat([s, a, r, s2], -1)[:, 0]
        s = s2
        if t % 20 == 19:                                     # start somewhere new; the task itself does not end here
            s = (2 * torch.special.ndtr(z[:, 3:4]) - 1)
        if t < cfg['warm']:
            continue
        eps = rand(2, cfg['batch'], 1)
        idx = torch.stack([torch.randint(0, t + 1, (2, cfg['batch']), generator=g) for g in gens])
        take = lambda k: torch.gather(buf, 1, idx[:, k, :, None].expand(-1, -1, 4)).split(1, -1)
        ex.update_critics(critics, targets, actor, opt_q, take(0), ALPHA, GAMMA, cfg['rho'], eps[:, 0])
        ex.update_actor(critics, actor, opt_pi, take(1)[0], ALPHA, eps[:, 1])
    record()
    return {k: np.array(v) for k, v in out.items()}


if __name__ == '__main__':
    torch.set_num_threads(2)
    seeds, res = list(range(20)), {}
    for n in (2, 1):
        t0 = time.time()
        res[n] = train(seeds, n)
        g, b = res[n]['gap'], res[n]['bias']
        se = lambda x: x.std(ddof=1) / len(x) ** 0.5
        print(f'{n} critic(s): {time.time() - t0:.0f} s')
        for m, gg, bb in zip(CFG['marks'], g, b):
            print(f'  step {m:5d}: V* - V_pi = {gg.mean():.4f} (se {se(gg):.4f}), critic error {bb.mean():+.4f} (se {se(bb):.4f})')
    d = {'about': 'checks/ch03c_train.py, seeds 0 to 19, run on 2026-12-22', 'cfg': CFG,
         'runs': {str(n): {k: np.round(v, 5).tolist() for k, v in res[n].items()} for n in res}}
    (BOOK / 'data' / 'ch03c-sac-2026-12-22.json').write_text(json.dumps(d, separators=(',', ':')) + '\n')
