"""The repeated random runs of the page on multi-agent algorithms (Chapter 5, Section 5.3). About three minutes on a laptop.

    .venv/bin/python books/murphy-rl-overview/checks/ch05b_train.py

Writes data/ch05b-runs-2026-12-22.json. With the argument `setups` it repeats the mixing networks for four setups (width and
start scale of the parameters, two step sizes each) and writes data/ch05b-setups-2026-12-22.json, about two minutes more. Every experiment has two batches of new seeds, so that an order between
methods can be confirmed before it is quoted. checks/ch05b_checks.py reads the file and repeats a few runs.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / 'code'))
import ch05b_examples as ex  # noqa: E402

torch.set_num_threads(4)
EPS = (1.0, 0.5, 0.3, 0.1)


def iql(seed, eps):
    Q = ex.independent_q(eps, 20000, np.random.default_rng(seed))
    return [float(Q[0][0, 1]), float(ex.greedy_return(Q))]


def actor_critic(seed, critic, K):
    pi, _ = ex.maa2c(6000, np.random.default_rng(seed), K, 0.05, critic)
    J = pi[0, 0, 0] * 7 + pi[0, 0, 1] * (pi[0, 2] @ ex.TWO_STEP[2] @ pi[1, 2])
    return [float(pi[0, 0, 1]), float(J)]


def setups(runs=100):
    """Is a count for the mixing network a fact about QMIX or about one way to start it?"""
    out = {}
    for hidden in (32, 8):
        for scale in (0.3, 1.0):
            for lr in (0.01, 0.03):
                row = {}
                for name, p in (('p4', 4.0), ('p12', 12.0), ('p20', 20.0)):
                    fits = [ex.train_mixer(ex.penalty_game(p), s, runs, 3000, lr, hidden, scale) for s in (11, 12)]
                    row[name] = [sum(q == (0, 0) for q in f[1]) for f in fits]
                    if name == 'p12':
                        row['p12 best fit'] = [sum(q == (0, 0) and bool(v < 300) for q, v in zip(f[1], f[2])) for f in fits]
                Q = [ex.train_two_step(s, False, runs, 4000, lr, 100, hidden, scale) for s in (11, 12)]
                row['two'] = [int((q[:, 0].max(2).argmax(1) == 1).sum()) for q in Q]
                out[f'width {hidden}, scale {scale}, lr {lr}'] = row
                print(hidden, scale, lr, row, flush=True)
    return out


def mixing(seed, runs=100):
    out = {}
    for name, M, right in (('game B', ex.TWO_STEP[2], (1, 1)), ('p4', ex.penalty_game(4.0), (0, 0)),
                           ('p12', ex.penalty_game(), (0, 0)), ('p20', ex.penalty_game(20.0), (0, 0))):
        for lr in (0.01, 0.03):
            F, pairs, loss = ex.train_mixer(M, seed, runs, 3000, lr)
            out[f'{name}, lr {lr}'] = dict(right=sum(p == right for p in pairs), loss=sorted(round(float(v), 2) for v in loss))
    for add in (True, False):
        for lr in (0.01, 0.03):
            Q = ex.train_two_step(seed, add, runs, 4000, lr)
            enter = Q[:, 0].max(2)
            out[f'two-step, {"sum" if add else "mixing"}, lr {lr}'] = dict(
                enters_B=int((enter.argmax(1) == 1).sum()), start=np.median(enter, 0).round(3).tolist(), B=np.median(Q[:, 2], 0).round(3).tolist())
    return out


if __name__ == '__main__':
    t = time.time()
    if sys.argv[1:] == ['setups']:
        out = setups()
        (BOOK / 'data' / 'ch05b-setups-2026-12-22.json').write_text(json.dumps(dict(counts=out, runs=100, seconds=round(time.time() - t))) + '\n')
        sys.exit()
    res = {'iql': {}, 'maa2c': {}, 'mixing': {}}
    for b in (0, 1):
        for e in EPS:
            res['iql'][f'{e}, batch {b}'] = [iql(1000 * b + s, e) for s in range(20)]
        for critic, K in ((0.05, 32), (0.05, 256), (2.0, 32), (2.0, 256)):
            res['maa2c'][f'critic {critic}, K {K}, batch {b}'] = [actor_critic(1000 * b + s, critic, K) for s in range(40)]
        res['mixing'][f'batch {b}'] = mixing(1 + b)
        print('batch', b, round(time.time() - t), 's')
    res['seconds'] = round(time.time() - t)
    (BOOK / 'data' / 'ch05b-runs-2026-12-22.json').write_text(json.dumps(res) + '\n')
    for k, v in {**res['iql'], **res['maa2c']}.items():
        v = np.array(v)
        print(k, 'mean', v.mean(0).round(3), 'se', (v.std(0, ddof=1) / len(v) ** 0.5).round(3))
    for k, v in res['mixing'].items():
        print(k, {a: ({'right': b['right'], 'median loss': b['loss'][50]} if 'right' in b else b) for a, b in v.items()})
