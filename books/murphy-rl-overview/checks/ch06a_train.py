"""Tuned comparison of five advantages for the page on Chapter 6, Sections 6.1 and 6.2, of the Murphy RL companion.

    .venv/bin/python books/murphy-rl-overview/checks/ch06a_train.py 1        # one pass over each batch
    .venv/bin/python books/murphy-rl-overview/checks/ch06a_train.py 4        # four passes, with the clip
    .venv/bin/python books/murphy-rl-overview/checks/ch06a_train.py clean    # one pass, a verifier without errors
    .venv/bin/python books/murphy-rl-overview/checks/ch06a_train.py near     # after 1: one step size below and above the chosen one

Six prompts (make 1, ..., make 6), four responses per prompt and batch, 60 batches, a verifier that errs with probability 0.1 (or 0).
Every arm gets the same 33 step sizes, 2^-4 to 2^4 in quarter octaves, on the same 800 tuning seeds. The criterion is the exact mean
P(correct) over the six prompts after the last batch. Two new batches of 1,000 seeds are then run with the chosen step size; seeds are
shared by the arms, so differences are paired. Each call adds its part to data/ch06a-train-2026-12-22.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / 'code'))
import ch06a_examples as ex  # noqa: E402

LRS = [2.0 ** (k / 4) for k in range(-16, 17)]
ARMS = [('reinforce', 0.0), ('reinforce', 1.0), ('critic', 0.0), ('rloo', 0.0), ('grpo', 0.0)]
TUNE, TEST = range(800), [range(10000, 11000), range(11000, 12000)]
BATCHES = 60
PARTS = {'1': (1, 0.1), '4': (4, 0.1), 'clean': (1, 0.0)}


def main(part):
    t0, (passes, flip) = time.time(), PARTS[part]
    path = BOOK / 'data' / 'ch06a-train-2026-12-22.json'
    out = json.loads(path.read_text()) if path.exists() else {}
    if out.get('lrs') != LRS:
        out = {'lrs': LRS, 'batches': BATCHES, 'tune_seeds': [0, 800], 'test_seeds': [[10000, 11000], [11000, 12000]], 'parts': {}}
    arms, ends = [], []
    for how, shift in ARMS:
        tune = [float(ex.train(how, lr, TUNE, BATCHES, passes=passes, flip=flip, shift=shift)[-1].mean()) for lr in LRS]
        lr, tests, end = LRS[int(np.argmax(tune))], [], []
        for seeds in TEST:
            c = ex.train(how, lr, seeds, BATCHES, passes=passes, flip=flip, shift=shift)       # [batch, seed, prompt]
            v = c.mean(2)
            tests.append({'mean': v.mean(1).round(5).tolist(), 'se': float((v[-1].std(ddof=1) / len(seeds) ** 0.5).round(5)),
                          'prompt': c[-1].mean(0).round(5).tolist(), 'stuck': float((c[-1] < 0.5).any(1).mean())})
            end.append(v[-1])
        arms.append({'how': how, 'shift': shift, 'tune': np.round(tune, 5).tolist(), 'lr': lr, 'tests': tests})
        ends.append(end)
        print(part, how, shift, 'lr', round(lr, 3), [(round(t['mean'][-1], 4), t['se'], t['stuck']) for t in tests], flush=True)
    diffs = {}
    for i, a in enumerate(ARMS):
        for j, b in enumerate(ARMS[:i]):
            if a[1] == b[1] == 0:
                d = [ends[i][k] - ends[j][k] for k in (0, 1)]
                d.append(np.concatenate(d))
                diffs[f'{a[0]} - {b[0]}'] = [[float(x.mean().round(5)), float((x.std(ddof=1) / len(x) ** 0.5).round(5))] for x in d]
    out['parts'][part] = {'passes': passes, 'flip': flip, 'arms': arms, 'paired': diffs, 'seconds': round(time.time() - t0, 1)}
    path.write_text(json.dumps(out, separators=(',', ':')) + '\n')
    for k, v in diffs.items():
        print(' ', k, v)
    print('seconds', out['parts'][part]['seconds'])


def near():
    """One pass, 2,000 further seeds: does the order survive one grid step down or up in the step size?"""
    path = BOOK / 'data' / 'ch06a-train-2026-12-22.json'
    out, seeds = json.loads(path.read_text()), range(12000, 14000)
    v = {}
    for a in out['parts']['1']['arms']:
        if a['shift'] == 0 and a['how'] != 'reinforce':
            i = LRS.index(a['lr'])
            v[a['how']] = [ex.train(a['how'], lr, seeds, BATCHES)[-1].mean(1) for lr in LRS[i - 1:i + 2]]
    res = {'seeds': [12000, 14000], 'mean': {h: [round(float(x.mean()), 5) for x in xs] for h, xs in v.items()}, 'critic_minus': {}}
    for h in ('rloo', 'grpo'):
        d = [[v['critic'][i] - v[h][j] for j in range(3)] for i in range(3)]
        res['critic_minus'][h] = [[[round(float(x.mean()), 5), round(float(x.std(ddof=1) / len(x) ** 0.5), 5)] for x in row] for row in d]
    out['near'] = res
    path.write_text(json.dumps(out, separators=(',', ':')) + '\n')
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    near() if sys.argv[1] == 'near' else main(sys.argv[1])
