"""Every number on the "LLMs for RL, and an Implementation" page (Sections 6.3 and 6.4) of the Murphy RL companion.

    .venv/bin/python books/murphy-rl-overview/checks/ch06b_checks.py > books/murphy-rl-overview/data/ch06b-checks-2026-12-22.txt

Writes assets/ch06b-data.js (window.CH06B). The long training runs were made by ch06b_train.py and are read from data/; this
script checks the file, repeats a short piece of one run, and works out everything else. About a minute on a laptop.
"""
import copy
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy import integrate, stats

BOOK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BOOK / 'code'), str(BOOK / 'checks')]
import ch06b_examples as E  # noqa: E402
import ch06b_train as R  # noqa: E402

DATA = {}
N, T, G9 = E.N, E.TURNS, 0.9
RUNS = json.loads((BOOK / 'data' / 'ch06b-runs-2026-12-22.json').read_text())
text = lambda ids: ''.join(E.VOCAB[i] for i in ids)
ids = lambda s: [E.ID[c] for c in s]


def section(title):
    print(f'\n== {title}')


def r(x, k=4):
    return np.round(np.asarray(x, float), k).tolist()


def mean_se(x):
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / len(x) ** 0.5


def pick(model, batch):
    return model(batch['x']).gather(-1, batch['y'][..., None])[..., 0]


# ---------------------------------------------------------------- 6.4.6: the game and its optimum
def policy_value(rule, gamma):
    """Exact value, reward and turns of a deterministic rule(lo, hi, turn, last) -> guess (the rule may ignore the hints)."""
    J = rew = turns = found = 0.0
    for s in range(1, N + 1):
        lo, hi, last = 1, N, None
        for t in range(1, T + 1):
            g = rule(lo, hi, t, last)
            last = g
            _, rr, done = E.step(s, t, f'{g}.')
            if done:
                J, rew, turns, found = J + gamma ** (t - 1) * rr, rew + rr, turns + t, found + (g == s)
                break
            lo, hi = (max(lo, g + 1), hi) if s > g else (lo, min(hi, g - 1))
    return [v / N for v in (J, rew, turns, found)]


def fewest_turns(n):
    """Expected number of guesses of the best strategy on n numbers without a limit: fill a binary tree level by level."""
    total, level, left = 0, 1, n
    while left:
        k = min(left, 2 ** (level - 1))
        total, left, level = total + k * level, left - k, level + 1
    return total / n


def optimum():
    section('6.4.6 the optimum of GuessTheNumber-v0-easy: 1..10, four turns')
    v, g = E.best(1, N, 1, G9)
    print(f'  discount 0.9: value {v:.4f}, best first guesses {g};  discount 1: value {E.best(1, N, 1, 1.0)[0]:.4f}, best first guesses {E.best(1, N, 1, 1.0)[1]}')
    by_first = []
    for first in range(1, N + 1):
        J, m = 1.0, N
        parts = [(1, first - 1), (first + 1, N)]
        J1 = J + sum((b - a + 1) * E.best(a, b, 2, 1.0)[0] for a, b in parts if a <= b)
        J9 = J + sum((b - a + 1) * G9 * E.best(a, b, 2, G9)[0] for a, b in parts if a <= b)
        by_first.append([J1 / m, J9 / m])
        print(f'    first guess {first:2d}: best reward {J1 / m:.4f}, best discounted return {J9 / m:.4f}')
    mid = lambda lo, hi, t, last: (lo + hi) // 2
    rules = {'halve the interval': mid, 'count up from 1': lambda lo, hi, t, last: t, 'always say 5': lambda lo, hi, t, last: 5,
             'first 3, then halve': lambda lo, hi, t, last: 3 if t == 1 else (lo + hi) // 2}
    DATA['rules'] = {}
    for k, f in rules.items():
        J, rew, tu, fo = policy_value(f, G9)
        DATA['rules'][k] = r([J, rew, tu, fo])
        print(f'    {k:20s}: discounted {J:.4f}  reward {rew:.4f}  turns {tu:.2f}  found {fo:.2f}')
    assert abs(DATA['rules']['halve the interval'][0] - v) < 1e-4
    counts = [1, 2, 4, 3]
    assert sum(counts) == 10 and sum((i + 1) * c for i, c in enumerate(counts)) == 29
    var = sum((i + 1) ** 2 * c for i, c in enumerate(counts)) / 10 - 2.9 ** 2
    print(f'  turns of the optimum: 1 number in one turn, 2 in two, 4 in three, 3 in four: mean 2.9, standard deviation {var ** .5:.3f}')
    print(f'    standard error of a mean over 32 games {(var / 32) ** .5:.3f}, over 64 games {(var / 64) ** .5:.3f}')
    for n in (10, 15, 50):
        print(f'    n = {n}: fewest expected turns {fewest_turns(n):.3f}, log2(n) = {math.log2(n):.3f}, worst case {math.ceil(math.log2(n + 1))}')

    @lru_cache(None)
    def brute(n):       # independent: dynamic programming over all first guesses
        return 0.0 if n == 0 else 1 + min((k * brute(k) + (n - 1 - k) * brute(n - 1 - k)) / n for k in range(n))
    assert all(abs(brute(n) - fewest_turns(n)) < 1e-12 for n in range(1, 101))
    assert all(fewest_turns(n) < math.log2(n) for n in range(5, 101)) and fewest_turns(4) == 2.0 and fewest_turns(3) > math.log2(3)
    print('    fewest expected turns < log2(n) for every n from 5 to 100 (equal at n = 4, larger for 2 and 3); checked against a DP')
    low = 0.3 / (var / 64) ** .5
    games = np.array([1.0])                     # exact: the distribution of the total number of turns over 64 games
    for _ in range(64):
        games = np.convolve(games, [0] + [c / 10 for c in counts])
    one = games[:int(2.6 * 64) + 1].sum()
    twenty = 1 - (1 - one) ** 20
    assert abs(games.sum() - 1) < 1e-12 and round(1 / one, -1) == 150 and round(1 / twenty) == 8
    print(f'    a mean of 2.6 over 64 games lies {low:.2f} standard errors below 2.9: exact chance of 2.6 or less {one:.4f} for one step (1 in {1 / one:.0f}), {twenty:.3f} for the lowest of 20 (1 in {1 / twenty:.1f})')

    def wasted(n, turns, gamma):   # w-tree tries only guesses that can be right: is a guess that cannot be right ever better?
        V = [max(sum(1 - abs(k - j) / (n - 1) for j in range(m)) for k in range(m)) / m if m else 0 for m in range(n + 1)]
        for _ in range(turns - 1):
            W = [0] + [max((1 + gamma * (k * V[k] + (m - 1 - k) * V[m - 1 - k])) / m for k in range(m)) for m in range(1, n + 1)]
            if any(gamma * V[m] > W[m] + 1e-12 for m in range(1, n + 1)):
                return True
            V = W
        return False
    assert not any(wasted(n, 8, g / 20) for n in range(2, 51) for g in range(10, 21))
    print('    a guess that cannot be right never beats the best of the others: n = 2 to 50, up to 8 turns, gamma 0.5 to 1')
    DATA['opt'] = dict(J=round(v, 4), byFirst=r(by_first), turns=2.9)


# ---------------------------------------------------------------- 6.3
def preprocessing():
    section('6.3.1 the parser as a preprocessor')
    sizes = [len(level) for level in R.H]
    states = [sorted({E.parse(h)[:2] for h, _ in level}) for level in R.H]
    print('  prompts that can occur, by turn:', sizes, 'sum', sum(sizes), '; intervals:', [len(s) for s in states], 'sum', sum(map(len, states)))
    for t, level in enumerate(R.H, 1):
        for h, fit in level:
            lo, hi, turn = E.parse(h)
            assert (lo, hi, turn) == (fit[0], fit[-1], t) and len(fit) == hi - lo + 1

    @lru_cache(None)
    def V(h):           # optimal value on raw prompts, all ten guesses allowed, sensible or not
        fit = FIT[h]
        t = E.parse(h)[2]
        out = []
        for g in range(1, N + 1):
            v = 0.0
            for hint, S in (('<', [s for s in fit if s < g]), ('>', [s for s in fit if s > g])):
                if S:
                    v += sum(E.step(s, t, f'{g}.')[1] for s in S) if t == T else G9 * len(S) * V(h + f'{g}.{hint}')
            out.append((v + (g in fit)) / len(fit))
        return max(out)
    FIT = {h: fit for level in R.H for h, fit in level}
    print(f'  optimal value on the raw prompts {V("?"):.6f}, on the intervals {E.best(1, N, 1, G9)[0]:.6f}')
    assert abs(V('?') - E.best(1, N, 1, G9)[0]) < 1e-12
    DATA['prompts'] = [sum(sizes), sum(map(len, states))]
    # the prompt '?5.>8.<' has company: how many prompts lead to (6, 7) at turn 3?
    print('  prompts of turn 3 that mean "6 or 7":', sum(E.parse(h)[:2] == (6, 7) for h, _ in R.H[2]))
    DATA['same67'] = [h for h, _ in R.H[2] if E.parse(h)[:2] == (6, 7)]
    print('   ', DATA['same67'])


def rewards():
    section('6.3.2 reward functions scored by an exact inner loop')
    DATA['rewards'] = []
    for name, f in E.REWARDS.items():
        for gamma in (1.0, 0.9):
            v, t, w = E.inner_loop(f, gamma)
            DATA['rewards'].append([name, gamma, *r([v, *t, *w])])
            print(f'  {name:15s} gamma {gamma}: value {v:.4f}  turns {t[0]:.2f} to {t[1]:.2f}  found {w[0]:.2f} to {w[1]:.2f}')
    # what the optimal policy for "close" does from the start: follow it for every secret
    f = E.REWARDS['close']

    @lru_cache(None)
    def Q(lo, hi, t):
        m, out = hi - lo + 1, {}
        for g in range(1, N + 1):
            v = sum(f(g, s, t == T) for s in range(lo, hi + 1)) / m
            if t < T:
                v += sum((b - a + 1) / m * max(Q(a, b, t + 1).values()) for a, b in ((lo, min(hi, g - 1)), (max(lo, g + 1), hi)) if a <= b)
            out[g] = v
        return out
    plays = []
    for s in range(1, N + 1):
        lo, hi, seq, tot = 1, N, [], 0.0
        for t in range(1, T + 1):
            q = Q(lo, hi, t)
            top = [g for g in q if q[g] > max(q.values()) - 1e-12]
            g = top[0]
            seq.append(g)
            tot += f(g, s, t == T)
            if g == s:
                break
            lo, hi = (max(lo, g + 1), hi) if s > g else (lo, min(hi, g - 1))
        plays.append([s, seq, round(tot, 3)])
    print('  best play for "close", gamma 1 (lowest guess on ties):', plays)
    print('  first guesses and their values:', {g: round(v, 4) for g, v in Q(1, N, 1).items()})
    DATA['closePlays'] = plays
    assert plays[1][1] == [4, 4, 4, 2]

    # independent: the state is the set of possible secrets, and the four reward functions are written out again
    near = lambda g, s: 1 - abs(g - s) / 9
    again = {'found': lambda g, s, last: 1.0 if g == s else 0.0, 'found or close': lambda g, s, last: near(g, s) if last or g == s else 0.0,
             'close': lambda g, s, last: near(g, s), 'cost per turn': lambda g, s, last: -1.0}

    def by_sets(h, gamma):
        @lru_cache(None)
        def V(S, t):
            out = []
            for g in range(1, 11):
                v, tu, w = sum(h(g, s, t == 4) for s in S) / len(S), [1, 1], [(g in S) / len(S)] * 2
                for A in (frozenset(s for s in S if s < g), frozenset(s for s in S if s > g)) if t < 4 else ():
                    if A:
                        sub, p = V(A, t + 1), len(A) / len(S)
                        v, tu, w = v + gamma * p * sub[0], [x + p * y for x, y in zip(tu, sub[1:3])], [x + p * y for x, y in zip(w, sub[3:])]
                out.append((v, *tu, *w))
            best = max(o[0] for o in out)
            tie = [o for o in out if o[0] > best - 1e-12]
            return best, min(o[1] for o in tie), max(o[2] for o in tie), min(o[3] for o in tie), max(o[4] for o in tie)
        return V(frozenset(range(1, 11)), 1)
    for name, gamma, *row in DATA['rewards']:
        assert max(abs(a - b) for a, b in zip(row, by_sets(again[name], gamma))) < 1e-3, (name, gamma)
    print('  the same rows from a second program whose state is the set of possible secrets')
    halve = [0.0, 0.0]
    for s in range(1, N + 1):
        lo, hi = 1, N
        for t in range(1, T + 1):
            g = (lo + hi) // 2
            halve[0] += f(g, s, t == T) / N
            if g == s:
                break
            lo, hi = (g + 1, hi) if s > g else (lo, g - 1)
    print(f'  halving earns {halve[0]:.4f} under "close" with gamma 1, the best policy for it {E.inner_loop(f, 1.0)[0]:.4f}')
    DATA['closeHalve'] = round(halve[0], 4)


def world_models():
    section('6.3.3 WorldCoder and REx: which program next?')
    # unit tests: ten recorded transitions of the hint rule; three candidate programs
    tests = [(s, g) for s, g in ((7, 5), (7, 8), (7, 7), (2, 5), (2, 1), (2, 2), (10, 4), (10, 10), (4, 9), (4, 3))]
    truth = lambda s, g: '=' if s == g else '<' if s < g else '>'
    progs = {'right': truth, 'no equality': lambda s, g: '<' if s < g else '>', 'swapped': lambda s, g: '=' if s == g else '>' if s < g else '<'}
    rate = {k: sum(f(s, g) == truth(s, g) for s, g in tests) / len(tests) for k, f in progs.items()}
    print('  pass rates on ten recorded transitions:', rate)
    assert rate == {'right': 1.0, 'no equality': 0.7, 'swapped': 0.3}

    def chance(ab):     # probability that each Beta sample is the largest
        out = []
        for i, (a, b) in enumerate(ab):
            f = lambda x: stats.beta.pdf(x, a, b) * np.prod([stats.beta.cdf(x, *q) for j, q in enumerate(ab) if j != i])
            out.append(integrate.quad(f, 0, 1, limit=200)[0])
        return out
    A, B = rate['no equality'], rate['swapped']
    for C in (1, 5, 20):
        sv = [(C + C * h, C + C * (1 - h)) for h in (A, B)]
        rx = [(1 + C * h, 1 + C * (1 - h)) for h in (A, B)]
        used = [(1 + C * A, 1 + C * (1 - A) + 10), (1 + C * B, 1 + C * (1 - B))]
        print(f'  C = {C:2d}: means survey {[round(a / (a + b), 3) for a, b in sv]}, REx {[round(a / (a + b), 3) for a, b in rx]};'
              f' P(choose 0.7 rather than 0.3): survey {chance(sv)[0]:.3f}, REx {chance(rx)[0]:.3f}, REx after ten failed repairs of it {chance(used)[0]:.3f}')
        if C == 5:
            DATA['beta'] = dict(C=C, survey=r(chance(sv)[0], 3), rex=r(chance(rx)[0], 3), used=r(chance(used)[0], 3))
        assert abs(sum(chance(sv)) - 1) < 1e-6


def saycan(base):
    section('6.3.4 a proposal model times a value function')
    prompt = '?5.>8.<'
    lp = R.guess_probs(R.VecLM(base.state_dict(), 1), [prompt])[0, 0].numpy()
    lo, hi, t = E.parse(prompt)
    Q = []
    for g in range(1, N + 1):
        m = hi - lo + 1
        v = float(lo <= g <= hi)
        for a, b in ((lo, min(hi, g - 1)), (max(lo, g + 1), hi)):
            if a <= b:
                v += (b - a + 1) * G9 * E.best(a, b, t + 1, G9)[0]
        Q.append(v / m)
    prod = lp * np.array(Q)
    prod /= prod.sum()
    print('  prompt', prompt, 'model:', r(lp, 3), 'sum', round(lp.sum(), 3))
    print('  value :', r(Q, 3))
    print('  product, normalised:', r(prod, 3), ' chance of a guess that can be right:', round(lp[5:7].sum() / lp.sum(), 3), '->', round(prod[5:7].sum(), 3))
    now = np.array([1 / (hi - lo + 1) if lo <= g <= hi else 0.0 for g in range(1, N + 1)])
    print('  with "chance of being right now" as the value:', r(now, 2), 'product', r(lp * now / (lp * now).sum(), 3))
    DATA['saycan'] = dict(p=r(lp, 4), q=r(Q, 4), prod=r(prod, 4), now=r(now, 4), prodnow=r(lp * now / (lp * now).sum(), 4),
                          chance=r([lp[5:7].sum() / lp.sum(), prod[5:7].sum()], 3))


def speed():
    section('6.3.5 cost of decoding with a cache')
    for n, m in ((4, 3), (300, 900)):
        s = sum(n + i for i in range(1, m + 1))
        assert s == n * m + m * (m + 1) // 2
        print(f'  prompt {n}, {m} new tokens: last step compares with {n + m} keys, all steps together {s} = NM + M(M+1)/2')
    print('  one action per step, no prompt: T = 100 steps cost', sum(range(1, 101)), ', T = 200 cost', sum(range(1, 201)))


# ---------------------------------------------------------------- 6.4.2 to 6.4.5: a batch by hand
GAMES = [(7, ['5.', '10.', '7.']), (3, ['5.', '.'])]


def hand_batch(base):
    """Two games that we chose, with the log-probabilities that the base model gives to these tokens."""
    eps = []
    for secret, acts in GAMES:
        obs, ep = '?', []
        for t, a in enumerate(acts, 1):
            with torch.no_grad():
                lp = base(torch.tensor([ids(obs + a)]))[0]
            hint, rew, done = E.step(secret, t, a)
            ep.append(dict(obs=ids(obs), act=ids(a), logq=[lp[len(obs) - 1 + k, x].item() for k, x in enumerate(ids(a))], reward=rew))
            obs += a + hint
        assert done
        eps.append(ep)
    return eps


def by_hand(base):
    section('6.4.2 to 6.4.5 a batch of two games, five transitions, ten action tokens')
    eps = hand_batch(base)
    flat = E.add_advantages(eps, G9)
    G = np.array([tr['G'] for tr in flat])
    assert np.allclose(G, [0.81, 0.9, 1, -0.09, -0.1])
    print(f'  returns {r(G)}  mean {G.mean():.3f}  std (n - 1) {G.std(ddof=1):.4f}  std (n) {G.std():.4f}')
    DATA['hand'] = dict(rows=[], mu=round(G.mean(), 3), sd=round(G.std(ddof=1), 4))
    for tr in flat:
        d = E.make_datum(tr)
        DATA['hand']['rows'].append(dict(obs=text(tr['obs']), act=text(tr['act']), logq=r(tr['logq'], 3), r=round(tr['reward'], 3), G=round(tr['G'], 3), adv=round(tr['adv'], 3)))
        print(f"    {text(tr['obs']):9s} {text(tr['act']):4s} log q {r(tr['logq'], 3)}  r {tr['reward']:.1f}  G {tr['G']:.3f}  adv {tr['adv']:+.3f}")
        assert len({len(v) for v in d.values()}) == 1
    b = E.collate([E.make_datum(tr) for tr in flat])
    model = copy.deepcopy(base)
    opt = torch.optim.Adam(model.parameters(), lr=4e-3, betas=(0.9, 0.95))
    DATA['hand']['steps'] = []
    on = b['mask'] > 0
    for k in range(6):
        logp = pick(model, b)
        m, d = E.stability(logp.detach(), b), (b['logq'] - logp.detach())[on]
        w = torch.exp(-d)
        assert abs(d.mean().item() - m['kl1']) < 1e-6 and abs(((w.sum() ** 2) / (w ** 2).sum()).item() / 10 - m['ess']) < 1e-6
        loss = E.policy_loss(logp, b)
        print(f'  after {k} updates on this batch: loss {loss.item():+.4f}', {a: round(v, 4) for a, v in m.items()})
        print('     log q - log p', r(d, 3), ' ratio', r(w, 3))
        DATA['hand']['steps'].append(dict(loss=round(loss.item(), 4), d=r(d, 3), w=r(w, 3), **{a: round(v, 4) for a, v in m.items()}))
        opt.zero_grad()
        loss.backward()
        opt.step()
    adv = torch.tensor([tr['adv'] for tr in flat for _ in tr['act']])
    n_tok = torch.tensor([len(tr['act']) for tr in flat])
    l0 = -(adv.sum() / 5).item()
    print(f'  loss at p = q by hand: -(sum of adv times tokens) / 5 = {l0:.4f};  tokens per transition {n_tok.tolist()}')
    assert abs(l0 - DATA['hand']['steps'][0]['loss']) < 1e-4
    # the second datum, right and shifted
    tr = flat[1]
    d = E.make_datum(tr)
    with torch.no_grad():
        lp = pick(base, {k: torch.tensor([v]) for k, v in d.items() if k in 'xy'})[0]
    wrong = [0.0] * len(tr['obs']) + tr['logq'][:-1]
    print('  datum of the prompt "?5.>" and the guess "10.":')
    for k in ('x', 'y'):
        print('     ', k, text(d[k]))
    print('      log p of y', r(lp, 3))
    print('      log q, right ', r(d['logq'], 3), '\n      log q, shifted', r(wrong, 3))
    dif = (torch.tensor(wrong) - lp)[len(tr['obs']):]
    print('      log q - log p on the two shifted places', r(dif, 3), ' ratio', r(torch.exp(-dif), 3))
    DATA['datum'] = dict(x=text(d['x']), y=text(d['y']), logp=r(lp, 3), logq=r(d['logq'], 3), wrong=r(wrong, 3), adv=round(tr['adv'], 3), dshift=r(dif, 3))


def two_tokens():
    section('6.4.1 one ratio per token, or one per action: two tokens by hand')
    q, p = np.array([0.5, 0.8]), np.array([0.6, 0.9])
    w = p / q
    print(f'  q {q}, p {p}: ratios {r(w)}, product {w.prod():.4f}, sum {w.sum():.4f}')
    print(f'  slope with respect to log p_1, log p_2, for A = 1: product {w.prod():.4f} twice; token level {r(w)};  at p = q: 1, 1 for both')
    DATA['two'] = dict(w=r(w), prod=round(w.prod(), 4), sum=round(w.sum(), 4))


# ---------------------------------------------------------------- the exact expected gradient of the loss, fault by fault
def flat_grad(loss, model):
    return torch.cat([g.flatten() for g in torch.autograd.grad(loss, list(model.parameters()))]).double()


def enumerate_actions(model, prompt, tol=1e-7):
    """All texts of at most three tokens that `model` can write after the prompt, with their probabilities (tail below tol dropped)."""
    done, live = [], [('', 1.0)]
    for _ in range(E.MAX_TOKENS):
        nxt = []
        with torch.no_grad():
            pr = model(torch.tensor([ids(prompt + a) for a, _ in live]))[:, -1].double().exp()
        for (a, w), row in zip(live, pr):
            for i, c in enumerate(E.VOCAB):
                if w * row[i].item() > tol:
                    (done if c == '.' else nxt).append((a + c, w * row[i].item()))
        live = nxt
    return done + live


def exact_gradients(base):
    section('the expected gradient of the token-level loss, by listing every action (prompt "?5.>", turn 2)')
    prompt, model, log = '?5.>', copy.deepcopy(base), None
    log = E.train(model, steps=20, lr=4e-3, seed=0)
    acts = enumerate_actions(model, prompt)
    P = torch.tensor([w for _, w in acts], dtype=torch.float64)
    # advantage: exact optimal value of the action minus the policy's mean, or the raw value
    def value(a):
        g = E.GUESS.get(a)
        if g is None:
            return -0.1
        v = float(6 <= g <= 10)
        for lo, hi in ((6, min(10, g - 1)), (max(6, g + 1), 10)):
            if lo <= hi:
                v += (hi - lo + 1) * G9 * E.best(lo, hi, 3, G9)[0]
        return v / 5
    raw = torch.tensor([value(a) for a, _ in acts], dtype=torch.float64)
    mu = (P * raw).sum() / P.sum()
    print(f'  policy: base after 20 updates; {len(acts)} actions listed, total probability {P.sum().item():.6f}; mean value {mu.item():.4f}')

    def logp_all(m):
        L = len(prompt) + 3
        x = torch.tensor([(ids(prompt + a) + [0] * L)[:L] for a, _ in acts])
        return m(x[:, :-1]).gather(-1, x[:, 1:, None])[..., 0], x
    mask = torch.tensor([[1.0 if len(prompt) - 1 <= k < len(prompt) - 1 + len(a) else 0.0 for k in range(len(prompt) + 2)] for a, _ in acts])
    seen = torch.tensor([[1.0 if k < len(prompt) - 1 + len(a) else 0.0 for k in range(len(prompt) + 2)] for a, _ in acts])

    def expected(m, logq, A, msk, P=P):
        lp, _ = logp_all(m)
        lossn = -(msk * torch.exp(lp - logq) * A[..., None].float()).sum(1)
        return flat_grad((P.float() * lossn).sum(), m)

    with torch.no_grad():
        lq = logp_all(model)[0]
        lold = logp_all(base)[0]
    # truth: gradient of -sum_a p_theta(a) A(a), written with whole-action probabilities
    def truth(m, A):
        lp, _ = logp_all(m)
        return flat_grad(-((lp * mask).sum(1).exp() * A.float()).sum(), m)
    adv = raw - mu
    g0 = truth(model, raw)
    rel = lambda g, ref=g0: ((g - ref).norm() / ref.norm()).item()
    cos = lambda g, ref=g0: (g @ ref / g.norm() / ref.norm()).item()
    roll = lambda t: torch.nn.functional.pad(t, (1, 0))[..., :-1]
    rows = {'nothing wrong': expected(model, lq * mask, adv, mask),
            'not centred': expected(model, lq * mask, raw, mask),
            'mask missing': expected(model, lq * mask, adv, seen),
            'mask missing, not centred': expected(model, lq * mask, raw, seen),
            'stale log q': expected(model, lold * mask, adv, mask),
            'shifted by one': expected(model, roll(lq * mask) * seen, adv, roll(mask) * seen)}
    DATA['grad'] = {}
    for k, g in rows.items():
        DATA['grad'][k] = [round(rel(g), 4), round(cos(g), 4)]
        print(f'  {k:26s}: relative error {rel(g):.4f}, cosine with the policy gradient {cos(g):+.4f}')
    assert rel(rows['nothing wrong']) < 0.01 and rel(rows['not centred']) < 0.01
    # variance of the one-sample gradient
    var = {}
    keep = [i for i in range(len(acts)) if P[i] > 1e-5]
    lp, _ = logp_all(model)
    sums = (lp * mask).sum(1)
    gs = {i: flat_grad_keep(sums[i], model) for i in keep}
    for k, A in (('centred', adv), ('raw', raw)):
        m2 = sum(P[i] * A[i] ** 2 * gs[i] @ gs[i] for i in keep)
        mean = sum(P[i] * A[i] * gs[i] for i in keep)
        var[k] = (m2 - mean @ mean).item()
    print(f"  variance of the gradient from one action: raw {var['raw']:.4f}, centred {var['centred']:.4f}, factor {var['raw'] / var['centred']:.2f}")
    DATA['varFactor'] = round(var['raw'] / var['centred'], 2)
    DATA['gradMean'] = round(mu.item(), 3)

    section('token-level against action-level ratios, away from q (same listing)')
    DATA['tokseq'] = []
    m2 = copy.deepcopy(model)
    opt = torch.optim.Adam(m2.parameters(), lr=4e-3, betas=(0.9, 0.95))
    b_adv, k_done = adv, 0
    for k in (0, 1, 2, 5, 10):
        while k_done < k:
            opt.zero_grad()
            lp, _ = logp_all(m2)
            (-((P.float() * b_adv.float())[:, None] * mask * torch.exp(lp - lq)).sum()).backward()
            opt.step()
            k_done += 1
        with torch.no_grad():
            d = (lq - logp_all(m2)[0])
            kl = ((P.float()[:, None] * mask * d).sum() / (P.float()[:, None] * mask).sum()).item()
        t = truth(m2, adv)
        lp, _ = logp_all(m2)
        seq = flat_grad(-(P.float() * ((lp - lq) * mask).sum(1).exp() * adv.float()).sum(), m2)
        tok = expected(m2, lq * mask, adv, mask)
        row = [k, kl, rel(seq, t), rel(tok, t), cos(tok, t)]
        DATA['tokseq'].append([k, *r(row[1:], 4)])
        print(f'  {k:2d} steps away, KL per token {kl:.4f}: error of the action-level gradient {row[2]:.4f}, of the token-level gradient {row[3]:.4f} (cosine {row[4]:.4f})')


def flat_grad_keep(out, model):
    return torch.cat([g.flatten() for g in torch.autograd.grad(out, list(model.parameters()), retain_graph=True)]).double()


# ---------------------------------------------------------------- slips in the listings and formulas
def slips():
    section('(6.65): the sign of the KL term, on two actions')
    R2, p0, beta = np.array([1.0, 0.9]), np.array([0.1, 0.9]), 1.0
    f = lambda x, s: x * R2[0] + (1 - x) * R2[1] + s * beta * (x * np.log(x / p0[0]) + (1 - x) * np.log((1 - x) / p0[1]))
    grid = np.linspace(1e-9, 1 - 1e-9, 200001)
    for s, name in ((-1, 'minus'), (1, 'plus')):
        x = grid[np.argmax(f(grid, s))]
        kl = x * np.log(x / p0[0]) + (1 - x) * np.log((1 - x) / p0[1])
        print(f'  {name}: best policy ({x:.3f}, {1 - x:.3f}), KL to the prior {kl:.3f}')
        DATA[f'kl_{name}'] = r([x, kl], 3)
    w = p0 * np.exp(R2 / beta)
    assert abs(w[0] / w.sum() - DATA['kl_minus'][0]) < 1e-3 and DATA['kl_plus'][0] == 1.0

    section('Figure 6.9: return inside the loop, as printed')
    def as_printed(transitions):
        out = []
        for tr in transitions:
            out.append(tr)
            return out
    print('  datums made from five transitions:', len(as_printed(list(range(5)))))
    assert len(as_printed(list(range(5)))) == 1

    section('settings of the linked script (tinker_train_gem.py, read on 2026-12-22): 32 environments, at least 128 transitions')
    print(f'  32 games of 2.8 turns are {32 * 2.8:.0f} transitions, fewer than 128: a second round of 32 games is played, {64 * 2.8:.0f} transitions, 128 kept')
    print(f'  tokens per game 900 at 2.8 turns: {900 / 2.8:.0f} per turn')


# ---------------------------------------------------------------- the training runs
NAMES = dict(none='nothing wrong', nomask='mask missing', stale='stale log q', nocentre='not centred', shift='shifted by one', oldsampler='sampler never refreshed', both='mask missing, not centred')


def training():
    section(f"6.4 training runs: {RUNS['steps']} updates of {RUNS['games']} games; step size tuned on 10 seeds for every variant, then 20 + 20 new seeds")
    opt = E.best(1, N, 1, G9)[0]
    DATA['tuning'], DATA['final'], DATA['grid'] = {}, {}, RUNS['grid']
    for f, rows in RUNS['tuning'].items():
        DATA['tuning'][f] = [[row['lr'], *r(mean_se(row['J'])), float(f"{row['kl']:.3g}")] for row in rows]
        print(f'  tuning {NAMES[f]:24s} best {RUNS["best"][f]}:', '  '.join(f"{a:g}: {m:.3f}±{s:.3f} (KL {k:.2g})" for a, m, s, k in DATA['tuning'][f]))
    for kind, label in (('final', 'own best step size'), ('same', 'step size of the correct code')):
        print(f'  -- {label}')
        for f in NAMES:
            res = RUNS['final'][f'{kind}:{f}']
            row = {}
            for b in 'AB':
                row[b] = {k: r(mean_se(res[b][k])) for k in R.KEEP}
            row['lr'] = res['lr']
            DATA['final'][f'{kind}:{f}'] = row
            low = [sum(j < 0.7 for j in res[b]['J']) for b in 'AB']
            print(f"    {NAMES[f]:24s} lr {res['lr']:g}  J {row['A']['J'][0]:.3f}±{row['A']['J'][1]:.3f} | {row['B']['J'][0]:.3f}±{row['B']['J'][1]:.3f}"
                  f"   reward {row['A']['reward'][0]:.3f} | {row['B']['reward'][0]:.3f}  turns {row['A']['turns'][0]:.2f} | {row['B']['turns'][0]:.2f}"
                  f"  found {row['A']['found'][0]:.2f} | {row['B']['found'][0]:.2f}  bad {row['A']['bad'][0]:.3f} | {row['B']['bad'][0]:.3f}  J < 0.7 in {low}")
    base = R.exact(R.VecLM(E.load_base().state_dict(), 1))
    print('  base model:', {k: round(v.item(), 4) for k, v in base.items() if k != 'first'})
    DATA['base'] = {k: round(v.item(), 4) for k, v in base.items() if k != 'first'}
    DATA['baseFirst'] = r(base['first'][0])
    print('  first guess, base:', r(base['first'][0], 3), '\n  first guess, trained:', RUNS['final']['final:none']['first'],
          ' on 4 to 7:', round(sum(RUNS['final']['final:none']['first'][3:7]), 3))
    DATA['first'] = RUNS['final']['final:none']['first']
    DATA['evals'] = {b: [[int(k), *r(mean_se(v['J'])), *r(mean_se(v['reward'])), *r(mean_se(v['turns'])), *r(mean_se(v['found']))]
                         for k, v in RUNS['final']['final:none'][f'evals{b}'].items()] for b in 'AB'}
    for b in 'AB':
        print(f'  exact value during training, batch {b} (optimum {opt:.4f}):', [(k, j, se) for k, j, se, *_ in DATA['evals'][b]])
    long = RUNS['final']['long:none']['A']
    print('  600 updates, batch A:', {k: r(mean_se(long[k])) for k in R.KEEP})
    lost = [j for j in long['J'] if j < 0.7]
    rest = mean_se([j for j in long['J'] if j >= 0.7])
    print(f'    runs below 0.7: {lost}; the other {20 - len(lost)} average {rest[0]:.4f} ± {rest[1]:.4f}; best {max(long["J"]):.4f}')
    DATA['long'] = dict(lost=len(lost), rest=r(rest), best=max(long['J']), mean=r(mean_se(long['J'])))
    last = RUNS['final']['final:none']
    print('  after 150 updates, runs of both batches with at least 95% of the optimum:', sum(j >= 0.95 * opt for b in 'AB' for j in last[b]['J']), 'of 40; lowest', min(last['A']['J'] + last['B']['J']))
    print('  parameters of our model:', sum(p.numel() for p in E.TinyLM().parameters()))
    keep = ('ret', 'turns', 'tokens', 'entropy', 'trained', 'before.kl1', 'before.kl2', 'before.ess', 'before.clipped', 'true.kl2', 'after.kl1', 'after.kl2', 'after.ess', 'after.clipped')
    DATA['curves'] = {f: {k: [[None if v is None else float(f'{v:.4g}') for v in p] for p in RUNS['final'][f'same:{f}']['curves'][k]] for k in keep} for f in NAMES}
    section('symptoms: the metrics at updates 1, 20 and 150 (batch A, step size of the correct code)')
    for f in NAMES:
        c = DATA['curves'][f]
        print(f'    {NAMES[f]}')
        for k in keep:
            print(f"      {k:15s}", '  '.join('none' if c[k][i][0] is None else f'{c[k][i][0]:.4g} ± {c[k][i][1]:.2g}' for i in (0, 19, 149)))


def self_checks():
    section('self-check 1: a batch of three transitions')
    eps = [[dict(obs=[0], act=[0, 0], logq=[0, 0], reward=1.0)], [dict(obs=[0], act=[0, 0], logq=[0, 0], reward=0.0), dict(obs=[0], act=[0, 0, 0], logq=[0] * 3, reward=1.0)]]
    flat = E.add_advantages(eps, G9)
    A, n = np.array([t['adv'] for t in flat]), np.array([2, 2, 3])
    print('  returns', r([t['G'] for t in flat]), 'advantages', r(A), f"loss {-(A * n).sum() / 3:.4f}, with a mean over tokens {-A.sum() / 3:.4f}")
    one = E.add_advantages([[dict(obs=[0], act=[0], logq=[0], reward=1.0)]], G9)[0]['adv']
    same = [t['adv'] for t in E.add_advantages([[dict(obs=[0], act=[0], logq=[0], reward=1.0)] for _ in range(4)], G9)]
    print('  a batch of one transition: advantage', one, '; four equal returns:', same)
    assert math.isnan(one) and max(map(abs, same)) == 0

    section('self-check 3: full trees')
    for k in range(1, 7):
        assert abs(fewest_turns(2 ** k - 1) - (k - 1 + k / (2 ** k - 1))) < 1e-12
    print('  n = 2^k - 1: k - 1 + k/(2^k - 1), checked for k = 1 to 6;  n = 15:', round(fewest_turns(15), 4), ' n = 7:', round(fewest_turns(7), 4), ' n = 63:', round(fewest_turns(63), 4), round(math.log2(63), 4))

    section('self-check 2: sampling at temperature 1/2, storing log q at temperature 1')
    q = np.array([0.9, 0.1])
    qt, g = q ** 2 / (q ** 2).sum(), np.array([0.1, -0.9])
    print(f"  q' = {r(qt)}; push for two equally good tokens, return 1: {(qt * g).sum():+.4f}, correct {(q * g).sum():+.4f}")
    print(f'  first token better by 1, batch mean subtracted: {(qt * (np.array([1, 0]) - qt[0]) * g).sum():.4f}, correct {q[0] * q[1]:.4f}')
    print(f'  mean of -log q over the sampled tokens {-(qt * np.log(q)).sum():.4f}, exact entropy {-(q * np.log(q)).sum():.4f}')
    section('"code as reward" test of the reward for closeness: random play, every turn uniform over 1..10')
    near1 = np.mean([[1 - abs(a - s) / 9 for a in range(1, 11)] for s in range(1, 11)])
    print(f'  random play earns {near1 * sum(0.9 ** t for t in range(4)):.4f} (halving {DATA['closeHalve']:.4f}, best policy for it {E.inner_loop(E.REWARDS['close'], 1.0)[0]:.4f})')

    section('self-check 5: effective sample size of an old sampler')
    q, p = np.full(10, 0.1), np.array([0.9] + [0.1 / 9] * 9)
    w = p / q
    print(f'  ratios {w[0]:.3f} and {w[1]:.4f}; E[w^2] = {(q * w ** 2).sum():.4f}, effective share {1 / (q * w ** 2).sum():.4f}; KL(q||p) = {(q * np.log(q / p)).sum():.4f}, KL(p||q) = {(p * np.log(p / q)).sum():.4f}')
    print(f'  32 samples: expected number of the good guess {3.2}, chance of none {0.9 ** 32:.4f}; one-token effective number {32 / (q * w ** 2).sum():.2f}')


def reproduce(base):
    section('the parallel code against the readable code, and a repeated piece of a run')
    model = R.VecLM(base.state_dict(), 2)
    rngs = [torch.Generator().manual_seed(s) for s in (2000, 2001)]
    b = R.rollout(model, 32, rngs)
    adv = R.normalise(b['G'], b['valid'])
    logp = R.gather(model(b['x']), b['y'])
    mask, A, logq = R.apply_fault('none', b, adv)
    loss = -((mask * torch.exp(logp - logq) * A).sum((1, 2)) / b['valid'].sum(1))
    loss.sum().backward()
    for s in range(2):
        # rebuild the episodes from the tensors, and send them through the functions shown on the page
        eps = [[] for _ in range(32)]
        for t in range(T):
            for g in range(32):
                i = 32 * t + g
                if b['valid'][s, i]:
                    seq = [b['x'][s, i, 0].item()] + b['y'][s, i].tolist()
                    on = [k for k in range(R.LMAX) if b['mask'][s, i, k] > 0]
                    obs, act = seq[:on[0] + 1], seq[on[0] + 1:on[-1] + 2]
                    eps[g].append(dict(obs=obs, act=act, logq=b['logq'][s, i, on].tolist()))
        for ep in eps:                          # rewards recomputed by the game: the hints fix which secrets fit
            for t, tr in enumerate(ep):
                tr['reward'] = 0.0
        for g, ep in enumerate(eps):
            G = b['G'][s, 32 * (len(ep) - 1) + g].item()
            ep[-1]['reward'] = G
        m = copy.deepcopy(base)
        batch = E.collate([E.make_datum(tr) for tr in E.add_advantages(eps, G9)])
        one = E.policy_loss(pick(m, batch), batch)
        one.backward()
        diff = max((p.grad - model.p[k].grad[s]).abs().max().item() for k, p in m.named_parameters())
        size = max(p.grad.abs().max().item() for p in m.parameters())
        print(f'  run {s}: loss {one.item():.6f} and {loss[s].item():.6f}; largest gradient difference {diff:.1e} of {size:.2f}')
        assert abs(one.item() - loss[s].item()) < 1e-4 and diff < 1e-4 * max(1, size)
    _, _, ex = R.run(base.state_dict(), 'none', RUNS['best']['none'], [2000, 2001, 2002], steps=20)
    ev = RUNS['final']['final:none']['evalsA']['20']['J'][:3]
    print('  exact value after 20 updates, seeds 2000 to 2002:', r(ex[20]['J'].numpy()), 'stored', r(ev))
    # exact evaluation against play
    rngs, vec, played = [torch.Generator().manual_seed(s) for s in range(500, 540)], R.VecLM(base.state_dict(), 40), []
    for _ in range(4):
        played += R.rollout(vec, 400, rngs)['ret'].tolist()
    m, se = mean_se(played)
    print(f"  exact evaluation {DATA['base']['reward']:.4f}, 64,000 games played {m:.4f} ± {se:.4f}")
    assert abs(m - DATA['base']['reward']) < 4 * se


if __name__ == '__main__':
    torch.set_num_threads(2)
    base = E.load_base()
    optimum()
    preprocessing()
    rewards()
    world_models()
    saycan(base)
    speed()
    two_tokens()
    by_hand(base)
    exact_gradients(base)
    slips()
    training()
    self_checks()
    reproduce(base)
    out = BOOK / 'assets' / 'ch06b-data.js'
    out.write_text('/* Written by checks/ch06b_checks.py. Do not edit by hand. */\nwindow.CH06B = ' + json.dumps(DATA, separators=(',', ':')) + ';\n')
    print('\nall assertions passed')
