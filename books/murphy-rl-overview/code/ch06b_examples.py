"""Murphy, Reinforcement Learning: An Overview, Sections 6.3 and 6.4: runnable examples (ours).

A complete multi-turn policy-gradient loop for a very small language model on guess-the-number, after the code of
Figures 6.6 to 6.10 of the survey. Nothing here calls a service: the "sampling client" and the "training client" are two
copies of one tiny transformer on the CPU.

Run:  .venv/bin/python books/murphy-rl-overview/code/ch06b_examples.py
"""
import copy
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

BASE_FILE = Path(__file__).resolve().parents[1] / 'data' / 'ch06b-base-2026-12-22.npz'

# [region: game]
N, TURNS = 10, 4                        # the secret is in 1..N, and there are at most TURNS guesses
VOCAB = list('0123456789.<>?')          # '.' ends a guess, '<' and '>' are the hints, '?' starts a game
ID = {c: i for i, c in enumerate(VOCAB)}
GUESS = {f'{g}.': g for g in range(1, N + 1)}   # the only texts that count as a guess


def step(secret, turn, action):
    """One turn of the game. Returns (text added to the prompt, reward, done)."""
    guess = GUESS.get(action)
    if guess is None:                   # cannot be parsed: format penalty, the game is over
        return '', -0.1, True
    if guess == secret:
        return '', 1.0, True
    if turn == TURNS:                   # out of turns: a consolation for being close
        return '', 1 - abs(guess - secret) / (N - 1), True
    return '<' if secret < guess else '>', 0.0, False
# [end]


# [region: optimum]
@lru_cache(None)
def best(lo, hi, turn, gamma):
    """(value, best guesses) when the secret is uniform on lo..hi and this is the given turn."""
    m, value = hi - lo + 1, {}
    for g in range(1, N + 1):                                   # all guesses, sensible or not
        if turn == TURNS:
            value[g] = sum(1 - abs(g - s) / (N - 1) for s in range(lo, hi + 1)) / m
        else:
            v = float(lo <= g <= hi)                            # right in 1 case of m, or in none
            for a, b in ((lo, min(hi, g - 1)), (max(lo, g + 1), hi)):       # "lower", "higher"
                if a <= b:
                    v += (b - a + 1) * gamma * best(a, b, turn + 1, gamma)[0]
            value[g] = v / m
    top = max(value.values())
    return top, tuple(g for g, v in value.items() if v > top - 1e-12)
# [end]


class TinyLM(nn.Module):
    """A decoder-only transformer: two layers, two heads, width 32. Input (B, L) token ids, output (B, L, V) log-probabilities."""

    def __init__(self, d=32, heads=2, layers=2, length=20):
        super().__init__()
        self.tok, self.pos = nn.Embedding(len(VOCAB), d), nn.Embedding(length, d)
        self.blocks = nn.ModuleList(nn.ModuleDict(dict(
            n1=nn.LayerNorm(d), qkv=nn.Linear(d, 3 * d), out=nn.Linear(d, d),
            n2=nn.LayerNorm(d), up=nn.Linear(d, 4 * d), down=nn.Linear(4 * d, d))) for _ in range(layers))
        self.norm, self.head, self.h = nn.LayerNorm(d), nn.Linear(d, len(VOCAB)), heads

    def forward(self, x):
        B, L = x.shape
        z = self.tok(x) + self.pos.weight[:L]
        for b in self.blocks:
            q, k, v = b['qkv'](b['n1'](z)).view(B, L, 3, self.h, -1).permute(2, 0, 3, 1, 4)
            a = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
            z = z + b['out'](a.transpose(1, 2).reshape(B, L, -1))
            z = z + b['down'](torch.relu(b['up'](b['n2'](z))))
        return self.head(self.norm(z)).log_softmax(-1)


def load_base():
    model = TinyLM()
    with np.load(BASE_FILE) as f:
        model.load_state_dict({k: torch.tensor(f[k]) for k in f.files})
    return model


# [region: rollout]
MAX_TOKENS = 3                                  # a guess has at most three tokens: '1', '0', '.'


@torch.no_grad()
def collect_episode(sampler, secret, rng):
    """Play one game. Every turn becomes one transition that keeps what training will need."""
    obs, transitions = [ID['?']], []            # the prompt is the whole history so far
    for turn in range(1, TURNS + 1):
        act, logq = [], []
        while len(act) < MAX_TOKENS and (not act or act[-1] != ID['.']):
            logp = sampler(torch.tensor([obs + act]))[0, -1]    # distribution of the next token
            a = torch.multinomial(logp.exp(), 1, generator=rng).item()
            act.append(a)
            logq.append(logp[a].item())         # stored now: the sampler will be gone later
        hint, reward, done = step(secret, turn, ''.join(VOCAB[a] for a in act))
        transitions.append(dict(obs=list(obs), act=act, logq=logq, reward=reward))
        if done:
            return transitions
        obs = obs + act + [ID[hint]]            # our own guess is part of the next state
# [end]


# [region: advantages]
def add_advantages(episodes, gamma=0.9, eps=1e-9):
    """Return-to-go (6.63), then return batch normalisation (6.64) over all turns of all games."""
    for episode in episodes:
        G = 0.0
        for tr in reversed(episode):
            G = tr['reward'] + gamma * G
            tr['G'] = G
    flat = [tr for episode in episodes for tr in episode]       # N transitions
    G = torch.tensor([tr['G'] for tr in flat])
    for tr, a in zip(flat, (G - G.mean()) / (G.std() + eps)):
        tr['adv'] = a.item()
    return flat
# [end]


# [region: datum]
def make_datum(tr):
    """Four rows of equal length. Position k reads x[:k+1] and is asked for the token y[k]."""
    tokens, pad = tr['obs'] + tr['act'], len(tr['obs']) - 1     # -1: the last state token predicts a_1
    return dict(x=tokens[:-1],
                y=tokens[1:],
                logq=[0.0] * pad + tr['logq'],
                adv=[0.0] * pad + [tr['adv']] * len(tr['act']),
                mask=[0.0] * pad + [1.0] * len(tr['act']))


def collate(datums):
    """Pad on the right to one length. Causal attention never looks at the padding."""
    L = max(len(d['x']) for d in datums)
    def pad(key):
        rows = [d[key] + [0] * (L - len(d[key])) for d in datums]
        return torch.tensor(rows, dtype=torch.long if key in 'xy' else torch.float32)
    return {key: pad(key) for key in ('x', 'y', 'logq', 'adv', 'mask')}
# [end]


# [region: loss]
def policy_loss(logp, batch, clip=None):
    """Equation (6.61), or (6.62) token by token if clip is given. All arguments have shape (N, K)."""
    ratio = torch.exp(logp - batch['logq'])
    gain = ratio * batch['adv']
    if clip is not None:
        gain = torch.minimum(gain, ratio.clamp(1 - clip, 1 + clip) * batch['adv'])
    return -(batch['mask'] * gain).sum() / len(gain)            # over transitions, not over tokens
# [end]


# [region: metrics]
def stability(logp, batch, clip=0.2):
    """What to log, from the action tokens only. d is log q - log p."""
    on = batch['mask'] > 0
    d = (batch['logq'] - logp)[on]
    w = torch.exp(-d)                                           # the importance ratio p / q
    return dict(kl1=d.mean().item(),                            # (6.33): right on average, can be negative
                kl2=(0.5 * d ** 2).mean().item(),               # (6.34): never negative, biased
                entropy=-batch['logq'][on].mean().item(),       # of the sampler, as in Figure 6.10
                ess=(w.sum() ** 2 / (w ** 2).sum() / len(w)).item(),
                clipped=((w - 1).abs() > clip).float().mean().item())
# [end]


# [region: loop]
def train(model, steps=20, games=32, lr=1e-3, gamma=0.9, seed=0):
    rng, log = torch.Generator().manual_seed(seed), []
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.95))
    for _ in range(steps):
        sampler = copy.deepcopy(model)                          # new sampler: same weights, frozen
        secrets = torch.randint(1, N + 1, (games,), generator=rng).tolist()
        episodes = [collect_episode(sampler, s, rng) for s in secrets]
        batch = collate([make_datum(tr) for tr in add_advantages(episodes, gamma)])
        logp = model(batch['x']).gather(-1, batch['y'][..., None])[..., 0]
        before = stability(logp.detach(), batch)                # weights still equal: must be zero
        opt.zero_grad()
        policy_loss(logp, batch).backward()
        opt.step()
        with torch.no_grad():
            logp = model(batch['x']).gather(-1, batch['y'][..., None])[..., 0]
        log.append(dict(reward=np.mean([sum(tr['reward'] for tr in ep) for ep in episodes]),
                        turns=np.mean([len(ep) for ep in episodes]),
                        before=before, after=stability(logp, batch)))
    return log
# [end]


# ---------------------------------------------------------------------- Section 6.3 in miniature
# [region: parser]
def parse(prompt):
    """The preprocessor of Section 6.3.1 for this game: history text in, (lo, hi, turn) out."""
    lo, hi, turn, number = 1, N, 1, ''
    for c in prompt[1:]:
        if c.isdigit():
            number += c
        elif c == '<':
            hi, turn, number = min(hi, int(number) - 1), turn + 1, ''
        elif c == '>':
            lo, turn, number = max(lo, int(number) + 1), turn + 1, ''
    return lo, hi, turn
# [end]


# [region: rewards]
REWARDS = {   # candidates, as an LLM might write them: (guess, secret, last turn?) -> reward
    'found':          lambda g, s, last: float(g == s),
    'found or close': lambda g, s, last: 1 - abs(g - s) / (N - 1) if last or g == s else 0.0,
    'close':          lambda g, s, last: 1 - abs(g - s) / (N - 1),
    'cost per turn':  lambda g, s, last: -1.0,
}


def inner_loop(R, gamma):
    """Maximise reward R exactly over all ten guesses in every situation. R may leave ties: also returns
    (fewest, most) expected turns and (lowest, highest) success rate over the policies that tie."""
    @lru_cache(None)
    def solve(lo, hi, turn):
        m, options = hi - lo + 1, []
        for g in range(1, N + 1):
            v = sum(R(g, s, turn == TURNS) for s in range(lo, hi + 1)) / m
            turns, wins = [1, 1], [(lo <= g <= hi) / m] * 2  # [lowest, highest] over the tied policies
            if turn < TURNS:
                for a, b in ((lo, min(hi, g - 1)), (max(lo, g + 1), hi)):
                    if a <= b:
                        w, sub = (b - a + 1) / m, solve(a, b, turn + 1)
                        v += w * gamma * sub[0]
                        turns = [x + w * y for x, y in zip(turns, sub[1])]
                        wins = [x + w * y for x, y in zip(wins, sub[2])]
            options.append((v, turns, wins))
        top = max(o[0] for o in options)
        tie = [o for o in options if o[0] > top - 1e-12]
        return (top, (min(o[1][0] for o in tie), max(o[1][1] for o in tie)),
                (min(o[2][0] for o in tie), max(o[2][1] for o in tie)))
    return solve(1, N, 1)
# [end]


def main():
    torch.set_num_threads(2)
    print('optimum, gamma 0.9:', [round(best(1, N, 1, 0.9)[0], 4), best(1, N, 1, 0.9)[1]])
    print('optimum, gamma 1  :', [round(best(1, N, 1, 1.0)[0], 4), best(1, N, 1, 1.0)[1]])
    assert abs(best(1, N, 1, 0.9)[0] - (1 + 2 * .9 + 4 * .81 + 3 * .729) / 10) < 1e-12
    print("parse('?5.>8.<')  :", parse('?5.>8.<'))
    assert parse('?5.>8.<') == (6, 7, 3)
    for name, R in REWARDS.items():
        for gamma in (1.0, 0.9):
            v, t, w = inner_loop(R, gamma)
            print(f'  reward {name:15s} gamma {gamma}: value {v:7.4f}  turns {t[0]:.2f} to {t[1]:.2f}  found {w[0]:.2f} to {w[1]:.2f}')
    model = load_base()
    rng = torch.Generator().manual_seed(0)
    ep = collect_episode(model, 7, rng)
    for tr in ep:
        print('  prompt', ''.join(VOCAB[t] for t in tr['obs']).ljust(12), 'action', ''.join(VOCAB[t] for t in tr['act']).ljust(4),
              'log q', [round(v, 3) for v in tr['logq']], 'reward', round(tr['reward'], 3))
    log = train(model, steps=20)
    for i in (0, 1, 19):
        r = log[i]
        print(f"step {i:2d}: reward {r['reward']:.3f} turns {r['turns']:.2f} entropy {r['before']['entropy']:.3f}  "
              f"KL before {r['before']['kl2']:.1e}  after k1 {r['after']['kl1']:+.4f} k2 {r['after']['kl2']:.4f} "
              f"ESS {r['after']['ess']:.3f} clipped {r['after']['clipped']:.3f}")
    assert max(r['before']['kl2'] for r in log) < 1e-9          # float32 round-off only
    print('all assertions passed')


if __name__ == '__main__':
    main()
