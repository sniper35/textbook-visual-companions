"""Murphy RL overview, Section 6.4: the training runs behind the page. Many independent runs are trained side by side.

  .venv/bin/python books/murphy-rl-overview/checks/ch06b_train.py base     # clone the beginner, save data/ch06b-base-*.npz
  .venv/bin/python books/murphy-rl-overview/checks/ch06b_train.py runs     # tuning, batches A and B of seeds -> data/ch06b-runs-*.json

`VecLM` holds S copies of TinyLM (leading axis S), so that S seeds cost little more than one. ch06b_checks.py tests that it
computes the same loss and gradient as the readable single-run code in code/ch06b_examples.py.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
import ch06b_examples as E  # noqa: E402

DATE = '2026-12-22'
N, T, ID = E.N, E.TURNS, E.ID
DOT, LT, GT, Q = ID['.'], ID['<'], ID['>'], ID['?']
GAMMA = 0.9
LMAX = 1 + (T - 1) * 4 + 3        # the longest prompt plus the longest action


class VecLM:
    """S transformers with the shapes of TinyLM. x: (S, B, L) -> log-probabilities (S, B, L, V)."""

    def __init__(self, state, S):
        self.p = {k: v.detach().clone()[None].expand(S, *v.shape).clone().requires_grad_(True) for k, v in state.items()}
        self.S = S

    def params(self):
        return list(self.p.values())

    def copy(self):
        o = VecLM.__new__(VecLM)
        o.S, o.p = self.S, {k: v.detach().clone() for k, v in self.p.items()}
        return o

    def __call__(self, x):
        p, (S, B, L) = self.p, x.shape
        flat = x.reshape(S, B * L)
        z = torch.gather(p['tok.weight'], 1, flat[..., None].expand(-1, -1, p['tok.weight'].shape[-1])).view(S, B * L, -1)
        z = z + p['pos.weight'][:, :L].repeat(1, B, 1)
        d = z.shape[-1]
        lin = lambda z, n: torch.baddbmm(p[n + '.bias'][:, None], z, p[n + '.weight'].transpose(1, 2))
        ln = lambda z, n: Fn.layer_norm(z, (d,)) * p[n + '.weight'][:, None] + p[n + '.bias'][:, None]
        for i in range(2):
            b = f'blocks.{i}.'
            q, k, v = lin(ln(z, b + 'n1'), b + 'qkv').view(S * B, L, 3, 2, d // 2).permute(2, 0, 3, 1, 4)
            a = Fn.scaled_dot_product_attention(q, k, v, is_causal=True)
            z = z + lin(a.transpose(1, 2).reshape(S, B * L, d), b + 'out')
            z = z + lin(torch.relu(lin(ln(z, b + 'n2'), b + 'up')), b + 'down')
        return lin(ln(z, 'norm'), 'head').view(S, B, L, -1).log_softmax(-1)


def gather(logp, y):
    return logp.gather(-1, y[..., None])[..., 0]


# ------------------------------------------------------------------ rollouts for S runs at once
@torch.no_grad()
def rollout(model, games, rngs):
    """Returns the tensors of all S * games * T possible transitions: x (inputs), y, logq, mask (S, G*T, L), and valid, reward,
    G. A transition that was never played has valid = 0."""
    S = model.S
    secret = torch.stack([torch.randint(1, N + 1, (games,), generator=g) for g in rngs])
    tok = torch.zeros(S, games, LMAX + 1, dtype=torch.long)
    tok[..., 0] = Q
    n = torch.ones(S, games, dtype=torch.long)                         # current length
    alive = torch.ones(S, games, dtype=torch.bool)
    out = []
    ii, jj = torch.meshgrid(torch.arange(S), torch.arange(games), indexing='ij')
    for turn in range(1, T + 1):
        start = n.clone()
        logq = torch.zeros(S, games, LMAX + 1)
        open_ = alive.clone()
        val = torch.zeros(S, games, dtype=torch.long)
        ok = torch.zeros(S, games, dtype=torch.bool)
        for k in range(E.MAX_TOKENS):
            if not open_.any():
                break
            L = int(n.max())
            lp = model(tok[..., :L])[ii, jj, n - 1]
            u = torch.stack([torch.rand(games, generator=g, dtype=torch.float64) for g in rngs])
            a = (lp.double().exp().cumsum(-1) < u[..., None] * lp.double().exp().sum(-1, keepdim=True)).sum(-1).clamp(max=len(E.VOCAB) - 1)
            w = open_
            tok[ii[w], jj[w], n[w]] = a[w]
            logq[ii[w], jj[w], n[w]] = lp[ii, jj, a][w]
            digit = a < 10
            good_end = (a == DOT) & (((k == 1) & (val >= 1)) | ((k == 2) & (val == 10)))
            ok |= w & good_end
            val = torch.where(w & digit, val * 10 + a, val)
            n = n + w.long()
            open_ = w & (a != DOT)
        hit = ok & (val == secret)
        last = turn == T
        reward = torch.where(~ok, torch.tensor(-0.1), torch.where(hit, torch.tensor(1.0),
                 (1 - (val - secret).abs() / (N - 1)) if last else torch.tensor(0.0)))
        cont = alive & ok & ~hit & (not last)
        out.append(dict(tok=tok.clone(), logq=logq, start=start, end=n.clone(), valid=alive.clone(), reward=reward * alive, bad=alive & ~ok, hit=alive & hit))
        hint = torch.where(secret < val, LT, GT)
        tok[ii[cont], jj[cont], n[cont]] = hint[cont]
        n = n + cont.long()
        alive = cont
    # returns to go
    G = torch.zeros(S, games)
    for o in reversed(out):
        G = o['reward'] + GAMMA * G * o['valid']
        o['G'] = G * o['valid']
    cat = lambda f: torch.cat([f(o) for o in out], 1)
    pos = torch.arange(LMAX)                                            # target position k predicts token k + 1
    tk = cat(lambda o: o['tok'])
    act = cat(lambda o: ((pos + 1 >= o['start'][..., None]) & (pos + 1 < o['end'][..., None]) & o['valid'][..., None]).float())
    seen = cat(lambda o: ((pos + 1 < o['end'][..., None]) & o['valid'][..., None]).float())
    return dict(x=tk[..., :-1], y=tk[..., 1:], logq=cat(lambda o: o['logq'])[..., 1:] * act, mask=act, seen=seen,
                valid=cat(lambda o: o['valid']).float(), G=cat(lambda o: o['G']),
                ret=sum(o['reward'] for o in out).mean(1), turns=sum(o['valid'].float() for o in out).mean(1),
                bad=sum(o['bad'].float() for o in out).mean(1), hit=sum(o['hit'].float() for o in out).mean(1),
                tokens=act.sum((1, 2)) / games)


def normalise(G, valid, centre=True, scale=True):
    n = valid.sum(1, keepdim=True)
    mu = (G * valid).sum(1, keepdim=True) / n
    sd = (((G - mu) ** 2 * valid).sum(1, keepdim=True) / (n - 1)).sqrt()
    return ((G - mu if centre else G) / ((sd + 1e-9) if scale else 1)) * valid


def metrics(logp, logq, mask, clip=0.2):
    n = mask.sum((1, 2))
    d = (logq - logp) * mask
    w = torch.exp(-d) * mask
    return dict(kl1=d.sum((1, 2)) / n, kl2=0.5 * (d ** 2).sum((1, 2)) / n,
                ess=w.sum((1, 2)) ** 2 / (w ** 2).sum((1, 2)) / n, clipped=(((w - 1).abs() > clip) * mask).sum((1, 2)) / n)


FAULTS = ['none', 'nomask', 'stale', 'nocentre', 'shift', 'oldsampler', 'both']     # both: no mask and not centred


def apply_fault(fault, b, adv, logq_stale=None):
    """The four tensors the loss sees: weight (mask), advantage, stored log q. Each fault changes one thing."""
    mask, A = b['mask'], adv[..., None] * b['mask']
    logq = b['logq']
    if fault in ('nomask', 'both'):                     # the advantage is written on every token, state tokens keep log q = 0
        mask, A = b['seen'], adv[..., None] * b['seen']
    elif fault == 'stale':
        logq = logq_stale * b['mask']
    elif fault == 'shift':                    # padding of len(obs) instead of len(obs) - 1: everything one place late
        roll = lambda t: Fn.pad(t, (1, 0))[..., :-1] * b['seen']
        mask, A, logq = roll(b['mask']), roll(A), roll(logq)
    return mask, A, logq


def run(state, fault, lr, seeds, steps=150, games=32, lag=10, clip=None, epochs=1, evals=(), log_every=1):
    S = len(seeds)
    model = VecLM(state, S)
    base = model.copy()
    rngs = [torch.Generator().manual_seed(int(s)) for s in seeds]
    opt = torch.optim.Adam(model.params(), lr=lr, betas=(0.9, 0.95), eps=1e-8)
    hist, ex, old = [], {}, []
    for it in range(steps):
        if it in evals:
            ex[it] = exact(model)
        if fault == 'stale':
            old.append(model.copy())
            old = old[-(lag + 1):]
        b = rollout(base if fault == 'oldsampler' else model, games, rngs)
        adv = normalise(b['G'], b['valid'], centre=fault not in ('nocentre', 'both'))
        ls = None
        if fault == 'stale':
            with torch.no_grad():
                ls = gather(old[0](b['x']), b['y'])
        mask, A, logq = apply_fault(fault, b, adv, ls)
        nt = b['valid'].sum(1)
        rec = {}
        for ep in range(epochs):
            logp = gather(model(b['x']), b['y'])
            if ep == 0:
                rec['before'] = metrics(logp.detach(), logq, mask if fault == 'shift' else b['mask'])
                rec['true'] = metrics(logp.detach(), b['logq'], b['mask'])
            ratio = torch.exp(logp - logq)
            gain = ratio * A
            if clip:
                gain = torch.minimum(gain, ratio.clamp(1 - clip, 1 + clip) * A)
            loss = -((mask * gain).sum((1, 2)) / nt)
            opt.zero_grad()
            loss.sum().backward()
            gn = torch.sqrt(sum((q.grad ** 2).flatten(1).sum(1) for q in model.params()))
            opt.step()
            if ep == 0:
                rec['loss'], rec['gnorm'] = loss.detach(), gn
        with torch.no_grad():
            rec['after'] = metrics(gather(model(b['x']), b['y']), b['logq'], b['mask'])
        rec['entropy'] = -(b['logq']).sum((1, 2)) / b['mask'].sum((1, 2))
        rec['trained'] = (mask * (A.abs() > 0)).sum((1, 2)) / b['mask'].sum((1, 2))
        for k in ('ret', 'turns', 'bad', 'hit', 'tokens'):
            rec[k] = b[k]
        hist.append(rec)
    ex[steps] = exact(model)
    return model, hist, ex


# ------------------------------------------------------------------ exact value of a policy, by listing every history
def histories():
    """All prompts of turns 1..T that some secret can produce, with the secrets that fit them."""
    level = [('?', tuple(range(1, N + 1)))]
    out = [level]
    for _ in range(T - 1):
        nxt = []
        for h, fit in level:
            for g in range(1, N + 1):
                lo, hi = tuple(s for s in fit if s < g), tuple(s for s in fit if s > g)
                if lo:
                    nxt.append((h + f'{g}.<', lo))
                if hi:
                    nxt.append((h + f'{g}.>', hi))
        out.append(nxt)
        level = nxt
    return out


H = histories()
PREF = [[]] + [[g] for g in range(1, 10)] + [[1, 0]]                     # prefixes needed for the ten valid guesses


@torch.no_grad()
def guess_probs(model, prompts, chunk=400):
    """(S, len(prompts), N) probabilities of the ten valid guesses."""
    out = []
    for c in range(0, len(prompts), chunk):
        P = prompts[c:c + chunk]
        L = max(len(p) for p in P) + 2
        seqs, last = [], []
        for p in P:
            ids = [ID[ch] for ch in p]
            for pre in PREF:
                s = ids + pre
                last.append(len(s) - 1)
                seqs.append(s + [0] * (L - len(s)))
        x = torch.tensor(seqs)
        lp = model(x[None].expand(model.S, -1, -1))[:, torch.arange(len(seqs)), torch.tensor(last)].double().exp()
        lp = lp.view(model.S, len(P), len(PREF), -1)
        pr = [lp[:, :, 0, g] * lp[:, :, g, DOT] for g in range(1, 10)]
        pr.append(lp[:, :, 0, 1] * lp[:, :, 1, 0] * lp[:, :, 10, DOT])
        out.append(torch.stack(pr, -1))
    return torch.cat(out, 1)


def exact(model):
    """Expected discounted return (gamma), reward, turns, success rate and format errors of each run, without sampling."""
    S = model.S
    tot = {k: torch.zeros(S, dtype=torch.float64) for k in ('J', 'reward', 'turns', 'found', 'bad')}
    weight = {'?': torch.ones(S, dtype=torch.float64)}                   # probability of the guesses so far, secret apart
    first = None
    for t, level in enumerate(H, 1):
        pr = guess_probs(model, [h for h, _ in level])
        if t == 1:
            first = pr[:, 0]
        W = torch.stack([weight[h] for h, _ in level], 1)
        fit = torch.tensor([[1.0 if s in f else 0.0 for s in range(1, N + 1)] for _, f in level], dtype=torch.float64)
        nf = fit.sum(1)
        tot['turns'] += (W * nf).sum(1) / N
        bad = 1 - pr.sum(-1)
        tot['bad'] += (W * nf * bad).sum(1) / N
        hit = (W[..., None] * pr * fit).sum((1, 2)) / N
        tot['found'] += hit
        r = hit - 0.1 * (W * nf * bad).sum(1) / N
        if t == T:
            D = torch.tensor([[0 if g == s else 1 - abs(g - s) / (N - 1) for s in range(1, N + 1)] for g in range(1, N + 1)], dtype=torch.float64)
            r = r + (W[..., None] * pr * (fit @ D.T)).sum((1, 2)) / N
        tot['reward'] += r
        tot['J'] += GAMMA ** (t - 1) * r
        if t < T:
            nw = {}
            for i, (h, _) in enumerate(level):
                for g in range(1, N + 1):
                    v = W[:, i] * pr[:, i, g - 1]
                    nw[h + f'{g}.<'] = v
                    nw[h + f'{g}.>'] = v
            weight = nw
    tot['first'] = first
    return tot


# ------------------------------------------------------------------ the base model: a clone of a beginner
def beginner(rs, text, secret):
    """10% of the turns are garbled. Otherwise half the guesses use the hints and half are uniform on 1..N."""
    if rs.random() < 0.1:
        return ['.', '0.', '00.', '37.', '9<'][rs.integers(5)]
    lo, hi, _ = E.parse(text)
    return f'{rs.integers(lo, hi + 1)}.' if rs.random() < 0.5 else f'{rs.integers(1, N + 1)}.'


def make_base(steps=3000, batch=128, seed=0):
    torch.manual_seed(seed)
    rs = np.random.default_rng(seed)
    model = E.TinyLM()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        rows = []
        while len(rows) < batch:
            secret, text = int(rs.integers(1, N + 1)), '?'
            for turn in range(1, T + 1):
                a = beginner(rs, text, secret)
                rows.append((text, a))
                hint, _, done = E.step(secret, turn, a)
                if done:
                    break
                text += a + hint
        L = max(len(t) + len(a) for t, a in rows)
        ids = torch.tensor([[ID[c] for c in t + a] + [0] * (L - len(t + a)) for t, a in rows])
        m = torch.tensor([[1.0 if len(t) <= k + 1 < len(t + a) else 0.0 for k in range(L - 1)] for t, a in rows])
        logp = gather(model(ids[:, :-1]), ids[:, 1:])
        loss = -(logp * m).sum() / m.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    np.savez_compressed(ROOT / 'data' / f'ch06b-base-{DATE}.npz', **{k: v.numpy() for k, v in model.state_dict().items()})
    return model, loss.item()


GRID = [1.25e-4, 2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2]
TUNE, BATCH = range(1000, 1010), {'A': range(2000, 2020), 'B': range(3000, 3020)}
STEPS, GAMES, LAG = 150, 32, 10
EVALS = (0, 10, 20, 40, 70, 100)
KEEP = ('J', 'reward', 'turns', 'found', 'bad')


def finals(ex):
    return {k: [round(v, 5) for v in ex[k].tolist()] for k in KEEP}


def curves(hist):
    """Mean and standard error over the runs, step by step. Runs without a single usable token at a step are left out there."""
    def ms(x):
        x = x.double()
        x = x[~torch.isnan(x)]
        if len(x) < 2:
            return [None, None]
        return [float(f'{x.mean().item():.4g}'), float(f'{x.std().item() / math.sqrt(len(x)):.2g}')]
    out = {k: [ms(h[k]) for h in hist] for k in ('ret', 'turns', 'bad', 'hit', 'tokens', 'entropy', 'trained', 'gnorm', 'loss')}
    for when in ('before', 'true', 'after'):
        for k in ('kl1', 'kl2', 'ess', 'clipped'):
            out[f'{when}.{k}'] = [ms(h[when][k]) for h in hist]
    return out


def main_runs(path):
    state = E.load_base().state_dict()
    out = json.loads(path.read_text()) if path.exists() else dict(
        grid=GRID, tune=[*TUNE][::9], batch={k: [v[0], v[-1]] for k, v in BATCH.items()}, steps=STEPS, games=GAMES, lag=LAG, gamma=GAMMA,
        tuning={}, best={}, final={}, seconds={})
    todo = [('tuning', f) for f in FAULTS] + [('final', f) for f in FAULTS] + [('same', f) for f in FAULTS] + [('long', 'none')]
    for kind, f in todo:
        key = f'{kind}:{f}'
        have = {row['lr'] for row in out['tuning'].get(f, [])} if kind == 'tuning' else set()
        if key in out['seconds'] and (kind != 'tuning' or have >= set(GRID)):
            continue
        if time.time() - T0 > 200:                     # run the command again to go on
            print('not finished')
            break
        t0 = time.time()
        if kind == 'tuning':
            rows, before = [row for row in out['tuning'].get(f, []) if row['lr'] in GRID], out['best'].get(f)
            for lr in [lr for lr in GRID if lr not in have]:
                _, h, ex = run(state, f, lr, TUNE, STEPS, GAMES, LAG)
                kl = torch.stack([r['after']['kl2'] for r in h]).nanmean().item()
                rows.append(dict(lr=lr, kl=kl, **finals(ex[STEPS])))
            out['grid'], out['tuning'][f] = GRID, sorted(rows, key=lambda r: r['lr'])
            out['best'][f] = max(rows, key=lambda r: sum(r['J']))['lr']
            if before is not None and out['best'][f] != before:     # the grid was widened: run the finals again
                out['seconds'].pop(f'final:{f}', None)
        else:
            lr = out['best'][f if kind == 'final' else 'none']
            if kind == 'same' and out['best'][f] == lr:
                out['final'][key] = out['final'][f'final:{f}']
            else:
                steps, res = (600 if kind == 'long' else STEPS), {}
                for b, seeds in BATCH.items():
                    if kind == 'long' and b == 'B':
                        continue
                    _, h, ex = run(state, f, lr, seeds, steps, GAMES, LAG, evals=EVALS if f == 'none' and kind == 'final' else ())
                    res[b] = finals(ex[steps])
                    if b == 'A' and kind != 'long':
                        res['curves'] = curves(h)
                        res['first'] = [round(v, 4) for v in ex[steps]['first'].mean(0).tolist()]
                    if len(ex) > 1:
                        res[f'evals{b}'] = {str(k): finals(v) for k, v in ex.items()}
                out['final'][key] = dict(lr=lr, **res)
        out['seconds'][key] = round(time.time() - t0 + (out['seconds'].get(key, 0) if kind == 'tuning' else 0), 1)
        path.write_text(json.dumps(out))
        print(key, out['seconds'][key], 's', flush=True)
    else:
        print('all runs done, seconds:', round(sum(out['seconds'].values())))


T0 = time.time()
if __name__ == '__main__':
    torch.set_num_threads(4)
    if sys.argv[1] == 'base':
        m, l = make_base()
        ex = exact(VecLM(m.state_dict(), 1))
        print('final loss', l, {k: v.numpy().round(4).tolist() for k, v in ex.items()}, f'{time.time() - T0:.0f} s')
    else:
        main_runs(ROOT / 'data' / f'ch06b-runs-{DATE}.json')
