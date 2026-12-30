#!/usr/bin/env python3
"""Xiao & Zhu, Section 2.3.5: does a positional scheme trained on short windows survive longer ones?

    uv run --no-project --with numpy --with torch python books/xiao-zhu-foundations-llm/checks/ch02b_extrap.py \
        | tee books/xiao-zhu-foundations-llm/data/ch02b-extrap-2026-11-29.txt
    ... ch02b_extrap.py --quick        # 150 steps, one seed: tests the script in seconds

The book's Fig. 2.9 is a drawing. This script measures the same question on a model small enough for a
laptop CPU: a 2-layer character-level Transformer (d = 64, 4 heads, 0.1M parameters) trained on windows
of m_l = 64 characters of Python source code (the interpreter's own standard library, read in sorted file
order, ASCII only), then evaluated on held-out windows of 64 to 1,024 characters with no further training.

Position schemes: learned absolute (2.74), sinusoidal (2.74), T5 buckets (2.79)-(2.81), ALiBi (2.82)-(2.84,
with Press et al.'s slopes), RoPE (2.85)-(2.94), and no positional signal at all (NoPE, causal mask only).
RoPE is evaluated three ways at long lengths: plain, with linear position interpolation (2.100), and with
base scaling (2.102)-(2.104); and once more after 200 steps of fine-tuning at length 256 with interpolation.
Three seeds per scheme; the page reports mean and standard error over seeds.

Writes data/ch02b-extrap.json.
"""
import json
import math
import sys
import sysconfig
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent.parent
QUICK = "--quick" in sys.argv
torch.set_num_threads(4)
ML, D, H, LAYERS, V = 64, 64, 4, 2, 128
STEPS, BATCH, LR = (150, 32, 3e-3) if QUICK else (1500, 32, 3e-3)
SEEDS = [0] if QUICK else [0, 1, 2]
EVAL_LENS = [64, 128, 256, 512, 1024]
EVAL_CHARS = 60_000 if QUICK else 200_000                    # characters of held-out text per evaluation length


def corpus():
    root = Path(sysconfig.get_paths()["stdlib"])
    files = sorted(p for p in root.glob("*.py"))
    text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in files)
    data = np.frombuffer(text.encode("ascii", errors="replace"), dtype=np.uint8).copy()
    data[data >= V] = ord("?")
    n = len(data)
    return torch.from_numpy(data[: int(0.9 * n)].astype(np.int64)), torch.from_numpy(data[int(0.9 * n):].astype(np.int64)), len(files), n


# ------------------------------------------------------------------------------------------- the model
def sinusoid(n, d):
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    i = torch.arange(0, d, 2, dtype=torch.float32)
    ang = pos / (10000 ** (i / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(ang), torch.cos(ang)
    return pe


def t5_bucket(off, nb=16, dmax=32):
    """(2.79) with n_b/2 exact buckets; off = i - j >= 0. Returns integer buckets 0..nb.
    dist_max = 32 is half the training length, so every bucket, the last included, is trained
    (T5 itself uses dist_max = 128 with training windows of 512)."""
    half = nb // 2
    big = half + (torch.log(off.clamp(min=1).float() / half) / math.log(dmax / half) * half).floor().long()
    return torch.where(off < half, off, big.clamp(max=nb))


def rope_tables(n, dh, base=10000.0, scale=1.0):
    """cos and sin for (2.93); positions are multiplied by `scale` (linear interpolation (2.100) when < 1)."""
    theta = base ** (-torch.arange(0, dh, 2, dtype=torch.float32) / dh)
    ang = (torch.arange(n, dtype=torch.float32) * scale)[:, None] * theta[None]
    return torch.cos(ang).repeat_interleave(2, -1), torch.sin(ang).repeat_interleave(2, -1)


def rotate(x, cos, sin):
    rot = torch.stack((-x[..., 1::2], x[..., 0::2]), -1).flatten(-2)
    return x * cos + rot * sin


class Block(nn.Module):
    def __init__(self, scheme):
        super().__init__()
        self.scheme = scheme
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.o = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.ff = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
        if scheme == "t5":
            self.u = nn.Parameter(torch.zeros(H, 17))                  # one learned bias per bucket and head
        if scheme == "alibi":
            self.register_buffer("slope", torch.tensor([2 ** (-8 * k / H) for k in range(1, H + 1)]))

    def forward(self, x, ctx):
        B, n, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, n, 3, H, D // H).permute(2, 0, 3, 1, 4)
        if self.scheme == "rope":
            q, k = rotate(q, *ctx["rope"]), rotate(k, *ctx["rope"])
        bias = ctx["mask"]
        if self.scheme == "t5":
            bias = bias + self.u[:, ctx["bucket"]]
        if self.scheme == "alibi":
            bias = bias - self.slope[:, None, None] * ctx["off"].float()
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.o(a.transpose(1, 2).reshape(B, n, D))
        return x + self.ff(self.ln2(x))


class LM(nn.Module):
    def __init__(self, scheme):
        super().__init__()
        self.scheme = scheme
        self.emb = nn.Embedding(V, D)
        if scheme == "learned":
            self.pos = nn.Embedding(ML, D)
        self.blocks = nn.ModuleList(Block(scheme) for _ in range(LAYERS))
        self.ln, self.head = nn.LayerNorm(D), nn.Linear(D, V)

    def forward(self, idx, rope_scale=1.0, rope_base=10000.0):
        n = idx.shape[1]
        x = self.emb(idx)
        if self.scheme == "learned":
            x = x + self.pos(torch.arange(n))                    # fails beyond ML: there is no embedding to look up
        if self.scheme == "sinusoid":
            x = x + sinusoid(n, D)
        i = torch.arange(n)
        off = i[:, None] - i[None, :]
        ctx = {"mask": torch.zeros(n, n).masked_fill(off < 0, float("-inf")), "off": off.clamp(min=0)}
        if self.scheme == "t5":
            ctx["bucket"] = t5_bucket(off.clamp(min=0))
        if self.scheme == "rope":
            ctx["rope"] = rope_tables(n, D // H, rope_base, rope_scale)
        for b in self.blocks:
            x = b(x, ctx)
        return self.head(self.ln(x))


# ------------------------------------------------------------------------------------------- train / evaluate
def batch(data, n, g):
    ix = torch.randint(len(data) - n - 1, (BATCH,), generator=g)
    x = torch.stack([data[i:i + n] for i in ix])
    y = torch.stack([data[i + 1:i + n + 1] for i in ix])
    return x, y


def train(model, data, steps, n, seed, lr=LR, **fw):
    g = torch.Generator().manual_seed(1000 + seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    model.train()
    for _ in range(steps):
        x, y = batch(data, n, g)
        loss = F.cross_entropy(model(x, **fw).reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return float(loss.detach())


@torch.no_grad()
def evaluate(model, data, n, **fw):
    """Mean loss (nats/char) over non-overlapping held-out windows of length n, and the loss on positions >= ML."""
    model.eval()
    windows = min(len(data) // (n + 1), max(4, EVAL_CHARS // n))
    tot, far, cnt, cnt_far = 0.0, 0.0, 0, 0
    for w0 in range(0, windows, 8):
        ws = range(w0, min(windows, w0 + 8))
        x = torch.stack([data[w * (n + 1): w * (n + 1) + n] for w in ws])
        y = torch.stack([data[w * (n + 1) + 1: w * (n + 1) + n + 1] for w in ws])
        l = F.cross_entropy(model(x, **fw).reshape(-1, V), y.reshape(-1), reduction="none").view(len(ws), n)
        tot += float(l.sum()); cnt += l.numel()
        if n > ML:
            far += float(l[:, ML:].sum()); cnt_far += l[:, ML:].numel()
    return tot / cnt, (far / cnt_far if cnt_far else None)


def main():
    t0 = time.time()
    tr, te, nfiles, nchars = corpus()
    print(f"# corpus: {nfiles} files of the Python {sys.version.split()[0]} standard library, {nchars:,} characters; "
          f"train {len(tr):,}, held out {len(te):,}")
    print(f"# model: {LAYERS} layers, d={D}, {H} heads, trained {STEPS} steps x {BATCH} windows of {ML} chars, AdamW lr {LR}, seeds {SEEDS}")
    print(f"# torch {torch.__version__}, {torch.get_num_threads()} threads")
    schemes = ["learned", "sinusoid", "nope", "t5", "alibi", "rope"]
    variants = {s: s for s in schemes}
    variants.update({"rope_pi": "rope", "rope_ntk": "rope", "rope_pi_ft": "rope"})
    res = {v: {str(n): [] for n in EVAL_LENS} for v in variants}
    far = {v: {str(n): [] for n in EVAL_LENS} for v in variants}
    nparams = {}
    for seed in SEEDS:
        for s in schemes:
            torch.manual_seed(seed)
            model = LM(s)
            nparams[s] = sum(p.numel() for p in model.parameters())
            last = train(model, tr, STEPS, ML, seed)
            line = f"seed {seed} {s:9s} params {nparams[s]:,} final train loss {last:.3f} | eval"
            for n in EVAL_LENS:
                if s == "learned" and n > ML:
                    continue
                a, b = evaluate(model, te, n)
                res[s][str(n)].append(a); far[s][str(n)].append(b)
                line += f"  {n}: {a:.3f}" + (f" (far {b:.3f})" if b is not None else "")
            print(line, f"[{time.time() - t0:.0f}s]", flush=True)
            if s == "rope":
                dh = D // H
                for v, fw_of in (("rope_pi", lambda n: {"rope_scale": min(1.0, ML / n)}),
                                 ("rope_ntk", lambda n: {"rope_base": 10000.0 * max(1.0, n / ML) ** (dh / (dh - 2))})):
                    line = f"seed {seed} {v:9s} (same weights, no training) | eval"
                    for n in EVAL_LENS:
                        a, b = evaluate(model, te, n, **fw_of(n))
                        res[v][str(n)].append(a); far[v][str(n)].append(b)
                        line += f"  {n}: {a:.3f}" + (f" (far {b:.3f})" if b is not None else "")
                    print(line, flush=True)
                # fine-tune 200 steps at length 256 with interpolation scale 1/4, as Chen et al. (2023) do at scale
                ft_steps = 30 if QUICK else 200
                train(model, tr, ft_steps, 4 * ML, seed + 50, lr=1e-3, rope_scale=0.25)
                line = f"seed {seed} rope_pi_ft (+{ft_steps} steps at 256, scale 1/4) | eval"
                for n in EVAL_LENS:
                    a, b = evaluate(model, te, n, rope_scale=min(0.25, ML / n))
                    res["rope_pi_ft"][str(n)].append(a); far["rope_pi_ft"][str(n)].append(b)
                    line += f"  {n}: {a:.3f}" + (f" (far {b:.3f})" if b is not None else "")
                print(line, f"[{time.time() - t0:.0f}s]", flush=True)

    def stats(xs):
        xs = [x for x in xs if x is not None]
        if not xs:
            return None
        m = float(np.mean(xs))
        se = float(np.std(xs, ddof=1) / math.sqrt(len(xs))) if len(xs) > 1 else 0.0
        return [m, se]

    out = {"meta": {"steps": STEPS, "batch": BATCH, "ml": ML, "d": D, "heads": H, "layers": LAYERS, "seeds": SEEDS,
                    "files": nfiles, "chars": nchars, "torch": torch.__version__, "python": sys.version.split()[0],
                    "quick": QUICK, "params": nparams, "date": "2026-11-29", "seconds": round(time.time() - t0)},
           "lens": EVAL_LENS, "loss": {v: {n: stats(res[v][n]) for n in res[v]} for v in res},
           "far": {v: {n: stats(far[v][n]) for n in far[v]} for v in far}}
    print("\n# mean loss over the whole window (nats per character), mean +- s.e. over seeds")
    print("scheme      " + "".join(f"{n:>16d}" for n in EVAL_LENS))
    for v in res:
        print(f"{v:11s} " + "".join(f"{'—':>16s}" if out['loss'][v][str(n)] is None else f"{out['loss'][v][str(n)][0]:10.3f} ±{out['loss'][v][str(n)][1]:.3f}" for n in EVAL_LENS))
    print("\n# loss on positions 64 and beyond only")
    for v in far:
        print(f"{v:11s} " + "".join(f"{'—':>16s}" if out['far'][v][str(n)] is None else f"{out['far'][v][str(n)][0]:10.3f} ±{out['far'][v][str(n)][1]:.3f}" for n in EVAL_LENS))
    if not QUICK:
        (HERE / "data" / "ch02b-extrap.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
