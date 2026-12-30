#!/usr/bin/env python3
"""Measured figures for Section 3.3: prompt search, soft prompts, prefixes and context distillation
on one frozen tiny model.

    uv run --no-project --with numpy --with torch python books/xiao-zhu-foundations-llm/checks/ch03c_softprompt.py <mode>

Modes (each writes data/ch03c-<mode>-2026-11-29.txt and data/ch03c-<mode>.json, then rebuilds assets/ch03c-data.js):
  pretrain   train the tiny model of code/ch03c_examples.py (2 layers, d = 64, 108,191 weights) on four tasks,
             three instructions each, 3,000 steps; report exact-match accuracy for every instruction.
  softA      Task A: 'reverse' with NO instruction. Prompt tuning and prefix tuning with n = 1, 2, 4, 8, 16
             vectors, LoRA with r = 1, 4, and full fine-tuning; 3 seeds each; learning rate per method chosen
             on a separate pilot seed from a grid of three, logged.
  softB      Task B, decided before any run: 'reverse, then shift each letter', which the model was never
             trained on. Same methods.
  distill    Context distillation (3.13)-(3.18): teacher = the frozen model reading 'reverse the letters';
             student = a copy reading the one-letter instruction 'r', trained on unlabelled inputs with the
             token-level KL (3.16) or the teacher's greedy tokens (3.15); plus a 4-vector soft context sigma
             trained with the KL (3.25). Accuracy curves, and what the full-fine-tuned student forgot.
  search     Section 3.3.1 on the frozen model: a pool of word-level prompts for 'reverse' with no
             'reverse' or 'backwards' in the initial pool; evaluate (mean log-probability of the right
             output), prune to 3, expand by word edits, 6 rounds.
  data       only rebuild assets/ch03c-data.js from data/ch03c-*.json.

The pretrained model is cached in .scratch/xiao-zhu-foundations-llm-ch03c/tinylm.pt (delete it to retrain).
Everything is seeded; torch runs on 2 CPU threads.
"""
import copy
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

BOOK = Path(__file__).resolve().parents[1]
ROOT = BOOK.parents[1]
sys.path.insert(0, str(BOOK / "code"))
from ch03c_examples import (LETTERS, NEW_TASK, STOI, TASKS, PrefixTuning, PromptTuning, TinyLM, add_lora,  # noqa: E402
                            batch, distill_loss, edit_expand, exact_match, greedy, masked_ce, mean_logprob,
                            pretrain, prompt_search, random_input, trainable)

DATE = "2026-11-29"
CACHE = ROOT / ".scratch" / "xiao-zhu-foundations-llm-ch03c" / "tinylm.pt"
torch.set_num_threads(2)
LINES = []


def log(s=""):
    print(s, flush=True)
    LINES.append(s)


def load_lm():
    if CACHE.exists():
        lm = TinyLM()
        lm.load_state_dict(torch.load(CACHE, weights_only=True))
        return lm.eval()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    lm = pretrain(steps=3000, seed=0, log=log)
    log(f"  pre-training took {time.time() - t:.0f} s")
    torch.save(lm.state_dict(), CACHE)
    return lm


def test_inputs(n=500, seed=7):
    rng = random.Random(seed)
    return [random_input(rng) for _ in range(n)]


TEST = test_inputs()
VAL = test_inputs(64, seed=11)


# ------------------------------------------------------------------------------------------ pretrain
def mode_pretrain():
    lm = load_lm()
    out = {"weights": sum(p.numel() for p in lm.parameters()), "tasks": {}}
    log(f"tiny model: {out['weights']:,} weights, 2 layers, d = 64, 4 heads; vocabulary {len(STOI)}")
    for name, (f, instrs) in TASKS.items():
        accs = {i: exact_match(lm, [(i + ":" + z + ">", f(z)) for z in TEST]) for i in instrs}
        out["tasks"][name] = accs
        log(f"  {name:8s} " + "   ".join(f"'{i}' {a:.3f}" for i, a in accs.items()))
    none = {name: exact_match(lm, [(":" + z + ">", f(z)) for z in TEST]) for name, (f, _) in TASKS.items()}
    out["no_instruction"] = none
    log("  no instruction (':z>'):  " + "  ".join(f"{k} {v:.3f}" for k, v in none.items()))
    out["new_task_hard"] = exact_match(lm, [("reverse the letters:" + z + ">", NEW_TASK(z)) for z in TEST])
    log(f"  task B with the instruction 'reverse the letters': {out['new_task_hard']:.3f}")
    return out


# ------------------------------------------------------------------------------------------ soft prompts
def train(model, task, lr, steps=400, seed=1, B=64):
    torch.manual_seed(seed)
    rng = random.Random(1000 + seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        ids, mask = batch([(":" + z + ">", task(z)) for z in (random_input(rng) for _ in range(B))])
        loss = masked_ce(model(ids), ids, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    model.eval()
    return exact_match(model, [(":" + z + ">", task(z)) for z in TEST]), loss.item()


def method(lm, kind, size, seed):
    torch.manual_seed(500 + seed)                       # the initial soft vectors / adapters depend on the seed
    m = copy.deepcopy(lm)
    if kind == "prompt":
        return PromptTuning(m, size)
    if kind == "prefix":
        return PrefixTuning(m, size)
    if kind == "lora":
        return add_lora(m, size)
    return m.train().requires_grad_(True)


GRID = {"prompt": [0.01, 0.03, 0.1, 0.3, 1.0], "prefix": [0.01, 0.03, 0.1, 0.3, 1.0],
        "lora": [1e-3, 3e-3, 1e-2, 3e-2, 1e-1], "full": [1e-4, 3e-4, 1e-3, 3e-3]}
PILOT = {"prompt": [4, 16], "prefix": [4, 16], "lora": [1, 4], "full": [0]}
SIZES = {"prompt": [1, 2, 4, 8, 16], "prefix": [1, 2, 4, 8, 16], "lora": [1, 4], "full": [0]}


def mode_soft(which):
    lm = load_lm()
    task = (lambda z: z[::-1]) if which == "A" else NEW_TASK
    log(f"Task {which}: {'reverse, no instruction' if which == 'A' else 'reverse then shift, no instruction (new task)'}")
    log("400 steps of Adam, batch 64, gradient norm clipped at 1; exact match on 500 held-out inputs; inputs ':z>' with tokens at positions 16+")
    lr, pilot = {}, {}
    for kind, grid in GRID.items():
        res = {g: statistics.mean(train(method(lm, kind, size, 99), task, g, seed=99)[0] for size in PILOT[kind]) for g in grid}
        lr[kind] = max(res, key=res.get)
        pilot[kind] = res
        edge = " (edge of the grid)" if lr[kind] in (grid[0], grid[-1]) else ""
        log(f"  pilot (seed 99, mean over sizes {PILOT[kind]}) {kind:6s}: " + "  ".join(f"lr {g:g} -> {a:.3f}" for g, a in res.items()) + f"   chose {lr[kind]:g}{edge}")
    rows = []
    for kind, sizes in SIZES.items():
        for size in sizes:
            accs, n_par = [], None
            for seed in (1, 2, 3):
                m = method(lm, kind, size, seed)
                n_par = trainable(m)
                accs.append(train(m, task, lr[kind], seed=seed)[0])
            mean, se = statistics.mean(accs), statistics.stdev(accs) / 3 ** 0.5
            rows.append({"kind": kind, "size": size, "params": n_par, "lr": lr[kind], "acc": accs, "mean": mean, "se": se})
            log(f"  {kind:6s} size {size:2d}  {n_par:7,d} trained numbers   accuracy {mean:.3f} ± {se:.3f}   seeds {', '.join(f'{a:.3f}' for a in accs)}")
    out = {"task": which, "lr": lr, "pilot": {k: {str(g): a for g, a in v.items()} for k, v in pilot.items()}, "rows": rows}
    if which == "A":
        # The first attempt put the tokens at positions n, n+1, ... and failed for small n: the model never saw
        # an input that early. Logged here so the page can state it.
        naive = []
        for seed in (1, 2, 3):
            m = method(lm, "prompt", 4, seed)
            m.start = 4
            naive.append(train(m, task, lr["prompt"], seed=seed)[0])
        out["naive_positions_n4"] = naive
        log(f"  prompt n=4 with tokens at positions 4+ (the naive placement): {', '.join(f'{a:.3f}' for a in naive)}")
        # What do learned soft vectors look like? Cosine to the nearest token embedding.
        m = method(lm, "prompt", 4, 1)
        train(m, task, lr["prompt"], seed=1)
        E = F.normalize(lm.tok.weight[1:], dim=-1)
        P = F.normalize(m.p.detach(), dim=-1)
        cos = P @ E.T
        best = cos.max(1)
        vocab = list(STOI)[1:]
        tt = (E @ E.T).fill_diagonal_(-1).max(1).values
        out["soft_vectors"] = {"nearest": [vocab[i] for i in best.indices.tolist()], "cos": best.values.tolist(),
                               "norm": m.p.detach().norm(dim=-1).tolist(), "token_norm": lm.tok.weight[1:].norm(dim=-1).mean().item(),
                               "token_token_cos_median": tt.median().item()}
        sv = out["soft_vectors"]
        log("  learned soft prompt (n=4, seed 1): nearest tokens " + ", ".join(f"'{t}' (cos {c:.2f})" for t, c in zip(sv['nearest'], sv['cos']))
            + f"; norms {', '.join(f'{v:.1f}' for v in sv['norm'])} vs mean token norm {sv['token_norm']:.2f};"
            + f" median nearest-neighbour cosine among real tokens {sv['token_token_cos_median']:.2f}")
    return out


# ------------------------------------------------------------------------------------------ distillation
def mode_distill():
    lm = load_lm()
    long_c, short_c = "reverse the letters", "r"
    teacher = lm
    f = TASKS["reverse"][0]
    log(f"teacher reads '{long_c}:z>' ({len(long_c) + 1} characters before z); student reads '{short_c}:z>' ({len(short_c) + 1})")
    log(f"  teacher accuracy {exact_match(teacher, [(long_c + ':' + z + '>', f(z)) for z in TEST]):.3f};"
        f"  untrained student with '{short_c}' {exact_match(teacher, [(short_c + ':' + z + '>', f(z)) for z in TEST]):.3f}")

    def teacher_targets(zs):
        """The teacher's greedy outputs y-hat, grouped by input length so each group decodes as one batch."""
        out = {}
        for n in set(map(len, zs)):
            grp = [z for z in zs if len(z) == n]
            for z, y in zip(grp, greedy(teacher, [long_c + ":" + z + ">" for z in grp])):
                out[z] = y
        return [out[z] for z in zs]

    def run(kind, student_kind, lr, seed, steps=300, every=25):
        torch.manual_seed(700 + seed)
        rng = random.Random(2000 + seed)
        if student_kind == "full":
            student = copy.deepcopy(lm).train().requires_grad_(True)
            prefix = short_c
        else:
            student = PromptTuning(copy.deepcopy(lm), 4, start=len(long_c))   # sigma takes the place of c
            prefix = ""
        opt = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=lr)
        curve, ent = [], []
        for step in range(steps + 1):
            if step % every == 0:
                student.eval()
                curve.append(exact_match(student, [(prefix + ":" + z + ">", f(z)) for z in TEST]))
                student.train()
            if step == steps:
                break
            zs = [random_input(rng) for _ in range(64)]
            ys = teacher_targets(zs)                                         # no labels are used, only y-hat
            ids_t, mask_t = batch([(long_c + ":" + z + ">", y) for z, y in zip(zs, ys)])
            ids_s, mask_s = batch([(prefix + ":" + z + ">", y) for z, y in zip(zs, ys)])
            with torch.no_grad():
                lt = teacher(ids_t)
            # line up the output positions of the two sequences (their prefixes differ in length)
            sh = len(long_c) - len(prefix)
            lt = lt[:, sh:sh + ids_s.shape[1]]
            lt = torch.cat([lt, lt.new_zeros(lt.shape[0], ids_s.shape[1] - lt.shape[1], lt.shape[2])], 1) if lt.shape[1] < ids_s.shape[1] else lt
            loss = distill_loss(student(ids_s), lt, mask_s, kind)
            with torch.no_grad():
                p = F.softmax(lt, -1)
                ent.append(float(((-(p * torch.log(p + 1e-30)).sum(-1)) * mask_s).sum() / mask_s.sum()))
            opt.zero_grad()
            loss.backward()
            opt.step()
        student.eval()
        forgot = None
        if student_kind == "full":
            forgot = {name: exact_match(student, [(instrs[0] + ":" + z + ">", g(z)) for z in TEST]) for name, (g, instrs) in TASKS.items()}
        return curve, forgot, statistics.mean(ent)

    out = {"long": long_c, "short": short_c, "every": 25, "steps": 300, "runs": {}}
    for tag, kind, sk, lr in [("full_kl", "kl", "full", 1e-3), ("full_hard", "hard", "full", 1e-3), ("sigma_kl", "kl", "sigma", 0.1)]:
        curves, forg, ents = [], [], []
        for seed in (1, 2, 3):
            c, fg, e = run(kind, sk, lr, seed)
            curves.append(c)
            forg.append(fg)
            ents.append(e)
        mean = [statistics.mean(v) for v in zip(*curves)]
        out["runs"][tag] = {"curves": curves, "mean": mean, "forgot": forg, "teacher_entropy": statistics.mean(ents), "lr": lr}
        log(f"  {tag:9s} lr {lr:g}: accuracy every 25 steps (mean of 3 seeds) " + " ".join(f"{v:.2f}" for v in mean))
        log(f"            final per seed {', '.join(f'{c[-1]:.3f}' for c in curves)};  mean teacher entropy on y-hat {statistics.mean(ents):.4f} nats")
        if sk == "full":
            for name in TASKS:
                log(f"            after distillation, '{TASKS[name][1][0]}': " + ", ".join(f"{fg[name]:.3f}" for fg in forg))
    return out


# ------------------------------------------------------------------------------------------ search
def mode_search():
    """Settings: pool of 6, keep 4, 4 edits per survivor, 15 rounds, five seeds; the scene replays the first.

    A first attempt (keep 3, 4 edits, 6 rounds, one seed) never produced 'reverse' or 'backwards' and ended
    at 'letters in' with 0% exact match; the longer search was chosen after it and is reported with all seeds."""
    lm = load_lm()
    f = TASKS["reverse"][0]
    words = ["reverse", "backwards", "write", "it", "the", "letters", "copy", "sort", "shift", "each", "in", "order", "up", "one", "please", "them"]
    pool_words = [w for w in words if w not in ("reverse", "backwards")]
    score = lambda c: mean_logprob(lm, [(c + ":" + z + ">", f(z)) for z in VAL])
    acc = lambda c: exact_match(lm, [(c + ":" + z + ">", f(z)) for z in TEST])
    log("search: pool of 6 (no 'reverse', no 'backwards'), keep 4, 4 word edits per survivor, 15 rounds")
    log("score = mean log-probability per output token on 64 validation inputs; accuracy = exact match on 500 held-out inputs")
    out = {"words": words, "keep": 4, "per": 4, "rounds_n": 15, "seeds": []}
    for seed in (3, 4, 5, 6, 7):
        rng = random.Random(seed)
        init = [" ".join(rng.choice(pool_words) for _ in range(rng.randint(2, 3))) for _ in range(6)]
        best, s, hist = prompt_search(init, score, edit_expand(words, random.Random(seed + 1), per=4), keep=4, rounds=15)
        n_eval = len({c for h in hist for c, _, _ in h})
        first_kw = next((r + 1 for r, h in enumerate(hist) if any(("reverse" in c.split() or "backwards" in c.split()) for c, _, _ in h)), None)
        row = {"seed": seed, "init": init, "best": best, "best_score": s, "best_acc": acc(best), "evaluated": n_eval,
               "leader_by_round": [h[0][1] for h in hist], "first_keyword_round": first_kw}
        if seed == 3:
            row["rounds"] = [[{"prompt": c, "score": sc, "kept": k, "acc": acc(c) if k else None} for c, sc, k in h] for h in hist]
        out["seeds"].append(row)
        log(f"  seed {seed}: start {init}")
        log(f"      best '{best}': score {s:.3f} (per-token probability {math.exp(s):.3f}), exact match {row['best_acc']:.3f};"
            f" {n_eval} distinct prompts scored; a key word first appeared in round {first_kw}")
        log("      leader by round: " + " ".join(f"{v:.2f}" for v in row["leader_by_round"]))
    out["reference"] = {c: {"score": score(c), "acc": acc(c)} for c in TASKS["reverse"][1]}
    log("  for comparison, the hand-written instructions the model was trained with: "
        + "; ".join(f"'{c}' {v['score']:.4f} (acc {v['acc']:.3f})" for c, v in out["reference"].items()))
    S = out["seeds"][0]
    out.update({"rounds": S["rounds"], "best": S["best"], "best_score": S["best_score"], "best_acc": S["best_acc"], "init": S["init"]})
    for r, h in enumerate(S["rounds"]):
        log(f"  seed 3, round {r + 1}: kept " + "; ".join(f"'{x['prompt']}' {x['score']:.3f} (acc {x['acc']:.2f})" for x in h if x["kept"]))
    return out


# ------------------------------------------------------------------------------------------ data.js
def write_data():
    blob = {}
    for p in sorted((BOOK / "data").glob("ch03c-*.json")):
        blob[p.stem.replace("ch03c-", "")] = json.loads(p.read_text())
    js = "/* Generated by checks/ch03c_softprompt.py and checks/ch03c_selfinfo.py from data/ch03c-*.json. Do not edit. */\n"
    js += "window.CH03C = " + json.dumps(blob, separators=(",", ":")) + ";\n"
    (BOOK / "assets" / "ch03c-data.js").write_text(js)
    print(f"wrote assets/ch03c-data.js ({len(js):,} bytes; keys {list(blob)})")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "data"
    if mode != "data":
        t0 = time.time()
        log(f"# ch03c {mode} · {DATE} · torch {torch.__version__} · 2 CPU threads")
        out = {"pretrain": mode_pretrain, "softA": lambda: mode_soft("A"), "softB": lambda: mode_soft("B"),
               "distill": mode_distill, "search": mode_search}[mode]()
        log(f"# {time.time() - t0:.0f} s")
        (BOOK / "data" / f"ch03c-{mode}.json").write_text(json.dumps(out, indent=1))
        (BOOK / "data" / f"ch03c-{mode}-{DATE}.txt").write_text("\n".join(LINES) + "\n")
    write_data()
