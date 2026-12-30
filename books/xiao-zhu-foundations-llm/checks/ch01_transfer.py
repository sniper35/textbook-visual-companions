#!/usr/bin/env python3
"""Chapter 1 (Pre-training), Xiao & Zhu: does masked-LM pre-training on unlabeled text help a classifier
trained on a few labels? A laptop-sized version of the chapter's central claim (pp. 1-5, 30-35).

    uv run --no-project --with numpy --with torch python books/xiao-zhu-foundations-llm/checks/ch01_transfer.py \
        > books/xiao-zhu-foundations-llm/data/ch01-transfer-2026-11-29.txt

Writes data/ch01-transfer.json. Uses TinyBert, bert_mask, mlm_loss and make_optimizer from
code/ch01_examples.py, so the code on the page is the code that ran.

The world. A vocabulary of 40 adjectives, 20 with positive and 20 with negative meaning, plus nouns and
function words. Unlabeled text (pre-training) puts the adjectives in contexts that reveal their polarity
("i love the food , it was ADJ", "the room was ADJ and ADJ" with two of the same polarity, ...).
The labeled task is "the NOUN seemed ADJ" -> positive / negative, a template with no polarity cue
besides the adjective. Labeled training sentences use only 10 + 10 of the adjectives ("seen"); the test
is on sentences with the other 10 + 10 ("held out"), which never appear with a label. A model can only
classify those from what unlabeled text taught it.

Three ways to get a classifier, on the same labeled examples (paired by seed):
  scratch: TinyBert from random initialisation, everything trained on the labels;
  frozen:  pre-trained TinyBert, only the head on h_cls trained (omega in the book's notation);
  full:    pre-trained TinyBert, encoder and head trained together (1.22).
Also measured: the masked-LM loss on held-out unlabeled text before and after fine-tuning
(the catastrophic forgetting of p. 35, in miniature).
"""
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BOOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BOOK / "code"))
from ch01_examples import TinyBert, bert_mask, make_optimizer, mlm_loss  # noqa: E402

torch.set_num_threads(2)
QUICK = "--quick" in sys.argv or "--probe" in sys.argv

POS = "good great lovely superb excellent pleasant charming brilliant wonderful delightful splendid cosy friendly tasty fresh bright elegant perfect fine amazing".split()
NEG = "bad awful terrible horrible dreadful poor nasty rude bland stale dirty noisy gloomy shabby boring dull cold rotten lousy grim".split()
NOUNS = "food room service view staff music film book hotel garden trip show".split()
WORDS = "the a i we it was is and , . love hate happy upset because such will come back never seemed looked felt were".split()
SPECIAL = ["[PAD]", "[CLS]", "[SEP]", "[MASK]"]
VOCAB = SPECIAL + WORDS + NOUNS + POS + NEG
ID = {w: i for i, w in enumerate(VOCAB)}
PAD, CLS, SEP, MASK = 0, 1, 2, 3
SEEN = POS[:10] + NEG[:10]
HELD = POS[10:] + NEG[10:]
T = 14


def unlabeled(rng):
    """One pre-training sentence. Polarity shows only through context: which words the adjective sits with."""
    s = rng.random() < 0.5
    A, noun = (POS if s else NEG), rng.choice(NOUNS)
    a, b = rng.choice(A), rng.choice(A)
    k = rng.randrange(5)
    if k == 0:
        w = f"i {'love' if s else 'hate'} the {noun} , it was {a}"
    elif k == 1:
        w = f"the {noun} {rng.choice(['was', 'seemed', 'looked'])} {a} and {b}"
    elif k == 2:
        w = f"we were {'happy' if s else 'upset'} because the {noun} was {a}"
    elif k == 3:
        w = f"such a {a} {noun} , we will {'come back' if s else 'never come back'}"
    else:
        w = f"the {noun} felt {a} , {rng.choice(['the', 'a'])} {rng.choice(NOUNS)} was {b}"
    return w.split()


def labeled(rng, adjs):
    a = rng.choice(adjs)
    return f"the {rng.choice(NOUNS)} {rng.choice(['seemed', 'looked'])} {a}".split(), int(a in POS)


def encode(sents):
    ids = torch.full((len(sents), T), PAD)
    for r, w in enumerate(sents):
        seq = [CLS] + [ID[t] for t in w] + [SEP]
        ids[r, :len(seq)] = torch.tensor(seq)
    return ids


def specials(ids):
    return (ids == PAD) | (ids == CLS) | (ids == SEP)


def heldout_mlm(model, ids, seed=123):
    """MLM loss and masked-token accuracy on fixed held-out text with a fixed corruption."""
    g = torch.Generator().manual_seed(seed)
    x_bar, labels = bert_mask(ids, len(VOCAB), MASK, specials(ids), gen=g)
    with torch.no_grad():
        logits = model.mlm_logits(model(x_bar, pad=ids == PAD))
        loss = float(mlm_loss(logits, labels))
        sel = labels != -100
        acc = float((logits.argmax(-1)[sel] == labels[sel]).float().mean())
    return loss, acc


def pretrain(seed, steps, eval_ids, batch=128, lr=1e-3):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = TinyBert(len(VOCAB), max_len=T)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    g = torch.Generator().manual_seed(seed)
    curve = []
    for step in range(1, steps + 1):
        ids = encode([unlabeled(rng) for _ in range(batch)])
        x_bar, labels = bert_mask(ids, len(VOCAB), MASK, specials(ids), gen=g)
        loss = mlm_loss(model.mlm_logits(model(x_bar, pad=ids == PAD)), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == 1:
            l, a = heldout_mlm(model, eval_ids)
            curve.append([step, round(l, 4), round(a, 4)])
    return model, curve


def finetune(model, ids, y, mode, steps=300):
    opt, n_train = make_optimizer(model, mode)
    model.train()
    for _ in range(steps):
        loss = F.cross_entropy(model.classify(model(ids, pad=ids == PAD)), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return n_train


def accuracy(model, ids, y):
    with torch.no_grad():
        return float((model.classify(model(ids, pad=ids == PAD)).argmax(-1) == y).float().mean())


def adjective_pca(model):
    """2-D principal components of the 40 adjective embeddings (rows of the token embedding)."""
    E = model.tok.weight.detach().numpy()[[ID[a] for a in POS + NEG]]
    E = E - E.mean(0)
    U, S, Vt = np.linalg.svd(E, full_matrices=False)
    xy = E @ Vt[:2].T
    xy /= np.abs(xy).max()
    return xy.round(4).tolist(), float((S[:2] ** 2).sum() / (S ** 2).sum())


def polarity_gap(model):
    """Mean cosine similarity of adjective embeddings within a polarity minus across polarities."""
    E = F.normalize(model.tok.weight.detach()[[ID[a] for a in POS + NEG]], dim=1)
    C = (E @ E.T).numpy()
    same = np.zeros((40, 40), bool)
    same[:20, :20] = same[20:, 20:] = True
    off = ~np.eye(40, dtype=bool)
    return float(C[same & off].mean() - C[~same].mean())


def main():
    t0 = time.time()
    seeds = [0, 1] if QUICK else list(range(6))
    Ns = [8, 32] if QUICK else [8, 16, 32, 64, 128, 256]
    steps = 300 if QUICK else 3000
    for a in sys.argv:                                   # --probe: one seed, full pre-training, two sizes
        if a == "--probe":
            seeds, Ns, steps = [0], [32, 256], 3000
    erng = random.Random(999)
    eval_ids = encode([unlabeled(erng) for _ in range(2000)])
    test_held = [labeled(erng, HELD) for _ in range(1000)]
    test_seen = [labeled(erng, SEEN) for _ in range(1000)]
    th_ids, th_y = encode([w for w, _ in test_held]), torch.tensor([y for _, y in test_held])
    ts_ids, ts_y = encode([w for w, _ in test_seen]), torch.tensor([y for _, y in test_seen])
    print(f"# vocabulary {len(VOCAB)} tokens, 40 adjectives (20 seen with labels, 20 held out); {len(seeds)} seeds; "
          f"pre-training {steps} steps x 128 sentences; fine-tuning 300 full-batch AdamW steps, lr 1e-3")
    # A no-context baseline: the entropy of the token distribution at masked positions of the held-out text.
    toks = eval_ids[~specials(eval_ids)]
    p = torch.bincount(toks, minlength=len(VOCAB)).float()
    p = p[p > 0] / p.sum()
    unigram = float(-(p * p.log()).sum())
    print(f"# unigram entropy of held-out tokens: {unigram:.3f} nats (an MLM that ignores context scores this)")

    res = {"meta": {"seeds": seeds, "Ns": Ns, "pretrain_steps": steps, "vocab": len(VOCAB), "unigram_nats": unigram,
                    "torch": torch.__version__},
           "curves": [], "acc": {m: {"held": {}, "seen": {}} for m in ("scratch", "frozen", "full")},
           "forget": {"before": [], "full": [], "frozen": []}, "trainable": {}}
    pcas = {}
    for seed in seeds:
        rand_model = TinyBert(len(VOCAB), max_len=T)
        torch.manual_seed(seed)
        model, curve = pretrain(seed, steps, eval_ids)
        res["curves"].append(curve)
        state = {k: v.clone() for k, v in model.state_dict().items()}
        before = heldout_mlm(model, eval_ids)
        if seed == seeds[0]:
            torch.manual_seed(seed)
            pcas["random"] = adjective_pca(TinyBert(len(VOCAB), max_len=T))
            pcas["pretrained"] = adjective_pca(model)
            res["gap"] = {"random": polarity_gap(TinyBert(len(VOCAB), max_len=T)), "pretrained": polarity_gap(model)}
        print(f"seed {seed}: pre-trained in {time.time() - t0:.0f}s, held-out MLM loss {curve[0][1]:.3f} -> {before[0]:.3f}, "
              f"masked-token accuracy {before[1]:.3f}")
        del rand_model
        for N in Ns:
            rng = random.Random(1000 * seed + N)
            half = [labeled(rng, SEEN[:10]) for _ in range(N // 2)] + [labeled(rng, SEEN[10:]) for _ in range(N - N // 2)]
            ids, y = encode([w for w, _ in half]), torch.tensor([lab for _, lab in half])
            for mode in ("scratch", "frozen", "full"):
                torch.manual_seed(10_000 + 100 * seed + N)      # same head initialisation for every mode
                m = TinyBert(len(VOCAB), max_len=T)
                if mode != "scratch":
                    head = {k: v.clone() for k, v in m.state_dict().items() if k.startswith("cls_head")}
                    m.load_state_dict({**state, **head})
                n_train = finetune(m, ids, y, "full" if mode == "scratch" else mode)
                res["trainable"][mode] = n_train
                res["acc"][mode]["held"].setdefault(str(N), []).append(accuracy(m, th_ids, th_y))
                res["acc"][mode]["seen"].setdefault(str(N), []).append(accuracy(m, ts_ids, ts_y))
                if N == Ns[-1] and mode != "scratch":
                    res["forget"][mode].append(heldout_mlm(m, eval_ids)[0])
            if N == Ns[-1]:
                res["forget"]["before"].append(before[0])
        line = "  ".join(f"N={N}: " + "/".join(f"{res['acc'][m]['held'][str(N)][-1]:.2f}" for m in ("scratch", "frozen", "full")) for N in Ns)
        print(f"  held-out accuracy scratch/frozen/full  {line}")

    print("\n# Accuracy on sentences with held-out adjectives (never labelled), mean +- s.e. over seeds")
    summ = {}
    for N in Ns:
        k = str(N)
        a = {m: np.array(res["acc"][m]["held"][k]) for m in ("scratch", "frozen", "full")}
        s = {m: np.array(res["acc"][m]["seen"][k]) for m in ("scratch", "frozen", "full")}
        se = lambda v: float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")
        row = {m: {"held": float(a[m].mean()), "held_se": se(a[m]), "seen": float(s[m].mean()), "seen_se": se(s[m])} for m in a}
        row["full_minus_scratch"] = {"mean": float((a["full"] - a["scratch"]).mean()), "se": se(a["full"] - a["scratch"])}
        row["full_minus_frozen"] = {"mean": float((a["full"] - a["frozen"]).mean()), "se": se(a["full"] - a["frozen"])}
        summ[k] = row
        print(f"  N={N:4d}  scratch {row['scratch']['held']:.3f}+-{row['scratch']['held_se']:.3f}  frozen {row['frozen']['held']:.3f}+-{row['frozen']['held_se']:.3f}"
              f"  full {row['full']['held']:.3f}+-{row['full']['held_se']:.3f}   full-scratch {row['full_minus_scratch']['mean']:+.3f}+-{row['full_minus_scratch']['se']:.3f}"
              f"  full-frozen {row['full_minus_frozen']['mean']:+.3f}+-{row['full_minus_frozen']['se']:.3f}")
    print("\n# Accuracy on sentences with seen adjectives (the ones in the labelled examples)")
    for N in Ns:
        r = summ[str(N)]
        print(f"  N={N:4d}  scratch {r['scratch']['seen']:.3f}  frozen {r['frozen']['seen']:.3f}  full {r['full']['seen']:.3f}")
    res["summary"] = summ
    f = res["forget"]
    res["forget_summary"] = {k: float(np.mean(v)) for k, v in f.items()}
    print(f"\n# Forgetting, N={Ns[-1]}: held-out MLM loss before fine-tuning {np.mean(f['before']):.3f}, after frozen {np.mean(f['frozen']):.3f}, "
          f"after full {np.mean(f['full']):.3f} (unigram baseline {unigram:.3f})")
    print(f"# Trainable parameters: {res['trainable']}")
    print(f"# Adjective embeddings: within-minus-across polarity cosine, random init {res['gap']['random']:+.3f}, pre-trained {res['gap']['pretrained']:+.3f};"
          f" first two principal components carry {100 * pcas['random'][1]:.0f}% / {100 * pcas['pretrained'][1]:.0f}% of the variance")
    res["pca"] = {k: {"xy": v[0], "var": v[1]} for k, v in pcas.items()}
    res["pca"]["words"] = POS + NEG
    res["pca"]["seen"] = [w in SEEN for w in POS + NEG]
    res["meta"]["seconds"] = round(time.time() - t0, 1)
    print(f"# done in {time.time() - t0:.0f}s")
    if not QUICK:
        (BOOK / "data" / "ch01-transfer.json").write_text(json.dumps(res), encoding="utf-8")


if __name__ == "__main__":
    main()
