#!/usr/bin/env python3
"""Chapter 5 (Reward modeling), Lambert RLHF book: every number on the companion page that is not from the box.

    python3 books/lambert-rlhf/checks/ch05_bt.py

Writes data/ch05-results.json and assets/ch05-data.js (window.CH05), merging the box runs of the Suggested
Experiments (data/ch05-box-*.json, from checks/ch05_box_rm.py) when they are present. Prints a log; keep it in
data/ch05-bt-2026-11-29.txt. numpy only, seeded, about ten seconds.

1. Eq. (13) = (15) = (17) = (18) numerically, and the shift invariance of p. 41.
2. p. 41: maximising E[P] is not maximising E[log P]. k wins out of n for one pair, both objectives against the
   score gap; the log-likelihood peaks at ln(k / (n - k)), the mean probability runs off to infinity.
3. A Bradley-Terry reward model you can check: a linear score on random features, labels drawn from the BT model
   itself with a known true score, so the best possible accuracy E[max(p, 1 - p)] is known before training.
   Train for several epochs on a small set, as Experiment 1 does, and record what the margin and the held-out
   accuracy do. This is an analogue of Experiment 1, not the experiment.
4. Experiment 3's statistics: how big a held-out eval must be to tell two reward models apart, paired and not.
5. Plackett-Luce (eq. 24): sums to one over all K! rankings; K = 2 is Bradley-Terry.
"""
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def logsigmoid(z):
    return -np.logaddexp(0.0, -z)


def main():
    t00 = time.time()
    R = {}
    log("# Chapter 5 checks (numpy %s), 2026-11-29" % np.__version__)

    # ---- 1. the four forms of the Bradley-Terry probability and loss ---------------------------------------
    d = np.linspace(-30, 30, 6001)
    ri, rj = d / 2 + 0.7, -d / 2 + 0.7
    p12 = np.exp(ri) / (np.exp(ri) + np.exp(rj))          # eq. 12 with p = e^r, i.e. eq. 13 left
    p13 = sigmoid(ri - rj)                                 # eq. 13 right, eq. 15 last line
    l17 = -logsigmoid(d)
    l18 = np.log1p(np.exp(-d))
    shift = sigmoid((ri + 3.0) - (rj + 3.0))
    R["forms"] = {"max_p_diff": float(np.abs(p12 - p13).max()), "max_loss_diff": float(np.abs(l17 - l18).max()),
                  "max_shift_diff": float(np.abs(shift - p13).max())}
    log("\n## 1. eq. 13 / 15 / 17 / 18 over delta in [-30, 30]")
    log(f"|e^ri/(e^ri+e^rj) - sigma(ri-rj)| max {R['forms']['max_p_diff']:.1e}; |eq17 - eq18| max {R['forms']['max_loss_diff']:.1e}; "
        f"adding 3 to both scores changes P by at most {R['forms']['max_shift_diff']:.1e}")
    assert max(R["forms"].values()) < 1e-12

    # ---- 2. E[P] against E[log P] --------------------------------------------------------------------------
    n = 10
    grid = np.linspace(-4, 6, 1001)
    rows = {}
    for k in range(1, n):
        ll = (k * logsigmoid(grid) + (n - k) * logsigmoid(-grid)) / n
        mp = (k * sigmoid(grid) + (n - k) * sigmoid(-grid)) / n
        rows[k] = {"argmax_ll": float(grid[ll.argmax()]), "closed_form": math.log(k / (n - k)),
                   "argmax_meanp": float(grid[mp.argmax()])}
    R["meanp_vs_ll"] = {"n": n, "rows": rows}
    log("\n## 2. One pair seen n = 10 times, k wins: where each objective peaks (grid -4..6)")
    for k, r in rows.items():
        log(f"k = {k}: log-likelihood peaks at {r['argmax_ll']:+.2f} (ln(k/(n-k)) = {r['closed_form']:+.3f}); "
            f"mean probability peaks at {r['argmax_meanp']:+.2f}")
        assert abs(r["argmax_ll"] - r["closed_form"]) < 0.011
        assert k == 5 or abs(r["argmax_meanp"]) > 3.9        # the edge of the grid: it runs away

    # ---- 3. a reward model with a known answer -------------------------------------------------------------
    log("\n## 3. Linear Bradley-Terry reward model, labels from a known true score")
    D, N_TRAIN, N_VAL, SCALE = 256, 1000, 4000, 0.06
    rng = np.random.default_rng(20261129)
    w_star = rng.normal(0, 1, D) * SCALE                                 # true reward r*(y) = w* . phi(y)

    def make(nn_, g):
        phi_c, phi_r = g.normal(0, 1, (nn_, D)), g.normal(0, 1, (nn_, D))
        dstar = (phi_c - phi_r) @ w_star
        flip = g.random(nn_) >= sigmoid(dstar)                           # BT label noise: y1 loses with prob 1 - p
        X = phi_c - phi_r
        X[flip] *= -1                                                    # X = phi(chosen) - phi(rejected)
        return X, np.where(flip, -dstar, dstar)

    Xtr, dtr = make(N_TRAIN, np.random.default_rng(1))
    Xva, dva = make(N_VAL, np.random.default_rng(2))
    ceiling = float(np.mean(np.maximum(sigmoid(dva), 1 - sigmoid(dva))))
    true_val_acc = float(np.mean(dva > 0))                              # the true score itself, on these labels
    true_val_loss = float(np.mean(-logsigmoid(dva)))
    log(f"D = {D} features, {N_TRAIN} training pairs, {N_VAL} validation pairs; true-score gap sd {np.std(dva):.2f}")
    log(f"best possible accuracy E[max(p, 1-p)] = {ceiling:.4f}; the true score scores {true_val_acc:.4f} on these labels, "
        f"loss {true_val_loss:.4f}")

    def train(epochs, lr=0.05, batch=16, seed=0):
        g = np.random.default_rng(seed)
        w, m, v, t = np.zeros(D), np.zeros(D), np.zeros(D), 0
        curve = []
        steps_per_epoch = N_TRAIN // batch

        def evaluate(step):
            mtr, mva = Xtr @ w, Xva @ w
            curve.append({"step": step, "epoch": step / steps_per_epoch,
                          "train_acc": float(np.mean(mtr > 0)), "train_margin": float(mtr.mean()),
                          "train_loss": float(np.mean(-logsigmoid(mtr))),
                          "val_acc": float(np.mean(mva > 0)), "val_margin": float(mva.mean()),
                          "val_loss": float(np.mean(-logsigmoid(mva)))})

        evaluate(0)
        for ep in range(epochs):
            order = g.permutation(N_TRAIN)
            for b in range(steps_per_epoch):
                idx = order[b * batch:(b + 1) * batch]
                z = Xtr[idx] @ w
                grad = -((1 - sigmoid(z))[:, None] * Xtr[idx]).mean(0)   # d/dw of -log sigma(w . X)
                t += 1                                                   # Adam, the optimiser RM trainers use
                m = 0.9 * m + 0.1 * grad
                v = 0.999 * v + 0.001 * grad ** 2
                w -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
                if t % 4 == 0:
                    evaluate(t)
        return curve

    runs = {}
    for lr in (0.002, 0.01, 0.05):
        runs[f"{lr:g}"] = train(epochs=4, lr=lr)
    R["synthetic"] = {"D": D, "n_train": N_TRAIN, "n_val": N_VAL, "batch": 16, "ceiling": ceiling,
                      "true_val_acc": true_val_acc, "true_val_loss": true_val_loss, "runs": runs}
    for lr, c in runs.items():
        e1 = min(c, key=lambda r: abs(r["epoch"] - 1))
        best = min(c, key=lambda r: r["val_loss"])
        last = c[-1]
        log(f"lr {lr}: end of epoch 1 val acc {e1['val_acc']:.4f} loss {e1['val_loss']:.4f} train margin {e1['train_margin']:.3f}; "
            f"lowest val loss {best['val_loss']:.4f} at epoch {best['epoch']:.2f}; after 4 epochs val acc {last['val_acc']:.4f} "
            f"loss {last['val_loss']:.4f}, train acc {last['train_acc']:.4f}, train margin {last['train_margin']:.3f}, val margin {last['val_margin']:.3f}")
        R["synthetic"].setdefault("summary", {})[lr] = {"e1": e1, "best": best, "last": last}

    # ---- 4. how many held-out pairs: Experiment 3 ------------------------------------------------------------
    log("\n## 4. Held-out eval size: standard error and the chance of ranking two models correctly")
    se_tab = {nn_: {f"{p:.2f}": math.sqrt(p * (1 - p) / nn_) for p in (0.6, 0.7, 0.8)} for nn_ in (50, 100, 200, 500, 1000)}
    for nn_, r in se_tab.items():
        log(f"n = {nn_:4d}: s.e. of accuracy " + ", ".join(f"at {p} = {v:.3f}" for p, v in r.items()))
    # Two reward models, true accuracies 0.70 and 0.75, that agree on most pairs (they share a backbone): simulate.
    g = np.random.default_rng(7)
    sims = 20000
    pa, pb, agree = 0.70, 0.75, 0.85                 # P(both right or both wrong) = agree
    # joint distribution of (a right, b right): solve p11 + p10 = pa, p11 + p01 = pb, p11 + p00 = agree... with p10 + p01 = 1 - agree
    p01 = ((1 - agree) + (pb - pa)) / 2              # b right, a wrong
    p10 = ((1 - agree) - (pb - pa)) / 2              # a right, b wrong
    p11 = pa - p10
    p00 = 1 - p11 - p10 - p01
    rank = {}
    for nn_ in (50, 100, 200, 500, 1000):
        cells = g.multinomial(nn_, [p11, p10, p01, p00], size=sims)
        acc_a = (cells[:, 0] + cells[:, 1]) / nn_
        acc_b = (cells[:, 0] + cells[:, 2]) / nn_
        diff = acc_b - acc_a
        se_paired = np.sqrt(np.maximum(((cells[:, 2] + cells[:, 1]) / nn_ - diff ** 2), 1e-12) / nn_)
        se_unpaired = np.sqrt(acc_a * (1 - acc_a) / nn_ + acc_b * (1 - acc_b) / nn_)
        rank[nn_] = {"b_ahead": float(np.mean(diff > 0)), "sig_paired": float(np.mean(diff > 2 * se_paired)),
                     "sig_unpaired": float(np.mean(diff > 2 * se_unpaired))}
        log(f"n = {nn_:4d}: B (0.75) scores above A (0.70) in {100 * rank[nn_]['b_ahead']:.1f}% of evals; "
            f"the gap exceeds 2 s.e. in {100 * rank[nn_]['sig_paired']:.1f}% (paired) and {100 * rank[nn_]['sig_unpaired']:.1f}% (unpaired)")
    R["eval_size"] = {"se": se_tab, "pa": pa, "pb": pb, "agree": agree, "joint": [p11, p10, p01, p00], "rank": rank, "sims": sims}

    # ---- 5. Plackett-Luce ------------------------------------------------------------------------------------
    s = np.array([2.0, 1.0, 0.5, -1.0])

    def pl(order):
        r = s[list(order)]
        return float(np.prod([math.exp(r[k]) / np.exp(r[k:]).sum() for k in range(len(r))]))

    probs = {"".join(map(str, p)): pl(p) for p in itertools.permutations(range(4))}
    stages = [float(math.exp(s[k]) / np.exp(s[k:]).sum()) for k in range(4)]
    R["plackett_luce"] = {"scores": s.tolist(), "p_identity": probs["0123"], "stages": stages, "sum": sum(probs.values()),
                          "k2": pl([0, 1]) if False else float(sigmoid(s[0] - s[1]))}
    log("\n## 5. Plackett-Luce, scores [2, 1, 0.5, -1]")
    log(f"P(0 > 1 > 2 > 3) = {' x '.join(f'{x:.4f}' for x in stages)} = {probs['0123']:.4f}; sum over 24 rankings = {sum(probs.values()):.12f}")
    log(f"most likely ranking {max(probs, key=probs.get)}; least likely {min(probs, key=probs.get)} at {min(probs.values()):.2e}")
    assert abs(sum(probs.values()) - 1) < 1e-12

    # ---- merge the box runs and write ------------------------------------------------------------------------
    for part in ("bt", "bt-full", "orm", "orm-big", "prm", "cli"):
        f = HERE / "data" / f"ch05-box-{part}.json"
        if f.exists():
            R["box_" + part.replace("-", "_")] = json.loads(f.read_text())
            log(f"\nmerged {f.name}")
    out = HERE / "data" / "ch05-results.json"
    text = json.dumps(R, separators=(",", ":"))
    out.write_text(text, encoding="utf-8")
    (HERE / "assets" / "ch05-data.js").write_text(
        "/* Generated by checks/ch05_bt.py from data/ch05-results.json. Do not edit. */\nwindow.CH05 = " + text + ";\n",
        encoding="utf-8")
    log(f"\nwrote {out.relative_to(HERE.parent.parent)} ({out.stat().st_size} bytes) in {time.time() - t00:.1f}s")


if __name__ == "__main__":
    main()
