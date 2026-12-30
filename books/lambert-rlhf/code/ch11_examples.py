#!/usr/bin/env python3
"""Chapter 11 (Preference data) implementation examples: the code shown on the companion page, runnable.

    python3 books/lambert-rlhf/code/ch11_examples.py                                          # numpy/Python examples + self-test
    uv run --no-project --with numpy --with torch python books/lambert-rlhf/code/ch11_examples.py   # also the PyTorch margin loss

The page's listings are the regions marked `# [region: name]`, copied in by tools/listings.py, so what the page
shows is what this file runs. Records use the column names Hugging Face TRL expects in 2026: "prompt",
"chosen", "rejected" for pairwise data and "prompt", "completion", "label" for unpaired (KTO) data, each a list of
chat messages. `datasets.Dataset.from_list(records)` turns a list of them into a training set.
"""
import json
import math
import random
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent


# [region: record]
def msg(role, content):
    return {"role": role, "content": content}

# One pairwise preference: the prompt, and two completions of it with a verdict.
pairwise = {
    "prompt":   [msg("user", "What is 17 * 24?")],
    "chosen":   [msg("assistant", "17 * 24 = 17 * 20 + 17 * 4 = 340 + 68 = 408.")],
    "rejected": [msg("assistant", "17 * 24 = 418.")],
}

# One unpaired label (a thumbs up or down on a single completion), the input KTO trains on.
unpaired = {
    "prompt":     [msg("user", "List three cities worth visiting.")],
    "completion": [msg("assistant", "Kyoto, Istanbul and Mexico City.")],
    "label":      True,                                  # thumbs up
}
# [end]


# [region: ratings_to_pairs]
def ratings_to_pair(prompt, completions, ratings, rng):
    """UltraFeedback's rule: the top-rated completion against a random strictly lower one.

    completions: K strings; ratings: K scores (1-5). Returns a record or None.
    """
    top = max(ratings)
    best = [i for i, r in enumerate(ratings) if r == top]   # ties at the top: pick one
    lower = [i for i, r in enumerate(ratings) if r < top]   # other top ones are not "lower"
    if not lower:                                           # all ratings equal: no pair
        return None
    c, r = rng.choice(best), rng.choice(lower)
    return {"prompt": [msg("user", prompt)],
            "chosen": [msg("assistant", completions[c])],
            "rejected": [msg("assistant", completions[r])],
            "score_chosen": ratings[c], "score_rejected": ratings[r]}  # kept as metadata
# [end]


# [region: likert_to_pair]
# Strength of preference -> margin: Llama 2's "large" margins (Touvron et al., 2023):
# significantly better 3, better 2, slightly better 1, negligibly better or unsure 0.
LLAMA2_MARGIN = {4: 3.0, 3: 2.0, 2: 1.0, 1: 0.0}

def likert_to_pair(prompt, a, b, score, points=8):
    """A Likert score between responses A and B -> (record, margin), or None for a tie.

    points=5: 1 A>>B, 2 A>B, 3 tie, 4 B>A, 5 B>>A          (the book's Table 6)
    points=8: 1 A>>>B ... 4 A>B | 5 B>A ... 8 B>>>A          (Table 7; no middle, no ties)
    """
    mid = (points + 1) / 2                        # 3 for 5 points, 4.5 for 8 points
    if score == mid:
        return None                               # a tie has no binary label: dropped
    a_wins = score < mid
    strength = math.ceil(abs(score - mid))        # 8 points: 1..4; 5 points: 1..2
    if points == 5:
        strength = {1: 3, 2: 4}[strength]         # A>B "better", A>>B "significantly"
    chosen, rejected = (a, b) if a_wins else (b, a)
    record = {"prompt": [msg("user", prompt)],
              "chosen": [msg("assistant", chosen)],
              "rejected": [msg("assistant", rejected)]}
    return record, LLAMA2_MARGIN[strength]
# [end]


# [region: unroll_multiturn]
def unroll_multiturn(turns):
    """One conversation with a preference at every turn -> one training record per turn.

    turns: list of {"user": str, "chosen": str, "rejected": str}. The conversation continues
    with the chosen answer, so turn t's prompt is every earlier user message and chosen
    answer, then user message t.
    Trainers mask the prompt from the loss: only the final assistant message is scored.
    """
    records, history = [], []
    for t in turns:
        history.append(msg("user", t["user"]))
        records.append({"prompt": list(history),           # (2t - 1) messages for turn t
                        "chosen": [msg("assistant", t["chosen"])],
                        "rejected": [msg("assistant", t["rejected"])]})
        history.append(msg("assistant", t["chosen"]))      # continue with the chosen answer
    return records
# [end]


# [region: constraint_pair]
def every_sentence_starts_with(text, letter):
    """The verifier: does each sentence begin with `letter`? Sentences end at . ! or ?"""
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    firsts = [re.search(r"[A-Za-z]", s) for s in sentences]
    return bool(sentences) and all(f and f.group(0).lower() == letter.lower()
                                   for f in firsts)

def constraint_pair(base_prompt, constraint, generate, check):
    """Structured preference data: ask twice, with and without the constraint, and keep the
    pair only if the verifier separates them. The record's prompt carries the constraint."""
    with_c = generate(f"{base_prompt} {constraint}")
    without = generate(base_prompt)
    if not (check(with_c) and not check(without)):
        return None                            # the verifier did not separate them: no pair
    return {"prompt": [msg("user", f"{base_prompt} {constraint}")],
            "chosen": [msg("assistant", with_c)], "rejected": [msg("assistant", without)]}
# [end]


# [region: length_audit]
def chosen_longer_rate(records):
    """Share of pairs whose chosen completion has more words than the rejected one.
    Ties count half."""
    def words(r):
        return len(r[-1]["content"].split())
    s = [np.sign(words(x["chosen"]) - words(x["rejected"])) for x in records]
    return float(np.mean([(v + 1) / 2 for v in s]))

def length_controlled_win_rate(wins, len_diff, iters=50):
    """The idea of length-controlled AlpacaEval (Dubois et al., 2024) in its simplest form.

    wins: (n,) 1 if the model beat the baseline, else 0
    len_diff: (n,) length of the model's answer minus the baseline's
    Fit P(win) = sigmoid(a + b * z) with z = len_diff / std.
    sigmoid(a) is the win rate at equal length.
    """
    z = len_diff / len_diff.std()
    X = np.stack([np.ones_like(z), z], 1)                  # (n, 2)
    w = np.zeros(2)
    for _ in range(iters):                     # Newton's method on the log-likelihood
        p = 1 / (1 + np.exp(-X @ w))
        H = (X * (p * (1 - p))[:, None]).T @ X
        w -= np.linalg.solve(H, X.T @ (p - wins))
    return float(1 / (1 + np.exp(-w[0]))), float(w[1])    # LC win rate, length coefficient
# [end]


# [region: arena_ratings]
def online_elo(votes, models, k=4.0, init=1000.0):
    """Online Elo: one small update per vote, in the order the votes arrived.
    votes: list of (a, b, s) with s = 1 if a won, 0 if b won, 0.5 for a tie."""
    r = {m: init for m in models}
    for a, b, s in votes:
        expect = 1 / (1 + 10 ** ((r[b] - r[a]) / 400))
        r[a] += k * (s - expect)
        r[b] -= k * (s - expect)
    return r

def bradley_terry(votes, models, iters=50, anchor=1000.0):
    """Bradley-Terry by maximum likelihood on all votes at once: order does not matter.
    A tie is half a win for each side. Returned on the Elo scale (400 / ln 10 per unit),
    with mean = anchor."""
    idx = {m: i for i, m in enumerate(models)}
    X = np.zeros((len(votes), len(models)))    # (votes, models): +1 for a, -1 for b
    for row, (a, b, _) in enumerate(votes):
        X[row, idx[a]], X[row, idx[b]] = 1.0, -1.0
    y = np.array([s for _, _, s in votes])                 # (votes,) in {0, 0.5, 1}
    th = np.zeros(len(models))
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ th))
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(len(models))   # tiny ridge
        th -= np.linalg.solve(H, X.T @ (p - y) + 1e-6 * th)
    elo = th * 400 / math.log(10)
    return {m: float(elo[i] - elo.mean() + anchor) for m, i in idx.items()}
# [end]


def torch_examples():
    import torch
    import torch.nn.functional as F

    # [region: margin_loss]
    # Bradley-Terry reward-model loss with a margin from the Likert strength (as in Llama 2).
    rewards_chosen = torch.tensor([1.0, 0.5, 2.0])     # (B,) r_theta(y_c | x), the reward head
    rewards_rejected = torch.tensor([0.2, 0.4, -1.0])  # (B,) r_theta(y_r | x)
    margin = torch.tensor([2 / 3, 0.0, 1.0])           # (B,) Llama 2's "small" margins here

    loss = -F.logsigmoid(rewards_chosen - rewards_rejected - margin).mean()
    # a pair rated "significantly better" must win by a wider gap before its loss stops pushing
    # [end]
    by_hand = sum(math.log1p(math.exp(-(c - r - m))) for c, r, m in [(1.0, 0.2, 2 / 3), (0.5, 0.4, 0.0), (2.0, -1.0, 1.0)]) / 3
    assert abs(float(loss) - by_hand) < 1e-6
    no_margin = float(-F.logsigmoid(rewards_chosen - rewards_rejected).mean())
    print(f"torch {torch.__version__}: margin loss {float(loss):.4f} (by hand {by_hand:.4f}); without margins {no_margin:.4f}")
    return float(loss), no_margin


GOLDFISH_WITH = ("Golden swimmer, circling slow, Gleaming scales in water’s glow. Gentle fins dance softly by, Gazing out "
                 "with quiet eye. Glass-bound world, a simple sphere, Gliding calmly, free of fear. Graceful turns in endless "
                 "roam, Goldfish finds a crystal home.")
GOLDFISH_WITHOUT = ("In circles bright, the goldfish glides, A spark of sun that gently rides Through waters clear, in endless "
                    "spins— A golden whisper, scales like fins. Its world confined, yet vast within, Each bubble breathed, "
                    "a tale begins. In silent waves, content to roam, The goldfish dreams its bowl as home.")


def main():
    out = {}
    print(f"# Chapter 11 examples, self-test, numpy {np.__version__}")
    rng = random.Random(0)

    # ratings -> pairs
    rec = ratings_to_pair("q", ["a", "b", "c", "d"], [4, 2, 4, 1], rng)
    assert rec["chosen"][0]["content"] in ("a", "c") and rec["rejected"][0]["content"] in ("b", "d")
    assert ratings_to_pair("q", ["a", "b", "c", "d"], [3, 3, 3, 3], rng) is None
    print(f"ratings [4, 2, 4, 1]: chosen {rec['chosen'][0]['content']!r} ({rec['score_chosen']}), rejected {rec['rejected'][0]['content']!r} ({rec['score_rejected']}); "
          f"[3, 3, 3, 3]: no pair")

    # Likert -> pair + margin, every score of both scales
    for pts in (5, 8):
        row = []
        for s in range(1, pts + 1):
            o = likert_to_pair("q", "A", "B", s, pts)
            row.append("tie dropped" if o is None else f"{o[0]['chosen'][0]['content']} wins, m={o[1]:g}")
        print(f"{pts}-point Likert: " + " | ".join(f"{s}: {t}" for s, t in zip(range(1, pts + 1), row)))
        out[f"likert{pts}"] = row
    assert likert_to_pair("q", "A", "B", 3, 5) is None and likert_to_pair("q", "A", "B", 1, 8)[1] == 3.0
    assert likert_to_pair("q", "A", "B", 5, 8)[0]["chosen"][0]["content"] == "B" and likert_to_pair("q", "A", "B", 5, 8)[1] == 0.0

    # multi-turn unrolling
    conv = [{"user": f"u{t}", "chosen": f"c{t}", "rejected": f"r{t}"} for t in range(1, 4)]
    recs = unroll_multiturn(conv)
    lens = [len(r["prompt"]) for r in recs]
    assert lens == [1, 3, 5] and recs[2]["prompt"][1]["content"] == "c1"
    print(f"3-turn conversation -> {len(recs)} records, prompt lengths {lens} messages; turn 3's prompt: "
          + " / ".join(m["content"] for m in recs[2]["prompt"]))
    out["unroll_lens"] = lens

    # structured preference data, with the book's two poems (p. 146)
    ok_with = every_sentence_starts_with(GOLDFISH_WITH, "g")
    ok_without = every_sentence_starts_with(GOLDFISH_WITHOUT, "g")
    assert ok_with and not ok_without
    poems = {"Write me a short poem about a goldfish. Start each sentence with the letter g.": GOLDFISH_WITH,
             "Write me a short poem about a goldfish.": GOLDFISH_WITHOUT}
    pair = constraint_pair("Write me a short poem about a goldfish.", "Start each sentence with the letter g.",
                           poems.__getitem__, lambda t: every_sentence_starts_with(t, "g"))
    assert pair is not None and pair["chosen"][0]["content"] == GOLDFISH_WITH
    n_sent = len([s for s in re.split(r"[.!?]+", GOLDFISH_WITH) if s.strip()])
    print(f"verifier on the book's poems: with constraint {ok_with} ({n_sent} sentences), without {ok_without}; pair kept, prompt = {pair['prompt'][0]['content']!r}")
    out["poems"] = [ok_with, ok_without, n_sent]

    # length audit on a simulated judge that likes length
    g = np.random.default_rng(1)
    n = 20000
    len_diff = g.normal(0.7, 1.0, n)                         # model answers longer by 0.7 sd on average
    p_true = 0.5                                             # equal quality: a fair judge would say 50%
    wins = (g.random(n) < 1 / (1 + np.exp(-(0.0 + 0.8 * len_diff / len_diff.std())))).astype(float)
    lc, coef = length_controlled_win_rate(wins, len_diff)
    raw = float(wins.mean())
    assert raw > 0.6 and abs(lc - p_true) < 0.02
    print(f"judge with a length bias: raw win rate {raw:.3f}, length-controlled {lc:.3f} (true {p_true}), length coefficient {coef:.3f} (simulated 0.8)")
    out["lc"] = [round(raw, 4), round(lc, 4), round(coef, 4)]
    fake = [{"chosen": [msg("assistant", "a b c d")], "rejected": [msg("assistant", "a b")]},
            {"chosen": [msg("assistant", "a")], "rejected": [msg("assistant", "a b c")]},
            {"chosen": [msg("assistant", "a b")], "rejected": [msg("assistant", "c d")]}]
    assert chosen_longer_rate(fake) == 0.5                   # 1 + 0 + 0.5 over 3

    # arena: the same votes as checks/ch11_preference_data.py part D, against its saved result
    TRUE_ELO = [1300, 1260, 1230, 1220, 1160, 1100]
    vg = np.random.default_rng(400)
    m, N = 6, 6000
    a = vg.integers(m, size=N)
    b = (a + 1 + vg.integers(m - 1, size=N)) % m
    pw = 1 / (1 + np.exp(-(np.array(TRUE_ELO)[a] - np.array(TRUE_ELO)[b]) * math.log(10) / 400))
    u = vg.random(N)
    s = np.where(vg.random(N) < 0.15, 0.5, (u < pw).astype(float))
    models = [f"M{i + 1}" for i in range(m)]
    votes = [(models[i], models[j], float(v)) for i, j, v in zip(a, b, s)]
    bt = bradley_terry(votes, models)
    el = online_elo(votes, models)
    saved = json.loads((HERE / "data" / "ch11-results.json").read_text())["arena"]
    assert all(abs(bt[mm] - v) < 0.1 for mm, v in zip(models, saved["bt"])), (bt, saved["bt"])
    assert all(abs(el[mm] - v) < 0.1 for mm, v in zip(models, saved["elo4"]))
    shuffled = votes[:]
    random.Random(1).shuffle(shuffled)
    el2, bt2 = online_elo(shuffled, models), bradley_terry(shuffled, models)
    print("Bradley-Terry: " + ", ".join(f"{k} {v:.1f}" for k, v in bt.items()) + "  (matches data/ch11-results.json)")
    print("online Elo K=4: " + ", ".join(f"{k} {v:.1f}" for k, v in el.items()))
    print("same votes shuffled: Elo " + ", ".join(f"{k} {v:.1f}" for k, v in el2.items())
          + f"; Bradley-Terry changes by at most {max(abs(bt[k] - bt2[k]) for k in models):.1e}")
    out["arena"] = {"bt": {k: round(v, 1) for k, v in bt.items()}, "elo": {k: round(v, 1) for k, v in el.items()},
                    "elo_shuffled": {k: round(v, 1) for k, v in el2.items()}}

    try:
        out["margin_loss"] = torch_examples()
    except ImportError:
        print("torch not installed: skipped the PyTorch margin loss (run with uv, see the top of this file)")
    print("all checks passed")


if __name__ == "__main__":
    main()
