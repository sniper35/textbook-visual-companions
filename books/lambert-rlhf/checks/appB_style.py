#!/usr/bin/env python3
"""Appendix B: how much "chattiness" preference tuning adds, measured on the book's own completions library.

    python3 books/lambert-rlhf/checks/appB_style.py

Input: https://rlhfbook.com/data/library.json (the data behind rlhfbook.com/library), fetched once into
.scratch/lambert-rlhf-appB/library.json; its sha256 is printed. It holds 16 prompts x 9 model pairs
(an instruction-tuned checkpoint and its preference-tuned successor, all from Ai2) x 3 sampled completions each.

1. Checks that the two completions printed on pp. 242-244 are sample 0 of prompt 15 for Llama 3.1 Tulu 3 70B
   SFT and DPO (whitespace-normalised text compared with pdftotext of the PDF).
2. Counts style features (code/appB_examples.py: style_features) on every completion.
3. For each model pair: per prompt, the mean over the 3 samples on each side; then the mean over the 16 prompts
   of (preference-tuned - instruction-tuned), with the standard error across prompts (paired by prompt).
Writes data/appB-style.json; print the log into data/appB-style-2026-11-29.txt.
"""
import difflib
import hashlib
import json
import math
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parent.parent
SCR = ROOT / ".scratch" / "lambert-rlhf-appB"
PDF = Path.home() / "Downloads/rlhfbook_11_11.pdf"
sys.path.insert(0, str(HERE / "code"))
from appB_examples import style_features  # noqa: E402

FEATS = ["words", "paragraphs", "list_items", "bold", "headers", "emojis"]


def mean(v):
    return sum(v) / len(v)


def se(v):
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v))


def main():
    SCR.mkdir(parents=True, exist_ok=True)
    lib = SCR / "library.json"
    if not lib.exists():
        lib.write_bytes(urllib.request.urlopen("https://rlhfbook.com/data/library.json", timeout=60).read())
    raw = lib.read_bytes()
    print(f"# rlhfbook.com/data/library.json, fetched 2026-11-29, sha256 {hashlib.sha256(raw).hexdigest()[:16]}")
    d = json.loads(raw)
    prompts = {str(p["prompt_id"]): p["display_text"] for p in d["prompts"]}
    pairs = d["model_pairs"]
    print(f"{len(prompts)} prompts x {len(pairs)} model pairs x 3 samples per side")

    # 1. the book's quoted pair
    book = subprocess.run(["pdftotext", "-f", "242", "-l", "244", "-layout", str(PDF), "-"], capture_output=True, text=True).stdout
    norm = lambda s: re.sub(r"\s+", " ", s).strip()
    B = norm(re.sub(r"rlhfbook\.com\s+\d+", " ", book))
    c70 = d["completions"]["15"]["allenai/Llama-3.1-Tulu-3-70B"]
    found, diffs = {}, {}
    for side in ("sft", "rlhf"):
        for c in c70[side]:
            t = norm(c["text"])
            i = B.find(t[:200])                                  # where this sample's opening appears in the book
            if i < 0:
                continue
            sm = difflib.SequenceMatcher(None, t, B[i:i + len(t)], autojunk=False)
            found[side] = c
            diffs[side] = [(t[a1:a2], B[i + b1:i + b2]) for tag, a1, a2, b1, b2 in sm.get_opcodes() if tag != "equal"]
    assert set(found) == {"sft", "rlhf"}, "book quote not found in library"
    print(f"\nbook pp. 242-244 quote = library prompt 15, sample {found['sft']['completion_id']} (SFT) and "
          f"{found['rlhf']['completion_id']} (DPO), after whitespace normalisation")
    for s in ("sft", "rlhf"):
        print(f"  {s}: library -> book differences: {diffs[s][:4] if diffs[s] else 'none'}")
    book_pair = {s: style_features(found[s]["text"]) for s in ("sft", "rlhf")}
    for s in ("sft", "rlhf"):
        print(f"  {s:4s} {book_pair[s]}")
    others = {s: [style_features(c["text"])["words"] for c in c70[s]] for s in ("sft", "rlhf")}
    print(f"  all three samples, words: SFT {others['sft']}, DPO {others['rlhf']}")

    # 2-3. every pair
    print(f"\n{'model pair':24s} " + " ".join(f"{f:>16s}" for f in FEATS) + "   longer on")
    out_pairs = []
    pooled = {f: [] for f in FEATS}
    for P in pairs:
        pid = P["pair_id"]
        per = {f: {"sft": [], "rlhf": []} for f in FEATS}
        for k in prompts:
            for side in ("sft", "rlhf"):
                fs = [style_features(c["text"]) for c in d["completions"][k][pid][side]]
                for f in FEATS:
                    per[f][side].append(mean([x[f] for x in fs]))
        row = {"pair": pid, "name": P["display_name"], "sft_model": P["sft_model"], "rlhf_model": P["rlhf_model"]}
        cells = []
        for f in FEATS:
            diff = [b - a for a, b in zip(per[f]["sft"], per[f]["rlhf"])]
            row[f] = {"sft": mean(per[f]["sft"]), "rlhf": mean(per[f]["rlhf"]), "diff": mean(diff), "se": se(diff)}
            pooled[f] += diff
            cells.append(f"{row[f]['sft']:6.1f}->{row[f]['rlhf']:6.1f}")
        longer = sum(b > a for a, b in zip(per["words"]["sft"], per["words"]["rlhf"]))
        row["longer_on"] = longer
        row["max_words"] = max(style_features(c["text"])["words"] for k in prompts for s in ("sft", "rlhf") for c in d["completions"][k][pid][s])
        row["per_prompt_words"] = {"sft": per["words"]["sft"], "rlhf": per["words"]["rlhf"]}
        print(f"{P['display_name']:24s} " + " ".join(f"{c:>16s}" for c in cells) + f"   {longer}/16  (diff words {row['words']['diff']:+.0f} ± {row['words']['se']:.0f}; longest answer {row['max_words']} words)")
        out_pairs.append(row)
    print("\npooled over 9 pairs x 16 prompts (paired differences, preference-tuned minus instruction-tuned):")
    pool = {}
    for f in FEATS:
        v = pooled[f]
        pool[f] = {"diff": mean(v), "se": se(v)}
        print(f"  {f:10s} {mean(v):+7.2f} ± {se(v):.2f}")
    ratio = [r["words"]["rlhf"] / r["words"]["sft"] for r in out_pairs]
    print(f"length ratio (mean words, preference-tuned / instruction-tuned) per pair: "
          + ", ".join(f"{r['name']} {x:.2f}" for r, x in zip(out_pairs, ratio)))
    n_up = sum(r["words"]["diff"] - 2 * r["words"]["se"] > 0 for r in out_pairs)
    n_down = sum(r["words"]["diff"] + 2 * r["words"]["se"] < 0 for r in out_pairs)
    print(f"pairs whose length difference is more than 2 s.e. above 0: {n_up}; below 0: {n_down}; within noise: {len(out_pairs) - n_up - n_down}")
    json.dump({"book_pair": book_pair, "book_samples_words": others, "pairs": out_pairs, "pooled": pool,
               "n_up": n_up, "n_down": n_down, "prompts": prompts}, open(HERE / "data/appB-style.json", "w"), indent=1)


if __name__ == "__main__":
    main()
