#!/usr/bin/env python3
"""Chapter 4, Section 4.3 (pp. 36-37): count what the masking, batching and packing choices mean in tokens.

Runs where `transformers` and `datasets` are installed and the Hub is reachable (I ran it on the box in the
companion repository's environment):

    cd rlhf-book/code && .venv/bin/python /path/to/ch04_tokens.py --out ch04-tokens.json

Data: the 9,500 training rows of HuggingFaceH4/no_robots, rendered with the chat template the repository's
SFT script uses (lifted from allenai/OLMo-2-0425-1B-SFT) and tokenized with the OLMo-2 tokenizer.

For every row it records the total tokens and, for each assistant turn, which tokens belong to it, by
rendering prefixes of the conversation (the same trick as the repository's `_encode_batch`). From that:
  * the share of tokens in the loss under prompt masking, final-turn-only masking and user-only masking,
  * how many training examples unrolling makes,
  * what a batch of 256 conversations (OLMo 2's SFT batch) holds once padded, against a pretraining batch of
    1024 rows x 4096 tokens, and how many 4096-token rows the same 256 conversations fill when packed.
Sampling of batches is seeded (numpy default_rng(0)).
"""
import argparse
import json
import time

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B")
    tok.chat_template = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B-SFT").chat_template
    ds = load_dataset("HuggingFaceH4/no_robots", split="train")

    def ids(msgs, gen=False):
        return tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=gen, return_dict=False)

    rows, prefix_fail = [], 0
    fails = {"seam_final": 0, "seam_earlier": 0, "later_turn": 0, "examples": []}
    t0 = time.time()
    for r in ds:
        m = r["messages"]
        full = ids(m)
        spans = []                                   # (start, end) of each assistant turn in `full`
        for j, msg in enumerate(m):
            if msg["role"] != "assistant":
                continue
            p, f = ids(m[:j], gen=True), ids(m[:j + 1])
            if full[:len(f)] != f or f[:len(p)] != p:
                prefix_fail += 1
                last = j == len(m) - 1
                if f[:len(p)] != p:
                    fails["seam_final" if last else "seam_earlier"] += 1
                else:
                    fails["later_turn"] += 1
                if len(fails["examples"]) < 3:
                    k = next(i for i in range(min(len(full), len(f))) if i >= len(f) or full[i] != f[i]) if full[:len(f)] != f else \
                        next(i for i in range(len(p)) if f[i] != p[i])
                    a_, b_ = (full, f) if full[:len(f)] != f else (f, p)
                    fails["examples"].append({"turn": j, "last": last, "at": k,
                                              "longer": tok.convert_ids_to_tokens(a_[max(0, k - 3):k + 3]),
                                              "prefix": tok.convert_ids_to_tokens(b_[max(0, k - 3):k + 3])})
            spans.append((len(p), len(f)))
        n_user = sum(x["role"] == "user" for x in m)
        rows.append({"total": len(full), "spans": spans, "system": m[0]["role"] == "system", "user_turns": n_user,
                     "final_ok": m[-1]["role"] == "assistant"})
    print(f"rendered {len(rows)} rows in {time.time() - t0:.0f}s; prefix-property failures: {prefix_fail}")

    total = np.array([r["total"] for r in rows])
    final = np.array([(r["spans"][-1][1] - r["spans"][-1][0]) if r["spans"] and r["final_ok"] else 0 for r in rows])
    allasst = np.array([sum(e - s for s, e in r["spans"]) for r in rows])
    n_asst = np.array([len(r["spans"]) for r in rows])
    multi = n_asst > 1
    out = {
        "rows": len(rows),
        "prefix_failures": prefix_fail,
        "prefix_failure_kinds": fails,
        "template": tok.chat_template,
        "with_system": int(sum(r["system"] for r in rows)),
        "assistant_turns_hist": {int(k): int((n_asst == k).sum()) for k in sorted(set(n_asst.tolist()))},
        "multi_turn_rows": int(multi.sum()),
        "tokens_total": int(total.sum()),
        "tokens_final_turn": int(final.sum()),
        "tokens_all_assistant": int(allasst.sum()),
        "share_final_turn": float(final.sum() / total.sum()),
        "share_all_assistant": float(allasst.sum() / total.sum()),
        "multi_rows": {"tokens_total": int(total[multi].sum()), "final": int(final[multi].sum()), "all_assistant": int(allasst[multi].sum())},
        "unrolled_examples": int(n_asst.sum()),
        "len_median": float(np.median(total)), "len_mean": float(total.mean()), "len_p95": float(np.percentile(total, 95)), "len_max": int(total.max()),
        "completion_mean": float(final.mean()),
    }

    # Batches of 256 conversations, padded to the longest in the batch, against packing into 4096-token rows.
    rng = np.random.default_rng(0)
    B, L = 256, 4096
    pad_share, loss_tok, packed_rows, pad_micro = [], [], [], []
    for _ in range(200):
        idx = rng.choice(len(rows), B, replace=False)
        lens = np.minimum(total[idx], L)
        pad_share.append(1 - lens.sum() / (B * lens.max()))
        loss_tok.append(final[idx].sum())
        # first-fit-decreasing packing into rows of L tokens
        bins = []
        for n in sorted(lens.tolist(), reverse=True):
            for k, used in enumerate(bins):
                if used + n <= L:
                    bins[k] += n
                    break
            else:
                bins.append(n)
        packed_rows.append(len(bins))
        # padding inside micro-batches of 4, as the repository's collate does
        mb = lens.reshape(-1, 4)
        pad_micro.append(1 - mb.sum() / (4 * mb.max(axis=1)).sum())
    out["batch256"] = {
        "tokens_in_loss_mean": float(np.mean(loss_tok)), "tokens_in_loss_sd": float(np.std(loss_tok)),
        "tokens_mean": float(total.mean() * B),
        "padding_share_whole_batch": float(np.mean(pad_share)),
        "padding_share_microbatch4": float(np.mean(pad_micro)),
        "packed_rows_4096_mean": float(np.mean(packed_rows)), "packed_rows_4096_min": int(np.min(packed_rows)), "packed_rows_4096_max": int(np.max(packed_rows)),
        "pretrain_batch_tokens_olmo2_7b": 1024 * 4096,
    }
    pick = np.random.default_rng(1).choice(len(rows), 16, replace=False)    # 16 conversations for the page's picture
    out["sample16"] = [[int(total[i]), int(final[i])] for i in pick]
    out["length_histogram"] =np.histogram(total, bins=[0, 128, 256, 384, 512, 768, 1024, 1536, 2048, 4096, 10**6])[0].tolist()
    for k, v in out.items():
        print(k, v)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
