#!/usr/bin/env python3
"""Appendix B: check two sources the appendix relies on, against the documents themselves.

    python3 books/lambert-rlhf/checks/appB_sources.py

1. p. 246 quotes "the original Alibaba Qwen models in 2023" and cites [415], the Qwen Technical Report
   (arXiv 2309.16609). The quoted sentences are searched for in the first revisions of the Qwen1.5 chat model card on
   Hugging Face (Qwen/Qwen1.5-7B-Chat, January-February 2024) and in its current revision.
2. p. 242 says the Tulu 3 DPO model was trained with "length-controlled DPO". The Tulu 3 DPO model cards are searched
   for how they name the loss.
Prints what it finds; the log is data/appB-sources-2026-11-29.txt.
"""
import re
import urllib.request

QUOTE = "However, DPO leads to improvements in human preference evaluation but degradation in benchmark evaluation"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (companion check)"})
    return urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore")


def main():
    print("# 1. the Qwen quote on p. 246")
    for rev in ["e515f0f824", "d60e0b0d8b", "dea5bf5f18", "main"]:
        t = get(f"https://huggingface.co/Qwen/Qwen1.5-7B-Chat/raw/{rev}/README.md")
        print(f"  Qwen/Qwen1.5-7B-Chat README.md @ {rev:10s}: quote {'PRESENT' if QUOTE in t else 'absent'}; "
              f"'post-trained ... direct preference optimization' {'present' if 'direct preference optimization' in t else 'absent'}")
    t = get("https://arxiv.org/abs/2309.16609")
    print(f"  arXiv 2309.16609 abstract mentions RLHF: {'RLHF' in t}; mentions DPO / direct preference: "
          f"{bool(re.search(r'DPO|direct preference', t, re.I))}")
    print("\n# 2. how Tulu 3 names its DPO stage")
    for m in ["allenai/Llama-3.1-Tulu-3-70B-DPO", "allenai/Llama-3.1-Tulu-3-8B-DPO"]:
        t = get(f"https://huggingface.co/{m}/raw/main/README.md")
        hits = sorted(set(h.lower() for h in re.findall(r"length[- ](?:normali[sz]ed|controlled|control)[^\n.]{0,40}", t, re.I)))
        print(f"  {m}: {hits if hits else 'no length-normalized / length-controlled wording'}")
        for line in t.splitlines():
            if re.search(r"dpo_norm|loss_type|length", line, re.I):
                print("     |", line.strip()[:120])
    t = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", get("https://arxiv.org/html/2411.15124")))
    for pat in [r"length-normalized DPO", r"length-controlled DPO", r"length[- ]normali[sz]ed"]:
        hits = [m.start() for m in re.finditer(pat, t, re.I)]
        print(f"  Tulu 3 report (arXiv 2411.15124, HTML): '{pat}' x{len(hits)}" + (f"; first: ...{t[max(0, hits[0] - 140):hits[0] + 120]}..." if hits else ""))


if __name__ == "__main__":
    main()
