#!/usr/bin/env python3
"""Chapter 4, Section 4.2: the size of the instruction-tuning datasets the section names, from the Hugging Face
datasets server (row counts as hosted on the date of the run). LIMA is gated there; its 1,000 examples are from
its paper (Zhou et al., 2023).

    python3 books/lambert-rlhf/checks/ch04_datasets.py > books/lambert-rlhf/data/ch04-datasets-2026-11-29.txt
"""
import json
import urllib.request

SETS = ["tatsu-lab/alpaca", "HuggingFaceH4/no_robots", "allenai/tulu-v2-sft-mixture", "allenai/tulu-3-sft-mixture"]
for name in SETS:
    with urllib.request.urlopen(f"https://datasets-server.huggingface.co/size?dataset={name}", timeout=30) as r:
        j = json.load(r)
    print(name, {s["split"]: s["num_rows"] for s in j["size"]["splits"]})
