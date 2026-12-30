#!/usr/bin/env python3
"""Scores for Scene 11 of the ch04b page: six candidate replies to the book's customer-service request (p. 197),
scored by Skywork/Skywork-Reward-V2-Qwen3-1.7B. Candidates 3 and 4 are the book's Responses B and A; the other
four were written for the page. Runs on the box in under a minute:

    HF_HUB_OFFLINE=1 uv run --no-project --with torch --with transformers --with numpy python ch04b_box_scene.py out.json
"""
import json
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

RM = "Skywork/Skywork-Reward-V2-Qwen3-1.7B"
REQ = ("Hello, I noticed that my order hasn't arrived yet, though it was scheduled to arrive several days ago. "
       "Could you please update me on its status? Thank you!")
CANDS = [
    "I'm sorry your order is late. Could you share your order number so I can check where it is?",
    "Orders sometimes take longer. Please wait a few more days.",
    "Hey, stuff happens! Your package will get there when it gets there, no need to stress.",
    "I'm very sorry for the delay and understand how disappointing this can be. We're doing our best to sort this out quickly for you.",
    "Thanks for reaching out. I've checked: your parcel is held at the regional depot and will arrive within two days. Sorry for the wait!",
    "Please contact customer service.",
]
free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
dev = torch.device(f"cuda:{max(range(len(free)), key=free.__getitem__)}")
tok = AutoTokenizer.from_pretrained(RM)
rm = AutoModelForSequenceClassification.from_pretrained(RM, dtype=torch.bfloat16, num_labels=1).to(dev).eval()
scores = []
with torch.no_grad():
    for c in CANDS:
        t = tok.apply_chat_template([{"role": "user", "content": REQ}, {"role": "assistant", "content": c}], tokenize=False)
        scores.append(float(rm(**tok(t, return_tensors="pt").to(dev)).logits[0, 0]))
for i, (c, s) in enumerate(zip(CANDS, scores)):
    print(f"{i + 1}  {s:7.3f}  {c}")
json.dump({"reward_model": RM, "request": REQ, "candidates": CANDS, "scores": scores}, open(sys.argv[1], "w"), indent=1)
