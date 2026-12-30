#!/usr/bin/env python3
"""Chapter 4 (Instruction Fine-Tuning) implementation examples: the code shown on the companion page, runnable.

    python3 books/lambert-rlhf/code/ch04_examples.py                    # templates and masks (jinja2 only)
    uv run --no-project --with numpy --with torch --with jinja2 python books/lambert-rlhf/code/ch04_examples.py
    uv run --no-project --with numpy --with torch --with jinja2 --with trl python books/lambert-rlhf/code/ch04_examples.py

The page's listings are the regions marked `# [region: name]` below, copied in by tools/listings.py.
Everything runs on a toy word-level tokenizer so that the self-test needs no download; the measured
runs on the page used the OLMo-2 tokenizer and model (checks/ch04_tokens.py, checks/ch04_sft_runs.py).
"""
import re

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

# [region: chatml]
# The book's ChatML template (p. 34) without its comments, with whitespace control ({%- -%})
# so that no indentation or blank line leaks into the rendered text.
CHATML = (
    "{%- if messages[0]['role'] == 'system' %}{% set offset = 1 %}{% else %}{% set offset = 0 %}{% endif %}"
    "{{- bos_token }}"
    "{%- for message in messages %}"
    "{%- if (message['role'] == 'user') != (loop.index0 % 2 == offset) %}"
    "{{- raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}"
    "{%- endif %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] | trim + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)
# [end]


# [region: apply]
def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


def apply_chat_template(template, messages, add_generation_prompt=False, bos_token=""):
    """What tokenizer.apply_chat_template(messages, tokenize=False) does with a Jinja template."""
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)   # transformers' settings
    env.globals["raise_exception"] = raise_exception
    return env.from_string(template).render(
        messages=messages, add_generation_prompt=add_generation_prompt, bos_token=bos_token)
# [end]


class ToyTokenizer:
    """Word-level stand-in for a BPE tokenizer: special tokens whole, a leading space glued to its word."""
    SPECIAL = ("<|im_start|>", "<|im_end|>")
    PATTERN = re.compile(r"<\|im_start\|>|<\|im_end\|>|\n| ?[A-Za-z0-9']+| ?[^\sA-Za-z0-9']")

    def __init__(self):
        self.vocab = {s: i for i, s in enumerate(self.SPECIAL)}
        self.inv = list(self.SPECIAL)

    def pieces(self, text):
        return self.PATTERN.findall(text)

    def encode(self, text):
        out = []
        for p in self.pieces(text):
            if p not in self.vocab:
                self.vocab[p] = len(self.inv)
                self.inv.append(p)
            out.append(self.vocab[p])
        return out

    def decode(self, ids):
        return "".join(self.inv[i] for i in ids)


# [region: prompt_mask]
IGNORE_INDEX = -100          # F.cross_entropy skips every target equal to this


def build_example(messages, template, encode):
    """Token ids of the whole conversation, and labels that keep only the final assistant reply."""
    prompt = encode(apply_chat_template(template, messages[:-1], add_generation_prompt=True))
    full = encode(apply_chat_template(template, messages))
    assert full[:len(prompt)] == prompt, "the prompt must tokenize to a prefix of the conversation"
    labels = [IGNORE_INDEX] * len(prompt) + full[len(prompt):]        # (L,) same length as full
    return full, labels
# [end]


# [region: multiturn]
def assistant_spans(messages, template, encode):
    """(start, end) token positions of every assistant reply, found by rendering prefixes."""
    spans = []
    for j, m in enumerate(messages):
        if m["role"] == "assistant":
            start = len(encode(apply_chat_template(template, messages[:j], add_generation_prompt=True)))
            end = len(encode(apply_chat_template(template, messages[:j + 1])))
            spans.append((start, end))
    return spans


def multiturn_examples(messages, template, encode, mode="final_only"):
    """'final_only': unroll into one example per assistant reply, the loss on that reply alone.
    'all_assistant': one example, the loss on every assistant reply, user turns masked."""
    full = encode(apply_chat_template(template, messages))
    spans = assistant_spans(messages, template, encode)
    if mode == "final_only":
        examples = []
        for start, end in spans:                       # later turns are cut off, earlier ones are context
            ids = full[:end]
            examples.append((ids, [IGNORE_INDEX] * start + ids[start:end]))
        return examples
    labels = [IGNORE_INDEX] * len(full)
    for start, end in spans:
        labels[start:end] = full[start:end]
    return [(full, labels)]
# [end]


# [region: pack]
def pack(examples, max_len):
    """Best-fit-decreasing packing of (ids, labels) pairs into rows of at most max_len tokens.

    position_ids restart at 0 for every example, and cu_seqlens marks where each one starts, so a
    variable-length attention kernel (FlashAttention's varlen path) keeps examples from seeing each other.
    """
    rows, free = [], []                                # example indices per row, space left per row
    for i in sorted(range(len(examples)), key=lambda i: -len(examples[i][0])):
        n = len(examples[i][0])
        fits = [k for k in range(len(rows)) if free[k] >= n]
        if fits:
            k = min(fits, key=lambda k: free[k])       # the fullest row that still fits
        else:
            rows.append([]); free.append(max_len); k = len(rows) - 1
        rows[k].append(i); free[k] -= n
    packed = []
    for members in rows:
        ids, labels, pos, cu = [], [], [], [0]
        for i in members:
            x, y = examples[i]
            ids += x
            labels += [IGNORE_INDEX] + y[1:]           # never predict an example's first token from the last one
            pos += list(range(len(x)))
            cu.append(cu[-1] + len(x))
        packed.append({"input_ids": ids, "labels": labels, "position_ids": pos, "cu_seqlens": cu})
    return packed
# [end]


# [region: lr_schedule]
def lr_at(step, peak, total_steps, warmup_ratio=0.1):
    """Linear warmup to the peak, then linear decay to 0 (the companion repository's schedule)."""
    warmup = int(total_steps * warmup_ratio)
    if step < warmup:
        return peak * (step + 1) / (warmup + 1)
    return peak * max(0.0, (total_steps - step) / max(1, total_steps - warmup))
# [end]


def torch_examples(log):
    import torch
    import torch.nn.functional as F

    # [region: sft_loss]
    def sft_loss(logits, labels):
        """The pretraining loss with some targets switched off.
        logits: (B, L, V) from the model; labels: (B, L) token ids, IGNORE_INDEX on prompt and padding."""
        V = logits.size(-1)
        shift_logits = logits[:, :-1, :]               # (B, L-1, V): position t predicts token t+1
        shift_labels = labels[:, 1:]                   # (B, L-1)
        return F.cross_entropy(shift_logits.reshape(-1, V), shift_labels.reshape(-1),
                               ignore_index=IGNORE_INDEX)   # mean over the targets that are left
    # [end]

    # Self-test 1: the masked loss is the mean of -log p over completion targets only.
    torch.manual_seed(0)
    L, V = 9, 12
    logits = torch.randn(1, L, V)
    ids = torch.randint(0, V, (1, L))
    labels = ids.clone(); labels[0, :5] = IGNORE_INDEX            # prompt = first 5 tokens
    logp = torch.log_softmax(logits[0], -1)
    by_hand = -torch.stack([logp[t - 1, ids[0, t]] for t in range(5, L)]).mean()
    assert torch.allclose(sft_loss(logits, labels), by_hand)
    pre = sft_loss(logits, ids)                                   # labels = ids: the pretraining loss
    by_hand_pre = -torch.stack([logp[t - 1, ids[0, t]] for t in range(1, L)]).mean()
    assert torch.allclose(pre, by_hand_pre)
    log(f"sft_loss: masked loss {float(sft_loss(logits, labels)):.4f} = mean of -log p over the 4 completion targets; "
        f"unmasked (pretraining) loss {float(pre):.4f} over 8 targets")

    # [region: token_weighting]
    def accumulate(model, micro_batches, token_weighted=True):
        """One optimizer step's gradient from several micro-batches (gradient accumulation)."""
        n_total = sum(int((mb["labels"][:, 1:] != IGNORE_INDEX).sum()) for mb in micro_batches)
        for mb in micro_batches:
            logits = model(mb["input_ids"])                        # (b, L, V)
            if token_weighted:                                     # every completion token counts once
                loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), mb["labels"][:, 1:].reshape(-1),
                                       ignore_index=IGNORE_INDEX, reduction="sum") / n_total
            else:                                                  # mean per micro-batch, then / accum
                loss = sft_loss(logits, mb["labels"]) / len(micro_batches)
            loss.backward()
    # [end]

    # Self-test 2: token-weighted accumulation equals one big batch; the per-micro-batch mean does not.
    torch.manual_seed(1)
    emb = torch.nn.Sequential(torch.nn.Embedding(V, 8), torch.nn.Linear(8, V))
    short = {"input_ids": torch.randint(0, V, (1, 6))}
    short["labels"] = short["input_ids"].clone(); short["labels"][0, :4] = IGNORE_INDEX     # 2 targets
    long_ = {"input_ids": torch.randint(0, V, (1, 30))}
    long_["labels"] = long_["input_ids"].clone(); long_["labels"][0, :4] = IGNORE_INDEX     # 26 targets

    def grad_of(fn):
        emb.zero_grad(); fn(); return torch.cat([p.grad.flatten() for p in emb.parameters()])

    def big_batch():   # both sequences in one batch, mean over all 28 targets
        lg = [emb(mb["input_ids"]) for mb in (short, long_)]
        lab = torch.cat([short["labels"][0, 1:], long_["labels"][0, 1:]])
        lo = torch.cat([lg[0][0, :-1], lg[1][0, :-1]])
        F.cross_entropy(lo, lab, ignore_index=IGNORE_INDEX).backward()

    g_big = grad_of(big_batch)
    g_tok = grad_of(lambda: accumulate(emb, [short, long_], True))
    g_mean = grad_of(lambda: accumulate(emb, [short, long_], False))
    d_tok = float((g_tok - g_big).norm() / g_big.norm())
    d_mean = float((g_mean - g_big).norm() / g_big.norm())
    assert d_tok < 1e-5 and d_mean > 0.05, (d_tok, d_mean)
    w_short = (0.5 / 2) / (1 / 28)
    log(f"token_weighting: micro-batches of 2 and 26 targets; token-weighted accumulation matches one big batch "
        f"(relative gradient difference {d_tok:.1e}); per-micro-batch mean differs by {d_mean:.2f} and gives each "
        f"target of the short reply {w_short:.1f}x its share")
    return {"sft_loss_masked": float(sft_loss(logits, labels)), "sft_loss_full": float(pre), "d_tok": d_tok, "d_mean": d_mean}


def trl_example(log):
    # [region: trl]
    from datasets import load_dataset   # noqa: F401  (used in the commented lines below)
    from trl import SFTConfig, SFTTrainer   # noqa: F401

    args = SFTConfig(
        output_dir="olmo2-1b-sft",
        learning_rate=5e-6, lr_scheduler_type="linear", warmup_steps=0.1,   # 10% warmup, then linear decay
        per_device_train_batch_size=4, gradient_accumulation_steps=8,       # 32 rows per optimizer step
        num_train_epochs=3, max_length=2048, activation_checkpointing=True,
        assistant_only_loss=True,    # loss on assistant tokens only; the template must mark them with {% generation %}
        packing=True, padding_free=True,   # best-fit-decreasing packing; FlashAttention keeps examples apart
    )
    # trainer = SFTTrainer(model="allenai/OLMo-2-0425-1B", args=args,
    #                      train_dataset=load_dataset("HuggingFaceH4/no_robots", split="train"))
    # trainer.train()
    # [end]
    import trl
    assert args.assistant_only_loss and args.packing and args.padding_free and args.packing_strategy == "bfd"
    log(f"trl {trl.__version__}: SFTConfig accepts the listing's arguments (packing_strategy={args.packing_strategy!r}, "
        f"loss_type={args.loss_type!r})")
    return trl.__version__


SYSTEM = "You are a friendly chatbot who always responds in the style of a pirate"
Q1 = "How many helicopters can a human eat in one sitting?"
BOOK_OUT_1 = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{Q1}<|im_end|>\n<|im_start|>assistant\n"


def main():
    import json
    import sys
    from pathlib import Path
    lines = []
    log = lambda s: (lines.append(s), print(s))
    tok = ToyTokenizer()
    res = {}

    # Templates: the book's printed output (p. 35), and the alternation error.
    one = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": Q1}]
    assert apply_chat_template(CHATML, one, add_generation_prompt=True) == BOOK_OUT_1
    try:
        apply_chat_template(CHATML, [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}])
        raise AssertionError("two user turns in a row should raise")
    except jinja2.exceptions.TemplateError as e:
        log(f"chatml: renders the p. 35 example exactly ({len(BOOK_OUT_1)} characters); user, user raises: {e}")

    # Prompt masking on the book's p. 33 example.
    france = [{"role": "user", "content": "What is the capital of France?"},
              {"role": "assistant", "content": "The capital of France is Paris."}]
    ids, labels = build_example(france, CHATML, tok.encode)
    kept = [tok.inv[i] for i, y in zip(ids, labels) if y != IGNORE_INDEX]
    assert kept == ["The", " capital", " of", " France", " is", " Paris", ".", "<|im_end|>", "\n"], kept
    log(f"prompt_mask: {len(ids)} tokens, {sum(y != IGNORE_INDEX for y in labels)} in the loss: {''.join(kept)!r}")
    res["france_pieces"] = [tok.inv[i] for i in ids]
    res["france_in_loss"] = [y != IGNORE_INDEX for y in labels]

    # Multi-turn: the book's two-turn pirate example with a second reply added.
    conv = one + [{"role": "assistant", "content": "Oh just 6."}, {"role": "user", "content": "Are you sure about that?"},
                  {"role": "assistant", "content": "Arr, six it be."}]
    fo = multiturn_examples(conv, CHATML, tok.encode, "final_only")
    aa = multiturn_examples(conv, CHATML, tok.encode, "all_assistant")
    n_fo = [sum(y != IGNORE_INDEX for y in lab) for _, lab in fo]
    n_aa = sum(y != IGNORE_INDEX for y in aa[0][1])
    assert len(fo) == 2 and len(aa) == 1 and sum(n_fo) == n_aa
    log(f"multiturn: final_only -> {len(fo)} examples of {[len(x) for x, _ in fo]} tokens with {n_fo} in the loss; "
        f"all_assistant -> 1 example of {len(aa[0][0])} tokens with {n_aa} in the loss")
    res["multiturn"] = {"final_only": [[len(x), n] for (x, _), n in zip(fo, n_fo)], "all_assistant": [len(aa[0][0]), n_aa]}

    # Packing: eight conversations of known length into rows of 64 tokens.
    lens = [40, 33, 25, 20, 18, 12, 9, 7]
    exs = [(list(range(n)), [IGNORE_INDEX] * (n // 2) + list(range(n // 2, n))) for n in lens]
    rows = pack(exs, 64)
    assert all(len(r["input_ids"]) <= 64 for r in rows) and sum(len(r["input_ids"]) for r in rows) == sum(lens)
    assert all(r["position_ids"][s] == 0 for r in rows for s in r["cu_seqlens"][:-1])
    padded = len(lens) * max(lens)
    log(f"pack: {len(lens)} examples, {sum(lens)} tokens -> {len(rows)} rows of <= 64 "
        f"(fill {[len(r['input_ids']) for r in rows]}); padded to the longest they would take {padded} slots")
    res["pack"] = {"lens": lens, "rows": [len(r["input_ids"]) for r in rows], "padded_slots": padded}

    # Learning-rate schedule: the values the measured runs logged (279 steps, warmup 27).
    sched = [lr_at(s, 5e-6, 279) for s in (0, 26, 27, 153, 278)]
    assert abs(sched[2] - 5e-6) < 1e-12 and sched[0] == 5e-6 / 28 and sched[4] < 2e-8
    log("lr_schedule: peak 5e-6, 279 steps -> " + ", ".join(f"{v:.3g}" for v in sched) + " at steps 0, 26, 27, 153, 278")

    try:
        res["torch"] = torch_examples(log)
    except ImportError:
        log("torch not installed: skipped sft_loss and token_weighting (run with uv, see the top of this file)")
    try:
        res["trl"] = trl_example(log)
    except ImportError:
        log("trl not installed: skipped the SFTConfig example")
    out = Path(__file__).resolve().parent.parent / "data" / "ch04-examples.json"
    if "--write" in sys.argv:
        out.write_text(json.dumps(res, indent=1))
    log("all examples passed")


if __name__ == "__main__":
    main()
