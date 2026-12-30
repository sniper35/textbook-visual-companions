#!/usr/bin/env python3
"""Chapter 1 (Pre-training) implementation examples: the code shown on the companion page, runnable.

    uv run --no-project --with numpy --with torch python books/xiao-zhu-foundations-llm/code/ch01_examples.py

The page's listings are the regions marked `# [region: name]` below, copied in by tools/listings.py,
so what you read on the page is what this file runs. main() is the self-test: it runs every example
and asserts its result against a hand calculation, the book's own example, or a number from checks/.

Shapes follow PyTorch. A batch of token ids is (B, T). Hidden states are (B, T, d): one row per
position, which is the book's H with its rows h_0 ... h_m (vectors are rows in the book too).
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# [region: prompt]
def polarity_prompt(text, demos=()):
    """The book's polarity prompt (pp. 6-7): zero-shot without demos, few-shot with them."""
    lines = ["Assume that the polarity of a text is a label chosen from {positive, negative, neutral}. "
             "Identify the polarity of the input."]
    for x, y in demos:                          # demonstrations: (input, label) pairs
        lines += [f"Input: {x}", f"Polarity: {y}"]
    lines += [f"Input: {text}", "Polarity:"]    # the model's completion of this line is the answer
    return "\n".join(lines)
# [end]


# [region: next_token_loss]
def next_token_loss(logits, x):
    """Loss (1.5) for a decoder-only model, summed over positions and sequences.

    logits: (B, T, V), the decoder's output after reading x: (B, T).
    The output at position i is p^theta_{i+1}, so it is scored against the next token x_{i+1}.
    """
    pred = logits[:, :-1]                       # positions 0 .. m-1 make the predictions ...
    gold = x[:, 1:]  # ... of tokens 1 .. m (p^gold is this id as a one-hot)
    return F.cross_entropy(pred.reshape(-1, pred.size(-1)), gold.reshape(-1), reduction="sum")
# [end]


# [region: masks]
NEG = float("-inf")


def causal_mask(T):
    """Fig. 1.3(a) as an additive mask: row i (the position reading) sees columns j <= i."""
    return torch.full((T, T), NEG).triu(1)      # -inf above the diagonal, 0 on and below it


def bidirectional_mask(T):
    """Fig. 1.3(b): masked LM hides tokens in the input, so every row sees every column."""
    return torch.zeros(T, T)


def permuted_masks(order):
    """Fig. 1.3(c) for a prediction order such as [0, 4, 2, 1, 3].

    content: row i sees column j if j is predicted no later than i (the figure, diagonal open).
    query:   row i sees j only if j is predicted strictly earlier. This is the row that predicts x_i,
             so it must not read x_i itself (XLNet's two streams; Yang et al. 2019). The row of the
             first token in the order is empty: x_0 is never predicted.
    """
    T = len(order)
    rank = torch.empty(T, dtype=torch.long)
    rank[torch.tensor(order)] = torch.arange(T)             # rank[j]: when token j is predicted
    content = torch.where(rank[None, :] <= rank[:, None], 0.0, NEG)   # (row i, column j)
    query = torch.where(rank[None, :] < rank[:, None], 0.0, NEG)
    return content, query


def attend(Q, K, V, mask):
    """Softmax(Q K^T / sqrt(d) + Mask) V for one head. Q, K, V: (T, d); mask: (T, T)."""
    scores = Q @ K.T / math.sqrt(Q.size(-1)) + mask
    return torch.softmax(scores, dim=-1) @ V
# [end]


# [region: bert_masking]
def bert_mask(x, vocab_size, mask_id, special, p=0.15, gen=None):
    """BERT's corruption (p. 23, Fig. 1.5), as Hugging Face's DataCollatorForLanguageModeling does it.

    x: (B, T) token ids. special: (B, T) bool, True on [CLS], [SEP] and padding (never selected).
    Returns x_bar, the input the encoder sees, and labels: (B, T), the original id on the selected
    positions A(x) and -100 (ignored by the loss) everywhere else.
    """
    selected = (torch.rand(x.shape, generator=gen) < p) & ~special  # A(x): about 15% of the tokens
    labels = torch.where(selected, x, -100)
    u = torch.rand(x.shape, generator=gen)
    to_mask = selected & (u < 0.8)  # 80% of them become [MASK]
    to_rand = selected & (u >= 0.8) & (u < 0.9)  # 10% become a random token
    x_bar = x.clone()  # the last 10% stay as they are
    x_bar[to_mask] = mask_id
    x_bar[to_rand] = torch.randint(vocab_size, (int(to_rand.sum()),), generator=gen)
    return x_bar, labels


def mlm_loss(logits, labels):
    """Loss_MLM (1.18) averaged over the selected positions: -mean_{i in A(x)} log Pr_i(x_i | x_bar).
    logits: (B, T, V). Unselected positions (label -100) contribute nothing."""
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
# [end]


# [region: electra]
def electra_loss(x, special, generator, discriminator, mask_id, lam=50.0):
    """One ELECTRA training loss (Clark et al. 2020), as the book describes it on p. 14.

    generator:     ids (B, T) -> logits (B, T, V). A small masked language model.
    discriminator: ids (B, T) -> logits (B, T), one score per token for "replaced".
    """
    selected = (torch.rand(x.shape) < 0.15) & ~special
    gen_logits = generator(torch.where(selected, mask_id, x))
    loss_gen = F.cross_entropy(gen_logits[selected], x[selected])        # an ordinary MLM loss
    with torch.no_grad():  # the sample is not differentiated
        sampled = torch.distributions.Categorical(logits=gen_logits[selected]).sample()
    x_replaced = x.clone()
    x_replaced[selected] = sampled
    is_replaced = (x_replaced != x).float()  # a sample that equals the original is labelled "original"
    disc_logits = discriminator(x_replaced)
    loss_disc = F.binary_cross_entropy_with_logits(disc_logits[~special], is_replaced[~special])
    return loss_gen + lam * loss_disc, is_replaced  # the discriminator learns from every token
# [end]


# [region: span_corrupt]
def span_corrupt(tokens, spans, sentinels=("[X]", "[Y]", "[Z]", "[W]")):
    """T5's sentinel masking (p. 17, Raffel et al. 2020).

    tokens: list of str. spans: sorted, non-overlapping (start, end) pairs, end exclusive.
    Each span becomes one sentinel in the source. The target lists each sentinel followed by the
    tokens it hid, and ends with one more sentinel.
    """
    source, target, last = [], [], 0
    for k, (s, e) in enumerate(spans):
        source += tokens[last:s] + [sentinels[k]]
        target += [sentinels[k]] + tokens[s:e]
        last = e
    source += tokens[last:]
    target += [sentinels[len(spans)]]
    return source, target
# [end]


# [region: bart_noise]
def bart_noise(tokens, kind, rng, rate=0.3, mask="[MASK]"):
    """BART's corruptions (pp. 19-20, Lewis et al. 2020). tokens: list of str; rng: random.Random.
    The decoder's target is always the original sequence."""
    n = len(tokens)
    if kind == "token_masking":
        return [mask if rng.random() < rate else t for t in tokens]
    if kind == "token_deletion":
        return [t for t in tokens if rng.random() >= rate]
    if kind == "span_masking":  # "text infilling": each span, even an empty one, -> one [MASK]
        out, i = [], 0
        while i < n:
            if rng.random() < rate / 3:  # start a span (mean length 3); i += max(length, 1) hides ~25% at rate=0.3
                length = poisson(3.0, rng)
                out.append(mask)
                i += length
                if length == 0:  # a length-0 span inserts a [MASK] and keeps the token
                    out.append(tokens[i]); i += 1
            else:
                out.append(tokens[i]); i += 1
        return out
    if kind == "sentence_reordering":
        sents, cur = [], []
        for t in tokens:
            cur.append(t)
            if t == ".":
                sents.append(cur); cur = []
        if cur:
            sents.append(cur)
        rng.shuffle(sents)
        return [t for s in sents for t in s]
    if kind == "document_rotation":
        k = rng.randrange(n)                            # the selected token becomes the first
        return tokens[k:] + tokens[:k]
    raise ValueError(kind)


def poisson(lam, rng):
    """Knuth's method: a Poisson(lam) draw from a random.Random."""
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= L:
            return k
        k += 1
# [end]


# [region: tiny_bert]
class TinyBert(nn.Module):
    """An encoder in the shape of Fig. 1.6, small enough to train on a laptop in seconds.

    Input embedding e = x + e_pos + e_seg (1.20), then `layers` post-norm Transformer layers,
    output = LNorm(F(input) + input). Softmax_W is tied to the token embeddings, as in BERT.
    """

    def __init__(self, vocab, d=64, layers=2, heads=4, d_ffn=256, max_len=32, n_classes=2):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)                # x: token embedding
        self.pos = nn.Embedding(max_len, d)              # e_pos: learned, one per position
        self.seg = nn.Embedding(2, d)                    # e_seg: Sent_A or Sent_B
        self.norm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, heads, d_ffn, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=False)  # norm_first=False: post-norm
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.mlm_bias = nn.Parameter(torch.zeros(vocab))
        self.cls_head = nn.Linear(d, n_classes)          # Classify_omega, on h_cls (1.3)
        for emb in (self.tok, self.pos, self.seg):
            nn.init.normal_(emb.weight, std=0.02)  # BERT's initialisation; unit scale would make logits huge

    def forward(self, ids, seg=None, pad=None):
        """ids: (B, T) -> H: (B, T, d). pad: (B, T) bool, True on padding."""
        T = ids.size(1)
        seg = torch.zeros_like(ids) if seg is None else seg
        e = self.tok(ids) + self.pos(torch.arange(T, device=ids.device)) + self.seg(seg)    # (1.20)
        return self.encoder(self.norm(e), src_key_padding_mask=pad)

    def mlm_logits(self, H):
        return H @ self.tok.weight.T + self.mlm_bias  # (B, T, V): Softmax_W(H) before the softmax

    def classify(self, H):
        return self.cls_head(H[:, 0])                    # h_cls is h_0, the output at [CLS]
# [end]


# [region: finetune]
def make_optimizer(model, mode, lr=1e-3):
    """Fine-tuning (1.22). mode 'full': update the pre-trained theta and the new head omega together.
    mode 'frozen': keep theta as pre-trained and train omega only (p. 5)."""
    for name, p in model.named_parameters():
        p.requires_grad = mode == "full" or name.startswith("cls_head")
    trainable = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01), sum(p.numel() for p in trainable)
# [end]


# [region: heads]
def tagging_loss(H, tag_head, tags):
    """Sequence labelling (1.23): -1/m sum_i log p_i(tag_i). H: (B, T, d); tag_head: Linear(d, n_tags);
    tags: (B, T) gold tag ids, -100 on [CLS], [SEP] and padding."""
    logits = tag_head(H)  # (B, T, n_tags): p_i at every position
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), tags.reshape(-1), ignore_index=-100)


def span_logprobs(H, span_head, is_context):
    """Span prediction: span_head is nn.Linear(d, 2), a begin score and an end score per position.
    A softmax over the context positions gives log p^beg_j and log p^end_j (BERT's SQuAD head)."""
    scores = span_head(H).masked_fill(~is_context[..., None], NEG)  # (B, T, 2); the query is never an answer
    lp = torch.log_softmax(scores, dim=1)                            # normalise over positions
    return lp[..., 0], lp[..., 1]


def best_span(log_beg, log_end):
    """(1.25): argmax over j1 <= j2 of log p^beg_j1 + log p^end_j2, in one pass instead of n^2 / 2 pairs.
    Keep the best begin seen so far; each j2 can pair only with a begin at or before it."""
    best, arg, j1 = -math.inf, None, 0
    for j2 in range(len(log_end)):
        if log_beg[j2] > log_beg[j1]:
            j1 = j2
        if log_beg[j1] + log_end[j2] > best:
            best, arg = log_beg[j1] + log_end[j2], (j1, j2)
    return arg, best
# [end]


# [region: masked_diffusion]
def masked_diffusion_loss(logits_fn, x, mask_id, special):
    """The training loss of a masked diffusion language model (MDLM, Sahoo et al. 2024; LLaDA, Nie et al. 2025):
    BERT's loss (1.18) with a masking rate drawn afresh for every sequence and weighted by 1/rate.

    logits_fn: ids (B, T) -> (B, T, V), a bidirectional Transformer with no causal mask.
    """
    B, T = x.shape
    t = torch.rand(B, 1).clamp_min(1e-3)  # masking rate t ~ U(0, 1), one per sequence
    masked = (torch.rand(B, T) < t) & ~special             # every token [MASK]ed with probability t
    nll = F.cross_entropy(logits_fn(torch.where(masked, mask_id, x)).transpose(1, 2), x, reduction="none")
    return (nll * masked / t).sum() / (B * T)  # 1/t: a lightly masked sequence counts for more
# [end]


def bert_base_like(V=30522, d=768, L=12, heads=12, d_ffn=3072, P=512):
    """BERT's layout from PyTorch modules, for counting parameters (pooler included, MLM head excluded)."""
    layer = nn.TransformerEncoderLayer(d, heads, d_ffn, batch_first=True)
    return nn.ModuleDict({"tok": nn.Embedding(V, d), "pos": nn.Embedding(P, d), "seg": nn.Embedding(2, d),
                          "emb_norm": nn.LayerNorm(d), "layers": nn.TransformerEncoder(layer, L, enable_nested_tensor=False),
                          "pooler": nn.Linear(d, d)})


def main():
    torch.manual_seed(0)
    print("# Chapter 1 examples: self-test")

    # prompt: the book's few-shot prompt, p. 7, line for line
    p = polarity_prompt("I love the food here. It's amazing!",
                        [("The traffic is terrible during rush hours, making it difficult to reach the airport on time.", "Negative"),
                         ("The weather here is wonderful.", "Positive")])
    assert p.count("Input:") == 3 and p.endswith("Polarity:")
    print(f"prompt: few-shot prompt has {len(p.splitlines())} lines, 2 demonstrations, ends with 'Polarity:'")

    # next-token loss against the hand sum of -log p(x_{i+1} | x_0..x_i)
    V, T = 11, 7
    x = torch.randint(V, (2, T))
    logits = torch.randn(2, T, V)
    by_hand = -sum(torch.log_softmax(logits[b, i], -1)[x[b, i + 1]] for b in range(2) for i in range(T - 1))
    diff = abs(float(next_token_loss(logits, x) - by_hand))
    assert diff < 1e-4
    print(f"next_token_loss: equals the hand sum over 2 x 6 positions, |diff| = {diff:.1e}")

    # masks: reproduce Fig. 1.3 cell for cell
    fig13c = torch.tensor([[1, 0, 0, 0, 0], [1, 1, 1, 0, 1], [1, 0, 1, 0, 1], [1, 1, 1, 1, 1], [1, 0, 0, 0, 1]])
    content, query = permuted_masks([0, 4, 2, 1, 3])
    assert torch.equal((content == 0).long(), fig13c)
    assert torch.equal((causal_mask(5) == 0).long(), torch.ones(5, 5, dtype=torch.long).tril())
    assert torch.equal((query == 0).long(), fig13c - torch.eye(5, dtype=torch.long))
    # a causal mask makes position i blind to the future: change tokens 3, 4 and outputs 0..2 do not move
    Q, K, Vv = torch.randn(5, 8), torch.randn(5, 8), torch.randn(5, 8)
    out1 = attend(Q, K, Vv, causal_mask(5))
    K2, V2 = K.clone(), Vv.clone()
    K2[3:], V2[3:] = torch.randn(2, 8), torch.randn(2, 8)
    out2 = attend(Q, K2, V2, causal_mask(5))
    assert torch.allclose(out1[:3], out2[:3]) and not torch.allclose(out1[3:], out2[3:])
    print("masks: causal and permuted (order 0,4,2,1,3) masks equal Fig. 1.3 (a) and (c) cell for cell;"
          " the query stream is (c) without its diagonal; causal outputs 0..2 ignore changes to tokens 3..4")

    # BERT masking: rates over two million tokens, and the loss counts only the selected positions
    Vb, mask_id = 30522, 103
    xb = torch.randint(1000, Vb, (2000, 1000))
    special = torch.zeros_like(xb, dtype=torch.bool)
    special[:, 0] = True
    g = torch.Generator().manual_seed(1)
    x_bar, labels = bert_mask(xb, Vb, mask_id, special, gen=g)
    n = (~special).sum().item()
    sel = (labels != -100)
    r_sel = sel.sum().item() / n
    r_mask = (x_bar == mask_id).sum().item() / n
    r_same = (sel & (x_bar == xb)).sum().item() / n
    r_rand = (sel & (x_bar != xb) & (x_bar != mask_id)).sum().item() / n
    print(f"bert_mask: selected {r_sel:.4f} (expect 0.15), [MASK] {r_mask:.4f} (0.12), random {r_rand:.4f} (0.015), "
          f"unchanged but scored {r_same:.4f} (0.015)")
    assert abs(r_sel - 0.15) < 0.001 and abs(r_mask - 0.12) < 0.001 and abs(r_rand - 0.015) < 4e-4 and abs(r_same - 0.015) < 4e-4
    lg = torch.randn(3, 9, 50)
    lab = torch.full((3, 9), -100)
    lab[0, 2], lab[1, 5], lab[2, 7] = 4, 9, 13
    manual = -(torch.log_softmax(lg[0, 2], -1)[4] + torch.log_softmax(lg[1, 5], -1)[9] + torch.log_softmax(lg[2, 7], -1)[13]) / 3
    assert abs(float(mlm_loss(lg, lab) - manual)) < 1e-5
    print("mlm_loss: equals -1/|A| sum over the 3 selected positions, the other 24 positions ignored")

    # ELECTRA: replaced labels only where a token was selected and the sample differs
    Ve, d = 40, 16
    gen_net = nn.Sequential(nn.Embedding(Ve, d), nn.Linear(d, Ve))
    disc_emb, disc_out = nn.Embedding(Ve, d), nn.Linear(d, 1)
    discriminator = lambda ids: disc_out(disc_emb(ids)).squeeze(-1)
    xe = torch.randint(5, Ve, (8, 20))
    spe = torch.zeros_like(xe, dtype=torch.bool)
    loss, is_rep = electra_loss(xe, spe, gen_net, discriminator, mask_id=4)
    loss.backward()
    assert disc_emb.weight.grad is not None and gen_net[0].weight.grad is not None
    print(f"electra_loss: {int(is_rep.sum())} of 160 tokens labelled replaced; both networks receive gradients")

    # T5 span corruption: the book's example on p. 17, exactly
    toks = "The puppies are frolicking outside the house .".split()
    src, tgt = span_corrupt(toks, [(3, 4), (5, 7)])
    assert " ".join(src) == "The puppies are [X] outside [Y] ." and " ".join(tgt) == "[X] frolicking [Y] the house [Z]"
    print(f"span_corrupt: '{' '.join(src)}' -> '{' '.join(tgt)}' (the book's example)")

    # BART noise: properties of each corruption
    import random
    rng = random.Random(3)
    doc = "Hard work leads to success . Success brings happiness .".split()
    assert len(bart_noise(doc, "token_deletion", rng)) <= len(doc)
    rot = bart_noise(doc, "document_rotation", rng)
    assert any(rot == doc[k:] + doc[:k] for k in range(len(doc)))
    assert sorted(bart_noise(doc, "sentence_reordering", rng)) == sorted(doc)
    sm = bart_noise(toks, "span_masking", random.Random(7))
    r2 = random.Random(11)
    lens = [poisson(3.0, r2) for _ in range(20000)]
    mean = sum(lens) / len(lens)
    assert abs(mean - 3.0) < 0.05
    print(f"bart_noise: deletion, rotation and reordering keep their invariants; span masking gave '{' '.join(sm)}';"
          f" Poisson span lengths average {mean:.3f} (expect 3)")

    # TinyBert forward shapes and the two fine-tuning modes
    m = TinyBert(vocab=60)
    H = m(torch.randint(60, (4, 10)))
    assert H.shape == (4, 10, 64) and m.mlm_logits(H).shape == (4, 10, 60) and m.classify(H).shape == (4, 2)
    _, n_full = make_optimizer(m, "full")
    _, n_frozen = make_optimizer(m, "frozen")
    assert n_frozen == 64 * 2 + 2
    print(f"tiny_bert: H is (4, 10, 64); trainable parameters: full {n_full:,}, frozen {n_frozen} (the head only)")

    # heads: tagging loss and the one-pass span search against brute force
    tag_head = nn.Linear(64, 3)
    tags = torch.randint(3, (4, 10))
    tags[:, 0] = -100
    assert tagging_loss(H, tag_head, tags).ndim == 0
    ctx = torch.zeros(4, 10, dtype=torch.bool)
    ctx[:, 5:9] = True
    lb, le = span_logprobs(H, nn.Linear(64, 2), ctx)
    assert torch.allclose(lb[:, 5:9].exp().sum(1), torch.ones(4))
    gr = torch.Generator().manual_seed(5)
    for _ in range(2000):
        n_ = int(torch.randint(1, 15, (1,), generator=gr))
        a, b = torch.randn(n_, generator=gr).tolist(), torch.randn(n_, generator=gr).tolist()
        brute = max((a[i] + b[j], (i, j)) for i in range(n_) for j in range(i, n_))
        (arg, best) = best_span(a, b)
        assert abs(best - brute[0]) < 1e-12 and arg == brute[1]
    print("heads: span probabilities sum to 1 over the context; best_span agrees with the n^2 search on 2,000 random cases")

    # masked diffusion: the loss runs on the same encoder
    logits_fn = lambda ids: m.mlm_logits(m(ids))
    xd = torch.randint(10, 60, (64, 12))
    ld = masked_diffusion_loss(logits_fn, xd, mask_id=3, special=torch.zeros_like(xd, dtype=torch.bool))
    assert torch.isfinite(ld)
    print(f"masked_diffusion_loss: finite ({float(ld):.2f}) on an untrained TinyBert")

    # BERT-base parameter count from PyTorch modules, against checks/ch01_numbers.py's formula
    base = sum(p.numel() for p in bert_base_like().parameters())
    large = sum(p.numel() for p in bert_base_like(d=1024, L=24, heads=16, d_ffn=4096).parameters())
    assert base == 109_482_240 and large == 335_141_888, (base, large)
    print(f"bert_base_like: BERT-base {base:,} parameters, BERT-large {large:,} (the formula in checks/ch01_numbers.py gives the same)")
    print("all examples passed")


if __name__ == "__main__":
    main()
