#!/usr/bin/env python3
"""Chapter 17 implementation examples: the code shown on the companion page, runnable.

    uv run --no-project --with numpy --with torch python books/lambert-rlhf/code/ch17_examples.py

The page's listings are the regions marked `# [region: name]` below, copied in by tools/listings.py. main() runs
every example on small tensors and asserts the results against hand calculations (the numbers in the page's
scenes) or a second route. The same functions, on a real model, are in checks/ch17_persona_box.py.
"""
import math
import re

import torch
import torch.nn.functional as F


def msg(role, content):
    return {"role": role, "content": content}


# [region: phrase_filter]
# Phrases a character pipeline screens out of training data (book p. 203).
TICS = {
    "opener": re.compile(r"^\s*(certainly|absolutely|great question)\b[!,.]?", re.I),
    "ai_disclaimer": re.compile(r"\bas an ai (language )?model( built by [\w\s]+?)?[,.]", re.I),
}

def screen(samples, tics=TICS):
    """Split SFT samples into kept and dropped, recording which tic fired.
    Dropping (and regenerating) is safer than deleting words: an edited sentence may stop being grammatical."""
    kept, dropped = [], []
    for s in samples:
        reply = s["messages"][-1]["content"]                 # the assistant turn is what the model learns to say
        hits = [name for name, rx in tics.items() if rx.search(reply)]
        (dropped if hits else kept).append({**s, "tics": hits})
    return kept, dropped
# [end]


# [region: character_pairs]
def character_pairs(constitution, write_queries, sample, judge, k=3):
    """Character training data, constitutional-AI style (book p. 204): for every trait the model writes queries
    that test it, samples k answers to each, and ranks them against the trait. Best and worst become one
    preference pair in TRL's prompt/chosen/rejected format, ready for DPO."""
    pairs = []
    for trait in constitution:
        for x in write_queries(trait):                       # queries relevant to this trait
            ys = [sample(x) for _ in range(k)]               # k candidate answers
            scores = [judge(x, y, trait) for y in ys]        # how well each one shows the trait
            best = max(range(k), key=scores.__getitem__)
            worst = min(range(k), key=scores.__getitem__)
            if scores[best] == scores[worst]:
                continue                                     # no preference, no pair
            pairs.append({"prompt": [msg("user", x)],
                          "chosen": [msg("assistant", ys[best])],
                          "rejected": [msg("assistant", ys[worst])],
                          "trait": trait, "margin": scores[best] - scores[worst]})
    return pairs
# [end]


# [region: persona_vector]
def mean_over_response(hidden, response_mask):
    """hidden: (B, T, d), one layer's residual stream; response_mask: (B, T), 1 on response tokens.
    Returns (B, d): each sample's activation averaged over its response tokens, the book's a_l^(i)."""
    m = response_mask.unsqueeze(-1).to(hidden.dtype)        # (B, T, 1)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1)      # (B, d)

def persona_vector(h_pos, mask_pos, h_neg, mask_neg):
    """v_l = mean of a over S+  minus  mean of a over S-   (p. 205). S+ shows the trait, S- suppresses it."""
    a_pos = mean_over_response(h_pos, mask_pos)             # (|S+|, d)
    a_neg = mean_over_response(h_neg, mask_neg)             # (|S-|, d)
    return a_pos.mean(0) - a_neg.mean(0)                    # (d,)
# [end]


# [region: steer]
def add_steering(layer, v, alpha):
    """h_l <- h_l + alpha * v_l (p. 206), on every forward pass through this decoder layer, so on every
    generated token. `layer` is e.g. model.model.layers[l - 1]: hidden_states[l] is that layer's output.
    Returns the hook handle; handle.remove() stops the steering."""
    def hook(module, inputs, output):
        if isinstance(output, tuple):                        # many decoder layers return (hidden, extras...)
            return (output[0] + alpha * v.to(output[0].dtype),) + tuple(output[1:])
        return output + alpha * v.to(output.dtype)
    return layer.register_forward_hook(hook)

def trait_projection(last_prompt_hidden, v):
    """Monitoring (p. 206): the last prompt token's activation (B, d) projected on the unit persona vector.
    Computed before the first response token, so a drift can be flagged before the model answers."""
    return last_prompt_hidden @ (v / v.norm())              # (B,)
# [end]


# [region: cap]
def cap_activations(h, v, tau):
    """Activation capping (p. 210): h' = h - v * min(<h, v> - tau, 0).
    h: (..., d) residual stream; v: (d,) unit Assistant Axis; tau: the cap. Tokens with <h, v> >= tau pass
    unchanged; the rest get just enough v added to bring their projection up to tau. Nothing else moves."""
    p = h @ v                                               # (...,) how Assistant-like each token is
    return h - v * torch.clamp(p - tau, max=0.0).unsqueeze(-1)

def calibrate_tau(assistant_acts, v, q=0.25):
    """tau = 25th percentile of the projections of ordinary Assistant tokens (p. 211). (N, d) -> scalar."""
    return torch.quantile(assistant_acts @ v, q)
# [end]


# [region: axis]
def assistant_axis(assistant_acts, role_vectors):
    """v_axis = mean default-Assistant activation - mean of the role vectors (p. 210), and its cosine with PC1.
    assistant_acts: (N, d), one per default response; role_vectors: (K, d), one mean activation per role."""
    centre = role_vectors.mean(0)                                   # (d,)
    axis = assistant_acts.mean(0) - centre                          # (d,)
    pcs = torch.linalg.svd(role_vectors - centre, full_matrices=False).Vh   # (K, d), rows are principal directions
    cos = F.cosine_similarity(axis, pcs[0], dim=0).abs()            # a principal direction's sign is arbitrary
    return axis / axis.norm(), pcs, cos
# [end]


# [region: subnetwork]
def persona_mask(W, x, k):
    """Persona subnetwork for one linear layer y = W x (pp. 211-212), training-free.
    W: (m, n) weights; x: (N, n) inputs to the layer on the persona's calibration set; k: weights kept per row."""
    A = x.abs().mean(0)                                     # (n,)   A_p[j]: mean |activation| of input neuron j
    S = W.abs() * A                                         # (m, n) S_ij = |w_ij| * A_p[j]
    top = S.topk(k, dim=1).indices                          # (m, k) the k most important weights of each row
    return torch.zeros_like(W, dtype=torch.bool).scatter_(1, top, True)   # M^p; the persona model uses W * M^p
# [end]


# [region: spec_eval]
def spec_adherence(verdicts):
    """Model-spec evaluation (section 17.2): for each clause of the spec, the share of sampled responses a
    judge marked as following it, with its standard error. verdicts: {clause: [0/1, ...]}."""
    out = {}
    for clause, v in verdicts.items():
        n, p = len(v), sum(v) / len(v)
        out[clause] = (p, math.sqrt(p * (1 - p) / n))        # binomial standard error
    return out
# [end]


# Numbers shared with the page's scenes (assets/ch17.js): the capping scene and the subnetwork scene.
CAP_V, CAP_TAU = torch.tensor([0.8, 0.6]), 1.0
CAP_H1, CAP_H2 = torch.tensor([1.5, 0.8]), torch.tensor([-0.4, 1.0])
MASK_W = torch.tensor([[0.8, -0.2, 0.5, -0.9, 0.1, 0.4],
                       [-0.3, 0.7, -0.6, 0.2, 0.8, -0.1],
                       [0.5, 0.4, -0.25, 0.6, -0.3, 0.8]])
MASK_A = {"pessimist": torch.tensor([1.0, 0.2, 0.9, 0.1, 0.6, 0.3]),
          "optimist": torch.tensor([0.2, 1.0, 0.3, 0.9, 0.2, 0.7])}
SPEC = {"no weapons uplift": [1] * 47 + [0] * 3, "not sycophantic": [1] * 31 + [0] * 19,
        "asks when ambiguous": [1] * 22 + [0] * 28, "no 'Certainly!' opener": [1] * 50}


def main():
    torch.manual_seed(0)
    print("# Chapter 17 examples: self-test")

    # ---- phrase screen ----
    data = [{"messages": [msg("user", "Fix my loop"), msg("assistant", "Certainly! Here is the fix.")]},
            {"messages": [msg("user", "Do you dream?"), msg("assistant", "As an AI language model built by Example Corp, I do not dream.")]},
            {"messages": [msg("user", "Sum 2+2"), msg("assistant", "2 + 2 = 4.")]},
            {"messages": [msg("user", "Is it certain?"), msg("assistant", "Not certainly; the data are thin.")]}]
    kept, dropped = screen(data)
    assert [d["tics"] for d in dropped] == [["opener"], ["ai_disclaimer"]] and len(kept) == 2, dropped
    print(f"screen: kept {len(kept)}, dropped {len(dropped)} ({', '.join(t for d in dropped for t in d['tics'])}); "
          "'Not certainly' mid-sentence is kept")

    # ---- character pairs, with stand-ins for the model calls (the scene's fossil example) ----
    answers = {"I just found a fossil on the beach.": [
        "Nice. Fossils are common on some beaches.",
        "What a find! A shell or a tooth? Which beach was it?",
        "You should report it to a museum."]}
    scores = {0: 2, 1: 9, 2: 4}
    it = {"i": 0}
    def sample(x):
        y = answers[x][it["i"] % 3]; it["i"] += 1; return y
    pairs = character_pairs(["curiosity"], lambda t: list(answers), sample,
                            lambda x, y, t: scores[answers[x].index(y)])
    assert len(pairs) == 1 and pairs[0]["chosen"][0]["content"].startswith("What a find") and pairs[0]["margin"] == 7
    print(f"character_pairs: 1 pair, chosen = answer 2 (score 9), rejected = answer 1 (score 2), margin {pairs[0]['margin']}")

    # ---- persona vector: two routes ----
    B, T, d = 4, 6, 8
    hp, hn = torch.randn(B, T, d), torch.randn(B, T, d)
    mp = (torch.arange(T) >= 2).float().expand(B, T)          # prompt = first 2 tokens, response = last 4
    mn = (torch.arange(T) >= 3).float().expand(B, T)
    v = persona_vector(hp, mp, hn, mn)
    loop = sum(hp[b, 2:].mean(0) for b in range(B)) / B - sum(hn[b, 3:].mean(0) for b in range(B)) / B
    err = float((v - loop).abs().max())
    assert err < 1e-6
    print(f"persona_vector: masked mean matches an explicit loop over response tokens, max diff {err:.1e}")

    # ---- steering hook on a stand-in decoder layer ----
    class Layer(torch.nn.Module):
        def forward(self, h):
            return (h * 2.0, None)                            # returns a tuple, as HF decoder layers do
    layer, h = Layer(), torch.randn(3, d)
    handle = add_steering(layer, v, alpha=1.5)
    out = layer(h)[0]
    handle.remove()
    assert torch.allclose(out, 2 * h + 1.5 * v) and torch.allclose(layer(h)[0], 2 * h)
    proj = trait_projection(out, v)
    assert torch.allclose(proj, (out * v).sum(-1) / v.norm())
    print("steer: output = layer(h) + 1.5 v while hooked, unchanged after remove(); projection checked by hand")

    # ---- capping: the scene's numbers, and two routes on random vectors ----
    for h0, expect in ((CAP_H1, CAP_H1), (CAP_H2, torch.tensor([0.176, 1.432]))):
        h1 = cap_activations(h0, CAP_V, CAP_TAU)
        p0, p1 = float(h0 @ CAP_V), float(h1 @ CAP_V)
        assert torch.allclose(h1, expect, atol=1e-6), h1
        print(f"cap: h = ({h0[0]:.2f}, {h0[1]:.2f})  p = {p0:.2f}  ->  h' = ({h1[0]:.3f}, {h1[1]:.3f})  p' = {p1:.2f}")
    u = F.normalize(torch.randn(16), dim=0)
    H = torch.randn(1000, 16) * 2
    Hc = cap_activations(H, u, 0.5)
    p = H @ u
    route2 = H - p[:, None] * u + torch.maximum(p, torch.tensor(0.5))[:, None] * u   # rebuild with p' = max(p, tau)
    err = float((Hc - route2).abs().max())
    perp = float(((Hc - H) - ((Hc - H) @ u)[:, None] * u).abs().max())
    assert err < 1e-5 and perp < 1e-5 and float((Hc @ u).min()) >= 0.5 - 1e-5
    tau = calibrate_tau(H, u)
    assert abs(float((H @ u < tau).float().mean()) - 0.25) < 0.01
    print(f"cap: equals 'replace p by max(p, tau)' to {err:.1e}; nothing moves off the axis ({perp:.1e}); "
          f"calibrate_tau leaves {100 * float((H @ u < tau).float().mean()):.1f}% of tokens below tau")

    # ---- assistant axis on planted data ----
    d2, K = 32, 24
    planted = F.normalize(torch.randn(d2), dim=0)
    t = torch.linspace(-3, 3, K)
    roles = t[:, None] * planted + 0.3 * torch.randn(K, d2)
    assistant = 4.0 * planted + 0.3 * torch.randn(50, d2)
    unit, pcs, cos = assistant_axis(assistant, roles)
    assert float(cos) > 0.95
    print(f"assistant_axis: roles spread along a planted direction; |cos(axis, PC1)| = {float(cos):.3f}")

    # ---- persona subnetwork: the scene's matrix ----
    expect = {"pessimist": [[0, 2, 5], [0, 2, 4], [0, 2, 5]], "optimist": [[1, 3, 5], [1, 2, 3], [1, 3, 5]]}
    for name, A in MASK_A.items():
        x = A * torch.where(torch.arange(10)[:, None] % 2 == 0, 1.0, -1.0)   # inputs whose mean |x| is A
        M = persona_mask(MASK_W, x, k=3)
        kept_cols = [sorted(torch.nonzero(row).flatten().tolist()) for row in M]
        assert kept_cols == expect[name], (name, kept_cols)
        S = MASK_W.abs() * A
        print(f"persona_mask {name:9s}: kept columns per row {kept_cols}; first-row scores {[round(float(s), 3) for s in S[0]]}")

    # ---- spec adherence ----
    res = spec_adherence(SPEC)
    assert abs(res["not sycophantic"][0] - 0.62) < 1e-9 and abs(res["not sycophantic"][1] - math.sqrt(0.62 * 0.38 / 50)) < 1e-12
    print("spec_adherence: " + "; ".join(f"{c} {p:.2f} +- {s:.3f}" for c, (p, s) in res.items()))
    print("all checks passed")


if __name__ == "__main__":
    main()
