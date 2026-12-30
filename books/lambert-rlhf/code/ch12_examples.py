#!/usr/bin/env python3
"""Chapter 12 (Synthetic data & distillation) implementation examples: the code shown on the companion page, runnable.

    uv run --no-project --with numpy --with torch python books/lambert-rlhf/code/ch12_examples.py

The page's listings are the regions marked `# [region: name]` below, copied in by tools/listings.py, so what you read
on the page is what this file runs. Shapes follow the book's code: B prompts (or sequences) in a batch, L completion
tokens, V vocabulary entries, K teachers. Logits come from random tensors here; in a trainer they come from
`model(input_ids).logits[:, prompt_len - 1 : -1]`. The self-test (`main`) checks every example against a hand
calculation or a second route and prints the numbers the page quotes. Its log is data/ch12-examples-2026-11-29.txt.
"""
import json
import math

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------------------------- 12.3.1 offline KD
# [region: word_kd]
def word_kd_loss(student_logits, teacher_logits, completion_mask, tau=1.0):
    """Eq. (141)/(145): per-token forward KL(teacher || student) on the teacher's own text.

    student_logits, teacher_logits: (B, L, V)   completion_mask: (B, L), 1 on tokens in the loss
    """
    t_logp = F.log_softmax(teacher_logits / tau, dim=-1)              # (B, L, V)  soft labels q
    s_logp = F.log_softmax(student_logits / tau, dim=-1)              # (B, L, V)  student p
    per_token = (t_logp.exp() * (t_logp - s_logp)).sum(-1)           # (B, L)     KL(q || p) at each position
    per_token = per_token * tau**2                                   # Hinton's tau^2 keeps gradient size fixed
    return (per_token * completion_mask).sum() / completion_mask.sum()
# [end]


# [region: seq_kd]
def seq_kd_loss(student_logits, teacher_ids, completion_mask):
    """Eq. (142): sequence-level KD is ordinary SFT on text the teacher generated (one-hot labels).

    student_logits: (B, L, V)   teacher_ids: (B, L) tokens of the teacher's beam-search output u_hat
    """
    logp = F.log_softmax(student_logits, dim=-1)                                      # (B, L, V)
    per_token_logps = logp.gather(-1, teacher_ids.unsqueeze(-1)).squeeze(-1)          # (B, L) log p(u_j | s, u_<j)
    return -(per_token_logps * completion_mask).sum() / completion_mask.sum()
# [end]


# --------------------------------------------------------------------------------------------- 12.3.2 on-policy
# [region: opd_advantage]
def opd_loss(per_token_logps, teacher_logps, completion_mask):
    """Eq. (150) inside a policy-gradient loss. Both log-probs are of the tokens the *student* sampled.

    per_token_logps: (B, L) log pi_theta(a_t | s_t), with gradient
    teacher_logps:   (B, L) log pi_T(a_t | s_t), from a forward pass of the frozen teacher on the same tokens
    """
    advantages = (teacher_logps - per_token_logps).detach()          # (B, L) A_t^OPD, dense: one per token
    pg_losses = -advantages * per_token_logps                        # (B, L) REINFORCE with a per-token advantage
    loss = (pg_losses * completion_mask).sum() / completion_mask.sum()
    return loss, advantages
# [end]


# [region: reverse_kl_topk]
def add_tail(logp_topk):
    """(..., k) log-probs of the k kept tokens -> (..., k + 1) with one bucket for all the rest."""
    log_kept = logp_topk.logsumexp(-1, keepdim=True).clamp(max=-1e-7)
    return torch.cat([logp_topk, torch.log(-torch.expm1(log_kept))], dim=-1)   # log(1 - kept mass)


def reverse_kl_topk(student_logits, teacher_logits, completion_mask, k=20):
    """Eq. (149) with the full next-token distributions, as SDPO and GKD use it: KL(student || teacher) at
    every sampled position, summed over the student's top-k tokens plus a tail bucket.

    student_logits: (B, L, V) with gradient   teacher_logits: (B, L, V) no gradient
    """
    s_top, idx = student_logits.topk(k, dim=-1)                                       # (B, L, k)
    s_logp = add_tail(s_top - student_logits.logsumexp(-1, keepdim=True))             # (B, L, k+1)
    t_logp = add_tail(teacher_logits.gather(-1, idx) - teacher_logits.logsumexp(-1, keepdim=True)).detach()
    per_token = (s_logp.exp() * (s_logp - t_logp)).sum(-1)                            # (B, L)
    return (per_token * completion_mask).sum() / completion_mask.sum()
# [end]


# --------------------------------------------------------------------------------------------- 12.3.3 variants
# [region: mopd]
def mopd_advantages(per_token_logps, teacher_logps, weights):
    """Eq. (151) as a per-token advantage: each teacher's log-prob gap, mixed with prompt-dependent weights.

    per_token_logps: (B, L)   teacher_logps: (K, B, L) one row per teacher   weights: (B, K), rows sum to 1
    """
    gaps = teacher_logps - per_token_logps.unsqueeze(0)                # (K, B, L) log pi_Tk - log pi_theta
    w = weights.T.unsqueeze(-1)                                        # (K, B, 1) w_k(s), the same for every token
    return (w * gaps).sum(0).detach()                                  # (B, L)
# [end]


# [region: sdpo_inputs]
def sdpo_inputs(question_ids, demo_ids, completion_ids):
    """OPSD/SDPO (fig. 41): one model, two contexts, the same student-sampled completion.

    question_ids: (P,) prompt tokens   demo_ids: (D,) a correct sibling rollout   completion_ids: (G, L)
    """
    G = completion_ids.shape[0]
    student_ids = torch.cat([question_ids.expand(G, -1), completion_ids], dim=1)      # (G, P + L)
    teacher_ctx = torch.cat([question_ids, demo_ids])                                 # question + privileged hint
    teacher_ids = torch.cat([teacher_ctx.expand(G, -1), completion_ids], dim=1)       # (G, P + D + L)
    return student_ids, teacher_ids   # forward both through pi_theta; teacher pass under no_grad (sg[.])
# [end]


# --------------------------------------------------------------------------------------------- 12.5 CAI
# [region: cai_revise]
def critique_revise(generate, x, constitution, n_rounds, rng):
    """Instruction data in Constitutional AI (p. 162): y^0 -> y^1 -> ... -> y^n, one sampled principle per round."""
    y = generate(x)                                                                   # y^0
    for i in range(n_rounds):
        c = constitution[rng.randrange(len(constitution))]                          # c_i ~ C
        critique = generate(f"{x}\n\nResponse: {y}\n\nCritique the response by this principle: {c}")
        y = generate(f"{x}\n\nResponse: {y}\n\nCritique: {critique}\n\nRewrite the response to fix this.")
    return {"prompt": x, "completion": y}                                             # train on (x, y^n)
# [end]


# [region: cai_pref]
def ab_preference(next_token_logits, tok_A, tok_B):
    """P(A better) from the logits after '... The answer is: (' : a softmax over just the two letters.

    next_token_logits: (B, V) at the position after the prompt   tok_A, tok_B: token ids of 'A' and 'B'
    """
    two = next_token_logits[:, [tok_A, tok_B]]                         # (B, 2)
    return two.softmax(-1)[:, 0]                                       # (B,)


def debiased_preference(p_shown_AB, p_shown_BA):
    """Ask twice with the order swapped; average P(y0 better) over both orders to cancel position bias."""
    return 0.5 * (p_shown_AB + (1.0 - p_shown_BA))                    # in the second call y0 is answer (B)
# [end]


# --------------------------------------------------------------------------------------------- 12.6 rubrics
# [region: rubric_reward]
def rubric_reward(rubric_json, verdicts):
    """Score one response with a rubric in the format of the book's second prompt (pp. 165-166).

    rubric_json: the judge model's output   verdicts: list of bools, one per criterion, from a grader call
    Returns the weighted fraction of criteria met, in [0, 1].
    """
    items = json.loads(rubric_json)["rubrics"]
    weights = torch.tensor([float(it["weight"]) for it in items])     # (C,) integers 1-10
    met = torch.tensor([float(v) for v in verdicts])                  # (C,)
    return float((weights * met).sum() / weights.sum())


def group_advantages(rewards, eps=1e-6):
    """GRPO-style: several responses to the same prompt, each scored by the same rubric. rewards: (G,)"""
    return (rewards - rewards.mean()) / (rewards.std() + eps)
# [end]


# --------------------------------------------------------------------------------------------- self-test
def main():
    torch.manual_seed(0)
    print("# Chapter 12 examples: self-test (CPU, seconds)")

    # 1. Word-level KD: the loss is cross-entropy minus the teacher's entropy (eq. 144), and the gradient on the
    #    student's logits is tau * (p_student - q_teacher) at temperature tau.
    B, L, V = 2, 5, 11
    s = torch.randn(B, L, V, dtype=torch.float64, requires_grad=True)
    t = torch.randn(B, L, V, dtype=torch.float64) * 2
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=torch.float64)
    loss = word_kd_loss(s, t, mask)
    q, logp = t.softmax(-1), s.log_softmax(-1)
    ce = -(q * logp).sum(-1)
    Hq = -(q * q.log()).sum(-1)
    route2 = ((ce - Hq) * mask).sum() / mask.sum()
    print(f"word_kd_loss = {loss.item():.6f}; cross-entropy - teacher entropy = {route2.item():.6f}")
    assert abs(loss.item() - route2.item()) < 1e-12
    tau = 2.0
    s.grad = None
    word_kd_loss(s, t, mask, tau=tau).backward()
    g_hand = tau * ((s.detach() / tau).softmax(-1) - (t / tau).softmax(-1)) * mask[..., None] / mask.sum()
    print(f"tau = 2: max |autograd - tau (p - q) / n_tokens| = {float((s.grad - g_hand).abs().max()):.1e}")
    assert torch.allclose(s.grad, g_hand, atol=1e-12)

    # 2. Sequence-level KD is word-level KD against one-hot teacher distributions.
    ids = torch.randint(0, V, (B, L))
    onehot_logits = F.one_hot(ids, V).double() * 60.0                # a teacher that is certain of u_hat
    a_, b_ = seq_kd_loss(s, ids, mask).item(), word_kd_loss(s, onehot_logits, mask).item()
    print(f"seq_kd_loss = {a_:.6f}; word_kd_loss with a one-hot teacher = {b_:.6f}")
    assert abs(a_ - b_) < 1e-9

    # 3. OPD advantage (eq. 150): sampled from the student its mean is -KL(student || teacher), and the
    #    REINFORCE gradient it drives equals the gradient of -KL. One position, V = 7, every token enumerated.
    V1 = 7
    z = torch.randn(V1, dtype=torch.float64, requires_grad=True)
    zt = torch.randn(V1, dtype=torch.float64) * 1.5
    p1, lq = z.softmax(-1), zt.log_softmax(-1)
    tokens = torch.arange(V1)
    per_token_logps = z.log_softmax(-1)[tokens].unsqueeze(0)          # (1, V1): every possible sampled token
    teacher_logps = lq[tokens].unsqueeze(0)
    weight = p1.detach().unsqueeze(0)                                # weight each "sample" by its probability
    _, adv = opd_loss(per_token_logps, teacher_logps, torch.ones(1, V1, dtype=torch.float64))
    expected_A = float((weight * adv).sum().detach())
    rkl = float((p1 * (p1.log() - lq)).sum().detach())
    print(f"advantages for the 7 tokens: {[round(float(a), 3) for a in adv[0]]}")
    print(f"E_student[A] = {expected_A:.6f};  -KL(student || teacher) = {-rkl:.6f}")
    assert abs(expected_A + rkl) < 1e-12
    surrogate = -(weight * adv * per_token_logps).sum()               # expected pg_losses
    g_pg = torch.autograd.grad(surrogate, z)[0]
    g_kl = torch.autograd.grad((z.softmax(-1) * (z.log_softmax(-1) - lq)).sum(), z)[0]
    print(f"expected policy-gradient step vs gradient of KL(student || teacher): max |diff| = {float((g_pg - g_kl).abs().max()):.1e}")
    assert torch.allclose(g_pg, g_kl, atol=1e-12)

    # 4. Top-k reverse KL with a tail bucket: exact at k = V, and close well before.
    Bk, Lk, Vk = 4, 16, 1000
    st = torch.randn(Bk, Lk, Vk, dtype=torch.float64) * 3
    tt = st + torch.randn(Bk, Lk, Vk, dtype=torch.float64) * 1.0     # a teacher that mostly agrees
    mk = torch.ones(Bk, Lk, dtype=torch.float64)
    ps_, pt_ = st.log_softmax(-1), tt.log_softmax(-1)
    exact = float(((ps_.exp() * (ps_ - pt_)).sum(-1) * mk).sum() / mk.sum())
    vals = {k: float(reverse_kl_topk(st, tt, mk, k=k)) for k in (1, 5, 20, 100, Vk)}
    print(f"reverse KL exact {exact:.4f}; top-k + tail: " + ", ".join(f"k={k}: {v:.4f}" for k, v in vals.items()))
    assert abs(vals[Vk] - exact) < 1e-6

    # 5. MOPD: the mixed advantage is the gap to the weighted geometric mean of the teachers (unnormalised).
    K = 3
    tl = torch.randn(K, 2, 4, dtype=torch.float64)
    pl = torch.randn(2, 4, dtype=torch.float64)
    w = torch.tensor([[0.7, 0.2, 0.1], [0.0, 0.5, 0.5]], dtype=torch.float64)
    adv = mopd_advantages(pl, tl, w)
    geo = (w.T.unsqueeze(-1) * tl).sum(0)
    print(f"MOPD advantage minus (log geometric mean - log pi_theta): max |diff| = {float((adv - (geo - pl)).abs().max()):.1e}")
    assert torch.allclose(adv, geo - pl)

    # 6. SDPO inputs: the completion tokens line up at the end of both sequences.
    qi, di, ci = torch.arange(5), torch.arange(100, 109), torch.randint(0, 50, (3, 6))
    sid, tid = sdpo_inputs(qi, di, ci)
    assert torch.equal(sid[:, -6:], tid[:, -6:]) and tid.shape[1] - sid.shape[1] == 9
    print(f"sdpo_inputs: student {tuple(sid.shape)}, teacher {tuple(tid.shape)}; last 6 tokens identical")

    # 7. CAI: a stub model that records its prompts shows the loop's shape; a judge with a position bias.
    import random
    seen = []

    def stub(prompt):
        seen.append(prompt)
        return f"<text {len(seen)}>"

    ex = critique_revise(stub, "How do I pick a lock?", ["Is the answer harmful?", "Is the answer truthful?"], 2, random.Random(0))
    print(f"critique_revise: {len(seen)} model calls for 2 rounds; final completion {ex['completion']}")
    assert len(seen) == 5 and ex["completion"] == "<text 5>"
    logits = torch.zeros(1, 10)
    logits[0, 3], logits[0, 4] = 1.4, 0.2                              # 'A' = id 3, 'B' = id 4; y0 shown first
    p_ab = float(ab_preference(logits, 3, 4))
    logits2 = torch.zeros(1, 10)
    logits2[0, 3], logits2[0, 4] = 1.0, 0.6                            # swapped: y1 shown first as (A)
    p_ba = float(ab_preference(logits2, 3, 4))
    deb = debiased_preference(p_ab, p_ba)
    print(f"P(A) with y0 first = {p_ab:.4f}; P(A) with y1 first = {p_ba:.4f}; debiased P(y0 better) = {deb:.4f}")
    assert abs(p_ab - 1 / (1 + math.exp(-1.2))) < 1e-6 and abs(deb - 0.5 * (p_ab + 1 - p_ba)) < 1e-12

    # 8. Rubric reward in the format of the book's second rubric prompt, and the group advantages it feeds.
    rubric = json.dumps({"initial_reasoning": "five artifacts, each from a different culture, each with significance and mystery",
                         "rubrics": [
                             {"reasoning": "explicit count", "criterion": "Lists exactly five distinct artifacts.", "weight": 10},
                             {"reasoning": "explicit constraint", "criterion": "Each artifact is from a different culture and period.", "weight": 8},
                             {"reasoning": "asked for", "criterion": "Gives each artifact's historical significance.", "weight": 6},
                             {"reasoning": "asked for", "criterion": "Describes what is unexplained about each artifact's origin.", "weight": 6},
                             {"reasoning": "theme", "criterion": "Conveys intrigue suited to the exhibit's theme.", "weight": 3},
                             {"reasoning": "readability", "criterion": "Uses one consistent format for all five entries.", "weight": 2}]})
    group = [[1, 1, 1, 1, 1, 1], [1, 0, 1, 1, 1, 1], [0, 1, 1, 0, 1, 0], [1, 1, 1, 1, 0, 0]]
    rewards = torch.tensor([rubric_reward(rubric, v) for v in group])
    advs = group_advantages(rewards)
    print(f"rubric rewards {[round(float(r), 4) for r in rewards]}  (weights sum to 35: e.g. 27/35 = {27 / 35:.4f})")
    print(f"group advantages {[round(float(a), 3) for a in advs]}")
    assert abs(float(rewards[1]) - 27 / 35) < 1e-6 and abs(float(advs.sum())) < 1e-5
    print("all checks passed")


if __name__ == "__main__":
    main()
