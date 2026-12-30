#!/usr/bin/env python3
"""Xiao & Zhu, Sections 4.1-4.3 (instruction alignment and RLHF): every derived number on the ch04a page.

    uv run --no-project --with numpy --with torch python books/xiao-zhu-foundations-llm/checks/ch04a_identities.py \
        | tee books/xiao-zhu-foundations-llm/data/ch04a-identities-2026-11-29.txt

Writes data/ch04a-identities.json; checks/ch04a_data.py merges it with the RLHF run into assets/ch04a-data.js.
Deterministic (fixed seeds), float64, runs in a few seconds on a laptop.

Each block checks one equation of the book by a second route and prints the residual. An assertion
fails the script when a residual is larger than rounding error, or when a claimed difference is absent.

  A  (4.3), (4.5) = (4.6): one masked pass over a whole conversation equals K separate passes.
  B  (4.20)-(4.31): every policy-gradient estimator of the chapter, by exact enumeration of a token MDP.
     Same mean (the true gradient), different variance.
  C  (4.46)-(4.48) and (4.45): importance sampling, its variance as the policy moves, and the surrogate's gradient.
  D  (4.49)-(4.50): the book's Clip against the PPO paper's min(rA, clip(r)A).
  E  (4.51)-(4.56): what the gradient of the penalty is, written as a loss, as a reward, and as GRPO's k3.
"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
HERE = Path(__file__).resolve().parent.parent
R = {"meta": {"torch": torch.__version__, "numpy": np.__version__, "python": sys.version.split()[0], "date": "2026-11-29"}}


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------------------------- A
def block_a():
    log("\n== A. Supervised fine-tuning on a conversation: (4.3), (4.5) = (4.6)")
    torch.manual_seed(0)
    Vsz, d = 24, 32

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(Vsz, d)
            self.pos = torch.nn.Embedding(64, d)
            layer = torch.nn.TransformerEncoderLayer(d, 4, 64, dropout=0.0, batch_first=True, norm_first=True)
            self.body = torch.nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.out = torch.nn.Linear(d, Vsz)

        def forward(self, ids):                        # ids: (1, L) -> log-probs (1, L, V)
            L = ids.shape[1]
            mask = torch.triu(torch.full((L, L), float("-inf")), 1)
            h = self.body(self.emb(ids) + self.pos(torch.arange(L)), mask=mask, is_causal=True)
            return torch.log_softmax(self.out(h), -1)

    m = Tiny().eval()
    g = torch.Generator().manual_seed(1)
    user = [torch.randint(2, Vsz, (n,), generator=g) for n in (4, 3, 5)]
    bot = [torch.randint(2, Vsz, (n,), generator=g) for n in (3, 4, 2)]
    K = len(user)
    BOS = torch.tensor([0])

    def seq_logprob(ids, lo, hi):                      # sum of log Pr(ids[i] | ids[<i]) for lo <= i < hi
        lp = m(ids[None])[0]
        return sum(float(lp[i - 1, ids[i]]) for i in range(lo, hi))

    with torch.no_grad():
        # one pass, loss mask on the responses only (4.6)
        parts, mask = [BOS], [0]
        for u, b in zip(user, bot):
            parts += [u, b]
            mask += [0] * len(u) + [1] * len(b)
        full = torch.cat(parts)
        lp = m(full[None])[0]
        one_pass = sum(float(lp[i - 1, full[i]]) for i in range(1, len(full)) if mask[i])
        all_tokens = sum(float(lp[i - 1, full[i]]) for i in range(1, len(full)))
        # K passes, one per round, each with its growing history (4.5)
        k_pass, tokens_k = 0.0, 0
        hist = BOS
        for u, b in zip(user, bot):
            hist = torch.cat([hist, u])
            ids = torch.cat([hist, b])
            k_pass += seq_logprob(ids, len(hist), len(ids))
            tokens_k += len(ids)
            hist = ids
        # (4.3): log Pr(seq) = log Pr(x) + log Pr(y | x) on the first round alone
        x1 = torch.cat([BOS, user[0]]); s1 = torch.cat([x1, bot[0]])
        lhs = seq_logprob(s1, 1, len(s1))
        rhs = seq_logprob(x1, 1, len(x1)) + seq_logprob(s1, len(x1), len(s1))
    res = abs(one_pass - k_pass)
    log(f"  conversation: K = {K} rounds, user turns {[len(u) for u in user]}, responses {[len(b) for b in bot]}, {len(full)} tokens with <s>")
    log(f"  (4.6) one pass, responses only : {one_pass:.12f}")
    log(f"  (4.5) {K} separate passes        : {k_pass:.12f}    |difference| = {res:.1e}")
    log(f"  for comparison, every token     : {all_tokens:.6f} (what plain language-model training would use)")
    log(f"  tokens processed: one pass {len(full)}, separate passes {tokens_k} ({tokens_k / len(full):.2f}x)")
    log(f"  (4.3) log Pr(seq) = {lhs:.12f};  log Pr(x) + log Pr(y|x) = {rhs:.12f};  |difference| = {abs(lhs - rhs):.1e}")
    assert res < 1e-10 and abs(lhs - rhs) < 1e-10
    R["sft"] = {"one_pass": one_pass, "k_pass": k_pass, "residual": res, "all_tokens": all_tokens, "tokens_one": len(full),
                "tokens_k": tokens_k, "chain_residual": abs(lhs - rhs), "K": K}


# ----------------------------------------------------------------------------------------------- B
# A token MDP small enough to enumerate: vocabulary of 3 tokens, responses of T = 3 tokens, a policy that
# conditions on the whole prefix (13 states x 3 logits). The state is the prefix, the action the next token;
# the next state is the prefix plus the token, so the dynamics are deterministic, as for an LLM.
VOC, T = 3, 3
STATES = [()] + [p for t in range(1, T) for p in itertools.product(range(VOC), repeat=t)]
SIDX = {s: i for i, s in enumerate(STATES)}
TRAJ = list(itertools.product(range(VOC), repeat=T))


def logpi(theta):                                      # (states, VOC)
    return torch.log_softmax(theta, -1)


def traj_logprob(theta):                               # (27,) log Pr_theta(tau), and per-step log pi (27, T)
    lp = logpi(theta)
    steps = torch.stack([torch.stack([lp[SIDX[tau[:t]], tau[t]] for t in range(T)]) for tau in TRAJ])
    return steps.sum(1), steps


def values(theta, r):                                  # V(s) for every state, by backward recursion (gamma = 1)
    pi = torch.softmax(theta, -1)
    V = {}
    for s in sorted(STATES, key=len, reverse=True):
        nxt = torch.tensor([V.get(s + (a,), 0.0) if len(s) + 1 < T else 0.0 for a in range(VOC)])
        V[s] = float((pi[SIDX[s]] * (r[SIDX[s]] + nxt)).sum())
    return V


def block_b():
    log("\n== B. Policy-gradient estimators (4.20)-(4.31), exact enumeration over all 27 responses")
    g = torch.Generator().manual_seed(4)
    theta = torch.randn(len(STATES), VOC, generator=g)
    out = {}
    for case in ("dense", "sparse"):
        # rewards r(s, a): dense = every token rewarded; sparse = only the last token, as in RLHF (book p. 176).
        r = torch.randn(len(STATES), VOC, generator=g) + 2.0          # mostly positive, as in the book's example
        if case == "sparse":
            r[[i for i, s in enumerate(STATES) if len(s) < T - 1]] = 0.0
        rew = torch.stack([torch.stack([r[SIDX[tau[:t]], tau[t]] for t in range(T)]) for tau in TRAJ])   # (27, T)
        R_tau = rew.sum(1)
        th = theta.clone().requires_grad_(True)
        logp, _ = traj_logprob(th)
        J = (logp.exp() * R_tau).sum()
        (grad_true,) = torch.autograd.grad(J, th)
        V = values(theta, r)
        pi = torch.softmax(theta, -1)

        def score(tau, t):                             # d/dtheta log pi(a_t | s_t): one-hot(s) x (e_a - pi(s))
            gsc = torch.zeros_like(theta)
            s = SIDX[tau[:t]]
            gsc[s] = -pi[s]
            gsc[s, tau[t]] += 1.0
            return gsc

        Jv = float(J.detach())
        ests = {
            "R": lambda i, tau, t: float(R_tau[i]),                                      # (4.24)
            "R_minus_b": lambda i, tau, t: float(R_tau[i]) - Jv,                        # (4.25), b = E[R]
            "to_go": lambda i, tau, t: float(rew[i, t:].sum()),                         # (4.26)
            "to_go_minus_V": lambda i, tau, t: float(rew[i, t:].sum()) - V[tau[:t]],    # (4.27)-(4.28)
            "td": lambda i, tau, t: float(rew[i, t]) + (V[tau[:t + 1]] if t + 1 < T else 0.0) - V[tau[:t]],   # (4.30)
        }
        p = logp.detach().exp()
        res = {}
        for name, w in ests.items():
            gs = torch.stack([sum(score(tau, t) * w(i, tau, t) for t in range(T)) for i, tau in enumerate(TRAJ)])
            mean = (p[:, None, None] * gs).sum(0)
            var = float((p * (gs ** 2).sum((1, 2))).sum() - (mean ** 2).sum())
            err = float((mean - grad_true).abs().max())
            res[name] = {"bias": err, "var": var}
        base = res["R"]["var"]
        log(f"  {case} rewards: J = {Jv:.4f}, |grad J| = {float(grad_true.norm()):.4f}")
        for name, v in res.items():
            log(f"    {name:14s} max |E[estimate] - grad J| = {v['bias']:.1e}   variance {v['var']:8.4f}   ({v['var'] / base:.3f} of plain R)")
            assert v["bias"] < 1e-12
        out[case] = res
    # Q(s, a) = r(s, a) + V(s'): the next state is known once the token is chosen, so (4.30) is exact for an LLM
    # given the true V; the book's "can be defined as" is an identity here, not an approximation.
    assert out["dense"]["to_go_minus_V"]["var"] < out["dense"]["R"]["var"]
    R["pg"] = out


# ----------------------------------------------------------------------------------------------- C
def block_c():
    log("\n== C. Importance sampling (4.45)-(4.48)")
    g = torch.Generator().manual_seed(7)
    th_ref = torch.randn(len(STATES), VOC, generator=g)
    direction = torch.randn(len(STATES), VOC, generator=g)
    r = torch.randn(len(STATES), VOC, generator=g)
    r[[i for i, s in enumerate(STATES) if len(s) < T - 1]] = 0.0
    R_tau = torch.stack([r[SIDX[tau[:T - 1]], tau[T - 1]] for tau in TRAJ])
    lref, _ = traj_logprob(th_ref)
    pref = lref.exp()
    # (4.46) = (4.47) away from the reference
    th = th_ref + 0.8 * direction
    lth, _ = traj_logprob(th)
    J46 = float((lth.exp() * R_tau).sum())
    J47 = float((pref * (lth - lref).exp() * R_tau).sum())
    log(f"  (4.46) J = {J46:.12f}   (4.47) = {J47:.12f}   |difference| = {abs(J46 - J47):.1e}")
    assert abs(J46 - J47) < 1e-12
    # (4.48): gradient of the surrogate at theta = theta_ref is the policy gradient
    t1 = th_ref.clone().requires_grad_(True)
    l1, steps1 = traj_logprob(t1)
    (gJ,) = torch.autograd.grad((l1.exp() * R_tau).sum(), t1)
    t2 = th_ref.clone().requires_grad_(True)
    l2, steps2 = traj_logprob(t2)
    (gS,) = torch.autograd.grad((pref * (l2 - lref).exp() * R_tau).sum(), t2)
    e48 = float((gJ - gS).abs().max())
    # (4.45): the per-token ratio sum_t ratio_t A_t, with A_t = reward-to-go - V(s_t), has the same gradient at theta_ref
    V = values(th_ref, r)
    A = torch.tensor([[float(R_tau[i]) - V[tau[:t]] for t in range(T)] for i, tau in enumerate(TRAJ)])   # sparse: to-go = R
    t3 = th_ref.clone().requires_grad_(True)
    _, steps3 = traj_logprob(t3)
    _, sref = traj_logprob(th_ref)
    U = ((steps3 - sref).exp() * A).sum(1)
    (gU,) = torch.autograd.grad((pref * U).sum(), t3)
    e45 = float((gJ - gU).abs().max())
    log(f"  (4.48) |grad of surrogate at theta_ref - grad J| = {e48:.1e};  per-token ratio (4.45) with A = to-go - V: {e45:.1e}")
    assert e48 < 1e-12 and e45 < 1e-12
    # how good is one importance-weighted sample as the policy moves away? Exact, no sampling.
    curve = []
    for s in np.linspace(0, 2.5, 26):
        th = th_ref + float(s) * direction
        lth, _ = traj_logprob(th)
        p = lth.exp()
        w = (lth - lref).exp()
        kl = float((p * (lth - lref)).sum())
        ess = float(1.0 / (pref * w ** 2).sum())                         # effective sample size per sample
        J = float((p * R_tau).sum())
        var_on = float((p * R_tau ** 2).sum()) - J ** 2                  # one on-policy sample
        var_is = float((pref * (w * R_tau) ** 2).sum()) - J ** 2         # one sample from the reference, reweighted
        curve.append({"s": round(float(s), 3), "kl": kl, "ess": ess, "max_w": float(w.max()), "var_on": var_on, "var_is": var_is})
    for c in curve[::5]:
        log(f"    step {c['s']:.1f}: KL(pi||ref) = {c['kl']:.3f}  ESS fraction = {c['ess']:.3f}  largest weight = {c['max_w']:7.2f}  "
            f"variance on-policy {c['var_on']:.3f}, reweighted {c['var_is']:.3f}")
    R["is"] = {"j46": J46, "j47": J47, "e48": e48, "e45": e45, "curve": curve}


# ----------------------------------------------------------------------------------------------- D
def block_d():
    log("\n== D. Clipping: the book's (4.50) against Schulman et al. (2017)")
    eps = 0.2
    rs = np.round(np.linspace(0.4, 1.6, 13), 3)

    def book(r, A):                                    # min(ratio, bound(ratio)) * A
        return min(r, min(max(r, 1 - eps), 1 + eps)) * A

    def ppo(r, A):                                     # min(ratio * A, bound(ratio) * A)
        return min(r * A, min(max(r, 1 - eps), 1 + eps) * A)

    def slope(f, r, A, h=1e-6):
        return (f(r + h, A) - f(r - h, A)) / (2 * h)

    rows = []
    for A in (1.0, -1.0):
        for r in rs:
            rows.append({"A": A, "r": float(r), "book": book(r, A), "ppo": ppo(r, A),
                         "dbook": round(slope(book, r, A), 6), "dppo": round(slope(ppo, r, A), 6)})
    for A in (1.0, -1.0):
        log(f"  A = {A:+.0f}:   ratio   book   d/dr   |   PPO   d/dr")
        for x in [x for x in rows if x["A"] == A and x["r"] in (0.5, 0.7, 1.0, 1.3, 1.5)]:
            log(f"           {x['r']:.2f}  {x['book']:+.2f}  {x['dbook']:+.0f}    |  {x['ppo']:+.2f}  {x['dppo']:+.0f}")
    same_pos = all(abs(x["book"] - x["ppo"]) < 1e-12 for x in rows if x["A"] > 0)
    differ = [x["r"] for x in rows if x["A"] < 0 and abs(x["book"] - x["ppo"]) > 1e-12]
    log(f"  A > 0: identical everywhere: {same_pos}.   A < 0: they differ at ratios {differ}, i.e. outside [{1 - eps}, {1 + eps}]")
    assert same_pos and min(differ) < 1 - eps and max(differ) > 1 + eps and all(not (1 - eps <= r <= 1 + eps) for r in differ)
    R["clip"] = {"eps": eps, "rows": rows}


# ----------------------------------------------------------------------------------------------- E
def block_e():
    log("\n== E. The penalty (4.51)-(4.56): what its gradient is")
    g = torch.Generator().manual_seed(11)
    th0 = torch.randn(len(STATES), VOC, generator=g)
    th_ref = th0 + 0.7 * torch.randn(len(STATES), VOC, generator=g)
    _, sref = traj_logprob(th_ref)
    lref = sref.sum(1)
    th = th0.clone().requires_grad_(True)
    lth, steps = traj_logprob(th)
    p = lth.detach().exp()
    kl = (lth.exp() * (lth - lref)).sum()                           # KL(pi_theta || pi_ref), exact
    (g_kl,) = torch.autograd.grad(kl, th, retain_graph=True)
    # 1. the book's penalty written as a loss term and differentiated: E_{y ~ pi}[ grad (log pi_theta(y) - log pi_ref(y)) ]
    (g_loss,) = torch.autograd.grad((p * (lth - lref)).sum(), th, retain_graph=True)
    # 2. the same quantity used as a (detached) reward, sequence level: E[ (log pi - log pi_ref) * grad log pi(y) ]
    (g_rew,) = torch.autograd.grad((p * (lth - lref).detach() * lth).sum(), th, retain_graph=True)
    # 3. per-token KL in the reward with reward-to-go (what RLHF code does): sum_t grad log pi_t * sum_{k>=t} kl_k
    kl_tok = (steps - sref).detach()
    togo = kl_tok.flip(1).cumsum(1).flip(1)
    (g_tok,) = torch.autograd.grad((p[:, None] * togo * steps).sum(), th, retain_graph=True)
    # 4. GRPO's k3 = ratio - log ratio - 1 with ratio = pi_ref / pi_theta, per token, in the loss
    k3 = ((sref - steps).exp() - (sref - steps) - 1).sum(1)
    (g_k3,) = torch.autograd.grad((p * k3).sum(), th, retain_graph=True)
    # what k3's gradient is: grad KL(pi_ref || pi_theta) taken per state, weighted by the policy's own state visits
    lp = logpi(th)
    pref_s = torch.softmax(th_ref, -1)
    visit = torch.zeros(len(STATES))
    for i, tau in enumerate(TRAJ):
        for t in range(T):
            visit[SIDX[tau[:t]]] += p[i]
    kl_rev = (visit[:, None] * pref_s * (torch.log(pref_s) - lp)).sum()
    (g_rev,) = torch.autograd.grad(kl_rev, th)
    n = lambda x: float(x.abs().max())
    log(f"  |grad KL(pi||ref)|max = {n(g_kl):.4f}")
    log(f"  1. penalty as a loss term (4.56), differentiated:  |E grad|max = {n(g_loss):.1e}  -> zero: it does not depend on pi_ref at all")
    log(f"  2. sequence penalty as a reward (score function):   |E grad - grad KL|max = {n(g_rew - g_kl):.1e}")
    log(f"  3. per-token penalty in the reward, reward-to-go:   |E grad - grad KL|max = {n(g_tok - g_kl):.1e}")
    log(f"  4. GRPO k3 in the loss: |E grad - grad KL|max = {n(g_k3 - g_kl):.3f};  |E grad - grad of visit-weighted KL(ref||pi)|max = {n(g_k3 - g_rev):.1e}")
    cos = float((g_k3 * g_kl).sum() / (g_k3.norm() * g_kl.norm()))
    log(f"     cosine between k3's gradient and grad KL(pi||ref): {cos:.3f} (pulls toward the reference, by a different divergence)")
    assert n(g_loss) < 1e-12 and n(g_rew - g_kl) < 1e-12 and n(g_tok - g_kl) < 1e-12 and n(g_k3 - g_rev) < 1e-12 and n(g_kl) > 0.05
    R["kl"] = {"grad_kl": n(g_kl), "loss": n(g_loss), "reward_seq": n(g_rew - g_kl), "reward_tok": n(g_tok - g_kl),
               "k3_vs_kl": n(g_k3 - g_kl), "k3_vs_rev": n(g_k3 - g_rev), "k3_cos": cos}


if __name__ == "__main__":
    log("# ch04a identities (Xiao & Zhu, 4.1-4.3), torch", torch.__version__, "float64, 2026-11-29")
    block_a()
    block_b()
    block_c()
    block_d()
    block_e()
    (HERE / "data" / "ch04a-identities.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    log("\nwrote data/ch04a-identities.json")
