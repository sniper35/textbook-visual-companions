#!/usr/bin/env python3
"""Chapter 7 (Reasoning and inference-time scaling) implementation examples: the code shown on the page, runnable.

    python3 books/lambert-rlhf/code/ch07_examples.py          # verifiers, filters, voting + self-test
    uv run --no-project --with numpy --with torch python books/lambert-rlhf/code/ch07_examples.py   # also the PyTorch loss

The page's listings are the regions marked `# [region: name]` below, copied in by tools/listings.py.
checks/ch07_rollouts.py imports extract_answer and math_reward from this file, so the verifier
measured against 131,900 real rollouts on the page is this one.
"""
import math
import re
import subprocess
import sys
import tempfile
from collections import Counter

import numpy as np


# [region: extract]
def last_boxed(text):
    r"""Contents of the last \boxed{...}, braces matched, so \boxed{\frac{1}{2}} works."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i, depth = start + len("\\boxed{"), 1
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j]
    return None                                      # unbalanced: the box was never closed


NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
RULES = {                                            # pattern -> the answer it captures
    "tag": re.compile(r"<answer>(.*?)</answer>", re.S),
    "hash": re.compile(r"####\s*([^\n]+)"),
    "answer_is": re.compile(r"[Tt]he (?:final )?answer is:?\s*([^\n]+)"),
}


def extract_answer(completion, rule="flexible"):
    """The final answer a completion commits to, or None. Reads only what follows </think>."""
    if "<think>" in completion and "</think>" not in completion:
        return None                                  # still thinking when the token budget ran out
    tail = completion.split("</think>")[-1]
    if rule == "boxed":
        return last_boxed(tail)
    if rule in RULES:
        hits = RULES[rule].findall(tail)
        return hits[-1].strip() if hits else None
    if rule == "last_number":
        hits = NUMBER.findall(tail)
        return hits[-1] if hits else None
    for r in ("boxed", "tag", "hash", "answer_is", "last_number"):   # "flexible": first rule that finds a number
        found = extract_answer(completion, r)
        if found is not None and NUMBER.search(found):              # skips "#### <number>" copied from the prompt
            return found
    return None
# [end]


# [region: math_reward]
def to_number(s):
    """'$1,000.00' -> 1000.0; '\\frac{1}{2}' -> 0.5; anything else unparseable -> None."""
    if s is None:
        return None
    s = s.replace("$", "").replace(",", "").replace("\\%", "").replace("%", "").strip().rstrip(".")
    frac = re.fullmatch(r"\\d?frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if frac:
        return int(frac.group(1)) / int(frac.group(2))
    hits = NUMBER.findall(s)
    return float(hits[-1]) if hits else None


def math_reward(completion, gold, rule="flexible"):
    """RLVR's verifier for maths: 1.0 if the extracted answer equals the reference, else 0.0."""
    pred, ref = to_number(extract_answer(completion, rule)), to_number(gold)
    if pred is None or ref is None:
        return 0.0                                   # no answer found counts as wrong
    return float(math.isclose(pred, ref, rel_tol=1e-9, abs_tol=1e-9))
# [end]


# [region: code_reward]
def code_reward(solution, tests, partial=False, timeout=2.0):
    """Run each assert against the model's code in a fresh interpreter. Never exec() it in-process."""
    passed = 0
    for test in tests:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(solution + "\n\n" + test + "\n")
        try:
            run = subprocess.run([sys.executable, "-I", f.name], capture_output=True, timeout=timeout)
            passed += run.returncode == 0
        except subprocess.TimeoutExpired:            # an infinite loop is a failure, not a hang
            pass
    if partial:
        return passed / len(tests)                   # partial credit: fraction of tests passed
    return float(passed == len(tests))               # gating: all tests or nothing
# [end]


# [region: shaping]
THINK_FORMAT = re.compile(r"^<think>.+?</think>\s*\S", re.S)


def format_reward(completion):
    """1.0 if the completion opens with a closed <think>...</think> block and then answers."""
    return float(bool(THINK_FORMAT.match(completion.lstrip())))


def language_consistency(cot, is_target=lambda w: w.isascii()):
    """Share of the chain of thought's words written in the target language (crudely: ASCII = English)."""
    words = cot.split()
    return sum(map(is_target, words)) / max(len(words), 1)


def overlong_penalty(n_tokens, max_len=20480, cache=4096):
    """DAPO's soft overlong punishment: 0 up to max_len - cache, then a ramp down to -1 at max_len."""
    if n_tokens <= max_len - cache:
        return 0.0
    if n_tokens <= max_len:
        return (max_len - cache - n_tokens) / cache
    return -1.0


def kimi_length_reward(lengths, correct):
    """Kimi 1.5: within one group, shorter is better; a wrong answer can only lose from length."""
    lo, hi = min(lengths), max(lengths)
    lam = [0.5 - (n - lo) / (hi - lo) if hi > lo else 0.0 for n in lengths]
    return [l if c else min(0.0, l) for l, c in zip(lam, correct)]
# [end]


# [region: filters]
def difficulty_filter(pass_rates, low=0.2, high=0.8):
    """Offline: keep prompts the starting model solves sometimes. pass_rates from N samples each."""
    return [i for i, p in enumerate(pass_rates) if low <= p <= high]


def dynamic_sampling(rewards, G):
    """Online (DAPO): drop groups whose G rewards are all equal; their advantages are all zero."""
    groups = np.asarray(rewards, dtype=float).reshape(-1, G)        # (B, G)
    keep = groups.std(axis=1) > 0                                   # (B,)
    return np.flatnonzero(keep)


def p_no_signal(p, G):
    """Chance that G independent samples at pass rate p all agree: p^G + (1-p)^G."""
    return p ** G + (1 - p) ** G
# [end]


# [region: voting]
def majority_vote(answers, rng=None):
    """Parallel test-time scaling, the naive form: the most common extracted answer wins."""
    votes = Counter(a for a in answers if a is not None)
    if not votes:
        return None
    top = max(votes.values())
    tied = sorted(a for a, n in votes.items() if n == top)
    return tied[0] if rng is None else tied[rng.integers(len(tied))]


def pass_at_k(n, c, k):
    """Unbiased pass@k from n samples with c correct (Chen et al., 2021): 1 - C(n-c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)
# [end]


def torch_examples():
    import torch

    # [region: advantages]
    def grpo_advantages(rewards, num_generations, scale="group", eps=1e-4):
        """rewards: (B*G,) -> advantages: (B*G,). Subtract the group mean; then divide by a std or not."""
        grouped = rewards.view(-1, num_generations)                       # (B, G)
        centred = (grouped - grouped.mean(dim=1, keepdim=True)).view(-1)  # (B*G,)
        if scale == "group":                                              # GRPO as published
            std = grouped.std(dim=1).repeat_interleave(num_generations)   # (B*G,)
        elif scale == "batch":                                            # one std for the whole batch
            std = centred.std()
        else:                                                             # "none": Dr. GRPO
            return centred
        return centred / (std + eps)
    # [end]

    # [region: loss]
    def grpo_loss(new_per_token_logps, per_token_logps, advantages, completion_mask,
                  eps_low=0.2, eps_high=0.28, norm="token"):
        """GRPO-style loss with the reasoning-era changes: no KL term, a higher upper clip, token averaging."""
        ratio = torch.exp(new_per_token_logps - per_token_logps)          # (B*G, L)
        adv = advantages.unsqueeze(1)                                     # (B*G, 1)
        pg_losses1 = -adv * ratio                                         # (B*G, L)
        pg_losses2 = -adv * torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
        per_token_loss = torch.max(pg_losses1, pg_losses2)                # no + beta * per_token_kl
        masked = per_token_loss * completion_mask
        if norm == "sequence":                                            # each completion weighs the same
            return (masked.sum(dim=1) / completion_mask.sum(dim=1)).mean()
        return masked.sum() / completion_mask.sum()                       # each token weighs the same
    # [end]

    out = {}
    # Advantages for two groups of four: one prompt solved once, one solved twice.
    rewards = torch.tensor([1., 0., 0., 0., 1., 1., 0., 0.])
    for scale in ("group", "batch", "none"):
        out[scale] = [round(v, 4) for v in grpo_advantages(rewards, 4, scale).tolist()]
    # By hand. Group stds (sample, n-1): [1,0,0,0] -> 0.5, [1,1,0,0] -> 0.5774.
    assert abs(out["group"][0] - 0.75 / (0.5 + 1e-4)) < 1e-4 and abs(out["group"][4] - 0.5 / (0.57735 + 1e-4)) < 1e-4
    assert out["none"] == [0.75, -0.25, -0.25, -0.25, 0.5, 0.5, -0.5, -0.5], out["none"]
    # Batch std of the eight centred values: sqrt(1.75 / 7) = 0.5, so "batch" is "none" doubled.
    assert all(abs(b - 2 * n / (1 + 2e-4)) < 1e-3 for b, n in zip(out["batch"], out["none"])), out["batch"]

    # Token against sequence averaging: completions of 2 and 4 tokens, at ratio 1, advantages +1 and -1.
    logp = torch.zeros(2, 4, requires_grad=True)
    mask = torch.tensor([[1., 1., 0., 0.], [1., 1., 1., 1.]])
    adv = torch.tensor([1., -1.])
    grads = {}
    for norm in ("token", "sequence"):
        if logp.grad is not None:
            logp.grad = None
        grpo_loss(logp, logp.detach(), adv, mask, norm=norm).backward()
        grads[norm] = [round(v, 4) for v in logp.grad[:, 0].tolist()]
    # token: every token weighs 1/6; sequence: 1/(2*2) for the short one, 1/(2*4) for the long one
    assert grads["token"] == [round(-1 / 6, 4), round(1 / 6, 4)], grads
    assert grads["sequence"] == [-0.25, 0.125], grads
    out["grad_first_token"] = grads

    # The higher clip: a token whose ratio has reached 1.25 with a positive advantage.
    lp_new = torch.tensor([[math.log(1.25)]], requires_grad=True)
    clip_grad = {}
    for hi in (0.2, 0.28):
        lp_new.grad = None
        grpo_loss(lp_new, torch.zeros(1, 1), torch.tensor([1.0]), torch.ones(1, 1), eps_high=hi).backward()
        clip_grad[str(hi)] = round(lp_new.grad.item(), 4)
    assert clip_grad["0.2"] == 0.0 and clip_grad["0.28"] == -1.25, clip_grad
    out["clip_grad"] = clip_grad
    return out


FIB_OK = """def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)"""
FIB_BUG = """def fib(n):
    if n <= 1:
        return 1
    return fib(n - 1) + fib(n - 2)"""
FIB_HANG = """def fib(n):
    while True:
        pass"""
FIB_TESTS = ["assert fib(0) == 0", "assert fib(1) == 1", "assert fib(10) == 55"]
PRIMES = ("The prime numbers less than 20 are 2, 3, 5, 7, 11, 13, 17, and 19. Adding them: 2 + 3 = 5, "
          "then 5 + 5 = 10, then 10 + 7 = 17, then 17 + 11 = 28, then 28 + 13 = 41, then 41 + 17 = 58, "
          "and finally 58 + 19 = 77. The answer is \\boxed{77}.")


def main():
    lines = []
    say = lambda *a: (print(*a), lines.append(" ".join(map(str, a))))

    # The book's two verification examples (p. 102), checked by hand first.
    assert sum(p for p in range(2, 20) if all(p % d for d in range(2, p))) == 77
    say("primes < 20 sum to", 77, "; reward", math_reward(PRIMES, "77"))
    assert math_reward(PRIMES, "77") == 1.0
    cases = [("... so she makes \\boxed{\\frac{1}{2}} of it", "0.5", 1.0),
             ("<think>maybe 12?</think>\nThe answer is: $1,200.", "1200", 1.0),
             ("<think>it is 18</think>\n<<18>>", "18", 1.0),
             ("<think>it is 18</think>\n<<18>>", "18", 0.0, "hash"),
             ("<think>let me add 3 + 4 = 7 and then", "7", 0.0),
             ("I think 7, or maybe 8. #### 8", "8", 1.0),
             ("<think>...</think>\n\n260 #### <number>", "260", 1.0),
             ("<think>...</think>\n\n260 #### <number>", "260", 0.0, "hash")]
    for c in cases:
        text, gold, want = c[:3]
        rule = c[3] if len(c) > 3 else "flexible"
        got = math_reward(text, gold, rule)
        say(f"math_reward[{rule}] {text[-28:]!r:34} gold {gold:>5} -> {got}")
        assert got == want, (text, got)

    for name, src in (("correct", FIB_OK), ("off-by-one", FIB_BUG), ("infinite loop", FIB_HANG)):
        g, p = code_reward(src, FIB_TESTS, timeout=1.0), code_reward(src, FIB_TESTS, partial=True, timeout=1.0)
        say(f"code_reward fib {name:14} gated {g}  partial {p:.4f}")
    assert code_reward(FIB_OK, FIB_TESTS) == 1.0
    assert code_reward(FIB_BUG, FIB_TESTS) == 0.0 and abs(code_reward(FIB_BUG, FIB_TESTS, partial=True) - 1 / 3) < 1e-12

    assert format_reward("<think>a</think> 5") == 1.0 and format_reward("5 <think>a</think>") == 0.0
    mixed = "first add the two numbers 然后 再 乘以 three"
    say("language_consistency of a mixed chain:", round(language_consistency(mixed), 4))
    assert abs(language_consistency(mixed) - 6 / 9) < 1e-12
    for n in (10000, 16384, 18432, 20480, 25000):
        say(f"overlong_penalty({n}) = {overlong_penalty(n):.4f}")
    assert overlong_penalty(16384) == 0.0 and overlong_penalty(18432) == -0.5 and overlong_penalty(20480) == -1.0
    kl = kimi_length_reward([100, 200, 300], [True, True, False])
    say("kimi_length_reward lengths 100/200/300, correct T/T/F:", kl)
    assert kl == [0.5, 0.0, -0.5]

    assert difficulty_filter([0.0, 0.25, 0.5, 0.8, 1.0, 0.85]) == [1, 2, 3]
    kept = dynamic_sampling([1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0], G=4)
    say("dynamic_sampling keeps groups", kept.tolist())
    assert kept.tolist() == [1]
    # p_no_signal against simulation
    rng = np.random.default_rng(0)
    for p in (0.05, 0.5, 0.9):
        sim = (lambda x: np.mean((x.sum(1) == 0) | (x.sum(1) == 16)))(rng.random((200000, 16)) < p)
        say(f"P(no signal | p={p}, G=16): formula {p_no_signal(p, 16):.4f}, simulated {sim:.4f}")
        assert abs(sim - p_no_signal(p, 16)) < 0.005

    assert majority_vote(["18", "18", "9", None, "9", "18"]) == "18"
    assert majority_vote([None, None]) is None
    assert abs(pass_at_k(100, 50, 1) - 0.5) < 1e-12 and pass_at_k(100, 0, 64) == 0.0
    # pass@k against simulation without replacement
    sims = [rng.permutation(np.r_[np.ones(5), np.zeros(95)])[:16].any() for _ in range(40000)]
    say(f"pass@16 with 5 of 100 correct: formula {pass_at_k(100, 5, 16):.4f}, simulated {np.mean(sims):.4f}")
    assert abs(np.mean(sims) - pass_at_k(100, 5, 16)) < 0.01

    try:
        import torch  # noqa: F401
    except ImportError:
        say("torch not installed: skipped the PyTorch examples")
    else:
        out = torch_examples()
        for k in ("group", "batch", "none"):
            say(f"advantages[{k:5}] rewards [1,0,0,0 | 1,1,0,0] -> {out[k]}")
        say("d loss / d logp of the first token, token vs sequence averaging:", out["grad_first_token"])
        say("gradient at ratio 1.25, A = +1, eps_high 0.2 vs 0.28:", out["clip_grad"])
    say("all checks passed")
    return lines


if __name__ == "__main__":
    main()
