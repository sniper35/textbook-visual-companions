"""Runnable post-training evaluation, decontamination, and hybrid chat-template examples.

Companion to Allal et al., The Smol Training Playbook (Hugging Face, Oct. 2025),
Chapter 6 (pp. 113 to 129). Runs offline on CPU using Python standard library and Jinja2.
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from typing import Sequence

from jinja2 import Environment

# [region: eval_decontam]
def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    """Exact unbiased pass@k estimator: 1 - C(n - c, k) / C(n, k) (Chen et al., 2021).

    Computes the product in float64 to avoid integer overflow for large n while staying
    exact at all boundary cases (c == 0, n - c < k, k == 1, k == n).
    """
    if n <= 0 or k <= 0 or k > n:
        raise ValueError(f"Expected 1 <= k <= n, got n={n}, k={k}")
    if c < 0 or c > n:
        raise ValueError(f"Expected 0 <= c <= n, got n={n}, c={c}")
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    # Product_{i=0}^{k-1} (n - c - i) / (n - i) = C(n - c, k) / C(n, k).
    fail_prob = 1.0
    for i in range(k):
        fail_prob *= (n - c - i) / (n - i)
    return 1.0 - fail_prob


def pass_at_k_naive(n: int, c: int, k: int) -> float:
    """Biased plug-in estimator 1 - (1 - c/n)^k (samples with replacement)."""
    if n <= 0 or k <= 0 or k > n or c < 0 or c > n:
        raise ValueError(f"Invalid arguments: n={n}, c={c}, k={k}")
    p_hat = c / n
    return 1.0 - (1.0 - p_hat) ** k


def avg_at_k_se(prompt_probs: Sequence[float], k: int) -> dict[str, float]:
    """Decompose avg@k standard error into within-problem and between-problem parts.

    Given true solve probabilities p_1, ..., p_N on N benchmark prompts sampled k times
    each (independent Bernoulli trials per prompt), returns exact conditional sampling SE,
    finite-population-free between-problem SE, and total SE.
    """
    n_prompts = len(prompt_probs)
    if n_prompts == 0 or k <= 0:
        raise ValueError("Require non-empty prompt_probs and k >= 1")
    mean_p = sum(prompt_probs) / n_prompts
    mean_pq = sum(p * (1.0 - p) for p in prompt_probs) / n_prompts
    var_within = mean_pq / (n_prompts * k)
    # Sample variance across prompts when N > 1 (captures prompt difficulty spread).
    if n_prompts > 1:
        var_p = sum((p - mean_p) ** 2 for p in prompt_probs) / (n_prompts - 1)
    else:
        var_p = 0.0
    var_between = var_p / n_prompts
    return {
        "mean_p": mean_p,
        "se_within": math.sqrt(var_within),
        "se_between": math.sqrt(var_between),
        "se_total": math.sqrt(var_within + var_between),
        "se_iid_bound": math.sqrt(mean_p * (1.0 - mean_p) / (n_prompts * k)),
    }


_PUNCT_RE = re.compile(r"[^\w\s]+", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize_tokens(text: str, normalize: bool = True) -> list[str]:
    """Split text into word tokens with optional lowercasing and punctuation removal."""
    if not text:
        return []
    if normalize:
        text = _PUNCT_RE.sub(" ", text.lower())
    text = _SPACE_RE.sub(" ", text).strip()
    return text.split(" ") if text else []


def ngram_set(tokens: Sequence[str], n: int) -> set[tuple[str, ...]]:
    """Build the set of contiguous word n-grams; guards short inputs safely."""
    if n <= 0:
        raise ValueError(f"n-gram size must be positive, got {n}")
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def ngram_overlap(
    bench_text: str,
    train_text: str,
    n: int = 8,
    normalize: bool = True,
) -> dict[str, float | int]:
    """Compute n-gram containment (fraction of benchmark n-grams found in train) and Jaccard."""
    b_toks = normalize_tokens(bench_text, normalize=normalize)
    t_toks = normalize_tokens(train_text, normalize=normalize)
    b_ng = ngram_set(b_toks, n)
    t_ng = ngram_set(t_toks, n)
    if not b_ng:
        # Short prompt guard: never divide by zero or flag empty n-gram sets as clean silently.
        return {
            "bench_ngrams": 0,
            "train_ngrams": len(t_ng),
            "shared": 0,
            "containment": 0.0,
            "jaccard": 0.0,
            "too_short": 1,
        }
    shared = len(b_ng & t_ng)
    union = len(b_ng | t_ng)
    return {
        "bench_ngrams": len(b_ng),
        "train_ngrams": len(t_ng),
        "shared": shared,
        "containment": shared / len(b_ng),
        "jaccard": shared / union if union else 0.0,
        "too_short": 0,
    }


def decontaminate_corpus(
    bench_prompts: Sequence[str],
    train_docs: Sequence[str],
    n: int = 8,
    threshold: float = 0.50,
    normalize: bool = True,
) -> list[dict[str, float | int | bool]]:
    """Flag training documents whose max n-gram containment against any benchmark hits threshold."""
    results: list[dict[str, float | int | bool]] = []
    for doc_idx, doc in enumerate(train_docs):
        best_score = 0.0
        best_bench = -1
        best_shared = 0
        for b_idx, prompt in enumerate(bench_prompts):
            ov = ngram_overlap(prompt, doc, n=n, normalize=normalize)
            score = float(ov["containment"])
            if score > best_score or best_bench == -1:
                best_score = score
                best_bench = b_idx
                best_shared = int(ov["shared"])
        results.append(
            {
                "doc_idx": doc_idx,
                "best_bench": best_bench,
                "max_containment": best_score,
                "shared_ngrams": best_shared,
                "flagged": best_score >= threshold,
            }
        )
    return results
# [end]


# [region: chat_template]
SMOL_HYBRID_TEMPLATE = """<|im_start|>system
### Metadata
Knowledge Cutoff Date: June 2025
Today Date: 28 October 2025
Reasoning Mode: {% if enable_thinking %}/think{% else %}/no_think{% endif %}

### Custom Instructions
{% if custom_instructions is not none and custom_instructions | trim != "" %}{{ custom_instructions | trim }}{% else %}You are a helpful AI assistant named SmolLM, trained by Hugging Face.{% endif %}<|im_end|>
{%- for msg in messages %}
{%- set is_last = loop.last %}
{%- set is_asst = msg["role"] == "assistant" %}
{%- set keep_think = (not strip_prior_thinking) or is_last %}
<|im_start|>{{ msg["role"] }}
{% if is_asst -%}
{% if msg.get("thinking") and keep_think -%}<think>
{{ msg["thinking"] }}
</think>
{% elif not enable_thinking or (msg.get("thinking") is not none and not msg.get("thinking")) -%}<think>
</think>
{% endif -%}
{% endif -%}{{ msg["content"] }}<|im_end|>
{%- endfor %}"""


_JINJA_ENV = Environment(trim_blocks=False, lstrip_blocks=False, keep_trailing_newline=False)
_COMPILED_TEMPLATE = _JINJA_ENV.from_string(SMOL_HYBRID_TEMPLATE)

DEFAULT_SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face."


@dataclass
class Span:
    role: str
    text: str
    loss_mask: int


def render_hybrid_chat(
    messages: Sequence[dict[str, str | None]],
    *,
    enable_thinking: bool = True,
    custom_instructions: str | None = None,
    strip_prior_thinking: bool = False,
    bos_token: str = "",
) -> tuple[str, list[Span]]:
    """Render a SmolLM3-style hybrid chat conversation and emit assistant-only loss-mask spans."""
    rendered = bos_token + _COMPILED_TEMPLATE.render(
        messages=messages,
        enable_thinking=enable_thinking,
        custom_instructions=custom_instructions,
        strip_prior_thinking=strip_prior_thinking,
    )
    # Build aligned spans for exact loss-mask accounting (assistant body only = 1, wrappers = 0).
    mode_tag = "/think" if enable_thinking else "/no_think"
    inst = (custom_instructions or "").strip() or DEFAULT_SYSTEM
    spans: list[Span] = []
    if bos_token:
        spans.append(Span("bos", bos_token, 0))
    sys_block = (
        f"<|im_start|>system\n### Metadata\nKnowledge Cutoff Date: June 2025\n"
        f"Today Date: 28 October 2025\nReasoning Mode: {mode_tag}\n\n"
        f"### Custom Instructions\n{inst}<|im_end|>"
    )
    spans.append(Span("system", sys_block, 0))
    for i, msg in enumerate(messages):
        role = str(msg["role"])
        is_last = i == len(messages) - 1
        spans.append(Span("tag", f"\n<|im_start|>{role}\n", 0))
        if role == "assistant":
            think = msg.get("thinking")
            keep = (not strip_prior_thinking) or is_last
            if think and keep:
                spans.append(Span("think", f"<think>\n{think}\n</think>\n", 1))
            elif (not enable_thinking) or (think is not None and think == ""):
                spans.append(Span("empty_think", "<think>\n</think>\n", 1))
            spans.append(Span("assistant", str(msg["content"]), 1))
            spans.append(Span("eos", "<|im_end|>", 1))
        else:
            spans.append(Span(role, str(msg["content"]), 0))
            spans.append(Span("tag", "<|im_end|>", 0))
    rebuilt = "".join(sp.text for sp in spans)
    assert rebuilt == rendered, "Span reconstruction diverged from Jinja2 output"
    return rendered, spans


def lint_rendered_chat(
    rendered: str,
    *,
    enable_thinking: bool,
    expected_custom_instructions: str | None = None,
    bos_token: str = "<|begin_of_text|>",
    eos_token: str = "<|im_end|>",
    expected_assistant_turns: int = 1,
) -> list[str]:
    """Check a rendered chat string for common SFT template and formatting defects."""
    issues: list[str] = []
    # 1. Silent custom_instructions drop or missing system header (SmolLM3 bug, pp. 127-128).
    if expected_custom_instructions and expected_custom_instructions.strip():
        if (
            "<|im_start|>system" not in rendered
            or expected_custom_instructions.strip() not in rendered
        ):
            issues.append("custom_instructions_dropped")
    # 2. Duplicate BOS tokens (tokenizer prepend colliding with template BOS).
    if bos_token and rendered.startswith(bos_token + bos_token):
        issues.append("duplicate_bos")
    # 3. Missing EOS terminator on final assistant turn.
    if eos_token and not rendered.rstrip("\n").endswith(eos_token):
        issues.append("missing_eos")
    # 4. Trailing whitespace right after role header or before line break.
    if re.search(r"<\|im_start\|>(system|user|assistant)[ \t]+\n", rendered):
        issues.append("trailing_role_whitespace")
    if re.search(r"<\|im_end\|>[ \t]+\n", rendered):
        issues.append("trailing_eos_whitespace")
    # 5. Unbalanced think tags.
    opens = rendered.count("<think>")
    closes = rendered.count("</think>")
    if opens != closes:
        issues.append("unclosed_think_tag")
    # 6. Mode-tag vs think-block content mismatch.
    blocks = re.findall(r"<think>(.*?)</think>", rendered, flags=re.DOTALL)
    if enable_thinking:
        if any(b.strip() == "" for b in blocks):
            issues.append("empty_think_in_think_mode")
        if expected_assistant_turns > 0 and len(blocks) == 0:
            issues.append("missing_think_in_think_mode")
    else:
        if any(b.strip() != "" for b in blocks):
            issues.append("nonempty_think_in_no_think_mode")
    return issues
# [end]


def main() -> None:
    # 1. Exact pass@k and avg@k SE checks.
    p_unb = pass_at_k_unbiased(16, 2, 8)
    p_nai = pass_at_k_naive(16, 2, 8)
    exact_ref = 1.0 - math.comb(14, 8) / math.comb(16, 8)
    assert abs(p_unb - exact_ref) <= 256 * sys.float_info.epsilon
    assert p_unb > p_nai
    assert pass_at_k_unbiased(16, 0, 8) == 0.0
    assert pass_at_k_unbiased(16, 9, 8) == 1.0
    se_aime = avg_at_k_se([0.5] * 30, 64)
    print(f"pass@8 (n=16, c=2): unbiased={p_unb:.4f} vs naive={p_nai:.4f} (gap={p_unb - p_nai:+.4f})")
    print(f"AIME25 N=30, p=0.5: avg@1 SE={avg_at_k_se([0.5]*30, 1)['se_within']:.4f}, avg@64 SE={se_aime['se_within']:.4f}")

    # 2. Decontamination check including short-prompt guard.
    bench = "Solve the quadratic equation x squared minus five x plus six equals zero."
    leak = "Homework sheet: solve the quadratic equation x squared minus five x plus six equals zero today."
    clean = "Bake sourdough bread at two hundred thirty degrees Celsius for twenty minutes."
    ov_leak = ngram_overlap(bench, leak, n=8)
    ov_clean = ngram_overlap(bench, clean, n=8)
    ov_short = ngram_overlap("two plus two", "two plus two equals four", n=8)
    assert float(ov_leak["containment"]) == 1.0
    assert float(ov_clean["containment"]) == 0.0
    assert int(ov_short["too_short"]) == 1
    print(f"8-gram containment: leak={ov_leak['containment']:.2f}, clean={ov_clean['containment']:.2f}, short_guard={ov_short['too_short']}")

    # 3. Hybrid chat template + lint checks (clean vs SmolLM3 custom_instructions=None bug).
    msgs = [
        {"role": "user", "content": "I am trying to set up my phone, can you help?"},
        {"role": "assistant", "thinking": None, "content": "Of course, even as a vampire, setup can be tricky."},
    ]
    good_str, spans = render_hybrid_chat(
        msgs, enable_thinking=False, custom_instructions="You are a vampire technologist"
    )
    bug_str, _ = render_hybrid_chat(msgs, enable_thinking=False, custom_instructions=None)
    assert lint_rendered_chat(good_str, enable_thinking=False, expected_custom_instructions="You are a vampire technologist", bos_token="") == []
    bug_issues = lint_rendered_chat(bug_str, enable_thinking=False, expected_custom_instructions="You are a vampire technologist", bos_token="")
    assert bug_issues == ["custom_instructions_dropped"], bug_issues
    masked_chars = sum(len(s.text) for s in spans if s.loss_mask == 1)
    total_chars = sum(len(s.text) for s in spans)
    print(f"Template lint: clean={0} issues, custom_instructions=None->{bug_issues}, masked_share={100*masked_chars/total_chars:.1f}% chars")
    print("All ch06_examples self-tests passed.")


if __name__ == "__main__":
    main()
