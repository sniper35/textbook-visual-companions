#!/usr/bin/env python3
"""Chapter 4 (Instruction Fine-Tuning), Lambert RLHF book: check the chat template of pp. 34-35.

    python3 books/lambert-rlhf/checks/ch04_templates.py

Renders the book's Jinja listing (p. 34, transcribed from the page image and from
book/chapters/04-instruction-tuning.md of the companion repository at b0926fd) with jinja2, the
engine behind Hugging Face `apply_chat_template`, and compares the result with the two ChatML
outputs the book prints on p. 35. Two environments are tried:

  * plain jinja2 defaults (keep every newline and indent), and
  * the settings `transformers` uses for chat templates: trim_blocks=True, lstrip_blocks=True.

It also checks the role-alternation test of the template on every role sequence up to length 4,
against the rule the book states ("(system), user, assistant, user, assistant, ..."), and writes
data/ch04-templates.json, which the page's template figure reads to test its own renderer.
"""
import itertools
import json
import sys
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

HERE = Path(__file__).resolve().parent.parent

# The book's listing, p. 34, verbatim (indentation included).
BOOK_TEMPLATE = """{% if messages[0]['role'] == 'system' %}
    {# If the conversation begins with a system message, treat it as a special first turn.
       We set an offset so the user/assistant alternation check lines up correctly. #}
    {% set offset = 1 %}
{% else %}
    {# No system message: user should be the first non-empty turn. #}
    {% set offset = 0 %}
{% endif %}

{# Emit the beginning-of-sequence token (model-specific). #}
{{ bos_token }}

{# Serialize each message into the model's chat-markup tokens. #}
{% for message in messages %}
    {# Enforce role alternation: (system), user, assistant, user, assistant, ...
       The boolean expression compares "is this a user message?" against whether the
       current index (plus offset) is expected to be user or assistant. #}
    {% if (message['role'] == 'user') != (loop.index0 % 2 == offset) %}
        {{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}
    {% endif %}

    {# Wrap each message with special tokens:
       - <|im_start|><role>\\n
       - message content (trimmed)
       - <|im_end|>\\n
       This produces a single flat token sequence the LM can train on. #}
    {{ '<|im_start|>' + message['role'] + '\\n' + message['content'] | trim + '<|im_end|>\\n' }}
{% endfor %}

{# Optionally append an "assistant" start tag with no content.
   This cues generation to continue from the assistant role. #}
{% if add_generation_prompt %}
    {{ '<|im_start|>assistant\\n' }}
{% endif %}
"""

# The same logic written the way shipped templates write it: every emitted string on one line with
# its tags, using {%- -%} where a newline must not leak. (My rewrite, not the book's.)
COMPACT_TEMPLATE = (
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

SYSTEM = "You are a friendly chatbot who always responds in the style of a pirate"
Q1 = "How many helicopters can a human eat in one sitting?"
ONE_TURN = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": Q1}]
TWO_TURN = ONE_TURN + [{"role": "assistant", "content": "Oh just 6."}, {"role": "user", "content": "Are you sure about that?"}]

# What the book prints on p. 35 (each line ends in a newline, as the template emits '<|im_end|>\n').
BOOK_OUT_1 = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{Q1}<|im_end|>\n<|im_start|>assistant\n")
BOOK_OUT_2 = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{Q1}<|im_end|>\n"
              "<|im_start|>assistant\nOh just 6.<|im_end|>\n<|im_start|>user\nAre you sure about that?<|im_end|>\n<|im_start|>assistant\n")


def raise_exception(msg):
    raise jinja2.exceptions.TemplateError(msg)


def env(hf):
    e = ImmutableSandboxedEnvironment(trim_blocks=hf, lstrip_blocks=hf)
    e.globals["raise_exception"] = raise_exception
    return e


def render(template, messages, hf=True, bos="", gen=True):
    return env(hf).from_string(template).render(messages=messages, bos_token=bos, add_generation_prompt=gen)


def alternates(roles):
    """The rule the book states: optional system first, then user, assistant, user, ..."""
    body = roles[1:] if roles and roles[0] == "system" else roles
    return all(r == ("user" if i % 2 == 0 else "assistant") for i, r in enumerate(body))


def main():
    out = {"checks": []}
    log = []
    say = lambda s="": (log.append(s), print(s))
    say("# Chapter 4: the chat template of p. 34, rendered with jinja2 " + jinja2.__version__)

    cases = {}
    for name, tpl in (("book", BOOK_TEMPLATE), ("compact", COMPACT_TEMPLATE)):
        for hf in (False, True):
            for label, msgs, want in (("one turn", ONE_TURN, BOOK_OUT_1), ("two turns", TWO_TURN, BOOK_OUT_2)):
                got = render(tpl, msgs, hf=hf)
                ok = got == want
                key = f"{name}|{'hf' if hf else 'plain'}|{label}"
                cases[key] = {"rendered": got, "matches_book": ok, "chars": len(got)}
                say(f"{name:8s} {'HF settings' if hf else 'plain jinja2':13s} {label:10s} matches p. 35: {ok}   ({len(got)} chars, book {len(want)})")
                if not ok:
                    extra_nl = got.count("\n") - want.count("\n")
                    lead = len(got) - len(got.lstrip())
                    say(f"          differs: {extra_nl:+d} newlines, {lead} leading whitespace chars; first 60 chars {got[:60]!r}")
    out["cases"] = cases

    # Where exactly does the book template, under the HF settings, differ from p. 35?
    got = cases["book|hf|one turn"]["rendered"]
    say()
    say("book template, HF settings, one turn, repr:")
    say("  " + repr(got))
    out["book_hf_repr"] = repr(got)
    stripped = "\n".join(line.strip() for line in got.split("\n") if line.strip()) + "\n"
    say(f"after stripping indentation and blank lines it matches p. 35: {stripped == BOOK_OUT_1}")
    out["book_hf_stripped_matches"] = stripped == BOOK_OUT_1

    # The alternation test, exhaustively, against the stated rule (compact template, HF settings).
    say()
    say("alternation check on every role sequence of length 1-4 over {system, user, assistant}:")
    agree = total = 0
    table = []
    for n in range(1, 5):
        for roles in itertools.product(("system", "user", "assistant"), repeat=n):
            msgs = [{"role": r, "content": "x"} for r in roles]
            try:
                render(COMPACT_TEMPLATE, msgs)
                raised = False
            except jinja2.exceptions.TemplateError:
                raised = True
            rule = alternates(list(roles))
            total += 1
            agree += (not raised) == rule
            if (not raised) != rule:
                table.append({"roles": roles, "template_accepts": not raised, "rule_accepts": rule})
    say(f"  template agrees with the stated rule on {agree} of {total} sequences")
    for row in table:
        say(f"  disagreement: {row['roles']} template accepts {row['template_accepts']}, rule accepts {row['rule_accepts']}")
    out["alternation"] = {"agree": agree, "total": total, "disagreements": table}

    # Test vectors for the page's JavaScript renderer: (messages, add_generation_prompt) -> text or error.
    vecs = []
    convs = [ONE_TURN, TWO_TURN, TWO_TURN[:3], [{"role": "user", "content": "  hi  "}],
             [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
             [{"role": "system", "content": "s"}, {"role": "assistant", "content": "a"}]]
    for msgs in convs:
        for gen in (True, False):
            try:
                text, err = render(COMPACT_TEMPLATE, msgs, gen=gen), None
            except jinja2.exceptions.TemplateError as e:
                text, err = None, str(e)
            vecs.append({"messages": msgs, "gen": gen, "text": text, "error": err})
    out["vectors"] = vecs
    say(f"\nwrote {len(vecs)} test vectors for the page's renderer")

    (HERE / "data" / "ch04-templates.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
