#!/usr/bin/env python3
"""Chapter 13 (tool use and function calling): the code shown on the companion page, runnable.

    python3 books/lambert-rlhf/code/ch13_examples.py                     # standard-library examples + self-test
    uv run --no-project --with numpy --with torch python books/lambert-rlhf/code/ch13_examples.py   # also the PyTorch ones
    uv run --no-project --with 'mcp<2' python books/lambert-rlhf/code/ch13_examples.py --serve v1  # the book's MCP server
    uv run --no-project --with 'mcp>=2' python books/lambert-rlhf/code/ch13_examples.py --serve v2 # the same, mcp 2.x

The page's listings are the regions marked `# [region: name]`, copied in by tools/listings.py, so what the page
shows is what this file runs. checks/ch13_mcp.py starts the two servers and talks JSON-RPC to them;
checks/ch13_qwen_tools.py runs the orchestration loop with a real model and imports the helpers below.
"""
import ast
import json
import math
import re
import sys


# [region: validate]
def validate_args(args, schema):
    """Check a tool call's arguments against the tool's JSON Schema (the subset tool schemas use).

    Returns a list of error strings; empty means valid. This is the "schema validity" metric of p. 168.
    """
    PY = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}
    if not isinstance(args, dict):
        return [f"arguments must be an object, got {type(args).__name__}"]
    props, errors = schema.get("properties", {}), []
    for name in schema.get("required", []):
        if name not in args:
            errors.append(f"missing required argument '{name}'")
    for name, value in args.items():
        if name not in props:
            if schema.get("additionalProperties", True) is False:
                errors.append(f"unexpected argument '{name}'")
            continue
        want = props[name].get("type")
        if want not in PY:                                   # e.g. "str": not a JSON Schema type at all
            errors.append(f"schema for '{name}' has unknown type {want!r}")
        elif not isinstance(value, PY[want]) or (want in ("integer", "number") and isinstance(value, bool)):
            errors.append(f"'{name}' should be {want}, got {type(value).__name__}")
        if "enum" in props[name] and value not in props[name]["enum"]:
            errors.append(f"'{name}' must be one of {props[name]['enum']}")
    return errors
# [end]


# [region: parse]
TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def parse_tool_calls(text):
    """JSON format (Hermes / Qwen templates): every <tool_call>{...}</tool_call> block in a completion.

    Returns (calls, bad): parsed {"name", "arguments"} dicts, and the raw blocks that were not valid JSON.
    """
    calls, bad = [], []
    for block in TOOL_CALL.findall(text):
        try:
            call = json.loads(block)
            if isinstance(call.get("arguments"), str):     # some models emit the arguments as a JSON string
                call["arguments"] = json.loads(call["arguments"])
            calls.append(call)
        except (json.JSONDecodeError, AttributeError):
            bad.append(block)
    return calls, bad


def parse_python_calls(source):
    """Python format (the book's p. 174 example): "f(type='beta')\\nf(type='game')" -> list of calls.

    ast.parse never executes anything; only literal arguments are accepted.
    """
    calls = []
    for node in ast.parse(source).body:
        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)):
            raise ValueError(f"not a plain function call: {ast.unparse(node)}")
        call = node.value
        args = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
        calls.append({"name": call.func.id, "arguments": args})
    return calls
# [end]


# [region: loop]
def run_agent(model, tools, messages, max_turns=8):
    """The orchestration loop of p. 171, with the guards a real harness needs.

    model(messages, tools) -> {"content": str, "tool_calls": [{"id", "name", "arguments"}]}
    tools: {name: (python_function, json_schema)}
    """
    for _ in range(max_turns):                                       # a model can loop forever; cap it
        response = model(messages, tools)
        if not response.get("tool_calls"):
            return response["content"], messages                     # no call: this is the answer
        messages.append({"role": "assistant", **response})           # the assistant turn holding the calls
        for call in response["tool_calls"]:
            fn, schema = tools.get(call["name"], (None, None))
            errors = ["unknown tool"] if fn is None else validate_args(call["arguments"], schema)
            if errors:                                               # tell the model, do not crash
                result = {"error": "; ".join(errors)}
            else:
                try:
                    result = fn(**call["arguments"])
                except Exception as exc:                             # a tool failure is an observation too
                    result = {"error": f"{type(exc).__name__}: {exc}"}
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
    raise RuntimeError(f"no final answer after {max_turns} model turns")
# [end]


# [region: loss_mask]
def build_sft_example(render, messages):
    """Token ids and labels for SFT on a tool-use conversation: train on assistant turns only (p. 173).

    render(messages) -> list[int] is the tokenizer's chat template applied to a prefix of the conversation.
    Rendering prefix by prefix gives each message's tokens exactly as the template writes them.
    """
    input_ids, labels = [], []
    for j in range(1, len(messages) + 1):
        ids = render(messages[:j])
        assert ids[:len(input_ids)] == input_ids, "template must render prefixes consistently"
        new = ids[len(input_ids):]
        in_loss = messages[j - 1]["role"] == "assistant"          # tool calls and answers: yes; tool output: no
        input_ids += new
        labels += new if in_loss else [-100] * len(new)          # -100 is ignored by torch's cross_entropy
    return input_ids, labels
# [end]


# [region: passk]
def pass_at_k(n, c, k):
    """Unbiased pass@k from n trials with c successes: P(at least one of k drawn trials succeeds)."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_hat_k(n, c, k):
    """pass^k (tau-bench): P(all k drawn trials succeed) = C(c, k) / C(n, k). Reliability, not luck."""
    return math.comb(c, k) / math.comb(n, k)
# [end]


# [region: serve_v1]
def serve_v1():
    """The book's minimal MCP server (p. 173), completed so it runs: mcp 1.x only (pin `mcp<2`)."""
    import asyncio
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import Tool, TextContent

    server = Server("weather-server")

    def fetch_weather(location):                       # the book leaves this undefined; a stand-in
        return f"{location}: 12 C, light rain"

    @server.list_tools()
    async def list_tools():
        return [Tool(
            name="get_weather",
            description="Get current weather",
            inputSchema={
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"]
            }
        )]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict):
        if name == "get_weather":
            weather = fetch_weather(arguments["location"])
            return [TextContent(type="text", text=weather)]
        raise ValueError(f"unknown tool {name}")       # the book's version returns None here

    async def main():                                   # what the listing leaves out: the transport
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    asyncio.run(main())
# [end]


# [region: serve_v2]
def serve_v2():
    """The same server in the mcp 2.x SDK: the schema is generated from the type hints and docstring."""
    from mcp.server.mcpserver import MCPServer

    app = MCPServer("weather-server")

    @app.tool()
    def get_weather(location: str) -> str:
        """Get current weather for a location."""
        return f"{location}: 12 C, light rain"

    app.run("stdio")
# [end]


# ------------------------------------------------------------------ PyTorch examples
def torch_examples():
    import torch
    import torch.nn.functional as F

    # [region: masked_loss]
    def masked_sft_loss(logits, labels):
        """Next-token loss over the tokens the model wrote. logits: (B, L, V), labels: (B, L) with -100 = masked."""
        shift_logits = logits[:, :-1].reshape(-1, logits.size(-1))      # (B*(L-1), V): position t predicts t+1
        shift_labels = labels[:, 1:].reshape(-1)                         # (B*(L-1),)
        return F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)   # mean over unmasked tokens only
    # [end]

    # [region: constrained]
    def allowed_next_tokens(vocab, names, prefix):
        """Tokens that keep `prefix` + token on the way to one of the tool `names` (a trie walk).

        vocab: list of token strings; returns a bool mask over the vocabulary, shape (V,).
        """
        mask = torch.zeros(len(vocab), dtype=torch.bool)
        for i, piece in enumerate(vocab):
            text = prefix + piece
            mask[i] = any(n.startswith(text) for n in names) or (piece == '"' and prefix in names)
        return mask

    def constrained_step(logits, vocab, names, prefix):
        """One decoding step under the constraint: disallowed tokens get -inf, the rest renormalise."""
        mask = allowed_next_tokens(vocab, names, prefix)                 # (V,)
        return torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)
    # [end]

    # [region: trajectory_loss]
    def trajectory_pg_loss(per_token_logps, completion_mask, rewards, eps=1e-6):
        """Outcome-reward policy gradient for multi-step tool use (figure 43), GRPO-style group baseline.

        per_token_logps: (G, L) log pi_theta of every token in G trajectories of one prompt
        completion_mask: (G, L) 1 on tokens the model wrote, 0 on prompt, tool output and padding
        rewards:         (G,)   r_T, one number for each whole trajectory
        """
        advantages = (rewards - rewards.mean()) / (rewards.std() + eps)          # (G,)
        adv_tok = advantages[:, None].expand_as(per_token_logps)               # (G, L): same A on every token
        pg = -(adv_tok * per_token_logps * completion_mask).sum(-1)            # (G,): tool output adds nothing
        return (pg / completion_mask.sum(-1).clamp(min=1)).mean()
    # [end]

    out = {}
    # masked SFT loss: a 6-token sequence, positions 2-3 are tool output (masked)
    torch.manual_seed(0)
    logits = torch.randn(1, 6, 10)
    labels = torch.tensor([[-100, 4, -100, -100, 7, 2]])
    loss = masked_sft_loss(logits, labels)
    logp = torch.log_softmax(logits[0], -1)
    by_hand = -(logp[0, 4] + logp[3, 7] + logp[4, 2]) / 3                     # labels at positions 1, 4, 5
    out["masked_loss"] = (float(loss), float(by_hand))
    assert abs(loss - by_hand) < 1e-6

    # constrained decoding: the model prefers a name that does not exist; the mask removes it
    vocab = ['search', '_movies', 'get', '_movie', '_details', '_show', 'times', '_weather', '"', 'Star']
    names = ["search_movies", "get_movie_details", "get_showtimes"]
    lg = torch.tensor([1.0, 0.0, 2.0, 0.5, 0.3, 0.6, 0.0, 2.5, 0.1, 1.2])      # '_weather' is the top choice
    m0 = allowed_next_tokens(vocab, names, "get")
    p0 = constrained_step(lg, vocab, names, "get")
    out["constrained"] = {"vocab": vocab, "logits": lg.tolist(), "names": names,
                          "allowed_after_get": [vocab[i] for i in range(len(vocab)) if m0[i]],
                          "allowed_after_get_show": [vocab[i] for i in range(len(vocab)) if allowed_next_tokens(vocab, names, "get_show")[i]],
                          "p_unconstrained_weather": float(torch.softmax(lg, -1)[7]), "p_constrained": [round(float(v), 4) for v in p0]}
    assert out["constrained"]["allowed_after_get"] == ['_movie', '_show'] and p0[7] == 0
    assert abs(float(p0[3]) - math.exp(0.5) / (math.exp(0.5) + math.exp(0.6))) < 1e-6

    # trajectory loss: 4 trajectories, rewards 1, 0, 0, 1; check the gradient sign on a model token and zero on tool output
    G, L = 4, 6
    logps = torch.full((G, L), -1.0, requires_grad=True)
    cmask = torch.tensor([[1, 1, 0, 0, 1, 1]] * G, dtype=torch.float)         # tokens 2-3: tool output
    r = torch.tensor([1.0, 0.0, 0.0, 1.0])
    trajectory_pg_loss(logps, cmask, r).backward()
    out["trajectory_grad_row0"] = [round(float(v), 4) + 0.0 for v in logps.grad[0]]
    out["trajectory_grad_row1"] = [round(float(v), 4) + 0.0 for v in logps.grad[1]]
    assert logps.grad[0, 2] == 0 and logps.grad[0, 0] < 0 < logps.grad[1, 0]
    return out


def self_test():
    log = []
    say = lambda *a: (print(*a), log.append(" ".join(str(x) for x in a)))

    # 1. schema validation on the book's p. 169-170 get_showtimes schema
    showtimes = {"type": "object", "properties": {"movie_id": {"type": "string"}, "zip_code": {"type": "string"},
                                                  "date": {"type": "string"}}, "required": ["movie_id", "zip_code"]}
    cases = [({"movie_id": "m101", "zip_code": "94103"}, 0), ({"movie_id": "m101"}, 1), ({"movie_id": "m101", "zip_code": 94103}, 1),
             ("m101", 1)]
    for args, n_err in cases:
        errs = validate_args(args, showtimes)
        say(f"validate {json.dumps(args)} -> {errs or 'valid'}")
        assert len(errs) == n_err
    # the p. 174 giveaway schema uses "type": "str", which no JSON Schema validator accepts
    give = {"type": "object", "properties": {"type": {"type": "str", "default": "game"}}}
    errs = validate_args({"type": "beta"}, give)
    say(f"validate p. 174 schema with type 'str' -> {errs}")
    assert errs and "unknown type" in errs[0]

    # 2. parsing both formats
    text = 'Let me look.\n<tool_call>\n{"name": "search_movies", "arguments": {"query": "Star Wars"}}\n</tool_call>\n<tool_call>\n{"name": oops}\n</tool_call>'
    calls, bad = parse_tool_calls(text)
    say(f"parse JSON format -> {calls}, bad blocks {bad}")
    assert calls == [{"name": "search_movies", "arguments": {"query": "Star Wars"}}] and bad == ['{"name": oops}']
    py = parse_python_calls("live_giveaways_by_type(type='beta')\nlive_giveaways_by_type(type='game')")
    say(f"parse p. 174 Python format -> {py}")
    assert [c["arguments"]["type"] for c in py] == ["beta", "game"]
    try:
        parse_python_calls("__import__('os').system('ls')")
        raise AssertionError("should refuse")
    except ValueError as e:
        say(f"parse refuses: {e}")

    # 3. the loop, with a scripted model: search, then showtimes, then answer
    db = {"Star Wars": "m101"}
    tools = {"search_movies": (lambda query: [{"movie_id": db.get(query), "title": query}], {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}),
             "get_showtimes": (lambda movie_id, zip_code, date="2026-12-01": {"times": ["18:05", "19:30"]}, showtimes)}
    script = iter([
        {"content": "", "tool_calls": [{"id": "c1", "name": "search_movies", "arguments": {"query": "Star Wars"}}]},
        {"content": "", "tool_calls": [{"id": "c2", "name": "get_showtimes", "arguments": {"movie_id": "m101"}}]},      # forgot zip_code
        {"content": "", "tool_calls": [{"id": "c3", "name": "get_showtimes", "arguments": {"movie_id": "m101", "zip_code": "94103"}}]},
        {"content": "Star Wars plays at 18:05 and 19:30.", "tool_calls": []},
    ])
    answer, msgs = run_agent(lambda m, t: next(script), tools, [{"role": "user", "content": "When is Star Wars on near 94103?"}])
    roles = [m["role"] for m in msgs]
    say(f"loop -> answer {answer!r}; messages {roles}; tool results {[m['content'] for m in msgs if m['role'] == 'tool']}")
    assert answer.endswith("19:30.") and roles == ["user", "assistant", "tool", "assistant", "tool", "assistant", "tool"]
    assert "missing required argument 'zip_code'" in msgs[4]["content"]

    # 4. loss mask with a character-level "template"
    def render(ms):
        return [ord(ch) for m in ms for ch in f"<{m['role'][0]}>{m.get('content') or json.dumps(m.get('tool_calls'))}"]
    conv = [{"role": "user", "content": "123*456?"}, {"role": "assistant", "content": "calc(123*456)"},
            {"role": "tool", "content": "56088"}, {"role": "assistant", "content": "56,088"}]
    ids, labels = build_sft_example(render, conv)
    kept = "".join(chr(t) for t, l in zip(ids, labels) if l != -100)
    say(f"loss mask -> {len(ids)} tokens, {sum(l != -100 for l in labels)} in the loss: {kept!r}")
    assert kept == "<a>calc(123*456)<a>56,088"

    # 5. pass@k and pass^k: closed forms against brute-force enumeration of all k-subsets of 6 trials
    from itertools import combinations
    trials = [1, 0, 1, 1, 0, 1]
    n, c = len(trials), sum(trials)
    for k in (1, 2, 3, 4):
        subs = list(combinations(trials, k))
        any_ok = sum(max(s) for s in subs) / len(subs)
        all_ok = sum(min(s) for s in subs) / len(subs)
        say(f"n=6 c=4 k={k}: pass@k {pass_at_k(n, c, k):.4f} (enumerated {any_ok:.4f}); pass^k {pass_hat_k(n, c, k):.4f} (enumerated {all_ok:.4f})")
        assert abs(pass_at_k(n, c, k) - any_ok) < 1e-12 and abs(pass_hat_k(n, c, k) - all_ok) < 1e-12

    try:
        import torch  # noqa: F401
    except ImportError:
        say("PyTorch not installed: skipped the masked loss, constrained decoding and trajectory loss examples")
        return log, None
    t = torch_examples()
    say(f"masked SFT loss {t['masked_loss'][0]:.6f}, by hand {t['masked_loss'][1]:.6f}")
    c = t["constrained"]
    say(f"constrained: after 'get' only {c['allowed_after_get']} are allowed; '_weather' had p = {c['p_unconstrained_weather']:.3f} "
        f"unconstrained, 0 constrained; distribution {c['p_constrained']}")
    say(f"constrained: after 'get_show' only {c['allowed_after_get_show']} is allowed")
    say(f"trajectory loss gradient, reward 1 row: {t['trajectory_grad_row0']}; reward 0 row: {t['trajectory_grad_row1']}")
    say("all checks passed")
    return log, t


if __name__ == "__main__":
    if "--serve" in sys.argv:
        {"v1": serve_v1, "v2": serve_v2}[sys.argv[sys.argv.index("--serve") + 1]]()
    else:
        self_test()
