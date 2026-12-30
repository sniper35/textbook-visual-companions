#!/usr/bin/env python3
"""Chapter 13.4: the book's MCP server (p. 173), started for real and spoken to in raw JSON-RPC 2.0 over stdio.

    python3 books/lambert-rlhf/checks/ch13_mcp.py          # needs `uv` on the PATH; it fetches the mcp package

Three servers, each in its own `uv run` environment:
  A. the book's listing verbatim, plus the two things it leaves out (a fetch_weather stand-in and the stdio runner),
     under the newest 1.x SDK (`mcp<2`);
  B. the same file under the current SDK (mcp 2.x);
  C. code/ch13_examples.py --serve v2, the same tool written for mcp 2.x;
  D. code/ch13_examples.py --serve v1, the book's server completed, under mcp 1.x.
Every message sent and received is logged, so the page shows the protocol as it is on the wire.
Writes data/ch13-mcp.json and data/ch13-mcp-YYYY-MM-DD.txt.
"""
import json
import select
import subprocess
import time
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
SCRATCH = HERE.parent.parent / ".scratch" / "lambert-rlhf-ch13"
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


BOOK_SERVER = '''from mcp.server import Server
from mcp.types import Tool, TextContent

server = Server("weather-server")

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
'''
STUB_AND_RUNNER = '''

# ---- not in the book: a stand-in for fetch_weather, and the transport --------------------------------
def fetch_weather(location):
    return f"{location}: 12 C, light rain"

if __name__ == "__main__":
    import asyncio
    from mcp.server.stdio import stdio_server

    async def main():
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())
    asyncio.run(main())
'''

REQUESTS = [
    {"jsonrpc": "2.0", "id": 1, "method": "initialize",
     "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "companion-check", "version": "0.1"}}},
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "get_weather", "arguments": {"location": "Lisbon"}}},
    {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "get_weather", "arguments": {}}},
    {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "get_time", "arguments": {}}},
]


def talk(cmd, label):
    say(f"\n=== {label}\n$ {' '.join(cmd)}")
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    exchanges = []
    try:
        for req in REQUESTS:
            line = json.dumps(req)
            p.stdin.write(line + "\n")
            p.stdin.flush()
            say("->", line)
            ex = {"request": req, "response": None}
            if "id" in req:
                deadline = time.time() + 60
                while time.time() < deadline:
                    r, _, _ = select.select([p.stdout], [], [], 1.0)
                    if r:
                        resp = p.stdout.readline()
                        if not resp:
                            break
                        msg = json.loads(resp)
                        if msg.get("id") == req["id"]:
                            ex["response"] = msg
                            say("<-", resp.strip())
                            break
                        say("<- (other)", resp.strip()[:300])
                    elif p.poll() is not None:
                        break
                if ex["response"] is None:
                    say("<- no response; server exited" if p.poll() is not None else "<- timeout")
            exchanges.append(ex)
            if p.poll() is not None:
                break
    finally:
        p.stdin.close()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
        err = p.stderr.read()
    tail = [l for l in err.strip().splitlines() if l.strip()][-3:]
    if tail:
        say("stderr (last lines):", " | ".join(tail)[:600])
    return {"label": label, "exchanges": exchanges, "stderr_tail": tail}


def version(spec):
    r = subprocess.run(["uv", "run", "--no-project", "--with", spec, "python", "-c",
                        "import importlib.metadata as m; print(m.version('mcp'))"], capture_output=True, text=True)
    return r.stdout.strip()


def main():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    book = SCRATCH / "book_mcp_server.py"
    book.write_text(BOOK_SERVER + STUB_AND_RUNNER)
    v1, v2 = version("mcp<2"), version("mcp")
    say(f"mcp SDK versions resolved by uv on {date.today().isoformat()}: 'mcp<2' -> {v1}, 'mcp' -> {v2}")
    runs = [
        talk(["uv", "run", "--no-project", "--with", "mcp<2", "python", str(book)], f"A. the book's server, mcp {v1}"),
        talk(["uv", "run", "--no-project", "--with", "mcp", "python", str(book)], f"B. the book's server, mcp {v2}"),
        talk(["uv", "run", "--no-project", "--with", "mcp", "python", str(HERE / "code" / "ch13_examples.py"), "--serve", "v2"],
             f"C. code/ch13_examples.py --serve v2, mcp {v2}"),
        talk(["uv", "run", "--no-project", "--with", "mcp<2", "python", str(HERE / "code" / "ch13_examples.py"), "--serve", "v1"],
             f"D. code/ch13_examples.py --serve v1, mcp {v1}"),
    ]
    (HERE / "data" / "ch13-mcp.json").write_text(json.dumps({"v1": v1, "v2": v2, "runs": runs}, indent=1))
    (HERE / "data" / f"ch13-mcp-{date.today().isoformat()}.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
