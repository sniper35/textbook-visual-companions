#!/usr/bin/env python3
"""Chapter 13: run or parse every listing the chapter prints, and check its printed output by a second route.

    python3 books/lambert-rlhf/checks/ch13_listings.py

Standard library only. Writes data/ch13-listings.json and the log data/ch13-listings-YYYY-MM-DD.txt.
  p. 167-168  the Chudnovsky pi program: its printed output, and how many digits each term of the series buys
              (reference pi from Machin's formula in integer arithmetic, a second, independent route)
  p. 170      fib(50) by the book's loop and by fast doubling
  p. 171      figure 42: 123 * 456
  p. 169-170, 173, 174   the JSON listings: do they parse, and are their schemas JSON Schema
"""
import json
import math
import sys
from datetime import date
from decimal import Decimal, getcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "code"))
from ch13_examples import validate_args, parse_python_calls  # noqa: E402

LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


# ---- p. 167-168, verbatim except that the number of terms is a parameter -----------------------------------
BOOK_PI = '''
from decimal import Decimal, getcontext
getcontext().prec = 60

def compute_pi():
    # Chudnovsky algorithm for computing pi
    C = 426880 * Decimal(10005).sqrt()
    K, M, X, L, S = 6, 1, 1, 13591409, Decimal(13591409)
    for i in range(1, 100):
        M = M * (K**3 - 16*K) // ((i)**3)
        K += 12
        L += 545140134
        X *= -262537412640768000
        S += Decimal(M * L) / X
    return C / S

print(str(compute_pi())[:52])
'''
BOOK_PI_OUTPUT = "3.14159265358979323846264338327950288419716939937510"   # as printed on p. 168


def chudnovsky(terms, prec):
    """The book's algorithm with `terms` terms of the series (the book's range(1, 100) is 100 terms)."""
    getcontext().prec = prec
    C = 426880 * Decimal(10005).sqrt()
    K, M, X, L, S = 6, 1, 1, 13591409, Decimal(13591409)
    for i in range(1, terms):
        M = M * (K**3 - 16 * K) // (i**3)
        K += 12
        L += 545140134
        X *= -262537412640768000
        S += Decimal(M * L) / X
    return str(C / S)


def machin(digits):
    """pi = 16 atan(1/5) - 4 atan(1/239), in integers scaled by 10^(digits+10). Independent of Decimal."""
    scale = 10 ** (digits + 10)

    def atan_inv(x):
        total, term, n, sign = 0, scale // x, 1, 1
        while term:
            total += sign * (term // n)
            term //= x * x
            n += 2
            sign = -sign
        return total
    pi = 16 * atan_inv(5) - 4 * atan_inv(239)
    s = str(pi)[:digits + 1]
    return s[0] + "." + s[1:]


def correct_digits(s, ref):
    """Decimal places of s that agree with ref."""
    n = 0
    for a, b in zip(s[2:], ref[2:]):
        if a != b:
            break
        n += 1
    return n


def fib_loop(n):                       # the book's p. 170 code
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def fib_doubling(n):                   # second route: F(2k) = F(k)(2F(k+1) - F(k)), F(2k+1) = F(k)^2 + F(k+1)^2
    if n == 0:
        return (0, 1)
    a, b = fib_doubling(n // 2)
    c, d = a * (2 * b - a), a * a + b * b
    return (d, c + d) if n % 2 else (c, d)


# ---- the JSON listings, transcribed from the page images ------------------------------------------------------
P169 = '''[
  {"name": "search_movies", "description": "Search for movies by title and return matching results with IDs.",
   "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "The search string for the movie title."}}, "required": ["query"]}},
  {"name": "get_movie_details", "description": "Fetch detailed information about a movie including cast, runtime, and synopsis.",
   "parameters": {"type": "object", "properties": {"movie_id": {"type": "string", "description": "The unique identifier for the movie."}}, "required": ["movie_id"]}},
  {"name": "get_showtimes", "description": "Get movie showtimes for a given location and date.",
   "parameters": {"type": "object", "properties": {
      "movie_id": {"type": "string", "description": "The unique identifier for the movie."},
      "zip_code": {"type": "string", "description": "ZIP code for theater location."},
      "date": {"type": "string", "description": "Date for showtimes in YYYY-MM-DD format."}},
    "required": ["movie_id", "zip_code"]}}
]'''
P173 = '''{"name": "get_weather", "description": "Get current weather for a location",
 "inputSchema": {"type": "object", "properties": {"location": {"type": "string", "description": "City name or coordinates"}}, "required": ["location"]}}'''
P174_FUNCTIONS = ("[{\"name\": \"live_giveaways_by_type\", \"description\": \"Retrieve live giveaways from the GamerPower API based on the "
                  "specified type.\", \"parameters\": {\"type\": {\"description\": \"The type of giveaways to retrieve (e.g., game, loot, "
                  "beta).\", \"type\": \"str\", \"default\": \"game\"}}}]")
P174_CALLS = "live_giveaways_by_type(type='beta')\nlive_giveaways_by_type(type='game')"


def main():
    out = {}
    # pi: the listing as printed
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(BOOK_PI, {})
    printed = buf.getvalue().strip()
    ref = machin(120)
    ref2 = chudnovsky(12, 200)[:122]
    say(f"p. 168 pi listing prints {printed}")
    say(f"  matches the book's printed output: {printed == BOOK_PI_OUTPUT}")
    say(f"  reference pi by Machin's formula (integers) and by Chudnovsky at 200 digits agree to 120 places: {ref[:122] == ref2[:122]}")
    say(f"  the 50 printed decimals are correct: {printed[2:] == ref[2:52]}")
    rows = []
    for terms in range(1, 9):
        d = correct_digits(chudnovsky(terms, 200), ref)
        rows.append({"terms": terms, "digits": d})
    say("  correct decimals after n terms of the series: " + ", ".join(f"{r['terms']}: {r['digits']}" for r in rows))
    per_term = math.log10(640320**3 / (24 * 6 * 2 * 6))
    say(f"  theory: each term adds log10(640320^3 / 1728) = {per_term:.2f} digits")
    need = next(r["terms"] for r in rows if r["digits"] >= 50)
    say(f"  terms needed for 50 decimals: {need}; the listing computes 100, at precision 60")
    # what precision 60 does to the answer: the 51st and later digits
    p60 = chudnovsky(100, 60)
    say(f"  at precision 60 the result agrees with pi to {correct_digits(p60, ref)} decimals; the listing prints 50")
    out["pi"] = {"printed": printed, "matches_book": printed == BOOK_PI_OUTPUT, "correct": printed[2:] == ref[2:52], "rows": rows,
                 "per_term": per_term, "need": need, "prec60_digits": correct_digits(p60, ref)}

    f50, f50b = fib_loop(50), fib_doubling(50)[0]
    say(f"p. 170 fib(50): loop {f50}, fast doubling {f50b}, book prints 12586269025: {f50 == f50b == 12586269025}")
    say(f"p. 171 figure 42: 123 * 456 = {123 * 456} (figure shows 56088 and 'Answer: 56,088')")
    out["fib50"], out["product"] = f50, 123 * 456

    funcs = json.loads(P169)
    say(f"p. 169-170 functions block: valid JSON, {len(funcs)} tools: {[f['name'] for f in funcs]}")
    for f in funcs:
        req = f["parameters"]["required"]
        say(f"  {f['name']}: required {req}, optional {[k for k in f['parameters']['properties'] if k not in req]}")
    w = json.loads(P173)
    say(f"p. 173 get_weather: valid JSON; MCP spells the schema key inputSchema (OpenAI-style tools: parameters; Anthropic: input_schema)")
    gf = json.loads(P174_FUNCTIONS)
    spec = gf[0]["parameters"]
    looks_like_schema = spec.get("type") == "object" and "properties" in spec
    say(f"p. 174 functions string: valid JSON after one json.loads; parameters is an object schema: {looks_like_schema}; "
        f"it maps the argument name to {sorted(spec['type'])} with type {spec['type']['type']!r}")
    as_schema = {"type": "object", "properties": spec}
    say(f"  read as JSON Schema properties, a validator says: {validate_args({'type': 'beta'}, as_schema)}")
    calls = parse_python_calls(P174_CALLS)
    say(f"p. 174 function_calls (Python format) parses with ast to {calls}")
    out["json"] = {"p169_tools": len(funcs), "p174_is_schema": looks_like_schema, "p174_type": spec["type"]["type"], "p174_calls": calls}

    (HERE / "data" / "ch13-listings.json").write_text(json.dumps(out, indent=1))
    (HERE / "data" / f"ch13-listings-{date.today().isoformat()}.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
