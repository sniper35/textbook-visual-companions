#!/usr/bin/env python3
"""Check that the page's JavaScript computes what the Python examples compute.

    uv run --no-project --with numpy --with torch python books/xiao-zhu-foundations-llm/checks/ch03b_parity.py

Loads .scratch/xiao-zhu-foundations-llm-ch03b/parity.html in headless Chrome, which evaluates the page's
majority-vote formula (ch03b-widgets.js) and TF-IDF retriever (ch03b.js), and compares them with
majority_accuracy and TfidfIndex in code/ch03b_examples.py. Writes data/ch03b-parity-2026-11-29.txt.
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BOOK = ROOT / "books/xiao-zhu-foundations-llm"
sys.path.insert(0, str(BOOK / "code"))
import ch03b_examples as E  # noqa: E402

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def main():
    page = ROOT / ".scratch/xiao-zhu-foundations-llm-ch03b/parity.html"
    with tempfile.TemporaryDirectory() as prof:
        dom = subprocess.run([CHROME, "--headless=new", "--disable-gpu", f"--user-data-dir={prof}", "--no-first-run",
                              "--virtual-time-budget=4000", "--dump-dom", page.as_uri()], capture_output=True, text=True).stdout
    js = json.loads(re.search(r"PARITY(.*?)END", dom, re.S).group(1))
    lines = ["# ch03b parity: page JavaScript against code/ch03b_examples.py"]
    worst = 0.0
    for p, r, n, v in js["majority"]:
        py = E.majority_accuracy(p, r, n)
        worst = max(worst, abs(py - v))
        lines.append(f"majority p={p} r={r} n={n}: js {v:.12f}  python {py:.12f}")
    lines.append(f"majority largest |difference| {worst:.1e}")
    assert worst < 1e-9
    q = "Where will the 2028 Olympics be held?"
    for k, docs in enumerate([E_docs(), E_docs()[2:]]):
        py = E.TfidfIndex(docs).search(q, len(docs))
        jsr = js["tfidf"][k]
        d = max(abs(s - [x[1] for x in jsr if docs[x[0]] == doc][0]) for doc, s in py)
        lines.append(f"tfidf corpus {k}: python {[round(s, 3) for _, s in py]}  js {[round(s, 3) for _, s in jsr]}  largest |difference| {d:.1e}")
        assert d < 1e-9
    text = "\n".join(lines)
    print(text)
    (BOOK / "data/ch03b-parity-2026-11-29.txt").write_text(text + "\n")


def E_docs():
    """The five texts of Scene 8, as the page defines them (OLYMPIC_DOCS in assets/ch03b.js)."""
    src = (BOOK / "assets/ch03b.js").read_text()
    block = re.search(r"const OLYMPIC_DOCS = \[(.*?)\];", src, re.S).group(1)
    return re.findall(r"'((?:[^'\\]|\\.)*)'", block)


if __name__ == "__main__":
    main()
