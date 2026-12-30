#!/usr/bin/env python3
"""Appendix B: the page's JavaScript styleFeatures (assets/appB-widgets.js) must count exactly as Python's
style_features (code/appB_examples.py). Compares them on every completion of the book's library (needs node).

    python3 books/lambert-rlhf/checks/appB_twin.py      # log: data/appB-twin-2026-11-29.txt
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE / "code"))
from appB_examples import style_features  # noqa: E402

JS = r"""
const fs = require('fs');
const src = fs.readFileSync(process.argv[2], 'utf8');
const body = src.match(/function styleFeatures\(text\) \{[\s\S]*?\n  \}\n/)[0];
const styleFeatures = new Function(body + '; return styleFeatures;')();   // the page's own function, unchanged
const lib = JSON.parse(fs.readFileSync(process.argv[3], 'utf8')), py = JSON.parse(fs.readFileSync(process.argv[4], 'utf8'));
let n = 0, bad = 0;
for (const k of Object.keys(lib.completions)) for (const m of Object.keys(lib.completions[k])) for (const side of ['sft', 'rlhf'])
  lib.completions[k][m][side].forEach((c, i) => {
    const a = styleFeatures(c.text), b = py[`${k}|${m}|${side}|${i}`]; n++;
    for (const f of Object.keys(b)) if (a[f] !== b[f]) { bad++; if (bad < 6) console.log('mismatch', k, m, side, i, f, a[f], b[f]); }
  });
console.log(`${n} completions compared, ${bad} feature mismatches`);
process.exit(bad ? 1 : 0);
"""


def main():
    lib = ROOT / ".scratch/lambert-rlhf-appB/library.json"     # fetched by checks/appB_style.py
    d = json.load(open(lib))
    py = {f"{k}|{m}|{s}|{i}": style_features(c["text"]) for k in d["completions"] for m in d["completions"][k]
          for s in ("sft", "rlhf") for i, c in enumerate(d["completions"][k][m][s])}
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "twin.js").write_text(JS); (Path(tmp) / "py.json").write_text(json.dumps(py))
        r = subprocess.run(["node", str(Path(tmp) / "twin.js"), str(HERE / "assets/appB-widgets.js"), str(lib), str(Path(tmp) / "py.json")],
                           capture_output=True, text=True)
    print("# JavaScript styleFeatures against Python style_features, rlhfbook.com library")
    print(r.stdout.strip() or r.stderr.strip())
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
