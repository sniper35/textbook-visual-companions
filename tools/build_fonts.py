#!/usr/bin/env python3
"""Fetch the three typefaces once and write them into engine/fonts.js, which engine/scene.js loads before a page's own scripts.

    python3 tools/build_fonts.py          # needs the network; run it when the @import in engine/companion.css or the scripts font changes

Page scripts place words by widths that they measure while the page opens. A typeface that a stylesheet names is not there by then, not even one
embedded in it: the browser prepares it in the background, and on a first visit the widths were those of a substitute. A typeface made from bytes
in a script is ready at once. The addresses are those of the @import, so both give the same letters. The sub- and superscripts that
tools/build_scripts_font.py puts into companion.css are copied too. All three typefaces are under the SIL Open Font License 1.1.
"""
import base64
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1] / "engine"
AGENT = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36"}   # others get other files
HEAD = """// Written by tools/build_fonts.py: Inter, JetBrains Mono and STIX Two Text (SIL Open Font License 1.1), ready before a page's own scripts measure text.
(() => {
  if (!window.FontFace || !document.fonts) return;                 // then the @import of companion.css has to do
  // One face per weight, like those of the @import: a face with a range of weights would stand beside them, and theirs, still loading, could be taken.
  const add = (family, style, weights, unicodeRange, data) => {
    const bytes = Uint8Array.from(atob(data), c => c.charCodeAt(0));
    for (const weight of weights) { const f = new FontFace(family, bytes, { style, weight, unicodeRange }); document.fonts.add(f); f.load(); }
  };
"""


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=30).read()


def faces(css):
    """[family, style, weight, unicode range, address] of each @font-face."""
    return [[re.search(rf"{k}: ([^;]+);", f)[1].strip("'") for k in ("font-family", "font-style", "font-weight", "unicode-range")] + [re.search(r"url\((\S+?)\)", f)[1]]
            for f in re.findall(r"@font-face \{(.*?)\}", css, re.S)]


def main():
    css = (ENGINE / "companion.css").read_text(encoding="utf-8")
    served = faces(get(re.search(r'@import url\("([^"]+)"\)', css)[1]).decode())
    with ThreadPoolExecutor(8) as pool:
        served = [f[:4] + [base64.b64encode(d).decode()] for f, d in zip(served, pool.map(get, [f[4] for f in served]))]
    own = [f[:4] + [f[4].split("base64,")[1]] for f in faces(css)]
    files = {}                                          # one file serves several weights: a variable font, stored once
    for family, style, weight, unicode_range, data in served + own:
        files.setdefault((family, style, unicode_range, data), []).append(weight)
    lines = [f"  add({json.dumps(family)}, '{style}', {json.dumps(w)}, '{unicode_range}', '{data}');\n"
             for (family, style, unicode_range, data), w in files.items()]
    (ENGINE / "fonts.js").write_text(HEAD + "".join(lines) + "})();\n", encoding="utf-8")
    print(f"engine/fonts.js: {len(lines)} files, {(ENGINE / 'fonts.js').stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
