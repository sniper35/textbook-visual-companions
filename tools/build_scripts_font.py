#!/usr/bin/env python3
"""Build the sub- and superscripts that STIX Two Text lacks as served, and write them into engine/companion.css.

    .venv/bin/python tools/build_scripts_font.py [/path/to/STIXTwoText.ttf]

Google serves STIX Two Text without the sub- and superscript characters. The browser then took them from Georgia, whose
subscript digits stand on the baseline at nearly full size, so x₁ read as x1 and a₀ as ao, on the canvas and in the text.
This face holds only those characters: STIX Two's own where it has them, its small letters scaled where it has not. It is embedded, so it
needs no network and no installed font. It joins the family "STIX Two Text" under a unicode-range, once per weight and style
that the pages load, so every place that names the family gets it, page scripts included. STIX Two is under the SIL Open Font License 1.1, which the name table states.
"""
import base64
import io
import re
import sys
import unicodedata
from pathlib import Path

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

CSS = Path(__file__).resolve().parents[1] / "engine/companion.css"
CHARS = [chr(c) for c in [*range(0x2070, 0x2072), *range(0x2074, 0x208F), *range(0x2090, 0x209D)]]


def build(source):
    font = TTFont(source)
    if "fvar" in font:
        font = instantiateVariableFont(font, {"wght": 400})
    cmap, glyphs, metrics = font.getBestCmap(), font.getGlyphSet(), font["hmtx"]

    def bounds(name):
        g = font["glyf"][name]
        return g.yMin, g.yMax

    # how STIX makes ₁ from 1 and ¹ from 1: one scale and one shift for the letters it lacks
    def place(small, base):
        (a, b), (c, d) = bounds(cmap[ord(small)]), bounds(cmap[ord(base)])
        k = (b - a) / (d - c)
        return k, a - k * c
    sub, sup = place("₁", "1"), place("⁴", "4")
    out, cm, adv = {".notdef": TTGlyphPen(None).glyph()}, {}, {".notdef": (500, 0)}
    for ch in CHARS:
        kind, base = unicodedata.decomposition(ch).split()
        base = chr(int(base, 16))
        native = ord(ch) in cmap
        if not native and ord(base) not in cmap:
            continue
        k, dy = (1, 0) if native else sub if kind == "<sub>" else sup
        src = cmap[ord(ch if native else base)]
        rec, pen = DecomposingRecordingPen(glyphs), TTGlyphPen(None)
        glyphs[src].draw(rec)
        rec.replay(TransformPen(pen, (k, 0, 0, k, 0, dy)))
        name = f"uni{ord(ch):04X}"
        out[name], cm[ord(ch)] = pen.glyph(), name
        adv[name] = (round(metrics[src][0] * k), round(metrics[src][1] * k))
    fb = FontBuilder(font["head"].unitsPerEm, isTTF=True)
    fb.setupGlyphOrder(list(out))
    fb.setupCharacterMap(cm)
    fb.setupGlyf(out)
    fb.setupHorizontalMetrics(adv)
    fb.setupHorizontalHeader(ascent=font["hhea"].ascent, descent=font["hhea"].descent)
    fb.setupNameTable({"familyName": "Companion Scripts", "styleName": "Regular",
                       "copyright": "Derived from STIX Two Text, Copyright 2001-2021 The STIX Fonts Project Authors",
                       "licenseDescription": "SIL Open Font License, Version 1.1", "licenseInfoURL": "https://openfontlicense.org"})
    fb.setupOS2(sTypoAscender=font["OS/2"].sTypoAscender, sTypoDescender=font["OS/2"].sTypoDescender)
    fb.setupPost()
    fb.font["head"].created = fb.font["head"].modified = 3786825600      # the same bytes on every run
    fb.font.recalcTimestamp = False
    fb.font.flavor = "woff2"
    buf = io.BytesIO()
    fb.font.save(buf)
    return buf.getvalue(), len(cm)


if __name__ == "__main__":
    data, n = build(sys.argv[1] if len(sys.argv) > 1 else "/System/Library/Fonts/Supplemental/STIXTwoText.ttf")
    url = f"url(data:font/woff2;base64,{base64.b64encode(data).decode()}) format('woff2')"
    face = "/* scripts-font: written by tools/build_scripts_font.py: ₀₁₂ ⁻⁴ and the like, which the served STIX Two Text lacks */\n"
    for style, weight in (("normal", 400), ("normal", 600), ("italic", 400)):
        face += (f"@font-face {{ font-family: 'STIX Two Text'; font-style: {style}; font-weight: {weight}; "
                 f"unicode-range: U+2070-2071, U+2074-208E, U+2090-209C; src: {url}; }}\n")
    face += "/* end scripts-font */\n"
    css = CSS.read_text(encoding="utf-8")
    css, k = re.subn(r"/\* scripts-font:.*?/\* end scripts-font \*/\n", lambda m: face, css, flags=re.S)
    if not k:
        css = css.replace(":root {", face + ":root {", 1)
    CSS.write_text(css, encoding="utf-8")
    print(f"{n} characters, {len(data)} bytes of woff2")
