"""What engine/ owes to a page: its typefaces, before the page's own scripts start and without a network or a font link; x₁ and 10⁻⁴ that look like scripts in the serif face;
no line of code or chart that makes the page wider than the window; and a folded scene inside the border of its fold.

Needs Chrome. ENGINE_DIR selects another copy of engine/."""
import os
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import page_scan  # noqa: E402

ENGINE = Path(os.environ.get("ENGINE_DIR") or ROOT / "engine").resolve()
LINK = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500'
        '&family=STIX+Two+Text:ital,wght@0,400;0,600;1,400&display=swap">')
JS = """Promise.all(['Inter', 'JetBrains Mono', 'STIX Two Text'].map(f => document.fonts.load('20px "' + f + '"', 'x1').then(l => l.length > 0))).then(loaded =>
  document.fonts.load('100px "STIX Two Text"', 'x\u2081\u207b\u2074').then(() => {
    const g = document.createElement('canvas').getContext('2d'); g.font = '100px "STIX Two Text", Georgia';
    const m = s => { const q = g.measureText(s); return [q.actualBoundingBoxAscent, -q.actualBoundingBoxDescent]; };
    return { loaded, digit: m('1'), sub: m('\u2081'), minus: m('\u207b'), four: m('\u2074') }; }))"""


FOLDS = "".join(f'<details class="{c}" open><summary>Show</summary><div><figure class="scene">Scene.</figure></div></details>' for c in ("scene-fold answer", "scene-fold answer wide", "answer"))
INSETS = """[...document.querySelectorAll('figure.scene')].map(f => { const a = f.getBoundingClientRect(), b = f.closest('details').getBoundingClientRect();
  return [a.left - b.left, b.right - a.right]; })"""


def look(browser, head):
    with tempfile.TemporaryDirectory() as d:
        page = Path(d) / "page.html"
        page.write_text(f'<!doctype html><meta charset="utf-8">{head}<link rel="stylesheet" href="{(ENGINE / "companion.css").as_uri()}"><main><p>x\u2081 <code>x</code></p><pre><code>{"long " * 60}</code></pre>'
                        '<div class="scroll"><svg viewBox="0 0 9 9" style="min-width:700px"></svg></div>'
                        '<details class="answer" open><summary>Show</summary><p id="ans-p">Proof.</p></details>' + FOLDS + '</main>')
        c = browser.c
        c.deadline = time.monotonic() + 40
        c.call("Page.navigate", {"url": page.as_uri()})
        while page_scan.evaluate(c, "[location.href, document.readyState]") != [page.as_uri(), "complete"]:
            time.sleep(.03)
        found = page_scan.evaluate(c, JS, wait=True)
        ans_inset = page_scan.evaluate(c, "document.getElementById('ans-p').getBoundingClientRect().left - document.querySelector('details.answer').getBoundingClientRect().left")
        insets = page_scan.evaluate(c, INSETS)
        c.call("Emulation.setDeviceMetricsOverride", {"width": 500, "height": 900, "deviceScaleFactor": 1, "mobile": False})
        return found | {"wide": page_scan.evaluate(c, "document.documentElement.scrollWidth"), "ans_inset": ans_inset, "insets": [insets, page_scan.evaluate(c, INSETS)]}


WIDTHS = """<main></main><script src="%s?v=a/b"></script><script>
  const g = document.createElement('canvas').getContext('2d');
  const widths = () => ['400 40px Inter', '500 40px Inter', '600 40px Inter', '400 40px "JetBrains Mono"', '500 40px "JetBrains Mono"', '40px "STIX Two Text"', '600 40px "STIX Two Text"', 'italic 40px "STIX Two Text"', '40px serif']
    .map(f => { g.font = f; return Math.round(g.measureText('the window, x\u2081 \u2192 \u03b1\u0142').width); });
  const first = widths();</script>"""


def first_visit(offline):
    """[widths that a page script measures as it starts, widths a while later] in a browser that has seen nothing yet."""
    browser = page_scan.Browser()
    try:
        with tempfile.TemporaryDirectory() as d:
            page, c = Path(d) / "page.html", browser.c
            page.write_text(f'<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="{(ENGINE / "companion.css").as_uri()}">' + WIDTHS % (ENGINE / "scene.js").as_uri())
            c.deadline = time.monotonic() + 40
            c.call("Network.emulateNetworkConditions", {"offline": offline, "latency": 0, "downloadThroughput": -1, "uploadThroughput": -1})
            c.call("Page.navigate", {"url": page.as_uri()})
            while page_scan.evaluate(c, "[location.href, document.readyState]") != [page.as_uri(), "complete"]:
                time.sleep(.03)
            return page_scan.evaluate(c, "new Promise(r => setTimeout(() => r([first, widths()]), 1500))", wait=True)
    finally:
        browser.close()


def main():
    browser, bad = page_scan.Browser(), 0
    try:
        bare, linked = look(browser, ""), look(browser, LINK)
    finally:
        browser.close()
    top, _ = linked["digit"]
    fonts, css = ENGINE / "fonts.js", (ENGINE / "companion.css").read_text(encoding="utf-8")
    fonts = fonts.read_text(encoding="utf-8") if fonts.exists() else ""
    families = {f.replace("+", " ") for f in re.findall(r"family=([^:&]+)", css)}
    same = all(d in fonts for d in re.findall(r"base64,([^)]+)", css)) and all(f'add("{f}"' in fonts for f in families)
    (first, later), (alone, _) = first_visit(False), first_visit(True)
    for ok, what in ((first == later, f"a script measures with the typefaces as the page starts ({first}, later {later})"),
                     (alone == later and len(set(later[5:])) == 4, f"and without a network ({alone})"),
                     (same, "engine/fonts.js holds the typefaces that companion.css names (else run tools/build_fonts.py)"),
                     (all(bare["loaded"]), f"a page without a font link has all three typefaces ({bare['loaded']})"),
                     (linked["sub"][1] < -5 and linked["sub"][0] < 0.75 * top, f"\u2081 is small and goes below the line ({linked['sub']}, a digit is {linked['digit']})"),
                     (linked["four"][1] > 0.25 * top and linked["minus"][1] > 0.4 * top, f"\u2074 and \u207b are raised ({linked['four']}, {linked['minus']})"),
                     (linked["wide"] <= 500, f"a long line of code and a wide chart scroll in their own boxes at 500 px (the page is {linked['wide']} px wide)"),
                     (linked["ans_inset"] >= 16, f"an unwrapped details.answer indents its paragraph ({linked['ans_inset']} px)"),
                     (all(side >= 0 for folds in linked["insets"] for fold in folds[:2] for side in fold), f"a folded scene stays inside its fold ({linked['insets']} px: scene-fold, scene-fold wide, plain answer)"),
                     (all(side == 6 for folds in linked["insets"] for side in folds[2]), "a scene in a plain answer keeps its margin of -13 px")):
        print("ok  " if ok else "FAIL", what)
        bad += not ok
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
