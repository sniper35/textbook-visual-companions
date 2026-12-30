#!/usr/bin/env python3
"""Every runtime rule, in one load per page (tools/page_probe.js says what each rule looks for).

    .venv/bin/python tools/page_scan.py books/<book>/ch02.html [more pages] [--workers 8] [--json out.json]

Prints `page rule where: detail`. Exit 1 when a page cannot be scanned. The findings are hints: some known small ones remain.
"""
import argparse
import json
import re
import signal
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from browser_check import DevTools, record_error  # noqa: E402
from layout_scan import PROBE, _exit_on_term, launch, reap_orphans, stop  # noqa: E402

PAGE_SECONDS = 120
SLIM, NEAR = " [slim]", " [near]"    # see tools/page_probe.js
HOOKS = (ROOT / "tools/page_probe.js").read_text(encoding="utf-8")
FONTS = """Promise.all(['Inter', 'JetBrains Mono', 'STIX Two Text'].map(f => document.fonts.load('20px "' + f + '"', 'x').catch(() => 0)      // Google's copy may fail, the engine's is there
    .then(() => [...document.fonts].some(q => q.family.replace(/"/g, '') === f && q.status === 'loaded'))))
  .then(n => document.fonts.ready.then(() => new Promise(r => setTimeout(() => r(n.every(Boolean)), 150))))"""
SETTLE = """new Promise(r => { const t0 = performance.now(), look = () => {       // until the page's own timers have run, 6 s at most
  const now = performance.now(); now - t0 > 6000 || !window.__waiting.size && !(window.__due > now - 20) ? r(1) : window.__later(look, 30); }; look(); })"""


def evaluate(c, js, wait=False):
    r = c.call("Runtime.evaluate", {"expression": js, "returnByValue": True, "awaitPromise": wait})
    if r.get("exceptionDetails"):
        d = r["exceptionDetails"]
        raise RuntimeError((d.get("exception") or {}).get("description", d.get("text", "?"))[:300])
    return r["result"].get("value")


def margin(px):
    return "" if px > 8 else NEAR if px > 4 else SLIM


def beyond(x, width):
    """How far "#t -12..530" sticks out of the page, on either side."""
    left, right = map(int, re.search(r"(-?\d+)\.\.(-?\d+)$", x).groups())
    return max(right - width, -left)


def layout(c, width):
    """The document's own faults at one width: overflow, empty figures, tags the browser dropped."""
    c.call("Emulation.setDeviceMetricsOverride", {"width": width, "height": 900, "deviceScaleFactor": 1, "mobile": False})
    time.sleep(.12)
    v = evaluate(c, PROBE)
    out = [["page-overflow", f"{width} px", ", ".join(v.get("culprits") or [f"{v['scrollW']} px wide"]) + margin(v["scrollW"] - v["W"])]] if v["scrollW"] > v["W"] + 1 else []
    out += [["too-wide", f"{width} px", x + margin(beyond(x, v["W"]))] for x in v["wide"]] + [["empty-figure", f"{width} px", x] for x in v["zero"]]
    if width > 600:
        out += [["lost-tag", x.split(" in ")[-1], x] for x in v["lostTags"]]
    return out


def scan(c, errors, page):
    errors.clear()
    c.deadline = time.monotonic() + PAGE_SECONDS
    c.call("Emulation.setDeviceMetricsOverride", {"width": 1320, "height": 900, "deviceScaleFactor": 1, "mobile": False})
    url = page.as_uri() + "?open=all"
    c.call("Page.navigate", {"url": url})
    while evaluate(c, "[location.href, document.readyState]") != [url, "complete"]:
        time.sleep(.03)
    if not evaluate(c, FONTS, wait=True):
        raise RuntimeError("the typefaces did not load, and every width depends on them")
    evaluate(c, SETTLE, wait=True)                     # a widget that computes in slices shows its result, not the way to it
    out = layout(c, 1320) + evaluate(c, "window.__probe()") + layout(c, 500)
    evaluate(c, SETTLE, wait=True)
    return out + [["js-error", "", e[:220]] for e in errors]


class Browser:
    """One Chrome with the hooks installed; restart() after a page that hung or broke the connection."""

    def __init__(self):
        self.errors, self.proc, self.profile = [], None, None
        self.restart()

    def restart(self):
        self.close()
        self.proc, ws, self.profile = launch(time.monotonic() + 60)
        self.c = DevTools(ws, time.monotonic() + 60, lambda ev: record_error(ev, self.errors))
        for d in ("Page", "Runtime", "Network"):
            self.c.call(d + ".enable")
        self.c.call("Page.addScriptToEvaluateOnNewDocument", {"source": HOOKS})

    def close(self):
        if self.proc:
            stop(self.proc, self.profile)
            self.proc = None


def scan_pages(pages, workers=8, progress=None):
    """{page: [[rule, where, detail], ...]} for resolved page paths. Threads, not processes: Chrome does the work,
    and an error in a thread always reaches the caller (a dead pool worker left the caller waiting for ever)."""
    reap_orphans()
    # the heaviest pages first, so that the last ones to finish are short
    todo = sorted(pages, key=lambda p: sum(f.stat().st_size for f in (p.parent / "assets").glob(p.stem + "*.js")))
    rows, times, lock, browsers = {}, {}, threading.Lock(), []

    def run():
        b = Browser()
        browsers.append(b)
        while True:
            with lock:
                if not todo:
                    return
                page = todo.pop()
            t = time.monotonic()
            for _ in range(2):                       # a second try with a fresh browser, then report the page and go on
                try:
                    found = scan(b.c, b.errors, page)
                    break
                except Exception as exc:
                    found = [["unscanned", "", f"{type(exc).__name__}: {exc}"]]
                    b.restart()
            with lock:
                name = str(page.relative_to(ROOT))
                rows[name], times[name] = found, round(time.monotonic() - t, 2)
                if progress:
                    progress(len(rows), len(pages))

    try:
        with ThreadPoolExecutor(min(workers, len(pages))) as pool:
            for f in [pool.submit(run) for _ in range(min(workers, len(pages)))]:
                f.result()
    finally:
        todo.clear()
        for b in browsers:
            b.close()
    scan_pages.times = times
    return dict(sorted(rows.items()))


def report(done, total):
    if done % 100 == 0:
        print(f"  {done} of {total} pages scanned", file=sys.stderr, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pages", nargs="+", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    missing = [str(p) for p in a.pages if not p.is_file()]
    if missing:
        ap.error("no such page: " + ", ".join(missing[:3]))
    signal.signal(signal.SIGTERM, _exit_on_term)
    t = time.monotonic()
    rows = scan_pages([p.resolve() for p in a.pages], a.workers, report)
    if a.json:
        a.json.write_text(json.dumps(rows))
    else:
        for page, found in rows.items():
            for rule, where, detail in found:
                print(f"{page} {rule} {where}: {detail}")
    total = Counter(f[0] for v in rows.values() for f in v)
    slow = sorted(scan_pages.times.items(), key=lambda x: -x[1])[:3]
    print(f"{len(rows)} pages in {time.monotonic() - t:.0f} s; " + (", ".join(f"{k} {n}" for k, n in total.most_common()) or "nothing found") + f"; slowest {slow}")
    return 1 if total["unscanned"] else 0


if __name__ == "__main__":
    sys.exit(main())
