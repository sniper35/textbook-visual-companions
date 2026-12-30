"""Layout scan of companion pages in headless Chrome at two widths (default 1320 and 500 px).

For each page and width it records JavaScript errors, horizontal overflow of the document,
figures, canvases and tables wider than the viewport or drawn at zero size, and scene steps
whose first Next stop sits at the step's start (steps the engine fix of 2026-12-10 makes
reachable). At the first width it also seeks every scene through every step and reports any
frame that throws: a scene draws only its poster frame at load, so a broken later step leaves
no load error. It changes no files.

  python3 tools/layout_scan.py books/*/*.html --workers 6 --json .scratch/layout.json
  python3 tools/layout_scan.py books/axler-ladr/ch05a.html --widths 1320,500
"""

import argparse
import json
import multiprocessing as mp
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from browser_check import DevTools, ProtocolError, chrome_executable, record_error  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

PROBE = r"""
(() => {
  const W = innerWidth, out = { scrollW: document.documentElement.scrollWidth, W, wide: [], zero: [], startStops: [], scenes: 0 };
  const name = el => el.id ? '#' + el.id : el.tagName.toLowerCase() + (el.className && typeof el.className === 'string' ? '.' + el.className.split(' ')[0] : '');
  for (const el of document.querySelectorAll('figure, canvas, table, svg, pre, .widget, .scene')) {
    if (el.closest('[hidden]') || el.closest('details:not([open])')) continue;
    const r = el.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) { if (el.tagName === 'CANVAS' || el.tagName === 'FIGURE') out.zero.push(name(el)); continue; }
    if (r.right > W + 1 || r.left < -1) {
      // a table or pre inside a scroll container is fine
      let p = el.parentElement, scrolls = false;
      for (; p && p !== document.body; p = p.parentElement) { const ox = getComputedStyle(p).overflowX; if (ox === 'auto' || ox === 'scroll' || ox === 'hidden') { scrolls = true; break; } }
      if (!scrolls) out.wide.push(name(el) + ' ' + Math.round(r.left) + '..' + Math.round(r.right));
    }
  }
  if (out.scrollW > W + 1) {
    // name the innermost elements that stick out past the right edge
    const cul = [];
    for (const el of document.body.querySelectorAll('*')) {
      const r = el.getBoundingClientRect();
      if (r.right <= W + 1 || r.width === 0) continue;
      if ([...el.children].some(c => c.getBoundingClientRect().right > W + 1)) continue;
      let p = el.parentElement, scrolls = false;
      for (; p && p !== document.body; p = p.parentElement) { const ox = getComputedStyle(p).overflowX; if (ox !== 'visible') { scrolls = true; break; } }
      if (!scrolls) cul.push(name(el) + (el.closest('[id]') ? ' in #' + el.closest('[id]').id : '') + ' right=' + Math.round(r.right));
      if (cul.length >= 5) break;
    }
    out.culprits = cul;
  }
  // std::vector<int> or <stdio.h> written without &lt; becomes an element nobody knows, and its text disappears
  out.lostTags = [...document.body.querySelectorAll('*')].filter(e => e instanceof HTMLUnknownElement)
    .slice(0, 8).map(e => '<' + e.tagName.toLowerCase() + '>' + (e.closest('[id]') ? ' in #' + e.closest('[id]').id : ''));
  if (window.Companion && Companion.scenes) {
    for (const [id, s] of Object.entries(Companion.scenes)) {
      out.scenes++;
      s.steps.forEach((st, k) => { if (k > 0 && s.stops.some(x => Math.abs(x - st.t0) <= 0.02)) out.startStops.push(id + ' step ' + (k + 1)); });
    }
  }
  out.wide = out.wide.slice(0, 8); out.zero = out.zero.slice(0, 8);
  return out;
})()
"""


# Render each step at its start, middle and end; keep the first error of each scene.
SEEK = r"""
(() => {
  const out = [];
  if (!window.Companion || !Companion.scenes) return out;
  for (const [id, s] of Object.entries(Companion.scenes)) {
    seek: for (const [k, st] of s.steps.entries())
      for (const f of [0, 0.25, 0.5, 0.75, 1]) {
        try { s.seek(st.t0 + f * (st.tEnd - st.t0)); }
        catch (e) { out.push(`#${id} step ${k + 1}: ${String((e && e.message) || e).slice(0, 160)}`); break seek; }
      }
  }
  return out;
})()
"""


PAGE_SECONDS = 60


PROFILE_PREFIX = "companion-scan-"


def stop(proc, profile):
    """Stop one Chrome and delete its throwaway profile."""
    proc.terminate()
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(5)
    shutil.rmtree(profile, ignore_errors=True)


def reap_orphans():
    """Kill headless Chrome left by an earlier scan that was killed outright, and delete stale profiles.
    Only processes whose parent has died (ppid 1) and whose profile is one of ours are touched, so a scan
    running at the same time keeps its browsers."""
    out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,args="], capture_output=True, text=True).stdout
    for line in out.splitlines():
        pid, ppid, args = line.split(None, 2)
        if ppid == "1" and "--headless" in args and "--user-data-dir=" in args and PROFILE_PREFIX in args:
            try:
                os.kill(int(pid), signal.SIGTERM)
            except OSError:
                pass
    cutoff = time.time() - 3600
    for d in Path(tempfile.gettempdir()).glob(PROFILE_PREFIX + "*"):
        try:
            if d.is_dir() and d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


def _exit_on_term(*_):
    raise SystemExit(1)  # run the finally blocks that stop Chrome


def launch(deadline):
    profile = tempfile.mkdtemp(prefix=PROFILE_PREFIX)
    proc = subprocess.Popen([chrome_executable(None), "--headless=new", "--disable-gpu", "--no-first-run",
                             "--no-default-browser-check", "--remote-debugging-port=0", "--hide-scrollbars",
                             f"--user-data-dir={profile}", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    port_file = Path(profile) / "DevToolsActivePort"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while True:
        if time.monotonic() > deadline:
            stop(proc, profile)  # the caller never gets proc, so nobody else could
            raise TimeoutError("Chrome did not start")
        if port_file.exists():
            try:
                port = int(port_file.read_text().splitlines()[0])
                with opener.open(f"http://127.0.0.1:{port}/json/list", timeout=1) as r:
                    targets = [t for t in json.load(r) if t.get("type") == "page"]
                if targets:
                    return proc, targets[0]["webSocketDebuggerUrl"], profile
            except (OSError, ValueError, IndexError):
                pass
        time.sleep(0.05)


def scan_one(client, errors, page, width, settle_ms):
    errors.clear()
    client.call("Emulation.setDeviceMetricsOverride", {"width": width, "height": 900, "deviceScaleFactor": 1, "mobile": False})
    target = page.as_uri() + os.environ.get("LAYOUT_SCAN_QUERY", "")
    client.call("Page.navigate", {"url": target})
    while True:
        if time.monotonic() > client.deadline:
            raise TimeoutError(f"{page.name} did not finish loading at width {width}")
        try:
            st = client.call("Runtime.evaluate", {"expression": "[location.href, document.readyState]", "returnByValue": True})
            href, ready = st["result"]["value"]
            if href == target and ready == "complete":
                break
        except (ProtocolError, KeyError, TypeError):
            pass
        time.sleep(0.05)
    res = client.call("Runtime.evaluate", {
        "expression": f"new Promise(r => setTimeout(() => r({PROBE}), {settle_ms}))",
        "returnByValue": True, "awaitPromise": True})
    val = res.get("result", {}).get("value") or {}
    if res.get("exceptionDetails"):
        errors.append("probe raised: " + json.dumps(res["exceptionDetails"].get("text", ""))[:200])
    val["errors"] = list(errors)
    val["overflow"] = val.get("scrollW", 0) > val.get("W", 0) + 1
    return val


def worker(args):
    pages, widths, settle_ms = args
    out = []
    signal.signal(signal.SIGTERM, _exit_on_term)
    errors = []
    proc = profile = None

    def start():
        nonlocal proc, profile
        proc, ws, profile = launch(time.monotonic() + 30)
        client = DevTools(ws, time.monotonic() + PAGE_SECONDS, lambda ev: record_error(ev, errors))
        for d in ("Page", "Runtime", "Network"):
            client.call(d + ".enable")
        return client

    try:
        client = start()
        for page in pages:
            row = {"page": str(page.relative_to(ROOT))}
            for w in widths:
                client.deadline = time.monotonic() + PAGE_SECONDS  # one hung page must not stall the scan
                try:
                    row[str(w)] = scan_one(client, errors, page, w, settle_ms)
                    if w == widths[0]:
                        r = client.call("Runtime.evaluate", {"expression": SEEK, "returnByValue": True})
                        row[str(w)]["seek"] = (["seek probe raised: " + json.dumps(r["exceptionDetails"])[:200]]
                                               if r.get("exceptionDetails") else r["result"].get("value") or [])
                except Exception as exc:  # keep scanning; report the failure for this page
                    row[str(w)] = {"errors": [f"scan failed: {exc}"]}
                    stop(proc, profile)  # the socket may be mid-frame: start a fresh Chrome
                    client = start()
            out.append(row)
            print(json.dumps(summary(row, widths)), flush=True) if problems(row, widths) else None
    finally:
        if proc is not None:
            stop(proc, profile)
    return out


def problems(row, widths):
    return any(row[str(w)].get("errors") or row[str(w)].get("overflow") or row[str(w)].get("wide") or row[str(w)].get("zero")
               or row[str(w)].get("seek") or row[str(w)].get("lostTags")
               for w in widths)


def summary(row, widths):
    s = {"page": row["page"]}
    for w in widths:
        r = row[str(w)]
        s[w] = {k: r[k] for k in ("errors", "overflow", "culprits", "wide", "zero", "seek", "lostTags") if r.get(k)}
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pages", nargs="+", type=Path)
    ap.add_argument("--widths", default="1320,500")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--settle-ms", type=int, default=600)
    ap.add_argument("--json", type=Path, help="write every row here")
    ap.add_argument("--open", action="store_true", help="open every fold first (?open=all)")
    a = ap.parse_args(argv)
    os.environ["LAYOUT_SCAN_QUERY"] = "?open=all" if a.open else ""  # the workers inherit it
    widths = [int(w) for w in a.widths.split(",")]
    missing = [str(p) for p in a.pages if not p.is_file()]
    if missing:  # e.g. a shell that passed a whole list as one argument
        ap.error(f"{len(missing)} path(s) are not files, first: {missing[0]!r}")
    pages = [p.resolve() for p in a.pages if p.suffix == ".html"]
    if not pages:
        ap.error("no .html pages given")
    reap_orphans()
    signal.signal(signal.SIGTERM, _exit_on_term)  # a killed scan still stops its workers and their Chrome
    chunks = [(pages[i::a.workers], widths, a.settle_ms) for i in range(a.workers)]
    with mp.Pool(a.workers) as pool:
        rows = [r for part in pool.map(worker, chunks) for r in part]
        pool.close()  # let idle workers exit; the with-block's terminate() would SIGTERM them into a SystemExit traceback
        pool.join()
    rows.sort(key=lambda r: r["page"])
    bad = [r for r in rows if problems(r, widths)]
    start = sum(len(r[str(widths[0])].get("startStops", [])) for r in rows)
    scenes = sum(r[str(widths[0])].get("scenes", 0) for r in rows)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} pages, {scenes} scenes, {start} steps with a stop at their start; "
          f"{len(bad)} pages with layout or JavaScript problems at widths {widths}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
