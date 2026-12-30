#!/usr/bin/env bash
# Cross-platform headless Chrome wrapper for macOS and Linux cloud VMs (Cursor Build, Claude Duet).
# Set CHROME_BIN="$PWD/tools/chrome_wrapper.sh" on Linux containers so browser_check.py, layout_scan.py,
# page_scan.py, rest_scan.py, step_sheet.py, shot.sh, and gate.py automatically pass --no-sandbox and
# --disable-dev-shm-usage inside Docker/Firecracker VMs.
set -euo pipefail

find_chrome() {
  local c chosen="${CHROME_BIN:-}"
  case "$chosen" in *chrome_wrapper.sh) chosen="" ;; esac   # CHROME_BIN may name this script: do not start it again
  for c in "${CHROME_REAL_BIN:-}" "$chosen" "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
           google-chrome google-chrome-stable chromium chromium-browser; do
    [ -n "$c" ] || continue
    if [ -x "$c" ]; then printf '%s\n' "$c"; return; fi
    if command -v "$c" >/dev/null 2>&1; then command -v "$c"; return; fi
  done
  echo "Chrome/Chromium not found; install chromium or set CHROME_REAL_BIN" >&2
  exit 1
}

# Chrome outlives a caller that is killed outright, because no finally block or trap runs then. On macOS such a leftover
# counts as "Google Chrome is open", and the owner's own Chrome no longer starts (2026-12-29). So a small watchdog waits
# beside Chrome and stops it once the caller is gone. The exec below keeps this shell's pid, so $$ is Chrome's pid and
# the caller's own terminate(), kill() and wait() act on Chrome itself.
watch_caller() {
  local caller="$1" chrome="$2" i why
  export LC_ALL=C
  trap '' HUP INT TERM   # a signal to the whole process group must not stop the watchdog first
  # Only "No such process" means gone: a caller of another user or outside a sandbox answers "not permitted" and is alive.
  while why="$(kill -0 "$caller" 2>&1)" || [[ "$why" != *"No such process"* ]]; do
    kill -0 "$chrome" 2>/dev/null || return 0
    sleep 1
  done
  kill -TERM "$chrome" 2>/dev/null || return 0
  for i in 1 2 3 4 5; do
    sleep 1
    kill -0 "$chrome" 2>/dev/null || return 0
  done
  kill -KILL "$chrome" 2>/dev/null || true
}

BIN="$(find_chrome)"
# No standard streams: a watchdog that held them open would keep a caller waiting on Chrome's output.
watch_caller "$PPID" "$$" </dev/null >/dev/null 2>&1 &
# Every script starts Chrome through this file, so the container flags are only for who asks for them by naming this file
# in CHROME_BIN, and for root, whose Chrome does not start without them. Elsewhere (CI) Chrome keeps its sandbox.
container=""
case "${CHROME_BIN:-}" in *chrome_wrapper.sh) container=1 ;; esac
if [ "$(id -u)" = 0 ]; then container=1; fi
if [ "$(uname -s)" = "Linux" ] && [ -n "$container" ]; then
  exec "$BIN" --no-sandbox --disable-dev-shm-usage "$@"
else
  exec "$BIN" "$@"
fi
