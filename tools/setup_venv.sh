#!/usr/bin/env bash
# Build the repository's Python environment with uv: .venv at the root of the main
# checkout (shared by its worktrees), Python 3.13, packages from requirements-checks.txt.
# Rerun after editing that file. Use it as .venv/bin/python, or `source .venv/bin/activate`.
# VENV=/some/path overrides the location.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
COMMON="$(git -C "$HERE" rev-parse --path-format=absolute --git-common-dir)"
VENV="${VENV:-$(dirname "$COMMON")/.venv}"
command -v uv >/dev/null || { echo "uv not found: https://docs.astral.sh/uv/" >&2; exit 1; }
[ -x "$VENV/bin/python" ] || uv venv --python 3.13 "$VENV"
uv pip install --python "$VENV/bin/python" -r "$HERE/requirements-checks.txt"
"$VENV/bin/python" -c 'import numpy, scipy, torch, sklearn, cvxpy; print("ok", numpy.__version__, scipy.__version__, torch.__version__, sklearn.__version__, cvxpy.__version__)'
echo "venv: $VENV"
