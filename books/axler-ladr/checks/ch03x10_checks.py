#!/usr/bin/env python3
"""Check runner for ch03x10.

Reruns verify_ch03x10() from checks/ch03b_all_checks.py, so every assert behind the page runs again,
then compares its result with data/ch03x10-results.json, which the page shows.
"""
from pathlib import Path
import importlib.util
import json
import math

BDIR = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("ch03b_all_checks", BDIR / "checks" / "ch03b_all_checks.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
fresh = json.loads(json.dumps(mod.verify_ch03x10(), ensure_ascii=False))
stored = json.loads((BDIR / "data" / "ch03x10-results.json").read_text(encoding="utf-8"))


def same(a, b, path):
    num = (int, float)
    if isinstance(a, num) and isinstance(b, num) and not isinstance(a, bool) and not isinstance(b, bool):
        # rel 1e-6: ill-conditioned values such as cond_2 of the 8x8 Hilbert matrix (about 1.5e10)
        # move in the 8th digit between machines; anything the page states is far coarser.
        assert math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9), (path, a, b)
    elif isinstance(a, dict) and isinstance(b, dict):
        assert a.keys() == b.keys(), (path, sorted(a), sorted(b))
        for k in a:
            same(a[k], b[k], path + "." + k)
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), (path, len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, path + "[" + str(i) + "]")
    else:
        assert a == b, (path, a, b)


same(fresh, stored, "ch03x10")
assert len(stored["summary_rows"]) >= 4
print("ch03x10_checks: PASS")
