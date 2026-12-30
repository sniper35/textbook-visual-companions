#!/usr/bin/env python3
"""Every check that needs no Python packages.

    python3 tools/check.py             # listings match the code that ran, links work, the site has every file it needs
    python3 tools/check.py --tests     # also the engine's tests (Node and Chrome)
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import listings  # noqa: E402
import publish_site  # noqa: E402
import ref_scan  # noqa: E402


def main():
    pages = sorted((ROOT / "books").glob("*/*.html"))
    failed = []
    if listings.main(["--check", *map(str, pages)]):
        failed.append("listings")
    dead = [f"{p.relative_to(ROOT)}: {rule}: {ref}" for p in pages for rule, _, ref in ref_scan.links(p)]
    print("\n".join(dead))
    if dead:
        failed.append(f"{len(dead)} links")
    if publish_site.publish(ROOT):
        failed.append("site")
    if "--tests" in sys.argv[1:] and subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], cwd=ROOT).returncode:
        failed.append("tests")
    print(f"{len(pages)} pages: " + ("FAILED: " + ", ".join(failed) if failed else "all checks passed"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
