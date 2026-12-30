#!/usr/bin/env python3
"""Copy the files the website needs into dist/site/.

    python3 tools/publish_site.py

Only committed or staged files that match SITE are copied: the pages, their scripts and pictures, and the engine. Exits 1 when a
page needs a script, stylesheet or picture that the site would not have, or links to a page that does not exist.
.github/workflows/check.yml runs it and publishes the result with GitHub Pages.
"""
import posixpath
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SITE = re.compile(
    r"index\.html"
    r"|engine/[^/]+\.(?:js|css)"
    r"|books/[^/]+/(?:[^/]+\.html|book\.js|assets/.+)"
    r"|books/[^/]+/data/[^/]+\.(?:png|jpe?g|webp|gif|svg)"
)
TAG = re.compile(r"""<(?:script|link|img|a)\b[^>]*?\s(?:src|href)=["']([^"']+)["']""")


def site_files(root):
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, text=True, check=True)
    return {f for f in listed.stdout.split("\0") if SITE.fullmatch(f) and (root / f).is_file()}


def unresolved(root, files):
    """References of the pages to local files that the site would not have."""
    out = []
    for page in sorted(f for f in files if f.endswith(".html")):
        for ref in TAG.findall((root / page).read_text(encoding="utf-8")):
            url = urlsplit(ref)
            if url.scheme or url.netloc or not url.path or "${" in ref:       # ${...}: a link built by a script
                continue
            target = posixpath.normpath(posixpath.join(posixpath.dirname(page), unquote(url.path)))
            if target not in files and f"{target}/index.html" not in files:
                out.append(f"{page} -> {ref}")
    return out


def publish(root):
    files = site_files(root)
    missing = unresolved(root, files)
    for line in missing:
        print(f"error: not on the site: {line}", file=sys.stderr)
    if missing:
        return 1
    out = root / "dist" / "site"
    shutil.rmtree(out, ignore_errors=True)
    for name in files:
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, out / name)
    print(f"{len(files)} files, {sum((out / name).stat().st_size for name in files) / 1e6:.0f} MB in {out.relative_to(root)}")
    return 0


if __name__ == "__main__":
    sys.exit(publish(ROOT))
