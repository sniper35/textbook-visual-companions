#!/usr/bin/env python3
"""Copy the files the public site needs into dist/site/.

    python3 tools/publish_site.py

Only committed or staged files that match PUBLIC are copied, so notes, plans, reviews, check scripts
and raw data stay out of the site unless someone adds them here. Exits 1 when a page needs a script,
stylesheet or picture that would not be published.
Links to pages that do not exist are printed as warnings.
"""
import posixpath
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent.parent
PUBLIC = re.compile(
    r"index\.html"
    r"|engine/[^/]+\.(?:js|css)"
    r"|books/[^/]+/[^/]+\.html"
    r"|books/[^/]+/book\.js"
    r"|books/[^/]+/assets/.+"
    r"|books/[^/]+/data/[^/]+\.(?:png|jpe?g|webp|gif|svg)"      # pictures a run made; the rest of data/ stays private
)
TAG = re.compile(r"""<(script|link|img|a)\b[^>]*?\s(?:src|href)=["']([^"']+)["']""")


def public_files(root: Path, *more: str) -> set[str]:
    """The files of the site. `more` goes to git ls-files: the gate also counts files that are not added yet."""
    listed = subprocess.run(["git", "ls-files", "-z", *more], cwd=root, capture_output=True, text=True, check=True)
    return {f for f in listed.stdout.split("\0") if PUBLIC.fullmatch(f) and (root / f).is_file()}


def unresolved(root: Path, files: set[str]) -> tuple[list[str], list[str]]:
    """References the site cannot serve: (needed to render a page, links to another page)."""
    needed, links = [], []
    for page in sorted(f for f in files if f.endswith(".html")):
        for tag, ref in TAG.findall((root / page).read_text(encoding="utf-8")):
            url = urlsplit(ref)
            if url.scheme or url.netloc or not url.path or "${" in ref:   # ${...}: a link built by script
                continue
            target = posixpath.normpath(posixpath.join(posixpath.dirname(page), unquote(url.path)))
            if target not in files and f"{target}/index.html" not in files:
                (links if tag == "a" else needed).append(f"{page} -> {ref}")
    return needed, links


def publish(root: Path) -> int:
    files = public_files(root)
    needed, links = unresolved(root, files)
    for line in links:
        print(f"warning: broken link: {line}")
    for line in needed:
        print(f"error: missing file: {line}", file=sys.stderr)
    if needed:
        return 1
    out = root / "dist" / "site"
    shutil.rmtree(out, ignore_errors=True)
    for name in files:
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, out / name)
    size = sum((out / name).stat().st_size for name in files)
    print(f"{len(files)} files, {size / 1e6:.0f} MB in {out.relative_to(root)}")
    return 0


if __name__ == "__main__":
    sys.exit(publish(ROOT))
