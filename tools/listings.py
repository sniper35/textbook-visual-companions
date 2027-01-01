#!/usr/bin/env python3
"""Copy code regions from source files into a page's listings, so the page shows code that ran.

    python3 tools/listings.py --write books/sutton-barto-rl/ch02.html # rewrite explicitly
    python3 tools/listings.py --check books/*/ch*.html               # exit 1 if any listing is stale

The default is read-only checking. Options may appear before or after page paths.

In the page:    <pre class="listing" data-lang="py" data-src="code/ch02_examples.py#eps_greedy"></pre>
In the source:  # [region: eps_greedy]  ...code...  # [end]        (// for C-family files)
The path is relative to the page's folder. The region is dedented and HTML-escaped. Without a
#region the whole file is used. Run this after editing a source file; never edit a listing by hand.
"""
import argparse
import html
import re
import sys
import textwrap
from pathlib import Path

PRE = re.compile(r'(<pre class="listing(?: [^"]*)?"[^>]*\bdata-src="([^"#]+)(?:#([\w-]+))?"[^>]*>)(.*?)(</pre>)', re.S)


def region(path: Path, name):
    text = path.read_text(encoding="utf-8")
    if not name:
        return text.rstrip("\n")
    m = re.search(r"^[ \t]*(?:#|//) \[region: %s\][^\n]*\n(.*?)^[ \t]*(?:#|//) \[end\]" % re.escape(name), text, re.S | re.M)
    if not m:
        raise SystemExit(f"{path}: no region '{name}'")
    return textwrap.dedent(m.group(1)).rstrip("\n")


def fill(page: Path):
    src = page.read_text(encoding="utf-8")
    count = 0

    def sub(m):
        nonlocal count
        count += 1
        return m.group(1) + html.escape(region(page.parent / m.group(2), m.group(3)), quote=False) + m.group(5)

    return src, PRE.sub(sub, src), count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Check without writing (default)")
    modes.add_argument("--write", action="store_true", help="Explicitly update embedded listings")
    parser.add_argument("pages", nargs="+", type=Path)
    args = parser.parse_args(argv)
    # Validate every input before the first write, including missing listing regions.
    try:
        pages = [(page, *fill(page)) for page in args.pages]
    except OSError as exc:
        parser.exit(1, f"listings: {exc}\n")
    stale = 0
    for page, old, new, count in pages:
        if not args.write:
            if old != new:
                stale += 1
                print(f"{page}: listings are stale; run tools/listings.py --write {page}")
        else:
            page.write_text(new, encoding="utf-8")
            print(f"{page}: {count} listings filled")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
