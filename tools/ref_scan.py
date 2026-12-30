#!/usr/bin/env python3
"""References that cannot be right, read from the files alone (no browser):

    python3 tools/ref_scan.py [books/<book>/<page>.html ...]        # without pages: the whole library

  dead-link    a link to a local file that does not exist
  dead-anchor  a link to an id that the target page does not have
  scene-ref    "Scene 9" on a page with 8 scenes, unless the sentence names another page or chapter; a link "Scene 9" to the figure of Scene 8
  book-page    one numbered item of the book cited at two different book pages (Theorem 2.3 on p. 45 and on p. 47)

Prints `page rule where: detail`. tools/check.py fails on dead links; the other findings are hints.
"""
import html
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RULES = {"dead-link", "dead-anchor", "scene-ref", "book-page"}
ITEM = re.compile(r"(Theorem|Definition|Lemma|Proposition|Corollary|Example|Figure|Fig\.|Table|Algorithm|Remark|Exercise|Listing)"
                  r"\s+([A-Z]?\d+(?:[.\-–]\d+)*[a-z]?)(?:\s*\([^()]{0,40}\))?[,;]?\s*\(?(?:book\s+)?p\.\s*(\d+)")
ELSEWHERE = re.compile(r"chapter|appendix|\bch\.?\s*\d|\bpage\b|companion|\bsection\b|part \d|\bapp [A-Z]\b|\bhalf\b|§", re.I)


@lru_cache(maxsize=None)
def source(page):
    return page.read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def scripts(page):
    own = re.compile(re.escape(page.stem) + r"(-(?!data)\w+)?\.js$")
    return "\n".join(f.read_text(encoding="utf-8") for f in sorted((page.parent / "assets").glob(page.stem + "*.js")) if own.match(f.name))


def text(src):
    src = re.sub(r"<(script|style)\b.*?</\1>", "", src, flags=re.S).replace("</b>", " </b>")   # "Scene 1" and the title after it are two words
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"</(p|li|div|h\d|figcaption|td|summary)>", " \u2029 ", src))))


@lru_cache(maxsize=None)
def ids(page):
    return set(re.findall(r"""\bid=["']([^"'$]+)["']""", source(page) + scripts(page))) | set(re.findall(r"""\bid:\s*["']([^"']+)["']""", scripts(page)))


def refs(page):
    found = re.findall(r'<a\b[^>]*?\shref="([^"]+)"', source(page)) + re.findall(r"""<a\b[^>]*?\shref=\\?["']([^"'\\$]+)\\?["']""", scripts(page))
    return [r for r in dict.fromkeys(found) if not re.match(r"\w+:", r) and "${" not in r]


def links_to(page, targets):
    return any((page.parent / re.split("[?#]", html.unescape(r))[0]).resolve() in targets for r in refs(page))


def links(page):
    out = []
    for ref in refs(page):
        file, _, anchor = html.unescape(ref).partition("#")
        file = file.split("?")[0]
        target = (page.parent / file).resolve() if file else page
        if not target.exists():
            out.append(["dead-link", "", ref])
        elif anchor and target.suffix == ".html" and not re.match(r"\w+=", anchor) and anchor not in ids(target):
            out.append(["dead-anchor", "", ref])
    return out


@lru_cache(maxsize=None)
def scene_numbers(page):
    return {i: int(n) for i, n in re.findall(r'<figure[^>]*\bid="(s-[^"]+)"[^>]*>\s*<figcaption>\s*<b>Scene\s*(\d+)</b>', source(page))}


def scene_refs(page):
    own, out = scene_numbers(page), []
    both = source(page) + scripts(page)
    link = re.compile(r"""<a\b[^>]*?\shref=\\?["']([^"'\\$]*)#(s-[^"'\\$]+)\\?["'][^>]*>([^<]*)</a>""")
    for file, anchor, words in dict.fromkeys(link.findall(both)):       # a linked "Scene 9" leads to the figure with that number
        target, said = (page.parent / file).resolve() if file else page, re.fullmatch(r"\s*Scene\s+(\d+)\s*", words)
        real = scene_numbers(target).get(anchor) if said and target.is_file() else None
        if real and real != int(said[1]):
            out.append(["scene-ref", f"Scene {said[1]}", f"links to {file}#{anchor}, which is Scene {real}"])
    if own:
        plain = [text(link.sub(lambda m: " " if "Scene" in m[3] else m[3], src)) for src in (source(page), scripts(page))]
        for sentence in re.split(r"(?<=[.?!])\s|\u2029", " \u2029 ".join(plain)):
            for m in re.finditer(r"\bScene\s+(\d+)\b(?!\.\d)", sentence):
                if int(m[1]) > max(own.values()) and not ELSEWHERE.search(sentence):
                    out.append(["scene-ref", f"Scene {m[1]} of {max(own.values())}", sentence.strip()[:160]])
    return out


@lru_cache(maxsize=None)
def cited(book):
    """{page: [detail, ...]}: each item with two book pages, reported on every page that does not carry the commonest one."""
    where = defaultdict(lambda: defaultdict(list))
    for page in sorted(book.glob("*.html")):
        for m in ITEM.finditer(text(source(page))):
            where[m[1].replace("Fig.", "Figure"), m[2]][int(m[3])].append(page)
    out = defaultdict(list)
    for (kind, no), at in where.items():
        if len(at) > 1:
            best = max(at, key=lambda k: (len(at[k]), -k))
            for p, pages in at.items():
                for page in set(pages) if p != best else ():
                    out[page].append(f"{kind} {no} on p. {p}, elsewhere p. {best} ({', '.join(sorted({q.stem for q in at[best]})[:3])})")
    return out


def scan(page):
    page = Path(page).resolve()
    return links(page) + scene_refs(page) + [["book-page", "", d] for d in cited(page.parent)[page]]


def main(argv):
    pages = [Path(a) for a in argv] or sorted((ROOT / "books").glob("*/*.html"))
    total = Counter()
    for page in pages:
        for rule, where, detail in scan(page):
            total[rule] += 1
            print(f"{page.resolve().relative_to(ROOT)} {rule} {where}: {detail}")
    print(f"{len(pages)} pages; " + (", ".join(f"{k} {n}" for k, n in total.most_common()) or "nothing found"))


if __name__ == "__main__":
    main(sys.argv[1:])
