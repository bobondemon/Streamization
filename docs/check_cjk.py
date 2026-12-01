"""Report CJK characters left in the English edition of the book.

Usage: python3 docs/check_cjk.py [paths...]   (default: docs/_en)

Prints one line per offending line and exits 1 if there is any. The only allowed
leftovers are the language-switch labels that point back to the Chinese edition.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

CJK = re.compile(r"[　-〿㐀-鿿＀-￯]")
ALLOW = re.compile(r"🌐 中文|>中文<|'中文'|\"中文\"")
SUFFIXES = {".qmd", ".md", ".yml", ".html", ".css"}


def scan(path: Path) -> int:
    hits = 0
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if CJK.search(ALLOW.sub("", line)):
            print(f"{path}:{i}: {line.strip()[:100]}")
            hits += 1
    return hits


def main(args: list) -> int:
    roots = [Path(a) for a in args] or [Path(__file__).parent / "_en"]
    hits = 0
    for root in roots:
        files = [root] if root.is_file() else sorted(root.rglob("*"))
        for f in files:
            if f.is_file() and f.suffix in SUFFIXES and not {"_site", ".quarto"} & set(f.parts):
                hits += scan(f)
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
