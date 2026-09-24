#!/usr/bin/env python3
"""Check the line references in how_streamization_works/ against the source.

The course anchors its prose to exact lines, which makes it precise and makes it rot the
moment anything moves. This checks four kinds of reference, in the order they were found to
break during the registry refactor -- each earlier check was blind to the next kind:

  1. `file.py:12` and `file.py:12-20`, including chains: `file.py:12, 30-33, 44`.
     A chain's tail is the easy one to miss, because only its head looks like a reference.
  2. The symbol the prose names beside a reference. A line number can exist, sit on real
     code, and still name the wrong function -- that is what happens when a refactor moves
     code between files that contain similar-looking helpers.
  3. The prose shorthand "Lines 36-43" / "第 36-43 行", which names a line of whatever file
     the surrounding section quotes and so matches none of the patterns above.
  4. The `# streamization/<file>:<lines>` header of a quoted code block, against the code
     the block actually quotes.

Usage:
    python how_streamization_works/tools/check_doc_refs.py       # errors only; exit 1 if any
    python how_streamization_works/tools/check_doc_refs.py -v    # and the judgement calls
"""
from __future__ import annotations

import argparse
import ast
import pathlib
import re
import sys

DOCS = pathlib.Path(__file__).resolve().parent.parent     # how_streamization_works/
ROOT = DOCS.parent                                        # the repository root
EXTRA_DOCS = ["README.md", "README_zh.md", "PLAN.md"]
SEARCH_DIRS = ["streamization", "streamization/registry", "model_zoo", "tests", ""]

errors: list[str] = []
notes: list[str] = []


def err(msg: str) -> None:
    errors.append(msg)


def note(msg: str) -> None:
    notes.append(msg)


def docs() -> list[pathlib.Path]:
    return sorted(DOCS.glob("*.md")) + [ROOT / n for n in EXTRA_DOCS if (ROOT / n).is_file()]


_file_cache: dict[str, pathlib.Path | None] = {}


def resolve(name: str) -> pathlib.Path | None:
    """Find `axis.py` / `registry/window.py` / `streamization/builder.py` in the tree."""
    if name not in _file_cache:
        hit = None
        for d in SEARCH_DIRS:
            p = (ROOT / d / name) if d else (ROOT / name)
            if p.is_file():
                hit = p
                break
        _file_cache[name] = hit
    return _file_cache[name]


_lines_cache: dict[pathlib.Path, list[str]] = {}


def lines_of(p: pathlib.Path) -> list[str]:
    if p not in _lines_cache:
        _lines_cache[p] = p.read_text().split("\n")
    return _lines_cache[p]


_span_cache: dict[pathlib.Path, dict[str, list[tuple[int, int]]]] = {}


def spans(p: pathlib.Path) -> dict[str, list[tuple[int, int]]]:
    """{symbol: [(first line, last line)]} for defs, classes and module-level assignments."""
    if p not in _span_cache:
        out: dict[str, list[tuple[int, int]]] = {}
        try:
            tree = ast.parse(p.read_text())
        except SyntaxError:
            _span_cache[p] = out
            return out
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.setdefault(n.name, []).append((n.lineno, n.end_lineno or n.lineno))
            elif isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        out.setdefault(t.id, []).append((n.lineno, n.end_lineno or n.lineno))
        _span_cache[p] = out
    return _span_cache[p]


def defined_anywhere(sym: str) -> list[str]:
    hits = []
    for d in SEARCH_DIRS:
        base = ROOT / d if d else ROOT
        if not base.is_dir():
            continue
        for p in sorted(base.glob("*.py")):
            if sym in spans(p):
                hits.append(p.relative_to(ROOT).as_posix())
    return hits


# --------------------------------------------------------------------------------------
# 1. file.py:N, chains included
# --------------------------------------------------------------------------------------

CHAIN = re.compile(
    r"\b((?:streamization/|model_zoo/|tests/)?[\w/]+\.py):(\d+(?:-\d+)?(?:,\s*\d+(?:-\d+)?)*)")


def check_anchors() -> int:
    n = 0
    for md in docs():
        for m in CHAIN.finditer(md.read_text()):
            p = resolve(m.group(1))
            if p is None:
                continue
            src = lines_of(p)
            for part in m.group(2).split(","):
                part = part.strip()
                a = int(part.split("-")[0])
                b = int(part.split("-")[-1])
                n += 1
                if a < 1 or b > len(src):
                    err(f"{md.name}: {m.group(1)}:{part} is past the end of the file "
                        f"({len(src)} lines)")
                elif not any(src[i - 1].strip() for i in range(a, b + 1)):
                    err(f"{md.name}: {m.group(1)}:{part} lands on blank lines")
    return n


# --------------------------------------------------------------------------------------
# 2. the symbol named beside a reference
# --------------------------------------------------------------------------------------

SYM_REF = [
    re.compile(r"`([A-Za-z_][\w.]*)`\s*[（(]`((?:streamization/)?[\w/]+\.py):(\d+)(?:-(\d+))?`"),
    re.compile(r"`((?:streamization/)?[\w/]+\.py):(\d+)(?:-(\d+))?`\s*`([A-Za-z_][\w.]*)`"),
]


def check_symbols() -> int:
    n = 0
    for md in docs():
        text = md.read_text()
        for idx, pat in enumerate(SYM_REF):
            for m in pat.finditer(text):
                if idx == 0:
                    sym, name, a, b = m.group(1), m.group(2), m.group(3), m.group(4)
                else:
                    sym, name, a, b = m.group(4), m.group(1), m.group(2), m.group(3)
                sym = sym.split(".")[-1]
                # ALL-CAPS names are Kind members and constants, written as shorthand for a
                # concept rather than as a pointer to a definition
                if sym.isupper() or not re.fullmatch(r"[A-Za-z_]\w*", sym):
                    continue
                p = resolve(name)
                if p is None:
                    continue
                src = lines_of(p)
                a = int(a)
                b = int(b) if b else a
                if b > len(src):
                    continue                     # already reported by check_anchors
                n += 1
                sp = spans(p).get(sym)
                if sp and any(lo <= a and b <= hi for lo, hi in sp):
                    continue                     # inside the symbol -- the usual case
                window = "\n".join(src[a - 1:b])
                if re.search(rf"\b{re.escape(sym)}\b", window):
                    continue                     # a use site, which is a fair thing to point at
                if sp:
                    note(f"{md.name}: `{sym}` -> {name}:{a}-{b} is outside its span "
                         f"({', '.join(f'{lo}-{hi}' for lo, hi in sp)})")
                elif defined_anywhere(sym):
                    err(f"{md.name}: `{sym}` -> {name}:{a}-{b}, but {sym} is defined in "
                        f"{', '.join(defined_anywhere(sym))} and is not mentioned there")
    return n


# --------------------------------------------------------------------------------------
# 3. the prose shorthand
# --------------------------------------------------------------------------------------

HDR = re.compile(r"^# streamization/([\w/]+\.py):(\d+)(?:-(\d+))?$")
PROSE = re.compile(r"(?:第 (\d+)(?:-(\d+))? 行|\b[Ll]ines? (\d+)(?:-(\d+))?\b)")
# prose that names its own target: the surrounding code block is not the subject
NAMES_OWN_TARGET = re.compile(r"\.(txt|md|json|csv)\b|\b[\w/]+\.py\b|report |examples/")


def check_prose() -> int:
    n = 0
    for md in docs():
        cur: tuple[str, int, int] | None = None
        for i, line in enumerate(lines_of(md), 1):
            h = HDR.match(line.strip())
            if h:
                cur = (h.group(1), int(h.group(2)), int(h.group(3) or h.group(2)))
                continue
            if cur is None:
                continue
            for m in PROSE.finditer(line):
                a = int(m.group(1) or m.group(3))
                b = int(m.group(2) or m.group(4) or a)
                f, lo, hi = cur
                p = resolve(f)
                if p is None:
                    continue
                if NAMES_OWN_TARGET.search(line):
                    continue
                n += 1
                if b > len(lines_of(p)):
                    err(f"{md.name}:{i}: '{m.group(0)}' is past the end of {f} "
                        f"({len(lines_of(p))} lines)")
                elif not (lo <= a and b <= hi):
                    note(f"{md.name}:{i}: '{m.group(0)}' is outside the quoted block "
                         f"{f}:{lo}-{hi}")
    return n


# --------------------------------------------------------------------------------------
# 4. quoted code blocks against their header
# --------------------------------------------------------------------------------------


def check_blocks() -> int:
    n = 0
    for md in docs():
        src = lines_of(md)
        i = 0
        while i < len(src):
            h = HDR.match(src[i].strip())
            if h and i and src[i - 1].startswith("```"):
                j = i + 1
                while j < len(src) and not src[j].startswith("```"):
                    j += 1
                quoted = [l.strip() for l in src[i + 1:j] if l.strip()]
                p = resolve(h.group(1))
                if quoted and p is not None:
                    a = int(h.group(2))
                    file_lines = lines_of(p)
                    if a <= len(file_lines):
                        n += 1
                        # the docs add explanatory comments and sometimes elide lines, so
                        # only the first quoted line is checked -- it pins the start exactly
                        if file_lines[a - 1].strip() != quoted[0]:
                            note(f"{md.name}: block at {h.group(1)}:{a} starts with "
                                 f"{file_lines[a - 1].strip()[:50]!r}, "
                                 f"quoted {quoted[0][:50]!r}")
            i += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="also print judgement calls that are usually fine")
    args = ap.parse_args()

    counts = {
        "anchors (file.py:N, chains expanded)": check_anchors(),
        "symbol/anchor pairs": check_symbols(),
        "prose line shorthand": check_prose(),
        "quoted code blocks": check_blocks(),
    }
    for label, n in counts.items():
        print(f"  checked {n:>5}  {label}")

    if errors:
        print(f"\n{len(errors)} error(s):")
        for e in errors:
            print(f"  {e}")
    if notes:
        if args.verbose:
            print(f"\n{len(notes)} note(s) -- judgement calls, usually fine:")
            for x in notes:
                print(f"  {x}")
        else:
            print(f"\n{len(notes)} note(s); re-run with -v to see them")
    if not errors:
        print("\nno stale references")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
