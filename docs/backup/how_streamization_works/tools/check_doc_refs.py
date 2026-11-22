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

With --fix it also repairs them, by taking the code an old reference pointed at in a base
revision and finding that same code in the working tree. Identity, not arithmetic offsets,
so a symbol that moved to another file is followed there. A reference whose code now appears
in more than one place, or nowhere, is left alone and reported: those are the ones where the
code itself changed and the surrounding prose probably has to change with it.

Usage:
    python .../check_doc_refs.py                 # errors only; exit 1 if any
    python .../check_doc_refs.py -v              # and the judgement calls
    python .../check_doc_refs.py --fix --since HEAD~3    # re-anchor against that revision
    python .../check_doc_refs.py --fix --since HEAD~3 --dry-run
"""
from __future__ import annotations

import argparse
import ast
import pathlib
import re
import subprocess
import sys

DOCS = pathlib.Path(__file__).resolve().parent.parent     # the course folder
# Found by walking up, not as DOCS.parent: moving the course one directory deeper made
# every source path unresolvable, and unresolvable anchors are skipped -- the run then
# reported "no stale references" after checking 0 of them.
ROOT = next((d for d in DOCS.parents if (d / "pyproject.toml").is_file()), DOCS.parent)
EXTRA_DOCS = ["README.md", "README_zh.md", "PLAN.md"]
SEARCH_DIRS = ["streamization", "streamization/registry", "streamization/registry/handlers",
               "streamization/registry/recipes", "model_zoo", "tests", ""]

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


# --------------------------------------------------------------------------------------
# --fix: re-anchor references against a base revision
# --------------------------------------------------------------------------------------

# Renames applied to the old source before matching. A rename makes the old text unfindable,
# so without this every reference into a renamed symbol looks like "the code changed".
# Extend this when a refactor renames things; a stale entry is harmless.
RENAMES: dict[str, str] = {}

refusals: list[str] = []
repairs: list[str] = []


def _git_show(rev: str, path: str) -> list[str] | None:
    r = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=ROOT,
                       capture_output=True, text=True)
    return r.stdout.split("\n") if r.returncode == 0 else None


def _apply_renames(text: str) -> str:
    if not RENAMES:
        return text
    pat = re.compile(r"\b(" + "|".join(sorted(map(re.escape, RENAMES), key=len, reverse=True)) + r")\b")
    return pat.sub(lambda m: RENAMES[m.group(1)], text)


def _candidates() -> list[str]:
    out = []
    for d in SEARCH_DIRS:
        base = ROOT / d if d else ROOT
        if base.is_dir():
            out += [p.relative_to(ROOT).as_posix() for p in sorted(base.glob("*.py"))]
    return sorted(set(out))


def _locate(old_lines: list[str], a: int, b: int) -> list[tuple[str, int, int]]:
    """Where do old lines a..b live now? Compares non-blank lines only, ignoring indentation."""
    core = [_apply_renames(l).strip() for l in old_lines[a - 1:b] if l.strip()]
    if not core:
        return []
    hits = []
    for rel in _candidates():
        src = lines_of(ROOT / rel)
        nb = [(i + 1, l.strip()) for i, l in enumerate(src) if l.strip()]
        for j in range(len(nb) - len(core) + 1):
            if [t for _, t in nb[j:j + len(core)]] == core:
                # no break: the same few lines often appear twice in one file (the two
                # padding='same' checks, the two pad_value lines), and collapsing them
                # onto the first match would silently merge two distinct references
                hits.append((rel, nb[j][0], nb[j + len(core) - 1][0]))
    return hits


def _matches_here(p: pathlib.Path, na: int, nb_: int, old: list[str], oa: int, ob: int) -> bool:
    """Does `p`'s lines na..nb_ still hold what old lines oa..ob held?"""
    want = [_apply_renames(l).strip() for l in old[oa - 1:ob] if l.strip()]
    src = lines_of(p)
    if not want or nb_ > len(src):
        return False
    got = [l.strip() for l in src[na - 1:nb_] if l.strip()]
    return got == want


def _short(rel: str) -> str:
    return rel[len("streamization/"):] if rel.startswith("streamization/") else rel


def fix(since: str, dry_run: bool) -> None:
    """Rewrite `file.py:A-B` references that the base revision can explain."""
    old_cache: dict[str, list[str] | None] = {}

    def old_of(name: str) -> list[str] | None:
        p = resolve(name)
        if p is None:
            return None
        rel = p.relative_to(ROOT).as_posix()
        if rel not in old_cache:
            old_cache[rel] = _git_show(since, rel)
        return old_cache[rel]

    for md in docs():
        text = md.read_text()
        original = text

        def repl(m: re.Match) -> str:
            name, parts = m.group(1), m.group(2)
            p = resolve(name)
            if p is None:
                return m.group(0)
            src = lines_of(p)
            # Whether the reference still *looks* valid is not the question -- after a line
            # shift it points at real but wrong code. The question is where the code it named
            # at `since` lives now, so every reference is re-resolved.
            still_valid = all(
                1 <= int(q.split("-")[0]) and int(q.split("-")[-1]) <= len(src)
                and any(src[i - 1].strip()
                        for i in range(int(q.split("-")[0]), int(q.split("-")[-1]) + 1))
                for q in (t.strip() for t in parts.split(",")))

            old = old_of(name)
            if old is None:
                if not still_valid:
                    refusals.append(f"{md.name}: {name} does not exist at {since}")
                return m.group(0)

            new_parts, files = [], set()
            for part in parts.split(","):
                part = part.strip()
                a = int(part.split("-")[0])
                b = int(part.split("-")[-1])
                if b > len(old):
                    if not still_valid:
                        refusals.append(f"{md.name}: {name}:{part} is past the end of {name} "
                                        f"at {since} too")
                    return m.group(0)
                if _matches_here(p, a, b, old, a, b):
                    new_parts.append(part)            # still the same code; leave it alone
                    files.add(p.relative_to(ROOT).as_posix())
                    continue
                hits = _locate(old, a, b)
                if len(hits) != 1:
                    what = "no longer exists" if not hits else f"now appears in {len(hits)} places"
                    msg = (f"{md.name}: {name}:{part} {what}; the code changed -- "
                           f"check the prose around it")
                    (refusals if not still_valid else notes).append(msg)
                    return m.group(0)
                rel, x, y = hits[0]
                files.add(rel)
                new_parts.append(str(x) if x == y and "-" not in part else f"{x}-{y}")
            if len(files) > 1:
                refusals.append(f"{md.name}: {name}:{parts} now spans {len(files)} files "
                                f"({', '.join(sorted(_short(f) for f in files))}); split it by hand")
                return m.group(0)
            rel = files.pop()
            # keep however the doc already spells the file when it has not moved, so a
            # correct reference is never churned just to normalise its prefix
            spelling = name if resolve(name) == ROOT / rel else _short(rel)
            new = f"{spelling}:{', '.join(new_parts)}"
            if new == m.group(0):
                return m.group(0)                     # already anchored correctly
            repairs.append(f"{md.name}: {name}:{parts} -> {new}")
            return new

        # Prose first, while the block headers still spell the file the prose was written
        # against; rewriting the headers first would lose that.
        text = _fix_prose_in(md, text, since, old_of)
        text = CHAIN.sub(repl, text)
        if text != original and not dry_run:
            md.write_text(text)


def _fix_prose_in(md: pathlib.Path, text: str, since: str, old_of) -> str:
    """Re-anchor "Lines 36-43" / "第 36-43 行", which are relative to the block above them."""
    out, cur = [], None
    for line in text.split("\n"):
        h = HDR.match(line.strip())
        if h:
            cur = h.group(1)
            out.append(line)
            continue
        if cur is None or NAMES_OWN_TARGET.search(line):
            out.append(line)
            continue

        def repl(m: re.Match) -> str:
            a = int(m.group(1) or m.group(3))
            b = int(m.group(2) or m.group(4) or a)
            p = resolve(cur)
            old = old_of(cur) if p is not None else None
            if old is None or b > len(old):
                return m.group(0)
            if p is not None and _matches_here(p, a, b, old, a, b):
                return m.group(0)                      # still the same code
            hits = _locate(old, a, b)
            if len(hits) != 1:
                what = "no longer exists" if not hits else f"now appears in {len(hits)} places"
                refusals.append(f"{md.name}: '{m.group(0)}' ({cur}) {what}; the code changed "
                                f"-- check the prose around it")
                return m.group(0)
            rel, x, y = hits[0]
            if p is None or ROOT / rel != p:
                # The shorthand means "the file this section quotes". Renumbering it would
                # silently point at the wrong file, so it has to name the file instead.
                refusals.append(f"{md.name}: '{m.group(0)}' now lives in {_short(rel)}:{x}-{y}, "
                                f"not {cur}; write the file name rather than a bare number")
                return m.group(0)
            new_txt = (f"第 {x}-{y} 行" if m.group(1) or m.group(2) else
                       f"{m.group(0).split()[0]} {x}-{y}")
            if x == y:
                new_txt = f"第 {x} 行" if m.group(1) or m.group(2) else f"{m.group(0).split()[0]} {x}"
            repairs.append(f"{md.name}: '{m.group(0)}' -> '{new_txt}' ({cur})")
            return new_txt

        out.append(PROSE.sub(repl, line))
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="also print judgement calls that are usually fine")
    ap.add_argument("--fix", action="store_true",
                    help="re-anchor stale references against --since")
    ap.add_argument("--since", metavar="REV",
                    help="the revision the references were written against, e.g. HEAD~3")
    ap.add_argument("--dry-run", action="store_true",
                    help="with --fix, report what would change without writing")
    args = ap.parse_args()

    if args.fix:
        if not args.since:
            ap.error("--fix needs --since REV (the revision the references still match)")
        fix(args.since, args.dry_run)
        verb = "would repair" if args.dry_run else "repaired"
        print(f"  {verb} {len(repairs)} reference(s) against {args.since}")
        for r in repairs if args.verbose or args.dry_run else []:
            print(f"    {r}")
        if refusals:
            print(f"\n  left alone, {len(refusals)} reference(s) the base revision cannot explain:")
            for r in dict.fromkeys(refusals):
                print(f"    {r}")
        print()
        _lines_cache.clear()          # re-read the docs we just rewrote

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
