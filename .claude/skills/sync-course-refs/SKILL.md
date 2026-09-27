---
name: sync-course-refs
description: Re-anchor docs/how_streamization_works/'s line references after streamization/ or model_zoo/ source has moved. Use when source was refactored, renamed or split and the course still points at the old lines, or when check_doc_refs.py reports errors. Not for writing new course content.
---

# Re-anchoring the course after a source change

`docs/how_streamization_works/` pins its prose to exact source lines — around 1800 anchors. Any
change to `streamization/` or `model_zoo/` that moves a line invalidates them, and nothing
in the course itself changed, so there is no diff to review. The trigger is **source moving**,
not the docs being edited.

## Run the tool first

Most of the work is mechanical and belongs to the script, not to you:

```bash
.venv/bin/python docs/how_streamization_works/tools/check_doc_refs.py --fix --since <rev> --dry-run
```

`<rev>` is the last revision where the references were still correct — usually the commit
before the refactor, or `git merge-base main HEAD`. Read the dry run, then drop `--dry-run`.

It re-resolves each reference by finding the code the old line range held, so a symbol that
moved to another file is followed there. It handles both `file.py:12-20` anchors and the
prose shorthand ("Lines 36-43", "第 36-43 行"). It leaves a reference alone when that code is
still where the reference says, so a run against an unchanged tree changes nothing.

Then verify:

```bash
.venv/bin/python docs/how_streamization_works/tools/check_doc_refs.py -v
```

## What the tool hands back to you

**Refusals.** The script refuses rather than guesses when the old code now appears in more
than one place, nowhere, or across several files. Read the section and decide; do not just
pick a plausible line. Two shapes are common:

- *The code changed*, so the prose around the reference usually has to change with it.
- *One line of it is now duplicated.* A chain like `analysis.py:113, 194, 292` — three sites
  that all read `if spec.extra.get("placeholder"):` — is refused whole, because no single
  line identifies which is which. The surrounding text usually makes the order obvious.

**Renames.** The matcher compares source text, so a renamed symbol makes its own references
unfindable and every one of them turns into a refusal. Fill in `RENAMES` at the top of the
script (`{"_old_name": "new_name"}`) and re-run — that converts a pile of refusals back into
automatic repairs.

**Notes** (`-v`). Judgement calls that are usually fine: prose pointing elsewhere in the same
file, a quoted block whose first line the author simplified. Scan them; do not chase them.

## The parts the script cannot do

- **Symbols quoted in the prose and in code blocks.** A rename leaves the course showing an
  API that no longer exists. Grep the old names across `docs/how_streamization_works/`,
  `README*.md` and `PLAN.md`, including inside quoted code.
- **Prose whose claim is now false.** A reference can be re-anchored and still mislead — after
  the registry refactor, ch18 told the reader to "add a branch to `emit_window_compute`", a
  function that no longer has branches. Wherever the mechanism changed, read the paragraph.
- **Prose shorthand whose target moved to another file.** "Lines 46-47" means *the file this
  section quotes*, so renumbering it would silently point at the wrong file. The script
  refuses these with "write the file name rather than a bare number" — do that, and put the
  file in the sentence.
- **Both languages.** Every chapter has a `_zh` twin. The zh wording differs, so a replacement
  that works on one often misses the other; check each file's count rather than assuming.

## Before you are done

Run the course's executable examples and compare against the output printed in the chapter —
that catches an API change no line number can:

```bash
.venv/bin/python - <<'PY'
import pathlib, re, warnings
warnings.simplefilter("ignore")
md = pathlib.Path("docs/how_streamization_works/ch18_limitations_roadmap_and_extending.md").read_text()
blocks = [b for b in re.findall(r"```python\n(.*?)```", md, re.S)
          if not b.lstrip().startswith("# streamization/")]   # skip quoted source
ns = {}
for b in blocks:
    exec(compile(b, "<doc>", "exec"), ns)
PY
```

Then `.venv/bin/python -m pytest -q`, and check the tool exits 0.

## Do not

- Renumber by arithmetic offset. Code moves between files; offsets only work within one.
- Accept a repair you have not spot-checked. Verify a few anchors land on the symbol the
  prose names — `sed -n '217,229p'` beats trusting the diff.
- Touch a chapter whose subject file did not change. ch10 points into `analysis.py`; if that
  file was untouched, its references are already right.
