---
name: test-a-feature
description: Decide and run the right amount of testing after a code change in this repo (fast subset, targeted checks, full suite, long property search, coverage). Use when a feature or fix is finished and needs verifying before a commit or PR, or when asked how much to test. Not for writing new tests from scratch or for mutation testing.
---

# Testing a finished change

The guide is `docs/testing_guide.md` (zh: `docs/testing_guide_zh.md`): read its layer table and its
"Layer 2" table, they are the source of truth. This skill is how to apply them. Commands run from the repo
root with `.venv/bin/python`, and always with `-p no:logging -p no:warnings`.

## 1. Look at what changed

```bash
git status --short && git diff --stat HEAD
```

Name the areas touched: `analysis.py`, `builder.py`, `steady.py`, `registry/` (handlers, recipes, tables),
`ops/`, `export.py` / `rewrite.py` / `rnn_ops.py`, `model_zoo/`, tests only, docs only.

## 2. Pick the layers

- Layer 0, always while iterating: `-k <name of the new or touched tests>`.
- Layer 1, always before reporting done: the fast subset (`-m "not slow"`, about a minute).
- Layer 2, by area (see the guide's table):
  - a registry builtin was added, removed, renamed or an error reworded: `tests/regen_registry_golden.py`, review the
    diff, update the pinned counts in `tests/test_registry_tables.py`;
  - a new op: it needs a `@register` model in `model_zoo/`, and any test that registers ops uses `scoped()`;
  - `steady.py` or the builder: `tests/test_steady.py` and `tests/test_differential.py`;
  - quantized / PT2E code: `tests/test_pt2e.py` and `tests/test_quant_handlers.py`.
- Layer 3, the full suite: when analysis, builder or `steady.py` changed, or the user asks for a merge-ready check.
  Run it in the background (several minutes) and do not poll it.
- Layer 4, long property search (`STREAMIZATION_EXAMPLES=1500` on the property / differential / metamorphic
  tests): only when streaming semantics changed. Say it can take up to an hour and ask before starting it.
- Layer 5, coverage: after writing tests for new code, to see branches that never ran. Needs `pytest-cov`
  (`uv pip install pytest-cov`); ask before installing.

Never run `examples/gtcrn_*.py` unprompted, and `network` tests are not part of this.

## 3. Check the tests themselves can fail

Before trusting a green run on new tests:

- A stream-vs-offline comparison does not catch a wrong default or a wrongly passed argument: pin the spec
  fields or compare against an independent reference.
- Pin state dtype and `init_value`, not only the stream.
- A new rejection test must reach the error: probes that change the sequence length and `torch.fx` filling in
  keyword defaults make many error paths unreachable.
- Try more than one chunking (hop 1 and one that does not divide the length) and test the flush.

If a new test passes on the old code too, it tests nothing: say so rather than reporting it as coverage.

## 4. Report

State which layers ran, their result, and which you skipped and why (for example "full suite not run: only
`registry/handlers/helpers.py` comments changed"). Do not call a change verified on layer 0 alone. Do not
commit, push or open a PR unless asked.
