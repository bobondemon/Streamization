---
name: test-a-feature
description: Decide and run the right amount of testing after a code change in this repo (fast subset, targeted checks, full suite, long property search, coverage). Use when a feature or fix is finished and needs verifying before a commit or PR, or when asked how much to test. Not for writing new tests from scratch or for mutation testing.
---

# Testing a finished change

Each layer is more expensive and more general than the one before: run the cheap ones all the time and climb
only when the change calls for it. Commands run from the repo root with `.venv/bin/python -m`, and always with
`-p no:logging -p no:warnings`.

## 1. Look at what changed

```bash
git status --short && git diff --stat HEAD
```

Name the areas touched: `analysis.py`, `builder.py`, `steady.py`, `registry/` (handlers, recipes, tables),
`ops/`, `export.py` / `rewrite.py` / `rnn_ops.py`, `model_zoo/`, tests only, docs only.

## 2. Pick the layers

| Layer | pytest arguments | Cost | Run it when |
|---|---|---|---|
| 0. Focused | `-k <name>` | seconds | always, while iterating |
| 1. Fast subset | `-m "not slow"` | 1-2 min | always, before reporting done (CI runs this on PRs) |
| 2. Targeted | the table below | varies | depending on the area |
| 3. Full suite | none | several minutes | analysis, builder or `steady.py` changed, or a merge-ready check was asked for |
| 4. Long search | with `STREAMIZATION_EXAMPLES=1500`: `tests/test_property_*.py tests/test_differential.py tests/test_metamorphic.py tests/test_analysis_empirical.py tests/test_error_paths.py` | up to an hour | streaming semantics changed (a new Kind, state type or chunking rule); ask before starting |
| 5. Coverage | `-m "not slow" --cov=streamization --cov-branch --cov-report=term-missing:skip-covered` | about 3 min | after writing tests for new code; needs `uv pip install pytest-cov`, ask before installing |

Run layer 3 in the background and do not poll it. Docs-only changes need no tests beyond rendering the book.

### Layer 2: by what changed

| Changed | Also do |
|---|---|
| a new op (handler, recipe) | a `@register` model in `model_zoo/`; extend `layer_specs` (`tests/test_property_fuzz.py`) and `_HOSTILE` (`tests/test_error_paths.py`) by hand; any test that registers ops uses `scoped()` |
| a registry builtin (add, remove, rename, reword an error) | `python tests/regen_registry_golden.py`, read the diff, update the pinned counts in `tests/test_registry_tables.py` |
| anything run on probes | keep it inside `_buffers_preserved`; run `tests/test_pt2e.py` and `tests/test_live_tensors.py` |
| `steady.py` or the builder | `tests/test_steady.py` and `tests/test_differential.py` (bit-exact; multi-channel 2D conv may differ by 1 ULP) |
| quantized / PT2E code | `tests/test_pt2e.py` and `tests/test_quant_handlers.py` (skipped without torchao) |
| a zoo model that turns out slow | re-measure with `--durations`; add it to `_SLOW_ZOO` in `tests/conftest.py` |
| a new rejection | a test with `match=` that also asserts the node is named |

Never run `examples/gtcrn_*.py` unprompted, and `network` tests are not part of this.

## 3. Check the tests themselves can fail

Before trusting a green run on new tests:

- A stream-vs-offline comparison does not catch a wrong default or a wrongly passed argument: pin the spec
  fields or compare against an independent reference.
- Pin state shape, dtype, frames and `init_value`, and the dtype `forward_gm` hands back, not only the stream.
- A new rejection test must reach the error: probes that change the sequence length and `torch.fx` filling in
  keyword defaults make many error paths unreachable.
- Try more than one chunking (hop 1 and one that does not divide the length) and test the flush.

If a new test passes on the old code too, it tests nothing: say so rather than reporting it as coverage.

Mutation testing is not routine, and not for whole files: mutmut's fork mode reports false kills, does not
mutate closures created at import time, and can segfault under torch. To check one small function, start from a
file with no uncommitted edits, `mutmut apply <name>`, run plain pytest, then restore that file with `git checkout`.
A survivor is a gap only if it is not equivalent to the original; one covered only by `slow` tests also survives
the fast subset.

## 4. Report

State which layers ran, their result, and which you skipped and why (for example "full suite not run: only
`registry/handlers/helpers.py` comments changed"). Do not call a change verified on layer 0 alone. Do not
commit, push or open a PR unless asked.
