# CLAUDE.md

The owner chats in Traditional Chinese: reply in Traditional Chinese. Code, comments, docstrings and commit messages stay English (`*_zh.md` docs and `PLAN.md` are Chinese).

## What this is

`streamization` turns an offline `torch.fx.GraphModule` (also a `torch.export` / PT2E-quantized graph) into an exact chunk-by-chunk streaming model: `streamize(model, example_input, ...)` -> `forward_gm`, `flush_gm`, state specs, and an analysis `Report`. Contract: `concat(stream outputs) + flush` is allclose to the offline output for **any** chunking. Entry point and signature: `streamization/__init__.py`.

## Commands

uv project, Python 3.10, use `.venv/bin/python` (extras already installed).

```bash
.venv/bin/python -m pytest -p no:logging -p no:warnings [-k <name>]   # full suite takes several minutes: prefer -k
.venv/bin/python -m pytest -p no:logging -p no:warnings -m "not slow" # fast subset (~1 min), what CI runs on PRs
.venv/bin/python examples/crnn.py                                     # examples run from the repo root
```

Any downloaded dataset or audio goes in `examples/data/` (gitignored, like `examples/output/`), never elsewhere in the repo.

Setup, extras and dependency changes: README and `pyproject.toml`. Optional-dependency / network tests skip themselves. Coverage is manual too (`uv pip install pytest-cov`; add `--cov=streamization --cov-branch --cov-report=term-missing:skip-covered` to the fast-subset command, about 3 minutes). Mutation testing is manual (`uv pip install mutmut`; `.venv/bin/python -m mutmut run`, config in `pyproject.toml`, about 15 minutes with 7 workers; `mutmut results`, `mutmut show <name>`; mutmut's forked workers can segfault under torch, so check a suspicious survivor with `mutmut apply <name>` plus plain pytest, then `git checkout` the file). Property tests (`tests/test_property_*.py`, `test_differential.py`, `test_metamorphic.py`, `test_analysis_empirical.py`, `test_error_paths.py`; Hypothesis, strategies in `tests/strategies.py`, the generated-model strategy in `tests/test_property_fuzz.py`): `STREAMIZATION_EXAMPLES=1500` makes them a long search; a failure prints the shrunk case. Markers: `slow` (module `pytestmark`, or the heavy-zoo list `_SLOW_ZOO` in `tests/conftest.py`: re-measure with `--durations` when a new model is slow) and `network` (downloads weights / code; CI never runs these). CI: `.github/workflows/ci.yml`, fast job on PRs / pushes to `master`, `-m "not network"` on `workflow_dispatch` and weekly. Don't run `examples/gtcrn_*.py` unprompted (about 1 hour, large downloads).

## Architecture

Pipeline, in the order `streamize()` runs it:

1. normalize: `export.py`, `rewrite.py`, `rnn_ops.py`, `sdpa_rewrite.py` (banded-mask SDPA -> `window_attention`), `positions.py` (`arange(T)` / `table[:T]` -> int64 frame counter)
2. axis tracking: `axis.py` (infers time / batch axes from shape probes)
3. analysis: `analysis.py` (receptive field, rates, `min_hop`, frame counts, `StateSpec`s)
4. builder: `builder.py` (emits `forward_gm` and `flush_gm`; runs twice over shared state)
5. runtime: `runner.py`, `report.py`, `steady.py`, `wrappers.py`

Shared types (`Kind`, `TemporalSpec`, `StateSpec`, `NodeInfo`, `StreamizeResult`): `temporal.py`. Errors: `errors.py`. In-model streamable layers: `ops/`. Per-op knowledge: `registry/`, split into **handlers** (`NodeCtx -> TemporalSpec`, what the op does to time) and **recipes** (`EmitCtx -> Node`, how to compute it on a buffered chunk), stored in the tables in `registry/tables.py`. Full walkthrough: the course (see Doc map).

## Rules

- **Never guess an op.** Unknown ops raise `UnsupportedOpError` naming the node; don't default to pointwise.
- **Adding an op** = a handler plus (unless pointwise) a recipe. Import from the `streamization.registry` facade. Built-ins go in a family module's `install(reg)`; priority: user < forbidden < builtin < fallback (lower number wins). Guide: `docs/tutorial/14_extending.md`, course ch18.
- Handlers return a **fresh** `TemporalSpec` per node. Recipes run twice (forward + flush): never mutate the original submodule, wrap it (`wrappers.py`, `EmitCtx.new_module`).
- Tests that register ops must use `scoped()`; the autouse leak guard in `tests/conftest.py` fails otherwise.
- The analysis runs the model several times: keep it inside `_buffers_preserved` so PT2E observers aren't calibrated on probes.
- The steady graph (`steady.py`) must stay bit-exact with `forward_gm`. Known exception: a multi-channel 2D conv may differ by 1 ULP (the steady state feeds it a strided view, the eager graph a contiguous copy; `tests/test_differential.py` compares 2D models to 1e-12 and 1D models exactly).
- Registry golden fingerprints depend on handler names and error strings: renaming a handler or rewording an error changes them.
- Known unsupported patterns (roadmap): README "Roadmap / TODO" and course ch18.

## Tests and zoo

- `model_zoo/` is the regression corpus: add a model with `@register(...)` in a `model_zoo/*.py` (new file: add it to the import line at the bottom of `model_zoo/__init__.py`). `test_model_zoo.py`, `test_export.py`, `test_pt2e.py` pick entries up automatically. Field and tag semantics: `model_zoo/__init__.py`, course ch15.
- The equivalence oracle is `assert_streams_equal` in `tests/conftest.py`; handler-test helpers in `tests/helpers.py`.
- Counts (zoo size, test count) drift in docs: read them from `len(model_zoo.ZOO)` / `pytest --collect-only`, don't hard-code them here. `PLAN.md` is a historical design record, not current status.

## If you touch X, also do Y

| You changed | Do |
|---|---|
| a builtin registry entry (add / remove / rename / reword error) | `.venv/bin/python tests/regen_registry_golden.py`, review the diff by eye, update pinned counts in `tests/test_registry_tables.py` |
| code that shifts lines in `streamization/` or `model_zoo/` | `.venv/bin/python docs/how_streamization_works/tools/check_doc_refs.py -v`; repair with skill `sync-course-refs` (never by arithmetic offset) |
| any bilingual doc (course chapter, TOC, READMEs, `docs/pt2e*`) | edit the English and `_zh` twin together; zh wording differs, check each file |
| behavior, supported ops, zoo entries | update README (supported ops, zoo count, roadmap) and course ch15 |

`docs/tutorial/` is zh-only with no line anchors. `check_doc_refs.py` does not scan `docs/pt2e*`. `README_zh.md` links `#限制` / `#roadmap`: keep those headings free of full-width punctuation.

## Conventions

- Comments explain *why*; module docstring first, then `from __future__ import annotations`; `Optional[...]` typing; private helpers with `_`; each op module exposes `install(reg)`. Match the surrounding file.
- Git: branch `feat/<topic>` -> PR into `master`; one topic per commit, imperative subject with a topic prefix (`Docs:`, `Registry:`, `PT2E:`, ...), body explains why; docs commits change en + zh together.

## Doc map

- `README.md` / `README_zh.md`: usage, supported ops, extension API, roadmap.
- `docs/how_streamization_works/`: the course, en + zh; start at `table_of_content.md`.
- `docs/tutorial/`: Chinese tutorial; to add an op read 2, 4, 5, 10, 11, 14.
- `docs/pt2e.md` / `docs/pt2e_zh.md`: export, PT2E, quantization, lowering.
- `docs/testing_guide.md` / `docs/testing_guide_zh.md`: which test layer to run after a change; skill `test-a-feature` applies it.
- `PLAN.md`: Chinese design record; `[變更]` / `[新增]` mark changes from the original plan.
