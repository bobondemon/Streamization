# Testing a feature: which layer, when

Each layer is more expensive and more general than the one before. Run the cheap ones all the time and
climb only when what you changed calls for it. Commands run from the repo root with `.venv/bin/python`.

| Layer | Command | Cost | Run it when |
|---|---|---|---|
| 0. Focused | `pytest -p no:logging -p no:warnings -k <name>` | seconds | while writing |
| 1. Fast subset | `pytest -p no:logging -p no:warnings -m "not slow"` | about 1 min | before every commit (CI runs this on PRs) |
| 2. Targeted checks | see the table below | varies | depending on what you touched |
| 3. Full suite | `pytest -p no:logging -p no:warnings` | several minutes | you touched analysis, builder or `steady.py`; before merging a risky change |
| 4. Long property search | `STREAMIZATION_EXAMPLES=1500 pytest -p no:logging -p no:warnings tests/test_property_*.py tests/test_differential.py tests/test_metamorphic.py tests/test_analysis_empirical.py tests/test_error_paths.py` | minutes to an hour | you changed streaming semantics (a new op kind, a new state type, a new chunking rule) |
| 5. Coverage | `uv pip install pytest-cov`, then the fast subset plus `--cov=streamization --cov-branch --cov-report=term-missing:skip-covered` | about 3 min | after writing tests for new code, to see which branches never ran |

Do not run `examples/gtcrn_*.py` unprompted (about an hour, large downloads). The `network` marker tests
download weights and CI never runs them.

## Layer 2: what to run for what you changed

| You changed | Also do |
|---|---|
| A new op (handler, recipe) | Add a model with `@register(...)` in a `model_zoo/*.py`; `test_model_zoo.py`, `test_export.py` and `test_pt2e.py` pick it up. Register in tests only inside `scoped()`, or the leak guard in `tests/conftest.py` fails |
| A builtin registry entry (add, remove, rename, reword an error) | `python tests/regen_registry_golden.py`, read the diff by eye, update the pinned counts in `tests/test_registry_tables.py` |
| Anything the analysis runs on probes | Keep it inside `_buffers_preserved`, so PT2E observers are not calibrated on probes (`test_pt2e.py`); never put a copy of a tensor in place of the model's (`test_live_tensors.py`) |
| `steady.py` or the builder | `tests/test_steady.py` and `tests/test_differential.py`: the steady graph must stay bit-exact with `forward_gm` (a multi-channel 2D conv may differ by 1 ULP) |
| Quantized / PT2E handling | `tests/test_pt2e.py` and `tests/test_quant_handlers.py` (needs torchao; skipped without it) |
| A new zoo model that turns out slow | Re-measure with `--durations`; add it to `_SLOW_ZOO` in `tests/conftest.py` if needed |
| A new rejection (`UnsupportedOpError` and friends) | A test that asserts the message with `match=` and that the node is named. First check the error is reachable at all (see below) |

## Writing tests that can fail

- **Streaming vs offline is not enough.** `assert_streams_equal` compares the stream to the offline run of the same
  module, so a wrong default, a wrongly passed argument or a wrong bias hits both sides alike. Add an independent
  reference implementation, or pin the spec fields (`kind`, `time_dim`, `k_eff`, `s`, `extra[...]`).
- **Pin the state, dtype included.** `StateSpec` fields (shape, dtype, `init_value`, frames) and the dtype of the states
  `forward_gm` hands back. An int8 delay line that wrote floats back gave the right stream and the wrong state.
- **Check the error path is reachable.** Probes that change the sequence length, and `torch.fx` filling in every
  keyword of wrappers like `F.interpolate`, make many errors and defaults unreachable. A test for an unreachable
  branch passes without testing anything.
- **Use several chunkings**, including a hop of 1 and one that does not divide the length; the contract is "any chunking".
- **Test the flush**: `concat(stream outputs) + flush` is what must match offline.

## Mutation testing is not part of the routine

mutmut's "killed" is not trustworthy under fork mode: re-running its "killed" mutants with a fresh pytest per mutant
showed about one in five actually survives. A full pass is slow and the survivors are mostly equivalent or unreachable, so
do not run it over whole files. To check one small function whose tests look weak, apply a single mutant and run plain
pytest (see the mutation paragraph in `CLAUDE.md`: `mutmut apply <name>`, run the tests, then `git checkout` the file);
a surviving mutant is a real gap only if it is not equivalent to the original. Coverage (layer 5) finds "never tested"
branches much more cheaply.
