# CLAUDE.md

The owner chats in Traditional Chinese: reply in Traditional Chinese. Code, comments, docstrings, commit messages and this file are English. The book (`docs/`) is Traditional Chinese with an English edition in `docs/_en/`; the README has an English and a `_zh` twin.

## What this is

STEP, "Stateful Transformation with Exact Parity" (the project and book title; its original title "Is your model really streamable? Find out, and get its exact stateful form." stays as the tagline). Its package `streamization` takes a model written over the whole sequence (`nn.Module`, `torch.fx.GraphModule`, a `torch.export` / PT2E-quantized graph), checks that every op has bounded lookahead and bounded state, and if so builds its stateful chunk-by-chunk form. It never makes a model streamable or approximates one; streamability is a property of the model, not of its code. `streamize(model, example_input, ...)` -> `forward_gm`, `flush_gm`, state specs, an analysis `Report`. Contract: `concat(stream outputs) + flush` is allclose to offline for **any** chunking, or the model is refused naming the node. Entry point and signature: `streamization/__init__.py`.

## Commands

uv project, Python 3.10; use `.venv/bin/python` (extras already installed).

```bash
.venv/bin/python -m pytest -p no:logging -p no:warnings [-k <name>]    # full suite takes several minutes: prefer -k
.venv/bin/python -m pytest -p no:logging -p no:warnings -m "not slow"  # fast subset (1-2 min), what CI runs on PRs
.venv/bin/python examples/crnn.py                                      # examples run from the repo root
uv run --group site quarto render docs                                 # build the book
uv run --group site quarto render docs/_en                              # build the English edition (then move docs/_en/_site to docs/_site/en)
```

- Skill `test-a-feature` says which test layer to run after a change (also coverage, long property search, mutation caveats).
- Sync with `--inexact`: `denoiser`, `mutmut` and `pytest-cov` are installed by hand.
- Downloads go in `examples/data/` (gitignored, like `examples/output/`). Don't run `examples/gtcrn_*.py` or `examples/official_streamers.py` unprompted (about an hour, large downloads).

## Pipeline, in the order `streamize()` runs it

1. capture and normalize: `tracing.py` (marks `+=`, notes frozen buffer values), `export.normalize_exported`, `inplace.out_of_place`
2. rewrite to streamable forms: `sdpa_rewrite.py` (banded-mask SDPA -> `window_attention`), `positions.py` (`arange(T)` / `table[:T]` -> int64 frame counter), `rewrite.subpixel_convtranspose` (by default only quantized transposed convs)
3. classify: `axis.classify_graph` (probes at L, a longer length and B+1; a handler gives each node a `TemporalSpec`; consistency checks)
4. analyze: `analysis.analyze` (S, a, b and the emission delay d; min hop; frame-count simulation past `T_warm = max d`; `StateSpec`s; integer states)
5. build: `builder.build_graphs` (`forward_gm` and `flush_gm` over one shared module dict)
6. report: `report.Report.from_analysis` (measures the working buffer on a warmed runner)

Afterwards: `runner.py` drives a stream; `steady.py` freezes static graphs on demand. Before: `export.export_for_streaming` (with `rnn_ops.py`) makes an exported graph with a dynamic time axis.

Shared types (`Kind`, `TemporalSpec`, `StateSpec`, `NodeInfo`, `StreamizeResult`): `temporal.py`. Per-op knowledge: `registry/`, split into **handlers** (`NodeCtx -> TemporalSpec`, what the op does to time) and **recipes** (`EmitCtx -> Node`, how to compute it on a buffered chunk). Layers for use inside models: `ops/`.

## Rules

- **Never guess an op.** Unknown ops raise `UnsupportedOpError` naming the node; don't default to pointwise.
- **State must be bounded.** Plain causal attention (growing KV cache) is refused. Don't add approximations that differ from offline, such as a `max_context` cap.
- **Prefer composing existing Kinds to adding one.** Windowed attention is pad + unfold + softmax over the window dim (`ops/attention.py`), so there is no `Kind.ATTN`. Padded slots are masked by a `valid` channel, because a zero key still gets softmax weight.
- **Adding an op** = a handler plus (unless pointwise) a recipe, imported from the `streamization.registry` facade. Built-ins go in a family module's `install(reg)`. Priority: user < forbidden < builtin < fallback (lower number wins). A custom `nn.Module` must be a tracer leaf, otherwise fx traces into it and its handler never runs.
- Handlers return a **fresh** `TemporalSpec` per node. Recipes run twice (forward + flush): never mutate the original submodule, wrap it (`wrappers.py`, `EmitCtx.new_module`).
- Tests that register ops use `scoped()`; the autouse leak guard in `tests/conftest.py` fails otherwise.
- Analysis probes run the model: keep them inside `_buffers_preserved`, and never put a copy in place of the model's tensor (the stream must follow `load_state_dict`). Values computed once go in `baked`, so `StaleResultError` can fire.
- The steady graph stays bit-exact with `forward_gm`. Known exception: multi-channel 2D conv may differ by 1 ULP (strided view vs contiguous copy).

## Semantics that are easy to get wrong

- Lookahead `b` is a data dependency, **not** the emission delay: `k < s`, tail crops and transposed-conv holds also wait. A tail crop holds only the frames flush cannot bring (`analysis._flush_lb`: a stride-1 window's right padding counts), so `conv(x, padding=p)[..., :-p]` waits for nothing.
- The receptive field is **not** the buffer size: each node keeps only its local frames, and an RNN has infinite RF with a fixed-size state.
- `min_hop` is not a minimum chunk. Any chunking is exact; multiples of `min_hop` give constant shapes after warm-up.
- Flush feeds each layer its own right padding; it is not zero-padding the network input. Initial, steady and maximum state sizes are three different numbers.
- Aligned centres do not mean equal arrival (delay lines may still be needed); misaligned centres still stream exactly.
- RF intervals are supersets across fractional rates.
- Length probes check lengths only: a handler with `pl` and `pr` swapped passes them and streams wrongly.
- A quantized stream is compared with the quantized offline model. The q/dq graph computes in float, so chunking can flip a rounding; bit-exactness needs the same backend for every call, warm-up included (`static_warmup=True`). Flush is always eager.

## Tests and zoo

- The oracle is `assert_streams_equal` (`tests/conftest.py`, float64); handler-test helpers are in `tests/helpers.py`.
- `model_zoo/` is the regression corpus: add a model with `@register(...)` (new file: also the import line at the bottom of `model_zoo/__init__.py`). `test_model_zoo.py`, `test_export.py` and `test_pt2e.py` pick it up. Field semantics: `ZooEntry`.
- Two lists are **not** picked up automatically: `layer_specs` in `tests/test_property_fuzz.py` and `_HOSTILE` in `tests/test_error_paths.py`. Extend them by hand for a new op.
- Stream vs offline misses errors common to both sides (defaults, argument order): pin spec fields or use an independent reference.
- Measure an RF with gradients over many inputs; perturbing one input misses edge taps.
- mutmut's fork-mode "killed" is unreliable (about one in five survived a re-run): confirm with a fresh pytest per mutant.
- Counts (zoo, tests) drift: read `len(model_zoo.ZOO)` / `pytest --collect-only`, don't write them in prose.

## If you touch X, also do Y

| You changed | Do |
|---|---|
| a builtin registry entry (add / remove / rename / reword error) | `.venv/bin/python tests/regen_registry_golden.py`, review the diff by eye, update pinned counts in `tests/test_registry_tables.py` (fingerprints depend on handler names and error strings) |
| a new op | zoo model, the two hand-maintained lists above, the book page that covers it |
| a concept or behaviour | the book page that teaches it in both editions (`docs/` and `docs/_en/`), and its line in `docs/_outline.md` |
| a book page (Chinese) | the same page under `docs/_en/` (same lines, anchors and figure labels), then `python3 docs/check_cjk.py` |
| environment, folders, examples | `README.md` and `README_zh.md` together, same headings and commands |
| the version (a release) | `pyproject.toml` and its line in `uv.lock`, the version line in both READMEs, `version` and `date-released` in `CITATION.cff`, then an annotated `vX.Y.Z` tag on `master` and a GitHub release |
| something listed below | update or delete its line |

## Known defects (reproduced 2026-12-01)

- `keeping_bytes_max` leaves out the initial state (`F.pad(x, (4, 0))` reports 0 and starts with 16 bytes).
- A constant RNN `h0` fixes the batch: `init_state` takes another batch size, then `feed` fails.
- The length probe needs an output length to change: `Conv1d(k=1, stride=64)` with 20 example frames reports "time axis lost".
- The report's summary describes only the first output.

## Limits and open items

- Ops: linear / bilinear interpolation, `ceil_mode` pooling, `count_include_pad=False` with time padding, reflect / replicate padding, STFT / iSTFT over time, graphs after `run_decompositions()`. With time folded into the batch, conv / pool / upsample and einsum stream frame-wise (`helpers.batch_axis_spec`, `pointwise._einsum`), but the ATen linear-interpolation ops stay refused by name, and `einsum` in sublist form is refused. `split` / `chunk` / `unbind` stream off the time axis (a tuple, one getitem per piece; a tuple passed whole to `cat` / `stack` is refused). A slice to another tensor's length (`conv(x)[..., :x.shape[-1]]`) is a constant CROP_TAIL when the two lengths differ by a constant (`helpers.length_slice_spec`, `analysis._check_length_slice`); a bound computed from a length stays refused.
- Attention: unbounded causal (refused by design; this includes `nn.MultiheadAttention(attn_mask=band, is_causal=True)`, which drops the mask), block-wise (not shift-invariant, would need a hop of whole blocks). `WindowAttention` is batch-first only and its unfold costs window-times temporary key / value memory. Retention streams only in its recurrent form (`MultiScaleRetention`, one `linear_scan` per head); a checkpoint trained in RetNet's chunkwise form is a different function (block-aligned, data-dependent scales left uncancelled by the RMSNorm eps). Quantized, its scans can flip a rounding under chunking (offline sums in blocks), so `retention_narrowband` is `no_pt2e` and `tests/test_retention.py` bounds the error instead. Mamba streams through `Mamba` (mamba_ssm v1 names, so its state dict loads; the CUDA kernel computes the same recurrence), one `gated_scan` (a decay per frame; input and log-decay stacked so the stack aligns them); mamba_ssm's own code is not traceable (einops, a Python loop over T, CUDA kernels). Offline the scan materialises h (`d_state` times the input).
- API: one time-bearing input; exact (non-interval) RF sets across fractional rates; tensor replacement and `.train()` after `streamize` are not detected; writes that bypass the version counter (`x.data`, numpy) are not seen.
- PT2E: static flush graph; pushing `dequantize` through commuting ops for integer state; windowed / running observers; eager torchao `quantize_()` modules.
- fx path: a folded `nn.LSTM` whose `h` / `c` is used is refused (the ATen form works). torchao: its ops register only if it is imported before the registry installs; its `quantize_affine` fails on the empty flush chunk.
- Not ported: the four Inception variants of the receptive-field reference table.
- Tests: possible gaps left by the last mutation pass (argument counts on error paths, `_fold_spec` conditions, the pure-int branches of `_Builder.max_` / `min_` / `add`, which may be dead code).
- TLA+ / formal methods: not planned until there is concurrency to verify.

## The book (`docs/`, Quarto)

- `docs/_outline.md` is the plan and the writing guide: read it before writing or editing a page.
- Concept and why first, code last. Define a term before using it, figures and overviews included. Snippets show only the lines that matter, `...` for the rest, named by file and symbol, never line numbers.
- List only written pages in the sidebar.
- English edition: `docs/_en/` (the underscore keeps the Chinese project, `quarto preview docs` included, from rendering it with the Chinese sidebar; the site serves it under `en/`) is its own Quarto project mirroring `docs/` page for page (same file names, `#def-` anchors and figure labels, its own `_quarto.yml` sidebar). The Chinese pages are the source; the English glossary is in `docs/_outline.md`. `lang-switch.html` (two copies, `docs/` and `docs/_en/`) maps each page to the same page in the other language.
- The front-page film (one per edition) is not in git: it is the `book-media` release's assets (`step_zh.mp4` / `.png`, `step_en.*`, plus the link-preview cards `card_zh.png` / `card_en.png`), fetched by `book.yml` into the gitignored `docs/media/` and `docs/_en/media/`. It is made with Manim in a separate project outside this repo. To replace it, upload to that release, then run the Book workflow by hand (a release does not trigger it).
- Published at https://bobondemon.github.io/Streamization/ (English under `en/`) by `.github/workflows/book.yml`: every push to `master` that touches `docs/` rebuilds both editions and deploys them to GitHub Pages.
- Book changes follow the usual flow (see Conventions). A change in behaviour updates the page that teaches it in the same PR, so the book on `master` always matches the code.

## Conventions

- Comments explain *why*; module docstring first, then `from __future__ import annotations`; `Optional[...]` typing; private helpers with `_`; each op module exposes `install(reg)`. Match the surrounding file.
- Git: branch `feat/<topic>` -> PR into `master`; ask before pushing; one topic per commit, imperative subject with a topic prefix (`Docs:`, `Registry:`, `PT2E:`, ...), body explains why.
