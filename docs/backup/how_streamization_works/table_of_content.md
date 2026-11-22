# How Streamization Works — Table of Contents

A bottom-up course on this repository: **how an offline `torch.fx.GraphModule` is turned into an exact, chunk-by-chunk streaming `GraphModule`, and how its receptive field / frame rate / padding / buffer memory are computed.** Every chapter first explains the *concept* (from `README.md` and the Distill article [Araujo et al. 2019, *Computing Receptive Fields of Convolutional Neural Networks*](https://distill.pub/2019/computing-receptive-fields/)), then shows *exactly which code* in this repo implements it (`file:line`), works a numeric example by hand, and ends with hands-on exercises with reference answers.

中文版：[table_of_content_zh.md](table_of_content_zh.md)（每章都有對應的 `*_zh.md`）。

## How to use this course

* Set up the environment once (`uv sync --all-extras`, see `README.md`), then run every snippet with `.venv/bin/python` from the repo root.
* Read the parts in order. Part I needs no code reading beyond the public API. Part II walks the source in pipeline order. Part III shows how the library is validated and applied to real models.
* Each chapter follows the same template: **Goal → Concept → Where it lives in the code → Worked example → Exercises (with answers) → Next**.
* Keep `examples/output/crnn/report.txt` open: it is the running example (a Conv → residual → MaxPool → GRU → Linear network) whose numbers are re-derived by hand in several chapters.

## Part I — Concepts

| # | Chapter | You will learn | Main sources |
|---|---|---|---|
| 1 | [Overview: offline vs streaming](ch01_overview.md) | what "streamization" means, the 10-line API, the six-stage pipeline, how to run the examples and tests | `README.md`, `streamization/__init__.py`, `examples/crnn.py` |
| 2 | [A `torch.fx` primer](ch02_torch_fx_primer.md) | only what this repo needs: `symbolic_trace` and its limits, `Graph`/`Node`/`GraphModule`, `Interpreter`/`ShapeProp`, editing in place vs. building a new graph (`node_copy`, `map_arg`, `lint`), Python ints in the graph | `torch.fx` (how this repo uses it is left to chapters 8, 12–13, 14) |
| 3 | [Receptive field of a single-path network](ch03_receptive_field_single_path.md) | Distill Eqs. 1–10: kernel/stride/padding, recurrence and closed form, region `[u0, v0]`, effective stride/padding, centre, dilation; how they become `S, a, b` here | `analysis.py:_pass_rf`, `report.py` |
| 4 | [Multi-path networks and branch alignment](ch04_multipath_alignment.md) | Distill Eqs. 11–12 (equal stride, equal centre), `rf = max over paths`; `SYNC` nodes, `AlignmentError`, delay lines, the `MISALIGNED` flag | `analysis.py`, `registry/handlers/helpers.py:elementwise_spec` |
| 5 | [Fractional frame rates and the minimal hop](ch05_fractional_rates_and_min_hop.md) | beyond Distill: transposed conv, nearest upsample, crops, RNN; `S` as a `Fraction`; `min_hop = lcm(numerators)` | `analysis.py`, `temporal.py` |
| 6 | [Exact FIFO semantics: lookahead, warm-up, flush, steady state](ch06_exact_fifo_semantics.md) | left padding as initial FIFO content, emitted-frame counts `N(T)`, why `flush()` injects per-layer right padding, chunking independence, the steady-state theorem, keeping vs working buffer | `README.md` "Semantics", `analysis.py:_pass_counts` |

## Part II — Code walkthrough (pipeline order)

| # | Chapter | You will learn | Main sources |
|---|---|---|---|
| 7 | [Pipeline and data structures](ch07_pipeline_and_data_structures.md) | `streamize()` step by step; `Kind`, `TemporalSpec`, `StateSpec`, `NodeInfo`, `StreamizeResult`; the three error types | `__init__.py`, `temporal.py`, `errors.py` |
| 8 | [Axis tracking](ch08_axis_tracking.md) | the three `ShapeProp` runs (L, 2L, B+1), "the unique dim that varies with L", deferred errors, `length_step` and the smooth-number search, per-kind length checks, dynamic-length rules | `axis.py` |
| 9 | [The op registry: per-op handlers](ch09_registry_op_handlers.md) | `NodeCtx`; elementwise / layout / window / convT / upsample / RNN / getitem handlers; forbidden tables; `register_pointwise` | `registry/` |
| 10 | [Analysis pass 1: `S`, `a`, `b` and the minimal hop](ch10_analysis_rf_pass.md) | the whole of `analyze()` (RNN `h0`, pass 1, minimal hop, `T_max`, per-call frames); a summary of every `_pass_rf` rule per `Kind`, derived in chapters 3–5 | `analysis.py:_pass_rf`, `analyze` |
| 11 | [Analysis pass 2: frame-count simulation and state sizes](ch11_analysis_counts_and_states.md) | the `N(T)` simulation per `Kind`; state roles `fifo / sync / tail / drop / hold / h / c`; init / steady / max frames; `_convt_consts`; where every `StateSpec` field comes from (name, shape symbols, bytes) | `analysis.py:_pass_counts` |
| 12 | [The builder I: machinery, windows and sync](ch12_builder_window_and_sync.md) | `_Builder`, `env`, state placeholders, int-node arithmetic, wrapper modules; `emit_window` (forward vs flush), `emit_sync`, `emit_copy`; reading the generated CRNN code line by line | `builder.py` |
| 13 | [The builder II: RNN, transposed conv, upsample, crops](ch13_builder_rnn_convt_upsample_crop.md) | `emit_rnn` (empty-chunk gate), `emit_convt` (overlap-add tail / drop / hold, flush), `emit_upsample`, `emit_crop_*` | `builder.py` |
| 14 | [Runner and report](ch14_runner_and_report.md) | `StreamRunner.feed/flush/run`, `concat_outputs`, `verify_equivalence`; the report table, `to_dict`, `effective_*`, measuring the working buffer with an `fx.Interpreter` | `runner.py`, `report.py` |

## Part III — Validation, case studies, practice

| # | Chapter | You will learn | Main sources |
|---|---|---|---|
| 15 | [The model zoo and the test suite](ch15_model_zoo_and_tests.md) | `ZooEntry`/`register`; the 131 models by category; `assert_streams_equal` hop sets and random chunkings; closed-form vs simulation, autograd receptive-field checks, the convT grid, the random-DAG fuzzer; adding a model | `model_zoo/`, `tests/` |
| 16 | [Case study: pre-trained Demucs dns48](ch16_case_study_demucs_dns48.md) | the adapter pattern (normalisation outside, valid lengths, sinc resampling as conv / transposed conv), `length_step`, the reported latency / buffers / SNR, comparison with the authors' streamer | `model_zoo/pretrained_demucs.py`, `examples/demucs_dns48.py` |
| 17 | [Case study: image backbones vs `google-research/receptive_field`](ch17_case_study_rf_backbones.md) | TF `SAME` vs slim `conv2d_same`, using the `H` axis as "time", the 8/8 reference match, autograd row-dependency test | `model_zoo/rf_backbones.py`, `examples/rf_backbones.py` |
| 18 | [Limitations, roadmap, and extending the library](ch18_limitations_roadmap_and_extending.md) | why each rejected op breaks streaming, the roadmap, how to add a handler or a new `Kind` | `README.md`, `model_zoo/unsupported.py` |
| 19 | [Lookahead vs latency: label shifting and causal models](ch19_lookahead_vs_latency_label_shift.md) | the reported lookahead `b` is structural; shifting labels by `d` gives latency `b − d`, `d = b` is a causal model (equivalent to causal padding), what is traded away, boundary and `S` subtleties | `analysis.py:_pass_rf`, `temporal.py:lookahead` |

## Appendices

| | Title | Contents |
|---|---|---|
| A | [Formula cheat-sheet](appendix_a_formula_cheatsheet.md) | Distill formulas, this repo's generalisations, `N(T)` and state-size formulas on one page |
| B | [Glossary](appendix_b_glossary.md) | frame, hop, `S`, rate, `a`/`b`, lookahead, warm-up, keeping / working buffer, ... |

## Suggested pace

* **Day 1** — ch01–ch03 (run `examples/crnn.py`, hand-compute its table).
* **Day 2** — ch04–ch06 (alignment, fractional rates, FIFO semantics).
* **Day 3–4** — ch07–ch11 (axis tracking, registry, analysis).
* **Day 5** — ch12–ch14 (builder, runner, report).
* **Day 6** — ch15–ch19 and the appendices; then do the "extend the library" exercise of ch18 and the label-shift experiment of ch19.
