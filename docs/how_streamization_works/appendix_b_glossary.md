# Appendix B — Glossary

[← Table of contents](table_of_content.md) · 中文版：[appendix_b_glossary_zh.md](appendix_b_glossary_zh.md) · Next: [Table of contents](table_of_content.md)

Every term of the course, alphabetically (symbols are sorted by their letter: `a`/`b` under A, `S` under S, `tau` under T). Definitions use the notation of the chapters and of [Appendix A](appendix_a_formula_cheatsheet.md); the last column links to the chapter that explains the term. Source locations are `file:line` in `streamization/` unless another directory is given.

## B.1 Reading the report: column index

Each column of `print(result.analysis)` (`Report.to_table()`, `streamization/report.py:185-209`; rows built by `rows()`, `:149-168`) and the glossary term it corresponds to:

| column | content | term |
|---|---|---|
| `node` | name of the original `fx` node (nodes without an `S` are omitted) | placeholder, `NodeInfo` |
| `kind` | `Kind.value` | `Kind` |
| `k` | `k_eff` for `WINDOW` / `CONVT`, else `-` | dilation / `k_eff` |
| `s` | stride `s` for `WINDOW` / `CONVT` | `S` |
| `pl` | left padding `pl` of a `WINDOW`, or padding `p` of a `CONVT` | left / right padding |
| `pr` | right padding `pr` of a `WINDOW` (only `flush` uses it) | left / right padding, flush |
| `S`, `rate` | cumulative stride and `1/S` | `S`, rate |
| `a`, `b` | receptive-field offsets (`a = -inf` marks an RNN) | `a`, `b` |
| `rf` | `b − a + 1` | receptive field |
| `lookahead` | `max(b, 0)` | lookahead |
| `in/call`, `out/call` | `hop / S_in`, `hop / S` | hop, min hop |
| `state_frames` | sum of `steady_frames` over the node's time states; `fixed` when it only has fixed-shape states | `StateSpec`, tail state, `h` / `c` states |
| `keeping_bytes` | sum of `bytes_steady` over the node's states | keeping buffer |
| `live_bytes` | peak bytes of simultaneously live storage when this node runs (from `measure_working_buffer`) | working buffer |
| summary lines | `min hop`, `hop`, `S_out`, `receptive field`, `lookahead`; `keeping buffer` (steady / max); `working buffer` (peak node) | min hop, `T_max`, keeping / working buffer |
| `branch alignment` block | per `SYNC` node: each branch's `[a, b]`, centre, delay (steady and max); `aligned` or `MISALIGNED centres (spread …)` | `SYNC` node, centre / `MISALIGNED`, delay line |

## B.2 Terms A–Z

### A

| term | definition | see |
|---|---|---|
| `a`, `b` (receptive-field offsets) | Two `Fraction`s per node such that output frame `j` reads net-input frames `[j·S + a, j·S + b]`. `a ≤ 0 ≤ b` for a plain conv stack; `a = −inf` after an RNN. `−a` is Distill's effective padding, `b` is the lookahead. `temporal.py:130-131`. | [ch03 §1.6](ch03_receptive_field_single_path.md), [ch10 §1.1](ch10_analysis_rf_pass.md) |
| adapter | A thin `nn.Module` that keeps a pre-trained model's streamable core untouched and moves the utterance-level glue (whole-signal normalisation, `valid_length` padding / trimming, strided resampling, dynamic slices) outside or rewrites it as convolutions. `model_zoo/pretrained_demucs.py`. | [ch16 §1.1](ch16_case_study_demucs_dns48.md) |
| `AlignmentError` | Raised in `_pass_rf` when the time-bearing inputs of a `SYNC` node have different `S` (Distill Eq. 11 fails). Almost unreachable in practice, because unequal `S` implies unequal lengths and the offline model already fails in `ShapeProp`. `errors.py:27-33`, `analysis.py:123-126`. | [ch04 §1.2](ch04_multipath_alignment.md), [ch07 §2.6](ch07_pipeline_and_data_structures.md) |
| allclose tolerance | "Exact" means `torch.allclose(rtol=1e-5, atol=1e-6)` in fp32 between `torch.cat(outs + [flush])` and the offline output, for any chunking; lengths must match exactly. `runner.py:148-177`, `README.md:319`. | [ch14 §1.3](ch14_runner_and_report.md) |
| anchor `j·S` | The net-input position that output frame `j` of a node corresponds to; the receptive field `[j·S + a, j·S + b]` is expressed relative to it. Consecutive anchors are `S` apart (Distill Eq. 10). | [ch03 §1.6](ch03_receptive_field_single_path.md) |
| `AxisTrackingError` | Raised in stage 1 when the position of the time axis cannot be followed through a node: the model fails at the second length or at batch `B+1`, a dim change is ambiguous, or a per-`Kind` length check (`_expected_out_len`) fails. `errors.py:18-24`, `axis.py`. | [ch08 §1.3](ch08_axis_tracking.md), [ch07 §2.6](ch07_pipeline_and_data_structures.md) |

### B

| term | definition | see |
|---|---|---|
| batch axis (`batch_dim`) | The dim that changes when `ShapeProp` runs at batch `B+1`; stored per node and written as `'B'` in symbolic state shapes so one analysis serves any batch size. Optional: `batch_dim=None` disables it. `axis.py:161-203`. | [ch08 §1.1](ch08_axis_tracking.md), [ch07 §1.3](ch07_pipeline_and_data_structures.md) |

### C

| term | definition | see |
|---|---|---|
| centre / `MISALIGNED` | Centre of a branch's receptive field: `(a + b)/2` (Distill Eq. 10 with `j = 0`). If the branches of a `SYNC` node have different centres (Eq. 12 fails) the report flags the node `MISALIGNED` and prints the `centre_spread`; the stream stays exact because delay lines re-align the branches in time. `analysis.py:55-71` `sync_details`. | [ch04 §1.2](ch04_multipath_alignment.md) |
| chunk | The piece of the sequence passed to one `runner.feed()` call; any length is allowed, including 0. Results do not depend on the chunking (chunking independence). | [ch01 §1.1](ch01_overview.md), [ch06 §1.5](ch06_exact_fifo_semantics.md) |
| context | The past input frames a layer needs besides the current chunk (`−a` frames before the anchor); the naive "run the offline model per chunk" loses them at every chunk boundary, the FIFO keeps them. | [ch01 §1.2](ch01_overview.md) |

### D

| term | definition | see |
|---|---|---|
| delay line / sync surplus | Per-branch FIFO at a `SYNC` node holding the frames a faster branch has already emitted but the slowest branch has not: `surplus_i(T) = N_i(T) − min_j N_j(T)`, measured in frames of branch `i`. A `sync` state exists only if the surplus is ever positive. `analysis.py:207-216`, `builder.py:254-278` `emit_sync`. | [ch04 §1.3](ch04_multipath_alignment.md), [ch12 §1.8](ch12_builder_window_and_sync.md) |
| dilation / `k_eff` | A kernel of size `k` with dilation `d` behaves like a dense kernel of size `k_eff = d·(k − 1) + 1`; every formula uses `k_eff`. `temporal.py:34`, `registry/handlers/window.py:15-16`. | [ch03 §1.2](ch03_receptive_field_single_path.md) |
| drop state | An `int8` tensor of shape `('T',)` whose *length* counts the frames still to be discarded at the start of the stream: `max(0, p − s·N_in)` for a transposed conv, `max(0, c − N_in)` for `CROP_HEAD`; 0 bytes at steady state. `analysis.py:234-236, 242-245`. | [ch11 §1.4](ch11_analysis_counts_and_states.md), [ch13 §1.3](ch13_builder_rnn_convt_upsample_crop.md) |

### E

| term | definition | see |
|---|---|---|
| effective padding | Distill's `P_0`: how far before the anchor the receptive field starts. In this repo `−a` of the output (`Report.effective_padding`, `None` after an RNN). `report.py:128-134`. | [ch03 §1.4](ch03_receptive_field_single_path.md), [ch17 §1.2](ch17_case_study_rf_backbones.md) |
| effective stride | Distill's `S_0 = Π s_i`; identical to this repo's `S` (`Report.effective_stride`). `report.py:123-126`. | [ch03 §1.4](ch03_receptive_field_single_path.md), [ch17 §1.2](ch17_case_study_rf_backbones.md) |

### F

| term | definition | see |
|---|---|---|
| FIFO | The streaming contract: every temporal node keeps an input buffer whose initial content is its left padding, appends each chunk, emits every output frame that is fully determined, and keeps the remainder. Nothing is recomputed or guessed. `README.md` "Semantics". | [ch06 §1.1](ch06_exact_fifo_semantics.md) |
| flush | The end-of-stream call (`runner.flush()` → `flush_gm`): every window op appends its own `pr` right-padding frames and counts with `k_eff` instead of `k_fwd`, transposed convs release their tails, crops release their `hold`s. Not the same as zero-padding the network input. `wrappers.py:26-37`. | [ch06 §1.4](ch06_exact_fifo_semantics.md), [ch12 §1.6](ch12_builder_window_and_sync.md) |
| frame | One index along the time axis of a tensor. "Net-input frames" are frames of the network input; a node's own frames are `S` net-input frames apart. | [ch03 §1.6](ch03_receptive_field_single_path.md) |

### H

| term | definition | see |
|---|---|---|
| `h` / `c` states | The hidden (and, for LSTM, cell) state of an `RNN` node: fixed shape with `time_dim=None`, initialised to zeros or to a constant `h0` (`init_tensor`); updated only when the chunk is non-empty (the empty-chunk gate). `analysis.py:250-268`, `builder.py:327-369` `emit_rnn`. | [ch11 §1.3](ch11_analysis_counts_and_states.md), [ch13 §1.2](ch13_builder_rnn_convt_upsample_crop.md) |
| hold state | Frames that are already computed but may still be removed by the offline right crop, so the forward path keeps them back: `min(N2, h)` frames for a transposed conv, `min(N_in, c)` for `CROP_TAIL`. Released by `flush`. `analysis.py:237-239, 246-249`. | [ch11 §1.4](ch11_analysis_counts_and_states.md), [ch13 §1.5](ch13_builder_rnn_convt_upsample_crop.md) |
| hop | Net-input frames per `feed()` call. `result.hop` is the user's value or the minimal hop; at a multiple of `min_hop` every per-call shape is constant after warm-up, otherwise periodic (with a warning). `analysis.py:402-404`. | [ch05 §1.6](ch05_fractional_rates_and_min_hop.md), [ch06 §1.6](ch06_exact_fifo_semantics.md) |

### K

| term | definition | see |
|---|---|---|
| `k_fwd` | `max(k_eff, s)`: the kernel used to *count* emitted frames in forward calls, so a kernel shorter than its stride does not consume frames that have not arrived. `flush` counts with `k_eff`. `temporal.py:49-52`. | [ch06 §1.2](ch06_exact_fifo_semantics.md), [ch11 §1.3](ch11_analysis_counts_and_states.md) |
| keeping buffer | Bytes carried *between* calls: the sum of all `StateSpec` sizes (conv FIFOs, delay lines, transposed-conv tails / holds, drop counters, RNN states), reported at steady state and at its warm-up maximum. What an embedded deployment must persist. `analysis.py:73-79`. | [ch06 §1.7](ch06_exact_fifo_semantics.md), [ch14 §3.2](ch14_runner_and_report.md) |
| `Kind` | The enum that classifies every node: `POINTWISE`, `LAYOUT`, `WINDOW`, `SYNC`, `RNN`, `SCAN`, `CONVT`, `UPSAMPLE`, `CROP_HEAD`, `CROP_TAIL`, `CONST`. It selects the receptive-field rule (ch10), the count rule (ch11) and the builder recipe (ch12–13). `temporal.py:14-24`. | [ch07 §1.2](ch07_pipeline_and_data_structures.md) |

### L

| term | definition | see |
|---|---|---|
| left / right padding (`pl`, `pr`) | Time-axis padding of a `WINDOW` op. `pl` becomes the FIFO's initial content and shifts `a` by `−pl·S`; `pr` is only ever injected by `flush`. `padding="same"` is split PyTorch's way. `temporal.py:36-37`, `registry/handlers/window.py:36-43` (`_conv_module`). | [ch06 §1.1](ch06_exact_fifo_semantics.md), [ch09 §2.5](ch09_registry_op_handlers.md) |
| `length_step` | The second sequence length used by axis tracking is `L + length_step` (default `2L`). Models valid only at `L0 + k·P` must pass `length_step=P`; otherwise `axis.py:135-147` searches smooth numbers and warns. | [ch08 §1.2](ch08_axis_tracking.md), [ch16 §1.3](ch16_case_study_demucs_dns48.md) |
| lookahead | `max(b, 0)`: how many net-input frames *after* the anchor an output frame needs. The first `b` input frames of a stream produce nothing; an exact streamer's latency is `lookahead + hop`. `temporal.py:157-159`. | [ch03 §1.6](ch03_receptive_field_single_path.md), [ch06 §1.3](ch06_exact_fifo_semantics.md), [ch16 §1.4](ch16_case_study_demucs_dns48.md) |

### M

| term | definition | see |
|---|---|---|
| min hop (minimal hop) | `lcm` of the numerators of every node's `S`: the smallest hop for which every node emits an integer number of frames per call (`hop / S`). `analysis.py:397-401`. | [ch05 §1.6](ch05_fractional_rates_and_min_hop.md) |
| model zoo | `model_zoo/`: 99 registered models (convs, pools, layouts, residuals, RNNs, up-sampling, speech nets, image backbones, pre-trained Demucs and GTCRN, 23 expected failures) that the test suite streams with several hops and random chunkings. | [ch15 §1.1](ch15_model_zoo_and_tests.md) |

### N

| term | definition | see |
|---|---|---|
| `N(T)` | Frames a node has emitted after the network has seen `T` net-input frames; simulated by `_pass_counts` as a NumPy vector over `T = 0 .. T_max`. For a chain of windows `N(T) = max(0, ⌊(T − 1 − b)/S⌋ + 1)`. `analysis.py:189-271`. | [ch06 §1.2](ch06_exact_fifo_semantics.md), [ch11 §1.1](ch11_analysis_counts_and_states.md) |
| net-input frames | Frames of the network input (the placeholder). All of `S`, `a`, `b`, `hop`, `T`, `rf` and `lookahead` are measured in this unit. | [ch03 §1.6](ch03_receptive_field_single_path.md) |
| `node_copy` | `fx.Graph.node_copy(node, lookup)`: copies a node of the original graph into the streaming graph, translating its argument nodes through `lookup` (`env`). Used for every untouched node and inside `_copy_with`. `builder.py:189, 235`. | [ch02 §1.5](ch02_torch_fx_primer.md), [ch12 §1.5](ch12_builder_window_and_sync.md) |
| `NodeInfo` | Per-node analysis record: `time_dim`, `shape`, `dtype`, `spec`, `batch_dim`, `S`, `a`, `b`, `counts` (`N(T)`), per-call frames, `needs_sync`, `sync_surplus`, `states`, plus the properties `rate`, `rf`, `lookahead`. `temporal.py:117-159`. | [ch07 §2.4](ch07_pipeline_and_data_structures.md) |

### P

| term | definition | see |
|---|---|---|
| pad value (`−inf`) | The value of the FIFO's initial left-padding frames: `0` for convs / average pools / `F.pad`, `−inf` for max-pooling (a zero would be a wrong maximum for negative inputs). `temporal.py:38`. | [ch06 §1.1](ch06_exact_fifo_semantics.md) |
| placeholder | The `fx` node of the network input (`op == "placeholder"`); the root of the analysis with `S = 1`, `a = b = 0`, `N(T) = T`. The streaming graphs add one placeholder per state after it. `analysis.py:113-115, 198-200`. | [ch02 §1.2](ch02_torch_fx_primer.md), [ch10 §1.2](ch10_analysis_rf_pass.md) |

### R

| term | definition | see |
|---|---|---|
| rate | `1/S`: frames a node emits per net-input frame (`1, 1/2, 3/2, …`); the `rate` column of the report. `temporal.py:145-147`. | [ch05 §1.1](ch05_fractional_rates_and_min_hop.md) |
| receptive field (`rf`) | Number of net-input frames one output frame can depend on: `rf = b − a + 1` (Distill `r_0`, Eq. 2); `inf` after an RNN. The *theoretical* field, which a streaming buffer must honour in full. `temporal.py:149-155`. | [ch03 §1.1](ch03_receptive_field_single_path.md) |
| `register_pointwise` | Extension hook: declare a function, method name or module type as pointwise along time so the registry stops rejecting it (`register_handler` installs a custom handler). `registry/core.py:76-90`. | [ch09 §2.10](ch09_registry_op_handlers.md) |

### S

| term | definition | see |
|---|---|---|
| `S` (cumulative / effective stride) | Net-input frames per output frame, a `Fraction` (`2` after a stride-2 conv, `2/3` after a stride-3 transposed conv). Distill's effective stride. `temporal.py:129`. | [ch03 §1.6](ch03_receptive_field_single_path.md), [ch05 §1.1](ch05_fractional_rates_and_min_hop.md) |
| `ShapeProp` | The `fx.Interpreter` subclass that records every node's output shape and dtype. Stage 1 runs it three times (length `L`, second length, batch `B+1`) through `_Prop`, which names the failing node. `axis.py:27-55`. | [ch02 §1.4](ch02_torch_fx_primer.md), [ch08 §2.1](ch08_axis_tracking.md) |
| `StateSpec` | One carried state: `name`, `owner`, `role` (`fifo`, `sync`, `tail`, `drop`, `hold`, `h`, `c`), symbolic `shape` with `'B'` / `'T'`, `dtype`, `init_frames` / `init_value` / `init_tensor`, `steady_frames`, `max_frames`, `frame_numel`, and `bytes_steady` / `bytes_max`. `temporal.py:55-105`. | [ch07 §2.3](ch07_pipeline_and_data_structures.md), [ch11 §1.2](ch11_analysis_counts_and_states.md) |
| steady state | The regime after warm-up in which, at multiples of `min_hop`, every `N_n(T)` is affine in the call index with slope `hop / S_n`, so every state size and per-call shape is constant. Read off at `T_steady = T_max`. `README.md:119-121`. | [ch06 §1.6](ch06_exact_fifo_semantics.md), [ch11 §3.2](ch11_analysis_counts_and_states.md) |
| `StreamizeResult` | What `streamize()` returns: `forward_gm`, `flush_gm`, `state_specs`, `hop`, `min_hop`, `analysis` (the `Report`), `example_batch`, `time_dim`, plus `init_state()` and `runner()`. `temporal.py:162-191`. | [ch07 §2.5](ch07_pipeline_and_data_structures.md) |
| `SYNC` node | A node with two or more *distinct* time-bearing inputs (residual `add`, channel `cat`). Analysis requires equal `S`, takes the union interval `[min a_i, max b_i]`, emits `min_i N_i` frames and inserts delay lines where the counts differ. `registry/handlers/helpers.py:50-78` `elementwise_spec`. | [ch04 §1.2](ch04_multipath_alignment.md), [ch12 §1.8](ch12_builder_window_and_sync.md) |

### T

| term | definition | see |
|---|---|---|
| tail state | The last `tau = max(k_eff − s, 0)` frames of a transposed conv's overlap-add accumulator, which still await the next input frame; stored bias-free with a fixed size. `analysis.py:231-233`. | [ch11 §1.4](ch11_analysis_counts_and_states.md), [ch13 §1.3](ch13_builder_rnn_convt_upsample_crop.md) |
| `tau` / `D` / `h` (transposed conv) | `tau = max(k_eff − s, 0)` overlap tail; `D = p + max(0, s − k_eff)` frames removed at the end of the stream; `h = max(0, D − tau − op)` frames the forward path must hold back. `analysis.py:101-105` `_convt_consts`. | [ch05 §1.2](ch05_fractional_rates_and_min_hop.md), [ch11 §1.4](ch11_analysis_counts_and_states.md) |
| `TemporalSpec` | A handler's description of how one node behaves along time: `kind`, `time_dim` / `out_time_dim`, `k_eff`, `s`, `pl`, `pr`, `pad_value`, `f`, `p`, `op`, `crop`, `kernel_index`, `batch_first`, `recipe_args`, `extra`, and the `k_fwd` property. `temporal.py:28-52`. | [ch07 §2.2](ch07_pipeline_and_data_structures.md), [ch09 §1.1](ch09_registry_op_handlers.md) |
| time axis (`time_dim`) | The dim along which the sequence is chunked. Given for the input (`time_dim=-1` by default) and found for every other node as "the unique dim whose size changes with `L`"; `LAYOUT` ops may move it (`out_time_dim`). `axis.py:89-99`. | [ch08 §1.1](ch08_axis_tracking.md), [ch07 §2.2](ch07_pipeline_and_data_structures.md) |
| `T_max` | Horizon of the frame-count simulation: `max(4·hop, 2·⌈span⌉ + 2·hop, 64)` rounded up to a multiple of `hop`, so that warm-up is over and the horizon is a hop multiple; `steady_frames` are read at `T_max`. `analysis.py:386-387`. | [ch10 §1.3](ch10_analysis_rf_pass.md), [ch11 §1.2](ch11_analysis_counts_and_states.md) |

### U

| term | definition | see |
|---|---|---|
| `UnsupportedOpError` | Raised when an op cannot be streamed along time: unknown functions / modules, reductions over time, data-dependent slices, bidirectional RNNs, non-integer or non-nearest upsampling, etc. `errors.py:9-15`, registry handlers. | [ch09 §1.2](ch09_registry_op_handlers.md), [ch07 §2.6](ch07_pipeline_and_data_structures.md) |

### V

| term | definition | see |
|---|---|---|
| valid length | A sequence length at which a model's length-dependent padding and trimming are identities (Demucs: `L = 85 + 256·k`). Adapters are called only at valid lengths, and `length_step` tells axis tracking the period. | [ch16 §1.3](ch16_case_study_demucs_dns48.md) |

### W

| term | definition | see |
|---|---|---|
| warm-up | The first calls of a stream, during which FIFOs grow from their padding towards their steady size and the output emits fewer frames than `hop / S` (none for the first `b` input frames). Some states overshoot (`max_frames > steady_frames`). | [ch06 §1.3](ch06_exact_fifo_semantics.md) |
| working buffer | Peak bytes of simultaneously live tensor storage *during* one steady-state `forward_gm` call, measured with `_LiveTracker` (an `fx.Interpreter`) after a warm-up; views are not double-counted and the peak node is reported. `report.py:37-75`. | [ch06 §1.7](ch06_exact_fifo_semantics.md), [ch14 §1.5](ch14_runner_and_report.md) |

### Z

| term | definition | see |
|---|---|---|
| `ZooEntry` | One model-zoo record: `name`, seeded `build()`, `example_input()`, `time_dim`, `tags`, and the knobs `expect_error`, `batch_dim`, `hops`, `length_step`. Created by the `register(...)` decorator. `model_zoo/__init__.py:11-21` (`ZooEntry`), `:34-41` (`register`). | [ch15 §1.2](ch15_model_zoo_and_tests.md) |

## Next

[← Table of contents](table_of_content.md) — the end of the course. For the formulas behind these terms see [Appendix A](appendix_a_formula_cheatsheet.md).
