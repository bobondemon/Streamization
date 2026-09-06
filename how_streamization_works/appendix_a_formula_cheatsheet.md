# Appendix A — Formula cheat-sheet

[← Table of contents](table_of_content.md) · 中文版：[appendix_a_formula_cheatsheet_zh.md](appendix_a_formula_cheatsheet_zh.md) · Next: [Appendix B — Glossary](appendix_b_glossary.md)

Every formula of the course on one page, in the notation of the chapters (`S`, `a`, `b`, `k_eff`, `k_fwd`, `pl`,
`pr`, `tau`, `D`, `h`, `N(T)`, `T_max`). Each row links to the chapter that derives it and cites the line that
implements it (`file:line`, checked against the current source). "Distill" is Araujo et al. 2019,
[*Computing Receptive Fields of Convolutional Neural Networks*](https://distill.pub/2019/computing-receptive-fields/).
No exercises here — the appendix is a lookup table.

## A.1 Distill: single-path arithmetic and branch alignment

Layer `l = 1..L` of a chain has kernel `k_l`, stride `s_l`, left padding `p_l`, right padding `q_l`; `f_0` is the
network input, `f_L` the output; `r_l` is the receptive-field size measured in `f_l`, `[u_l, v_l]` the region of
`f_l` that one output element depends on. Distill walks **backward** (`l → l−1`) from `r_L = 1`, `u_L = v_L = j`,
`S_L = 1`, `P_L = 0`.

| Eq. | formula | meaning | chapter |
|---|---|---|---|
| (1) | `r_{l−1} = s_l·r_l + (k_l − s_l)` | size recurrence, one layer back | [ch03 §1.2](ch03_receptive_field_single_path.md) |
| (2) | `r_0 = Σ_{l=1..L} (k_l − 1)·Π_{i=1..l−1} s_i + 1` | closed form of the size; padding does not appear | [ch03 §1.2](ch03_receptive_field_single_path.md) |
| (3) | `u_{l−1} = −p_l + u_l·s_l` | left end of the region, one layer back | [ch03 §1.3](ch03_receptive_field_single_path.md) |
| (4) | `v_{l−1} = −p_l + v_l·s_l + k_l − 1` | right end of the region, one layer back | [ch03 §1.3](ch03_receptive_field_single_path.md) |
| (5) | `u_0 = u_L·Π_{i=1..L} s_i − Σ_{l=1..L} p_l·Π_{i=1..l−1} s_i` | closed form of the left end | [ch03 §1.3](ch03_receptive_field_single_path.md) |
| (6) | `v_0 = v_L·Π_{i=1..L} s_i − Σ_{l=1..L} (1 + p_l − k_l)·Π_{i=1..l−1} s_i` | closed form of the right end | [ch03 §1.3](ch03_receptive_field_single_path.md) |
| — | `r_0 = v_0 − u_0 + 1` | (5)–(6) recover (2); negative indices are "in the padding" | [ch03 §1.3](ch03_receptive_field_single_path.md) |
| — | `S_l = Π_{i=l+1..L} s_i` | effective stride of layer `l` | [ch03 §1.4](ch03_receptive_field_single_path.md) |
| — | `P_l = Σ_{m=l+1..L} p_m·Π_{i=l+1..m−1} s_i` | effective padding of layer `l` | [ch03 §1.4](ch03_receptive_field_single_path.md) |
| (7) | `u_0 = −P_0 + u_L·S_0` | (5) for a single output element | [ch03 §1.4](ch03_receptive_field_single_path.md) |
| (8) | `S_{l−1} = s_l·S_l` | effective-stride recurrence | [ch03 §1.4](ch03_receptive_field_single_path.md) |
| (9) | `P_{l−1} = s_l·P_l + p_l` | effective-padding recurrence | [ch03 §1.4](ch03_receptive_field_single_path.md) |
| (10) | `c_0 = u_L·S_0 − P_0 + (r_0 − 1)/2` | receptive-field centre of output element `u_L`; consecutive centres are `S_0` apart | [ch03 §1.4](ch03_receptive_field_single_path.md) |
| (11) | `S^{(i)} = S^{(j)}` | alignment: equal effective stride on every pair of paths `i, j` | [ch04 §1.1](ch04_multipath_alignment.md) |
| (12) | `−P^{(i)} + (r^{(i)} − 1)/2 = −P^{(j)} + (r^{(j)} − 1)/2` | alignment: equal receptive-field centre ((10) without the common `u_L·S_0`) | [ch04 §1.1](ch04_multipath_alignment.md) |
| — | `rf = max_i r^{(i)}` — only when (11) and (12) hold | receptive field of a merge node (union of nested intervals) | [ch04 §1.1](ch04_multipath_alignment.md) |
| dilation | replace `k` by `α·(k − 1) + 1` everywhere | a dilated kernel (dilation `α`) behaves like a larger dense kernel | [ch03 §1.2](ch03_receptive_field_single_path.md) |

## A.2 This repo's vocabulary: `S`, `a`, `b`

The repo walks **forward** in topological order from the input (`S = 1, a = b = 0`) and keeps `Fraction`s.

| quantity | formula | Distill counterpart | code | chapter |
|---|---|---|---|---|
| invariant | output frame `j` reads net-input frames `[j·S + a, j·S + b]` | `[u_0, v_0]` with `u_L = v_L = j` (Eqs. 5–6) | `streamization/temporal.py:119-121` | [ch03 §1.6](ch03_receptive_field_single_path.md) |
| anchor | `j·S` | `u_L·S_0` | — | [ch03 §1.6](ch03_receptive_field_single_path.md) |
| `S` | cumulative stride = net-input frames per output frame, a `Fraction`; `S = 1` at the input | effective stride `S_0` (Eqs. 7–8) | `temporal.py:119`, `report.py:123-127` `effective_stride` | [ch03 §1.6](ch03_receptive_field_single_path.md), [ch05 §1.1](ch05_fractional_rates_and_min_hop.md) |
| effective padding | `−a` (`None` when `a = −inf`) | `P_0` (Eqs. 7, 9) | `report.py:128-134` `effective_padding` | [ch03 §1.6](ch03_receptive_field_single_path.md), [ch17 §1.2](ch17_case_study_rf_backbones.md) |
| `rf` | `b − a + 1`; `inf` when `a = −inf` | `r_0` (Eq. 2) | `temporal.py:139-145` `NodeInfo.rf` | [ch03 §1.6](ch03_receptive_field_single_path.md) |
| lookahead | `max(b, 0)` | not in Distill | `temporal.py:147-149` `NodeInfo.lookahead` | [ch03 §1.6](ch03_receptive_field_single_path.md), [ch06 §1.3](ch06_exact_fifo_semantics.md) |
| rate | `1/S` = frames emitted per net-input frame | — | `temporal.py:135-137` `NodeInfo.rate` | [ch05 §1.1](ch05_fractional_rates_and_min_hop.md) |
| centre | `(a + b)/2` (= `−P + (r − 1)/2`); undefined when `a = −inf` | `c_0` for `j = 0` (Eq. 10) | `analysis.py:65` `sync_details` | [ch04 §1.2](ch04_multipath_alignment.md) |
| `k_eff` | `d·(k − 1) + 1` (dilation `d`) | dilated kernel | `temporal.py:33`, `registry.py:214-215` `_window_spec` | [ch03 §1.2](ch03_receptive_field_single_path.md) |
| `k_fwd` | `max(k_eff, s)` — kernel used for *counting* in forward calls | — | `temporal.py:48-51` `TemporalSpec.k_fwd` | [ch06 §1.2](ch06_exact_fifo_semantics.md), [ch11 §1.3](ch11_analysis_counts_and_states.md) |
| output summary | `S_out`, `receptive_field`, `lookahead` read `output_infos[0]` | — | `analysis.py:43-53` | [ch10 §2.3](ch10_analysis_rf_pass.md) |
| bound quality | tight on integer-stride paths; across `CONVT` / `UPSAMPLE` only `true ⊆ [⌈j·S + a⌉, ⌊j·S + b⌋]` | — | `README.md:228`, `tests/test_analysis.py:173-181` | [ch05 §1.7](ch05_fractional_rates_and_min_hop.md) |

## A.3 Forward receptive-field rules per `Kind` (`_pass_rf`, `streamization/analysis.py:108-153`)

`(S, a, b)` is the triple of the node's first time-bearing input; every rule keeps `a' = −inf` when `a = −inf`.
Derivation pattern: if output `j` reads input frames `[lo(j), hi(j)]`, it reads net-input `[lo(j)·S + a, hi(j)·S + b]`.

| `Kind` (parameters) | `lo(j), hi(j)` | `S'` | `a'` | `b'` | code | chapter |
|---|---|---|---|---|---|---|
| placeholder (network input) | — | `1` | `0` | `0` | `analysis.py:113-115` | [ch03 §2](ch03_receptive_field_single_path.md) |
| `POINTWISE`, `LAYOUT` | `j, j` | `S` | `a` | `b` | `analysis.py:130-131` | [ch03 §2](ch03_receptive_field_single_path.md) |
| `WINDOW` (`k_eff, s, pl`) | `j·s − pl`, `j·s − pl + k_eff − 1` | `S·s` | `a − pl·S` | `b + (k_eff − 1 − pl)·S` | `analysis.py:132-135` | [ch03 §1.6](ch03_receptive_field_single_path.md) |
| `CONVT` (`k_eff, s, p`) | `(j + p − k_eff + 1)/s`, `(j + p)/s` | `S/s` | `a + (p − k_eff + 1)/s · S` | `b + (p/s)·S` | `analysis.py:136-139` | [ch05 §1.2](ch05_fractional_rates_and_min_hop.md) |
| `UPSAMPLE` (`f`) | `(j − f + 1)/f`, `j/f` | `S/f` | `a − (f − 1)/f · S` | `b` | `analysis.py:140-143` | [ch05 §1.3](ch05_fractional_rates_and_min_hop.md) |
| `CROP_HEAD` (`c`) | `j + c`, `j + c` | `S` | `a + c·S` | `b + c·S` | `analysis.py:144-147` | [ch05 §1.4](ch05_fractional_rates_and_min_hop.md) |
| `CROP_TAIL` (`c`) | `j, j` | `S` | `a` | `b` | `analysis.py:148-149` | [ch05 §1.4](ch05_fractional_rates_and_min_hop.md) |
| `RNN` (unidirectional) | `−∞, j` | `S` | `−inf` | `b` | `analysis.py:150-151` | [ch05 §1.5](ch05_fractional_rates_and_min_hop.md) |
| `SYNC` (inputs `i`) | all inputs | `S` — all `S_i` equal, else `AlignmentError` | `min_i a_i` | `max_i b_i` | `analysis.py:123-129` | [ch04 §1.2](ch04_multipath_alignment.md) |
| `CONST`, `output` | skipped (`S = None`) | | | | `analysis.py:111-112` | [ch10 §2.2](ch10_analysis_rf_pass.md) |

Consequences per window layer: `rf' = rf + (k_eff − 1)·S` (Eq. 2 one term at a time) and `−a' = −a + pl·S`
(Eq. 9 read forward).

## A.4 Offline output-length rules (`_expected_out_len`, `streamization/axis.py:212-224`)

Used by stage 1 to check every handler's `TemporalSpec` against the traced shapes at both sequence lengths.

| `Kind` | `L_out` for `L` input frames | code | chapter |
|---|---|---|---|
| `POINTWISE`, `LAYOUT`, `RNN`, `SYNC` | `L` | `axis.py:214-215` | [ch08 §1.3](ch08_axis_tracking.md) |
| `WINDOW` | `(L + pl + pr − k_eff) // s + 1` | `axis.py:216-217` | [ch08 §1.3](ch08_axis_tracking.md) |
| `CONVT` | `(L − 1)·s − 2p + k_eff + op` | `axis.py:218-219` | [ch05 §1.2](ch05_fractional_rates_and_min_hop.md) |
| `UPSAMPLE` | `L·f` | `axis.py:220-221` | [ch05 §1.3](ch05_fractional_rates_and_min_hop.md) |
| `CROP_HEAD`, `CROP_TAIL` | `L − c` | `axis.py:222-223` | [ch05 §1.4](ch05_fractional_rates_and_min_hop.md) |

## A.5 Emitted-frame counts `N(T)` and state sizes (`_pass_counts`, `streamization/analysis.py:189-271`)

`T` = net-input frames fed so far (vector `0 .. T_max`), `N_in` = count vector of the node's first time-bearing
input. Every state is packed by `_mk_state` (`analysis.py:181-186`): `init_frames` from the rule,
`steady_frames = frames[T_steady]`, `max_frames = frames.max()`; names are `s{idx}_{node}_{role}` (`:203`), sync
states add `_{branch}`.

| `Kind` | `N(T)` | state (role) | frames vector | `init` | code | chapter |
|---|---|---|---|---|---|---|
| placeholder | `T` | — | — | — | `analysis.py:194-196` | [ch06 §1.2](ch06_exact_fifo_semantics.md) |
| `POINTWISE`, `LAYOUT` | `N_in` | — | — | — | `analysis.py:205-206` | [ch06 §1.2](ch06_exact_fifo_semantics.md) |
| `WINDOW` | `max(0, (pl + N_in − k_fwd) // s + 1)` | `fifo` | `pl + N_in − s·N` | `pl` frames of `pad_value` (`0`, or `−inf` for max-pool) | `analysis.py:217-222` | [ch06 §1.2](ch06_exact_fifo_semantics.md), [ch11 §1.3](ch11_analysis_counts_and_states.md) |
| `SYNC` | `min_i N_i` | `sync_<branch>` — only if `surplus.max() > 0` (sets `needs_sync`) | `sync_i = N_i − N` | `0` | `analysis.py:207-216` | [ch04 §1.3](ch04_multipath_alignment.md), [ch11 §1.3](ch11_analysis_counts_and_states.md) |
| `CONVT` | `N1 = s·N_in`; `N2 = max(0, N1 − p)`; `N = max(0, N2 − h)` | `tail` (always) / `drop` (if `p > 0`; `int8`, shape `('T',)`) / `hold` (if `h > 0`) | `tau` (fixed) / `max(0, p − N1)` / `min(N2, h)` | `tau` / `p` / `0` | `analysis.py:223-239` | [ch11 §1.4](ch11_analysis_counts_and_states.md), [ch13 §1.3](ch13_builder_rnn_convt_upsample_crop.md) |
| `UPSAMPLE` | `f·N_in` | — | — | — | `analysis.py:240-241` | [ch11 §1.3](ch11_analysis_counts_and_states.md) |
| `CROP_HEAD` | `max(0, N_in − c)` | `drop` (`int8`, `('T',)`) | `max(0, c − N_in)` | `c` | `analysis.py:242-245` | [ch05 §1.4](ch05_fractional_rates_and_min_hop.md), [ch13 §1.5](ch13_builder_rnn_convt_upsample_crop.md) |
| `CROP_TAIL` | `max(0, N_in − c)` | `hold` | `min(N_in, c)` | `0` | `analysis.py:246-249` | [ch05 §1.4](ch05_fractional_rates_and_min_hop.md), [ch13 §1.5](ch13_builder_rnn_convt_upsample_crop.md) |
| `RNN` | `N_in` | `h` (and `c` for LSTM): fixed shape, `time_dim=None` | — | zeros, or a constant `h0` as `init_tensor` | `analysis.py:250-268`, `:274-281` `_rnn_h0` | [ch11 §1.3](ch11_analysis_counts_and_states.md), [ch13 §1.2](ch13_builder_rnn_convt_upsample_crop.md) |

Transposed-conv constants (`_convt_consts`, `analysis.py:101-105`; [ch05 §1.2](ch05_fractional_rates_and_min_hop.md), [ch11 §1.4](ch11_analysis_counts_and_states.md)):

| constant | formula | meaning |
|---|---|---|
| `tau` | `max(k_eff − s, 0)` | overlap-add tail: frames of the accumulator still waiting for the next input frame |
| `D` | `p + max(0, s − k_eff)` | frames removed at the end of the whole stream (right crop `p` plus the empty gap when `k_eff < s`) |
| `h` | `max(0, D − tau − op)` | frames the forward path must hold back (`hold` state) |

Closed form for a chain of windows (`tests/test_analysis.py:45`; [ch06 §1.2](ch06_exact_fifo_semantics.md), [ch11 E4](ch11_analysis_counts_and_states.md)):

| quantity | formula | reading |
|---|---|---|
| `N(T)` | `max(0, ⌊(T − 1 − b)/S⌋ + 1)` | output `j` exists once its last input frame `j·S + b` has arrived, i.e. `T − 1 ≥ j·S + b` |
| first output frame | at `T = b + 1` (for `b ≥ 0`) | the first `b` input frames produce nothing: the warm-up |
| per state | `init` = padding / counter start; `steady` = `frames[T_max]`; `max` = `frames.max()` over **all** integers `T` | `max` covers ragged chunkings; `steady` is read at a hop multiple |

## A.6 Hop, per-call frames and the simulation horizon (`analyze`, `streamization/analysis.py:289-346`)

| quantity | formula | code | chapter |
|---|---|---|---|
| `min_hop` (`H`) | `lcm` over all nodes of `numerator(S)` (lowest terms) | `analysis.py:305-310` | [ch05 §1.6](ch05_fractional_rates_and_min_hop.md) |
| `hop` | user value, default `H`; if `hop mod H ≠ 0` only a warning — shapes become periodic with period `lcm(hop, H)/hop` calls | `analysis.py:311-315` | [ch06 §1.6](ch06_exact_fifo_semantics.md) |
| `in_frames_per_call` | `hop / S_in` (`S` of the first time-bearing input; `hop` for the placeholder) | `analysis.py:336` | [ch10 §2.3](ch10_analysis_rf_pass.md) |
| `out_frames_per_call` | `hop / S` | `analysis.py:337` | [ch05 §1.6](ch05_fractional_rates_and_min_hop.md) |
| `rf` for the horizon | `max` over output tensors of `b − a` (note: not `+ 1`; `0` when `a = −inf`) | `analysis.py:321` | [ch10 §1.3](ch10_analysis_rf_pass.md) |
| `look` | `max` over output tensors of `b` | `analysis.py:322` | [ch10 §1.3](ch10_analysis_rf_pass.md) |
| `T_max` | `max(4·hop, 2·⌈rf⌉ + 2·hop, 64)`, then rounded **up** to a multiple of `hop` | `analysis.py:323-324` | [ch10 §1.3](ch10_analysis_rf_pass.md) |
| `T_steady`, `T` | `T_steady = T_max`; `T = 0, 1, …, T_max` | `analysis.py:325-326` | [ch11 §1.2](ch11_analysis_counts_and_states.md) |
| steady-state theorem | at `T = m·H` every `N_n(T)` is affine in `m` with slope `H/S_n` (an integer); state sizes are differences of counts, so they are constant after warm-up at hop multiples, periodic otherwise | `README.md:114-116` | [ch06 §1.6](ch06_exact_fifo_semantics.md), [ch11 §3.2](ch11_analysis_counts_and_states.md) |
| algorithmic latency | `lookahead + hop` frames (exact streamer at the minimal hop) | — | [ch16 §1.4](ch16_case_study_demucs_dns48.md) |

## A.7 Memory: keeping and working buffer

| quantity | formula | code | chapter |
|---|---|---|---|
| `frame_numel` | product of the non-time dims of the example shape (example batch included) | `analysis.py:173-178` | [ch11 §1.2](ch11_analysis_counts_and_states.md) |
| bytes of a time state | `steady_frames · frame_numel · itemsize` (`bytes_steady`) and `max_frames · frame_numel · itemsize` (`bytes_max`) | `temporal.py:76-82` | [ch07 §2.3](ch07_pipeline_and_data_structures.md) |
| bytes of a fixed state (`h`, `c`) | product of the integer dims × `example_batch` for `'B'` × `itemsize` | `temporal.py:84-91` `_fixed_bytes` | [ch11 §1.5](ch11_analysis_counts_and_states.md) |
| keeping buffer (steady / max) | `Σ_states bytes_steady` / `Σ_states bytes_max` | `analysis.py:73-79`, `report.py:140-146` | [ch06 §1.7](ch06_exact_fifo_semantics.md), [ch14 §3.2](ch14_runner_and_report.md) |
| working buffer | peak, over the nodes of one steady-state `forward_gm` call, of the total `nbytes` of distinct live storages (views not double-counted); measured after `n_warmup = min(64, ⌈(⌊lookahead⌋ + 1)/hop⌉ + 2)` hop-sized feeds | `report.py:37-75` `measure_working_buffer` (`:49-50`), `:18-33` `_LiveTracker` | [ch06 §1.7](ch06_exact_fifo_semantics.md), [ch14 §1.5](ch14_runner_and_report.md) |
| initial state tensors | `torch.full(concrete_shape(init_frames, B), init_value)` or `init_tensor.clone()` | `temporal.py:163-177` `init_state` | [ch07 §2.5](ch07_pipeline_and_data_structures.md) |

## A.8 Tolerances and guarantees

| check | value | code | chapter |
|---|---|---|---|
| streamed vs offline | `torch.allclose(rtol=1e-5, atol=1e-6)` in fp32, for **any** chunking (including empty chunks) | `runner.py:79-95` `verify_equivalence` (`:94`), `README.md:225` | [ch01 §1.1](ch01_overview.md), [ch14 §1.3](ch14_runner_and_report.md) |
| lengths | exact: a shape mismatch is an `AssertionError`, not a numerical error | `runner.py:91` | [ch14 §1.3](ch14_runner_and_report.md) |
| test hop set | `{1, H, 2H, H+1, L//3, L}` plus random chunkings of length `0 .. 3H+2` | `tests/conftest.py:11-30` | [ch15 §1.3](ch15_model_zoo_and_tests.md) |
| receptive-field bounds | tight on integer-stride paths; superset across fractional rates (`d ⊆ expected`) | `README.md:228`, `tests/test_analysis.py:174-181` | [ch05 §1.7](ch05_fractional_rates_and_min_hop.md) |
| reference backbones | `rf / S / −a` equal to `google-research/receptive_field` on 8 / 8 models | `model_zoo/rf_backbones.py:41-50` `RF_REFERENCE` | [ch17 §3.1](ch17_case_study_rf_backbones.md) |
| Demucs adapter | sinc resamplers vs `denoiser` originals `atol=1e-5`; adapter vs original `forward` `atol=1e-4` on valid lengths; streamed vs offline max abs diff `7e-8`, SNR 109 dB | `tests/test_pretrained_demucs_dns48.py:16-17, 37`, `README.md:163` | [ch16 §1.1](ch16_case_study_demucs_dns48.md) |

## Next

[Appendix B — Glossary](appendix_b_glossary.md): every term used above, alphabetically, with the chapter that
explains it.
