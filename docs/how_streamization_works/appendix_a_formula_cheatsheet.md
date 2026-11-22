# Appendix A — Formula cheat-sheet

[← Table of contents](table_of_content.md) · 中文版：[appendix_a_formula_cheatsheet_zh.md](appendix_a_formula_cheatsheet_zh.md) · Next: [Appendix B — Glossary](appendix_b_glossary.md)

Every formula of the course on one page, in the notation of the chapters. Code names appear in the formulas as: `k_eff` → $k_{\mathrm{eff}}$, `k_fwd` → $k_{\mathrm{fwd}}$, `pl` / `pr` → $\mathrm{pl}$ / $\mathrm{pr}$, `op` → $\mathrm{op}$, `tau` → $\tau$, `N_in` → $N_{\mathrm{in}}$, `T_max` → $T_{\max}$, `min_hop` → $H$. Each row links to the chapter that derives it and cites the line that implements it (`file:line`, checked against the current source). "Distill" is Araujo et al. 2019, [*Computing Receptive Fields of Convolutional Neural Networks*](https://distill.pub/2019/computing-receptive-fields/). No exercises here — the appendix is a lookup table.

## A.1 Distill: single-path arithmetic and branch alignment

Layer $l = 1, \dots, L$ of a chain has kernel $k_l$, stride $s_l$, left padding $p_l$, right padding $q_l$; $f_0$ is the network input, $f_L$ the output; $r_l$ is the receptive-field size measured in $f_l$, $[u_l, v_l]$ the region of $f_l$ that one output element depends on. Distill walks **backward** ($l \to l - 1$) from $r_L = 1$, $u_L = v_L = j$, $S_L = 1$, $P_L = 0$.

| Eq. | formula | meaning | chapter |
|---|---|---|---|
| (1) | $r_{l-1} = s_l \cdot r_l + (k_l - s_l)$ | size recurrence, one layer back | [ch03 §1.2](ch03_receptive_field_single_path.md) |
| (2) | $r_0 = \sum_{l=1}^{L} (k_l - 1) \prod_{i=1}^{l-1} s_i + 1$ | closed form of the size; padding does not appear | [ch03 §1.2](ch03_receptive_field_single_path.md) |
| (3) | $u_{l-1} = -p_l + u_l \cdot s_l$ | left end of the region, one layer back | [ch03 §1.3](ch03_receptive_field_single_path.md) |
| (4) | $v_{l-1} = -p_l + v_l \cdot s_l + k_l - 1$ | right end of the region, one layer back | [ch03 §1.3](ch03_receptive_field_single_path.md) |
| (5) | $u_0 = u_L \prod_{i=1}^{L} s_i - \sum_{l=1}^{L} p_l \prod_{i=1}^{l-1} s_i$ | closed form of the left end | [ch03 §1.3](ch03_receptive_field_single_path.md) |
| (6) | $v_0 = v_L \prod_{i=1}^{L} s_i - \sum_{l=1}^{L} (1 + p_l - k_l) \prod_{i=1}^{l-1} s_i$ | closed form of the right end | [ch03 §1.3](ch03_receptive_field_single_path.md) |
| — | $r_0 = v_0 - u_0 + 1$ | (5)–(6) recover (2); negative indices are "in the padding" | [ch03 §1.3](ch03_receptive_field_single_path.md) |
| — | $S_l = \prod_{i=l+1}^{L} s_i$ | effective stride of layer $l$ | [ch03 §1.4](ch03_receptive_field_single_path.md) |
| — | $P_l = \sum_{m=l+1}^{L} p_m \prod_{i=l+1}^{m-1} s_i$ | effective padding of layer $l$ | [ch03 §1.4](ch03_receptive_field_single_path.md) |
| (7) | $u_0 = -P_0 + u_L \cdot S_0$ | (5) for a single output element | [ch03 §1.4](ch03_receptive_field_single_path.md) |
| (8) | $S_{l-1} = s_l \cdot S_l$ | effective-stride recurrence | [ch03 §1.4](ch03_receptive_field_single_path.md) |
| (9) | $P_{l-1} = s_l \cdot P_l + p_l$ | effective-padding recurrence | [ch03 §1.4](ch03_receptive_field_single_path.md) |
| (10) | $c_0 = u_L \cdot S_0 - P_0 + (r_0 - 1)/2$ | receptive-field centre of output element $u_L$; consecutive centres are $S_0$ apart | [ch03 §1.4](ch03_receptive_field_single_path.md) |
| (11) | $S^{(i)} = S^{(j)}$ | alignment: equal effective stride on every pair of paths $i, j$ | [ch04 §1.1](ch04_multipath_alignment.md) |
| (12) | $-P^{(i)} + (r^{(i)} - 1)/2 = -P^{(j)} + (r^{(j)} - 1)/2$ | alignment: equal receptive-field centre ((10) without the common $u_L \cdot S_0$) | [ch04 §1.1](ch04_multipath_alignment.md) |
| — | $\mathrm{rf} = \max_i r^{(i)}$ — only when (11) and (12) hold | receptive field of a merge node (union of nested intervals) | [ch04 §1.1](ch04_multipath_alignment.md) |
| dilation | replace $k$ by $\alpha (k - 1) + 1$ everywhere | a dilated kernel (dilation $\alpha$) behaves like a larger dense kernel | [ch03 §1.2](ch03_receptive_field_single_path.md) |

## A.2 This repo's vocabulary: `S`, `a`, `b`

The repo walks **forward** in topological order from the input ($S = 1,\ a = b = 0$) and keeps `Fraction`s.

| quantity | formula | Distill counterpart | code | chapter |
|---|---|---|---|---|
| invariant | output frame $j$ reads net-input frames $[\, j \cdot S + a,\ j \cdot S + b \,]$ | $[u_0, v_0]$ with $u_L = v_L = j$ (Eqs. 5–6) | `streamization/temporal.py:131-133` | [ch03 §1.6](ch03_receptive_field_single_path.md) |
| anchor | $j \cdot S$ | $u_L \cdot S_0$ | — | [ch03 §1.6](ch03_receptive_field_single_path.md) |
| $S$ | cumulative stride = net-input frames per output frame, a `Fraction`; $S = 1$ at the input | effective stride $S_0$ (Eqs. 7–8) | `temporal.py:131`, `report.py:123-126` `effective_stride` | [ch03 §1.6](ch03_receptive_field_single_path.md), [ch05 §1.1](ch05_fractional_rates_and_min_hop.md) |
| effective padding | $-a$ (`None` when $a = -\infty$) | $P_0$ (Eqs. 7, 9) | `report.py:128-134` `effective_padding` | [ch03 §1.6](ch03_receptive_field_single_path.md), [ch17 §1.2](ch17_case_study_rf_backbones.md) |
| $\mathrm{rf}$ | $b - a + 1$; $\infty$ when $a = -\infty$ | $r_0$ (Eq. 2) | `temporal.py:151-157` `NodeInfo.rf` | [ch03 §1.6](ch03_receptive_field_single_path.md) |
| lookahead | $\max(b, 0)$ | not in Distill | `temporal.py:159-161` `NodeInfo.lookahead` | [ch03 §1.6](ch03_receptive_field_single_path.md), [ch06 §1.3](ch06_exact_fifo_semantics.md) |
| rate | $1/S$ = frames emitted per net-input frame | — | `temporal.py:147-149` `NodeInfo.rate` | [ch05 §1.1](ch05_fractional_rates_and_min_hop.md) |
| centre | $(a + b)/2$ ($= -P + (r - 1)/2$); undefined when $a = -\infty$ | $c_0$ for $j = 0$ (Eq. 10) | `analysis.py:66` `sync_details` | [ch04 §1.2](ch04_multipath_alignment.md) |
| $k_{\mathrm{eff}}$ | $d (k - 1) + 1$ (dilation $d$) | dilated kernel | `temporal.py:36`, `registry/handlers/window.py:15-16` `window_spec` | [ch03 §1.2](ch03_receptive_field_single_path.md) |
| $k_{\mathrm{fwd}}$ | $\max(k_{\mathrm{eff}}, s)$ — kernel used for *counting* in forward calls | — | `temporal.py:51-54` `TemporalSpec.k_fwd` | [ch06 §1.2](ch06_exact_fifo_semantics.md), [ch11 §1.3](ch11_analysis_counts_and_states.md) |
| output summary | `S_out`, `receptive_field`, `lookahead` read `output_infos[0]` | — | `analysis.py:44-54` | [ch10 §2.3](ch10_analysis_rf_pass.md) |
| bound quality | tight on integer-stride paths; across `CONVT` / `UPSAMPLE` only true dependencies $\subseteq [\, \lceil j \cdot S + a \rceil,\ \lfloor j \cdot S + b \rfloor \,]$ (a superset) | — | `README.md:323`, `tests/test_analysis.py:173-181` | [ch05 §1.7](ch05_fractional_rates_and_min_hop.md) |

## A.3 Forward receptive-field rules per `Kind` (`_pass_rf`, `streamization/analysis.py:109-154`)

$(S, a, b)$ is the triple of the node's first time-bearing input; every rule keeps $a' = -\infty$ when $a = -\infty$. Derivation pattern: if output $j$ reads input frames $[\mathrm{lo}(j), \mathrm{hi}(j)]$, it reads net-input $[\, \mathrm{lo}(j) \cdot S + a,\ \mathrm{hi}(j) \cdot S + b \,]$.

| `Kind` (parameters) | $\mathrm{lo}(j), \mathrm{hi}(j)$ | $S'$ | $a'$ | $b'$ | code | chapter |
|---|---|---|---|---|---|---|
| placeholder (network input) | — | $1$ | $0$ | $0$ | `analysis.py:114-116` | [ch03 §2](ch03_receptive_field_single_path.md) |
| `POINTWISE`, `LAYOUT` | $j,\ j$ | $S$ | $a$ | $b$ | `analysis.py:131-132` | [ch03 §2](ch03_receptive_field_single_path.md) |
| `WINDOW` ($k_{\mathrm{eff}}, s, \mathrm{pl}$) | $j s - \mathrm{pl}$, $j s - \mathrm{pl} + k_{\mathrm{eff}} - 1$ | $S \cdot s$ | $a - \mathrm{pl} \cdot S$ | $b + (k_{\mathrm{eff}} - 1 - \mathrm{pl}) \cdot S$ | `analysis.py:133-136` | [ch03 §1.6](ch03_receptive_field_single_path.md) |
| `CONVT` ($k_{\mathrm{eff}}, s, p$) | $(j + p - k_{\mathrm{eff}} + 1)/s$, $(j + p)/s$ | $S/s$ | $a + \frac{p - k_{\mathrm{eff}} + 1}{s} \cdot S$ | $b + \frac{p}{s} \cdot S$ | `analysis.py:137-140` | [ch05 §1.2](ch05_fractional_rates_and_min_hop.md) |
| `UPSAMPLE` ($f$) | $(j - f + 1)/f$, $j/f$ | $S/f$ | $a - \frac{f - 1}{f} \cdot S$ | $b$ | `analysis.py:141-144` | [ch05 §1.3](ch05_fractional_rates_and_min_hop.md) |
| `CROP_HEAD` ($c$) | $j + c$, $j + c$ | $S$ | $a + c \cdot S$ | $b + c \cdot S$ | `analysis.py:145-148` | [ch05 §1.4](ch05_fractional_rates_and_min_hop.md) |
| `CROP_TAIL` ($c$) | $j,\ j$ | $S$ | $a$ | $b$ | `analysis.py:149-150` | [ch05 §1.4](ch05_fractional_rates_and_min_hop.md) |
| `RNN` (unidirectional) | $-\infty,\ j$ | $S$ | $-\infty$ | $b$ | `analysis.py:151-152` | [ch05 §1.5](ch05_fractional_rates_and_min_hop.md) |
| `SYNC` (inputs $i$) | all inputs | $S$ — all $S_i$ equal, else `AlignmentError` | $\min_i a_i$ | $\max_i b_i$ | `analysis.py:124-130` | [ch04 §1.2](ch04_multipath_alignment.md) |
| `CONST`, `output` | skipped (`S = None`) | | | | `analysis.py:112-113` | [ch10 §2.2](ch10_analysis_rf_pass.md) |

Consequences per window layer: $\mathrm{rf}' = \mathrm{rf} + (k_{\mathrm{eff}} - 1) \cdot S$ (Eq. 2 one term at a time) and $-a' = -a + \mathrm{pl} \cdot S$ (Eq. 9 read forward).

## A.4 Offline output-length rules (`_expected_out_len`, `streamization/axis.py:211-223`)

Used by stage 1 to check every handler's `TemporalSpec` against the traced shapes at both sequence lengths.

| `Kind` | $L_{\mathrm{out}}$ for $L$ input frames | code | chapter |
|---|---|---|---|
| `POINTWISE`, `LAYOUT`, `RNN`, `SYNC` | $L$ | `axis.py:213-214` | [ch08 §1.3](ch08_axis_tracking.md) |
| `WINDOW` | $\lfloor (L + \mathrm{pl} + \mathrm{pr} - k_{\mathrm{eff}})/s \rfloor + 1$ | `axis.py:215-216` | [ch08 §1.3](ch08_axis_tracking.md) |
| `CONVT` | $(L - 1) \cdot s - 2p + k_{\mathrm{eff}} + \mathrm{op}$ | `axis.py:217-218` | [ch05 §1.2](ch05_fractional_rates_and_min_hop.md) |
| `UPSAMPLE` | $L \cdot f$ | `axis.py:219-220` | [ch05 §1.3](ch05_fractional_rates_and_min_hop.md) |
| `CROP_HEAD`, `CROP_TAIL` | $L - c$ | `axis.py:221-222` | [ch05 §1.4](ch05_fractional_rates_and_min_hop.md) |

## A.5 Emitted-frame counts `N(T)` and state sizes (`_pass_counts`, `streamization/analysis.py:190-272`)

$T$ = net-input frames fed so far (vector $0, \dots, T_{\max}$), $N_{\mathrm{in}}$ = count vector of the node's first time-bearing input. Every state is packed by `_mk_state` (`analysis.py:182-187`): `init_frames` from the rule, `steady_frames = frames[T_steady]`, `max_frames = frames.max()`; names are `s{idx}_{node}_{role}` (`:204`), sync states add `_{branch}`.

| `Kind` | $N(T)$ | state (role) | frames vector | `init` | code | chapter |
|---|---|---|---|---|---|---|
| placeholder | $T$ | — | — | — | `analysis.py:199-201` | [ch06 §1.2](ch06_exact_fifo_semantics.md) |
| `POINTWISE`, `LAYOUT` | $N_{\mathrm{in}}$ | — | — | — | `analysis.py:210-211` | [ch06 §1.2](ch06_exact_fifo_semantics.md) |
| `WINDOW` | $\max\big(0,\ \lfloor (\mathrm{pl} + N_{\mathrm{in}} - k_{\mathrm{fwd}})/s \rfloor + 1\big)$ | `fifo` | $\mathrm{pl} + N_{\mathrm{in}} - s \cdot N$ | $\mathrm{pl}$ frames of `pad_value` ($0$, or $-\infty$ for max-pool) | `analysis.py:218-223` | [ch06 §1.2](ch06_exact_fifo_semantics.md), [ch11 §1.3](ch11_analysis_counts_and_states.md) |
| `SYNC` | $\min_i N_i$ | `sync_<branch>` — only if `surplus.max() > 0` (sets `needs_sync`) | $\mathrm{sync}_i = N_i - N$ | $0$ | `analysis.py:208-217` | [ch04 §1.3](ch04_multipath_alignment.md), [ch11 §1.3](ch11_analysis_counts_and_states.md) |
| `CONVT` | $N_1 = s \cdot N_{\mathrm{in}}$; $N_2 = \max(0, N_1 - p)$; $N = \max(0, N_2 - h)$ | `tail` (always) / `drop` (if $p > 0$; `int8`, shape `('T',)`) / `hold` (if $h > 0$) | $\tau$ (fixed) / $\max(0, p - N_1)$ / $\min(N_2, h)$ | $\tau$ / $p$ / $0$ | `analysis.py:224-240` | [ch11 §1.4](ch11_analysis_counts_and_states.md), [ch13 §1.3](ch13_builder_rnn_convt_upsample_crop.md) |
| `UPSAMPLE` | $f \cdot N_{\mathrm{in}}$ | — | — | — | `analysis.py:248-249` | [ch11 §1.3](ch11_analysis_counts_and_states.md) |
| `CROP_HEAD` | $\max(0, N_{\mathrm{in}} - c)$ | `drop` (`int8`, `('T',)`) | $\max(0, c - N_{\mathrm{in}})$ | $c$ | `analysis.py:243-246` | [ch05 §1.4](ch05_fractional_rates_and_min_hop.md), [ch13 §1.5](ch13_builder_rnn_convt_upsample_crop.md) |
| `CROP_TAIL` | $\max(0, N_{\mathrm{in}} - c)$ | `hold` | $\min(N_{\mathrm{in}}, c)$ | $0$ | `analysis.py:247-250` | [ch05 §1.4](ch05_fractional_rates_and_min_hop.md), [ch13 §1.5](ch13_builder_rnn_convt_upsample_crop.md) |
| `RNN` | $N_{\mathrm{in}}$ | `h` (and `c` for LSTM): fixed shape, `time_dim=None` | — | zeros, or a constant `h0` as `init_tensor` | `analysis.py:251-275`, `:281-288` `_rnn_h0` | [ch11 §1.3](ch11_analysis_counts_and_states.md), [ch13 §1.2](ch13_builder_rnn_convt_upsample_crop.md) |

Transposed-conv constants (`_convt_consts`, `analysis.py:102-106`; [ch05 §1.2](ch05_fractional_rates_and_min_hop.md), [ch11 §1.4](ch11_analysis_counts_and_states.md)):

| constant | formula | meaning |
|---|---|---|
| $\tau$ | $\max(k_{\mathrm{eff}} - s,\ 0)$ | overlap-add tail: frames of the accumulator still waiting for the next input frame |
| $D$ | $p + \max(0,\ s - k_{\mathrm{eff}})$ | frames removed at the end of the whole stream (right crop $p$ plus the empty gap when $k_{\mathrm{eff}} < s$) |
| $h$ | $\max(0,\ D - \tau - \mathrm{op})$ | frames the forward path must hold back (`hold` state) |

Closed form for a chain of windows (`tests/test_analysis.py:33-46`; [ch06 §1.2](ch06_exact_fifo_semantics.md), [ch06 §1.3](ch06_exact_fifo_semantics.md)):

| quantity | formula | reading |
|---|---|---|
| $N(T)$ | $\max\big(0,\ \lfloor (T - 1 - b)/S \rfloor + 1\big)$ | output $j$ exists once its last input frame $j \cdot S + b$ has arrived, i.e. $T - 1 \ge j \cdot S + b$ |
| first output frame | at $T = b + 1$ (for $b \ge 0$) | the first $b$ input frames produce nothing: the warm-up |
| per state | `init` = padding / counter start; `steady` = `frames[T_max]`; `max` = `frames.max()` over **all** integers $T$ | `max` covers ragged chunkings; `steady` is read at a hop multiple |

## A.6 Hop, per-call frames and the simulation horizon (`analyze`, `streamization/analysis.py:351-415`)

| quantity | formula | code | chapter |
|---|---|---|---|
| `min_hop` ($H$) | $\operatorname{lcm}$ over all nodes of $\mathrm{num}(S)$ (the numerator in lowest terms) | `analysis.py:367-372` | [ch05 §1.6](ch05_fractional_rates_and_min_hop.md) |
| `hop` | user value, default $H$; if $\mathrm{hop} \bmod H \ne 0$ only a warning — shapes become periodic with period $\operatorname{lcm}(\mathrm{hop}, H)/\mathrm{hop}$ calls | `analysis.py:406-408` | [ch06 §1.6](ch06_exact_fifo_semantics.md) |
| `in_frames_per_call` | $\mathrm{hop}/S_{\mathrm{in}}$ ($S$ of the first time-bearing input; $\mathrm{hop}$ for the placeholder) | `analysis.py:408` | [ch10 §2.3](ch10_analysis_rf_pass.md) |
| `out_frames_per_call` | $\mathrm{hop}/S$ | `analysis.py:409` | [ch05 §1.6](ch05_fractional_rates_and_min_hop.md) |
| $\mathrm{span}$ for the horizon | $\max$ over **every** node of $b - a$ (note: not $+1$), falling back to $b$ when $a = -\infty$ | `analysis.py:388-390` | [ch10 §1.3](ch10_analysis_rf_pass.md) |
| $T_{\max}$ | $\max(4 \cdot \mathrm{hop},\ 2 \lceil \mathrm{span} \rceil + 2 \cdot \mathrm{hop},\ 64)$, then rounded **up** to a multiple of $\mathrm{hop}$ | `analysis.py:391-392` | [ch10 §1.3](ch10_analysis_rf_pass.md) |
| $T_{\mathrm{steady}}$, $T$ | $T_{\mathrm{steady}} = T_{\max}$; $T = 0, 1, \dots, T_{\max}$ | `analysis.py:393-394` | [ch11 §1.2](ch11_analysis_counts_and_states.md) |
| steady-state theorem | at $T = m \cdot H$ every $N_n(T)$ is affine in $m$ with slope $H/S_n$ (an integer); state sizes are differences of counts, so they are constant after warm-up at hop multiples, periodic otherwise | `README.md:119-121` | [ch06 §1.6](ch06_exact_fifo_semantics.md), [ch11 §3.2](ch11_analysis_counts_and_states.md) |
| algorithmic latency | $\mathrm{lookahead} + \mathrm{hop}$ frames (exact streamer at the minimal hop) | — | [ch16 §1.4](ch16_case_study_demucs_dns48.md) |

## A.7 Memory: keeping and working buffer

| quantity | formula | code | chapter |
|---|---|---|---|
| `frame_numel` | product of the non-time dims of the example shape (example batch included) | `analysis.py:177-182` | [ch11 §1.2](ch11_analysis_counts_and_states.md) |
| bytes of a time state | `steady_frames · frame_numel · itemsize` (`bytes_steady`) and `max_frames · frame_numel · itemsize` (`bytes_max`) | `temporal.py:88-94` | [ch07 §2.3](ch07_pipeline_and_data_structures.md) |
| bytes of a fixed state (`h`, `c`) | product of the integer dims × `example_batch` for `'B'` × `itemsize` | `temporal.py:88-94` `_fixed_bytes` | [ch11 §1.5](ch11_analysis_counts_and_states.md) |
| keeping buffer (steady / max) | the sum of `bytes_steady` / of `bytes_max` over all states | `analysis.py:74-80`, `report.py:140-146` | [ch06 §1.7](ch06_exact_fifo_semantics.md), [ch14 §3.2](ch14_runner_and_report.md) |
| working buffer | peak, over the nodes of one steady-state `forward_gm` call, of the total `nbytes` of distinct live storages (views not double-counted); measured after $n_{\mathrm{warmup}} = \min\big(64,\ \lceil (\lfloor \mathrm{lookahead} \rfloor + 1)/\mathrm{hop} \rceil + 2\big)$ hop-sized feeds | `report.py:37-75` `measure_working_buffer` (`:49-50`), `:18-34` `_LiveTracker` | [ch06 §1.7](ch06_exact_fifo_semantics.md), [ch14 §1.5](ch14_runner_and_report.md) |
| initial state tensors | `torch.full(concrete_shape(init_frames, B), init_value)` or `init_tensor.detach().clone()` | `temporal.py:188-203` `init_state` | [ch07 §2.5](ch07_pipeline_and_data_structures.md) |

## A.8 Tolerances and guarantees

| check | value | code | chapter |
|---|---|---|---|
| streamed vs offline | `torch.allclose(rtol=1e-5, atol=1e-6)` in fp32, for **any** chunking (including empty chunks) | `runner.py:148-177` `verify_equivalence` (`:107`), `README.md:319` | [ch01 §1.1](ch01_overview.md), [ch14 §1.3](ch14_runner_and_report.md) |
| lengths | exact: a shape mismatch is an `AssertionError`, not a numerical error | `runner.py:173` | [ch14 §1.3](ch14_runner_and_report.md) |
| test hop set | $1, H, 2H, H + 1, \lfloor L/3 \rfloor, L$ plus random chunkings of length $0, \dots, 3H + 2$ | `tests/conftest.py:12-47` | [ch15 §1.3](ch15_model_zoo_and_tests.md) |
| receptive-field bounds | tight on integer-stride paths; superset across fractional rates (`d ⊆ expected`) | `README.md:323`, `tests/test_analysis.py:173-181` | [ch05 §1.7](ch05_fractional_rates_and_min_hop.md) |
| reference backbones | `rf / S / −a` equal to `google-research/receptive_field` on 8 / 8 models | `model_zoo/rf_backbones.py:41-50` `RF_REFERENCE` | [ch17 §3.1](ch17_case_study_rf_backbones.md) |
| Demucs adapter | sinc resamplers vs `denoiser` originals `atol=1e-5`; adapter vs original `forward` `atol=1e-4` on valid lengths; streamed vs offline max abs diff `7e-8`, SNR 109 dB | `tests/test_pretrained_demucs_dns48.py:16-17, 37`, `README.md:233` | [ch16 §1.1](ch16_case_study_demucs_dns48.md) |

## Next

[Appendix B — Glossary](appendix_b_glossary.md): every term used above, alphabetically, with the chapter that explains it.
