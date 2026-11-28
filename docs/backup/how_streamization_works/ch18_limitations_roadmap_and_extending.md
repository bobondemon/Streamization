# Chapter 18 — Limitations, roadmap, and extending the library

[← Table of contents](table_of_content.md) · 中文版：[ch18_limitations_roadmap_and_extending_zh.md](ch18_limitations_roadmap_and_extending_zh.md) · Next: [Chapter 19 — Lookahead vs latency](ch19_lookahead_vs_latency_label_shift.md)

## Goal

* Understand **why** each op the library rejects cannot be streamed exactly — sorted into three groups: needs the whole sequence, breaks the tracked time axis, or simply not implemented in v1.
* Read the four "Notes / limitations" of `README.md` as consequences of the design in ch06–ch13.
* For every roadmap item, know which functions of *this* code base would have to change.
* Extend the library yourself: `register_pointwise`, a `register_handler` reusing the shipped recipes, a new `Kind`.

Prerequisites: [ch07](ch07_pipeline_and_data_structures.md) (the three error types), [ch08](ch08_axis_tracking.md) (the length probes and `_check`), [ch09](ch09_registry_op_handlers.md) (`NodeCtx`, handler tables), [ch11](ch11_analysis_counts_and_states.md)–[ch13](ch13_builder_rnn_convt_upsample_crop.md) (what a `Kind` needs from analysis and builder).

## 1. Concept

### 1.1 Three reasons an op is rejected

Every rejection in `registry.py` / `axis.py` is one of three statements. The first two are *mathematical* (no implementation could be exact under the FIFO semantics of ch06); the third is *engineering* (nobody wrote the handler / builder recipe yet).

**(a) The op needs the whole sequence (or the future).** Output frame `j` depends on frames arbitrarily far ahead, so no finite lookahead `b` exists and `streamize` must refuse:

* *attention over time* (`nn.MultiheadAttention`, `F.scaled_dot_product_attention` with time on the key axis, `TransformerEncoder*`): every query attends to every key, including future ones. The fused op itself is accepted when no frame attends to another: time on a batch dim of q, k, v (attention within a frame), or on q's query axis with key / value free of time (a fixed memory); `is_causal=True` and a `dropout_p > 0` are then still refused, since the causal mask is anchored at frame 0 and dropout is random even in eval. Self-attention over time is accepted too when its `attn_mask` says the attention is bounded: see the next section.
* *softmax / normalisation / reduction over time* (`F.softmax(dim=time)`, `x.mean(dim=time)`, `x.abs().max()`, `GroupNorm` / `InstanceNorm` with time off the batch dim, `F.normalize`, `torch.norm`, `cumprod`): the value at frame `j` is divided by, or accumulates, a statistic of all frames. (`cumsum` along time is the exception: it is causal, and streams as `Kind.SCAN` with one accumulator frame, see E3; `CumulativeMean` and `CumulativeLayerNorm` are built on it.)
* *adaptive pooling* (`AdaptiveAvgPool*`): the kernel size is `ceil(L / out)`, i.e. it depends on the total length.
* *whole-signal statistics* in adapters (`x / x.std()`) and *BatchNorm in training mode*: statistics over the whole time axis — README "Streamizing your own backbone" says to move them outside the module / call `.eval()`.
* *bidirectional RNN* over time: the backward direction starts at the last frame. (Over another axis it is fine: the intra-frame RNN of a dual-path model runs over frequency with time folded into its batch dim, and streams frame-wise.)
* *positions that are not the frame index*: `arange(L)` itself is the absolute position `j` of frame `j`, which a chunk does not know, but it is causal — the running count of the frames — and `streamization/positions.py` streams it (§1.3). Other functions of the length are not rewritten and are caught early (the dynamic length may only feed `view/reshape/expand`): `arange(1, L + 1)`, `arange(L - 1, -L, -1)`, and all pairwise offsets `j − i`, a `(L, L)` matrix with time on two dims unless it is an attention mask that is a band.
* *flip / roll / sort / topk / diff over time, `fft` over time*: all reorder or transform the entire time axis at once.
* *a circular left pad over time*: it copies the last frames of the sequence, so the first output waits for the end.

**(b) The op breaks the tracked time axis.** The library needs one dimension that "is time" in every tensor (ch08). These ops destroy that invariant, so `S / a / b` cannot even be defined:

* *flatten merging time* (`nn.Flatten(1)` on `(B, C, T)`): the varying dim now has size `C·T`; the LAYOUT rule expects `L → L` and `_check` fails (`time length 20 -> 40` for a `(1, 2, 20)` input, §3.1).
* *Linear over time* (`nn.Linear(T, ·)`): its weight has the sequence length baked in; the 2L probe crashes it.
* *`cat` / `stack` along time*: two copies of the same frame index would have to exist at two positions.
* *strided time slice* `x[..., ::2]`: pure decimation is streamable in principle, but the phase of the stride relative to a chunk boundary is not tracked — use `MaxPool1d(1, stride)` (ch17 §1.4).
* *absolute prefix* `x[..., :c]`: frames beyond `c` must be *discarded* forever, which is a global property of the sequence; only `x[..., :-c]` (a fixed lag, CROP_TAIL) is a local operation.
* *suffix* `x[..., -c:]`: "the last `c` frames" is only known when the sequence ends (E1).
* *integer index* `x[:, 0]` on the time axis removes the axis entirely.
* *dynamic slice bounds* `x[..., :y.shape[-1]]` and *data-dependent ints flowing into tensor ops*: the analysis is static; a length that changes per chunk cannot decide an op's window. Likewise *matmul contracting over time*, *tensor-valued / boolean indexing*, `item()`, `tolist()`, `numpy()`.

**(c) Not implemented in v1.** Streamable, but the handler / builder recipe is missing:

* `ceil_mode=True` pooling — the output count is `ceil` instead of `floor`, so the last window may be partial and needs a special flush rule. `AvgPool` with `count_include_pad=False` *and* time padding — the divisor of the first / last window differs from the interior (an exact-rewrite exercise, E2).
* `linear` / `bilinear` interpolation — a window op with a fractional rate (roadmap). `reflect` / `replicate` padding (`F.pad`, the pad modules, a conv's `padding_mode`) — the pad values are *copies of frames*, so they are a window op with lookahead (roadmap); a circular left pad belongs to (a).
* `stft` / `istft` over time — framing plus a per-frame FFT, and overlap-add back: window ops with bounded state (`center=True` adds a reflect pad).
* `ConvTranspose` with explicit `output_size`, `*Cell` modules (use `nn.LSTM/GRU/RNN`), `split/chunk/unbind`, `einsum`, `bmm`, `gather/scatter`, `repeat/tile`, `PixelShuffle`, and any *unknown* op: unknown leaf modules are **not** assumed pointwise even when the shapes match (`registry/core.py:146-147`), and the error message tells you to call `register_pointwise` if they are.

*In-place writes* are handled before any of this (`streamization/inplace.py`, chapter 7) and refused only where the write cannot be expressed as data flow: it is read through another tensor (a view, a detach, the base of the written view), it lands in module state that the model reads, which every chunk would write again (also an idempotent one such as `x * self.p.clamp_(0)`: write `self.p.clamp(0)`), or it is a `+=` whose out-of-place trace would change the dtype. Two blind spots remain, both outside what a graph can show: a `+=` in a graph the caller traced with `fx.symbolic_trace` (the trace holds a plain `add`; pass the `nn.Module`), and a write inside a leaf module that bypasses the version counter (`x.data`, numpy).

`GroupNorm` / `InstanceNorm` belong to (a): they normalise every sample over `(C, T)` / `T`. The handler (`_per_sample_norm`, `pointwise.py`) therefore accepts them only when time *is* the batch dim -- frames folded into it, or a time-major layout -- where each frame is its own sample and the op is pointwise. Caveat: PyTorch's `InstanceNorm1d(affine=True)` crashes on an empty batch, which a stream with lookahead feeds during warm-up; use `affine=False` or `GroupNorm(C, C)`.

### 1.2 The "Notes / limitations" explained (`README.md:356-365`)

1. **"Exact" is `allclose`, not bit-exact.** The streaming graph calls the *same* kernels (`StreamConv`, `StreamPool`, ch12) but on different tensor lengths per chunk, and PyTorch may pick a different algorithm (blocking / vectorisation) per length, so results can differ at the 1e-7 level. §3.3 shows `5.96e-08`.
2. **Shapes vary during warm-up.** The FIFO starts with `pl` frames (ch06); until `N(T)` becomes affine the per-call output lengths change. After warm-up *and* with hops that are multiples of `min_hop`, every tensor length is constant — that is what the roadmap's static graph exploits.
3. **One time-bearing input.** `run_shape_props` extends only `args[0]` along time (`axis.py:139`), and `analyze` takes `input_name` as the single placeholder with `extra["placeholder"]` (`analysis.py:393`).
4. **Interval bounds are a superset on fractional paths.** `_pass_rf` propagates `[a, b]` as an interval (`analysis.py:133-150`). Along integer strides every frame in the interval is really used (ch17's autograd test), but after a `ConvTranspose` or `Upsample` different output phases use different subsets of the interval, and the union is reported.

### 1.3 Roadmap: what each item would take in this code base (`README.md:367-379`; the PT2E items are in `docs/pt2e.md`, "Roadmap")

* **Static-shape steady-state graph** — implemented. `specialize` (`steady.py:166-254`) runs the forward graph once in steady state with an `fx.Interpreter`, replaces every python-int node by its value, drops the `narrow` / `pad` / `cat` members that became no-ops and the states that are empty, and `warm_up` (`steady.py:107-135`) finds the number of calls before that state is reached. `SteadyRunner` (`runner.py:64`) runs the warm-up on the dynamic graph and then switches. The warm-up itself is implemented too (`static_warmup=True`): `specialize` freezes each warm-up call at the states before it (`WarmupGraph`, `steady.py:38`), keeping every state among the outputs because a warm-up call fills the ones that start empty, so a lowered deployment needs no eager graph except the flush. What is still open is a static flush graph.
* **Linear / bilinear interpolation.** Nearest upsample is `Kind.UPSAMPLE` (`S/f`, `a −= (f−1)/f·S`, `b` unchanged). Linear interpolation additionally reads the *next* input frame for every output phase, so it is a window op with a fractional rate: `S' = S/f`, `b' = b + S` (one frame of lookahead), and the builder needs a CONVT-like rule (a fixed tail of one input frame kept across calls, a flush that replicates the last frame). `upsample_spec` (`registry/handlers/resample.py:58-59`) is where the mode check would be relaxed.
* **Reflect / replicate padding.** The left pad of `reflect` copies frames `1..pl` — so the first outputs depend on frames *after* the anchor (a lookahead `pl`), and the right pad copies the last frames, which only the flush knows. It is therefore a WINDOW with `pl` lookahead and a special flush; `_pad_spec` (`registry/handlers/window.py:166-170`) rejects it today. `circular` needs the *whole* sequence (its left pad is the last frames) and stays in group (a); its error says "not streamable".
* **Plain causal / block-wise attention with a KV cache.** *Bounded-window* attention is done, and needed no new `Kind`: `WindowAttention` (`ops/attention.py`) is `F.pad` + `Tensor.unfold` (a WINDOW of `past + future + 1` frames) with the softmax over the window dim, so frame `i` sees frames `i − past .. i + future`, the state is the last `past + future` keys / values and the lookahead is `future`. The padded slots are masked through a `valid` channel windowed like the keys, since a zero key would take softmax weight. What stays rejected: `past = None` (plain causal: exact, but the cache grows with the sequence, so there is no bounded state to give), a fused `scaled_dot_product_attention` over time without a mask, or with one that is not a bounded band (see below), and block-wise masks (not shift-invariant: only valid when the chunk is a multiple of the block, i.e. `length_step`). Absolute and rotary positions, which need a frame counter as state, are done (next item). A new `Kind` (say `ATTN`) would only be needed for the unbounded cache.

  The fused op with a banded mask is rewritten into this window before the analysis (`streamization/sdpa_rewrite.py`, run by `streamize()` after `normalize_exported`). A hand-built sliding window (`arange`, comparisons), a slice of a max-length buffer (`self.band[:T, :T]`, through `torch.export`) or a relative-position bias such as ALiBi (a float mask, per head) are functions of the length alone. If the mask's sub-graph never reads an input's *values*, it is evaluated by itself at several lengths, and it must be one Toeplitz band `bias[j − i]`, the same at every length and attending offset 0. It then becomes `window_attention(q, k, v, past, future, bias=..., scale=...)` exactly. The band is located at a length at least four times its reach, so plain causal (`tril`) shows up as unbounded rather than as a wide window. A mask that is `(T, T)` but no such band is refused at the SDPA node with the reason ("not a band", "not a bounded band", "does not let a frame attend to itself"), and so is one written in place by an op outside its own computation, which evaluating it alone would not see. `nn.MultiheadAttention` with a banded mask streams through `torch.export` (fx keeps the module a leaf, which is refused): after the rewrite its out-projection still folds time into the batch *time-major*, `(T, B, E) -> (T·B, E)` and back with a `view`. Row `t·B + b` holds frame `t` of item `b`, so the rows between the fold and the unfold are frame-wise exactly as in the batch-major fold of the dual-path RNN, and a chunk of `c` frames is `c·B` rows. `_fold_spec` (`registry/handlers/shape.py`) accepts the batch dim on either side of time and records the order in `extra["fold_major"]`; `_propagate_fold` (`axis.py`) carries it through the region, refuses an op that mixes the two orders, and the unfold must restore the order the fold used (the zoo entries `mha_time_major_banded`, `bad_fold_order_swapped`, `bad_mixed_fold_orders`).
* **Absolute positions and RoPE** — implemented, without a new `Kind`. The frame index `j` is causal: it is the number of frames before frame `j`, a running sum of ones. `positions_as_frame_index` (`streamization/positions.py`) runs after the SDPA rewrite and rewrites `arange(0, T, 1)` with `T` a time length into `cumsum(ones_like(x reduced to its time axis, int64), 0) - 1`, and a slice `table[..., :T]` of a tensor that does not depend on the input into `index_select(table, dim, <that index>)`. The cumsum is the SCAN of ch11 with an int64 accumulator, so the counter is exact over any stream length (a float32 one would stop at 2²⁴ frames), and everything after it is an ordinary op: `sin` / `cos`, an `outer` product with the inverse frequencies, the rotation `q·cos + rotate_half(q)·sin`, an `Embedding` (`lookup_spec`, `registry/handlers/pointwise.py`). Which tensor `T` is the length of is never guessed: a direct `y.size(d)` names it, and the arithmetic `torch.export` writes for an intermediate length must be the very symbolic expression export recorded for that tensor's shape (lengths that merely agree at the probes, `T // 2 * 2` at an even `T`, are refused). The counter reads no values, so the analysis does not widen the receptive field to `a = −inf` as it does for a real SCAN. An index written in place streams too (`streamization/inplace.py` runs first and makes the write data flow). Three cases stay out: a slice that `torch.export` writes back into the table (`index_select` would write into a copy), an `arange` that builds an attention mask (the SDPA rewrite reads it as a band first, and the SDPA handler explains a mask it cannot use), and a dim that holds time folded into the batch, whose row index is not a position. Note what exactness means here: positions grow with the stream, so a model trained on short clips sees positions it never saw, and in float32 large angles lose precision — offline and stream identically, so the stream still equals the offline model, but the offline model itself may degrade on a long stream. The zoo entries are in `model_zoo/positions.py`; `tests/test_positions.py` covers token inputs, a counter past 2²⁴, and the refusals.
* **Multiple time-bearing inputs.** `_time_inputs` (`analysis.py:88-99`) already collects several inputs per node, but the placeholder handling assumes one (`registry/core.py:133-137`, `analysis.py:393`, `wrappers.py:110-112`) and `StreamRunner.feed` takes one chunk. Each extra input needs its own `S = 1` anchor plus a SYNC at the first merge.
* **Exact receptive-field sets on fractional paths.** Replace the interval `[a, b]` by a per-output-phase set (`s` intervals for a stride-`s` CONVT); `Report.receptive_field` would report the union and the phases.
* **Windowed quantization statistics, and int8 states** (the open items under PT2E; `docs/pt2e.md`). A dynamic scale or an observer statistic taken over a bounded window of `W` frames is a reduction over a window — `WINDOW(k=W, s=1)` sliding, `WINDOW(k=W, s=W)` block-wise — so its `[a, b]`, lookahead and FIFO follow from ch03 / ch06 unchanged; today the whole-tensor form is rejected by `_dynamic_per_tensor` (`registry/handlers/quant.py:96-101`) and the moving-average observer by `_observer` (`registry/handlers/quant.py:238-250`). A running statistic is causal recurrent state (`a = −inf`, like RNN). Separately, the FIFOs of a quantized graph hold the dequantized float frames; moving the state in front of the `dequantize` would store int8 and quarter the keeping buffer.

## 2. Where it lives in the code

Every rejection site, in pipeline order (all messages are `UnsupportedOpError` unless marked AT = `AxisTrackingError`, AL = `AlignmentError`):

| stage | code | rejects |
|---|---|---|
| shape probe | `axis.py:34-41` `_Prop.run_node` | AT: any op that *crashes* at `2L` or `B+1` (`Linear(T, ·)`) |
| time-axis inference | `axis.py:89-99` `_varying_dim` | AT: rank changes with `L`; more than one dim varies |
| dynamic ints | `axis.py:261-262`, `:274-284` | ints derived from `size(time)` feeding anything but view/reshape/expand/int arithmetic |
| final RNN state | `axis.py:340-343` | any consumer of `h_n` / `c_n` except `output` |
| length check | `axis.py:211-223` `_expected_out_len`, `:225-255` `_check` | AT: a spec whose `L → L'` does not match its `Kind` rule (`flatten`, wrong handlers, §3.3) |
| forbidden tables | `registry/handlers/names.py:61-73` `_FORBIDDEN_FNS`, `registry/handlers/names.py:74-79` `_FORBIDDEN_METHODS`, `registry/handlers/names.py:80-94` `_FORBIDDEN_MODULES` | attention, adaptive pool, fft/stft, sort/topk, split/chunk, `*Cell`, reflect/replicate/circular pad … |
| ops with `dim` | `registry/handlers/names.py:48-59` tables → `_dim_op` `registry/handlers/pointwise.py:26-50` | reductions / softmax / flip / roll / cumprod / cat / stack along time; `dim=None` reductions |
| conv | `registry/handlers/window.py:31-32`, `:40-41`, `:61`, `:66`, `:75-76` | `padding_mode != 'zeros'`, `'same'` with stride, weight on the time axis |
| pooling | `registry/handlers/window.py:100-111` `_pool_params`, `:124-125`, `:146-147` | `ceil_mode`, `count_include_pad=False` + padding, `return_indices` |
| pad | `registry/handlers/window.py:164-172` `_pad_spec` | dynamic amounts, non-constant mode along time, negative pad |
| convT / upsample | `registry/handlers/resample.py:27-28`, `registry/handlers/resample.py:55-65` `upsample_spec` | explicit `output_size`, explicit `size`, non-nearest mode, non-integer factor |
| RNN | `registry/handlers/recurrent.py:19-31` `_rnn_module` | bidirectional, time axis not where the module expects, non-constant `h0` |
| getitem | `registry/handlers/shape.py:27-28`, `:52-55`, `:79-101` | tensor/bool index, integer index, dynamic bound, stride, `[..., -c:]`, `[..., :c]`, start+stop |
| linear / matmul / norms | `registry/handlers/pointwise.py:110-111` `_linear`, `registry/handlers/pointwise.py:123-131` `_matmul`, `registry/handlers/pointwise.py:252-253` `_batchnorm`, `registry/handlers/pointwise.py:275-276`, `registry/handlers/pointwise.py:287-288` `_layernorm_*`, `registry/handlers/pointwise.py:317-318` `_softmax_module`, `registry/handlers/pointwise.py:327-328` `_glu_module` | contraction over time; training BN; normalised / split dims containing time |
| elementwise | `registry/handlers/helpers.py:58`, `registry/handlers/helpers.py:63`, `registry/handlers/helpers.py:73` `elementwise_spec`; `registry/handlers/helpers.py:40` `single_time_input`; `registry/handlers/context.py:47` `in_time` | AT: time lost / misaligned; constant input varying along time; tuple consumed directly |
| in-place writes | `streamization/inplace.py` `out_of_place` (before the analysis) | a write read through another tensor, or into module state that is read; a `+=` that fx promotes; aliases that differ, or cannot be checked, at another length or batch |
| unknown ops | `registry/core.py:141-158` `extract` | unknown module / function / method → "use `register_pointwise()`" |
| rates / builder | `analysis.py:124-127`; `builder.py:184`, `builder.py:189`, `registry/recipes/builtin.py:54`, `registry/handlers/resample.py:55` | AL: SYNC inputs with different `S`; no recipe for a `Kind`; functional `conv2d(padding='same')`; unknown `recipe_args["type"]` |

The rejection corpus, `model_zoo/unsupported.py` (26 entries, verified by `test_zoo_model_errors`, `tests/test_model_zoo.py:23-27`); the error column and the node names are printed by the last snippet of §3.1:

| model | line | error | raised at / why |
|---|---|---|---|
| `bad_softmax_over_time` | `builder.py:15` | `UnsupportedOpError` | `softmax`: `_dim_op`, `dim=-1` is time (a) |
| `bad_mean_over_time` | `:23` | `UnsupportedOpError` | `mean`: `_dim_op`, `dim=2` is time (a) |
| `bad_global_reduction` | `:28` | `UnsupportedOpError` | `max_1`: reduction over all dims (a) |
| `bad_bidirectional_gru` | `registry/handlers/context.py:20` | `UnsupportedOpError` | `g`: `_rnn_module` bidirectional (a) |
| `bad_maxpool_ceil_mode` | `wrappers.py:34` | `UnsupportedOpError` | `body_0`: `_pool_params` ceil_mode (c) |
| `bad_avgpool_count_include_pad` | `:50` | `UnsupportedOpError` | `body_0`: `_pool_params` (c, see E2) |
| `bad_linear_interpolation` | `:55` | `UnsupportedOpError` | `body_0`: `upsample_spec` mode (c) |
| `bad_attention` | `registry/handlers/context.py:47` | `UnsupportedOpError` | `att`: `_FORBIDDEN_MODULES` (a) |
| `bad_flatten_time` | `wrappers.py:61` | `AxisTrackingError` | `body_1`: the `Linear(40, 3)` crashes at `2L` (b) |
| `bad_linear_over_time` | `:82` | `AxisTrackingError` | `body_0`: `Linear(20, 20)` crashes at `2L` (b) |
| `bad_groupnorm` | `wrappers.py:76` | `UnsupportedOpError` | `body_1`: `_FORBIDDEN_MODULES` (a) |
| `bad_adaptive_pool` | `registry/handlers/context.py:79` | `UnsupportedOpError` | `body_0`: `_FORBIDDEN_MODULES` (a) |
| `bad_strided_time_slice` | `:97` | `UnsupportedOpError` | `getitem`: step ≠ 1 (b) |
| `bad_time_prefix_slice` | `wrappers.py:91` | `UnsupportedOpError` | `getitem`: `[..., :5]` (b) |
| `bad_batchnorm_training` | `:107` | `UnsupportedOpError` | `bn`: `_batchnorm` training (a) |
| `bad_cat_along_time` | `:122` | `UnsupportedOpError` | `cat`: `_dim_op(is_cat)` (b) |
| `bad_unknown_op` | `:127` | `UnsupportedOpError` | `cummax`: unknown function (c) |
| `bad_final_hidden_reuse` | `registry/handlers/helpers.py:40` | `UnsupportedOpError` | `transpose`: consumes the final RNN state (a) |
| `bad_lstm_cell` | `:145` | `UnsupportedOpError` | `getitem`: `x[:, 0]` removes time — the `GRUCell` is never reached (b/c) |
| `bad_rnn_over_folded_time` | `:157` | `UnsupportedOpError` | `g`: `_framewise_rnn`, the RNN's sequence dim is the folded batch⊗time dim (b) |
| `bad_folded_output` | `:172` | `UnsupportedOpError` | `output`: returns a folded tensor, whose chunks cannot be concatenated (b) |
| `bad_folded_sync` | `:178` | `UnsupportedOpError` | `add`: a delay line on a folded tensor (analysis, pass 2) (b) |
| `bad_rnn_over_time_major_fold` | `:194` | `UnsupportedOpError` | `g`: as `bad_rnn_over_folded_time`, over time-major `(t, b)` rows (b) |
| `bad_conv_over_time_major_fold` | `:209` | `UnsupportedOpError` | `c`: `_propagate_fold`, a window op along the folded rows (b) |
| `bad_fold_order_swapped` | `:225` | `UnsupportedOpError` | `reshape_1`: `_fold_spec`, unfolds a time-major fold as `(B, T)` (b) |
| `bad_mixed_fold_orders` | `:235` | `UnsupportedOpError` | `add`: `_propagate_fold`, adds a batch-major and a time-major fold (b) |

The generic forbidden handler is tiny — it only fires when a time-bearing input is present, so the same op on a constant is still allowed:

```python
# streamization/registry/handlers/helpers.py:91-96
def forbidden(reason: str) -> Callable:
    def h(ctx: NodeCtx) -> TemporalSpec:
        if not ctx.time_args():
            return const_spec(ctx)
        raise ctx.err(reason)
    return h
```

The two (c) rejections of pooling live in one helper shared by module and functional forms:

```python
# streamization/registry/handlers/window.py:100-111
def _pool_params(ctx, kind, nd, ki, kernel, stride, padding, dilation, ceil_mode, count_include_pad):
    if isinstance(stride, (tuple, list)) and len(stride) == 0:
        stride = None                   # ATen's "same as kernel_size"
    k = ntuple(kernel, nd)[ki]
    s = ntuple(kernel if stride is None else stride, nd)[ki]
    p = ntuple(padding, nd)[ki]
    d = ntuple(dilation, nd)[ki]
    if ceil_mode:
        raise ctx.err("ceil_mode=True pooling is not supported in v1")
    if kind == "avg" and not count_include_pad and p > 0:
        raise ctx.err("AvgPool with count_include_pad=False and time padding > 0 is not supported in v1")
    return k, s, p, d
```

The two graph-level rules of `classify_graph` are not tied to one op: an int carrying `dyn_time` may only reach `_DYN_OK_METHODS` / `_DYN_OK_FUNCTIONS` (`view`, `reshape`, `expand`, `new_*`, `size`, `torch.reshape`), int arithmetic or `output` (`axis.py:274-284`); and a `getitem` result flagged `final_state` (the RNN's `h_n` / `c_n`, `registry/handlers/shape.py:32`, `:35`) may only be consumed by `output` (`axis.py:340-343`).

The two extension points. Both register at `P_USER`, the top band, so a registered type beats the built-in (or forbidden) entry for itself or for a parent class (chapter 9 §2.10):

```python
# streamization/registry/core.py:56-90
def _register(reg: Registry, target, handler: Callable, priority: int) -> None:
    """File `target` under the table its type calls for.

    A tuple of nn.Module subclasses is a module entry, not a function one: the module table
    stores tuples itself (the unary-activation sweep is one), so `(A, B)` must not fall
    through to the function table, where it could never match.
    """
    if isinstance(target, str):
        reg.method(target, handler, priority=priority)
    elif _is_module_target(target):
        reg.module(target, handler, priority=priority)
    else:
        reg.function(target, handler, priority=priority)


def _is_module_target(target) -> bool:
    ts = target if isinstance(target, tuple) else (target,)
    return bool(ts) and all(isinstance(t, type) and issubclass(t, nn.Module) for t in ts)


def register_pointwise(target, *, priority: int = P_USER):
    """Declare a function / method name / module type pointwise along time.

    Accepts a tuple of module types too. Returns `target`, so it also works as a decorator:

        @register_pointwise
        class Swish(nn.Module): ...
    """
    _register(REGISTRY, target, elementwise_spec, priority)
    return target


def register_handler(target, handler: Callable, *, priority: int = P_USER) -> None:
    """Bind `handler(ctx) -> TemporalSpec` to a function, a method name or a module type."""
    _register(REGISTRY, target, handler, priority)
```

`handler_for(target)` is the decorator form of `register_handler`, and `scoped()` undoes every registration made inside it — the examples below use it so that each section starts from a clean registry.

## 3. Worked example

The snippets below run in order in one Python session (from the repo root). `warnings.simplefilter("ignore")` only keeps the output clean; importing `model_zoo` registers every entry. `trace_with_leaves` uses a custom `fx.Tracer` to keep our own module types as leaves — plain `symbolic_trace` would trace *through* them, and their bodies (`sigmoid`, `F.pad`, `F.avg_pool1d`) already stream. The `register_*` calls of §3.2 and §3.3 change the global tables, for this session only:

```python
import warnings; warnings.simplefilter("ignore")
import torch, torch.nn as nn, torch.nn.functional as F, torch.fx as fx
from streamization import streamize, UnsupportedOpError, AxisTrackingError
from streamization.registry import (register_pointwise, register_handler, register_recipe,
                                    single_time_input, const_spec, window_spec, EmitCtx, scoped)
from streamization.temporal import TemporalSpec, Kind
from streamization.runner import verify_equivalence
from model_zoo import by_name

def trace_with_leaves(model, *leaf_types):
    class T(fx.Tracer):
        def is_leaf_module(self, m, qualname):
            return isinstance(m, leaf_types) or super().is_leaf_module(m, qualname)
    return fx.GraphModule(model, T().trace(model))
```

### 3.1 Three errors, three stages

```python
from model_zoo import by_name
for name in ["bad_softmax_over_time", "bad_flatten_time", "bad_final_hidden_reuse"]:
    e = by_name(name)
    try:
        streamize(e.build(), e.example_input(), time_dim=e.time_dim)
    except (UnsupportedOpError, AxisTrackingError) as err:
        print(f"{name:28s} {type(err).__name__:18s} {err}")
```

```
bad_softmax_over_time        UnsupportedOpError node 'softmax': operates along the time axis (not streamable)
bad_flatten_time             AxisTrackingError  node 'body_1': fails when the sequence length changes (RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x80 and 40x3))
bad_final_hidden_reuse       UnsupportedOpError node 'transpose': consumes the final RNN state 'getitem_1' (only the graph output may)
```

Three different detectors fired: a registry handler (`_dim_op`, `registry/handlers/pointwise.py:51`), the `2L` shape probe (`axis.py:41` — note the node is the *Linear*, not the `Flatten`: `(1, 80)` no longer fits `40 × 3`), and the graph-level rule of `classify_graph` (`axis.py:343`). Without the `Linear`, the `Flatten` alone is caught by the length check instead — the first line below checks that; then every one of the zoo's 27 rejected models is streamized and its exception type and failing node printed (the table of §2):

```python
from model_zoo import Seq, ZOO, unsupported
try:
    streamize(Seq(nn.Flatten(1)), torch.randn(1, 2, 20))
except AxisTrackingError as err:
    print(type(err).__name__, err)
for e in ZOO:
    if e.name not in vars(unsupported):                         # the entries of model_zoo/unsupported.py
        continue
    try:
        streamize(e.build(), e.example_input(), time_dim=e.time_dim, batch_dim=e.batch_dim)
        print(e.name, "streamed?!")
    except (UnsupportedOpError, AxisTrackingError) as err:
        print(f"{e.name:30s} {type(err).__name__:18s} {err.node}")
```

```
AxisTrackingError node 'body_0': time length 20 -> 40 does not match the layout rule (expected 20)
bad_softmax_over_time          UnsupportedOpError softmax
bad_mean_over_time             UnsupportedOpError mean
bad_global_reduction           UnsupportedOpError max_1
bad_bidirectional_gru          UnsupportedOpError g
bad_maxpool_ceil_mode          UnsupportedOpError body_0
bad_avgpool_count_include_pad  UnsupportedOpError body_0
bad_linear_interpolation       UnsupportedOpError body_0
bad_attention                  UnsupportedOpError att
bad_flatten_time               AxisTrackingError  body_1
bad_linear_over_time           AxisTrackingError  body_0
bad_groupnorm                  UnsupportedOpError body_1
bad_adaptive_pool              UnsupportedOpError body_0
bad_strided_time_slice         UnsupportedOpError getitem
bad_time_prefix_slice          UnsupportedOpError getitem
bad_batchnorm_training         UnsupportedOpError bn
bad_cat_along_time             UnsupportedOpError cat
bad_unknown_op                 UnsupportedOpError cummax
bad_final_hidden_reuse         UnsupportedOpError transpose
bad_lstm_cell                  UnsupportedOpError getitem
bad_rnn_over_folded_time       UnsupportedOpError g
bad_folded_output              UnsupportedOpError output
bad_folded_sync                UnsupportedOpError add
bad_rnn_over_time_major_fold   UnsupportedOpError g
bad_conv_over_time_major_fold  UnsupportedOpError c
bad_fold_order_swapped         UnsupportedOpError reshape_1
bad_mixed_fold_orders          UnsupportedOpError add
```

`Flatten(1)` turns `(1, 2, 20)` into `(1, 40)`: the varying dim the shape runs see has length 40, while the LAYOUT rule expects the output length to equal the input's 20.

### 3.2 `register_pointwise`: a custom activation

`Swish` with a learnable-looking `beta` is pointwise along time, but as a leaf it is unknown:

```python
class Swish(nn.Module):
    def __init__(self, beta=1.5):
        super().__init__(); self.beta = beta
    def forward(self, x):
        return x * torch.sigmoid(self.beta * x)

class Net(nn.Module):                 # Conv1d(2, 4, 5, padding=2) -> Swish -> MaxPool1d(2)
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(2, 4, 5, padding=2); self.act = Swish(); self.pool = nn.MaxPool1d(2)
    def forward(self, x):
        return self.pool(self.act(self.conv(x)))

torch.manual_seed(0)
m = Net().eval(); x = torch.randn(1, 2, 32)
gm = trace_with_leaves(m, Swish)
try:
    streamize(gm, x)
except UnsupportedOpError as e:
    print("before:", type(e).__name__, e)
register_pointwise(Swish)
res = streamize(gm, x)
print("after :", res.analysis.analysis.infos["act"].spec.kind, " min_hop =", res.min_hop)
print("max abs err over hops (2, 6, 32) =", verify_equivalence(gm, res, x, hops=(2, 6, 32)))
```

```
before: UnsupportedOpError node 'act': unknown module type Swish; use register_pointwise() if it is pointwise along time
after : Kind.POINTWISE  min_hop = 2
max abs err over hops (2, 6, 32) = 0.0
```

`register_pointwise(Swish)` is exactly what `tests/test_extension_api.py:47-54` does with its `Weird` module; the builder then emits `act` with `emit_copy` (ch12), copying the module unchanged into the streaming graph.

### 3.3 `register_handler`: a causal moving average as a WINDOW

A module that averages the last `k` frames (left zero-pad, no lookahead). Two halves, as in ch09 §2.11: a handler saying `Kind.WINDOW` with `pl = k − 1`, and a recipe saying how to compute it on a buffered chunk. The module exposes only its own `k` — it does not have to imitate `nn.AvgPool1d`'s attributes in order to borrow the built-in `"pool_module"` recipe:

```python
class CausalAvgPool1d(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k
    def forward(self, x):
        return F.avg_pool1d(F.pad(x, (self.k - 1, 0)), self.k, 1)

def causal_avg_handler(pl_override=None):          # what it does to the time axis
    def h(ctx):
        a, t = single_time_input(ctx)
        if a is None:
            return const_spec(ctx)
        k = ctx.module.k
        pl = k - 1 if pl_override is None else pl_override
        #                      t, k, s, d, pl, pr, pad_value, ki, recipe_args
        return window_spec(ctx, t, k, 1, 1, pl, 0, 0.0, 0, {"type": "causal_avg", "k": k})
    return h

def causal_avg_emit(ec: EmitCtx):                  # how to compute it on a chunk
    # ec.x is the FIFO buffer: the pl = k-1 frames of history are already prepended, so
    # there is deliberately no F.pad here -- that is what streaming replaces.
    return ec.call_function(F.avg_pool1d, (ec.x, ec.recipe_args["k"], 1))
```


First unregistered, then with a deliberately wrong handler (`pl = 0`), then the right one, on `Conv1d(2, 4, 3, padding=1) → CausalAvgPool1d(4) → relu`, `x = randn(1, 2, 32)`:

```python
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(2, 4, 3, padding=1); self.avg = CausalAvgPool1d(4)
    def forward(self, x):
        return torch.relu(self.avg(self.conv(x)))

torch.manual_seed(0)
m = Model().eval(); x = torch.randn(1, 2, 32)
gm = trace_with_leaves(m, CausalAvgPool1d)
try:
    streamize(gm, x)
except UnsupportedOpError as e:
    print("unregistered      :", e)
register_recipe(Kind.WINDOW, "causal_avg", causal_avg_emit)
register_handler(CausalAvgPool1d, causal_avg_handler(pl_override=0))
try:
    streamize(gm, x)
except AxisTrackingError as e:
    print("wrong handler     :", type(e).__name__, e)
register_handler(CausalAvgPool1d, causal_avg_handler())
res = streamize(gm, x); i = res.analysis.analysis.infos["avg"]; s = i.spec
print(f"correct handler   : kind = {s.kind.value}  k = {s.k_eff}  s = {s.s}  pl = {s.pl}  pr = {s.pr}  S = {i.S}  a = {i.a}  b = {i.b}")
print("states            :", [(st.name, st.role, st.init_frames, st.steady_frames) for st in res.state_specs])
print(f"output rf / lookahead: {res.analysis.receptive_field} / {res.analysis.lookahead}  min_hop = {res.min_hop}")
print("max abs err over hops (1, 3, 8, 32) =", verify_equivalence(gm, res, x, hops=(1, 3, 8, 32)))
```

The handler registered second replaces the first: both are `P_USER` entries for the same type, and inside a band a later registration wins (ch09 §2.10).

```
unregistered      : node 'avg': unknown module type CausalAvgPool1d; use register_pointwise() if it is pointwise along time
wrong handler     : AxisTrackingError node 'avg': time length 32 -> 32 does not match the window rule (expected 29)
correct handler   : kind = window  k = 4  s = 1  pl = 3  pr = 0  S = 1  a = -4  b = 1
states            : [('s0_conv_fifo', 'fifo', 1, 2), ('s1_avg_fifo', 'fifo', 3, 3)]
output rf / lookahead: 6.0 / 1.0  min_hop = 1
max abs err over hops (1, 3, 8, 32) = 5.960464477539063e-08
```

* The wrong handler is caught by `_check` (`axis.py:253-258`): with `pl = 0` the WINDOW rule predicts `(32 − 4)//1 + 1 = 29` output frames, but the module produced 32. The length probes are your safety net when writing handlers.
* With `pl = 3`: `S = 1`, `a = −1 − 3 = −4`, `b = 1 + (4 − 1 − 3) = 1` (ch10's WINDOW rule applied to the conv's `a = −1, b = 1`); `rf = 6`, lookahead stays 1 — a causal op adds context, not latency.
* The FIFO of `avg` is initialised with `pl = 3` zero frames (ch06) and holds 3 in steady state — exactly the `F.pad(x, (3, 0))` of the offline module, now spread across calls.
* The error is `5.96e-08`, not 0: `avg_pool1d` on chunk lengths 1/3/8/32 picks different kernels (§1.2, note 1).

`res.forward_gm.code` shows the standard `emit_window` block twice (`cat` with the FIFO, `size`, `pad`, `narrow`, ch12) around the recipe's `avg_pool1d` call. If your op needs nothing beyond the buffering, the built-in `"pad"` recipe (`registry/recipes/builtin.py:83-101`) is a pure FIFO you can reuse by name.

### 3.4 Adding a new `Kind` — the checklist

A handler can only express the existing kinds. A new temporal behaviour (e.g. `ATTN` with a KV cache, or `LINEAR_UPSAMPLE`) touches, in pipeline order:

1. `temporal.py:16-26` — add the `Kind` member; add any new fields to `TemporalSpec` (`:29-48`).
2. `registry/handlers/` — a handler returning the spec, in the op module of its family, registered from that module's `install(reg)` or via `register_handler` / `handler_for`. If the new kind's emit varies per op, its recipes go in `registry/recipes/` (see step 6 below).
3. `axis.py:211-223` `_expected_out_len` — the `L → L'` rule, so `_check` validates your handler.
4. `analysis.py:109-154` `_pass_rf` — the `S, a, b` update (`a = −inf` for recurrent kinds).
5. `analysis.py:190-272` `_pass_counts` — `N(T)` and every carried state as a `StateSpec` (role name, initial frames, `frames` array for steady / max sizes).
6. `builder.py:147-184` `_emit` dispatch + an `emit_*` method for forward *and* flush (`self.final`), writing `self.state_out[...]` for every state you declared.
7. `report.py:159-164` `rows` — decide what `k / s / pl / pr` mean for the new kind (they are `None` for non-window kinds today).
8. A zoo model (`model_zoo/`, ch15) with a wide hop set, a closed-form vs simulation test if `N(T)` has one, and — if the kind has an interval receptive field — an autograd check like `tests/test_receptive_field_reference.py:54`.

Only step 6 needs a library edit. If your new emitter has per-op variation — as WINDOW, CONVT and UPSAMPLE do — give it a recipe table of its own by calling `lookup_recipe(YourKind, spec, n)` the way `emit_window_compute` does (§2.11 of ch09); recipes for it are then registrable from outside, like every shipped one.

## 4. Exercises

**E1.** Why is `x[..., -c:]` rejected while `x[..., :-c]` streams? Which state does each of `x[..., :-c]` and `x[..., c:]` create, and with how many initial frames?

<details><summary>Answer</summary>

Run on `(1, 2, 20)`:

```python
for label, f in [("x[..., -3:]", lambda x: x[..., -3:]), ("x[..., :-3]", lambda x: x[..., :-3]), ("x[..., 3:]", lambda x: x[..., 3:])]:
    class M(nn.Module):
        def forward(self, x):
            return f(x)
    try:
        r = streamize(M(), torch.randn(1, 2, 20))
        i = r.analysis.analysis.infos["getitem"]
        print(f"{label:12s} OK   kind={i.spec.kind.value} crop={i.spec.crop} S={i.S} a={i.a} b={i.b} states={[(s.role, s.init_frames) for s in r.state_specs]}")
    except UnsupportedOpError as e:
        print(f"{label:12s} UnsupportedOpError: {e}")
```

```
x[..., -3:]  UnsupportedOpError: node 'getitem': x[..., -c:] (suffix of the time axis) is not streamable
x[..., :-3]  OK   kind=crop_tail crop=3 S=1 a=0 b=0 states=[('hold', 0)]
x[..., 3:]   OK   kind=crop_head crop=3 S=1 a=3 b=3 states=[('drop', 3)]
```

`x[..., :-c]` means "every frame except the last `c`": output `j` is input `j`, only the *decision to emit* is delayed until `c` more frames have arrived — a local rule (CROP_TAIL keeps a `hold` buffer of up to `c` frames, 0 initially, released never; the flush discards them). `x[..., c:]` drops the first `c` frames — a `drop` counter initialised to `c`, and `a = b = c` because output 0 is input `c`. `x[..., -c:]` means "the last `c` frames of the whole sequence": which frames those are is only known at `flush()`, and every earlier frame must be thrown away retroactively — there is no per-frame rule, so `registry/handlers/shape.py:94-95` rejects it.
</details>

**E2.** `bad_avgpool_count_include_pad` (`AvgPool1d(3, stride=1, padding=1, count_include_pad=False)`) is rejected at `registry/handlers/window.py:109-110`. Rewrite it with supported ops so that it is exactly equal offline *and* streams.

<details><summary>Answer</summary>

`count_include_pad=False` divides each window by the number of *real* frames in it (2 at the two edges, 3 inside). Both the windowed sum and the count are ordinary zero-padded average pools:

```python
class AvgNoPadCount(nn.Module):
    def forward(self, x):
        ones = x * 0 + 1                                  # pointwise: 1 wherever a real frame exists
        num = F.avg_pool1d(F.pad(x, (1, 1)), 3, 1) * 3    # windowed sum of x (zeros in the padding)
        cnt = F.avg_pool1d(F.pad(ones, (1, 1)), 3, 1) * 3 # number of real frames in each window
        return num / cnt

e = by_name("bad_avgpool_count_include_pad")
try:
    streamize(e.build(), e.example_input())
except UnsupportedOpError as err:
    print("original:", err)
torch.manual_seed(0)
x = torch.randn(1, 2, 20)
m = AvgNoPadCount()
ref = nn.AvgPool1d(3, stride=1, padding=1, count_include_pad=False)(x)
print("offline equal   :", torch.allclose(m(x), ref, atol=1e-6))
r = streamize(m, x)
print(f"min_hop = {r.min_hop}  rf = {r.analysis.receptive_field}  lookahead = {r.analysis.lookahead}")
print("kinds  :", [(n, i.spec.kind.value) for n, i in r.analysis.analysis.infos.items() if i.S is not None and not i.spec.extra.get("placeholder")])
print("stream max abs err (hops 1, 4, 7) =", verify_equivalence(m, r, x, hops=(1, 4, 7)))
```

```
original: node 'body_0': AvgPool with count_include_pad=False and time padding > 0 is not supported in v1
offline equal   : True
min_hop = 1  rf = 3.0  lookahead = 1.0
kinds  : [('mul', 'pointwise'), ('add', 'pointwise'), ('pad', 'window'), ('avg_pool1d', 'window'), ('mul_1', 'pointwise'), ('pad_1', 'window'), ('avg_pool1d_1', 'window'), ('mul_2', 'pointwise'), ('truediv', 'sync')]
stream max abs err (hops 1, 4, 7) = 0.0
```

The `ones` path is pointwise, so the two branches have identical `S, a, b` and the final `truediv` is a SYNC without delay. During streaming the left edge is handled by the `pad` FIFO (initial zeros → count 2 for frame 0) and the right edge by `flush()`, which injects the right pad into both branches. This is the "equivalent rewrite" pattern of README "Streamizing your own backbone".
</details>

**E3.** Predict what `torch.cumsum(x, dim=-1)`, `dim=1` and `torch.cumprod(x, dim=-1)` do on `(1, 2, 20)`. Which `Kind` is a cumulative sum along time, and what does it carry between calls?

<details><summary>Answer</summary>

`cumsum` has its own handler, `_cumsum` (`registry/handlers/pointwise.py`), which compares `dim` with the time axis. Over channels (`dim=1`) it is pointwise along time. Over time it is a running sum, so *causal*: the value at frame `j` is the state plus the inputs up to `j`. It gets `Kind.SCAN`: `S' = S`, `a = −inf`, `b' = b`, `N(T) = N_in(T)`, and one state of one frame, the accumulator (`role="acc"`, zero at the start). Each call emits `cumsum(chunk) + acc` and keeps the last output frame as the new accumulator (`Builder.emit_scan`). `cumprod` and the other scans over time are still refused.

```python
for label, f in [("torch.cumsum(x, dim=-1)", lambda x: torch.cumsum(x, dim=-1)), ("torch.cumsum(x, dim=1)", lambda x: torch.cumsum(x, dim=1)),
                 ("torch.cumprod(x, dim=-1)", lambda x: torch.cumprod(x, dim=-1))]:
    class M(nn.Module):
        def forward(self, x):
            return f(x)
    try:
        r = streamize(M(), torch.randn(1, 2, 20)); print(f"{label:26s} OK, states: {[s.role for s in r.state_specs]}")
    except UnsupportedOpError as e:
        print(f"{label:26s} UnsupportedOpError: {e}")
```

```
torch.cumsum(x, dim=-1)    OK, states: ['acc']
torch.cumsum(x, dim=1)     OK, states: []
torch.cumprod(x, dim=-1)   UnsupportedOpError: node 'cumprod': operates along the time axis (not streamable)
```

Because it is a plain `cumsum`, the running statistics built on it need no op of their own: `streamization.CumulativeMean` is `cumsum(x) / cumsum(ones_like(x))` and `streamization.CumulativeLayerNorm` is Conv-TasNet's cLN, the causal counterpart of `GroupNorm(1, C)` (`ops/layers.py`). A *decaying* running sum cannot be written that way (`decay ** -j` overflows), so it is the custom op `streamization.linear_scan` (`ops/linear_scan.py`), also a `Kind.SCAN`, which `ExponentialMovingAverage` uses; a statistic over the last `W` frames is a `WINDOW`, `Tensor.unfold` (`SlidingWindowStat`).
</details>

## Next

[Chapter 19 — Lookahead vs latency: label shifting and causal models](ch19_lookahead_vs_latency_label_shift.md): the reported lookahead is structural; shifting the training labels turns it into a latency / accuracy knob, and `d = b` is a causal model. Then [Appendix A](appendix_a_formula_cheatsheet.md) collects every formula on one page.
