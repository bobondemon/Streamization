# Streamizing an exported / PT2E-quantized graph

Status: **supported** for the pre-dispatch graph that `torch.export` returns from
`ep.module()` -- which is also what `prepare_pt2e` / `convert_pt2e` consume and produce.
Measured on torch 2.13 + torchao 0.18.

```python
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
from streamization import export_for_streaming, streamize

gm = export_for_streaming(model.eval(), x, time_dim=-1)   # Dim.AUTO on time and batch
prepared = prepare_pt2e(gm, quantizer)
...                                                       # calibrate, offline or on a stream
result = streamize(convert_pt2e(prepared), x)
```

`streamize()` also accepts an `ExportedProgram` directly (it calls
`ep.module(check_guards=False)`), and a plain `ep.module()` graph with its guard.

## What an exported graph changes, and where each is handled

| exported graph | handled in |
|---|---|
| `node.target` is an `OpOverload` (`aten.conv1d.default`) | `registry/handlers/aten.py`: the Python-API handler is registered again under every overload of the ATen packet with the same name. The function table is keyed by target, so this needs no new dispatch. |
| arguments are positional in schema order, defaults omitted | the schema order is the Python API's for every op reused as-is; the ones that differ have their own handler (`constant_pad_nd`, `upsample_nearest*.vec`, `batch_norm`, `prelu`) |
| conv takes list-valued stride / padding and a separate `.padding` overload for `'same'` | `_conv_fn(nd, fn=F.convNd)`: the recipe emits `F.conv*`, which takes both |
| `getitem` on tensors becomes one `aten.slice.Tensor` per dim, `INT64_MAX` meaning "no end"; `x[..., i]` becomes `aten.select.int` | `_slice` (LAYOUT / CROP_HEAD / CROP_TAIL), `_select` |
| an empty `dim` list means "reduce over every dim" (`aten.amax(x, [])`) | `_dim_op` reads `[]` as `None`, which rejects a reduction over time |
| `x.size(t)` becomes `aten.sym_size.int`, and its uses `aten.view` / `aten.reshape` / `aten.expand` | `shape._size` / `shape._view`, and the dynamic-length allowlist in `axis.py` |
| `nn.LSTM` becomes `aten.lstm.input(x, [h0, c0], params, ...)` with flat outputs `(out, h, c)`; an omitted `hx` becomes `aten.zeros(...)` | `recurrent._rnn_fn` (`flat_outputs`), a functional branch in `builder.emit_rnn`, the state shapes in `analysis` |
| `_guards_fn` call_module, `aten._assert_*` nodes, dead nodes, pytree codegen | `export.normalize_exported`, run first by `streamize()` on a copy |
| no `call_module` / `call_method` except observers | nothing: the functional handlers were already there |

Two things `normalize_exported` has to get right:

* **The guard.** `ep.module()` asserts the exported input shapes at runtime -- even with a
  dynamic dim it asserts the lower bound -- and a streaming chunk is shorter than any of
  them. It is a `call_module` of type `GuardsFn` marked `_is_impure`, so dead-code
  elimination keeps it; it is erased explicitly.
* **The output structure.** The pytree codegen returns `tree_unflatten(outputs)`, so the
  exported module returns a bare tensor while its graph's output node holds a 1-tuple.
  The builder writes a plain graph, so the output node is rebuilt from the `out_spec`
  and both graphs return the same structure.

## Quantization

After `convert_pt2e` a static-quantized graph is ATen plus quantize / dequantize pairs
from `torch.ops.quantized_decomposed` whose scale and zero point are constants, and the
weights are `get_attr` int8 tensors behind a `dequantize_per_channel` (CONST). So:

| op | rule |
|---|---|
| `quantize_per_tensor` / `dequantize_per_tensor` (all overloads) | pointwise |
| `quantize_per_channel` / `dequantize_per_channel` | pointwise unless `axis` is the time axis |
| `quantize_per_token` / `dequantize_per_token` / `choose_qparams_per_token*` | statistics over the last dim: pointwise when time is not the last dim |
| `choose_qparams.tensor` (dynamic per-tensor) | **rejected**: min/max over the whole tensor, time included |
| torchao `quantize_affine` / `dequantize_affine` / `choose_qparams_affine` | pointwise when `block_size` along time is 1 |
| `*_per_channel_group` | weights only |

The reference for the stream is the **quantized** offline model: a quantized graph is a
different function from the float one, and streaming must reproduce it, rounding
included. Because rounding turns a last-bit difference into a whole quantization step, the
risk is a conv over a chunk rounding differently from the conv over the whole sequence;
across all 71 quantized zoo models the worst difference seen is 1e-6, most are exactly 0.

## Observers: calibrating on a stream

The prepared graph (`prepare_pt2e`) holds observer modules. An observer's forward is the
identity, so the only question is whether the statistic it records depends on how the
sequence was cut:

* `MinMaxObserver`, `PerChannelMinMaxObserver` (channel axis not time), placeholder /
  no-op / fixed-qparams observers: **chunk-invariant**. min and max are associative and an
  empty chunk is skipped, so feeding a stream through `streamize(prepared)` ends with the
  offline qparams (to the last bit of the values observed -- a chunked conv can round
  differently) and `convert_pt2e` gives the same model. The streaming graph shares the
  observer modules with `prepared`, so calibration lands where `convert_pt2e` looks.
* `MovingAverage*Observer` (each call weighted equally), `HistogramObserver` (re-bins as
  the range grows), `RecordingObserver`: **rejected**.
* `FakeQuantize` (QAT): with its observer enabled it quantizes each chunk with the scale
  seen so far -- **rejected**; after `disable_observer` it is a fixed fake-quant, pointwise.

`streamize()` runs the graph several times itself (three shape probes and the working-buffer
measurement), which would calibrate the observers on the probe inputs; it restores every
buffer afterwards.

torch.ao and torchao each define their own observer classes, and torchao's are copies, not
subclasses. The handlers match both by base-class name (`QuantObserver` /
`QuantFakeQuantize` in `quant.py`), so importing streamization never imports torchao.

## QAT, and the order of the steps

`prepare_qat_pt2e` inserts `FusedMovingAvgObsFakeQuantize` modules and is exported in train
mode, so the graph also keeps BatchNorm's `num_batches_tracked.add_(1)`. After training:

| graph | streamizable? |
|---|---|
| QAT graph, observers still enabled | no -- each chunk would be fake-quantized with the scale seen so far |
| QAT graph after `move_exported_model_to_eval` + `apply(disable_observer)` | yes: every FakeQuantize is a fixed fake-quant (pointwise); the `add_` on a buffer is a CONST op |
| `convert_pt2e(...)` of it | yes: q/dq with constant qparams, BatchNorm folded into the conv |
| `convert_pt2e(..., use_reference_representation=True)` | yes: q/dq spelled out as `round` / `clamp` / `to(int8)` / integer arithmetic, all pointwise |

All three stream with error 0 against their own offline graph (`test_qat_graph_streams_after_training`).

The recommended order is: prepare (observers or fake-quant) on the float offline model ->
calibrate or fine-tune -> `convert_pt2e` -> `streamize`. Streamizing before `convert_pt2e` is
possible but only useful for calibrating on a stream (PTQ, min/max observers); the result
is a streaming *calibration* graph, not a deployable one.

Either way the streaming graph keeps the q/dq nodes: it copies every op of the offline graph and
only adds the buffering around the temporal ones. `convert_pt2e` output is the reference
quantized form -- float compute between q/dq pairs -- and so is its streaming graph. Getting an
integer kernel is the backend's job; lowering pattern-matches `dequantize -> conv -> quantize`,
which integer state (below) and the steady-state graph (after it) put back together.

## Integer state

A FIFO, a SYNC delay line or a crop hold only stores input frames and hands them back. When
those frames come straight out of a `dequantize` with constant qparams, the state holds the
dequantize's *integer* input instead and the builder re-emits the dequantize on the buffer:

```
cat([fifo_f32, dequantize(q)]) -> pad -> conv          # int_state=False
dequantize(pad(cat([fifo_int8, q]))) -> conv           # int_state=True (default)
```

A dequantize is elementwise, so `dq(cat(a, b)) == cat(dq(a), dq(b))` bit for bit: the conv sees
the same values, and all 71 quantized zoo models stream identically with and without it. The
state is a quarter of the bytes for int8, and the dequantize now feeds the conv directly; the
chunk's own dequantize is dropped when nothing else reads it.

The padding the FIFO starts with (and the flush appends) has to exist in the integer domain
(`Decoder.encode` in `registry/handlers/quant.py`):

| float padding | integer padding |
|---|---|
| `0.0` (conv, avg pool, `F.pad` default) | the zero point: `(zp - zp) * s == 0` exactly |
| `-inf` (MaxPool) | `quant_min`: it decodes to a value no larger than any real frame, and `pad <= k/2` keeps a real frame in every window, so the max is unchanged |
| another constant `v` (`F.pad(value=v)`) | `zp + round(v / s)` if the dequantize maps it back to `v` exactly in float32; otherwise the state stays float |

It applies to `quantized_decomposed.dequantize_per_tensor` (all overloads) and to
`dequantize_per_channel` when every channel has the same zero point (one padding integer
must decode to the padding value in every channel). It does not apply when the buffered
input is anything else -- a `relu` the quantizer left float, the graph input, a CONVT tail
(an output accumulation) or an RNN state. With a backend quantizer that annotates relu and
pooling (XNNPACK) that is almost nothing: 153 000 of 153 410 steady state bytes across the zoo
come straight out of a dequantize. `streamize(..., int_state=False)` turns it off.

## Lowering: the steady-state graph

Integer state puts the `dequantize` right in front of the conv again, but `forward_gm` still
wraps every temporal op for warm-up: a `pad` that lengthens a short buffer before the
dequantize, and a `narrow` that keeps the first `n_out` frames after the conv. Exported as
is, not one `dequantize -> conv [-> relu] -> quantize` pattern survives. In steady state --
after `W` warm-up calls, at a hop that is a multiple of `min_hop` -- the pad pads zero frames
and the narrow keeps every frame, so `result.export_steady(hop)` (`streamization/steady.py`)
drops them, folds every length to a constant, and removes the states that are empty:

```python
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.runtime import Runtime

steady = result.export_steady(hop=4)
lowered = to_edge_transform_and_lower(steady.export(), partitioner=[XnnpackPartitioner()])
program = Runtime.get().load_program(lowered.to_executorch().buffer)
method = program.load_method("forward")                 # keep `program` alive as long as `method`
runner = SteadyRunner(result, steady, program=lambda *a: tuple(method.execute(list(a))))
y = runner.run(x)                                       # W eager calls, then XNNPACK, then an eager flush
```

What was measured (`tests/test_steady.py`, `tests/test_lowering.py`, `examples/pt2e_xnnpack.py`):

| | result |
|---|---|
| steady graph vs `forward_gm` (every non-error zoo model, float64) | steady calls bit-identical; across the flush 1e-16 (a state is a view where eager had a copy, so the flush kernel rounds differently) |
| fusable quantized convs, backend-like quantizer | offline 4 / 4 / 14 / 17; `forward_gm` exported 0; steady graph 4 / 4 / 14 / 17 |
| XNNPACK | every conv inside a delegate; the state's int8 `cat` / `slice_copy` run outside, one partition per conv |
| XNNPACK stream vs the offline model on XNNPACK | bit-identical from one receptive field after warm-up |
| XNNPACK stream vs the q/dq reference | up to one output quantization step on ~1-5 % of values: the backend's integer rounding |

The one-receptive-field caveat is the warm-up: its calls run eagerly on the q/dq graph, whose
rounding can differ from XNNPACK's by a step, and the FIFOs carry those frames until they
leave the receptive field. Static warm-up graphs (one per warm-up call) would close it; that
is on the roadmap. Two zoo models do not lower even offline: `tasnet_like_separator`
(XNNPACK: "Attempting to convert non-NHWC compatible node to NHWC") and `unet_convt` (the
program fails to load, "error 0x1").

## Transposed convs: the sub-pixel rewrite

Streamed as it is, a transposed conv is a bias-free conv plus a float overlap-add into its
tail: the frames at a chunk boundary are sums of two calls, which no quantized kernel
computes. `export_for_streaming(..., subpixel_convtranspose=True)` (or
`rewrite.subpixel_convtranspose(model)`, before `prepare_pt2e`) replaces each one by the equal
sub-pixel form. Per spatial axis, output frame `o + p = t·s + r` receives tap `m` from input
`t - ⌊m·d/s⌋` when `r = (m·d) mod s`, so phase `r` is an ordinary conv over the input:

```
ConvTranspose(Cin, Cout, k, s, p, op, d, groups)
  = conv(Cin -> s·Cout, kernel ⌊d(k-1)/s⌋+1, padding R) -> interleave the s phases along the axis
    -> crop p + (R-Q)·s at the head, s(R+1) + p - d(k-1) - 1 - op at the tail
```

with `Q = ⌊d(k-1)/s⌋`, `R = ⌈(d(k-1)+1+op)/s⌉ - 1`. The interleave is a reshape that merges
the time axis with the phase axis just inside it; streamize treats it as an UPSAMPLE by `s`
(`registry/handlers/shape.py:time_merge_factor`), the crops as CROP_HEAD / CROP_TAIL. The
interleave goes one axis at a time, so a tensor never has more than 6 dims (XNNPACK's limit).

| | result |
|---|---|
| rewrite vs `ConvTranspose1d/2d` (k, s, d, p, op, groups grid) | float64 ≤ 1e-15 |
| 13 zoo models with transposed convs, incl. pretrained Demucs dns48 | stream = the original model; `min_hop`, lookahead, rate unchanged; no `tail` state |
| quantized (backend-like), steady graph | every conv fusable, no transposed conv left |
| XNNPACK | `convt_basic`, `convt_big_padding`, `convt_dilated_groups`, `convt2d_time_w/h`, `autoencoder_pool_convt`: stream = lowered offline, bit for bit, after one receptive field |

Costs:

* **Compute.** `s·(Q+1)` taps per input frame instead of `k`. A dense conv gives every phase
  the kernel of the longest one; the phases get equal tap counts exactly when `k` is a
  multiple of `s` and `d` is coprime to `s` (Demucs's k = 8, s = 4; k = 4, s = 2). Otherwise
  the rewrite emits a `SubpixelCostWarning` with the overhead and its cause: unequal tap
  counts (k = 3, s = 2: +33 %) or phases with no tap at all when `d` and `s` share a factor
  (k = 3, s = 2, d = 2: +100 %, those output frames are bias only). The weight grows by the
  same factor; the extra entries are zeros.
* **Quantization.** Nothing in the rewrite fixes a granularity; the quantizer decides. With
  per-tensor weights the rewritten conv has the same values rearranged (plus zeros), so the
  same scale and the same int8 weights: measured with XNNPACK's quantizer, the same qparams
  and outputs within 1e-7. With per-channel weights the conv has `s·Cout` output channels,
  one per (phase, channel), so each phase gets its own scale -- finer than the transposed
  conv's per-`Cout` scale, so a slightly different model (1 output step apart on the example).
  To keep the model you quantized, rewrite after `convert_pt2e` instead (below).
* **Memory.** In float the keeping buffer can grow (an input FIFO plus a crop hold instead
  of the tail; 64 -> 96 B for `convt_basic`, 383 -> 308 KB for dns48); in int8 it is a
  quarter of that.

### Rewriting after `convert_pt2e` (the default)

`streamize(q, x)` does this by default for every quantized transposed conv of a converted
graph (`subpixel_convtranspose=None`; `False` keeps the overlap-add, `True` rewrites float
transposed convs too); `rewrite.subpixel_convtranspose(q, only_quantized=True)` is the same
step on its own. It recognises a weight that is `dequantize(int8 get_attr)` and keeps it
quantized:

* the int8 values are only rearranged into the sub-pixel layout; the taps no phase uses hold
  the zero point (so they dequantize to 0, asymmetric weights included);
* per-channel scales and zero points (one per `Cout`, along axis 1 of the transposed conv's
  weight) are repeated for each phase along axis 0 of the conv's; per-tensor ones are kept;
* the `relu` / `quantize` after the transposed conv move in front of the interleave, so the
  graph keeps `dequantize -> conv [-> relu] -> quantize` and the interleave and crops move
  int8 frames. Both commute with moving frames, so nothing changes numerically.

The rewritten model therefore does the same integer arithmetic as the quantized transposed
conv, and every activation qparam is untouched: the reference is the model you quantized.

| | result |
|---|---|
| zoo transposed-conv models × {per-tensor, per-channel} | activation qparams unchanged; stream = the *original* quantized model; every conv fusable |
| XNNPACK, per-tensor and per-channel (`tests/test_lowering.py`) | the rewritten model = the original `dq -> convT -> q` model, bit for bit, offline; the stream equals it after one receptive field |
| `examples/pt2e_xnnpack.py`, per-channel | rewritten before `prepare_pt2e`: 4 / 4 fusable but a different model; after `convert_pt2e`: 4 / 4 fusable and identical to the original on XNNPACK |

Which to use: the default (after `convert_pt2e`) keeps the model you quantized; rewriting
before `prepare_pt2e` lets the quantizer see and calibrate plain convs, at the price of a
different model when weights are per channel. A
dequantize of constants is folded by `torch.export` and by symbolic tracing, so this path
needs the graph `convert_pt2e` returns, not a re-export of it.

`export_for_streaming` also exports every 1d max-pool as the equal 2d one over a unit height
(`rewrite.maxpool1d_as_2d`): torch.export specialises the time length of any `max_pool1d`
(torch 2.13), which a rewritten graph would then bake into the interleave's sizes.

## Testing

* `tests/test_export.py` (torch only): every non-error zoo model is exported *in float64* and
  streamed at the usual float64 tolerance; every error model still raises its error; plus
  the ATen argument forms and hand-built q/dq graphs. Exporting in float64 rather than
  converting afterwards matters: export bakes dtypes into the graph (an RNN's zero `h0`).
* `tests/test_pt2e.py` (torchao, `pt2e` extra): every zoo model through
  export -> prepare -> calibrate -> convert -> streamize, against the quantized offline
  model; streaming calibration against offline calibration; the observer rejections. The
  quantizer (`tests/pt2e_quantizer.py`) is the tests' own: torchao's reference quantizer is
  private (`torchao.testing`) and its GRU annotator assumes an explicit `h0`.

## Limitations

* Only the pre-dispatch graph. After `run_decompositions()` conv and transposed conv
  merge into `aten.convolution` (a `transposed` flag at argument 6) and BatchNorm becomes a
  tuple-returning `_native_batch_norm_legit_no_training`; neither is handled.
* The time axis must be exported dynamic. torch.export sometimes bakes a length in anyway:
  in `enhancement_encoder_decoder` the reshape after `nn.GRU` gets a literal `40`, and the
  second shape probe fails on it. Size-1 axes are always specialised, so give an example
  batch of at least 2 to keep the batch dynamic.
* Integer state needs the dequantize to feed the buffered op directly; it is not pushed through
  an unquantized `relu`, a layout op or a pad in between (README roadmap).
* Windowed statistics -- an observer or dynamic scale over a bounded window of frames -- are
  rejected; they would be a WINDOW op of their own (roadmap).
