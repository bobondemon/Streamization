# Streamization — Offline models in, real-time streaming models out. Exactly.

繁體中文版：[README_zh.md](README_zh.md)

Turn an **offline** sequence model given as a `torch.fx.GraphModule` into a **streaming** `torch.fx.GraphModule`
that processes the sequence chunk by chunk along a chosen time axis, and report the receptive field /
frame rate / padding / buffer memory of every node.

```python
import torch, torch.fx as fx
from streamization import streamize

gm = fx.symbolic_trace(model.eval())
result = streamize(gm, example_input, time_dim=-1)   # example_input: one sequence, e.g. (B, C, T)

print(result.analysis)          # per-node table + min hop, receptive field, lookahead, keeping / working buffer

runner = result.runner()        # carries the state for you
for chunk in chunks:            # any chunk length; result.hop (= minimal hop) gives constant per-call shapes
    y = runner.feed(chunk)      # may be shorter than expected during warm-up (lookahead)
y_tail = runner.flush()         # end of stream: injects every layer's right padding, emits the remaining frames
```

`torch.cat([y_1, ..., y_n, y_tail], time)` equals `gm(x)` (allclose) for **any** chunking of `x`.

## Setup (uv-managed virtual environment)

`uv.lock` pins every dependency, so the environment is reproducible; `.python-version` pins the interpreter
to 3.10 (uv downloads it if the machine does not have it).

```bash
uv sync --all-extras                                          # creates .venv from uv.lock: streamization + torch + numpy + pytest + soundfile + torchao + executorch + einops
uv pip install --python .venv/bin/python --no-deps denoiser   # optional: pre-trained Demucs dns48 (weights downloaded on first use)
```

`denoiser` stays outside the lock on purpose: its metadata requires `torchaudio`, `hydra-core<1.0`,
`sounddevice` and three more packages, which would pin `torchaudio` against `torch` for the sake of one
optional example. `--no-deps` installs only the module, which is all `examples/demucs_dns48.py` needs.

Note that a later plain `uv sync` makes the environment match the lock exactly and therefore **removes**
`denoiser`; use `uv sync --all-extras --inexact` to keep it.

To change a dependency, edit `pyproject.toml` and run `uv lock` (or `uv lock --upgrade-package torch` to move
a single pin), then `uv sync --all-extras`. Commit `uv.lock` together with the `pyproject.toml` change.

All commands below assume the project venv (`.venv/bin/python`); `tests/` and `examples/` that need the optional
packages skip themselves when those are missing.

## What you get

`streamize()` returns a `StreamizeResult`:

| field | meaning |
|---|---|
| `forward_gm` | `forward(x_chunk, *states) -> (y_chunk, *new_states)`; functional, no side effects |
| `flush_gm` | `flush(x_last, *states) -> (y_tail, *residual_states)`; `x_last` may be empty |
| `state_specs` | one `StateSpec` per carried tensor: owner node, role, shape (`'T'` = time, `'B'` = batch), dtype, init / steady / max frames and bytes |
| `init_state(batch_size)` | the initial states (left-padding values, zero RNN hidden states) |
| `hop`, `min_hop` | frames per call; at a multiple of `min_hop` every per-call shape is constant after warm-up |
| `analysis` | the `Report` (table, dict, keeping / working buffer) |

The report lists, for every node: effective kernel `k`, stride `s`, left / right padding, cumulative stride
`S` (net-input frames per output frame) and its inverse rate, receptive-field offsets `[a, b]` relative to the
anchor `j*S`, total receptive field, lookahead, in / out frames per call, state frames, keeping bytes and the
peak live bytes while the node executes.

* **keeping buffer** – memory carried between calls (conv FIFOs, delay lines for branch alignment,
  transposed-conv overlap tails, RNN hidden states). Reported at steady state and at its warm-up maximum.
  Downstream of an RNN the receptive field is reported as `inf` (the hidden state depends on the whole past),
  but the buffer analysis stays exact: what a state has to hold is set by the lookahead `b`, which stays
  finite through an RNN, not by how far back `a` reaches.
* **working buffer** – peak of simultaneously live tensor storage during one steady-state call, measured with
  an `fx.Interpreter` (views share storage and are not double counted).
* **minimal hop** – `lcm` of the numerators of all cumulative strides; e.g. conv(s=2) → convT(s=3) → conv(s=2)
  has rates 1, 1/2, 3/2, 3/4, so the minimal hop is 4 input frames (4 → 2 → 6 → 3 frames per call).
* **branch alignment** – for every multi-input node (`add`, `cat`, ...) the report lists each branch's
  receptive-field offsets `[a, b]`, its centre `(a + b) / 2`, and the number of frames the streaming graph
  delays that branch by (the delay-line state inserted to line the branches up). Branches whose centres
  differ are flagged `MISALIGNED` — the alignment criterion of the Distill article (see below).

```
branch alignment (multi-input nodes; offsets in net-input frames, delay in frames of that branch):
  add:   relu [0, 2] centre=1   delay=0 | relu_1 [-1, 1] centre=0 delay=1  -> MISALIGNED centres (spread 1; re-aligned by delay lines)
  add_1: add [-1, 2] centre=1/2 delay=0 | x [0, 0] centre=0 delay=2        -> MISALIGNED centres (spread 1/2; re-aligned by delay lines)
```
(`to_dict()["sync"]` carries the same information.)

## Semantics: exact FIFO

Every temporal node keeps an input FIFO whose initial content is that layer's **left padding** (zeros, or
`-inf` for max-pooling). On each call it appends the new frames, emits every output frame that is fully
determined, and keeps the remainder. Consequently

* the first calls emit fewer frames (possibly none) — the network's **lookahead** — and the last frames only
  appear after `flush()`, which feeds each layer its own **right padding** (zero-padding the network input
  would be wrong because of biases and nonlinearities in deeper layers);
* branches with different lookahead (residual connections, U-Net skips) are re-aligned with delay-line FIFOs;
* results do not depend on how the sequence is chunked, and are `allclose` to the offline model.

The analysis follows the receptive-field arithmetic of
[Araujo et al., *Computing Receptive Fields of Convolutional Neural Networks*, Distill 2019](https://distill.pub/2019/computing-receptive-fields/)
generalised to arbitrary DAGs with fractional frame rates (transposed convolutions, upsampling).

### Alignment issues in multi-path graphs

The Distill article points out two ways the branches of a multi-path network can be *misaligned*:

1. **different effective strides** – the branches produce features at different rates. Such branches can only be
   combined elementwise if something length-dependent (adaptive pooling, a data-dependent slice) forces their
   lengths to match; those ops are rejected, and the analysis additionally checks that every input of a
   multi-input node has the same cumulative stride (`AlignmentError`). So no graph with this issue reaches the
   builder.
2. **different receptive-field centres** – e.g. asymmetric padding on one branch only. The offline model is still
   a well-defined function; its branches merely have different lookahead. The streaming graph handles this with
   per-branch delay-line FIFOs at the merge node (sizes derived from the per-branch frame-count simulation), so
   the result stays exact. The report flags these nodes as `MISALIGNED` and shows the inserted delays, because
   centre inconsistency is usually something the model author wants to know about.

A steady state always exists for any graph that passes analysis: at multiples of the minimal hop every node's
emitted-frame count is an affine function of the call index with the same slope, so every state size is constant
after warm-up (otherwise periodic, with a period of `min_hop` input frames = `lcm(hop, min_hop) / hop` calls).

## Supported ops (v1)

* pointwise: activations, BatchNorm (eval), LayerNorm / Linear / softmax / reductions on non-time dims,
  elementwise arithmetic with broadcasting constants, dropout (eval)
* layout: `transpose / permute / view / reshape / flatten / unsqueeze / squeeze / contiguous / getitem` (time-axis
  crops `x[..., c:]`, `x[..., :-c]` become delay / hold states)
* windows: `Conv1d / Conv2d`, `MaxPool / AvgPool` (1d / 2d), `F.pad`, `ConstantPad*` — time may be any spatial axis
* multi-input ops (`add`, `mul`, `cat`, `stack`, `where`, ...) with automatic branch alignment
* `nn.RNN / GRU / LSTM` (unidirectional; hidden state carried), also with the batch merged with other dims
  (`(B·F, T, C)`, one sequence per frequency)
* time folded into the batch dim, `(B, T, F, C) -> (B·T, F, C)` by `reshape` / `view` / `flatten`: the rows are
  batch-major frames, so everything until the inverse reshape must be frame-wise -- pointwise / layout ops and RNNs
  (bidirectional too) whose *batch* those rows are, as in the intra-frame path of a dual-path RNN
* `ConvTranspose1d / 2d` (overlap-add, or the sub-pixel rewrite), `nn.Upsample / F.interpolate` (`nearest`, integer
  factor), and a reshape / flatten that interleaves time with inner dims (`(…, T, s) -> (…, T·s)`, rate × s)

Rejected with `UnsupportedOpError` / `AxisTrackingError` naming the node: anything that mixes frames across the
whole sequence (attention, softmax / normalisation / reduction over time, adaptive pooling, flatten merging time,
positional `arange`), bidirectional RNNs over time, a window / RNN / crop along a folded time axis, `ceil_mode` pooling, `count_include_pad=False` with time padding,
linear interpolation, strided / prefix time slices, `padding_mode != 'zeros'`. Unknown ops are rejected too;
`streamization.registry.register_pointwise(target)` declares an op pointwise along time.

## Teaching it an op of your own

An op is taught in two halves, and neither needs a library edit. A **handler** says what the
op does to the time axis; a **recipe** says how to recompute it on a buffered chunk.
`scoped()` undoes both, so a registration need not be global and permanent:

```python
from streamization import Kind
from streamization.registry import (handler_for, recipe_for, single_time_input,
                                    const_spec, window_spec, EmitCtx)

@handler_for(CausalAvgPool1d)                 # what it does to time
def causal_avg_spec(ctx):
    a, t = single_time_input(ctx)
    if a is None:
        return const_spec(ctx)
    k = ctx.module.k
    #                      t, k, s, d,    pl, pr, pad_value, ki, recipe_args
    return window_spec(ctx, t, k, 1, 1, k - 1, 0, 0.0, 0, {"type": "causal_avg", "k": k})

@recipe_for(Kind.WINDOW, "causal_avg")        # how to compute it on a chunk
def causal_avg_emit(ec: EmitCtx):
    # ec.x already has the k-1 frames of history prepended, so there is no F.pad here
    return ec.call_function(F.avg_pool1d, (ec.x, ec.recipe_args["k"], 1))
```

The length probes check your handler: get `pl` wrong and `classify_graph` reports the frame
count it expected rather than producing a silently wrong stream. `register_pointwise` is the
one-liner for the common case, and also works as a class decorator.

## torch.export and PT2E quantization

`streamize()` also takes a `torch.export` graph -- an `ExportedProgram`, `ep.module()`, or what PT2E
quantization makes of it -- and verifies the stream against the **quantized** offline model:

```python
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
from streamization import export_for_streaming, streamize

gm = export_for_streaming(model.eval(), x, time_dim=-1)   # torch.export with a dynamic time (and batch) axis
prepared = prepare_pt2e(gm, quantizer)
for utt in calibration_set:                               # or calibrate on a stream -- see below
    prepared(utt)
quantized = convert_pt2e(prepared)
result = streamize(quantized, x)                          # q/dq ops are pointwise; conv FIFOs, RNN states as usual
```

* Every op family of the table above has its ATen form (`aten.conv1d.default`, `aten.slice.Tensor`,
  `aten.lstm.input`, ...); all 74 non-error zoo models stream after export, and all 71 of those, quantized, match the
  quantized offline model to float32 rounding -- most of them exactly (`tests/test_export.py`, `tests/test_pt2e.py`).
* RNNs: torch.export bakes the sequence length into every `nn.GRU / LSTM` and lifts their weights as constant
  copies, so `export_for_streaming` exports them as `streamization::gru / lstm / ...` ops with the ATen schema --
  dynamic length, the same values and gradients (QAT trains through them). `SteadyGraph.export()` turns them back
  into ATen for a backend; for an offline graph call `rnn_ops_to_aten` (`streamization/rnn_ops.py`).
* The export scaffolding -- the runtime shape guard, `aten._assert_*`, the pytree codegen, dead nodes -- is
  stripped; the exported module itself is not modified.
* Static quantization is pointwise along time: after `convert_pt2e` every scale / zero point is a constant.
  Per-channel is fine unless the channel axis is time. Dynamic per-tensor quantization (`choose_qparams`) is
  rejected -- its scale comes from the whole sequence; per-token dynamic quantization streams when time is not the
  last dim.
* The *prepared* graph can be streamized too, so a model can be **calibrated on a stream**: a min/max observer is
  chunk-invariant and ends with the offline qparams. Moving-average and histogram observers, and a FakeQuantize
  whose observer is still enabled, depend on the chunking and are rejected. `streamize()` restores every buffer
  after its own shape probes, so it never calibrates the observers itself.
* **Integer state** (default, `int_state=True`): a FIFO / delay line whose input is a `dequantize` holds the int8
  frames and decodes after the concat -- a quarter of the keeping buffer, the same output bit for bit, and each
  conv reads straight from a `dequantize` again.
* QAT (`prepare_qat_pt2e`): after training, `move_exported_model_to_eval` and `apply(disable_observer)` make every
  FakeQuantize fixed, and the graph streams; so does its `convert_pt2e` graph, with or without
  `use_reference_representation=True`. The streaming graph keeps the q/dq nodes; to lower it, use the steady-state
  graph below.
* torch.export specialises size-1 axes: give an example batch of at least 2 to keep the batch axis dynamic.

`examples/pt2e_crnn.py` runs the whole chain on the CRNN of `examples/crnn.py` (needs the `pt2e` extra:
`uv pip install --python .venv/bin/python -e ".[pt2e]"`). The ATen / quantization handlers are in
`streamization/registry/handlers/aten.py` and `quant.py`; `docs/pt2e.md` has the details.

On a real model -- `examples/gtcrn_pt2e.py`: GTCRN with its VoiceBank-DEMAND checkpoint, quantized by ExecuTorch's
`XNNPACKQuantizer` (PTQ and QAT), streamized one STFT frame at a time, scored on the 824 test pairs:

| model | PESQ | STOI | SI-SNR (dB) |
|---|---|---|---|
| float (paper: 2.87 / 0.940 / 18.83) | 2.872 | 0.9404 | 18.81 |
| PTQ int8, offline = streamed | 1.479 | 0.8374 | 9.38 |
| QAT int8, offline = streamed | 1.646 | 0.8972 | 10.96 |
| PTQ mixed, offline / streamed | 2.439 / 2.440 | 0.9256 | 18.11 |
| QAT mixed, offline = streamed | 2.759 | 0.9324 | 18.48 |

"mixed" keeps the linear-spectrum input / output stages and the first encoder layers float: all-int8 cannot hold a
spectrum's dynamic range. Every stream scores as its offline model; per waveform the q/dq graph's float convs
round a quantize differently now and then (docs/pt2e.md, "A real model"). On XNNPACK, with the warm-up call lowered
too (`static_warmup=True`), the stream equals the offline model on XNNPACK bit for bit: 640 / 640 frames for both
int8 and mixed (`examples/gtcrn_xnnpack.py`).

### Steady-state graph and lowering to an integer backend

`forward_gm` computes every length at run time, because during warm-up the FIFOs are still filling. After warm-up,
at a hop that is a multiple of `min_hop`, every shape is fixed, and `export_steady` specialises the graph to it:

```python
steady = result.export_steady(hop=4)             # lengths folded to constants, no-op narrow / pad removed
ep = steady.export()                             # a static ExportedProgram: hand it to any PT2E backend
lowered = to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()])     # ExecuTorch + XNNPACK
runner = SteadyRunner(result, steady, program=on_device)   # warm-up and flush eager, then steady calls on device

steady = result.export_steady(hop=4, static_warmup=True)  # + one static graph per warm-up call (steady.warmup)
runner = SteadyRunner(result, steady, program=on_device, warmup_programs=warmup_on_device)   # every call on device
```

* The steady graph runs the same ops on the same values as `forward_gm`, so the stream is bit-identical; states that
  are empty in steady state leave its signature (`steady.state_names`).
* Removing the no-ops is what matters for a quantized graph: a `narrow` after each conv and a zero `pad` before it hid
  every `dequantize -> conv -> quantize` pattern a backend fuses; the steady graph has as many as the offline graph.
* Lowered with ExecuTorch + XNNPACK (`executorch` extra, `tests/test_lowering.py`), every conv runs in an integer
  delegate and the stream equals the offline model lowered to the same backend, bit for bit, from one receptive
  field after warm-up on (the warm-up calls run on the q/dq graph, whose rounding can differ from the backend's by a
  step, and the FIFOs carry those frames that long -- an RNN, indefinitely). With `static_warmup=True` the warm-up
  calls are static graphs too and run on the backend: then the stream equals the lowered offline model from its
  first frame (TCN, residual, CRNN with a GRU, sub-pixel encoder-decoder). `examples/pt2e_xnnpack.py` runs the chain
  on a TCN and on an encoder-decoder.
* Transposed convs: streamed as they are, a transposed conv is a bias-free conv plus a float overlap-add into its tail,
  which no quantized kernel computes. Its **sub-pixel** form is the same function without the overlap-add -- a conv with
  `s·Cout` channels, an interleave of the `s` phases along time, and constant crops (`streamization/rewrite.py`) -- so
  its state is an int8 input FIFO and a backend fuses it. Exact (float64 1e-15 over the full k / s / d / p /
  output_padding / groups grid, 1d and 2d), same `min_hop`, lookahead and output rate, the pretrained Demucs dns48
  included.
  * **Default:** `streamize` of a `convert_pt2e` graph streams every *quantized* transposed conv in sub-pixel form: the
    int8 weights are only rearranged, their scales repeated per phase, and the `relu` / `quantize` after it move in front
    of the interleave -- the same integer arithmetic, so the stream equals the quantized model you made, and on XNNPACK
    it equals that model lowered, bit for bit. Float transposed convs stay as they were.
    `streamize(..., subpixel_convtranspose=False)` turns it off, `True` rewrites float ones too.
  * Alternatively `export_for_streaming(..., subpixel_convtranspose=True)` rewrites **before** `prepare_pt2e`, so the
    quantizer sees plain convs and picks their granularity: per-tensor weights give the same model, per-channel ones one
    scale per (phase, channel) -- a slightly finer, different model.
  * In the example's encoder-decoder, 2 / 4 convs fuse as is and 4 / 4 either way. Cost: `s·(⌊d(k-1)/s⌋+1)` taps per
    input frame instead of `k` -- equal when `k` is a multiple of `s` (and `d` coprime to it); otherwise a
    `SubpixelCostWarning` says how much more and why.
* Limits: fixed hop and batch; the flush stays eager (the warm-up too, unless `static_warmup=True`).

## Streamizing your own backbone

`streamize()` works on any `nn.Module` / `GraphModule`; the model zoo is only the regression corpus. Real models
usually need a thin **adapter** first, because their `forward` wraps the streamable core in utterance-level glue:

* whole-signal statistics (`x / x.std()`), length-dependent padding (`F.pad(x, (0, valid_length(L) - L))`) and
  final trims (`x[..., :L]`) → move them outside the module / drop them for valid lengths;
* resampling written with `stack` / strided views → rewrite as an equivalent `ConvTranspose1d` / `Conv1d`;
* `skip[..., :x.shape[-1]]`-style dynamic slices → plain `x + skip` once lengths are valid.

Models that only accept lengths `L0 + k·P` (valid convs + skip connections) should pass `length_step=P` to
`streamize()`; otherwise the time-axis analysis probes 2L and then searches common periods automatically.
Register the adapted model in `model_zoo` (optionally with `hops=`, `length_step=`, and a `ZooUnavailable`
guard when weights must be downloaded) to get it into the regression tests.

### Real pre-trained model: Demucs dns48 (facebookresearch/denoiser)

[`model_zoo/pretrained_demucs.py`](model_zoo/pretrained_demucs.py) adapts the causal real-time speech-enhancement
model `dns48` (18.9 M parameters, weights downloaded by the `denoiser` package, see Setup):
the sinc `upsample2` / `downsample2` become fixed-kernel transposed / strided convolutions (equal to the originals
to ~1e-6), the normalisation is applied by the caller, and everything else is reused unchanged, so the adapter
equals the original `Demucs.forward` on valid lengths (`tests/test_pretrained_demucs_dns48.py`).
`.venv/bin/python examples/demucs_dns48.py` downloads a 5 s noisy VOiCES clip (torchaudio tutorial asset) and reports:

| | |
|---|---|
| minimal hop | 256 samples = 16 ms |
| algorithmic lookahead of the offline model | 763 samples = 47.7 ms (non-causal sinc resampling + valid convs) |
| stream vs offline (16 ms chunks + flush) | max abs diff 7e-8, SNR 109 dB |
| keeping / working buffer | 187 KiB / 701 KiB, 32 state tensors (skip-connection delay lines up to 427 frames) |
| authors' hand-written `DemucsStreamer` | 41 ms latency but only 7.7 dB SNR vs the offline model (running normalisation, shorter lookahead) |

### Real pre-trained model: GTCRN (ICASSP 2024)

[`model_zoo/pretrained_gtcrn.py`](model_zoo/pretrained_gtcrn.py) streams GTCRN ([Rong et al., "GTCRN: A Speech
Enhancement Model Requiring Ultralow Computational Resources", ICASSP 2024](https://github.com/Xiaobin-Rong/gtcrn),
48 k parameters, DNS3 checkpoint): an STFT-domain model, so a different family from Demucs -- 2-D convs over
(time, frequency) with causal dilated convs on time, ConvTranspose2d decoder, GRU attention over time, and two
dual-path RNNs whose intra-frame bidirectional GRU runs over frequency with **time folded into the batch dim**.
The code, the checkpoint and the authors' hand-written streaming model are fetched from a pinned commit on first use.
The adapter re-declares the architecture with the same parameter names and rewrites only what does not trace --
`nn.Unfold` over frequency becomes a one-hot depthwise conv, `torch.chunk` a slice, `einops.rearrange` a
stack / flatten -- and equals the official `GTCRN.forward` bit for bit (`tests/test_pretrained_gtcrn.py`). The
STFT / iSTFT stay outside, like Demucs' normalisation; the stream unit is one STFT frame.
`.venv/bin/python examples/gtcrn_dns3.py` runs it on the same VOiCES clip:

| | |
|---|---|
| minimal hop / lookahead | 1 STFT frame = 16 ms / 0 frames (algorithmic latency = the 32 ms STFT window) |
| stream vs offline (1-frame chunks) | float64: 1e-14; float32: max abs diff 2e-6 on the spectrum, 120 dB waveform SNR |
| keeping / working buffer | 70.5 KiB / 143 KiB, 48 state tensors |
| authors' hand-written `StreamGTCRN` | caches of **the same 70.5 KiB** (conv / TRA-GRU / inter-RNN); its output and ours agree to 5e-7 |

## Model zoo

`model_zoo/` holds 99 models (conv, pool, residual, layout, RNN, transposed conv / upsample, speech-style
composites, the pre-trained Demucs and GTCRN adapters, the image backbones of the receptive-field validation below, and
models that must be rejected). `tests/test_model_zoo.py` streams every one of them with several
hops (1, minimal, multiples, non-multiples, random chunkings) and checks `allclose` + exact lengths against the
offline model; see `examples/crnn.py` for an end-to-end walk-through.

```bash
.venv/bin/python -m pytest -p no:logging -p no:warnings
.venv/bin/python examples/crnn.py
.venv/bin/python examples/demucs_dns48.py   # needs the optional packages from Setup and network for the weights / clip
.venv/bin/python examples/gtcrn_dns3.py     # network for the GTCRN code / checkpoint and the clip
.venv/bin/python examples/gtcrn_pt2e.py     # PTQ / QAT on VoiceBank-DEMAND, offline vs streamed (about an hour)
.venv/bin/python examples/gtcrn_xnnpack.py  # the same int8 models on XNNPACK, stream vs offline bit for bit (~55 min)
.venv/bin/python examples/rf_backbones.py
```

## Validation against `google-research/receptive_field`

[google-research/receptive_field](https://github.com/google-research/receptive_field) is the reference
implementation of the same Distill article (formerly `tf.contrib.receptive_field`). Its README publishes the
receptive field, effective stride and effective padding of a set of TF-slim backbones, which gives an external
check on the arithmetic in `analysis.py`. The two vocabularies describe the same interval — output `j` reads
input `[j*S - padding, j*S - padding + rf - 1]`:

| reference | streamization |
|---|---|
| receptive field | `rf = b - a + 1` (`Report.receptive_field`) |
| effective stride | `S` (`Report.effective_stride`) |
| effective padding | `-a` (`Report.effective_padding`) |

[`model_zoo/rf_backbones.py`](model_zoo/rf_backbones.py) ports those backbones to PyTorch. They are image
CNNs, so the time axis is the `H` axis of an `NCHW` tensor (`time_dim=2`); the networks are symmetric in `H`
and `W`, so the single-axis result is the published number. Two "SAME" conventions have to be reproduced
faithfully — they do not change the receptive field but they do change the effective padding: TF
`padding='SAME'` pads `max(k - s, 0)` (so a 3x3 stride-2 layer has `pad_left = 0`), while slim's
`resnet_utils.conv2d_same` pads `k - 1` *independently of the stride* (`pad_left = 1` for the same layer).
`slim.max_pool2d` defaults to `VALID`.

`.venv/bin/python examples/rf_backbones.py` streamizes each one and prints:

| model | receptive field | effective stride | effective padding | stream vs offline |
|---|---|---|---|---|
| alexnet_v2 | 195 | 32 | 64 | 6.7e-08 |
| vgg_16 | 212 | 32 | 90 | 2.2e-08 |
| mobilenet_v1 | 315 | 32 | 126 | 7.6e-19 |
| mobilenet_v1_075 | 315 | 32 | 126 | 2.2e-19 |
| resnet_v1_50 | 483 | 32 | 239 | 1.7e-08 |
| resnet_v1_101 | 1027 | 32 | 511 | 3.0e-08 |
| resnet_v1_152 | 1507 | 32 | 751 | 1.7e-08 |
| resnet_v1_200 | 1763 | 32 | 879 | 2.2e-08 |

All eight match the reference table exactly. `tests/test_receptive_field_reference.py` asserts the numbers
(and that autograd's actual per-row dependencies of `resnet_v1_50` are exactly `[j*S + a, j*S + b]`); because
the models are registered in the zoo, `tests/test_model_zoo.py` additionally checks that they stream exactly.
The four Inception variants of the reference table (`inception_v2/v3/v4`, `inception_resnet_v2`) are not
ported yet.

## Notes / limitations

* "Exact" means `torch.allclose(rtol=1e-5, atol=1e-6)` in fp32 (different chunk lengths may pick different kernels).
* Shapes vary during warm-up; after warm-up and at a multiple of `min_hop` they are constant.
* One time-bearing tensor input; the batch size of `init_state` defaults to the example's.
* Exported graphs: only the pre-dispatch form (`ep.module()`, what PT2E uses), not `run_decompositions()`;
  the time axis must be exported dynamic.
* Interval receptive-field bounds are tight along integer-stride paths and a superset across fractional rates.

## Roadmap / TODO

* ~~**Static-shape steady-state graph**~~ (done: `export_steady`, see above), ~~with static warm-up graphs~~ (done:
  `static_warmup=True`, the stream matches the lowered offline model from the first frame). Still open: a static
  flush graph.
* Linear / bilinear interpolation, `ceil_mode` pooling, reflect / replicate / circular padding.
* Block-wise / causal attention with a KV cache (currently rejected).
* Conv / pool over frames folded into the batch dim (a per-frame CNN over frequency): frame-wise like the folded
  RNN, but rejected today because the window handlers look for time on a spatial axis.
* Multiple time-bearing inputs; `init_state` with a different batch size when the model carries a constant `h0`.
* Exact (non-interval) receptive-field sets across fractional-rate paths.
* ~~**PT2E quantization**~~ (done, see above). Still open around it:
  * ~~**integer state**~~ (done: a FIFO / delay line fed by a `dequantize` holds the int8 frames, a quarter of the
    bytes, bit-identical output). Still open: pushing the `dequantize` down through ops that commute with it
    exactly (`relu`, layout ops, constant `pad`, max pooling) so a quantizer that leaves those float gets it too.
  * **windowed statistics**: an observer or a dynamic-quantization scale computed over a bounded window of `W`
    frames is a window op in its own right -- sliding: `WINDOW(k=W, s=1)`, block-wise: `WINDOW(k=W, s=W)` -- so its
    receptive field, lookahead and state follow from the existing formulas. A running statistic (moving-average
    observer) is causal recurrent state, like an RNN (`a = -inf`). Both are rejected today.
  * **eager torchao quantization**: `quantize_()`-converted modules carrying `AffineQuantizedTensor` weights
    (not a PT2E graph) -- the streaming wrappers (`StreamConv`, ...) would have to reuse the quantized weight.
  * graphs after `run_decompositions()` (core ATen: `aten.convolution`, `_native_batch_norm_legit_no_training`).
