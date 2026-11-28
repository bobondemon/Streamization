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
* in-place writes (`a.add_(1)` as a statement, `torch.relu_`, `F.relu(a, inplace=True)`, `inplace=True` modules, `out=a`):
  later readers of the written tensor see the write, as offline, and the caller's chunk is never written into
* layout: `transpose / permute / view / reshape / flatten / unsqueeze / squeeze / contiguous / getitem` (time-axis
  crops `x[..., c:]`, `x[..., :-c]` become delay / hold states)
* windows: `Conv1d / Conv2d`, `MaxPool / AvgPool` (1d / 2d), `F.pad`, `ConstantPad*` — time may be any spatial axis
* multi-input ops (`add`, `mul`, `cat`, `stack`, `where`, ...) with automatic branch alignment
* `nn.RNN / GRU / LSTM` (unidirectional; hidden state carried), also with the batch merged with other dims
  (`(B·F, T, C)`, one sequence per frequency)
* time folded into the batch dim, `(B, T, F, C) -> (B·T, F, C)` by `reshape` / `view` / `flatten`: the rows are
  batch-major frames, so everything until the inverse reshape must be frame-wise -- pointwise / layout ops and RNNs
  (bidirectional too) whose *batch* those rows are, as in the intra-frame path of a dual-path RNN. The time-major fold
  `(T, B, E) -> (T·B, E)` of `nn.MultiheadAttention`'s out-projection works the same way; the unfold must restore the
  order the fold used
* `ConvTranspose1d / 2d` (overlap-add, or the sub-pixel rewrite), `nn.Upsample / F.interpolate` (`nearest`, integer
  factor), and a reshape / flatten that interleaves time with inner dims (`(…, T, s) -> (…, T·s)`, rate × s)
* running statistics over time, which are causal and stream with one accumulator frame (`Kind.SCAN`): `torch.cumsum` along
  time and `streamization.linear_scan` (`s_j = decay·s_{j-1} + x_j`, an opaque op that is exact over any length and trains).
  Ready-made modules on top (the package `streamization.ops`, re-exported from `streamization`): `CumulativeMean` (running mean, a causal global average pool), `CumulativeLayerNorm`
  (Conv-TasNet's cLN, the causal `GroupNorm(1, C)`), `ExponentialMovingAverage`
* sliding-window statistics: `Tensor.unfold(time_dim, size, step)` is a plain window op, and any reduction of its window dim
  (mean, var, max, `median(dim).values`, ...) is frame-wise. `SlidingWindowStat("mean" | "sum" | "var" | "std" | "max" | "min",
  window, causal=...)` averages only the frames that exist, unlike `F.pad` + `avg_pool1d`
* attention over a bounded window: `streamization.WindowAttention(embed_dim, num_heads, past, future=0)` (batch-first, `time_dim=1`) and the functional
  `window_attention(q, k, v, past, future)` on `(..., T, D)`. Frame `i` attends to frames `i - past .. i + future`; it is built from `F.pad` and
  `Tensor.unfold` (plain window ops) with the softmax over the window dim, so the state is the last `past + future` keys / values and `future` frames of
  lookahead delay the output. `past` must be a finite int: plain causal attention is exact, but its cache grows with the sequence, so it is refused
* fused `F.scaled_dot_product_attention` (and its ATen form in an exported graph) when no frame attends to another: time on a
  batch dim of q, k, v (attention within a frame, e.g. across frequency bins) or on q's query axis with key / value free of time
  (each frame queries a fixed memory). Time on the key axis, `is_causal=True` over time and `dropout_p > 0` stay rejected
* fused self-attention over time whose `attn_mask` is a bounded band computed from the length alone (a sliding window
  built from `arange`, `self.band[:T, :T]` through `torch.export`, a per-head ALiBi bias): `streamize` checks the mask
  at several lengths and rewrites the op into `window_attention(q, k, v, past, future, bias=..., scale=...)`, exactly.
  A mask that is not such a band is refused at the SDPA node, with the reason. `nn.MultiheadAttention` with such a mask
  streams through `export_for_streaming` (fx cannot trace the module)
* absolute positions over time: `torch.arange(T)` with `T` a time length (sinusoidal encodings, rotary / RoPE angles,
  `Embedding(arange(T))`) and a table sliced to the length (`self.pe[:, :T]`, a learned or a `torch.export`-ed
  sinusoid table). `streamize` rewrites both into an int64 frame counter (a running count of the frames, `Kind.SCAN`,
  exact over any stream length) and `index_select` by it, so RoPE on q / k before bounded attention streams exactly.
  A sliced table bounds the stream as it bounds the offline model. (`fx.symbolic_trace` itself fails on a *buffer*
  sliced by the length; export the model with `export_for_streaming`, or keep the table a parameter.) `nn.Embedding` / `index_select` by a time-bearing
  index, and `torch.outer` with one time-bearing vector, are pointwise along time
* `GroupNorm` / `InstanceNorm` when time is the batch dim (frames folded into it); `max / min / median(dim)` with their
  `(values, indices)`; `zeros_like / ones_like / full_like`; `weight_norm` (folded into the weight on `export_for_streaming`)

Rejected with `UnsupportedOpError` / `AxisTrackingError` naming the node: anything that mixes frames across the
whole sequence (attention over time: `nn.MultiheadAttention` / `F.scaled_dot_product_attention` with time on the key axis and no banded mask, `is_causal=True`, softmax / normalisation / reduction over time, adaptive pooling, flatten merging time,
positions other than `arange(0, T)` / `table[:T]`, e.g. `arange(1, T + 1)` or pairwise offsets outside an attention mask), bidirectional RNNs over time, a window / RNN / crop along a folded time axis, `ceil_mode` pooling, `count_include_pad=False` with time padding,
linear interpolation, strided / prefix time slices, `padding_mode != 'zeros'`, an in-place write that is read through
another tensor (a view, a `detach`, the base of the written view) or that changes module state the model reads
(`x * self.p.clamp_(0)`: use `clamp`), a write into module state computed from module state alone (`self.n += 1`,
which tracing would run once instead of recording; the error names the buffer and the model keeps its values),
a `+=` that changes dtype out of place. Unknown ops are rejected too;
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

`streamize()` also takes `torch.export` graphs, including PT2E-quantized ones (PTQ or QAT), and checks the stream
against the **quantized** offline model. The stream can then be frozen into static graphs and lowered to an
integer backend such as ExecuTorch + XNNPACK.

```python
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
from streamization import export_for_streaming, streamize

gm = export_for_streaming(model.eval(), x, time_dim=-1)   # torch.export with a dynamic time axis
prepared = prepare_pt2e(gm, quantizer)                    # e.g. ExecuTorch's XNNPACKQuantizer
for utt in calibration_set:
    prepared(utt)
result = streamize(convert_pt2e(prepared), x)             # stream the int8 model, as above

steady = result.export_steady(hop=result.min_hop, static_warmup=True)   # static graphs for a backend
ep = steady.export()                                      # plus steady.warmup[k].export() for the warm-up calls
```

* PTQ and QAT both work, and a model can be calibrated on a stream.
* Buffered frames stay int8, transposed convs are rewritten so they quantize and fuse like convs, and RNNs keep a
  dynamic length through `torch.export`.
* On XNNPACK the stream equals the offline model lowered to XNNPACK, bit for bit.
* Checked on a real model: GTCRN on VoiceBank-DEMAND. Float scores PESQ 2.87 (the paper's number), QAT with mixed
  precision 2.76, and every quantized stream scores exactly as its offline model.

How it works, what was measured, and the limits: [docs/pt2e.md](docs/pt2e.md) (中文：[docs/pt2e_zh.md](docs/pt2e_zh.md)).
Needs the `pt2e` extra (and `executorch` to lower).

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

`model_zoo/` holds 156 models (conv, pool, residual, layout, RNN, transposed conv / upsample, speech-style
composites, positional encodings and RoPE, the pre-trained Demucs and GTCRN adapters, the image backbones of the receptive-field validation below, and
models that must be rejected). `tests/test_model_zoo.py` streams every one of them with several
hops (1, minimal, multiples, non-multiples, random chunkings) and checks `allclose` + exact lengths against the
offline model; see `examples/crnn.py` for an end-to-end walk-through.

```bash
.venv/bin/python -m pytest -p no:logging -p no:warnings                  # full suite (several minutes)
.venv/bin/python -m pytest -p no:logging -p no:warnings -m "not slow"    # fast subset (about a minute), what CI runs on every PR
.venv/bin/python -m pytest -p no:logging -p no:warnings -m slow          # only the slow tests
.venv/bin/python examples/crnn.py
.venv/bin/python examples/demucs_dns48.py   # needs the optional packages from Setup and network for the weights / clip
.venv/bin/python examples/gtcrn_dns3.py     # network for the GTCRN code / checkpoint and the clip
.venv/bin/python examples/gtcrn_pt2e.py     # PTQ / QAT on VoiceBank-DEMAND, offline vs streamed (about an hour)
.venv/bin/python examples/gtcrn_xnnpack.py  # the same int8 models on XNNPACK, stream vs offline bit for bit (~55 min)
.venv/bin/python examples/rf_backbones.py
```

Test markers (registered in `pyproject.toml`): `slow` covers `tests/test_lowering.py`, the pre-trained tests and the
tests of the heaviest zoo models (the list is in `tests/conftest.py`, measured with `--durations`); `network` marks
the tests that download pre-trained weights or upstream code (always also `slow`). A plain `pytest` still runs
everything. `tests/test_property_chunking.py` and `tests/test_property_fuzz.py` are Hypothesis property tests: the
first streams every zoo model under generated chunkings (empty chunks, one frame either side of the minimal hop, a
single chunk for the whole input), the second generates the model, its shapes and the chunking. On a failure
Hypothesis shrinks to the smallest case; `STREAMIZATION_EXAMPLES=1500 pytest tests/test_property_fuzz.py` runs the
same tests as a long search. Three more files check the stream and the analysis from other angles: `tests/test_differential.py` (offline vs eager stream vs steady graph on generated models), `tests/test_metamorphic.py` (a reused runner forgets the previous stream; prepending zeros shifts the output) and `tests/test_analysis_empirical.py` (the claimed receptive field and kept-state size against what autograd and the runner actually show). `tests/test_error_paths.py` splices one unsupported op (a reduction over time, a flip, a reflect pad, attention, ...) into a generated model and requires `streamize` to either reject it with an error that names a node or stream it exactly -- never to accept it and stream it wrongly. Mutation testing (`uv pip install mutmut`, then `.venv/bin/python -m mutmut run`; the config is in `pyproject.toml` and mutates `analysis.py` and `builder.py` against the fast subset) is run by hand: 2787 mutants, all but five killed once the gaps it found were closed, the five being equivalent. CI (`.github/workflows/ci.yml`) runs `-m "not slow"` with the `dev` and `pt2e` extras on every pull
request and push to `master`, and `-m "not network"` with `executorch` added when started by hand
(`workflow_dispatch`) and once a week.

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
* The result shares the model's parameters and buffers, so in-place updates after `streamize` (`load_state_dict`, an EMA step)
  reach the stream. What is computed once cannot follow -- a sub-pixel transposed-conv weight, a banded attention mask's
  bias, an integer state's padding, what tracing evaluates from buffers alone (`-self.slopes`, `float(self.alpha)`) --
  and starting a stream then raises `StaleResultError`: streamize again. Replacing a tensor object (`model.buf = t`,
  `load_state_dict(assign=True)`) needs a new `streamize` too and is not detected, nor is a change of a setting (`.train()`).
* `+=` on a tensor is a write, but `fx.symbolic_trace` records it as `a = a + b`: give `streamize` the `nn.Module` and an
  alias that would see the write is refused; in a graph you traced yourself the write is already gone. A write inside a
  leaf module that bypasses the version counter (`x.data`, numpy) is not seen either.
* Exported / quantized graphs have limits of their own: see [docs/pt2e.md](docs/pt2e.md#limitations).
* Interval receptive-field bounds are tight along integer-stride paths and a superset across fractional rates.

## Roadmap / TODO

* Linear / bilinear interpolation, `ceil_mode` pooling, `count_include_pad=False` with time padding, reflect / replicate / circular padding, STFT / iSTFT over time.
* Plain causal attention (an unbounded KV cache) and block-wise attention (currently rejected; bounded-window attention
  is supported through `WindowAttention` and a fused SDPA with a banded mask).
* ~~`nn.MultiheadAttention` with a banded mask through `torch.export`~~ (done: its out-projection's time-major fold
  `(T·B, E)` is tracked like the batch-major one).
* Conv / pool over frames folded into the batch dim (a per-frame CNN over frequency): frame-wise like the folded
  RNN, but rejected today because the window handlers look for time on a spatial axis.
* Multiple time-bearing inputs; `init_state` with a different batch size when the model carries a constant `h0`.
* Exact (non-interval) receptive-field sets across fractional-rate paths.
* ~~**PT2E quantization**~~ (done, with steady-state and static warm-up graphs for backends). What is still open
  around it is listed in [docs/pt2e.md](docs/pt2e.md#roadmap).
