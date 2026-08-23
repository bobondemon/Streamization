# streamization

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
* **working buffer** – peak of simultaneously live tensor storage during one steady-state call, measured with
  an `fx.Interpreter` (views share storage and are not double counted).
* **minimal hop** – `lcm` of the numerators of all cumulative strides; e.g. conv(s=2) → convT(s=3) → conv(s=2)
  has rates 1, 1/2, 3/2, 3/4, so the minimal hop is 4 input frames (4 → 2 → 6 → 3 frames per call).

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

## Supported ops (v1)

* pointwise: activations, BatchNorm (eval), LayerNorm / Linear / softmax / reductions on non-time dims,
  elementwise arithmetic with broadcasting constants, dropout (eval)
* layout: `transpose / permute / view / reshape / flatten / unsqueeze / squeeze / contiguous / getitem` (time-axis
  crops `x[..., c:]`, `x[..., :-c]` become delay / hold states)
* windows: `Conv1d / Conv2d`, `MaxPool / AvgPool` (1d / 2d), `F.pad`, `ConstantPad*` — time may be any spatial axis
* multi-input ops (`add`, `mul`, `cat`, `stack`, `where`, ...) with automatic branch alignment
* `nn.RNN / GRU / LSTM` (unidirectional; hidden state carried)
* `ConvTranspose1d / 2d` (overlap-add), `nn.Upsample / F.interpolate` (`nearest`, integer factor)

Rejected with `UnsupportedOpError` / `AxisTrackingError` naming the node: anything that mixes frames across the
whole sequence (attention, softmax / normalisation / reduction over time, adaptive pooling, flatten merging time,
positional `arange`), bidirectional RNNs, `ceil_mode` pooling, `count_include_pad=False` with time padding,
linear interpolation, strided / prefix time slices, `padding_mode != 'zeros'`. Unknown ops are rejected too;
`streamization.registry.register_pointwise(target)` declares an op pointwise along time.

## Model zoo

`model_zoo/` holds 60+ models (conv, pool, residual, layout, RNN, transposed conv / upsample, speech-style
composites, and models that must be rejected). `tests/test_model_zoo.py` streams every one of them with several
hops (1, minimal, multiples, non-multiples, random chunkings) and checks `allclose` + exact lengths against the
offline model; see `examples/crnn.py` for an end-to-end walk-through.

```bash
python -m pytest
python examples/crnn.py
```

## Notes / limitations

* "Exact" means `torch.allclose(rtol=1e-5, atol=1e-6)` in fp32 (different chunk lengths may pick different kernels).
* Shapes vary during warm-up; after warm-up and at a multiple of `min_hop` they are constant (`torch.compile`
  with static shapes is possible then).
* One time-bearing tensor input; the batch size of `init_state` defaults to the example's.
* Interval receptive-field bounds are tight along integer-stride paths and a superset across fractional rates.
