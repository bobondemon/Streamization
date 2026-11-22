# Chapter 1 — Overview: offline vs streaming

[← Table of contents](table_of_content.md) · 中文版：[ch01_overview_zh.md](ch01_overview_zh.md) · Next: [Chapter 2 — A `torch.fx` primer](ch02_torch_fx_primer.md)

## Goal

* Understand what "streamization" means and why a naive "run the model on each chunk" is wrong.
* Know the public API (`streamize`, `StreamizeResult`, `StreamRunner`) and the six-stage pipeline behind it.
* Be able to run the examples and the test-suite, and read the analysis report at a glance.

Prerequisites: PyTorch basics (`nn.Conv1d`, padding, stride). No `torch.fx` knowledge needed yet.

## 1. Concept

### 1.1 Offline vs streaming

An **offline** sequence model sees the whole sequence at once: `y = model(x)` with `x` of shape, say, `(B, C, T)`. A **streaming** model receives the sequence in pieces (chunks) and must produce, after each chunk, the part of `y` that is already determined, while carrying some **state** between calls.

This repo turns the former into the latter *automatically* and *exactly*: for any way of cutting `x` into chunks,

```
torch.cat([y_1, ..., y_n, y_tail], time)  ==  model(x)      (allclose, rtol=1e-5, atol=1e-6)
```

The only things you provide are the model (as an `nn.Module` or a traced `fx.GraphModule`), one example input, and which axis is time.

### 1.2 Why the naive approach fails

Take a two-layer convolution with kernel 3 and `padding=1`. If you simply call the offline model on each 3-frame chunk and concatenate, every chunk boundary is zero-padded, which the offline model never did:

```python
naive = torch.cat([m(x[..., i:i+3]) for i in range(0, 12, 3)], -1)
(naive - m(x)).abs().max()          # 0.2009...  → wrong
```

Two things go wrong at every boundary: the layer cannot see the previous chunk's last frames (**context**), and it cannot see the next chunk's first frames (**lookahead**). The fix is exactly what the library builds for you: every windowed layer keeps a small FIFO of past input frames, and only emits the output frames that are fully determined. Frames that need future input are held back until the next call, or until `flush()` at the end of the stream.

### 1.3 The API in ten lines

```python
import torch, torch.fx as fx
from streamization import streamize

gm = fx.symbolic_trace(model.eval())
result = streamize(gm, example_input, time_dim=-1)   # analysis + graph building

print(result.analysis)          # per-node table + summary (hop, receptive field, lookahead, buffers)

runner = result.runner()        # carries the state for you
for chunk in chunks:            # any chunk length; result.hop gives constant per-call shapes
    y = runner.feed(chunk)      # may be shorter than expected during warm-up
y_tail = runner.flush()         # end of stream: emits the remaining frames
```

`streamize()` returns a `StreamizeResult` with these fields (README "What you get"):

| field | meaning |
|---|---|
| `forward_gm` | `forward(x_chunk, *states) -> (y_chunk, *new_states)` — functional, no side effects |
| `flush_gm` | `flush(x_last, *states) -> (y_tail, *residual_states)` — `x_last` may be empty |
| `state_specs` | one `StateSpec` per carried tensor: owner node, role, symbolic shape, dtype, init / steady / max frames |
| `init_state(batch_size)` | the initial states (left-padding values, zero RNN hidden states) |
| `hop`, `min_hop` | frames per call; at a multiple of `min_hop` every per-call shape is constant after warm-up |
| `analysis` | the `Report` (table, `to_dict()`, keeping / working buffer) |

### 1.4 The six-stage pipeline

Tracing and stages (1)–(4) happen inside `streamize()` (`streamization/__init__.py:61-96`), which then returns a `StreamizeResult`; stage (5) is created afterwards from that result with `result.runner()`. Next to each arrow is what the stage does; between the arrows is what it produces:

```
nn.Module
  │  torch.fx.symbolic_trace
  ▼
fx.GraphModule
  │  (1) axis.classify_graph
  │      per node: which dim is time?
  │      what kind of op is it?
  ▼
NodeInfo / TemporalSpec (one per node)
  │  (2) analysis.analyze
  │      S, a, b (receptive field), minimal hop,
  │      frame-count simulation N(T), state sizes
  ▼
Analysis + StateSpecs
  │  (3) builder.build_graphs
  │      rewrite every temporal node into
  │      cat(state, x) → compute → narrow,
  │      once for forward, once for flush
  ▼
forward_gm + flush_gm
  │  (4) report.Report
  │      the table + a measured working buffer
  ▼
StreamizeResult (returned by streamize())
  ┊  (5) runner.StreamRunner (result.runner())
  ┊      feed / flush / run,
  ┊      concat_outputs, verify_equivalence
```

| stage | file | chapter |
|---|---|---|
| tracing | `torch.fx` | [ch02](ch02_torch_fx_primer.md) |
| (1) time-axis tracking + op classification | `streamization/axis.py`, `streamization/registry.py` | [ch08](ch08_axis_tracking.md), [ch09](ch09_registry_op_handlers.md) |
| (2) temporal analysis | `streamization/analysis.py` | [ch10](ch10_analysis_rf_pass.md), [ch11](ch11_analysis_counts_and_states.md) |
| (3) graph building | `streamization/builder.py` | [ch12](ch12_builder_window_and_sync.md), [ch13](ch13_builder_rnn_convt_upsample_crop.md) |
| (4) report, (5) runner | `streamization/report.py`, `streamization/runner.py` | [ch14](ch14_runner_and_report.md) |

The *concepts* the analysis stage relies on (receptive field, alignment, fractional rates, FIFO semantics) are chapters 3–6; read those before diving into the code.

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| entry point | `streamization/__init__.py:20` `streamize(model, example_input, time_dim=-1, hop=None, batch_dim=0, length_step=None)` | traces if given an `nn.Module` |
| stage calls | `__init__.py:79-81` | `classify_graph` → `analyze` → `build_graphs` |
| result assembly | `__init__.py:86-95` | `StreamizeResult(...)`, then `Report.from_analysis` |
| result type | `streamization/temporal.py:164-207` `StreamizeResult` | `init_state()`, `runner()` |
| runner | `streamization/runner.py:22-61` `StreamRunner` | `feed`, `flush`, `run`, `reset` |
| equivalence check | `streamization/runner.py:148-177` `verify_equivalence` | used by every test |

The heart of `streamize()`:

```python
# streamization/__init__.py:63-81
baked: list = []                  # (node, tensor) whose values, rather than the tensor, end up in the result
given = model if isinstance(model, fx.GraphModule) else symbolic_trace(model, baked)
stripped = normalize_exported(given, prune=False)
# the probes run the model, which may write into its input
example_input = tree_map(lambda v: v.detach().clone() if isinstance(v, torch.Tensor) else v, example_input)
gm = out_of_place(stripped, example_input, time_dim, batch_dim, length_step)
if stripped is not given:         # export's dead nodes; only now, as an unused in-place write looks dead before
    gm.graph.eliminate_dead_code()
    gm.recompile()
with _buffers_preserved(gm):      # the mask sub-graphs and the position probes run at probe lengths
    gm = banded_sdpa_as_window(gm, example_input, time_dim, baked)
    gm = positions_as_frame_index(gm, example_input, time_dim, batch_dim, length_step)
if subpixel_convtranspose is not False:
    from .rewrite import subpixel_convtranspose as subpixel
    gm = subpixel(gm, only_quantized=subpixel_convtranspose is None, baked=baked)
with _buffers_preserved(gm):      # the shape probes run the graph: keep observers / running stats as they were
    infos = classify_graph(gm, example_input, time_dim, batch_dim, length_step)          # stage 1
an = analyze(gm, infos, hop=hop, time_dim=time_dim, int_state=int_state)     # neither runs the model  # stage 2
fwd, fls = build_graphs(gm, an)                                                      # stage 3
```

and the runner is deliberately trivial, because the generated graphs are *functional*:

```python
# streamization/runner.py:34-45
def feed(self, chunk):
    out = self.result.forward_gm(chunk, *self.states)
    self.states = list(out[1:])
    return out[0]

def flush(self, last=None):
    if last is None:
        last = _empty_chunk(...)            # a 0-frame chunk of the right shape
    out = self.result.flush_gm(last, *self.states)
    self.reset()
    return out[0]
```

## 3. Worked example: `examples/crnn.py`

Run it once:

```bash
.venv/bin/python examples/crnn.py
```

The model (`examples/crnn.py:17-31`) is Conv1d(k=5, s=2, p=2) → ReLU → Conv1d(k=3, p=1) → ReLU → residual add → MaxPool1d(2) → GRU → Linear. The output (`examples/output/crnn/report.txt`) starts with the per-node table:

```
node      kind      k s pl pr S rate a    b rf  lookahead in/call out/call state_frames keeping_bytes live_bytes
x         pointwise - - -  -  1 1    0    0 1   0         4       4        0            0             -
c1        window    5 2 2  2  2 1/2  -2   2 5   2         4       2        4            16            416
relu      pointwise - - -  -  2 1/2  -2   2 5   2         2       2        0            0             448
c2        window    3 1 1  1  2 1/2  -4   4 9   4         2       2        2            64            576
relu_1    pointwise - - -  -  2 1/2  -4   4 9   4         2       2        0            0             512
add       sync      - - -  -  2 1/2  -4   4 9   4         2       2        1            32            544
pool      window    2 2 0  0  4 1/4  -4   6 11  6         2       1        fixed        0             480
transpose layout    - - -  -  4 1/4  -4   6 11  6         1       1        0            0             352
gru       rnn       - - -  -  4 1/4  -inf 6 inf 6         1       1        fixed        64            512
getitem   layout    - - -  -  4 1/4  -inf 6 inf 6         1       1        0            0             -
fc        pointwise - - -  -  4 1/4  -inf 6 inf 6         1       1        0            0             400

min hop = 4 frames, hop = 4; S_out = 4; receptive field = inf input frames; lookahead = 6 input frames
keeping buffer = 176 bytes (steady), 208 bytes (max during warm-up)
working buffer = 576 bytes (peak at node 'c2__stream')
```

How to read one row, `c1`:

* `kind=window`, `k=5, s=2, pl=2, pr=2` — a sliding-window op with kernel 5, stride 2, symmetric padding 2.
* `S=2, rate=1/2` — one output frame per **2** net-input frames (cumulative stride). Chapter 3.
* `a=-2, b=2` — output frame `j` depends on input frames `[2j-2, 2j+2]`; `rf = b-a+1 = 5`. Chapter 3.
* `lookahead=2` — to emit output `j` we need input up to `2j+2`, i.e. 2 frames "into the future". Chapter 6.
* `in/call=4, out/call=2` — at the minimal hop (4 input frames per call) this node consumes 4 and emits 2.
* `state_frames=4, keeping_bytes=16` — its FIFO holds 4 frames of the `(1, 1, T)` input at steady state.

The summary lines say: feed the network in multiples of **4** frames (the MaxPool halves the conv's halving); the output is at rate 1/4; the GRU makes the receptive field **infinite** into the past; the whole network needs **6** future input frames before it can emit an output frame. Then the script streams the input and reports

```
hop = 4 frames; per-call output frames: [0, 1, 1, 1, 1, 1, 1, 1] ... ; max |stream - offline| = 5.96e-08
```

The very first call emits **0** frames (lookahead 6 > 4 frames fed), every later call emits 1 frame (4 input frames / `S_out = 4`), and the streamed result equals the offline one to float precision.

### A smaller model to play with

```python
import torch, torch.nn as nn, warnings; warnings.simplefilter("ignore")
from streamization import streamize
torch.manual_seed(0)
m = nn.Sequential(nn.Conv1d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv1d(4, 1, 3, padding=1)).eval()
x = torch.randn(1, 1, 12)
r = streamize(m, x)
run = r.runner()
outs = [run.feed(x[..., i:i+3]) for i in range(0, 12, 3)]
tail = run.flush()
print([o.shape[-1] for o in outs], tail.shape[-1])                       # [1, 3, 3, 3] 2
print(torch.allclose(torch.cat(outs + [tail], -1), m(x), rtol=1e-5, atol=1e-6))   # True
```

Two convs with `padding=1` have lookahead 1 each, total 2: the first 3-frame call can only emit 1 frame, the last 2 frames wait for `flush()`, which injects each layer's right zero padding in turn.

## 4. Exercises

**E1.** In the CRNN report, why is `in/call` of `relu` equal to 2 while `in/call` of `x` is 4?

<details><summary>Answer</summary>

`in/call = hop / S_of_input`. `relu`'s input is `c1`, whose cumulative stride is `S = 2`, so per 4-frame call it receives `4 / 2 = 2` frames. `x` is the placeholder with `S = 1`, so it receives all 4. (`analysis.py:404-409`.)
</details>

**E2.** Using the small two-conv model above, feed the chunks `[0:1], [1:1], [1:6], [6:12]` (an empty chunk in the middle!) and then `flush()`. Predict the number of frames emitted per call, then check.

<details><summary>Answer</summary>

Lookahead is 2 frames, so after 1 frame: 0 emitted; after the empty chunk: still 0; after 6 frames in total: `6 - 2 = 4`; after 12: `12 - 2 - 4 = 6`; `flush()` emits the last 2. The run prints `[0, 0, 4, 6]` and `allclose == True`. Empty chunks are legal (the test-suite feeds them on purpose, `tests/conftest.py:42-49`).
</details>

**E3.** Change `MaxPool1d(2)` in `examples/crnn.py` to `MaxPool1d(3)` (in a scratch copy) and re-run. What happens to `min hop` and why?

<details><summary>Answer</summary>

`min hop` becomes 6: the cumulative strides are now 1, 2, 2, 2, 2, **6** (`2 × 3`), and the minimal hop is the `lcm` of the numerators of all cumulative strides (`analysis.py:367-372`), i.e. `lcm(1, 2, 6) = 6`. Chapter 5 explains this rule, including the fractional case.
</details>

**E4.** Run the whole test-suite and the receptive-field example:

```bash
.venv/bin/python -m pytest -p no:logging -p no:warnings
.venv/bin/python examples/rf_backbones.py
```

Which test file drives every model of the zoo, and how many hops does it try per model?

<details><summary>Answer</summary>

`tests/test_model_zoo.py` (27 lines) calls `assert_streams_equal` from `tests/conftest.py:12`, which tries hops `{1, H, 2H, H+1, L//3, L}` plus two random chunkings (including zero-length chunks) per model. Chapter 15.
</details>

## Next

[Chapter 2 — A `torch.fx` primer](ch02_torch_fx_primer.md): the little bit of `torch.fx` you need to read the rest of the code.
