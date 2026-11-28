# Chapter 7 — Pipeline and data structures

[← Table of contents](table_of_content.md) · 中文版：[ch07_pipeline_and_data_structures_zh.md](ch07_pipeline_and_data_structures_zh.md) · Next: [Chapter 8 — Axis tracking](ch08_axis_tracking.md)

## Goal

* Read `streamize()` line by line and know which stage produces which object.
* Know every dataclass of `streamization/temporal.py` — `Kind`, `TemporalSpec`, `StateSpec`, `NodeInfo`, `StreamizeResult` — and which module later uses each field.
* Know the three exceptions of `errors.py` and which stage raises each.

Prerequisites: [Chapter 1](ch01_overview.md) (the stages of the pipeline), [Chapter 2](ch02_torch_fx_primer.md) (`Node`, `GraphModule`), and the vocabulary of chapters 3–6 (`S`, `a`, `b`, lookahead, FIFO, `N(T)`, states).

This chapter is the map of Part II: chapters 8–14 walk into each stage in turn, and this chapter first shows what the data passed between them looks like. On a first read, understanding §1 and §2.1 is enough; the field tables of §2.2–2.6 can serve as a reference to come back to when a later chapter uses a field.

## 1. Concept

### 1.1 One dictionary flows through the pipeline

The whole library revolves around one dictionary `infos: {node name: NodeInfo}`: created by stage 1, then every later stage adds more fields to the same `NodeInfo`s in place:

```
classify_graph   fills   NodeInfo.spec (a TemporalSpec), time_dim, shape, dtype, batch_dim             (chapters 8, 9)
analyze          fills   NodeInfo.S, a, b                                                             (pass 1, chapter 10)
                         NodeInfo.counts, states, needs_sync, sync_surplus, in/out_frames_per_call    (pass 2, chapter 11)
build_graphs     reads   spec.kind / spec.recipe_args / info.states to build the streaming graphs         (chapters 12, 13)
Report           fills   NodeInfo.live_bytes_here (working-buffer measurement)                        (chapter 14)
```

So a `NodeInfo` is "everything we know about one node of the original graph", and its `TemporalSpec` is "how this node behaves along time" (which `Kind` it is, its window parameters). The state tensors carried by the streaming graph are described by a separate list of `StateSpec`s. Everything is finally packed into the `StreamizeResult` that `streamize` returns.

### 1.2 The eleven Kinds

Every node gets exactly one `Kind` (`temporal.py:16-26`). The kind selects the receptive-field rule (chapters 3–5, 10), the frame-count rule (chapters 6, 11) and the builder recipe (chapters 12–13):

| `Kind` | meaning | example ops |
|---|---|---|
| `POINTWISE` | output frame `j` depends only on input frame `j` | `relu`, `Linear` over channels, `x + bias` |
| `LAYOUT` | also frame by frame, but the time axis may move to another dim | `transpose`, `view`, `unsqueeze`, `y[0]` of an RNN output |
| `WINDOW` | sliding window `(k, s, pl, pr)` | `Conv1d`, `MaxPool1d`, `F.pad` |
| `SYNC` | ≥ 2 time-bearing inputs that may be at different lags (chapter 4) | residual `add`, channel `cat` |
| `RNN` | recurrent; carries hidden state | `nn.GRU`, `nn.LSTM` |
| `SCAN` | running accumulator along time: frame `j` is the state plus every input up to `j` | `torch.cumsum(x, dim=time)`, `streamization.linear_scan` |
| `CONVT` | transposed conv: overlap-add (chapter 5) | `ConvTranspose1d` |
| `UPSAMPLE` | nearest upsample by an integer factor | `nn.Upsample(scale_factor=2)` |
| `CROP_HEAD` | drop the first `c` frames | `x[..., 2:]` |
| `CROP_TAIL` | drop the last `c` frames | `x[..., :-2]` |
| `CONST` | no time axis at all | `get_attr` weights, `x.size(0)` |

### 1.3 Two "shape symbols"

State shapes are stored *symbolically*: `('B', 8, 'T')` means "batch, 8 channels, some number of frames". `'T'` is replaced by a frame count when needed (`init_frames`, `steady_frames`, ...) and `'B'` by the batch size you pass to `init_state()`. So one analysis serves any batch size.

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| entry point | `streamization/__init__.py:20-96` `streamize` | runs every stage |
| kinds | `streamization/temporal.py:16-26` `Kind` | 11 values |
| per-node time behaviour | `temporal.py:30-54` `TemporalSpec` | filled by the handlers in `registry.py` (chapter 9) |
| `k_fwd` | `temporal.py:51-54` | `max(k_eff, s)`; used by `analysis.py:226` and `builder.py:41` |
| carried tensors | `temporal.py:57-107` `StateSpec` | built by `analysis.py:182-187` `_mk_state` |
| per-node record | `temporal.py:119-161` `NodeInfo` | created at `axis.py:358-360` |
| result | `temporal.py:164-207` `StreamizeResult` | `init_state`, `runner` |
| extra attributes of the result | `__init__.py:88-91` | `input_shape`, `input_dtype`, `batch_dim`, `output_time_dims` |
| exceptions | `streamization/errors.py:5-42` | base + 4 subclasses, all carry `(node, reason)` |

### 2.1 `streamize()` line by line

The body is one line per stage, plus a few lines of preparation for graphs that come from `torch.export` and quantization:

```python
# streamization/__init__.py:61-81
if isinstance(model, torch.export.ExportedProgram):
    model = exported_module(model)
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
    infos = classify_graph(gm, example_input, time_dim, batch_dim, length_step)
an = analyze(gm, infos, hop=hop, time_dim=time_dim, int_state=int_state)     # neither runs the model
fwd, fls = build_graphs(gm, an)
```

* Lines 61-65, stage 0: an `ExportedProgram` is unwrapped to its module and an `nn.Module` is traced (chapter 2); a `GraphModule` is used as is. The tracer is `fx.symbolic_trace`'s with three additions (`streamization/tracing.py`): it marks `+=` and the other augmented assignments, which fx records as ordinary out-of-place ops; it notes in `baked` the buffers whose values fx froze into constants (`-self.slopes`, `float(self.alpha)`); and it refuses a write into module state computed from module state alone (`self.n += 1`), which fx would run once on the model's own buffer instead of recording, and puts the buffer's values back. `normalize_exported` then strips what `torch.export` adds around the ops — its runtime shape guard, assert nodes, the pytree output codegen — and returns any other graph unchanged (`docs/pt2e.md`). Dead nodes stay for now.
* Lines 66-68: `out_of_place` turns in-place writes into data flow (`streamization/inplace.py`). An fx graph says which value an op reads, not which memory, so after `a.add_(1)` as a statement the readers of `a` still point at the old node. The graph is run on copies; writes are seen through version counters and aliases through shared storage. Later readers of the very tensor that was written are re-pointed to the write, and the write is kept off other people's memory: an activation becomes its out-of-place twin (`relu_` → `relu`), any other write gets a `clone` of its operand. A write that the output depends on through another tensor (a view, a detach), or that lands in module state somebody reads, is refused naming the write. Because aliases can depend on the sizes (two crops of a short example share no frame), a result that rests on one is confirmed on a longer sequence and a larger batch, which is why `time_dim`, `batch_dim` and `length_step` are passed. A graph without such writes comes out unchanged, after one extra run of the model.
* Lines 69-71: only now are export's dead nodes dropped: an unused write would have looked dead before the line above.
* Lines 72-73: a fused `scaled_dot_product_attention` over time whose `attn_mask` is computed from the sequence length alone and is one bounded Toeplitz band (a sliding window, a relative-position bias) is rewritten into `window_attention` (`streamization/sdpa_rewrite.py`, chapter 18). The mask sub-graph is evaluated at probe lengths, inside `_buffers_preserved` for the same reason as the stages below. The band is a value read off the mask, so what the mask was computed from goes into `baked`. Any other graph comes out unchanged.
* Line 74: absolute positions over time, `arange(T)` and a table sliced to the length (`pe[:T]`), are rewritten into an int64 frame counter, `cumsum(ones) - 1`, which streams as `Kind.SCAN`, and an `index_select` by it (`streamization/positions.py`, chapter 18). Which dim is time is read off the shape probes of chapter 8, run on the graph before the rewrite. It runs after the SDPA rewrite, so an `arange` that builds an attention mask is still read as a band there. A graph without such an `arange` / slice comes out unchanged.
* Lines 75-77: in a quantized (`convert_pt2e`) graph, every transposed conv whose weight is a dequantized int8 constant is rewritten into its sub-pixel form — a conv plus an interleave, the same integer arithmetic without the overlap-add (`streamization/rewrite.py`, `docs/pt2e.md`). Its rearranged weight is a copy, so the original goes into `baked`. A float graph comes out unchanged.
* Line 78: the next stage runs the model several times (the shape probes of chapter 8); `_buffers_preserved` puts every buffer back afterwards, so a quantization observer in the graph is not calibrated on the probe inputs. It restores the values into the same tensor objects: those objects are what the model and the streaming graphs share.
* Line 79, stage 1: find every node's time axis and classify it into a `TemporalSpec`, producing `infos` (chapters 8, 9).
* Line 80, stage 2: compute `S, a, b`, `N(T)` and the states (chapters 10, 11); the result is an `Analysis` object. `int_state` lets a state fed by a `dequantize` hold the integer frames (chapter 11).
* Line 81, stage 3: build the forward and flush `GraphModule`s (chapters 12, 13). They hold the model's own parameters and buffers, so `load_state_dict` after `streamize` updates the stream.

Next, the time dim of every graph *output*. `out_node.args[0]` may be a tensor, a tuple or a deeper nested structure, so `tree_map` walks it, replacing every `Node` by its `out_time_dim` and anything else by `None`:

```python
# streamization/__init__.py:82-85
x = example_input[0] if isinstance(example_input, (tuple, list)) else example_input
t = time_dim + x.dim() if time_dim < 0 else time_dim
out_node = next(n for n in gm.graph.nodes if n.op == "output")
out_tds = tree_map(lambda n: infos[n.name].out_time_dim if isinstance(n, Node) else None, out_node.args[0])
```

For the CRNN this is the plain int `1`; for a model returning a GRU's `(y, h)` it is `(1, None)` (the final hidden state has no time axis, exercise E2). The runner's `concat_outputs` (`runner.py:133-145`, chapter 14) uses this tree to decide along which dim to concatenate each output of the successive calls; for a `None` entry it keeps only the value of the last call.

Finally the result is assembled. It takes two steps: the report `Report.from_analysis(an, res)` actually runs the streaming graph to measure the working buffer (chapters 6, 14), so it needs a finished result object — hence `res` is first built with `analysis=None` and the report is filled in last:

```python
# streamization/__init__.py:86-96
res = StreamizeResult(forward_gm=fwd, flush_gm=fls, state_specs=an.state_specs, hop=an.hop, min_hop=an.min_hop,
                      analysis=None, example_batch=an.example_batch, time_dim=t)
res.input_shape = tuple(x.shape)
res.input_dtype = x.dtype
res.batch_dim = infos[an.input_name].batch_dim
res.output_time_dims = out_tds
sources = {id(v): (node, v) for node, v in baked + an.baked}
res.baked = [(node, v, v.detach().clone()) for node, v in sources.values()]
with _buffers_preserved(gm):
    res.analysis = Report.from_analysis(an, res)
return res
```

`input_shape`, `input_dtype` and `batch_dim` are needed later to build "empty" and "test" chunks: when `StreamRunner.flush()` is not given a last chunk it builds a zero-length input from them (`runner.py:12-19`); `measure_working_buffer` builds a hop-long random input from them (`report.py:44-46`).

### 2.2 `TemporalSpec` (`temporal.py:30-54`)

```python
# streamization/temporal.py:34-49
kind: Kind
time_dim: Optional[int] = None   # normalised time dim of the (first) input; None for CONST
k_eff: int = 1                   # dilation*(k-1)+1
s: int = 1                       # stride along time
pl: int = 0                      # left padding along time
pr: int = 0                      # right padding along time
pad_value: float = 0.0           # 0 for conv/avgpool/pad, -inf for maxpool
f: int = 1                       # upsample factor along time
p: int = 0                       # ConvTranspose padding along time
op: int = 0                      # ConvTranspose output_padding along time
crop: int = 0                    # CROP_HEAD / CROP_TAIL amount
kernel_index: Optional[int] = None   # which entry of (kH, kW) is the time entry (2d ops)
batch_first: Optional[bool] = None   # RNN family
out_time_dim: Optional[int] = None   # time dim of the output (LAYOUT may move it)
recipe_args: Optional[dict] = None   # {"type": <which recipe>, **its args}; see registry/recipes/emit.py
extra: dict = field(default_factory=dict)
```

Field by field:

* `time_dim` is the time dim of the *input* tensor, `out_time_dim` that of the *output*. They differ only for `LAYOUT` nodes (the CRNN's `transpose`: 2 → 1); both are `None` for `CONST`.
* `k_eff, s, pl, pr, pad_value` are the window parameters of chapters 3 and 6, used only by `WINDOW`. `k_eff = d·(k − 1) + 1` already folds the dilation in; the raw `k` and `d` are also kept in `extra["k"]`, `extra["d"]`.
* `f` (`UPSAMPLE`), `p`, `op` (`CONVT`), `crop` (`CROP_*`) are the other kinds' own parameters (chapter 5).
* `kernel_index` says which spatial entry of a 2-D op is time (0 = H, 1 = W); the builder needs it to zero the right entry of a padding tuple (`registry/recipes/emit.py:70` `EmitCtx.ki`; chapter 12 §1.7).
* `batch_first` is used only by RNNs: is the input `(B, T, C)` or `(T, B, C)`.
* `recipe_args` is the note the handler leaves for the emit stage (e.g. `{"type": "conv_module", "nd": 1, "target": "c1"}`): `"type"` says which recipe takes over, and the remaining keys are that recipe's arguments. The registry decides "what this op is", the recipe reads `recipe_args` to decide "how to re-emit it" (ch09 §2.11).
* `extra` is a bag of flags passed between stages; the table below lists every key the code base uses. Many of them are only needed in later chapters; for now it is enough to know they exist:

| key | set at | read at | meaning |
|---|---|---|---|
| `placeholder` | `registry/core.py:137` | `axis.py:236`, `analysis.py:114, 195, 386` | this is the graph input; `S = 1, a = b = 0` |
| `output` | `registry/handlers/pointwise.py:338` | `axis.py:230`, `analysis.py:112, 193` | this is the `output` node; every analysis pass skips it |
| `outputs` | `registry/handlers/recurrent.py:38` (RNN) | `registry/handlers/context.py:46`, `registry/handlers/shape.py:25`, `axis.py:235, 341`, `analysis.py:120` | a node returning a tuple: the time dim of each element, e.g. `[1, None]` for a GRU |
| `final_state_outputs`, `final_state` | `registry/handlers/recurrent.py:38`, `registry/handlers/shape.py:32, 36` | `axis.py:342` | an RNN's final hidden state: may only be returned as a graph output, not used by another op (chapter 8) |
| `dyn_time` | `registry/handlers/shape.py:42, 44, 132, 140, 156` | `axis.py:332`, `registry/handlers/shape.py:44, 140` | a Python int equal to the (per-call varying) time length, e.g. `x.size(-1)` (chapter 8) |
| `shape_of`, `rank` | `registry/handlers/shape.py:111, 132` | `registry/handlers/shape.py:40-42` | the tuple returned by `x.shape` / `x.size()`: which entry is time |
| `rewrite_time_size` | `registry/handlers/shape.py:243` (`view` / `reshape`) | `builder.py:214` | the time entry of the shape must be rewritten to the actual length (chapter 12 §1.5) |
| `rest_index` | `registry/handlers/shape.py:97, 101` | `builder.py:508` | in a crop like `x[:, :1, 1:]`, the index for the non-time dims |
| `runs` | `axis.py:355` | `registry/handlers/context.py:54`, `analysis.py:266` | the shapes this node had in chapter 8's three `ShapeProp` runs |
| `time_inputs` | `registry/handlers/helpers.py:77`, `registry/handlers/pointwise.py:135` | (report / debugging) | the time-bearing inputs `[(name, time dim)]` |
| `k`, `d` | `registry/handlers/window.py:18-19`, `registry/handlers/resample.py:16-17` | (report / debugging) | the raw kernel size and dilation |
| `h0`, `h0_value` | `registry/handlers/recurrent.py:37`, `analysis.py:362` | `analysis.py:295-301` | an RNN's constant initial state: the `get_attr` node, and the tensor fetched from the model (exercise E3) |

`k_fwd` is the only derived property of `TemporalSpec`:

```python
# streamization/temporal.py:51-54
@property
def k_fwd(self) -> int:
    """Kernel used for counting emitted frames in forward calls (prevents over-consumption when k < s)."""
    return max(self.k_eff, self.s)
```

Chapter 6's exercise E3 explains why: when the kernel is smaller than the stride (e.g. `MaxPool1d(2, stride=3)`), every output consumes `s = 3` frames; emitting as soon as 2 frames are there would mean dropping a frame that has not arrived. So forward counts with `k_fwd = 3`, waiting for the whole stride cell; only flush uses the real `k_eff`. `analyze` shows this pool's `N(T)`:

```python
from streamization.analysis import analyze
gmp, infp = classify(nn.Sequential(nn.MaxPool1d(2, stride=3)), torch.randn(1, 1, 30))
print(analyze(gmp, infp).infos["_0"].counts[:8].tolist())
```

```
[0, 0, 0, 1, 1, 1, 2, 2]
```

The first frame appears at `T = 3`, not `T = 2`. (Run this after the imports at the start of §3.)

### 2.3 `StateSpec` (`temporal.py:57-107`)

```python
# streamization/temporal.py:61-73
name: str
owner: str                        # original node name
role: str                         # fifo | sync | tail | drop | hold | h | c
time_dim: Optional[int]           # None for RNN h/c
shape: tuple                      # example shape with 'B' for batch and 'T' for the time entry
dtype: torch.dtype
init_frames: int = 0
init_value: float = 0.0
steady_frames: int = 0
max_frames: int = 0
frame_numel: int = 0              # numel of one time frame (example batch)
init_tensor: Optional[torch.Tensor] = None   # fully specified initial value (RNN h0 constants)
example_batch: Optional[int] = None
```

`owner` is the original node that owns the state; `init_frames / steady_frames / max_frames` are chapter 6's three sizes; `frame_numel` is the number of elements in one frame (at the example batch size). There are seven `role`s:

| role | kind | contents |
|---|---|---|
| `fifo` | `WINDOW` | past input frames (initially the left padding, value `pad_value`) |
| `sync` | `SYNC` | delay line: the frames of a branch that arrived "too early" (chapter 4) |
| `tail` | `CONVT` | the unfinished overlap-add tail (`tau = max(k_eff − s, 0)` frames, chapter 5) |
| `drop` | `CONVT`, `CROP_HEAD` | a dummy `int8` tensor whose *length* is the number of frames still to drop |
| `hold` | `CONVT`, `CROP_TAIL` | frames held back until it is certain they are not among the ones dropped at the end |
| `h`, `c` | `RNN` | hidden state (and an LSTM's cell state); `time_dim = None`, fixed shape |

The size properties:

```python
# streamization/temporal.py:88-94
@property
def bytes_steady(self) -> int:
    return self.steady_frames * self.frame_numel * self.itemsize if self.time_dim is not None else self._fixed_bytes()

@property
def bytes_max(self) -> int:
    return self.max_frames * self.frame_numel * self.itemsize if self.time_dim is not None else self._fixed_bytes()
```

For a time-bearing state, bytes = frames × `frame_numel` × bytes per element (`itemsize`); for an RNN state (`time_dim = None`), `_fixed_bytes` multiplies the numbers in `shape`, with `'B'` taken as the example batch size. `concrete_shape(frames, batch_size)` (`wrappers.py:82-91`) substitutes both symbols `'T'` and `'B'`; `init_state()` calls it.

### 2.4 `NodeInfo` (`temporal.py:119-161`)

```python
# streamization/temporal.py:123-141
name: str
op: str
target: str
time_dim: Optional[int]
shape: Optional[tuple]
dtype: Optional[torch.dtype]
spec: Optional[TemporalSpec]
batch_dim: Optional[int] = None
S: Optional[Fraction] = None          # net-input frames per output frame
a: Optional[Fraction] = None          # RF start offset (net-input frames), -inf for RNN
b: Optional[Fraction] = None          # RF end offset
counts: Optional[Any] = None          # np.ndarray N(T)
in_frames_per_call: Optional[Fraction] = None
out_frames_per_call: Optional[Fraction] = None
needs_sync: bool = False
sync_surplus: dict = field(default_factory=dict)
states: list = field(default_factory=list)
out_bytes_per_call: int = 0
live_bytes_here: int = 0
```

* The first eight fields are filled by stage 1: the node's name, `op` and `target` (chapter 2), its time dim, the shape and dtype measured in chapter 8, its `TemporalSpec`, and its batch dim.
* `S, a, b` are `Fraction`s (chapter 5); after an RNN, `a` is `-inf` (a float). The report's derived columns are properties of `NodeInfo`: `rate = 1/S`, `rf = b − a + 1` (or `inf`), `lookahead = max(b, 0)` (`:135-149`).
* `counts` is chapter 6's `N(T)` array; `in_frames_per_call` / `out_frames_per_call` are the steady-state input / output frames per call (`hop / S`, chapter 5).
* `needs_sync` and `sync_surplus` are chapter 4's merge-point information; `states` is the sub-list of `StateSpec`s this node owns (`analysis.py:290`).
* `live_bytes_here` is the only field written *after* the analysis: when the report measures the working buffer, it writes back each original node's peak (`report.py:109`).

### 2.5 `StreamizeResult` (`temporal.py:164-207`)

The object `streamize` returns: `forward_gm`, `flush_gm`, `state_specs`, `hop`, `min_hop`, the report `analysis`, and two methods. `init_state` builds the states for the first call:

```python
# streamization/temporal.py:188-203
def init_state(self, batch_size: Optional[int] = None, device=None, dtype=None) -> list:
    self.check_baked()
    bs = batch_size if batch_size is not None else self.example_batch
    out = []
    for spec in self.state_specs:
        if spec.init_tensor is not None:
            t = spec.init_tensor.detach().clone()      # the model's own h0, read when the stream starts
        else:
            shape = spec.concrete_shape(spec.init_frames, bs)
            t = torch.full(shape, spec.init_value, dtype=spec.dtype)
        if device is not None:
            t = t.to(device)
        if dtype is not None and t.is_floating_point():
            t = t.to(dtype)
        out.append(t)
    return out
```

Every state starts as `init_frames` frames filled with `init_value` — a conv's zero left padding, a max-pool's `-inf`, an empty delay line — unless it is an RNN state with a constant `h0`, in which case the model's h0 is copied as it is when the stream starts (so the batch size is then fixed; exercise E3, README "Notes / limitations"). The other method, `runner()`, wraps the result in a `StreamRunner` (chapter 14).

### 2.6 `errors.py`

The four subclasses of `StreamizationError` all carry `(node, reason)`, formatted as `node 'x': reason`:

| exception | meaning | raised at |
|---|---|---|
| `UnsupportedOpError` | the op cannot be streamed along time | the registry handlers (`registry.py`, 50 sites), `axis.py:339, 343` (dynamic-length / final-state rules), `analysis.py:154, 289`, `builder.py:184, 189, 323`, `registry/recipes/emit.py:155`, `registry/recipes/builtin.py:54` (mostly defensive) |
| `AxisTrackingError` | the time axis cannot be followed through a node | `axis.py:41` (the model fails at the second length or at batch + 1), `:92, 97` (rank changes / several dims vary at once), `:228, 235, 255` (the `_check` consistency checks), `registry/handlers/helpers.py:58, 63, 87`, `registry/handlers/shape.py:92`, `registry/handlers/pointwise.py:131` (time axis lost); `axis.py:181` re-raises it |
| `AlignmentError` | the inputs of a multi-input node have different `S` (chapter 4) | only `analysis.py:127` |
| `StaleResultError` | a tensor whose values went into the result has changed since `streamize` | `temporal.py:176-186` `check_baked`, called by `init_state` |

## 3. Worked example: the CRNN's data structures

`classify(module, x)` from `tests/helpers.py` just does `symbolic_trace` plus `classify_graph`, i.e. runs up to stage 1 only:

```python
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0, "tests"); sys.path.insert(0, "examples")
import torch, torch.nn as nn, torch.nn.functional as F
from streamization import streamize
from helpers import classify
from crnn import CRNN
torch.manual_seed(0)
m = CRNN().eval(); x = torch.randn(1, 1, 256)
gm, infos = classify(m, x)
for n in ("x", "c1", "add", "pool", "gru", "getitem", "fc"):
    i, s = infos[n], infos[n].spec
    print(f"{n:8s} op={i.op:14s} time_dim={i.time_dim} out_time_dim={i.out_time_dim} shape={i.shape} kind={s.kind.value:9s} "
          f"k_eff={s.k_eff} s={s.s} pl={s.pl} pr={s.pr} pad_value={s.pad_value} S={i.S} extra_keys={sorted(k for k in s.extra if k != 'runs')}")
```

```
x        op=placeholder    time_dim=2 out_time_dim=2 shape=(1, 1, 256) kind=pointwise k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=['placeholder']
c1       op=call_module    time_dim=2 out_time_dim=2 shape=(1, 8, 128) kind=window    k_eff=5 s=2 pl=2 pr=2 pad_value=0.0 S=None extra_keys=['d', 'k']
add      op=call_function  time_dim=2 out_time_dim=2 shape=(1, 8, 128) kind=sync      k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=['time_inputs']
pool     op=call_module    time_dim=2 out_time_dim=2 shape=(1, 8, 64) kind=window    k_eff=2 s=2 pl=0 pr=0 pad_value=-inf S=None extra_keys=['d', 'k']
gru      op=call_module    time_dim=1 out_time_dim=1 shape=((1, 64, 16), (1, 1, 16)) kind=rnn       k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=['final_state_outputs', 'h0', 'outputs']
getitem  op=call_function  time_dim=1 out_time_dim=1 shape=(1, 64, 16) kind=layout    k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=[]
fc       op=call_module    time_dim=1 out_time_dim=1 shape=(1, 64, 4) kind=pointwise k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=['time_inputs']
```

After stage 1 the `spec`s are filled in, but `S` is still `None` (that is stage 2's job). Note that `gru.shape` is a *tuple of shapes* (its result is `(y, h)`) and its `extra` carries `outputs` and `final_state_outputs`; `getitem` (the `y` of `y, _ = self.gru(...)`) is a `LAYOUT` with time in dim 1; `pool` has `pad_value = -inf`.

Now run the whole pipeline and look at the same nodes. `r.analysis` is the report; `r.analysis.analysis` is the `Analysis`:

```python
r = streamize(gm, x)
an = r.analysis.analysis
for n in ("x", "c1", "add", "pool", "gru", "fc"):
    i = an.infos[n]
    print(f"{n:6s} S={i.S} a={i.a} b={i.b} rate={i.rate} rf={i.rf} lookahead={i.lookahead} in/call={i.in_frames_per_call} "
          f"out/call={i.out_frames_per_call} needs_sync={i.needs_sync} states={[s.name for s in i.states]} live={i.live_bytes_here}")
```

```
x      S=1 a=0 b=0 rate=1 rf=1.0 lookahead=0.0 in/call=4 out/call=4 needs_sync=False states=[] live=0
c1     S=2 a=-2 b=2 rate=1/2 rf=5.0 lookahead=2.0 in/call=4 out/call=2 needs_sync=False states=['s0_c1_fifo'] live=416
add    S=2 a=-4 b=4 rate=1/2 rf=9.0 lookahead=4.0 in/call=2 out/call=2 needs_sync=True states=['s2_add_sync_relu'] live=544
pool   S=4 a=-4 b=6 rate=1/4 rf=11.0 lookahead=6.0 in/call=2 out/call=1 needs_sync=False states=['s3_pool_fifo'] live=480
gru    S=4 a=-inf b=6 rate=1/4 rf=inf lookahead=6.0 in/call=1 out/call=1 needs_sync=False states=['s4_gru_h'] live=512
fc     S=4 a=-inf b=6 rate=1/4 rf=inf lookahead=6.0 in/call=1 out/call=1 needs_sync=False states=[] live=400
```

Every state's `StateSpec`, and the initial states at batch size 3:

```python
for s in r.state_specs:
    print(f"{s.name:18s} owner={s.owner:5s} role={s.role:4s} time_dim={s.time_dim} shape={s.shape} init={s.init_frames} "
          f"init_value={s.init_value} steady={s.steady_frames} max={s.max_frames} frame_numel={s.frame_numel} "
          f"bytes_steady={s.bytes_steady} bytes_max={s.bytes_max}")
for s, t in zip(r.state_specs, r.init_state(3)):
    print(f"{s.name:18s} {tuple(t.shape)} {t.dtype}")
```

```
s0_c1_fifo         owner=c1    role=fifo time_dim=2 shape=('B', 1, 'T') init=2 init_value=0.0 steady=4 max=4 frame_numel=1 bytes_steady=16 bytes_max=16
s1_c2_fifo         owner=c2    role=fifo time_dim=2 shape=('B', 8, 'T') init=1 init_value=0.0 steady=2 max=2 frame_numel=8 bytes_steady=64 bytes_max=64
s2_add_sync_relu   owner=add   role=sync time_dim=2 shape=('B', 8, 'T') init=0 init_value=0.0 steady=1 max=1 frame_numel=8 bytes_steady=32 bytes_max=32
s3_pool_fifo       owner=pool  role=fifo time_dim=2 shape=('B', 8, 'T') init=0 init_value=-inf steady=0 max=1 frame_numel=8 bytes_steady=0 bytes_max=32
s4_gru_h           owner=gru   role=h    time_dim=None shape=(1, 'B', 16) init=0 init_value=0.0 steady=0 max=0 frame_numel=0 bytes_steady=64 bytes_max=64
s0_c1_fifo         (3, 1, 2) torch.float32
s1_c2_fifo         (3, 8, 1) torch.float32
s2_add_sync_relu   (3, 8, 0) torch.float32
s3_pool_fifo       (3, 8, 0) torch.float32
s4_gru_h           (1, 3, 16) torch.float32
```

Every number of chapter 1's report is one of these fields: the `state_frames` column is the sum of `steady_frames` of the node's time-bearing states (`fixed` for an RNN state), the `keeping_bytes` column the sum of `bytes_steady` (`report.py:166-167`); the summary's `keeping buffer = 176 bytes (steady), 208 (max)` is `16+64+32+0+64` and `16+64+32+32+64`. `init_state(3)` replaces every `'B'` by 3 and every `'T'` by `init_frames`: `c1`'s FIFO starts with its 2 frames of zero padding, `c2`'s with 1, the delay line and the pool FIFO start empty, and the GRU state is zeros of shape `(num_layers = 1, B, 16)`.

The other attributes of the result object:

```python
print("hop", r.hop, "min_hop", r.min_hop, "example_batch", r.example_batch, "time_dim", r.time_dim)
print("input_shape", r.input_shape, "input_dtype", r.input_dtype, "batch_dim", r.batch_dim, "output_time_dims", r.output_time_dims)
```

```
hop 4 min_hop 4 example_batch 1 time_dim 2
input_shape (1, 1, 256) input_dtype torch.float32 batch_dim 0 output_time_dims 1
```

Finally, one example of each exception. An `AlignmentError` is normally unreachable (different `S` means different lengths, which stage 1 already stops, chapter 4), so here a conv's stride is tampered with after stage 1 and `analyze` is called directly:

```python
from streamization import StreamizationError
from streamization.analysis import analyze
class Soft(nn.Module):
    def forward(self, x): return F.softmax(x, dim=-1)
class Flat(nn.Module):
    def forward(self, x): return x.flatten(1)
for M in (Soft, Flat):
    try: streamize(M(), torch.randn(1, 2, 20))
    except StreamizationError as e: print(type(e).__name__, "| node =", e.node, "| reason =", e.reason)
class Res(nn.Module):
    def __init__(self): super().__init__(); self.c = nn.Conv1d(2, 2, 3, padding=1)
    def forward(self, x): return self.c(x) + x
gm2, infos2 = classify(Res(), torch.randn(1, 2, 20))
infos2["c"].spec.s = 2
try: analyze(gm2, infos2)
except StreamizationError as e: print(type(e).__name__, "| node =", e.node, "| reason =", e.reason)
```

```
UnsupportedOpError | node = softmax | reason = operates along the time axis (not streamable)
AxisTrackingError | node = flatten | reason = time length 20 -> 40 does not match the layout rule (expected 20)
AlignmentError | node = add | reason = inputs have different frame rates (c: S=2, x: S=1)
```

`softmax` normalises along time, so every output depends on the whole sequence and the registry rejects it outright; `flatten` merges time with the channels, and chapter 8's consistency check catches it (exercise E4).

## 4. Exercises

**E1.** `s3_pool_fifo` has `init=0, steady=0, max=1` and `init_value=-inf`. Explain these four numbers from `pool`'s `TemporalSpec` (`k_eff=2, s=2, pl=0, pad_value=-inf`).

<details><summary>Answer</summary>

`init_frames = pl = 0` (`analysis.py:222-223` passes `spec.pl` as `init_frames`), and the initial value is the layer's `pad_value`, `-inf` for max-pooling. Chapter 6 §3.3 worked it out: the pool FIFO is its input frame count modulo 2, 1 frame when `T ≡ 1, 2 (mod 4)` and 0 frames when `T ≡ 3, 0`. Fed at hop 4, every call ends at `T = 4m`, hence `steady = 0`; but the simulation does reach 1 frame, hence `max = 1` — which is also why the maximum keeping bytes exceed the steady value by 32 bytes.
</details>

**E2.** A model returns `y, h = self.gru(x)` (both). What is `result.output_time_dims`, and what does `concat_outputs` do with the second entry? Check with `streamize(M(), torch.randn(2, 20, 3), time_dim=1)`.

<details><summary>Answer</summary>

`(1, None)`: the `tree_map` at `__init__.py:85` maps `y`'s `getitem` node to its `out_time_dim` 1 and `h`'s `getitem_1` node (a `CONST` carrying `extra["final_state"]`) to `None`. `concat_outputs` (`runner.py:139-144`) concatenates the successive `y`s along dim 1 and keeps only the last call's `h` (`items[-1]`) — exactly the offline final state.
</details>

**E3.** A model with a constant initial state: `self.g(x, self.h0)` with `h0 = nn.Parameter(torch.randn(1, 2, 4))`, then `result.init_state(5)`. What is the state's shape, and which `StateSpec` field explains it?

<details><summary>Answer</summary>

`(1, 2, 4)` — the batch size 5 is ignored. `init_state` (`temporal.py:193-194`) copies `spec.init_tensor` when it is set, and `analysis.py:282, 287` set it from `extra["h0_value"]` (the `get_attr` tensor fetched from the model at `analysis.py:362`). This is the limitation recorded in the README roadmap: with a constant `h0`, `init_state` cannot change the batch size.
</details>

**E4.** `x.flatten(1)` on a `(B, C, T)` input: which stage, function and line rejects it? Why is the message "time length 20 -> 40 does not match the layout rule" rather than "time axis entangled"?

<details><summary>Answer</summary>

Stage 1, `axis.py`'s `_check`, line 255. `x.flatten(1)` maps `(1, 2, 20)` to `(1, 40)` and `(1, 2, 40)` to `(1, 80)`: only one dim changes with the length, so the step that finds the time axis happily takes dim 1 as "time" and no several-dims-vary error occurs. The registry classifies `flatten` as `LAYOUT`, whose length rule (`_expected_out_len`, `axis.py:213-214`) is output length = input length; `20 → 40` violates it, so the consistency check catches the merged axis. Chapter 8 covers these checks in detail.
</details>

## Next

[Chapter 8 — Axis tracking](ch08_axis_tracking.md): how `classify_graph` finds every node's time dim by running `ShapeProp` three times, and every consistency rule applied before a handler's `TemporalSpec` is accepted.
