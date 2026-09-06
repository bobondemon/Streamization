# Chapter 7 — The pipeline and its data structures

[← Table of contents](table_of_content.md) · 中文版：[ch07_pipeline_and_data_structures_zh.md](ch07_pipeline_and_data_structures_zh.md) · Next: [Chapter 8 — Time-axis tracking](ch08_axis_tracking.md)

## Goal

* Read `streamize()` line by line and know which stage produces which object.
* Know every dataclass of `streamization/temporal.py` field by field: `Kind`, `TemporalSpec`, `StateSpec`,
  `NodeInfo`, `StreamizeResult` — and which later module consumes each field.
* Know the three exceptions of `errors.py` and which stage raises them.

Prerequisites: [ch01](ch01_overview.md) (the six stages), [ch02](ch02_torch_fx_primer.md) (`Node`, `GraphModule`),
and the vocabulary of ch03–ch06 (`S`, `a`, `b`, lookahead, FIFO, `N(T)`). This chapter is a map; chapters 8–14
are the territory.

## 1. Concept

### 1.1 One dictionary flows through the pipeline

The whole library is organised around a single dictionary `infos: {node_name: NodeInfo}`, created by stage 1
and *enriched in place* by every later stage:

```
classify_graph   fills   NodeInfo.spec (a TemporalSpec), time_dim, shape, dtype, batch_dim
analyze          fills   NodeInfo.S, a, b            (pass 1, ch10)
                         NodeInfo.counts, states, needs_sync, sync_surplus, in/out_frames_per_call (pass 2, ch11)
build_graphs     reads   spec.kind / spec.compute / info.states  to emit the streaming graph (ch12–13)
Report           fills   NodeInfo.live_bytes_here     (working-buffer measurement, ch14)
```

So a `NodeInfo` is "everything we know about one node of the original graph", and a `TemporalSpec` inside it is
"how that node behaves along the time axis". The carried tensors of the streaming graph are described by a
parallel list of `StateSpec`s, and everything is bundled into a `StreamizeResult`.

### 1.2 The ten kinds

Every node gets exactly one `Kind` (`temporal.py:14-24`). The kind decides which receptive-field rule (ch10),
which frame-count rule (ch11) and which builder recipe (ch12–13) apply:

| `Kind` | meaning | example op |
|---|---|---|
| `POINTWISE` | output frame `j` depends only on input frame `j` | `relu`, `Linear` on channels, `x + bias` |
| `LAYOUT` | pointwise, but the time axis may move to another dim | `transpose`, `view`, `unsqueeze`, `y[0]` of an RNN |
| `WINDOW` | sliding window `(k, s, pl, pr)` | `Conv1d`, `MaxPool1d`, `F.pad` |
| `SYNC` | ≥ 2 time-bearing inputs that may lag each other | residual `add`, `cat` on channels |
| `RNN` | recurrent; carries a hidden state | `nn.GRU`, `nn.LSTM` |
| `CONVT` | transposed conv: overlap-add | `ConvTranspose1d` |
| `UPSAMPLE` | nearest upsample by an integer factor | `nn.Upsample(scale_factor=2)` |
| `CROP_HEAD` | drop the first `c` frames | `x[..., 2:]` |
| `CROP_TAIL` | drop the last `c` frames | `x[..., :-2]` |
| `CONST` | no time axis at all | `get_attr` weights, `x.size(0)` |

### 1.3 Two kinds of "shape" symbols

State shapes are stored *symbolically*: `('B', 8, 'T')` means "batch, 8 channels, some number of frames".
`'T'` is filled by a frame count (`init_frames`, `steady_frames`, …), `'B'` by the batch size you pass to
`init_state()`. This is what lets one analysis serve any batch size.

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| entry point | `streamization/__init__.py:15-42` `streamize` | six stages in 16 lines |
| kinds | `streamization/temporal.py:14-24` `Kind` | 10 values |
| per-node time behaviour | `temporal.py:27-51` `TemporalSpec` | filled by `registry.py` handlers |
| `k_fwd` | `temporal.py:48-51` | `max(k_eff, s)`; used by `analysis.py:218` and `builder.py:367` |
| carried tensor | `temporal.py:54-104` `StateSpec` | created by `analysis.py:181-186` `_mk_state` |
| per-node record | `temporal.py:107-149` `NodeInfo` | created at `axis.py:302-304` |
| result | `temporal.py:152-181` `StreamizeResult` | `init_state`, `runner` |
| extra result attrs | `__init__.py:37-40` | `input_shape`, `input_dtype`, `batch_dim`, `output_time_dims` |
| exceptions | `streamization/errors.py:5-33` | base + 3 subclasses, all `(node, reason)` |

### 2.1 `streamize()` line by line

```python
# streamization/__init__.py:27-30
gm = model if isinstance(model, fx.GraphModule) else fx.symbolic_trace(model)      # stage 0: trace
infos = classify_graph(gm, example_input, time_dim, batch_dim, length_step)       # stage 1: axis + registry (ch08, ch09)
an = analyze(gm, infos, hop=hop, time_dim=time_dim)                               # stage 2: S,a,b / counts / states (ch10, ch11)
fwd, fls = build_graphs(gm, an)                                                   # stage 3: two GraphModules (ch12, ch13)
```

Lines 31–34 find the time dim of every *output* of the graph. `out_node.args[0]` may be a tensor, a tuple, or
a nested structure, so `tree_map` walks it and replaces every `Node` by its `out_time_dim` (and non-nodes by
`None`):

```python
# streamization/__init__.py:31-34
x = example_input[0] if isinstance(example_input, (tuple, list)) else example_input
t = time_dim + x.dim() if time_dim < 0 else time_dim
out_node = next(n for n in gm.graph.nodes if n.op == "output")
out_tds = tree_map(lambda n: infos[n.name].out_time_dim if isinstance(n, Node) else None, out_node.args[0])
```

For the CRNN this is the plain int `1`; for a model returning `(y, h)` from a GRU it is `(1, None)`
(the final hidden state has no time axis). `runner.concat_outputs` (`runner.py:64-76`) uses exactly this tree to
know along which dim to concatenate each output, and to keep only the *last* chunk's value for `None` entries.

Lines 35–41 assemble the result. Note the two-step construction: `Report.from_analysis(an, res)` needs the
result (it runs the streaming graph to measure the working buffer, ch14), so `analysis=None` is passed first and
filled afterwards:

```python
# streamization/__init__.py:35-41
res = StreamizeResult(forward_gm=fwd, flush_gm=fls, state_specs=an.state_specs, hop=an.hop, min_hop=an.min_hop,
                      analysis=None, example_batch=an.example_batch, time_dim=t)
res.input_shape = tuple(x.shape)
res.input_dtype = x.dtype
res.batch_dim = infos[an.input_name].batch_dim
res.output_time_dims = out_tds
res.analysis = Report.from_analysis(an, res)
```

`input_shape` / `input_dtype` / `batch_dim` are what `StreamRunner` needs to build an empty last chunk for
`flush()` (`runner.py:15-19`) and what `measure_working_buffer` needs to build a steady-state chunk
(`report.py:44-46`).

### 2.2 `TemporalSpec` (`temporal.py:27-51`)

```python
# streamization/temporal.py:31-46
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
compute: Any = None              # builder hint: how to emit the op with time padding zeroed
extra: dict = field(default_factory=dict)
```

Field by field:

* `time_dim` is the time dim of the **input** tensor, `out_time_dim` that of the output. They differ only for
  `LAYOUT` nodes (`transpose` in the CRNN: 2 → 1) and are both `None` for `CONST`.
* `k_eff, s, pl, pr, pad_value` are the window parameters of ch03 (`WINDOW` only). `k_eff = d(k−1)+1` already
  folds in the dilation; the raw `k` and `d` are kept in `extra["k"]`, `extra["d"]`.
* `f` (`UPSAMPLE`), `p`, `op` (`CONVT`), `crop` (`CROP_*`) are the one-number parameters of the other kinds.
* `kernel_index` says which spatial entry of a 2-D op is time (0 = H, 1 = W); the builder needs it to zero the
  right entry of the padding tuple (`builder.py:380`, `:479`).
* `compute` is a small dict the builder reads (`{"type": "conv_module", "nd": 1, "target": "c1"}`, …). The
  registry decides *what* the op is; the builder decides *how* to re-emit it.
* `extra` is a bag of flags; the keys used across the code base are:

| key | set by | read by | meaning |
|---|---|---|---|
| `placeholder` | `registry.py:942` | `axis.py:238`, `analysis.py:113,194,292` | the graph input; `S=1, a=b=0` |
| `output` | `registry.py:743` | `axis.py:232`, `analysis.py:111,192` | the `output` node; skipped by every pass |
| `outputs` | `registry.py:485` (RNN) | `registry.py:59,503`, `axis.py:234,288` | tree of time dims of a tuple result, e.g. `[1, None]` |
| `final_state_outputs`, `final_state` | `registry.py:486,510,514` | `axis.py:289` | the RNN's final `h`; only `output` may consume it |
| `dyn_time` | `registry.py:521,523,605,613,884` | `axis.py:279` | a Python int that equals the (dynamic) time length |
| `shape_of`, `rank` | `registry.py:590,604` | `registry.py:518-520` | `x.shape` / `x.size()` tuples: which entry is time |
| `rewrite_time_size` | `registry.py:618` (`view`/`reshape`) | `builder.py:308` | replace the time entry of the shape by `x.size(t)` |
| `rest_index` | `registry.py:575,579` | `builder.py:571` | the non-time part of `x[:, :1, 1:]` |
| `runs` | `axis.py:299` | `registry.py:67`, `analysis.py:253` | the `ShapeRuns` of this node (ch08) |
| `time_inputs` | `registry.py:169,684` | (report / debugging) | `[(name, time_dim)]` of time-bearing inputs |
| `k`, `d` | `registry.py:217-218,384-385` | (report / debugging) | raw kernel and dilation |
| `h0`, `h0_value` | `registry.py:487`, `analysis.py:300` | `analysis.py:275-281` | RNN constant initial state (a `get_attr` node → its tensor) |

`k_fwd` is the one derived property:

```python
# streamization/temporal.py:48-51
@property
def k_fwd(self) -> int:
    """Kernel used for counting emitted frames in forward calls (prevents over-consumption when k < s)."""
    return max(self.k_eff, self.s)
```

Why: with `k < s` (say `MaxPool1d(2, stride=3)`) the offline layer produces `(L−2)//3 + 1` frames. If the
stream emitted an output as soon as 2 frames were present, it would then have to *skip* one frame that has not
arrived yet — the FIFO would need a negative length. Counting with `k_fwd = 3` in forward calls means "emit only
when the whole stride cell is here"; `flush()` counts with the true `k_eff` so the last partial cell still yields
the offline's final frame (`builder.py:367`: `k_cnt = spec.k_eff if self.final else spec.k_fwd`). Running that
pool through `analyze` gives `counts[:8] = [0, 0, 0, 1, 1, 1, 2, 2]`: the first frame appears at `T = 3`, not 2.

### 2.3 `StateSpec` (`temporal.py:54-104`)

```python
# streamization/temporal.py:58-70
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

| role | owner kind | what it holds |
|---|---|---|
| `fifo` | `WINDOW` | past input frames (initial content = left padding, value `pad_value`) |
| `sync` | `SYNC` | delay line: frames of a branch that arrived "too early" |
| `tail` | `CONVT` | the overlap-add tail (`τ = k_eff − s` output frames) |
| `drop` | `CONVT`, `CROP_HEAD` | an `int8` dummy whose *length* counts frames still to be dropped |
| `hold` | `CONVT`, `CROP_TAIL` | frames held back until we know they are not the last `c` |
| `h`, `c` | `RNN` | hidden (and LSTM cell) state; `time_dim=None`, fixed shape |

The size properties:

```python
# streamization/temporal.py:76-82
@property
def bytes_steady(self) -> int:
    return self.steady_frames * self.frame_numel * self.itemsize if self.time_dim is not None else self._fixed_bytes()

@property
def bytes_max(self) -> int:
    return self.max_frames * self.frame_numel * self.itemsize if self.time_dim is not None else self._fixed_bytes()
```

For time-bearing states bytes = frames × `frame_numel` × itemsize; for RNN states (`time_dim=None`)
`_fixed_bytes` multiplies the concrete entries of `shape`, substituting `example_batch` for `'B'`.
`concrete_shape(frames, batch_size)` (`:93-104`) substitutes both symbols and is what `init_state()` calls.

### 2.4 `NodeInfo` (`temporal.py:107-149`)

```python
# streamization/temporal.py:111-129
name: str; op: str; target: str
time_dim: Optional[int]; shape: Optional[tuple]; dtype: Optional[torch.dtype]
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

`S, a, b` are `Fraction`s (ch05); `a` is `-inf` (a float) after an RNN. The derived properties are exactly the
report columns: `rate = 1/S`, `rf = b − a + 1` (or `inf`), `lookahead = max(b, 0)` (`:135-149`).
`counts` is the `N(T)` array of ch06/ch11; `states` is the sub-list of `StateSpec`s owned by this node
(`analysis.py:271`); `sync_surplus` maps each input branch to its surplus array (ch11). `live_bytes_here` is
the only field written *after* analysis, by the report (`report.py:107`).

### 2.5 `StreamizeResult` (`temporal.py:152-181`)

```python
# streamization/temporal.py:163-177
def init_state(self, batch_size=None, device=None, dtype=None) -> list:
    bs = batch_size if batch_size is not None else self.example_batch
    out = []
    for spec in self.state_specs:
        if spec.init_tensor is not None:
            t = spec.init_tensor.clone()
        else:
            shape = spec.concrete_shape(spec.init_frames, bs)
            t = torch.full(shape, spec.init_value, dtype=spec.dtype)
        ...
```

Each state starts as `init_frames` frames filled with `init_value` — a conv's left zero padding, a max-pool's
`-inf`, an empty delay line — unless it is an RNN state with a constant `h0`, in which case the stored tensor is
cloned as is (its batch size is then fixed; README "Notes / limitations"). `runner()` wraps the result in a
`StreamRunner` (ch14).

### 2.6 `errors.py`

All three subclasses of `StreamizationError` carry `(node, reason)` and format as `node 'x': reason`:

| exception | meaning | raised by |
|---|---|---|
| `UnsupportedOpError` | the op cannot be streamed along time | registry handlers (`registry.py`, 50+ sites), `axis.py:286,290` (dynamic-length / final-state rules), `analysis.py:153,270`, `builder.py:279,284` (defensive) |
| `AxisTrackingError` | the time axis cannot be followed through a node | `axis.py:42` (model fails at 2L or B+1), `:94,99` (rank change / entangled dims), `:230,237,257` (`_check`), `registry.py:150,155,179,570,680` (time axis lost) |
| `AlignmentError` | inputs of a multi-input node have different `S` | `analysis.py:126` only |

## 3. Worked example: the CRNN's data structures

```python
import sys, warnings; warnings.simplefilter("ignore")
sys.path.insert(0, "tests"); sys.path.insert(0, "examples")
import torch
from streamization import streamize
from helpers import classify          # tests/helpers.py: symbolic_trace + classify_graph
from crnn import CRNN
torch.manual_seed(0)
m = CRNN().eval(); x = torch.randn(1, 1, 256)
gm, infos = classify(m, x)            # stage 1 only
for n in ("x", "c1", "add", "pool", "gru", "getitem", "fc"):
    i, s = infos[n], infos[n].spec
    print(n, i.op, i.time_dim, i.out_time_dim, i.shape, s.kind.value, s.k_eff, s.s, s.pl, s.pr, s.pad_value, i.S,
          sorted(k for k in s.extra if k != "runs"))
```

After stage 1 the specs are filled but `S` is still `None`:

```
x        op=placeholder    time_dim=2 out_time_dim=2 shape=(1, 1, 256) kind=pointwise k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=['placeholder']
c1       op=call_module    time_dim=2 out_time_dim=2 shape=(1, 8, 128) kind=window    k_eff=5 s=2 pl=2 pr=2 pad_value=0.0 S=None extra_keys=['d', 'k']
add      op=call_function  time_dim=2 out_time_dim=2 shape=(1, 8, 128) kind=sync      k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=['time_inputs']
pool     op=call_module    time_dim=2 out_time_dim=2 shape=(1, 8, 64) kind=window    k_eff=2 s=2 pl=0 pr=0 pad_value=-inf S=None extra_keys=['d', 'k']
gru      op=call_module    time_dim=1 out_time_dim=1 shape=((1, 64, 16), (1, 1, 16)) kind=rnn       k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=['final_state_outputs', 'h0', 'outputs']
getitem  op=call_function  time_dim=1 out_time_dim=1 shape=(1, 64, 16) kind=layout    k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=[]
fc       op=call_module    time_dim=1 out_time_dim=1 shape=(1, 64, 4) kind=pointwise k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=['time_inputs']
```

Note `gru.shape` is a *tuple of shapes* (its result is `(y, h)`), `gru.spec.extra["outputs"] == [1, None]`, and
`getitem` (the `y` of `y, _ = self.gru(...)`) is a `LAYOUT` with time on dim 1. `pool` has `pad_value=-inf`.

Now the full pipeline, then the same nodes and the states:

```python
r = streamize(gm, x, time_dim=-1)
an = r.analysis.analysis                         # Report -> Analysis
for n in ("x", "c1", "add", "pool", "gru", "fc"):
    i = an.infos[n]
    print(n, i.S, i.a, i.b, i.rate, i.rf, i.lookahead, i.in_frames_per_call, i.out_frames_per_call, i.needs_sync,
          [s.name for s in i.states], i.live_bytes_here)
for s in r.state_specs:
    print(s.name, s.owner, s.role, s.time_dim, s.shape, s.init_frames, s.init_value, s.steady_frames, s.max_frames,
          s.frame_numel, s.bytes_steady, s.bytes_max)
for s, t in zip(r.state_specs, r.init_state(3)):
    print(s.name, tuple(t.shape), t.dtype)
```

```
x      S=1 a=0 b=0 rate=1 rf=1.0 lookahead=0.0 in/call=4 out/call=4 needs_sync=False states=[] live=0
c1     S=2 a=-2 b=2 rate=1/2 rf=5.0 lookahead=2.0 in/call=4 out/call=2 needs_sync=False states=['s0_c1_fifo'] live=416
add    S=2 a=-4 b=4 rate=1/2 rf=9.0 lookahead=4.0 in/call=2 out/call=2 needs_sync=True states=['s2_add_sync_relu'] live=544
pool   S=4 a=-4 b=6 rate=1/4 rf=11.0 lookahead=6.0 in/call=2 out/call=1 needs_sync=False states=['s3_pool_fifo'] live=480
gru    S=4 a=-inf b=6 rate=1/4 rf=inf lookahead=6.0 in/call=1 out/call=1 needs_sync=False states=['s4_gru_h'] live=512
fc     S=4 a=-inf b=6 rate=1/4 rf=inf lookahead=6.0 in/call=1 out/call=1 needs_sync=False states=[] live=400

s0_c1_fifo           owner=c1    role=fifo time_dim=2 shape=('B', 1, 'T') init=2 init_value=0.0 steady=4 max=4 frame_numel=1 bytes_steady=16 bytes_max=16
s1_c2_fifo           owner=c2    role=fifo time_dim=2 shape=('B', 8, 'T') init=1 init_value=0.0 steady=2 max=2 frame_numel=8 bytes_steady=64 bytes_max=64
s2_add_sync_relu     owner=add   role=sync time_dim=2 shape=('B', 8, 'T') init=0 init_value=0.0 steady=1 max=1 frame_numel=8 bytes_steady=32 bytes_max=32
s3_pool_fifo         owner=pool  role=fifo time_dim=2 shape=('B', 8, 'T') init=0 init_value=-inf steady=0 max=1 frame_numel=8 bytes_steady=0 bytes_max=32
s4_gru_h             owner=gru   role=h    time_dim=None shape=(1, 'B', 16) init=0 init_value=0.0 steady=0 max=0 frame_numel=0 bytes_steady=64 bytes_max=64

s0_c1_fifo           (3, 1, 2) torch.float32
s1_c2_fifo           (3, 8, 1) torch.float32
s2_add_sync_relu     (3, 8, 0) torch.float32
s3_pool_fifo         (3, 8, 0) torch.float32
s4_gru_h             (1, 3, 16) torch.float32
```

Every number of the report table in ch01 is one of these fields: the `state_frames` column is
`steady_frames` summed over the node's time-bearing states (or `fixed` for RNN states), `keeping_bytes` is the
sum of `bytes_steady` (`report.py:164-165`); `keeping buffer = 176 bytes (steady), 208 (max)` is
`16+64+32+0+64` and `16+64+32+32+64`. `init_state(3)` turned every `'B'` into 3 and every `'T'` into
`init_frames`: `c1`'s FIFO starts with its 2 left-padding zeros, `c2`'s with 1, the delay line and the pool FIFO
start empty, the GRU state is `(num_layers=1, B, 16)` zeros.

Finally the result's extra attributes and the errors:

```
hop 4 min_hop 4 example_batch 1 time_dim 2
input_shape (1, 1, 256) input_dtype torch.float32 batch_dim 0 output_time_dims 1
```

```python
class Soft(nn.Module):
    def forward(self, x): return F.softmax(x, dim=-1)
class Flat(nn.Module):
    def forward(self, x): return x.flatten(1)
for M in (Soft, Flat):
    try: streamize(M(), torch.randn(1, 2, 20))
    except StreamizationError as e: print(type(e).__name__, "| node =", e.node, "| reason =", e.reason)
# AlignmentError is normally unreachable (unequal S implies unequal lengths, caught in stage 1) — force it:
gm, infos = classify(Res(), torch.randn(1, 2, 20))      # Res: self.c(x) + x with Conv1d(2, 2, 3, padding=1)
infos["c"].spec.s = 2                                    # tamper with the conv's stride after stage 1
analyze(gm, infos)
```

```
UnsupportedOpError | node = softmax | reason = operates along the time axis (not streamable)
AxisTrackingError | node = flatten | reason = time length 20 -> 40 does not match the layout rule (expected 20)
AlignmentError | node = add | reason = inputs have different frame rates (c: S=2, x: S=1)
```

## 4. Exercises

**E1.** `s3_pool_fifo` has `init=0, steady=0, max=1` and `init_value=-inf`. Explain each of the four numbers
from the `TemporalSpec` of `pool` (`k_eff=2, s=2, pl=0, pad_value=-inf`).

<details><summary>Answer</summary>

`init_frames = pl = 0` (`analysis.py:221-222` passes `spec.pl` as `init_frames`), and its value is the layer's
`pad_value`, `-inf` for max-pooling. At steady state the pool receives `in/call = 2` frames per call and, with
`k = s = 2`, consumes both, leaving 0 in the FIFO. During warm-up the count of frames that have reached the pool
can be odd (the conv chain in front has lookahead), so one frame waits in the FIFO: `max = 1`, and that is why
`keeping bytes (max)` is 32 bytes larger than the steady value.
</details>

**E2.** A model returns `y, h = self.gru(x)` (both). What is `result.output_time_dims`, and what does
`concat_outputs` do with the second entry? Check with `streamize(M(), torch.randn(2, 20, 3), time_dim=1)`.

<details><summary>Answer</summary>

`(1, None)`: `tree_map` at `__init__.py:34` maps the `getitem` node for `y` to its `out_time_dim` 1 and the
`getitem_1` node for `h` (a `CONST` with `extra["final_state"]`) to `None`. `concat_outputs`
(`runner.py:70-75`) concatenates the `y` chunks along dim 1 and keeps only the *last* chunk's `h`
(`items[-1]`), which is exactly the offline final state.
</details>

**E3.** Give a model with a constant initial state, `self.g(x, self.h0)` with `h0 = nn.Parameter(torch.randn(1, 2, 4))`,
and call `result.init_state(5)`. What shape does the state have, and which `StateSpec` field explains it?

<details><summary>Answer</summary>

`(1, 2, 4)` — the batch size 5 is ignored. `init_state` (`temporal.py:167-168`) clones `spec.init_tensor` when
it is set, and `analysis.py:262,267` sets it from `extra["h0_value"]` (the `get_attr` tensor resolved at
`analysis.py:300`). This is the documented limitation "`init_state` with a different batch size when the model
carries a constant `h0`" in the README roadmap.
</details>

**E4.** Which stage, which function and which line reject `x.flatten(1)` on a `(B, C, T)` input, and why is the
message "time length 20 -> 40 does not match the layout rule" rather than "time axis entangled"?

<details><summary>Answer</summary>

Stage 1, `axis.py:_check` line 257. `x.flatten(1)` maps `(1, 2, 20) → (1, 40)` and `(1, 2, 40) → (1, 80)`: only
one dim varies with `L`, so `_varying_dim` happily reports dim 1 as "time" and there is no entangled-dims error.
The registry classifies `flatten` as `LAYOUT`, whose length rule (`_expected_out_len`, `axis.py:214-215`) is
`L_out == L_in`; `20 → 40` violates it, so the consistency check catches the merged axis. Chapter 8 covers this
check in detail.
</details>

## Next

[Chapter 8 — Time-axis tracking](ch08_axis_tracking.md): how `classify_graph` finds the time dim of every node
by running `ShapeProp` three times, and every consistency rule it applies before a handler's `TemporalSpec` is
accepted.
