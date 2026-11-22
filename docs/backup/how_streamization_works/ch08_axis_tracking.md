# Chapter 8 — Axis tracking

[← Table of contents](table_of_content.md) · 中文版：[ch08_axis_tracking_zh.md](ch08_axis_tracking_zh.md) · Next: [Chapter 9 — The op registry](ch09_registry_op_handlers.md)

## Goal

* Understand how `axis.py` finds the time axis (and the batch axis) of *every* node without any per-op knowledge: run the model three times and see which dim changes.
* Follow `classify_graph` end to end: three `ShapeProp` runs, the "unique dim that varies with the length" rule, the `length_step` search, deferred errors, the per-kind length checks, the dynamic-length rules.
* Be able to read an `AxisTrackingError` and know which raise site it came from.

Prerequisites: [Chapter 2](ch02_torch_fx_primer.md) (`ShapeProp`, `Interpreter`, `node.meta`), [Chapter 7](ch07_pipeline_and_data_structures.md) (`NodeInfo`, `TemporalSpec.extra`).

## 1. Concept

### 1.1 Finding the time axis by perturbation

Streaming first requires knowing which dim of every node is time. For a `Conv1d` it is easy to guess, but `transpose`, `view(B, -1, T)`, `x[:, 0]` or a user-defined module all move or change dims; writing shape rules for every op one by one means a single mistake breaks the whole stream. `axis.py` avoids all of it with an experiment (`axis.py:3-6`):

> Run `ShapeProp` three times — at the example input's length `L`, at a longer length (normally `2L`), and at batch `B + 1` — and take, for every node, the unique dim whose size changes with the length as its time axis (the dim that changes with the batch as its batch axis).

Every node thus gets a `ShapeRuns` record: its shape at length `L` (`base`), at the longer length (`longer`), at `B + 1` (`batch`), and the inferred `time_dim` / `batch_dim`. Comparing `base` with `longer` has three possible outcomes:

* no dim changes → the node has no time axis (`time_dim = None`: weights, `x.size(0)`, an RNN's final state);
* exactly one dim changes → that is the time axis;
* the rank changes, or more than one dim changes → the time axis is *entangled* (e.g. a `T × T` attention matrix) → `AxisTrackingError`.

### 1.2 Why 2L, and the `length_step` search

The second run doubles the length rather than adding a few frames, for two reasons:

* With a large cumulative stride (ResNet's `S = 32`), a few extra frames may not change the output length of deep layers at all, and those nodes would be misjudged as having no time axis (exercise E2). Doubling always changes every downstream length.
* A model made of stride-`P` blocks plus skip connections (a U-Net) only runs when `L` is a multiple of `P`; if `L` itself runs, `2L` preserves the divisibility.

Some models only accept lengths of the form `L0 + k·P` (valid convs plus skips, Demucs' `P = 256`, chapter 16), and those cannot even run at `2L`. `_propagate_all` then tries `L + d` for `d` taken from the *smooth numbers* `2^a 3^b 5^c` (167 of them `≤ 8192`, `axis.py:112-125`) until one runs, and warns you to pass `length_step=d` directly next time (§3.4).

### 1.3 Trust but verify: per-kind length checks

Once the time axis is known, the registry's handler (chapter 9) reads the op's parameters (`k, s, pl, pr, …`) from the module or the call arguments and produces the node's `TemporalSpec`. The three shape runs are an *independent observation* of the same op. `_check` (`axis.py:225-255`) compares the two: from the kind and parameters the handler gave, it *predicts* the output length for the reference input length `L_in`; if either run observed a different `L_out`, the classification is wrong, and an `AxisTrackingError` says exactly what does not match. A wrongly read `kernel_index`, a mis-bound functional argument, or an op misclassified as `LAYOUT` (e.g. a flatten that merges time away, chapter 7 exercise E4) are all caught here instead of silently producing a wrong stream.

### 1.4 Dynamic lengths

In a streaming graph, `x.size(-1)` or `x.shape[-1]` evaluates to the length of *this chunk*, not of the whole sequence (chapter 2 §1.6). So an integer that stands for a time length (tagged `dyn_time`) may only flow into ops that merely *describe a shape* (`view`, `reshape`, `expand`, `new_zeros`, …; the builder replaces that entry with the actual length, chapter 12 §1.5), or into integer arithmetic that itself only produces integers; `x * x.size(-1)` or `torch.arange(x.size(-1) + 1)` use it as a *value*, which would come out wrong when streaming, so they are rejected. The one value use that streams, the frame index itself — `torch.arange(T)` and a table sliced to the length, `pe[:T]` — never reaches this rule: `streamization/positions.py` has already rewritten it into a running count of the frames (chapter 7 §2.1, chapter 18). Likewise, an RNN's final hidden state (the `h` of `y, h = gru(x)`) only equals the offline value once the whole sequence has been seen — each streaming call only has an intermediate value — so only the graph `output` (or a tuple-selecting `getitem`) may use it.

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| wrapped `ShapeProp` | `axis.py:27-55` `_Prop` | names the failing node (chapter 2 exercise E4) |
| meta → shape / dtype trees | `axis.py:58-71` `_shape_tree`, `_dtype_tree` | tuple outputs map to tuples |
| per-node record | `axis.py:78-86` `ShapeRuns` | `base, longer, batch, dtype, time_dim, batch_dim, error` |
| unique-varying-dim rule | `axis.py:89-99` `_varying_dim` | two `AxisTrackingError` raise sites (92, 97) |
| tuple outputs | `axis.py:102-105` `_infer_tree` | recurses into `(y, h)` shapes |
| lengthening the input | `axis.py:108-109` `_extend` | appends `n` copies of frame 0 |
| smooth numbers | `axis.py:112-125` `_candidate_steps` | `2^a 3^b 5^c ≤ 8192` |
| the three runs | `axis.py:128-158` `_propagate_all` | `L`, then `2L` or the search, then `B + 1` |
| collecting the runs | `axis.py:161-203` `run_shape_props` | infers `time_dim` / `batch_dim`; deferred errors |
| per-kind length rules | `axis.py:211-223` `_expected_out_len` | |
| consistency check | `axis.py:225-255` `_check` | three raise sites (228, 235, 255) |
| dynamic-length rule | `axis.py:258-259, 275-284` | `_DYN_OK_METHODS`, `_DYN_OK_FUNCTIONS` |
| final-state rule | `axis.py:340-343` | |
| main loop | `axis.py:267-303` `classify_graph` | argument rules, then handler, then deferred errors, then `_check` |

### 2.1 `_Prop`: a `ShapeProp` that blames the right node

```python
# streamization/axis.py:34-41
def run_node(self, n):
    try:
        result = fx.Interpreter.run_node(self, n)
    except (UnsupportedOpError, AxisTrackingError):
        raise
    except Exception as e:
        msg = str(e).split("\n")[0]
        raise AxisTrackingError(n.name, f"fails when the {self.what} ({type(e).__name__}: {msg})") from e
```

Chapter 2's exercise E4 explains why `run_node` is rewritten: the stock `ShapeProp` prints the whole traceback on an exception and re-raises it as a `RuntimeError`, while `_Prop` turns it into a one-line `AxisTrackingError` that names the node. `what` is one of `"example input is run"`, `"sequence length changes"`, `"batch size changes"`, so the message says *which* run broke (§3.2). Lines 41–53 then, like the stock version, use `map_aggregate` to store a `TensorMetadata` per tensor (a GRU returning `(y, h)` therefore gets a tuple), plus an extra `meta["type"]`. `run_shape_props` re-raises the error `from None` at `registry/handlers/helpers.py:87-88`, removing the Interpreter's "While executing …" noise.

### 2.2 The rule itself

```python
# streamization/axis.py:89-99
def _varying_dim(s0, s1, name: str, what: str) -> Optional[int]:
    if not (_is_shape(s0) and _is_shape(s1)):
        return None
    if len(s0) != len(s1):
        raise AxisTrackingError(name, f"rank changes with the {what} length")
    diff = [i for i, (a, b) in enumerate(zip(s0, s1)) if a != b]
    if not diff:
        return None
    if len(diff) > 1:
        raise AxisTrackingError(name, f"more than one dim ({diff}) varies with the {what} length: time axis is entangled")
    return diff[0]
```

`s0`, `s1` are the same node's shapes in two runs; `diff` is the dims whose sizes differ. The three branches are the three outcomes of §1.1. When a node outputs a tuple, `_infer_tree` (`:101-104`) applies it to every element separately, e.g. `(1, None)` for a GRU. The same function finds the batch axis (`what = "batch"`), but batch failures are swallowed (`run_shape_props:195-200`) — the batch axis only serves chapter 7's `'B'` symbol, it is not needed for correctness.

### 2.3 The three runs

```python
# streamization/axis.py:130-147
_Prop(gm, "example input is run").propagate(*args)
r0 = collect()
L = x.shape[t]
steps = [length_step] if length_step else [L] + [d for d in _candidate_steps() if d != L]
first_err = None
for d in steps:
    try:
        _Prop(gm, "sequence length changes").propagate(_extend(x, t, d), *args[1:])
        break
    except AxisTrackingError as e:
        first_err = first_err or e
else:
    raise first_err
if length_step is None and d != L:
    warnings.warn(f"the model only runs for some sequence lengths; used L+{d} for the time-axis analysis "
                  f"(pass length_step={d} to streamize() to skip the search)")
```

* `collect()` records every node's `meta["tensor_meta"]` as a shape and a dtype.
* `_extend(x, t, d)` appends `d` copies of frame 0 along the time axis `t`, so the first candidate `d = L` is exactly `2L`; the smooth numbers come after it. If the user passed `length_step`, only that one is tried.
* If every candidate fails (the `for … else`), the first failure is raised — usually the most meaningful one.

The batch run (`registry/handlers/helpers.py:56-63`) is optional: if it fails, a warning says "batch axis tracking disabled: node '…' …; pass batch_dim=None to silence" and every `batch_dim` becomes `None` (§3.5). Line 156 finally runs the original input once more, so that `node.meta` is left at the base shapes for the later stages.

### 2.4 The consistency check

```python
# streamization/axis.py:211-223
def _expected_out_len(spec: TemporalSpec, L: int) -> Optional[int]:
    k = spec.kind
    if k in (Kind.POINTWISE, Kind.LAYOUT, Kind.RNN, Kind.SYNC):
        return L
    if k is Kind.WINDOW:
        return (L + spec.pl + spec.pr - spec.k_eff) // spec.s + 1
    if k is Kind.CONVT:
        return (L - 1) * spec.s - 2 * spec.p + spec.k_eff + spec.op
    if k is Kind.UPSAMPLE:
        return L * spec.f
    if k in (Kind.CROP_HEAD, Kind.CROP_TAIL):
        return L - spec.crop
    return None
```

These are the offline output-length formulas of chapter 3 (conv) and chapter 5 (transposed conv, upsample, crop). `_check` first handles a few special cases: a `CONST` whose output nevertheless varies with the length (`registry/handlers/window.py:28-29`, e.g. an `arange` over a dynamic length), a non-`CONST` whose time axis became `None` (`registry/handlers/window.py:35-36`, "time axis lost"), and placeholders, `output` nodes and tuple outputs (skipped). It then picks a reference input (`registry/handlers/window.py:40-48`: the first input node whose time dim equals `spec.time_dim`) and compares once for each of the base and longer runs:

```python
# streamization/axis.py:253-258
for run in ("base", "longer"):
    Lin = ctx.in_shape(ref, run)[spec.time_dim]
    Lout = getattr(ctx.runs, run)[spec.out_time_dim]
    exp = _expected_out_len(spec, Lin)
    if exp is not None and exp != Lout:
        raise AxisTrackingError(ctx.name, f"time length {Lin} -> {Lout} does not match the {spec.kind.value} rule (expected {exp})")
```

`ctx` is the `NodeCtx` the registry gives every node (chapter 9): `ctx.in_shape(ref, run)` is an input's shape in a given run, and `ctx.runs` is this node's own `ShapeRuns`.

### 2.5 The main loop and deferred errors

`classify_graph` handles the nodes in topological order. For each node it first checks two argument rules (`registry/handlers/window.py:76-89`, §1.4): an input tagged `dyn_time` may only flow into `_DYN_OK_METHODS = {view, reshape, expand, new_zeros, new_ones, new_full, new_empty, size}`, `torch.reshape`, integer-producing arithmetic, or `output`; an input tagged `final_state` only into `output` or a tuple `getitem`. Then it calls the handler:

```python
# streamization/axis.py:297-306
try:
    spec = registry.extract(ctx)
except AxisTrackingError:
    if runs[node.name].error is not None:
        raise runs[node.name].error from None
    raise
if runs[node.name].error is not None:
    raise runs[node.name].error from None
spec.extra["runs"] = runs[node.name]
_check(spec, ctx)
```

`registry.extract(ctx)` finds the op's handler and gets its `TemporalSpec` (chapter 9). Note that the entanglement errors `run_shape_props` finds are *stored* in `ShapeRuns.error` rather than raised immediately: the handler runs first, because it can usually give a clearer message. For `nn.MultiheadAttention`, for example, the handler raises `UnsupportedOpError("attention over the time axis is not streamable")`, which propagates as is — much clearer than "more than one dim ([1, 2]) varies with the sequence length" (§3.3). Only if the handler succeeds (or itself fails with an `AxisTrackingError`) is the deferred error raised. Finally `_check` does the consistency check of §2.4.

## 3. Worked example

The snippets below run in order in one Python session (from the repo root).

### 3.1 The CRNN's shape runs

```python
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0, "examples")
import operator, torch, torch.nn as nn, torch.fx as fx
from streamization import AxisTrackingError, UnsupportedOpError
from streamization.axis import run_shape_props, classify_graph, _candidate_steps
from crnn import CRNN
torch.manual_seed(0)
gm = fx.symbolic_trace(CRNN().eval())
runs = run_shape_props(gm, torch.randn(1, 1, 256), time_dim=-1, batch_dim=0)
for n in gm.graph.nodes:
    r = runs[n.name]
    print(f"{n.name:10s} base={r.base} longer={r.longer} batch={r.batch} time_dim={r.time_dim} batch_dim={r.batch_dim}")
print(_candidate_steps()[:20], "...", len(_candidate_steps()))
```

```
x          base=(1, 1, 256) longer=(1, 1, 512) batch=(2, 1, 256) time_dim=2 batch_dim=0
c1         base=(1, 8, 128) longer=(1, 8, 256) batch=(2, 8, 128) time_dim=2 batch_dim=0
relu       base=(1, 8, 128) longer=(1, 8, 256) batch=(2, 8, 128) time_dim=2 batch_dim=0
c2         base=(1, 8, 128) longer=(1, 8, 256) batch=(2, 8, 128) time_dim=2 batch_dim=0
relu_1     base=(1, 8, 128) longer=(1, 8, 256) batch=(2, 8, 128) time_dim=2 batch_dim=0
add        base=(1, 8, 128) longer=(1, 8, 256) batch=(2, 8, 128) time_dim=2 batch_dim=0
pool       base=(1, 8, 64) longer=(1, 8, 128) batch=(2, 8, 64) time_dim=2 batch_dim=0
transpose  base=(1, 64, 8) longer=(1, 128, 8) batch=(2, 64, 8) time_dim=1 batch_dim=0
gru        base=((1, 64, 16), (1, 1, 16)) longer=((1, 128, 16), (1, 1, 16)) batch=((2, 64, 16), (1, 2, 16)) time_dim=(1, None) batch_dim=(0, 1)
getitem    base=(1, 64, 16) longer=(1, 128, 16) batch=(2, 64, 16) time_dim=1 batch_dim=0
getitem_1  base=(1, 1, 16) longer=(1, 1, 16) batch=(1, 2, 16) time_dim=None batch_dim=1
fc         base=(1, 64, 4) longer=(1, 128, 4) batch=(2, 64, 4) time_dim=1 batch_dim=0
output     base=(1, 64, 4) longer=(1, 128, 4) batch=(2, 64, 4) time_dim=None batch_dim=None
[1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16, 18, 20, 24, 25, 27, 30, 32, 36] ... 167
```

Look at `transpose`: `(1, 64, 8) → (1, 128, 8)`, dim 1 changes — the time axis moved from 2 to 1, without any rule telling us what `transpose(1, 2)` does. `gru` returns a tuple, so its runs are tuples too, and `_infer_tree` gives `time_dim = (1, None)`: `y`'s time is in dim 1, the final state `h` has no time axis, and its batch is dim 1 of `(1, B, 16)`. The `output` node gets no inference (`time_dim = None`). The last line shows the first 20 of the 167 smooth-number candidates.

### 3.2 Two `AxisTrackingError`s from the zoo

`model_zoo` registers many models, and `by_name(name)` fetches one: `.build()` constructs the model, `.example_input()` makes an example input (chapter 15).

```python
from model_zoo import by_name
for name in ("bad_flatten_time", "bad_linear_over_time"):
    e = by_name(name)
    try: classify_graph(fx.symbolic_trace(e.build()), e.example_input(), e.time_dim)
    except AxisTrackingError as ex: print(name, "| node =", ex.node, "| reason =", ex.reason)
```

```
bad_flatten_time | node = body_1 | reason = fails when the sequence length changes (RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x80 and 40x3))
bad_linear_over_time | node = body_0 | reason = fails when the sequence length changes (RuntimeError: mat1 and mat2 shapes cannot be multiplied (2x40 and 20x20))
```

Both come from `_Prop.run_node` (`axis.py:41`), during the *second* run: `Flatten(1) → Linear(40, 3)` and a `Linear(20, 20)` over time both bake the sequence length into a weight's shape and simply cannot run at `2L`. Such models never pass the shape runs. (A lone `x.flatten(1)` *does* run at `2L`; it is caught later by `_check`, see chapter 7 exercise E4.)

### 3.3 A deferred error: attention

```python
class Att(nn.Module):
    def __init__(self):
        super().__init__(); self.mha = nn.MultiheadAttention(4, 2, batch_first=True)
    def forward(self, x): return self.mha(x, x, x)[0]
gm = fx.symbolic_trace(Att())
r = run_shape_props(gm, torch.randn(1, 10, 4), time_dim=1)
print(r["mha"].error, "|", r["mha"].time_dim)
try: classify_graph(gm, torch.randn(1, 10, 4), time_dim=1)
except UnsupportedOpError as e: print(type(e).__name__, e)
```

```
node 'mha': more than one dim ([1, 2]) varies with the sequence length: time axis is entangled | None
UnsupportedOpError node 'mha': attention over the time axis is not streamable
```

`run_shape_props` finds two varying dims in `mha`'s result (`(y, attention weights)`, the latter `(B, T, T)`) and *stores* the error. But `classify_graph` runs the handler first (`_FORBIDDEN_MODULES`, `registry/handlers/names.py:82`), so the user sees its `UnsupportedOpError`.

### 3.4 The `length_step` search and its warning

A model that only runs for **odd** `L`: `Conv1d(k=3, stride=2)` gives `(L − 3)//2 + 1` frames, `Upsample(2)` doubles them, and the result is added to `x[..., 1:]` (length `L − 1`). `L = 21`: `10 → 20 = 21 − 1` ✓; `2L = 42`: `20 → 40 ≠ 41` ✗.

```python
class OddOnly(nn.Module):
    def __init__(self):
        super().__init__(); self.c = nn.Conv1d(2, 2, 3, stride=2); self.u = nn.Upsample(scale_factor=2)
    def forward(self, x): return self.u(self.c(x)) + x[..., 1:]
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    infos = classify_graph(fx.symbolic_trace(OddOnly().eval()), torch.randn(1, 2, 21))
print([str(m.message) for m in w])
print({n: (i.spec.kind.value, i.spec.extra["runs"].base, i.spec.extra["runs"].longer) for n, i in infos.items()})
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    infos2 = classify_graph(fx.symbolic_trace(OddOnly().eval()), torch.randn(1, 2, 21), length_step=2)
print("with length_step=2:", [str(m.message) for m in w], infos2["x"].spec.extra["runs"].longer)
```

```
['the model only runs for some sequence lengths; used L+2 for the time-axis analysis (pass length_step=2 to streamize() to skip the search)']
{'x': ('pointwise', (1, 2, 21), (1, 2, 23)), 'c': ('window', (1, 2, 10), (1, 2, 11)), 'u': ('upsample', (1, 2, 20), (1, 2, 22)), 'getitem': ('crop_head', (1, 2, 20), (1, 2, 22)), 'add': ('sync', (1, 2, 20), (1, 2, 22)), 'output': ('layout', (1, 2, 20), (1, 2, 22))}
with length_step=2: [] (1, 2, 23)
```

The steps tried are `L = 21` (→ 42, even, fails), `1` (→ 22, fails), `2` (→ 23, odd, works), so `longer` is `L + 2 = 23` and the warning names `length_step=2`. Passing `length_step=2` directly skips the search, with no warning.

### 3.5 The batch warning, a `_check` failure, the dynamic-length rule

A model that hard-codes the batch size gets its batch tracking switched off, but the analysis goes on:

```python
class HardB(nn.Module):
    def forward(self, x): return x.reshape(1, 2, x.size(-1))      # hard-codes B = 1
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    infos = classify_graph(fx.symbolic_trace(HardB()), torch.randn(1, 2, 20))
print([str(m.message) for m in w])
print(infos["reshape"].batch_dim, infos["x"].batch_dim)
```

```
["batch axis tracking disabled: node 'reshape' fails when the batch size changes (RuntimeError: shape '[1, 2, 20]' is invalid for input of size 80); pass batch_dim=None to silence"]
None None
```

To see `_check` catch a *wrong handler*, register a deliberately wrong `getitem` handler that reports `crop = 2` for `x[..., 1:]` (the registry looks handlers up by function object, chapter 9; `scoped` puts the original back on the way out):

```python
from streamization.registry import REGISTRY, register_handler, scoped
class Twice(nn.Module):
    def forward(self, x): return x[..., 1:]
orig = REGISTRY.lookup_function(operator.getitem)
def bad(ctx):
    s = orig(ctx); s.crop = 2; return s
with scoped():
    register_handler(operator.getitem, bad)
    try: classify_graph(fx.symbolic_trace(Twice()), torch.randn(1, 2, 20))
    except AxisTrackingError as e: print(type(e).__name__, e)
```

```
AxisTrackingError node 'getitem': time length 20 -> 19 does not match the crop_head rule (expected 18)
```

The handler claims a 2-frame crop, predicting `20 → 18`; the runs observed `20 → 19`, and the consistency check catches it.

Finally, the dynamic-length rule (`tests/test_axis.py:89-101`):

```python
class Bad(nn.Module):
    def forward(self, x): return x * x.size(-1)
class Ok(nn.Module):
    def forward(self, x): return x.view(x.size(0), -1, x.size(-1))
try: classify_graph(fx.symbolic_trace(Bad()), torch.randn(1, 2, 20))
except UnsupportedOpError as e: print(type(e).__name__, e)
infos = classify_graph(fx.symbolic_trace(Ok()), torch.randn(1, 2, 20))
print({n: (i.spec.kind.value, {k: v for k, v in i.spec.extra.items() if k != "runs"}) for n, i in infos.items()})
```

```
UnsupportedOpError node 'mul': uses the dynamic time length from 'size' (only view/reshape/expand may)
{'x': ('pointwise', {'placeholder': True}), 'size': ('const', {'dyn_time': False}), 'size_1': ('const', {'dyn_time': True}), 'view': ('layout', {'rewrite_time_size': True}), 'output': ('layout', {'output': True})}
```

`x.size(0)` is a harmless integer (`dyn_time = False`), `x.size(-1)` is the dynamic one; `view` is allowed to use it — the builder later replaces that entry with the chunk's actual size (`rewrite_time_size`, chapter 12 §1.5).

The test file `tests/test_axis.py` covers every rule of this chapter: layout chains (`:10-27`), merged axes (`registry/handlers/context.py:17-23`), crops (`registry/handlers/context.py:26-50`), constants varying along time (`registry/handlers/context.py:63-72`), dynamic lengths (`registry/handlers/context.py:76-88`), RNN tuple outputs and the final-state rule (`:104-123`), batch tracking (`registry/handlers/helpers.py:34-40`), names of failing nodes (`registry/handlers/helpers.py:44-54`).

## 4. Exercises

**E1.** Input `(2, 3, 20)`, `forward = x.transpose(0, 2)`. Predict `infos["transpose"].out_time_dim` and `.batch_dim`, then check (`tests/test_axis.py:124-130`).

<details><summary>Answer</summary>

Base `(2, 3, 20)` → `(20, 3, 2)`; at `2L` it is `(40, 3, 2)`, dim 0 changes → `out_time_dim = 0`; at `B + 1` it is `(20, 3, 3)`, dim 2 changes → `batch_dim = 2`. No rule needs to know what `transpose(0, 2)` does. To check:

```python
class T02(nn.Module):
    def forward(self, x): return x.transpose(0, 2)
inf = classify_graph(fx.symbolic_trace(T02()), torch.randn(2, 3, 20))
print(inf["transpose"].out_time_dim, inf["transpose"].batch_dim)      # 0 2
```
</details>

**E2.** For `resnet_v1_50` with `time_dim=2` (cumulative stride 32), why would a second run that only adds a few frames (say `L + 7`) be worse than `2L`?

<details><summary>Answer</summary>

Deep output lengths are about `L/32`; 7 more input frames may leave them unchanged, so `_varying_dim` finds no varying dim and treats those nodes as having no time axis (or `_check` complains). Doubling `L` always changes every downstream length, and keeps the divisibility that U-Net-like models needing `L ≡ 0 (mod P)` rely on.
</details>

**E3.** `streamize(m, torch.randn(20), time_dim=-1)` — a 1-D input without a batch. What does `run_shape_props` do about the batch axis (`axis.py:167-170`)?

<details><summary>Answer</summary>

`t = 0` coincides with `b = 0` (the default `batch_dim = 0`), so lines 169-170 set `b` to `None`: the batch run is silently skipped, every node's `batch` and `batch_dim` are `None`, and every state shape uses concrete sizes instead of `'B'`. Passing `batch_dim=None` explicitly states the same intent.
</details>

**E4.** `x + torch.arange(1, x.size(-1) + 1)` — which rule rejects it first, and with what message? And why does `x + torch.arange(x.size(-1))` stream? Try both (`model_zoo/positions.py:169-175`).

<details><summary>Answer</summary>

`arange` is in the registry's forbidden list `_FORBIDDEN_FNS` (`registry/handlers/names.py:66`, "arange over a dynamic length"), but that handler only raises when the node has a time-bearing *tensor* input (`registry/handlers/helpers.py:93-95`), and `arange`'s argument is an integer. One step earlier, the dynamic-length rule at `axis.py:275-284` sees `arange` using a `dyn_time` integer without being on the allow-list: `size`'s length went through `+ 1`, and integer arithmetic keeps the tag (`_int_arith`). So the message is `node 'arange': uses the dynamic time length from 'add' (only view/reshape/expand may)`.

`arange(x.size(-1))` never gets that far: before the analysis, `streamization/positions.py` rewrites an `arange(0, T, 1)` whose `T` is a time length into `cumsum(ones) - 1`, a running count of the frames (a SCAN with an int64 accumulator). `arange(1, T + 1)` holds the same values plus one, but the rewrite only takes the exact form and leaves everything else to the rules of this chapter.
</details>

## Next

[Chapter 9 — The op registry](ch09_registry_op_handlers.md): the handlers `classify_graph` calls through `registry.extract`, one per op family, and how they fill in a `TemporalSpec`.
