# Chapter 8 — Time-axis tracking

[← Table of contents](table_of_content.md) · 中文版：[ch08_axis_tracking_zh.md](ch08_axis_tracking_zh.md) · Next: [Chapter 9 — The op registry](ch09_registry_op_handlers.md)

## Goal

* Understand how `axis.py` finds the time axis (and batch axis) of *every* node without any per-op knowledge:
  run the model three times and watch which dim changes.
* Follow `classify_graph` end to end: the three `ShapeProp` runs, the "unique varying dim" rule, the
  `length_step` search, the deferred error, the per-kind length check, the dynamic-length rules.
* Be able to read an `AxisTrackingError` and know which of the seven raise sites produced it.

Prerequisites: [ch02](ch02_torch_fx_primer.md) (`ShapeProp`, `Interpreter`, `node.meta`), [ch07](ch07_pipeline_and_data_structures.md)
(`NodeInfo`, `TemporalSpec.extra`).

## 1. Concept

### 1.1 Find the time axis by perturbation

A handler for `Conv1d` could compute the output shape from the module's parameters, but `transpose`,
`view(B, -1, T)`, `x[:, 0]` or a user module would each need their own shape logic — and one mistake makes the
whole stream wrong. `axis.py` avoids all of it with an experiment (`axis.py:3-6`):

> run ShapeProp three times — at sequence length L, at 2L, and at batch B+1 — and for every node take the
> unique dim whose size changes with L as its time axis (and the one that changes with B as its batch axis).

For each node this yields a `ShapeRuns` record with the shape at `L` (`base`), at the longer length
(`longer`), at `B+1` (`batch`), and the inferred `time_dim` / `batch_dim`. Three cases:

* no dim changes with `L` → the node carries no time axis (`time_dim=None`: a weight, `x.size(0)`, an RNN's
  final state);
* exactly one dim changes → that is the time axis;
* the rank changes, or more than one dim changes → the time axis is *entangled* (`flatten(1)` over `(C, T)`,
  an attention matrix `T×T`) → `AxisTrackingError`.

### 1.2 Why 2L, and the `length_step` search

The second run doubles the length rather than adding a few frames, for two reasons (PLAN "時間軸追蹤"):
with a large cumulative stride (`S = 32` in a ResNet) adding 7 frames may not change the output length at all,
so the output would be misclassified as constant; and models built from stride-`P` blocks with skip connections
(U-Nets) only run when `L` is a multiple of `P` — doubling keeps that divisibility.

Some models only run for lengths of the form `L0 + k·P` (valid convs plus skips, Demucs with `P = 256`), and
for those `2L` fails too. `_propagate_all` then tries `L + d` for `d` in the *smooth numbers* `2^a 3^b 5^c` (167
candidates ≤ 8192, `axis.py:113-126`) until one runs, and warns that you should pass `length_step=d` next time.

### 1.3 Trust, but verify: the per-kind length check

The registry handler (ch09) reads an op's parameters (`k, s, pl, pr, …`) from the module or call args. The
shape runs are an *independent* observation of the same op. `_check` (`axis.py:227-257`) compares them: for
the reference time input of length `L_in`, the handler's kind and parameters *predict* an output length; if the
observed `L_out` differs, in either run, the classification is wrong and an `AxisTrackingError` says so. This is
how a misread `kernel_index`, a mis-bound functional argument, or an op wrongly classified as `LAYOUT` (flatten
merging time) gets caught before it can silently produce a wrong stream.

### 1.4 Dynamic lengths

`x.size(-1)` or `x.shape[-1]` evaluate to the *chunk* length in the streaming graph, not the sequence length.
So an int flagged `dyn_time` may only feed shape-preserving ops (`view`, `reshape`, `expand`, `new_zeros`, …)
or int arithmetic that itself produces an int; `x * x.size(-1)` or `torch.arange(x.size(-1))` are rejected.
Likewise the final hidden state of an RNN (`h` of `y, h = gru(x)`) is only correct at the very end, so only the
graph `output` (or a tuple `getitem`) may consume it.

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| wrapped `ShapeProp` | `axis.py:28-56` `_Prop` | names the failing node; records `tensor_meta` for tuple results |
| meta → shape/dtype trees | `axis.py:59-72` `_shape_tree`, `_dtype_tree` | tuples for tuple outputs |
| per-node record | `axis.py:79-87` `ShapeRuns` | `base, longer, batch, dtype, time_dim, batch_dim, error` |
| unique-varying-dim rule | `axis.py:90-100` `_varying_dim` | two `AxisTrackingError` sites (94, 99) |
| tuple outputs | `axis.py:103-106` `_infer_tree` | recurses into `(y, h)` shapes |
| lengthen the input | `axis.py:109-110` `_extend` | repeats frame 0 `n` times |
| smooth numbers | `axis.py:113-126` `_candidate_steps` | `2^a 3^b 5^c ≤ 8192` |
| the three runs | `axis.py:129-159` `_propagate_all` | `L`, then `2L` or the search, then `B+1` |
| collect runs | `axis.py:162-204` `run_shape_props` | infers `time_dim` / `batch_dim`; defers the error |
| length rule per kind | `axis.py:212-224` `_expected_out_len` | |
| consistency check | `axis.py:227-257` `_check` | three raise sites (230, 237, 257) |
| dynamic-length rule | `axis.py:260-261, 276-286` | `_DYN_OK_METHODS`, `_DYN_OK_FUNCTIONS` |
| final-state rule | `axis.py:287-290` | |
| main loop | `axis.py:269-305` `classify_graph` | handler first, then deferred error, then `_check` |

### 2.1 `_Prop`: a `ShapeProp` that blames the right node

```python
# streamization/axis.py:35-42
def run_node(self, n):
    try:
        result = fx.Interpreter.run_node(self, n)
    except (UnsupportedOpError, AxisTrackingError):
        raise
    except Exception as e:
        msg = str(e).split("\n")[0]
        raise AxisTrackingError(n.name, f"fails when the {self.what} ({type(e).__name__}: {msg})") from e
```

`what` is one of `"example input is run"`, `"sequence length changes"`, `"batch size changes"`, so the message
says *which run* broke. Lines 43–55 then store `tensor_meta` using `map_aggregate`, so a node returning
`(y, h)` gets a tuple of `TensorMetadata` instead of the single one stock `ShapeProp` would store — this is what
makes RNN nodes trackable. `run_shape_props:181-182` re-raises the error once more with `from None`, dropping
the Interpreter's "While executing …" traceback noise.

### 2.2 The rule

```python
# streamization/axis.py:90-100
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

`_infer_tree` (`:103-106`) applies it leaf-wise when `s0` is a tuple of shapes, producing e.g. `(1, None)` for
a GRU. The same function serves the batch axis (`what="batch"`), but a batch failure is swallowed
(`run_shape_props:198-202`) — the batch axis is a convenience for `'B'` symbols, not a correctness requirement.

### 2.3 The three runs

```python
# streamization/axis.py:131-148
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

`_extend(x, t, d)` appends `d` copies of frame 0 along `t`, so the first step `d = L` is exactly `2L`. If the
user passed `length_step`, only that one step is tried. The batch run (`:150-157`) is optional: if it fails, a
warning says "batch axis tracking disabled: node '…' …; pass batch_dim=None to silence" and every `batch_dim`
becomes `None`. Line 158 re-runs the base input so that `node.meta` is left at the base shapes for the builder.

### 2.4 The consistency check

```python
# streamization/axis.py:212-224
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

These are the textbook output-length formulas of ch03 (conv), ch05 (transposed conv, upsample, crop). `_check`
first handles the special cases — a `CONST` whose output nevertheless varies with `L` (`:229-230`, e.g. an
`arange` over a dynamic length), a non-`CONST` whose time axis is `None` (`:236-237`, "time axis lost"),
placeholders, the output node, tuple outputs — then finds the reference input (`:241-249`: the first arg node
whose time dim equals `spec.time_dim`) and compares for both runs:

```python
# streamization/axis.py:252-257
for run in ("base", "longer"):
    Lin = ctx.in_shape(ref, run)[spec.time_dim]
    Lout = getattr(ctx.runs, run)[spec.out_time_dim]
    exp = _expected_out_len(spec, Lin)
    if exp is not None and exp != Lout:
        raise AxisTrackingError(ctx.name, f"time length {Lin} -> {Lout} does not match the {spec.kind.value} rule (expected {exp})")
```

### 2.5 The main loop and the deferred error

```python
# streamization/axis.py:291-300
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

An entangled-dims error found by `run_shape_props` is *stored* in `ShapeRuns.error`, not raised. The registry
handler runs first: for `nn.MultiheadAttention` it raises `UnsupportedOpError("attention over the time axis is
not streamable")`, which propagates as is — a far better message than "more than one dim ([1, 2]) varies with the
sequence length". Only if the handler succeeds (or itself fails with an `AxisTrackingError`) is the deferred
error raised.

Before the handler, the two argument rules run (`:277-290`): an input flagged `dyn_time` may only feed
`_DYN_OK_METHODS = {view, reshape, expand, new_zeros, new_ones, new_full, new_empty, size}`,
`torch.reshape`, int-valued arithmetic, or `output`; an input flagged `final_state` may only feed `output` or a
tuple `getitem`.

## 3. Worked example

### 3.1 The CRNN's shape runs

```python
import sys, warnings; warnings.simplefilter("ignore")
sys.path.insert(0, "examples")
import torch, torch.fx as fx
from streamization.axis import run_shape_props, _candidate_steps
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

Read `transpose`: `(1, 64, 8) → (1, 128, 8)`, so dim 1 varies — the time axis moved from 2 to 1 without anyone
telling us what `transpose(1, 2)` does. `gru` returns a tuple, so its runs are tuples and `_infer_tree` gives
`time_dim=(1, None)`: `y` has time on dim 1, the final state `h` has none, and its batch is dim 1 of `(1, B, 16)`.
The last line shows the first 20 of the 167 smooth-number candidates.

### 3.2 Two `AxisTrackingError`s from the zoo

```python
from model_zoo import by_name
from streamization.axis import classify_graph
for name in ("bad_flatten_time", "bad_linear_over_time"):
    e = by_name(name)
    try: classify_graph(fx.symbolic_trace(e.build()), e.example_input(), e.time_dim)
    except AxisTrackingError as ex: print(name, "->", "| node =", ex.node, "| reason =", ex.reason)
```

```
bad_flatten_time -> | node = body_1 | reason = fails when the sequence length changes (RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x80 and 40x3))
bad_linear_over_time -> | node = body_0 | reason = fails when the sequence length changes (RuntimeError: mat1 and mat2 shapes cannot be multiplied (2x40 and 20x20))
```

Both come from `_Prop.run_node` (`axis.py:42`), during the *second* run: `Flatten(1) → Linear(40, 3)` and
`Linear(20, 20)` simply cannot execute at `2L`. A model that hard-codes the sequence length never gets past the
shape runs. (A bare `x.flatten(1)` *does* run at `2L`; it is caught later by `_check`, see ch07 E4.)

### 3.3 The deferred error: attention

```python
class Att(nn.Module):
    def __init__(self):
        super().__init__(); self.mha = nn.MultiheadAttention(4, 2, batch_first=True)
    def forward(self, x): return self.mha(x, x, x)[0]
gm = fx.symbolic_trace(Att())
r = run_shape_props(gm, torch.randn(1, 10, 4), time_dim=1)
print(r["mha"].error, "|", r["mha"].time_dim)
classify_graph(gm, torch.randn(1, 10, 4), time_dim=1)
```

```
node 'mha': more than one dim ([1, 2]) varies with the sequence length: time axis is entangled | None
UnsupportedOpError node 'mha': attention over the time axis is not streamable
```

`run_shape_props` found that the attention weights `(B, T, T)` vary in two dims and *stored* that error. But
`classify_graph` ran the handler first (`_FORBIDDEN_MODULES`, `registry.py:823`), and its `UnsupportedOpError`
is the one the user sees.

### 3.4 The `length_step` search and its warning

A model that only runs for **odd** `L`: `Conv1d(k=3, stride=2)` gives `(L−3)//2 + 1` frames, `Upsample(2)`
doubles them, and the result is added to `x[..., 1:]` (length `L−1`). For `L = 21`: `10 → 20 = 21 − 1` ✓; for
`2L = 42`: `20 → 40 ≠ 41` ✗.

```python
warnings.simplefilter("default")
class OddOnly(nn.Module):
    def __init__(self):
        super().__init__(); self.c = nn.Conv1d(2, 2, 3, stride=2); self.u = nn.Upsample(scale_factor=2)
    def forward(self, x): return self.u(self.c(x)) + x[..., 1:]
mo = OddOnly().eval()
infos = classify_graph(fx.symbolic_trace(mo), torch.randn(1, 2, 21))
print({n: (i.spec.kind.value, i.spec.extra["runs"].base, i.spec.extra["runs"].longer) for n, i in infos.items()})
```

```
UserWarning: the model only runs for some sequence lengths; used L+2 for the time-axis analysis (pass length_step=2 to streamize() to skip the search)
{'x': ('pointwise', (1, 2, 21), (1, 2, 23)), 'c': ('window', (1, 2, 10), (1, 2, 11)), 'u': ('upsample', (1, 2, 20), (1, 2, 22)), 'getitem': ('crop_head', (1, 2, 20), (1, 2, 22)), 'add': ('sync', (1, 2, 20), (1, 2, 22)), 'output': ('layout', (1, 2, 20), (1, 2, 22))}
```

The steps tried were `L = 21` (→ 42, fails), then `1` (→ 22, even, fails), then `2` (→ 23, odd, works), so
`longer` is `L + 2 = 23` and the warning names `length_step=2`. Passing `length_step=2` gives the same `infos`
and no warning.

### 3.5 The batch warning, the `_check` failure, the dynamic-length rule

```python
class HardB(nn.Module):
    def forward(self, x): return x.reshape(1, 2, x.size(-1))      # hard-codes B = 1
infos = classify_graph(fx.symbolic_trace(HardB()), torch.randn(1, 2, 20))
print(infos["reshape"].batch_dim, infos["x"].batch_dim)
```

```
UserWarning: batch axis tracking disabled: node 'reshape' fails when the batch size changes (RuntimeError: shape '[1, 2, 20]' is invalid for input of size 80); pass batch_dim=None to silence
None None
```

To see `_check` fire against a *wrong handler*, wrap the `getitem` handler so that it reports `crop=2` for
`x[..., 1:]`:

```python
from streamization import registry
orig = registry.FUNCTION_TABLE[operator.getitem]
def bad(ctx):
    s = orig(ctx); s.crop = 2; return s
registry.FUNCTION_TABLE[operator.getitem] = bad
classify_graph(fx.symbolic_trace(Twice()), torch.randn(1, 2, 20))     # Twice: return x[..., 1:]
```

```
AxisTrackingError node 'getitem': time length 20 -> 19 does not match the crop_head rule (expected 18)
```

And the dynamic-length rule (`tests/test_axis.py:89-101`):

```python
class Bad(nn.Module):
    def forward(self, x): return x * x.size(-1)
class Ok(nn.Module):
    def forward(self, x): return x.view(x.size(0), -1, x.size(-1))
```

```
UnsupportedOpError node 'mul': uses the dynamic time length from 'size' (only view/reshape/expand may)
{'x': ('pointwise', {'placeholder': True}), 'size': ('const', {'dyn_time': False}), 'size_1': ('const', {'dyn_time': True}), 'view': ('layout', {'rewrite_time_size': True}), 'output': ('layout', {'output': True})}
```

`x.size(0)` is a harmless int (`dyn_time=False`), `x.size(-1)` is the dynamic one, and `view` is allowed to
consume it — the builder will later replace that entry by the chunk's actual size (`rewrite_time_size`).

The test file `tests/test_axis.py` exercises every rule of this chapter: layout chains (`:10-27`), the merged
axis (`:30-36`), crops (`:39-63`), constants varying along time (`:76-86`), dynamic lengths (`:89-101`), RNN
tuple outputs and the final-state rule (`:104-123`), batch tracking (`:126-132`), and the failing-node name
(`:135-146`).

## 4. Exercises

**E1.** Input `(2, 3, 20)`, `forward = x.transpose(0, 2)`. Predict `infos["transpose"].out_time_dim` and
`.batch_dim`, then check (`tests/test_axis.py:126-132`).

<details><summary>Answer</summary>

Base `(2, 3, 20)` → `(20, 3, 2)`; at `2L`: `(40, 3, 2)`, so dim 0 varies → `out_time_dim = 0`; at `B+1`:
`(20, 3, 3)`, so dim 2 varies → `batch_dim = 2`. No handler needed to know what `transpose(0, 2)` does.
</details>

**E2.** Why would a second run at `L + 7` (the value still visible in `_EXTRA = 7`, `axis.py:25`, and the
stale comment at `:82`) be worse than `2L` for `resnet_v1_50` with `time_dim=2` (cumulative stride 32)?

<details><summary>Answer</summary>

The output length is roughly `L/32`; adding 7 input frames can leave it unchanged, so `_varying_dim` would find
*no* varying dim and classify the network output as `CONST` (or `_check` would complain). Doubling `L` always
changes every downstream length and, for U-Net-style models that need `L ≡ 0 (mod P)`, keeps the divisibility.
</details>

**E3.** `streamize(m, torch.randn(20), time_dim=-1)` — a 1-D, unbatched input. What does `run_shape_props`
do with the batch axis (`axis.py:168-171`)?

<details><summary>Answer</summary>

`t = 0` and `b = 0` (the default `batch_dim=0`) coincide, so line 171 sets `b = None`: the batch run is skipped
silently, `batch` is `None` for every node and every state shape uses concrete sizes instead of `'B'`. Pass
`batch_dim=None` explicitly to document the intent.
</details>

**E4.** `x + torch.arange(x.size(-1))` — which rule rejects it first, and with which message? Try it
(`model_zoo/unsupported.py:77-79`).

<details><summary>Answer</summary>

`arange` is in `_FORBIDDEN_FNS` (`registry.py:805`, "arange over a dynamic length"), but `_forbidden` only
raises when the node has a time-bearing *tensor* input (`registry.py:185-187`), and `arange`'s argument is an
int. Before the handler even runs, the dynamic-length rule at `axis.py:277-286` sees that `arange` consumes the
`dyn_time` int from `size` and is not in `_DYN_OK_FUNCTIONS`, so the message is `node 'arange': uses the dynamic
time length from 'size' (only view/reshape/expand may)`.
</details>

## Next

[Chapter 9 — The op registry](ch09_registry_op_handlers.md): the handlers that `classify_graph` calls through
`registry.extract`, one per op family, and how they fill a `TemporalSpec`.
