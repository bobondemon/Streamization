# Chapter 9 — The op registry: per-op handlers

[← Table of contents](table_of_content.md) · 中文版：[ch09_registry_op_handlers_zh.md](ch09_registry_op_handlers_zh.md) · Next: [Chapter 10 — Analysis pass 1](ch10_analysis_rf_pass.md)

## Goal

* Understand the contract of a handler: `NodeCtx → TemporalSpec`, or raise `UnsupportedOpError`.
* Read every handler family of `registry.py`: elementwise, layout, window (conv / pool / pad), transposed conv,
  upsample, RNN, `getitem` / `getattr` / `size`, ops with a `dim`, the forbidden tables.
* Know how `extract` dispatches, and how `register_pointwise` / `register_handler` extend the library.

Prerequisites: [ch07](ch07_pipeline_and_data_structures.md) (`TemporalSpec` fields), [ch08](ch08_axis_tracking.md)
(`ShapeRuns`, when a handler is called).

## 1. Concept

### 1.1 What a handler decides

`classify_graph` (ch08) already knows, for every node, the shapes at `L`, `2L`, `B+1` and the time dim of its
output. What it cannot know is *how the op moves information along time*. That is the handler's job
(`registry.py:1-4`): given a `NodeCtx` (the node, the already classified inputs, the shape runs), return a
`TemporalSpec` — the `Kind` plus the numbers the analysis needs (`k_eff, s, pl, pr, f, p, op, crop, …`) —
or raise `UnsupportedOpError` with a reason.

Two design rules run through the file:

* **Reject by default.** An unknown module / function / method is an error, even if it looks harmless
  (`registry.py:951-952`: "leaf module with no parameters and identical in/out shape is NOT assumed pointwise").
  The user opts in with `register_pointwise`.
* **The time axis must stay separable.** Every handler checks that the op does not mix frames: reductions,
  softmax, `cat`, `Linear`, `matmul`, `LayerNorm`, `GLU` are accepted only when their `dim` is *not* the time
  axis; slices must keep the time axis a plain `[c:]` or `[:-c]`.

### 1.2 Three tables

Handlers are looked up by node op (`extract`, `:936-964`): `call_module` → `MODULE_TABLE` (a list of
`(type, handler)` searched in order, so subclasses work: `nn.RNNBase` covers `RNN/GRU/LSTM`), `call_function` →
`FUNCTION_TABLE[target]`, `call_method` → `METHOD_TABLE[name]`. `placeholder`, `get_attr` and `output` are handled
inline. The tables are built once at import (`:837-907`) from lists of unary / binary / layout / reduce /
forbidden targets (`:750-835`).

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| handler context | `registry.py:27-101` `NodeCtx` | `in_time`, `in_shape`, `time_args`, `out_time_dim`, `arg` |
| helpers | `:109-206` `_ntuple`, `_norm_dim`, `_single_time_input`, `_const`, `_forbidden`, `_spatial_index`, `_bind` | |
| elementwise | `:142-170` `_elementwise` | `POINTWISE` vs `SYNC`; alignment checks |
| layout / view | `:173-180` `_layout`, `:616-619` `_view` | `rewrite_time_size` |
| window ops | `:214-219` `_window_spec`, `:222-247` `_conv_module`, `:253-282` `_conv_fn`, `:285-338` pools, `:341-373` pad | |
| transposed conv | `:381-420` `_convt_spec`, `_convt_module`, `_convt_fn` | `output_size` rejected |
| upsample | `:423-455` `_upsample_spec`, `_upsample_module`, `_interpolate_fn` | nearest, integer factor |
| RNN | `:463-488` `_rnn_module` | `extra["outputs"]`, `h0` |
| indexing / shape ints | `:496-580` `_getitem`, `:583-593` `_getattr`, `:596-605` `_size`, `:608-613` `_int_arith` | |
| ops with a `dim` | `:627-651` `_dim_op`, `:654-661` `_linear`, `:664-685` `_matmul`, `:688-735` norms / softmax / GLU | |
| tables | `:750-835` lists, `:837-907` table construction | |
| extension API | `:910-926` `register_pointwise`, `register_handler` | |
| dispatch | `:929-964` `_lookup_module`, `extract` | |

### 2.1 `NodeCtx`

```python
# streamization/registry.py:54-61
def in_time(self, arg) -> Optional[int]:
    """Time dim of an input node's output (None if it carries no time axis)."""
    info = self.info(arg)
    if info is None or info.spec is None:
        return None
    if info.spec.extra.get("outputs") is not None:
        raise self.err(f"input '{arg.name}' is a tuple; only getitem may consume it")
    return info.spec.out_time_dim
```

`in_time(a)` is the question every handler asks first: *does this input carry time, and on which dim?*
`in_shape(a, run)` returns the input's shape from its stored `ShapeRuns` (`:63-67`), `time_args()` lists the
time-bearing inputs (`:73-80`), `out_time_dim` / `out_shape` / `out_rank` describe the node's own result
(`:83-94`), and `arg(i, name, default)` reads a positional-or-keyword argument (`:96-101`). `ctx.module` resolves
a `call_module` target (`:41-43`), `ctx.err(reason)` builds the exception (`:45-46`).

### 2.2 Helpers

* `_ntuple(v, n)` (`:109-114`) — expands `2` or `(2,)` to `(2, 2)` for 2-D ops.
* `_norm_dim(d, rank)` (`:117-118`) — negative dim → positive.
* `_single_time_input(ctx)` (`:125-133`) — the unique time-bearing input, or an error for a single-input op with two.
* `_const(ctx, **extra)` (`:136-139`) — a `CONST` spec; most handlers start with "no time input → `_const`".
* `_forbidden(reason)` (`:183-188`) — a handler that errors *only if* a time-bearing input exists.
* `_spatial_index(ctx, t, rank, nd)` (`:191-195`) — `kernel_index`: where the time axis sits within the trailing
  `nd` spatial dims (`t − (rank − nd)`); errors if time is the batch or channel dim of a conv.
* `_bind(ctx, names, defaults, skip)` (`:198-206`) — binds positional / keyword args of a functional call
  (`F.conv1d(x, w, b, stride, padding, …)`) to names.

### 2.3 `_elementwise`: pointwise or sync

```python
# streamization/registry.py:151-167
# every time-bearing input must sit at the same right-aligned position
for a, t in ta:
    r = _tensor_rank(ctx.in_shape(a))
    if check_align and r - t != out_rank - out_t:
        raise AxisTrackingError(ctx.name, f"input '{a.name}' time axis misaligned with output")
# non-time tensor inputs must broadcast (size 1 / absent) along time
for a in (...):
    if ctx.in_time(a) is None:
        shp = ctx.in_shape(a); r = _tensor_rank(shp)
        ...
        pos = r - (out_rank - out_t)
        if pos >= 0 and shp[pos] != 1:
            raise UnsupportedOpError(ctx.name, f"input '{a.name}' has no time axis but varies along it (size {shp[pos]})")
names = {a.name for a, _ in ta}
kind = Kind.SYNC if len(names) > 1 else Kind.POINTWISE
```

Broadcasting aligns from the right, so "same time axis" means the same *distance from the last dim*
(`r − t`). A constant `(1, C, 1)` bias broadcasts along time (size 1 at the time position) and is fine; a
positional table `(1, 1, T)` would be applied per absolute frame index and is rejected. One time input →
`POINTWISE`; two or more distinct time inputs → `SYNC` (ch04, ch11). `extra["time_inputs"]` records them.

### 2.4 Layout and view

`_layout` (`:173-180`) accepts a single time input and takes the output time dim from the shape runs — the
op may move the axis anywhere as long as it survives. `_view` (`:616-619`) is `_layout` plus
`extra["rewrite_time_size"] = True`: `x.view(B, C, 64)` hard-codes the example's length, so the builder replaces
that entry by `x.size(t)` (`builder.py:308-320`).

### 2.5 Window ops

```python
# streamization/registry.py:214-219
def _window_spec(ctx, t, k, s, d, pl, pr, pad_value, ki, compute) -> TemporalSpec:
    spec = TemporalSpec(Kind.WINDOW, time_dim=t, k_eff=d * (k - 1) + 1, s=s, pl=pl, pr=pr,
                        pad_value=pad_value, kernel_index=ki, out_time_dim=ctx.out_time_dim, compute=compute)
```

`k_eff = d(k−1)+1` is Distill's dilated kernel (ch03). Every window handler ends here; they differ in where the
numbers come from:

* `_conv_module(nd)` (`:222-247`): `kernel_size[ki]`, `stride[ki]`, `dilation[ki]`, `padding[ki]` from the module.
  `padding_mode != "zeros"` is rejected (`:230-231`, reflect / replicate / circular would need frames from the
  other end of the chunk). `padding="same"` is split PyTorch's way, `total = d(k−1)`, `pl = total // 2`,
  `pr = total − pl` (`:241-242`) — asymmetric for even `k` — and is rejected with stride ≠ 1 (`:239-240`).
* `_conv_fn(nd)` (`:253-282`): same, but the numbers come from `_bind` over
  `["input", "weight", "bias", "stride", "padding", "dilation", "groups"]`; the kernel is read from the weight's
  shape (`wshape[2 + ki]`), so the weight must be a graph node (`get_attr`).
* `_pool_params` (`:285-294`): `stride=None` means `stride=kernel`; `ceil_mode=True` is rejected (the last
  window would depend on the total length), and `AvgPool(count_include_pad=False)` with time padding is rejected
  (the divisor of edge windows would depend on position). `_pool_module` / `_pool_fn` set `pad_value = -inf`
  for max pooling (`:310`, `:335`) — the FIFO's initial content must be the identity of `max`.
* `_pad_spec` (`:341-355`): `F.pad` lists pads from the *last* dim backwards, `(left_last, right_last,
  left_second_last, …)`, so with `e = rank − 1 − t` the time pair is `pad[2e], pad[2e+1]` (`:343-346`). Dynamic
  amounts, non-constant modes along time and negative (cropping) pads are rejected; the result is a `WINDOW`
  with `k = s = 1` and the pad value as `pad_value`.

### 2.6 Transposed conv and upsample

`_convt_spec` (`:381-386`) stores `k_eff, s, p, op` (ch05); `_convt_module` rejects an explicit
`output_size` argument (`:395-396`, it would make the length depend on the caller). `_upsample_spec`
(`:423-435`) accepts only `mode in ("nearest", "nearest-exact")` with an integer `scale_factor` along time and
no explicit `size` — linear interpolation would need a fractional receptive field (README roadmap).

### 2.7 RNN

```python
# streamization/registry.py:468-487
if m.bidirectional:
    raise ctx.err("bidirectional RNN is not streamable")
...
expected_t = (1 if m.batch_first else 0) if rank == 3 else 0
if t != expected_t:
    raise ctx.err(f"RNN expects time axis {expected_t} (batch_first={m.batch_first}), got {t}")
h0 = ctx.arg(1, "hx", None)
...   # every leaf of h0 must be a get_attr Node, else "RNN initial state must be None or a constant attribute"
spec = TemporalSpec(Kind.RNN, time_dim=t, batch_first=m.batch_first, out_time_dim=t,
                    compute={"type": "rnn", "target": ctx.node.target, "lstm": is_lstm})
spec.extra["outputs"] = [t, (None, None) if is_lstm else None]
spec.extra["final_state_outputs"] = True
spec.extra["h0"] = h0_attr
```

The RNN node's value is a tuple `(y, h)` (or `(y, (h, c))`), so the spec carries a *tree* of time dims in
`extra["outputs"]`; `_getitem` (§2.8) turns `rnn[0]` into a `LAYOUT` and `rnn[1]` into a `CONST` flagged
`final_state`. `in_time` refuses any other consumer of the tuple (`:59-60`).

### 2.8 `getitem`, `getattr`, `size`, int arithmetic

`_getitem` (`:496-580`) has three branches:

1. **tuple outputs** (`:503-516`): integer index into `extra["outputs"]` → `LAYOUT` (time dim `sel`), or `CONST`
   with `final_state`, or a nested `CONST` with `outputs` for the LSTM `(h, c)` pair.
2. **shape tuples** (`:518-523`): `x.shape[i]` → a `CONST` int, `dyn_time=True` iff `i` is the time entry
   (`shape_of`, `rank` come from `_getattr`, `:587-590`).
3. **tensor indexing** (`:525-580`): expand `Ellipsis`, locate the item that hits the time axis
   (`:544-553`), and record the other items in `rest_index` (`:554-557`); then:

```python
# streamization/registry.py:558-580 (condensed)
if isinstance(time_item, int):      raise ctx.err("integer indexing on the time axis removes it")
if step not in (None, 1):           raise ctx.err("strided slicing on the time axis is not supported")
if st in (None, 0) and sp is None:  return TemporalSpec(Kind.LAYOUT, ...)                       # x[:, 0], x[:, :2]
if st is not None and st != 0 and sp is None:
    if st < 0:                      raise ctx.err("x[..., -c:] (suffix of the time axis) is not streamable")
    return TemporalSpec(Kind.CROP_HEAD, ..., crop=st, extra={"rest_index": rest_index})
if st in (None, 0) and sp is not None:
    if sp >= 0:                     raise ctx.err("x[..., :c] (fixed-length prefix of the time axis) is not streamable")
    return TemporalSpec(Kind.CROP_TAIL, ..., crop=-sp, extra={"rest_index": rest_index})
raise ctx.err("slicing the time axis with both start and stop is not supported")
```

Node-valued bounds (`x[..., :x.size(-1)//2]`) and boolean / tensor indices are rejected earlier (`:530-534`,
`:563-564`). `_getattr` (`:583-593`) maps `.T/.mT` to `_layout`, `.shape` to a `shape_of` constant, and
`.dtype/.device/.ndim` to plain constants. `_size` (`:596-605`) is the method form: `x.size()` → `shape_of`,
`x.size(d)` → `dyn_time = (d is time)`. `_int_arith` (`:608-613`) makes `operator.add` etc. work both on
tensors (→ `_elementwise`) and on ints (→ `CONST`, propagating `dyn_time`).

### 2.9 Ops with a `dim`

`_dim_op(dim_pos, allow_none, dim_name, is_cat)` (`:627-651`) is a factory for reductions, softmax, `cumsum`,
`flip`, `cat`, `stack`: read the `dim` argument, reject `None` ("reduction over all dims") unless `allow_none`,
reject any dim equal to the time axis ("operates along the time axis"), else fall through to `_elementwise`
(with alignment checks only for `cat`/`stack`, whose inputs must line up). `_linear` (`:654-661`) rejects
`t == rank − 1` (Linear over time) and is pointwise otherwise; `_matmul` (`:664-685`) allows time only as a
batch dim of both operands (never a contracted or matrix dim); `_batchnorm` (`:688-691`) rejects training
mode; `_layernorm_*` (`:694-714`) reject `normalized_shape` covering time; `_softmax_module` and
`_glu_module` (`:717-735`) reject `dim == time`.

### 2.10 Tables, dispatch, extension

```python
# streamization/registry.py:947-953
if n.op == "call_module":
    m = ctx.module
    h = _lookup_module(m)
    if h is None:
        # leaf module with no parameters and identical in/out shape is NOT assumed pointwise
        raise ctx.err(f"unknown module type {type(m).__name__}; use register_pointwise() if it is pointwise along time")
    return h(ctx)
```

`register_pointwise(target)` (`:910-917`) inserts `_elementwise` for a method name, a module type (at the *front*
of `MODULE_TABLE`, so it beats `_FORBIDDEN_MODULES`) or a function; `register_handler(target, handler)`
(`:920-926`) does the same with your own handler — the hook for ch18's "add a new op" exercise. After import the
tables hold 186 functions, 143 methods and 49 module entries.

## 3. Worked example: specs from `tests/helpers.py`

```python
import sys, warnings; warnings.simplefilter("ignore")
sys.path.insert(0, "tests")
import torch, torch.nn as nn, torch.fx as fx
from helpers import classify, spec_of
def show(s):
    print(f"kind={s.kind.value} time_dim={s.time_dim} out_time_dim={s.out_time_dim} k_eff={s.k_eff} s={s.s} pl={s.pl} pr={s.pr} "
          f"pad_value={s.pad_value} kernel_index={s.kernel_index} crop={s.crop} extra={ {k: v for k, v in s.extra.items() if k != 'runs'} }")
```

`Seq` is the `nn.Sequential` wrapper of the tests (node names `body_0`, `body_1`, …).

```python
_, infos = classify(Seq(nn.Conv1d(2, 2, 3, dilation=2, padding=2)), torch.randn(1, 2, 20)); show(spec_of(infos, "body_0"))
_, infos = classify(Seq(nn.Conv1d(1, 1, 4, padding="same")), torch.randn(1, 1, 30));       show(spec_of(infos, "body_0"))
_, infos = classify(Seq(nn.MaxPool1d(3, stride=2, padding=1)), torch.randn(1, 2, 30));      show(spec_of(infos, "body_0"))
```

```
kind=window time_dim=2 out_time_dim=2 k_eff=5 s=1 pl=2 pr=2 pad_value=0.0 kernel_index=0 crop=0 extra={'k': 3, 'd': 2}
kind=window time_dim=2 out_time_dim=2 k_eff=4 s=1 pl=1 pr=2 pad_value=0.0 kernel_index=0 crop=0 extra={'k': 4, 'd': 1}
kind=window time_dim=2 out_time_dim=2 k_eff=3 s=2 pl=1 pr=1 pad_value=-inf kernel_index=0 crop=0 extra={'k': 3, 'd': 1}
```

`k=3, d=2` gives `k_eff = 2·2+1 = 5` (the raw `k`, `d` survive in `extra`); `padding="same"` with `k=4` splits
`total = 3` into `1 | 2`; max pooling gets `pad_value=-inf`.

The same `Conv2d` with time on `H` and then on `W`:

```python
m = nn.Conv2d(1, 2, (3, 5), stride=(1, 2), padding=(1, 2))
_, infos = classify(Seq(m), torch.randn(1, 1, 20, 16), time_dim=2); show(spec_of(infos, "body_0"))
_, infos = classify(Seq(m), torch.randn(1, 1, 16, 20), time_dim=3); show(spec_of(infos, "body_0"))
```

```
kind=window time_dim=2 out_time_dim=2 k_eff=3 s=1 pl=1 pr=1 pad_value=0.0 kernel_index=0 crop=0 extra={'k': 3, 'd': 1}
kind=window time_dim=3 out_time_dim=3 k_eff=5 s=2 pl=2 pr=2 pad_value=0.0 kernel_index=1 crop=0 extra={'k': 5, 'd': 1}
```

`kernel_index` selects the `H` entry `(3, 1, 1)` or the `W` entry `(5, 2, 2)` of `(kernel, stride, padding)`.

`F.pad` on a 3-D and a 4-D tensor (`e = rank − 1 − t`):

```python
F.pad(x, (2, 0), value=1.5)   # (B, C, T):    e = 0 -> pl, pr = pad[0], pad[1]
F.pad(x, (0, 0, 3, 1))        # (B, C, T, F) with time_dim=2: e = 1 -> pl, pr = pad[2], pad[3]
```

```
kind=window time_dim=2 out_time_dim=2 k_eff=1 s=1 pl=2 pr=0 pad_value=1.5 kernel_index=None crop=0 extra={'k': 1, 'd': 1}
kind=window time_dim=2 out_time_dim=2 k_eff=1 s=1 pl=3 pr=1 pad_value=0.0 kernel_index=None crop=0 extra={'k': 1, 'd': 1}
```

Slicing — `x[..., 2:]`, `x[:, :1, 1:]`, `x[:, :, :-3]`, `x[:, 0]`:

```
kind=crop_head time_dim=2 out_time_dim=2 ... crop=2 extra={'rest_index': None}
kind=crop_head time_dim=2 out_time_dim=2 ... crop=1 extra={'rest_index': (slice(None, None, None), slice(None, 1, None), slice(None, None, None))}
kind=crop_tail time_dim=2 out_time_dim=2 ... crop=3 extra={'rest_index': None}
kind=layout    time_dim=2 out_time_dim=1 ... crop=0 extra={}
```

For `x[:, :1, 1:]` the time item `1:` becomes `crop=1` and the rest `(:, :1, :)` is kept in `rest_index` for
the builder to re-apply after the delay FIFO (`builder.py:571`). `x[:, 0]` never touches time: it is a
`LAYOUT` whose time axis moved from 2 to 1.

Elementwise — a residual `c(x) + x`, a `(1, C, 1)` bias, and a `(1, 1, T)` positional table:

```
kind=sync      time_dim=2 out_time_dim=2 ... extra={'time_inputs': [('c', 2), ('x', 2)]}
kind=pointwise time_dim=2 out_time_dim=2 ... extra={'time_inputs': [('x', 2)]}
AxisTrackingError node 'add': fails when the sequence length changes (RuntimeError: The size of tensor a (40) must match the size of tensor b (20) at non-singleton dimension 2)
```

(The positional table is already caught by the `2L` run of ch08; the `_elementwise` size-1 check at `:164-165`
is the backstop for tables that happen to broadcast.)

A GRU, a transposed conv, an upsample, and a `shape`/`view` chain:

```
kind=rnn time_dim=1 out_time_dim=1 ... extra={'outputs': [1, None], 'final_state_outputs': True, 'h0': None}
kind=convt k_eff=4 s=2 p=1 op=1
kind=upsample f=3
x          op=placeholder   target=x                      kind=pointwise extra={'placeholder': True}
getattr_1  op=call_function target=<built-in function getattr> kind=const     extra={'shape_of': 2, 'rank': 3}
getitem    op=call_function target=<built-in function getitem> kind=const     extra={'dyn_time': False}
getitem_1  op=call_function target=<built-in function getitem> kind=const     extra={'dyn_time': False}
getitem_2  op=call_function target=<built-in function getitem> kind=const     extra={'dyn_time': True}
view       op=call_method   target=view                   kind=layout    extra={'rewrite_time_size': True}
```

`B, C, T = x.shape` produces three `getitem`s on the `shape_of` constant; only the third (index 2 = time) is
`dyn_time`, and `view` may consume it.

`register_pointwise` on an unknown leaf module (`tests/test_registry.py:122-147`):

```python
class Weird(nn.Module):
    def forward(self, x): return x * 2
class Tr(fx.Tracer):
    def is_leaf_module(self, m, q): return isinstance(m, Weird)      # keep Weird as a call_module
gm = fx.GraphModule(M(), Tr().trace(M()))                            # M holds self.w = Weird()
classify_graph(gm, torch.randn(1, 2, 10))                            # -> error
register_pointwise(Weird)
classify_graph(gm, torch.randn(1, 2, 10))["w"].spec                  # -> pointwise
```

```
UnsupportedOpError node 'w': unknown module type Weird; use register_pointwise() if it is pointwise along time
MODULE_TABLE[0] = (<class '__main__.Weird'>, <function _elementwise at 0x...>)
kind=pointwise time_dim=2 out_time_dim=2 ... extra={'time_inputs': [('x', 2)]}
```

And a sample of rejections, each naming the node:

```
x[..., ::2]                        -> UnsupportedOpError: node 'getitem': strided slicing on the time axis is not supported
x[..., :5]                         -> UnsupportedOpError: node 'getitem': x[..., :c] (fixed-length prefix of the time axis) is not streamable
x[..., -5:]                        -> UnsupportedOpError: node 'getitem': x[..., -c:] (suffix of the time axis) is not streamable
x[..., 2:8]                        -> UnsupportedOpError: node 'getitem': slicing the time axis with both start and stop is not supported
x[..., 0]                          -> UnsupportedOpError: node 'getitem': integer indexing on the time axis removes it
torch.cat([x, x], -1)              -> UnsupportedOpError: node 'cat': operates along the time axis (not streamable)
torch.softmax(x, -1)               -> UnsupportedOpError: node 'softmax': operates along the time axis (not streamable)
x.mean()                           -> UnsupportedOpError: node 'mean': reduction over all dims (including time) is not streamable
x @ x.transpose(1, 2)              -> UnsupportedOpError: node 'matmul': matmul mixes the time axis of both operands
torch.cummax(x, 1)[0]              -> UnsupportedOpError: node 'cummax': unknown function cummax; use register_pointwise() if it is pointwise along time
F.pad(x, (1, 1), mode='reflect')   -> UnsupportedOpError: node 'pad': pad mode 'reflect' along the time axis is not streamable
```

## 4. Exercises

**E1.** `nn.Conv1d(1, 1, 4, padding="same")` gives `(pl, pr) = (1, 2)`. Which offline output frame `j` reads
which input frames, and why does the handler refuse `padding="same"` together with `stride=2`?

<details><summary>Answer</summary>

With `pl = 1`, output `j` reads inputs `[j − 1, j + 2]` (`a = −1, b = 2`, ch03). PyTorch's `"same"` puts the
extra pad on the right (`total − total//2`), which the handler reproduces at `registry.py:241-242`. For
`stride > 1` PyTorch itself raises (`padding='same' is not supported for strided convolutions`), so the handler
rejects it up front at `:239-240` rather than let `_check` fail later.
</details>

**E2.** `F.pad(x, (1, 2, 3, 4))` on a `(B, C, T, F)` tensor with `time_dim=1` (time on the channel axis!). What
does `_pad_spec` return?

<details><summary>Answer</summary>

`e = rank − 1 − t = 4 − 1 − 1 = 2`, and `2e + 1 = 5 ≥ len(pad) = 4`, so the time axis is not padded at all:
`pl = pr = 0` (`registry.py:344-346`), a `WINDOW` with `k = s = 1` — a no-op along time, the padding only touches
`F` and `T`'s neighbours. (It is a `WINDOW` rather than `POINTWISE` because the builder still has to re-emit the
pad with the time entries zeroed.)
</details>

**E3.** `x.cumsum(dim=1)` on `(B, C, T)` is accepted, `x.cumsum(dim=-1)` is not. Where is the decision made,
and what `Kind` does the accepted one get?

<details><summary>Answer</summary>

`"cumsum"` is in `_REDUCE_METHODS` with dim position 1 (`registry.py:795`), so its handler is `_dim_op(1)`.
`_norm_dim(1, 3) = 1 ≠ t = 2` → falls through to `_elementwise` → `POINTWISE` (one time input). With `dim=-1`,
`_norm_dim(-1, 3) = 2 == t` → `"operates along the time axis (not streamable)"` (`:648-649`).
</details>

**E4.** Predict the spec of `x[:, :, None, 5:]` on `(B, C, T)` (`None` inserts a dim). Then check.

<details><summary>Answer</summary>

`_getitem` skips `None` when counting input dims (`registry.py:548-549`): the items map to input dims
`0, 1, (new), 2`, so the time item is `5:` → `CROP_HEAD`, `crop=5`; `rest_index = (slice(None), slice(None),
None, slice(None))`; `out_time_dim` is 3 (from the shape runs: `(B, C, 1, T−5)`), `time_dim` 2.
</details>

## Next

[Chapter 10 — Analysis pass 1: `S`, `a`, `b` and the minimal hop](ch10_analysis_rf_pass.md): the specs of this
chapter are now consumed by `_pass_rf`, one receptive-field rule per `Kind`.
