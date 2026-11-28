# Chapter 9 — The op registry: per-op handlers

[← Table of contents](table_of_content.md) · 中文版：[ch09_registry_op_handlers_zh.md](ch09_registry_op_handlers_zh.md) · Next: [Chapter 10 — Analysis pass 1](ch10_analysis_rf_pass.md)

## Goal

* Understand the handler contract: given a node's `NodeCtx`, return a `TemporalSpec` describing how it behaves along time, or raise `UnsupportedOpError`.
* Read every handler family of `registry.py` in turn: elementwise, layout, window (conv / pool / pad), transposed conv, upsample, RNN, `getitem` / `getattr` / `size`, ops with a `dim`, and the forbidden tables.
* Know how `extract` dispatches by the kind of node, and how `register_pointwise` / `register_handler` extend the library.

Prerequisites: [ch02](ch02_torch_fx_primer.md) (`node.op` and `node.target`), [ch07](ch07_pipeline_and_data_structures.md) (the eleven `Kind`s and the `TemporalSpec` fields), [ch08](ch08_axis_tracking.md) (`ShapeRuns`, when `classify_graph` calls a handler, `_check`).

## 1. Concept

### 1.1 What a handler decides

The three shape runs of ch08 tell us which dim of every node is time, but that is not enough. Take `nn.Conv1d(2, 2, 3, dilation=2, padding=2)`: the shape runs only see the output length go from 20 to 40 as the input does; they cannot see that the kernel is 3, the dilation 2 and the padding 2 frames on each side — and ch03's receptive-field formulas and ch06's FIFO need exactly those numbers. They can only be read off the op itself: a module attribute (`m.kernel_size`), an argument of a functional call (`F.conv1d(x, w, stride=2)`), or an input's shape (the kernel size of `F.conv1d` comes from the weight's shape).

"Read the numbers off the op" is the handler's job (`registry/__init__.py:1-4`). A handler is a function: its input is a `NodeCtx` — the node, the already computed `NodeInfo`s of its inputs, and the results of the three shape runs (§2.1) — and its output is a `TemporalSpec`: a `Kind` plus the parameters that Kind needs (`k_eff, s, pl, pr, pad_value` for `WINDOW`, `p, op` for `CONVT`, …; ch07 §2.2). If the op cannot be streamed, the handler raises an `UnsupportedOpError` with a reason. ch08's `_check` then verifies the handler's numbers against the shape runs.

Two design principles run through the whole registry:

* **Reject by default.** A module / function / method that is not in a table is an error, even if it looks harmless — a module with no parameters and the same input and output shape might still do a `cumsum` along time inside (the comment at `registry/core.py:146-147`). If you know it is pointwise along time, opt it in with `register_pointwise` (§2.10).
* **The time axis must stay separable.** Streaming only ever sees a few frames at a time, so every handler checks that the op does not mix frames from different times: reductions, softmax, `cat`, `Linear`, `matmul`, `LayerNorm` and `GLU` are accepted only when the dim they act on is *not* time; a slice may only turn the time axis into `x[..., c:]` (drop the first `c` frames) or `x[..., :-c]` (drop the last `c` frames), i.e. ch05's `CROP_HEAD` / `CROP_TAIL`.

### 1.2 Three tables

`classify_graph` calls `registry.extract(ctx)` for every node (ch08 §2.5). `extract` (`registry/core.py:129-158`) first looks at `node.op`:

* `placeholder`, `get_attr` and `output` are handled inside `extract`: a graph input is a time-bearing `POINTWISE` (`CONST` if it has no time axis), a weight is `CONST`, and `output` is a `LAYOUT` marked with `extra["output"]`.
* `call_module` uses `reg.lookup_module`: a list of `(types, handler)` entries matched in order with `isinstance`, so subclasses hit too (the single `nn.RNNBase` entry covers `RNN`, `GRU` and `LSTM`). An entry may hold a *tuple* of types — the broad activation sweep is one entry covering 27 of them.
* `call_function` uses `reg.lookup_function`; the key is the function object itself (`torch.relu`, `operator.add`, `F.conv1d`).
* `call_method` uses `reg.lookup_method`; the key is the method name as a string (`"relu"`, `"view"`).

A miss raises "unknown …; use register_pointwise() if it is pointwise along time".

The three tables live on one `Registry` object (`registry/tables.py:42-128`), and the process-wide instance is `registry.REGISTRY`. It is filled once at import by `install_builtins` (`registry/core.py:40-45`), which calls each op module's `install(reg)` and then the forbidden lists. After import it holds 188 function, 143 method and 51 module entries (77 types), plus 11 recipes (§2.11). On top of the 188 Python-API functions there are several hundred ATen `OpOverload` entries (`registry/handlers/aten.py`, `quant.py`) for graphs from `torch.export` — one per overload, so their count follows the installed torch; see `docs/pt2e.md`.

The count of function entries is 192 rather than the 193 you get from counting the literal lists: `torch.contiguous_format` used to sit in the layout list, but it is a `memory_format` enum and not callable, so it could never be a call target.

### 1.3 The shape of a handler

Most handlers follow the same four steps:

1. Find the time-bearing input: `a, t = single_time_input(ctx)`; `a` is that input node and `t` its time dim.
2. If there is none, `return const_spec(ctx)`. For example `F.relu(self.w)` on a weight needs nothing along time.
3. Read the op's parameters and `raise ctx.err("reason")` on anything that would break streaming.
4. Return a `TemporalSpec`; the output time dim comes straight from the shape runs (`ctx.out_time_dim`).

`_conv_module` in §2.5 is the most complete example of this shape.

## 2. Where it lives in the code

`registry/` is a package, cut along the two halves of teaching it an op:

```
registry/
├── tables.py       the three handler tables + the recipe table, and the priority bands
├── core.py         install_builtins, extract, register_* / handler_for / scoped
├── handlers/       what the op does to time: NodeCtx -> TemporalSpec
│   ├── context.py    NodeCtx
│   ├── helpers.py    the spec constructors and the argument readers
│   ├── names.py      the name / type lists (data only)
│   └── window.py  resample.py  recurrent.py  pointwise.py  shape.py     one per op family
└── recipes/        how to compute it on a buffered chunk: prepared input node -> output node
    ├── emit.py       EmitCtx, and register_recipe / recipe_for / lookup_recipe
    └── builtin.py    the eleven shipped recipes (§2.11)
```

There is **no** `recurrent.py` under `recipes/`, and that gap is the point: the RNN is the one op family with no recipe (ch13 §1.2 says why). Every row of the table below sits in one of the boxes above.

| Concept | Code | Notes |
|---|---|---|
| handler context | `registry/handlers/context.py:14-88` `NodeCtx` | `in_time`, `in_shape`, `time_args`, `out_time_dim`, `arg` |
| helpers | `registry/handlers/helpers.py:17-114` `ntuple`, `norm_dim`, `tensor_rank`, `single_time_input`, `const_spec`, `forbidden`, `spatial_index`, `bind_args` | |
| elementwise | `registry/handlers/helpers.py:50-78` `elementwise_spec` | `POINTWISE` or `SYNC`; alignment checks |
| layout / view | `registry/handlers/helpers.py:81-88` `layout_spec`, `registry/handlers/shape.py:144-146` `_view` | `rewrite_time_size` |
| window ops | `registry/handlers/window.py:15-20` `window_spec`, `registry/handlers/window.py:23-48` `_conv_module`, `registry/handlers/window.py:54-97` `_conv_fn`, `registry/handlers/window.py:100-155` pool, `registry/handlers/window.py:158-193` pad | |
| transposed conv | `registry/handlers/resample.py:13-52` `convt_spec`, `_convt_module`, `_convt_fn` | rejects `output_size` |
| upsample | `registry/handlers/resample.py:55-87` `upsample_spec`, `_upsample_module`, `_interpolate_fn` | nearest, integer factor only |
| RNN | `registry/handlers/recurrent.py:14-39` `_rnn_module` | `extra["outputs"]`, `h0` |
| indexing / shape ints | `registry/handlers/shape.py:18-102` `_getitem`, `registry/handlers/shape.py:105-115` `_getattr`, `registry/handlers/shape.py:124-133` `_size`, `registry/handlers/shape.py:136-141` `_int_arith` | `_int_arith` handles the `operator.*` arithmetic in `_INT_ARITH_FNS` (`registry/handlers/names.py:20-21`) and keeps `dyn_time`, see §2.8 |
| ops with a `dim` | `registry/handlers/pointwise.py:25-52` `_dim_op`, `registry/handlers/pointwise.py:105-112` `_linear`, `registry/handlers/pointwise.py:115-136` `_matmul`, `registry/handlers/pointwise.py:251-329` norm / softmax / GLU | |
| lookups | `registry/handlers/pointwise.py:139-156` `lookup_spec`, `registry/handlers/pointwise.py:159-184` `_embedding*` / `_index_select`, `registry/handlers/pointwise.py:187-198` `_outer` | a table without time indexed by a time-bearing index; see ch18 §1.3 |
| tables | `registry/handlers/names.py` lists; each op module's `install(reg)` | |
| registry object | `registry/tables.py:42-128` `Registry`, priority bands `:23-26` | |
| extension API | `registry/core.py:76-118` `register_pointwise`, `register_handler`, `handler_for`, `scoped` | |
| dispatch | `registry/core.py:120-158` `_lookup_module`, `extract` | |
| recipes | `registry/recipes/emit.py` `EmitCtx`, `registry/recipes/builtin.py` the eleven built-ins | §2.11 |

### 2.1 `NodeCtx`

`NodeCtx` (`registry/handlers/context.py:14-88`) bundles a node with everything a handler might need: `node`, `gm` (to fetch submodules), `infos` (the `NodeInfo`s of the nodes processed so far; `classify_graph` goes in topological order, so the inputs are always there) and `runs` (this node's own `ShapeRuns`). The question a handler asks most is "does this input carry time, and in which dim?":

```python
# streamization/registry/handlers/context.py:41-48
def in_time(self, arg) -> Optional[int]:
    """Time dim of an input node's output (None if it carries no time axis)."""
    info = self.info(arg)
    if info is None or info.spec is None:
        return None
    if info.spec.extra.get("outputs") is not None:
        raise self.err(f"input '{arg.name}' is a tuple; only getitem may consume it")
    return info.spec.out_time_dim
```

If the input is not a node (a constant such as `2`), `self.info` returns `None`; if the input is a `CONST`, its `out_time_dim` is `None`. Both mean "no time". Lines 46-47 are the RNN special case: an RNN node's value is a tuple `(y, h)`, and only `getitem` may take things out of it (§2.7).

The other members:

* `ctx.in_shape(a, run)` (`registry/handlers/context.py:50-54`): the shape of input `a` in one run (`"base"`, `"longer"`, `"batch"`), read from that input's `spec.extra["runs"]` (ch08 §2.5: every node's `ShapeRuns` is stored there once it is processed).
* `ctx.arg_nodes()` / `ctx.time_args()` (`registry/handlers/context.py:56-67`): all input nodes (including ones inside lists or kwargs) / the time-bearing ones among them, as `[(node, time_dim)]`.
* `ctx.out_shape`, `ctx.out_time_dim`, `ctx.out_rank` (`registry/handlers/context.py:70-81`): the node's own output, from the shape runs; `out_rank` is `None` when the output is not a tensor.
* `ctx.arg(i, name, default)` (`registry/handlers/context.py:83-88`): "the `i`-th positional argument, or the keyword argument `name`", so both `x.sum(1)` and `x.sum(dim=1)` are read.
* `ctx.module` (`registry/handlers/context.py:28-30`): the submodule a `call_module` node's target names; `ctx.err(reason)` (`registry/handlers/context.py:32-33`): builds an `UnsupportedOpError` naming this node.

### 2.2 Helpers

The two functions behind the first two steps of §1.3:

```python
# streamization/registry/handlers/helpers.py:33-47
def single_time_input(ctx: NodeCtx):
    """Return (node, t) for the unique time-bearing input, or (None, None)."""
    ta = ctx.time_args()
    if not ta:
        return None, None
    nodes = {a.name for a, _ in ta}
    if len(nodes) > 1:
        raise ctx.err("more than one time-bearing input for a single-input op")
    return ta[0]


def const_spec(ctx: NodeCtx, **extra) -> TemporalSpec:
    spec = TemporalSpec(Kind.CONST, time_dim=None, out_time_dim=None)
    spec.extra.update(extra)
    return spec
```

`single_time_input` serves ops with a single data input (conv, pool, RNN, …): if two different inputs carry time (say a conv whose weight is itself computed from `x`), it raises. `const_spec` builds a `CONST` spec and puts its keyword arguments into `extra`, e.g. `const_spec(ctx, dyn_time=True)`.

The remaining helpers:

* `ntuple(v, n)` (`registry/handlers/helpers.py:17-22`): expands `2` or `(2,)` into `(2, 2)`, so a 2-d op's `stride=2` can also be indexed with `[ki]`.
* `norm_dim(d, rank)` (`registry/handlers/helpers.py:25-26`): turns a negative dim into a positive one, `-1` → `rank − 1`.
* `tensor_rank(shape)` (`registry/handlers/helpers.py:29-30`): the length of a shape; `None` if it is not a tensor shape.
* `forbidden(reason)` (`registry/handlers/helpers.py:91-96`): builds a handler that raises *only* when a time-bearing input exists, so `torch.split` on a weight is fine.
* `spatial_index(ctx, t, rank, nd)` (`registry/handlers/helpers.py:99-103`): conv / pool parameter tuples list only the spatial dims; `Conv2d`'s `kernel_size = (kH, kW)` covers the last 2 dims of an input `(B, C, H, W)`. When time is input dim `t`, its position in the parameter tuple is `t − (rank − nd)`, which is `TemporalSpec.kernel_index`. Time on the batch or channel dim is an error.
* `bind_args(ctx, names, defaults)` (`registry/handlers/helpers.py:106-114`): a functional call may pass arguments by position or by keyword; `bind_args` merges both into one dict following a list of parameter names. For example `F.conv1d(x, w, None, 2)` gives `{"input": x, "weight": w, "bias": None, "stride": 2, "padding": 0, "dilation": 1, "groups": 1}`.

### 2.3 `elementwise_spec`: pointwise or sync

Elementwise ops such as `relu`, `+`, `*` and `torch.where` all go through `elementwise_spec`. An elementwise op is naturally pointwise along time (output frame `j` uses only frame `j` of each input); the only thing to check is that the inputs' time axes line up:

```python
# streamization/registry/handlers/helpers.py:50-78
def elementwise_spec(ctx: NodeCtx, tensors: Optional[list] = None, check_align: bool = True) -> TemporalSpec:
    """Pointwise op over any number of (broadcasting) tensor inputs."""
    ta = ctx.time_args() if tensors is None else [(a, ctx.in_time(a)) for a in tensors if ctx.in_time(a) is not None]
    if not ta:
        return const_spec(ctx)
    out_t = ctx.out_time_dim
    out_rank = ctx.out_rank
    if out_t is None or out_rank is None:
        raise AxisTrackingError(ctx.name, "time axis lost in elementwise op")
    # every time-bearing input must sit at the same right-aligned position
    for a, t in ta:
        r = tensor_rank(ctx.in_shape(a))
        if check_align and r - t != out_rank - out_t:
            raise AxisTrackingError(ctx.name, f"input '{a.name}' time axis misaligned with output")
    # non-time tensor inputs must broadcast (size 1 / absent) along time
    for a in (ctx.arg_nodes() if (tensors is None and check_align) else [x for x in (tensors or []) if isinstance(x, Node)]):
        if ctx.in_time(a) is None:
            shp = ctx.in_shape(a)
            r = tensor_rank(shp)
            if r is None:
                continue
            pos = r - (out_rank - out_t)
            if pos >= 0 and shp[pos] != 1:
                raise UnsupportedOpError(ctx.name, f"input '{a.name}' has no time axis but varies along it (size {shp[pos]})")
    names = {a.name for a, _ in ta}
    kind = Kind.SYNC if len(names) > 1 else Kind.POINTWISE
    spec = TemporalSpec(kind, time_dim=ta[0][1], out_time_dim=out_t)
    spec.extra["time_inputs"] = [(a.name, t) for a, t in ta]
    return spec
```

First a reminder about broadcasting: PyTorch lines two shapes up from the *last* dim backwards, so when `(1, 2, T)` and `(2, T)` are added, their `T`s meet. "The same time axis" therefore means "the same distance from the last dim": for an input of rank `r` with time dim `t`, that distance is `r − t`.

* Lines 60-63: every time-bearing input's `r − t` must equal the output's `out_rank − out_t`; otherwise one input's time axis would be paired with some other dim of another input, so `AxisTrackingError`.
* Lines 65-73: a tensor input without time (a constant, a weight) must have size 1 at the time position `pos` (it broadcasts along time) or not have that dim at all (`pos < 0`). A `(1, C, 1)` bias is fine; a `(1, 1, T)` positional table gives different values by absolute frame index and must be rejected. In practice a positional table usually already fails in ch08's `2L` run because the lengths no longer match (§3.4); this is the second line of defence.
* Lines 74-78: one time-bearing input → `POINTWISE`; two or more different ones → `SYNC` (ch04: they may have different delays and must be aligned first). The same node appearing twice (`torch.cat([x, x], 1)`) counts once. `extra["time_inputs"]` records them.

The `tensors` and `check_align` parameters let other handlers reuse the function: `_linear` and friends pass only the real data input `[a]`; `_dim_op` turns the alignment check off for reductions (§2.9).

### 2.4 Layout and view

`layout_spec` (`registry/handlers/helpers.py:81-88`) handles ops such as `transpose`, `permute`, `unsqueeze` and `flatten` that only move dims around without changing values: it requires a single time-bearing input and takes the output time dim straight from the shape runs — the op may move the time axis anywhere as long as it stays a dim of its own. If the time axis is merged with another dim (`flatten(1)` turns `(B, C, T)` into `(B, C·T)`), the shape runs still see exactly one varying dim and `layout_spec` cannot tell; ch08's `_check` catches it because the output length is not `L` (ch07 exercise E4).

`_view` (`registry/handlers/shape.py:187-193`) is `layout_spec` plus `extra["rewrite_time_size"] = True`. The reason: the `T` in `x.view(B, C, T)` is usually an int taken from `x.shape` offline, or even a hard-coded constant; in streaming every call has a different length, so the builder replaces the time entry of the shape with this call's actual length `x.size(t)` (`builder.py:208-220`, ch12 §1.5).

One reshape is not a layout op: one that merges the time axis with the dims just *inside* it, `(…, T, s) → (…, T·s)`. Row-major, input frame `j`'s `s` elements become output frames `j·s … j·s+s−1`, so the length is multiplied by `s` and output frame `o` depends on input frame `o // s` — the nearest-upsample rule. `time_merge_factor` (`registry/handlers/shape.py:151-171`) recognises it (the dims outside time must keep their product, and so must the dims after the merged block), and `_view` / `_flatten` then return a `Kind.UPSAMPLE` spec with `f = s` and the `interleave` recipe, which re-emits the reshape with the time entry set to the chunk's length times `s`. Merging time with the dims *outside* it (`flatten(1)` of `(B, C, T)`) is still an error. This is the interleave of a transposed conv rewritten to sub-pixel form (`streamization/rewrite.py`, `docs/pt2e.md`).

### 2.5 Window ops

Conv, pool and pad are all `WINDOW`, and all end in `window_spec`:

```python
# streamization/registry/handlers/window.py:15-20
def window_spec(ctx, t, k, s, d, pl, pr, pad_value, ki, recipe_args) -> TemporalSpec:
    spec = TemporalSpec(Kind.WINDOW, time_dim=t, k_eff=d * (k - 1) + 1, s=s, pl=pl, pr=pr,
                        pad_value=pad_value, kernel_index=ki, out_time_dim=ctx.out_time_dim, recipe_args=recipe_args)
    spec.extra["k"] = k
    spec.extra["d"] = d
    return spec
```

`k_eff = d(k−1)+1` is the kernel length after dilation (ch03); the raw `k` and `d` stay in `extra` for debugging. The handler for `nn.Conv1d` / `nn.Conv2d` walks through the full shape of §1.3:

```python
# streamization/registry/handlers/window.py:23-48
def _conv_module(nd: int):
    def h(ctx: NodeCtx) -> TemporalSpec:
        a, t = single_time_input(ctx)
        if a is None:
            return const_spec(ctx)
        m = ctx.module
        rank = tensor_rank(ctx.in_shape(a))
        ki = spatial_index(ctx, t, rank, nd)
        if m.padding_mode != "zeros":
            raise ctx.err(f"padding_mode='{m.padding_mode}' not supported (only zeros)")
        k = m.kernel_size[ki]
        s = m.stride[ki]
        d = m.dilation[ki]
        if isinstance(m.padding, str):
            if m.padding == "valid":
                pl = pr = 0
            else:  # same
                if s != 1:
                    raise ctx.err("padding='same' with stride != 1")
                total = d * (k - 1)
                pl, pr = total // 2, total - total // 2
        else:
            pl = pr = m.padding[ki]
        return window_spec(ctx, t, k, s, d, pl, pr, 0.0, ki,
                            {"type": "conv_module", "nd": nd, "target": ctx.node.target})
    return h
```

* `_conv_module(nd)` is a factory; `nd = 1` and `2` each produce one handler (`registry/handlers/window.py:227-228`).
* Lines 25-27: steps 1 and 2 of the shape.
* Lines 29-30: `ki` is the position of time within the `kernel_size`, `stride`, … tuples (§2.2 `spatial_index`). Always 0 for `Conv1d`; for `Conv2d` it is 0 when time is `H` and 1 when it is `W`.
* Lines 31-32: with `padding_mode` `reflect`, `replicate` or `circular` the padding is taken from other frames of the sequence rather than a fixed constant; ch06's FIFO can only start with the constant `pad_value`, so these are rejected.
* Lines 36-43: `padding="valid"` means no padding; `padding="same"` is split PyTorch's way: `d(k−1)` in total, `total // 2` on the left and the rest on the right, so an even `k` puts one extra frame on the right. The stride check at `registry/handlers/window.py:40-41` is exercise E1.
* Line 45: integer padding is the same on both sides.
* Lines 46-47: a conv's `pad_value` is 0; `recipe_args` records how the emit stage will re-emit the op later (ch07 §2.2, §2.11 below).

The other window handlers differ only in where the numbers come from:

* `_conv_fn(nd)` (`registry/handlers/window.py:54-83`): `F.conv1d` / `F.conv2d`. The arguments are read with `bind_args`; the kernel size must come from the weight's shape (`wshape[2 + ki]`, the weight being `(C_out, C_in, kH, kW)`), so the weight must be a node of the graph (`get_attr`), otherwise its shape is unknown.
* `_pool_params` (`registry/handlers/window.py:100-111`): a pool's `stride=None` means "equal to the kernel". `ceil_mode=True` is not supported in v1: whether the last, incomplete window produces an output depends on the total length, which only the flush knows, and no recipe implements that rule yet. `AvgPool(count_include_pad=False)` with time padding is not supported either: the edge windows' divisor differs from the interior's (ch18 E2 rewrites it with supported ops).
* `_pool_module` / `_pool_fn` (`registry/handlers/window.py:114-155`): max pooling gets `pad_value = -inf` (`registry/handlers/window.py:111`, `registry/handlers/window.py:111`). ch06's FIFO fills its first `pl` frames with `pad_value`; max must ignore them, so they must hold max's identity element `-inf`, not 0.
* `_pad_spec` (`registry/handlers/window.py:158-175`): `F.pad`'s pad tuple lists dims from the *last* one backwards: `(last left, last right, second-to-last left, second-to-last right, …)`. The time axis is `e = rank − 1 − t` dims from the last, so its pair is `pad[2e], pad[2e+1]` (`registry/handlers/window.py:160-163`; a tuple that is too short means no time padding). Padding amounts that are nodes (dynamic), a non-`constant` mode along time, and negative padding (really a crop) are rejected. Of the modes, a circular left pad is reported as not streamable (it copies the last frames of the sequence), the others as not supported in v1. The result is a `WINDOW` with `k = s = 1` whose `pad_value` is the pad value.

### 2.6 Transposed conv and upsample

`convt_spec` (`registry/handlers/resample.py:13-18`) stores `k_eff, s, p, op`, the four transposed-conv parameters of ch05. `_convt_module` rejects an explicit `output_size` at the call (`registry/handlers/resample.py:27-28`): it makes the output length depend on the caller rather than on the input length. `_convt_fn` (`registry/handlers/resample.py:39-52`) is the functional version.

`upsample_spec` (`registry/handlers/resample.py:55-67`) accepts only: `mode` `"nearest"` or `"nearest-exact"`, a positive-integer `scale_factor` along time, and no `size`. Then output frame `j` is simply a copy of input frame `⌊j/f⌋`, which is ch05's `UPSAMPLE` rule. A linear-interpolation output frame blends two neighbouring input frames; it is on the README's TODO list (`README.md:327`).

### 2.7 RNN

```python
# streamization/registry/handlers/recurrent.py:14-41
def _rnn_module(ctx: NodeCtx) -> TemporalSpec:
    a, t = single_time_input(ctx)
    if a is None:
        return const_spec(ctx)
    m = ctx.module
    rank = tensor_rank(ctx.in_shape(a))
    if ctx.info(a).spec.extra.get("folded"):
        return _framewise_rnn(ctx, m, t, rank)
    if m.bidirectional:
        raise ctx.err("bidirectional RNN is not streamable")
    expected_t = (1 if m.batch_first else 0) if rank == 3 else 0
    if t != expected_t:
        raise ctx.err(f"RNN expects time axis {expected_t} (batch_first={m.batch_first}), got {t}")
    h0 = ctx.arg(1, "hx", None)
    h0_attr = None
    if h0 is not None:
        leaves, _ = tree_flatten(h0)
        for l in leaves:
            if not (isinstance(l, Node) and l.op == "get_attr"):
                raise ctx.err("RNN initial state must be None or a constant attribute")
        h0_attr = h0
    is_lstm = isinstance(m, nn.LSTM)
    spec = TemporalSpec(Kind.RNN, time_dim=t, batch_first=m.batch_first, out_time_dim=t,
                        recipe_args={"type": "rnn", "target": ctx.node.target, "lstm": is_lstm})
    spec.extra["outputs"] = [t, (None, None) if is_lstm else None]
    spec.extra["final_state_outputs"] = True
    spec.extra["h0"] = h0_attr
    return spec
```

* Lines 20-21: an input whose time axis is folded into the batch dim (`(B·T, F, C)`, the intra-frame path of a dual-path RNN; handlers/shape.py `_fold_spec`) goes to `_framewise_rnn` (`:44-57`). There every row is one frame and the recurrence runs over another axis, so the RNN is pointwise in time -- a `POINTWISE` spec with no state, bidirectional or not -- provided the folded dim is the RNN's *batch* dim and there is no `hx`.
* Lines 22-23: the backward half of a bidirectional RNN runs from the last frame of the sequence backwards, which streaming does not have; rejected.
* Lines 24-26: PyTorch's RNNs fix where time is: a 3-d input is `(B, T, C)` with `batch_first=True` and `(T, B, C)` otherwise; a 2-d input (no batch) is `(T, C)`. The time axis found in ch08 must be exactly there.
* Lines 27-34: the initial state `h0` (the second argument, `hx`) may only be `None` or a constant attribute of the model (a `get_attr` node); the analysis fetches its value as the initial value of the streaming state (ch10).
* Lines 38-40: an RNN node's value is a tuple `(y, h)` (`(y, (h, c))` for an LSTM), so the spec records each element's time dim in `extra["outputs"]`: `[t, None]` for a GRU (`h` has no time axis), `[t, (None, None)]` for an LSTM. `final_state_outputs` marks the time-less elements of the tuple as "final state".

The tuple itself may not be used by other ops (`in_time`, `registry/handlers/context.py:46-47`). `y, h = gru(x)` is traced into two `getitem` nodes, handled by the first branch of `_getitem` (§2.8): `y` becomes a `LAYOUT` and `h` a `CONST` marked `final_state`, which ch08 §1.4's rule lets only the graph `output` use.

### 2.8 `getitem`, `getattr`, `size` and ints

`operator.getitem` (that is, `a[i]`) has three uses in a graph, and `_getitem` (`registry/handlers/shape.py:18-102`) tries them in three branches:

1. **Taking from a tuple** (`registry/handlers/shape.py:25-38`): the input's spec has `extra["outputs"]` (an RNN). The index must be an int; a time-bearing element → `LAYOUT`; `None` (`h`) → a `CONST` marked `final_state`; an LSTM's `(h, c)` → a `CONST` that still carries `outputs`, to be indexed once more.
2. **Taking from a shape** (`registry/handlers/shape.py:40-45`): `B, C, T = x.shape` is traced into one `getattr(x, "shape")` node plus three `getitem`s. `_getattr` (`registry/handlers/shape.py:105-115`) marks `x.shape` as a `CONST` and records `shape_of` (which entry is time) and `rank` in `extra`; a `getitem` that takes the time entry is marked `dyn_time=True` (ch08 §1.4's dynamic length).
3. **Indexing a tensor** (`registry/handlers/shape.py:47-102`): first `Ellipsis` (`...`) is expanded into the right number of `:`, then the entry that lands on the time axis is found (`registry/handlers/shape.py:66-75`; `None` inserts a new dim that matches no input dim, so it is skipped), and the other entries are kept in `rest_index` (`registry/handlers/shape.py:76-79`). The time entry then decides:

```python
# streamization/registry/handlers/shape.py:80-102
if isinstance(time_item, int):
    raise ctx.err("integer indexing on the time axis removes it")
if not isinstance(time_item, slice):
    raise ctx.err("unsupported index on the time axis")
st, sp, step = time_item.start, time_item.stop, time_item.step
if any(isinstance(v, Node) for v in (st, sp, step)):
    raise ctx.err("slicing the time axis with a dynamic (data-dependent) bound is not streamable")
if step not in (None, 1):
    raise ctx.err("strided slicing on the time axis is not supported")
out_t = ctx.out_time_dim
if st in (None, 0) and sp is None:
    if out_t is None:
        raise AxisTrackingError(ctx.name, "time axis lost in getitem")
    return TemporalSpec(Kind.LAYOUT, time_dim=t, out_time_dim=out_t)
if st is not None and st != 0 and sp is None:
    if st < 0:
        raise ctx.err("x[..., -c:] (suffix of the time axis) is not streamable")
    return TemporalSpec(Kind.CROP_HEAD, time_dim=t, crop=st, out_time_dim=out_t, extra={"rest_index": rest_index})
if st in (None, 0) and sp is not None:
    if sp >= 0:
        raise ctx.err("x[..., :c] (fixed-length prefix of the time axis) is not streamable")
    return TemporalSpec(Kind.CROP_TAIL, time_dim=t, crop=-sp, out_time_dim=out_t, extra={"rest_index": rest_index})
raise ctx.err("slicing the time axis with both start and stop is not supported")
```

When the time entry is `:` (e.g. `x[:, 0]`, where `0` lands on the channel dim) the time axis survives, possibly at another position → `LAYOUT`. `x[..., c:]` drops the first `c` frames → `CROP_HEAD`; `x[..., :-c]` drops the last `c` frames → `CROP_TAIL`. Every other form depends on the total length or removes the time axis, so it is rejected: `x[..., :c]` keeps only the first `c` frames (a fixed output length that does not grow with the input), `x[..., -c:]` keeps the last `c` (which ones is known only when the sequence ends), `x[..., ::2]` skips frames, and `x[..., 0]` removes the time axis altogether. `rest_index` is the index on the non-time dims (the `(:, :1, :)` of `x[:, :1, 1:]`); the builder applies it after dealing with time (`builder.py:491-495`). Slices whose bounds are nodes (`x[..., :x.size(-1)//2]`) and tensor / boolean indices are rejected too (`registry/handlers/shape.py:52-56`, `registry/handlers/shape.py:84-85`).

`_getattr` (`registry/handlers/shape.py:105-115`) also treats `.T` / `.mT` as layout and `.dtype` / `.device` / `.ndim` as plain constants, and rejects any other attribute. `_size` (`registry/handlers/shape.py:124-133`) is the method version: `x.size()` carries `shape_of` like `x.shape`, and `x.size(d)` carries `dyn_time` when `d` is the time dim. `_numel_method` (`registry/handlers/shape.py:262-264`) carries `dyn_time` too, since the element count includes the time length.

What about further arithmetic on the int (`T // 2`)? `operator.add`, `sub`, `mul`, `truediv`, `floordiv`, `pow`, `neg` and `mod` act on tensors and on Python ints alike, so they are listed in `_INT_ARITH_FNS` (`registry/handlers/names.py:20-21`) and mapped to `_int_arith` (`registry/handlers/shape.py:136-141`, registered at `registry/handlers/shape.py:274-275`). When the result is a tensor (`ctx.out_rank` is not `None`), `_int_arith` simply calls `elementwise_spec`; when the result is an int, it returns a `CONST` whose `dyn_time` is true if any input carries `dyn_time`. So `T // 2` is still a time length: ch08's rule lets it flow into further int arithmetic (`axis.py:327`) or `view`, but rejects `x * (x.size(-1) // 2)` just like `x * x.size(-1)` (§3.5). `C // 2` gets `dyn_time = False` and stays a plain int. The `torch.*` functions (`torch.add`, `torch.mul`, …) stay on `elementwise_spec`, since they only accept tensors.

### 2.9 Ops with a `dim`

```python
# streamization/registry/handlers/pointwise.py:25-52
def _dim_op(dim_pos: int, allow_none: bool = False, dim_name: str = "dim", is_cat: bool = False, default_dim=None):
    """`default_dim` is the op's own default when the argument is omitted (ATen `glu` / `cat`)."""
    def h(ctx: NodeCtx) -> TemporalSpec:
        if is_cat:
            tensors = list(ctx.node.args[0]) if len(ctx.node.args) > 0 else list(ctx.node.kwargs["tensors"])
            ta = [(x, ctx.in_time(x)) for x in tensors if isinstance(x, Node) and ctx.in_time(x) is not None]
        else:
            tensors = None
            ta = ctx.time_args()
        if not ta:
            return const_spec(ctx)
        a, t = ta[0]
        rank = tensor_rank(ctx.in_shape(a))
        d = ctx.arg(dim_pos, dim_name, default_dim)
        if isinstance(d, (tuple, list)) and len(d) == 0:
            d = None                    # an empty dim list reduces over every dim
        if d is None:
            if allow_none:
                return elementwise_spec(ctx, tensors, check_align=is_cat)
            raise ctx.err("reduction over all dims (including time) is not streamable")
        dims = d if isinstance(d, (tuple, list)) else (d,)
        for dd in dims:
            if isinstance(dd, Node):
                raise ctx.err("dynamic dim argument")
            if norm_dim(dd, rank) == t:
                raise ctx.err("operates along the time axis (not streamable)")
        return elementwise_spec(ctx, tensors, check_align=is_cat)
    return h
```

`_dim_op` is the factory shared by reductions, softmax, `cumprod`, `flip`, `cat` and `stack`. `dim_pos` is the index of `dim` among the positional arguments: the node arguments of both `x.sum(1)` and `torch.sum(x, 1)` are `(x, 1)`, so it is 1; for `torch.roll(x, 3, 1)` it is 2. The lists `_REDUCE_FNS` / `_REDUCE_METHODS` (`registry/handlers/names.py:48-59`) record each op's `dim_pos`.

* No `dim` (`x.mean()`), or an empty dim list (`torch.amax(x, dim=())`, which is how a torch.export graph writes "every dim") → for a reduction that means all dims, time included; rejected. (No caller passes `allow_none=True` at present.) `default_dim` is for the ops whose `dim` has a default of its own when omitted — the ATen `glu` (`-1`) and `cat` (`0`).
* Any dim that normalises to the time dim → "operates along the time axis".
* Otherwise hand over to `elementwise_spec`. The inputs of `cat` / `stack` must pair up frame by frame, so they get the alignment check (`check_align=is_cat`); reductions do not, because removing a dim can change how far time is from the last dim: `x.mean(3)` on `(B, C, T, F)` gives `(B, C, T)`, and time's `r − t` goes from 2 to 1 (§3.6).

The other handlers with dim restrictions:

* `_linear` (`registry/handlers/pointwise.py:105-112`): `Linear` acts on the last dim, so time on the last dim is rejected — that would mix all frames into one vector.
* `_matmul` (`registry/handlers/pointwise.py:115-136`): when both operands carry time, it must be a batch dim of both (not one of the two matrix dims) and aligned; when only one does, time must not be the summed-over dim (the last dim of `x`, the second-to-last of `y`).
* `_batchnorm` (`registry/handlers/pointwise.py:251-254`): training mode uses statistics of the current batch (all frames included), rejected; eval mode is an elementwise affine map.
* `_layernorm_module` / `_layernorm_fn` (`registry/handlers/pointwise.py:269-289`): normalisation covers the last `len(normalized_shape)` dims; rejected if time is among them.
* `_softmax_module`, `_glu_module` (`registry/handlers/pointwise.py:311-329`): rejected when `dim` is time.

### 2.10 Tables, dispatch, extension

```python
# streamization/registry/core.py:129-158
def extract(ctx: NodeCtx, reg: Registry = None) -> TemporalSpec:
    reg = REGISTRY if reg is None else reg
    n = ctx.node
    if n.op == "placeholder":
        t = ctx.runs.time_dim
        if t is None:
            return const_spec(ctx)
        return TemporalSpec(Kind.POINTWISE, time_dim=t, out_time_dim=t, extra={"placeholder": True})
    if n.op == "get_attr":
        return const_spec(ctx)
    if n.op == "output":
        return _output(ctx)
    if n.op == "call_module":
        m = ctx.module
        h = reg.lookup_module(m)
        if h is None:
            # leaf module with no parameters and identical in/out shape is NOT assumed pointwise
            raise ctx.err(f"unknown module type {type(m).__name__}; use register_pointwise() if it is pointwise along time")
        return h(ctx)
    if n.op == "call_function":
        h = reg.lookup_function(n.target)
        if h is None:
            raise ctx.err(f"unknown function {getattr(n.target, '__name__', n.target)}; use register_pointwise() if it is pointwise along time")
        return h(ctx)
    if n.op == "call_method":
        h = reg.lookup_method(n.target)
        if h is None:
            raise ctx.err(f"unknown method '{n.target}'; use register_pointwise() if it is pointwise along time")
        return h(ctx)
    raise ctx.err(f"unknown op {n.op}")
```

This is the dispatch of §1.2, reading through a `Registry` rather than three module-level dicts. `reg` defaults to the process-wide `REGISTRY`; the parameter is there so a caller can dispatch against a registry of its own.

**Precedence is declared, not positional.** Every registration names a priority band (`registry/tables.py:23-26`), and both the dicts and the module list resolve by band:

| band | who | why |
|---|---|---|
| `P_USER` (10) | `register_pointwise` / `register_handler` | a user entry beats everything shipped |
| `P_FORBIDDEN` (20) | the explicit rejections | so they beat a generic handler for the same type |
| `P_BUILTIN` (30) | the shipped per-op handlers | |
| `P_FALLBACK` (40) | the broad name sweeps (`_UNARY_FNS` …, the activation tuple) | so a specific handler always wins |

The bands matter because the two kinds of table have opposite conventions — the dicts are last-write-wins, the module list is first-match-wins — and both used to depend on the order the registrations happened to run in. `torch.reshape` is the case to remember: it is swept up by the layout list *and* registered as `view`, and `view` must win because it sets `extra["rewrite_time_size"]` (ch12 §1.5). Under bands it wins whichever install runs first, and a test pins that.

Inside a band, a later module registration wins, which is what makes re-registering a corrected handler override the first one. `reg.module` also *replaces* an entry with the same types and band rather than shadowing it, so registering twice no longer leaves two entries behind.

```python
# streamization/registry/core.py:76-85
def register_pointwise(target, *, priority: int = P_USER):
    """Declare a function / method name / module type pointwise along time.

    Accepts a tuple of module types too. Returns `target`, so it also works as a decorator:

        @register_pointwise
        class Swish(nn.Module): ...
    """
    _register(REGISTRY, target, elementwise_spec, priority)
    return target
```

`_register` (`registry/core.py:56-68`) files the target under the table its type calls for: a string → method, an `nn.Module` subclass *or a tuple of them* → module, anything else → function. `register_handler(target, handler)` (`registry/handlers/context.py:70-72`) and its decorator form `handler_for(target)` (`registry/handlers/context.py:75-84`) register a handler you wrote yourself in the same way; ch18's "adding an op" uses them.

All of these mutate the process-wide registry, so they affect every later `streamize` call. `scoped()` (`registry/core.py:105-118`) undoes every registration made inside it, including on an exception:

```python
with scoped():
    register_pointwise(Swish)
    res = streamize(gm, x)
# Swish is unknown again here
```

### 2.11 The other half: recipes

So far a handler's `TemporalSpec` answers one question: **what this op does to the time axis**
— `Kind.WINDOW`, `k_eff = 3`, `s = 2`, `pl = 1`. Those numbers are enough for chapters 10 and
11 to work out the receptive field, the frames per call and the state sizes. That is all
arithmetic.

Producing actual output needs more. `k_eff = 3` does not tell anyone **which conv to call**.
So the handler also leaves a note on the spec — the last line of the code in §2.5:

```python
{"type": "conv_module", "nd": nd, "target": ctx.node.target}
```

`"target"` says which submodule of the original graph, `"nd"` says 1-d or 2-d, and `"type"`
says **who should read this note**. The half that reads it is a **recipe**.

#### The note is a table lookup too

Recipes live in the same `Registry` as the handlers (§2.10), keyed by
`(Kind, the note's "type")`. There are eleven built in, all in `registry/recipes/builtin.py`:

| Kind | `"type"` |
|---|---|
| `WINDOW` | `conv_module`, `conv_fn`, `pool_module`, `pool_fn`, `pad`, `unfold` |
| `CONVT` | `convt_module`, `convt_fn` |
| `UPSAMPLE` | `upsample_module`, `interpolate_fn`, `interleave` |

So teaching the library a new op is two things, and both are registrations: a handler saying
what it does to time, and a recipe saying how to compute it. Neither needs a library edit.

#### A recipe answers one question

The builder prepares the stretch of input this call has to compute before it calls the
recipe. For a WINDOW op that preparation is joining the frames left in the FIFO onto the new
chunk and padding it out if it is short (ch12 §1.6). All this section needs is the result:
**a recipe receives an already-prepared input and returns the computed output**.

A recipe is handed an object, `ec` by convention. It is the same role as §2.1's `NodeCtx`, one
stage later:

| | `NodeCtx` (§2.1) | `EmitCtx` |
|---|---|---|
| stage | `classify_graph`: classify each node | `build_graphs`: build the streaming graph |
| handed to | a handler | a recipe |
| answers | what this op does to the time axis | how this prepared input is computed |
| produces | a `TemporalSpec` | a node in the new graph |

Both are **deliberately narrow interfaces**: `NodeCtx` decides what a handler may ask,
`EmitCtx` decides what a recipe may do. If a recipe were handed the builder itself, anyone
registering an op would first have to understand the builder's internal state — and "no
library edit" would stop meaning much.

The example below uses three of `ec`'s members:

| member | what it is |
|---|---|
| `ec.x` | the prepared input, as **a node in the new graph** |
| `ec.recipe_args` | the note the handler left -- the `spec.recipe_args` dict |
| `ec.call_function(f, args)` | make a node in the new graph that calls `f`, and return that node |

An op that averages the last `k` frames can have a recipe this short:

```python
@recipe_for(Kind.WINDOW, "causal_avg")
def causal_avg_emit(ec):
    return ec.call_function(F.avg_pool1d, (ec.x, ec.recipe_args["k"], 1))
```

`recipe_for(kind, type)` is the registration decorator, the same pattern as §2.10's
`handler_for`. Note that nothing pads here: the `pl` frames of history are already in `ec.x`,
and supplying them is exactly what streaming replaces.

#### Why the split is this narrow

A recipe cannot see the state, cannot see the lengths, and does not know whether the graph
being built is the forward one or the flush one. That is deliberate: the builder has dealt
with all of it on either side of the call, and the recipe only answers "how is this stretch
computed". It is why one recipe serves both graphs (ch12 §1.9).

What else `ec` carries, and why a conv cannot simply call the original module but has to be
wrapped first, is ch12 §1.7.

#### Two exceptions

* **A CONVT recipe returns more than a node.** A transposed conv's bias has to be added
  *after* the overlap-add, so the recipe hands the bias back to the builder separately
  (ch13 §1.3).
* **RNN has no recipe.** Its emit step assembles the hidden state itself and handles the
  empty-chunk case, and none of that is the kind of thing a different note could swap out
  (ch13 §1.2).

## 3. Worked examples

The snippets below run in order in one Python session (from the repo root).

### 3.1 Setup

```python
import sys, dataclasses
sys.path.insert(0, "tests")
import torch, torch.nn as nn, torch.nn.functional as F, torch.fx as fx
from helpers import classify, spec_of
from streamization import registry
from streamization.registry import scoped
from streamization.axis import classify_graph
from streamization.errors import UnsupportedOpError, AxisTrackingError

class Seq(nn.Module):                 # same as tests/test_registry.py:11-18
    def __init__(self, *mods):
        super().__init__()
        self.body = nn.Sequential(*mods)
    def forward(self, x):
        return self.body(x)

class Fn(nn.Module):                  # wrap a lambda into a traceable module
    def __init__(self, f):
        super().__init__()
        self.f = f
    def forward(self, x):
        return self.f(x)

def show(s):                          # print the Kind, the time dims and every non-default field
    out = [s.kind.value, f"time_dim={s.time_dim}", f"out_time_dim={s.out_time_dim}"]
    for fd in dataclasses.fields(s):
        v = getattr(s, fd.name)
        if fd.name not in ("kind", "time_dim", "out_time_dim", "recipe_args", "extra") and v != fd.default:
            out.append(f"{fd.name}={v}")
    extra = {k: v for k, v in s.extra.items() if k != "runs"}
    if extra:
        out.append(f"extra={extra}")
    print(" ".join(out))

def last(f, x, time_dim=-1):          # spec of the last op of Fn(f) (the input of output)
    gm, infos = classify(Fn(f), x, time_dim)
    out = list(gm.graph.nodes)[-1]
    return infos[out.args[0].name].spec

def attempt(label, f, x, time_dim=-1):
    try:
        last(f, x, time_dim)
        print(f"{label:28} -> ok")
    except (UnsupportedOpError, AxisTrackingError) as e:
        print(f"{label:28} -> {type(e).__name__}: {e}")
```

* `classify(module, x, time_dim)` (`tests/helpers.py:8-10`) runs `fx.symbolic_trace` and then `classify_graph`, returning `(gm, infos)`; `spec_of(infos, name)` is just `infos[name].spec`.
* `Seq` puts the modules into an `nn.Sequential` called `body`, so the first layer's node is `body_0` (ch02: node names come from the module path).
* `Fn` lets us try an op by writing `lambda x: x[..., 2:]`; `symbolic_trace` traces into the lambda. `last` returns that op's spec, and `attempt` prints success or the error message.
* `show` prints only the fields that differ from `TemporalSpec`'s defaults, and skips the `extra["runs"]` stored by ch08.

### 3.2 Window ops

```python
_, infos = classify(Seq(nn.Conv1d(2, 2, 3, dilation=2, padding=2)), torch.randn(1, 2, 20)); show(spec_of(infos, "body_0"))
_, infos = classify(Seq(nn.Conv1d(1, 1, 4, padding="same")), torch.randn(1, 1, 30)); show(spec_of(infos, "body_0"))
_, infos = classify(Seq(nn.MaxPool1d(3, stride=2, padding=1)), torch.randn(1, 2, 30)); show(spec_of(infos, "body_0"))
```

```
window time_dim=2 out_time_dim=2 k_eff=5 pl=2 pr=2 kernel_index=0 extra={'k': 3, 'd': 2}
window time_dim=2 out_time_dim=2 k_eff=4 pl=1 pr=2 kernel_index=0 extra={'k': 4, 'd': 1}
window time_dim=2 out_time_dim=2 k_eff=3 s=2 pl=1 pr=1 pad_value=-inf kernel_index=0 extra={'k': 3, 'd': 1}
```

`k=3, d=2` gives `k_eff = 2·2+1 = 5`; `padding="same"` with `k=4` splits `total = 3` into 1 on the left and 2 on the right; max pooling has `pad_value` `-inf`. (`s=1` is the default, so the first two lines do not print it. While running the second conv PyTorch prints a `UserWarning` about `padding="same"` with an even kernel on stderr; it is unrelated to this chapter and can be ignored.)

The same `Conv2d` with time first on `H`, then on `W`:

```python
m = nn.Conv2d(1, 2, (3, 5), stride=(1, 2), padding=(1, 2))
_, infos = classify(Seq(m), torch.randn(1, 1, 20, 16), time_dim=2); show(spec_of(infos, "body_0"))
_, infos = classify(Seq(m), torch.randn(1, 1, 16, 20), time_dim=3); show(spec_of(infos, "body_0"))
```

```
window time_dim=2 out_time_dim=2 k_eff=3 pl=1 pr=1 kernel_index=0 extra={'k': 3, 'd': 1}
window time_dim=3 out_time_dim=3 k_eff=5 s=2 pl=2 pr=2 kernel_index=1 extra={'k': 5, 'd': 1}
```

`kernel_index` picks the `H` entries `(3, 1, 1)` or the `W` entries `(5, 2, 2)` out of `(kernel, stride, padding)`.

`F.pad` on a 3-d and a 4-d tensor (`e = rank − 1 − t`):

```python
show(last(lambda x: F.pad(x, (2, 0), value=1.5), torch.randn(1, 2, 20)))            # e = 0: time's pad is pad[0], pad[1]
show(last(lambda x: F.pad(x, (0, 0, 3, 1)), torch.randn(1, 2, 20, 5), time_dim=2))  # e = 1: time's pad is pad[2], pad[3]
```

```
window time_dim=2 out_time_dim=2 pl=2 pad_value=1.5 extra={'k': 1, 'd': 1}
window time_dim=2 out_time_dim=2 pl=3 pr=1 extra={'k': 1, 'd': 1}
```

Both are `WINDOW`s with `k = s = 1` (`k_eff=1` is the default and not printed). `F.pad` has no `kernel_index`: its pad tuple is located through `e`, not through a spatial index.

### 3.3 Slices

```python
x = torch.randn(1, 2, 20)
show(last(lambda x: x[..., 2:], x))
show(last(lambda x: x[:, :1, 1:], x))
show(last(lambda x: x[:, :, :-3], x))
show(last(lambda x: x[:, 0], x))
```

```
crop_head time_dim=2 out_time_dim=2 crop=2 extra={'rest_index': None}
crop_head time_dim=2 out_time_dim=2 crop=1 extra={'rest_index': (slice(None, None, None), slice(None, 1, None), slice(None, None, None))}
crop_tail time_dim=2 out_time_dim=2 crop=3 extra={'rest_index': None}
layout time_dim=2 out_time_dim=1
```

In `x[:, :1, 1:]` the time entry `1:` becomes `crop=1` and the rest `(:, :1, :)` stays in `rest_index`. `x[:, 0]` does not touch the time entry at all: it is a `LAYOUT` that moves time from dim 2 to dim 1.

### 3.4 Elementwise

A residual `c(x) + x`, a `(1, C, 1)` bias and a `(1, 1, T)` positional table:

```python
class Res(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(2, 2, 3, padding=1)
    def forward(self, x):
        return self.c(x) + x

_, infos = classify(Res(), x); show(spec_of(infos, "add"))
show(last(lambda x: x + torch.ones(1, 2, 1), x))
attempt("x + torch.randn(1, 1, 20)", lambda x: x + torch.randn(1, 1, 20), x)
```

```
sync time_dim=2 out_time_dim=2 extra={'time_inputs': [('c', 2), ('x', 2)]}
pointwise time_dim=2 out_time_dim=2 extra={'time_inputs': [('x', 2)]}
x + torch.randn(1, 1, 20)    -> AxisTrackingError: node 'add': fails when the sequence length changes (RuntimeError: The size of tensor a (40) must match the size of tensor b (20) at non-singleton dimension 2)
```

`c(x) + x` has two different time-bearing inputs, so it is `SYNC`. The `torch.ones(1, 2, 1)` inside the lambda is computed during tracing and becomes a constant of the graph (`get_attr`); its size at the time position is 1, so the op is `POINTWISE`. The positional table already fails in ch08's `2L` run and never reaches `registry/handlers/helpers.py:72-73` of `elementwise_spec`.

### 3.5 RNN, transposed conv, upsample and shape ints

```python
class G(nn.Module):
    def __init__(self):
        super().__init__()
        self.g = nn.GRU(4, 8, batch_first=True)
    def forward(self, x):
        y, h = self.g(x)
        return y, h

_, infos = classify(G(), torch.randn(1, 20, 4), time_dim=1)
for n in ("g", "getitem", "getitem_1"):
    print(n, end=": "); show(infos[n].spec)
_, infos = classify(Seq(nn.ConvTranspose1d(2, 2, 4, stride=2, padding=1, output_padding=1)), x); show(spec_of(infos, "body_0"))
_, infos = classify(Seq(nn.Upsample(scale_factor=3)), x); show(spec_of(infos, "body_0"))
```

```
g: rnn time_dim=1 out_time_dim=1 batch_first=True extra={'outputs': [1, None], 'final_state_outputs': True, 'h0': None}
getitem: layout time_dim=1 out_time_dim=1
getitem_1: const time_dim=None out_time_dim=None extra={'final_state': True}
convt time_dim=2 out_time_dim=2 k_eff=4 s=2 p=1 op=1 kernel_index=0 extra={'k': 4, 'd': 1}
upsample time_dim=2 out_time_dim=2 f=3 kernel_index=0
```

`y, h = self.g(x)` is traced into `getitem` (`y`, a `LAYOUT` with time on dim 1) and `getitem_1` (`h`, a `CONST` marked `final_state`). Here `h` is returned directly to `output`, which ch08's rule allows.

`B, C, T = x.shape` and `view`:

```python
class V(nn.Module):
    def forward(self, x):
        B, C, T = x.shape
        return x.view(B, 2, C // 2, T)

gm, infos = classify(V(), torch.randn(1, 4, 20))
for n in gm.graph.nodes:
    if n.op != "output":
        s = infos[n.name].spec
        print(f"{n.name:10} {n.op:14} {s.kind.value:9} {({k: v for k, v in s.extra.items() if k != 'runs'})}")
```

```
x          placeholder    pointwise {'placeholder': True}
getattr_1  call_function  const     {'shape_of': 2, 'rank': 3}
getitem    call_function  const     {'dyn_time': False}
getitem_1  call_function  const     {'dyn_time': False}
getitem_2  call_function  const     {'dyn_time': True}
floordiv   call_function  const     {'dyn_time': False}
view       call_method    layout    {'rewrite_time_size': True}
```

`x.shape` is a `getattr` node (fx names it `getattr_1` to avoid Python's built-in `getattr`) that records "entry 2 is time". Of the three `getitem`s only the third (index 2) is `dyn_time`; it flows into `view`, which ch08 allows, and the builder will later replace that entry with the actual length. `C // 2` goes through `_int_arith` (§2.8), but none of its inputs carries `dyn_time`, so it is a plain int (`dyn_time: False`).

§2.8's `_int_arith` at work: `dyn_time` survives int arithmetic, so using half the length as a value is rejected as well.

```python
attempt("x * x.size(-1)", lambda x: x * x.size(-1), x)
attempt("x * (x.size(-1) // 2)", lambda x: x * (x.size(-1) // 2), x)
```

```
x * x.size(-1)               -> UnsupportedOpError: node 'mul': uses the dynamic time length from 'size' (only view/reshape/expand may)
x * (x.size(-1) // 2)        -> UnsupportedOpError: node 'mul': uses the dynamic time length from 'floordiv' (only view/reshape/expand may)
```

The second message names `floordiv`, the node `mul` actually consumes: it inherited `dyn_time` from `size`. Without that propagation the model would be accepted and, when streamed, multiply by "half of this chunk's length", which differs from offline.

### 3.6 Ops with a `dim`, and a batch of rejections

First a few that are accepted:

```python
show(last(lambda x: x.mean(1), x))
show(last(lambda x: torch.cat([x, x], 1), x))
show(last(lambda x: x.mean(3), torch.randn(1, 2, 20, 5), time_dim=2))
```

```
pointwise time_dim=2 out_time_dim=1 extra={'time_inputs': [('x', 2)]}
pointwise time_dim=2 out_time_dim=2 extra={'time_inputs': [('x', 2), ('x', 2)]}
pointwise time_dim=2 out_time_dim=2 extra={'time_inputs': [('x', 2)]}
```

`x.mean(1)` removes the channel dim and moves time from dim 2 to dim 1. Both inputs of `torch.cat([x, x], 1)` are the same node, so it is `POINTWISE`, not `SYNC`. After `x.mean(3)` on `(1, 2, 20, 5)` time is still dim 2, but its distance from the last dim goes from 2 to 1 — an alignment check would misjudge it, so reductions skip it (§2.9).

Then a batch of rejections, each error naming its node:

```python
cases = {
    "x[..., ::2]": lambda x: x[..., ::2],
    "x[..., :5]": lambda x: x[..., :5],
    "x[..., -5:]": lambda x: x[..., -5:],
    "x[..., 2:8]": lambda x: x[..., 2:8],
    "x[..., 0]": lambda x: x[..., 0],
    "torch.cat([x, x], -1)": lambda x: torch.cat([x, x], -1),
    "torch.softmax(x, -1)": lambda x: torch.softmax(x, -1),
    "x.mean()": lambda x: x.mean(),
    "x @ x.transpose(1, 2)": lambda x: x @ x.transpose(1, 2),
    "torch.cummax(x, 1)[0]": lambda x: torch.cummax(x, 1)[0],
    "F.pad(x, (1, 1), 'reflect')": lambda x: F.pad(x, (1, 1), mode="reflect"),
}
for label, f in cases.items():
    attempt(label, f, x)
```

```
x[..., ::2]                  -> UnsupportedOpError: node 'getitem': strided slicing on the time axis is not supported
x[..., :5]                   -> UnsupportedOpError: node 'getitem': x[..., :c] (fixed-length prefix of the time axis) is not streamable
x[..., -5:]                  -> UnsupportedOpError: node 'getitem': x[..., -c:] (suffix of the time axis) is not streamable
x[..., 2:8]                  -> UnsupportedOpError: node 'getitem': slicing the time axis with both start and stop is not supported
x[..., 0]                    -> UnsupportedOpError: node 'getitem': integer indexing on the time axis removes it
torch.cat([x, x], -1)        -> UnsupportedOpError: node 'cat': operates along the time axis (not streamable)
torch.softmax(x, -1)         -> UnsupportedOpError: node 'softmax': operates along the time axis (not streamable)
x.mean()                     -> UnsupportedOpError: node 'mean': reduction over all dims (including time) is not streamable
x @ x.transpose(1, 2)        -> UnsupportedOpError: node 'matmul': matmul mixes the time axis of both operands
torch.cummax(x, 1)[0]        -> UnsupportedOpError: node 'cummax': unknown function cummax; use register_pointwise() if it is pointwise along time
F.pad(x, (1, 1), 'reflect')  -> UnsupportedOpError: node 'pad': pad mode 'reflect' along the time axis is not supported in v1 (only constant)
```

`torch.cummax` is in no table, so it is rejected even though `dim=1` is not the time axis — that is "reject by default". `x @ x.transpose(1, 2)` sums the time axis away, and its `(1, 2, 2)` output has no time axis; the handler runs before ch08's `_check`, so the message states the cause instead of a generic "time axis lost".

### 3.7 `register_pointwise`

After `tests/test_extension_api.py:47-54`: a module that fx would normally trace through is kept as a `call_module` by a custom tracer (ch02's leaf modules), so the registry does not know it.

```python
class Weird(nn.Module):
    def forward(self, x):
        return x * 2

class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = Weird()
    def forward(self, x):
        return self.w(x)

class LeafWeird(fx.Tracer):
    def is_leaf_module(self, m, qualname):
        return isinstance(m, Weird) or super().is_leaf_module(m, qualname)

m = M()
gm = fx.GraphModule(m, LeafWeird().trace(m))
try:
    classify_graph(gm, torch.randn(1, 2, 10))
except UnsupportedOpError as e:
    print(type(e).__name__, e)

with scoped():
    registry.register_pointwise(Weird)
    top = registry.REGISTRY.modules[0]
    print(top.types[0].__name__, top.handler.__name__, "priority", top.priority)
    show(classify_graph(gm, torch.randn(1, 2, 10))["w"].spec)
print(len(registry.REGISTRY.modules))
```

```
UnsupportedOpError node 'w': unknown module type Weird; use register_pointwise() if it is pointwise along time
Weird elementwise_spec priority 10
pointwise time_dim=2 out_time_dim=2 extra={'time_inputs': [('x', 2)]}
51
```

`register_pointwise(Weird)` files `(Weird, elementwise_spec)` at `P_USER`, the top band, and from then on `w` is pointwise. `scoped()` puts the registry back to its import-time state on the way out, so the rest of the session is unaffected — without it the registration would last for the whole process.

## 4. Exercises

**E1.** `nn.Conv1d(1, 1, 4, padding="same")` gets `(pl, pr) = (1, 2)`. (a) Which input frames does offline output frame `j` read? (b) `_conv_module` rejects `padding="same"` with stride ≠ 1 at `registry/handlers/window.py:40-41`. Can `classify_graph` ever reach that check?

<details><summary>Answer</summary>

(a) Output `j`'s window starts at position `j` of the padded input, which is original input `[j − pl, j − pl + k_eff − 1] = [j − 1, j + 2]`, i.e. ch03's `a = −1, b = 2`.

(b) No. PyTorch already rejects the combination when the module is constructed; and even if `stride` is changed to 2 after construction, ch08's shape runs execute the model before any handler is called, and `_Prop` turns PyTorch's error into an `AxisTrackingError`:

```python
try:
    nn.Conv1d(1, 1, 4, padding="same", stride=2)
except ValueError as e:
    print("ValueError:", e)
m = nn.Conv1d(1, 1, 4, padding="same")
m.stride = (2,)
try:
    classify(Seq(m), torch.randn(1, 1, 30))
except AxisTrackingError as e:
    print("AxisTrackingError:", e)
```

```
ValueError: padding='same' is not supported for strided convolutions
AxisTrackingError: node 'body_0': fails when the example input is run (RuntimeError: padding='same' is not supported for strided convolutions)
```

So `registry/handlers/window.py:40-41` (and `:75-76` in `_conv_fn`) are a defensive check that documents that the `pl, pr` formula only holds for stride 1.
</details>

**E2.** Apply `F.pad(x, (1, 2, 3, 4))` to a `(B, C, T, F)`-shaped tensor, but this time with `time_dim=1` (time on the channel axis). What does `_pad_spec` return?

<details><summary>Answer</summary>

`e = rank − 1 − t = 4 − 1 − 1 = 2`, and `2e + 1 = 5` is not less than `len(pad) = 4`, so there is no padding along time at all: `pl = pr = 0` (`registry/handlers/window.py:161-163`). The pad only touches dim 3 (`(1, 2)`) and dim 2 (`(3, 4)`).

```python
show(last(lambda x: F.pad(x, (1, 2, 3, 4)), torch.randn(1, 20, 6, 5), time_dim=1))
```

```
window time_dim=1 out_time_dim=1 extra={'k': 1, 'd': 1}
```

It is still a `WINDOW` (`k = s = 1`, `pl = pr = 0`), because `_pad_spec` always returns `WINDOW`; the builder zeroes the time pair of the pad (already zero here) and re-emits `F.pad` with the remaining pads (`registry/recipes/builtin.py:83-96`).
</details>

**E3.** On `(B, C, T)`, `x.cumsum(dim=1)` and `x.cumsum(dim=-1)` are both accepted, but `x.cumprod(dim=-1)` is not. Where is that decided, and what `Kind` does each accepted one get?

<details><summary>Answer</summary>

`cumsum` has a handler of its own, `_cumsum` (`registry/handlers/pointwise.py`); `cumprod` is still in `_REDUCE_FNS` / `_REDUCE_METHODS` with dim position 1, so its handler is `_dim_op(1)`. `_cumsum` normalises `dim` and compares it with the time axis: `norm_dim(1, 3) = 1 ≠ t = 2` → `elementwise_spec` → `POINTWISE`; `norm_dim(-1, 3) = 2 == t` → a running sum along time, `Kind.SCAN`. The same sum is causal, so it streams with one accumulator frame. `cumprod` along time goes through `_dim_op(1)` and is refused: "operates along the time axis".

```python
show(last(lambda x: x.cumsum(dim=1), x))
show(last(lambda x: x.cumsum(dim=-1), x))
attempt("x.cumprod(dim=-1)", lambda x: x.cumprod(dim=-1), x)
```

```
pointwise time_dim=2 out_time_dim=2 extra={'time_inputs': [('x', 2)]}
scan time_dim=2 out_time_dim=2
x.cumprod(dim=-1)            -> UnsupportedOpError: node 'cumprod': operates along the time axis (not streamable)
```
</details>

**E4.** Predict the spec of `x[:, :, None, 5:]` on `(B, C, T)` (`None` inserts a dim), then check.

<details><summary>Answer</summary>

`_getitem` skips `None` when counting input dims (`registry/handlers/shape.py:70-71`): the entries map to input dims `0, 1, (new dim), 2`, so the time entry is `5:` → `CROP_HEAD`, `crop=5`; `rest_index` is `(:, :, None, :)`, with the time entry replaced by `:`; `time_dim` is 2, and `out_time_dim` comes from the shape runs: the output is `(B, C, 1, T − 5)`, so it is 3.

```python
show(last(lambda x: x[:, :, None, 5:], x))
```

```
crop_head time_dim=2 out_time_dim=3 crop=5 extra={'rest_index': (slice(None, None, None), slice(None, None, None), None, slice(None, None, None))}
```
</details>

## Next

[Chapter 10 — Analysis pass 1: `S`, `a`, `b` and the minimal hop](ch10_analysis_rf_pass.md): the specs of this chapter are consumed next by `_pass_rf`, with one receptive-field rule per `Kind`.
