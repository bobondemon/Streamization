# Chapter 12 — The builder I: machinery, windows and sync

[← Table of contents](table_of_content.md) · 中文版：[ch12_builder_window_and_sync_zh.md](ch12_builder_window_and_sync_zh.md) · Next: [Chapter 13 — The builder II: RNN, transposed conv, upsample, crops](ch13_builder_rnn_convt_upsample_crop.md)

## Goal

* Understand how `_Builder` turns the analysed graph into **two** `fx.Graph`s — `forward` and `flush` — that share
  one root of modules and parameters.
* Read the small emitters (`size / sub / add / … / pad_time / new_module`) and the constant-folding trick that keeps
  length arithmetic as plain Python ints.
* Read `emit_copy`, `emit_window` (forward vs flush), `emit_window_compute` with its wrapper modules, and
  `emit_sync`.
* Map every line of the generated CRNN forward code (`examples/output/crnn/report.txt:33-99`) to the builder
  method that emitted it.

Prerequisites: [ch02](ch02_torch_fx_primer.md) (`Graph`, `Node`, `node_copy`, `meta`), [ch06](ch06_exact_fifo_semantics.md),
[ch11](ch11_analysis_counts_and_states.md) (state specs).

## 1. Concept

### 1.1 Two graphs, one root

`build_graphs` (`builder.py:596-607`) creates an empty `root` dict, runs `_Builder(..., final=False, root)` for the
forward graph and `_Builder(..., final=True, root)` for the flush graph, lints both, and wraps them as
`GraphModule(root, graph)`. There is **no deepcopy**: wrapper modules such as `_StreamConv` hold the original
module (`self.m = m`), so the parameters are shared between the offline model, `forward_gm` and `flush_gm`. Module
names come from `new_module`, which uniquifies (`c1__stream` in forward, `c1__stream_1` in flush), while
pointwise modules are registered under their original target (`root[n.target] = m`), so `gru` and `fc` appear once
and are used by both graphs.

### 1.2 What a `_Builder` carries

`_Builder.__init__` (`builder.py:139-150`) holds the source `GraphModule`, the `Analysis`, the `final` flag and
three dicts:

* `env`: original `Node` → new `Node` (or a *tuple* of new nodes for RNN outputs, ch13);
* `state_in`: state name → its placeholder in the new graph;
* `state_out`: state name → the node holding its new value.

`build()` (`builder.py:226-247`) emits the original placeholders first, then one placeholder per `StateSpec` in
`state_specs` order, then visits every other node in the original order through `_emit`. Every node created while
emitting original node `n` gets `meta["orig"] = n.name` — the report uses this to attribute working-buffer peaks to
original nodes (ch14). The `output` node becomes `(original_output, *new_states)` in `state_specs` order
(`emit_output`, `:323-326`) — the contract `forward(x, *states) -> (y, *new_states)` that the runner relies on.

`_emit` (`builder.py:249-279`) dispatches on `spec.kind`: CONST / POINTWISE / LAYOUT and sync nodes with
`needs_sync == False` go to `emit_copy`; SYNC, WINDOW, RNN, CONVT, UPSAMPLE, CROP_HEAD, CROP_TAIL have their own
emitters. Two special cases come first: `get_attr` nodes are copied and their target stored in `root`; a `getitem`
on a tuple-valued `env` entry is resolved at build time (`:259-261`, used by RNNs).

### 1.3 Length arithmetic as Python ints

Chunk lengths vary during warm-up, so every length is computed at run time from `x.size(t)`. The small emitters
(`builder.py:153-214`) make this cheap and readable: `sub / add / mul / floordiv / max_ / min_ / gt0` return a
**Python int** when both operands are ints (folded at build time) and a `call_function` node on `operator.sub`,
`max`, … otherwise; `add(a, 0)`, `mul(a, 1)`, `floordiv(a, 1)` return `a` unchanged. `cat` with a single input
returns it; `pad_time` with `(0, 0)` returns the input. Hence the generated code contains constants wherever the
analysis knows them and nodes only for dynamic sizes: `sub = size - 5`, `floordiv = sub // 2`, but for the
stride-1 `c2` there is no `floordiv` and no `mul` at all.

### 1.4 `emit_copy`

`emit_copy` (`builder.py:300-321`) is `node_copy` with `lookup` (`:281-285`, which refuses tuple values), plus
three fixes. `_register_module_node` (`:291-297`) copies `call_module` targets into `root`, shallow-copying
in-place modules (`nn.ReLU(inplace=True)`) with `inplace = False`. In-place *methods* (`x.relu_()`) are renamed to
their out-of-place form — the input may be a view of a state that must not change. `view / reshape` nodes
(`rewrite_time_size`, set by `registry.py:618`) get their time entry replaced by a `size()` node so the view works
for any chunk length.

### 1.5 `emit_window`: forward vs flush

`emit_window` (`builder.py:355-375`) is the FIFO of ch06 written as a graph:

```
buf   = cat(state, x)                                  # FIFO ++ new frames
buf   = pad(buf, right = pr, value)      only if final # flush injects the layer's right padding
L     = size(buf, t)
k_cnt = k_eff if final else k_fwd
n_out = max(0, (L − k_cnt) // s + 1)                   # fully-determined output frames (ch11 rule)
pb    = pad(buf, right = max(0, k_eff − L), value)     # kernels refuse inputs shorter than k_eff
y     = narrow(compute(pb), 0, n_out)
consumed = n_out · s ;  if final: consumed = min(consumed, L)
state' = narrow(buf, consumed, L − consumed)
```

Three things differ in the flush graph: the right padding is appended once, the count uses `k_eff` (every frame
that the padded buffer determines is emitted, including the ones a `k < s` layer would otherwise wait for), and
the consumption is clamped to `L` because with `k_eff < s` the count `n_out · s` can exceed the buffer.

### 1.6 `emit_window_compute` and the wrapper modules

The compute step (`builder.py:377-423`) depends on `spec.compute["type"]`:

* `conv_module` → `_StreamConv(m, nd, ki)` (`:42-67`): calls `F.conv{1,2}d` with the original weight / bias /
  stride / dilation / groups but with the **time entry of the padding zeroed** (`_zero_time`) — the FIFO already
  contains the padding. Other spatial padding is kept; for `padding='same'` in 2d the non-time axis is pre-padded
  with `F.pad`.
* `pool_module` / `pool_fn` → `_StreamPool` (`:70-87`): same idea, `ceil_mode=False`, and max-pool works on the
  `-inf` padding the FIFO was initialised with.
* `conv_fn` → the functional conv with `_zero_time(pad)`.
* `pad` (an `F.pad` / `ConstantPad` node) → the original pad tuple with the time entries `pad[2e], pad[2e+1]`
  zeroed, where `e = rank − 1 − t` is the distance of the time axis from the last dim (`registry.py:341-354`);
  if nothing remains the node is the identity.

### 1.7 `emit_sync`

`emit_sync` (`builder.py:329-352`) implements the `min` rule of ch11. For every time-bearing input `a` of the
node: `buf = cat(state, x)` if `a` has a sync state, else just `x`; record `L = size(buf)`. Then
`m = min(L_1, L_2, …)`, every branch is narrowed to its first `m` frames, the leftover `narrow(buf, m, L − m)`
becomes the branch's new state, and the original op is copied with `_copy_with(n, local)` where `local` maps the
original inputs to the narrowed ones.

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| two graphs, shared root | `streamization/builder.py:596-607` `build_graphs` | `GraphModule(root, fwd)`, `GraphModule(root, fls)` |
| builder state | `builder.py:139-150` `_Builder.__init__` | `env`, `state_in`, `state_out` |
| int-or-node arithmetic | `builder.py:153-198` | `size / sub / add / mul / floordiv / max_ / min_ / gt0` |
| tensor helpers | `builder.py:200-214` | `cat`, `narrow`, `pad_time` |
| module registration | `builder.py:216-223` `new_module` | uniquified names |
| main loop | `builder.py:226-247` `build` | placeholders, states, `meta["orig"]` |
| dispatch | `builder.py:249-279` `_emit` | tuple `getitem` at `:259-261` |
| copies | `builder.py:281-321` | `lookup`, `_copy_with`, `_register_module_node`, `emit_copy` |
| output tuple | `builder.py:323-326` `emit_output` | `(out, *states)` |
| sync | `builder.py:329-352` `emit_sync` | `min` of lengths, leftover → state |
| window | `builder.py:355-375` `emit_window` | `final` differences at `:364`, `:367`, `:373-374` |
| window compute | `builder.py:377-423` `emit_window_compute` | `pad` type at `:411-422` |
| wrappers | `builder.py:34-87` | `_zero_time`, `_StreamConv`, `_StreamPool` |

The window emitter in full:

```python
# streamization/builder.py:363-375
buf = self.cat([self.state_in[st.name], x], t)
if self.final and spec.pr > 0:
    buf = self.pad_time(buf, t, rank, 0, spec.pr, v)
L = self.size(buf, t)
k_cnt = spec.k_eff if self.final else spec.k_fwd
n_out = self.max_(0, self.add(self.floordiv(self.sub(L, k_cnt), spec.s), 1))
pb = self.pad_time(buf, t, rank, 0, self.max_(0, self.sub(spec.k_eff, L)), v)
y_full = self.emit_window_compute(n, spec, pb)
self.env[n] = self.narrow(y_full, t, 0, n_out)
consumed = self.mul(n_out, spec.s)
if self.final:                       # k < s may "consume" beyond the buffer during flush
    consumed = self.min_(consumed, L)
self.state_out[st.name] = self.narrow(buf, t, consumed, self.sub(L, consumed))
```

The constant-folding emitters:

```python
# streamization/builder.py:159-163, 178-183
def sub(self, a, b):
    if isinstance(a, int) and isinstance(b, int):
        return a - b
    return self.g.call_function(operator.sub, (a, b))

def floordiv(self, a, b):
    if isinstance(a, int) and isinstance(b, int):
        return a // b
    if isinstance(b, int) and b == 1:
        return a
    return self.g.call_function(operator.floordiv, (a, b))
```

The wrapper that removes the time padding:

```python
# streamization/builder.py:34-39, 61, 67
def _zero_time(v, nd: int, ki: int) -> tuple:
    v = list(v) if isinstance(v, (tuple, list)) else [v] * nd
    ...
    v[ki] = 0
    return tuple(v)
        self.pad = _zero_time(m.padding, nd, ki)
        return _CONV[self.nd](x, m.weight, m.bias, m.stride, self.pad, m.dilation, m.groups)
```

## 3. Worked example

### 3.1 The generated CRNN forward, line by line

`examples/output/crnn/report.txt:33-99` is `result.forward_gm.code`. Its signature is the `build()` order:
the original placeholder, then the five states of ch11:

```python
def forward(self, x, s0_c1_fifo, s1_c2_fifo, s2_add_sync_relu, s3_pool_fifo, s4_gru_h):
```

**Block `c1`** (`emit_window`, `k_eff = k_fwd = 5`, `s = 2`, time dim 2):

```python
cat = torch.cat([s0_c1_fifo, x], 2)        # buf = cat(state, x)                      builder.py:363
size = cat.size(2)                          # L                                        :366
sub = size - 5                              # L − k_fwd                                sub()
floordiv = sub // 2                         # // s                                     floordiv()
add = floordiv + 1                          # + 1                                      add()
max_1 = max(0, add)                         # n_out                                    max_()   :368
sub_1 = 5 - size                            # k_eff − L
max_2 = max(0, sub_1)                       # pad amount so that the conv sees ≥ k_eff frames
pad = torch.nn.functional.pad(cat, [0, max_2])                    # pb                 pad_time :369
c1__stream = self.c1__stream(pad)           # _StreamConv: conv1d with padding=(0,)    :370, :381-384
narrow = c1__stream.narrow(2, 0, max_1)     # y = first n_out frames                   :371
mul = max_1 * 2                             # consumed = n_out · s                     :372
sub_2 = size - mul                          # L − consumed
narrow_1 = cat.narrow(2, mul, sub_2)        # new FIFO state (returned as output #1)   :375
```

**Block `c2`** (`k = 3`, `s = 1`): same shape, but `floordiv(…, 1)` and `mul(…, 1)` were folded away — compare
`add_1 = sub_3 + 1` and `narrow_3 = cat_1.narrow(2, max_3, sub_5)` with the `c1` block. Both relus are
`emit_copy` (`relu = torch.relu(narrow)`).

**Block `add`** (`emit_sync`): `relu_1` has no state (its surplus is 0), `relu` has `s2_add_sync_relu`:

```python
size_2 = relu_1.size(2)                                   # L of branch relu_1 (no state)     :343-344
cat_2 = torch.cat([s2_add_sync_relu, relu], 2)            # buf of branch relu = cat(state, x)
size_3 = cat_2.size(2)
min_1 = min(size_2, size_3)                               # m                                :346-347
narrow_4 = relu_1.narrow(2, 0, min_1)                     # branch 1 → first m frames        :349
narrow_5 = cat_2.narrow(2, 0, min_1)                      # branch 2 → first m frames
sub_6 = size_3 - min_1
narrow_6 = cat_2.narrow(2, min_1, sub_6)                  # leftover → new sync state        :351
add_2 = narrow_4 + narrow_5                               # the original op, copied          :352
```

**Block `pool`** (`emit_window` with `pad_value = -inf`): identical to `c1` except the pad carries
`value = -inf` (`pad_time` adds the `value` kwarg only when it is not 0.0, `:213`) and the compute is
`pool__stream`, a `_StreamPool("max", …)` with `pad = (0,)`:

```python
pad_2 = torch.nn.functional.pad(cat_3, [0, max_6], value = -inf)
pool__stream = self.pool__stream(pad_2)
```

The `transpose`, `gru`, `getitem` and `fc` lines belong to ch13 (`emit_rnn`) and `emit_copy`; the final line
`return (fc, narrow_1, narrow_3, narrow_6, narrow_8, add_4)` is `emit_output`: the output followed by the five new
states in `state_specs` order.

Check the sharing and the attribution claims:

```python
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0, "examples")
import torch, torch.fx as fx
from streamization import streamize
from crnn import CRNN
torch.manual_seed(0)
model = CRNN().eval(); r = streamize(fx.symbolic_trace(model), torch.randn(1, 1, 256))
print([n for n, _ in r.forward_gm.named_children()], [n for n, _ in r.flush_gm.named_children()])
print(r.forward_gm.c1__stream.m.weight is r.flush_gm.c1__stream_1.m.weight is model.c1.weight)
print(r.forward_gm.c1__stream.pad, r.forward_gm.pool__stream.pad)
for n in r.forward_gm.graph.nodes:
    if n.name in ("cat", "min_1", "pad_2", "add_4"):
        print(n.name, "orig =", n.meta.get("orig"))
```

```
['c1__stream', 'c2__stream', 'pool__stream', 'gru', 'fc'] ['c1__stream_1', 'c2__stream_1', 'pool__stream_1', 'gru', 'fc']
True
(0,) (0,)
cat orig = c1
min_1 orig = add
pad_2 orig = pool
add_4 orig = gru
```

### 3.2 Forward vs flush on the two-conv toy

The model of ch01 (Conv1d(1,4,3,p1) → ReLU → Conv1d(4,1,3,p1)) makes the three flush differences visible:

```python
import torch.nn as nn
torch.manual_seed(0)
m = nn.Sequential(nn.Conv1d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv1d(4, 1, 3, padding=1)).eval()
r = streamize(m, torch.randn(1, 1, 12))
print(r.flush_gm.code)
```

Trimmed to the first layer (the second is identical in structure):

```python
def forward(self, input_1, s0__0_fifo, s1__2_fifo):
    cat = torch.cat([s0__0_fifo, input_1], 2)
    pad = torch.nn.functional.pad(cat, [0, 1])          # (1) right padding pr = 1 appended        :364-365
    size = pad.size(2)
    sub = size - 3                                       # (2) k_cnt = k_eff = 3 (k_fwd is also 3 here)
    add = sub + 1
    max_1 = max(0, add)
    sub_1 = 3 - size
    max_2 = max(0, sub_1)
    pad_1 = torch.nn.functional.pad(pad, [0, max_2])
    _0__stream_1 = getattr(self, "0__stream_1")(pad_1)  # the flush copy of the wrapper module
    narrow = _0__stream_1.narrow(2, 0, max_1)
    min_1 = min(max_1, size)                             # (3) consumed = min(n_out·s, L)          :373-374
    sub_2 = size - min_1
    narrow_1 = pad.narrow(2, min_1, sub_2)               # residual state (narrowed from the padded buf)
    ...
```

In the forward graph the same block reads `cat = …; size = cat.size(2); sub = size - 3; …; narrow_1 = cat.narrow(2, max_1, sub_2)`:
no `pad(…, [0, 1])`, no `min`. Feeding 12 frames in chunks of 3 leaves both FIFOs with 2 frames
(`[(1, 1, 2), (1, 4, 2)]`). At flush the first layer's buffer becomes `2 + 0 + 1 = 3` frames → 1 output frame; the
second layer's buffer becomes `2 + 1 + 1 = 4` frames → 2 output frames: the 2 tail frames reported in ch01.

## 4. Exercises

**E1.** In the CRNN code the `c2` block has no `floordiv` and no `mul` node, while `c1` has both. Which lines of
`builder.py` are responsible, and what would change if `c2` had `stride=3`?

<details><summary>Answer</summary>

`floordiv(a, 1)` returns `a` (`builder.py:181-182`) and `mul(a, 1)` returns `a` (`:174-175`), so for `s = 1`
both nodes disappear; `add(…, 1)` still creates a node because `1 ≠ 0`. With `stride=3` the block would read
`floordiv = sub_3 // 3`, `mul = max_3 * 3`, exactly like `c1` with `2` replaced by `3`. (In the CRNN itself
that change would be rejected before the builder runs: the residual add would then combine `relu` at `S = 2` with
`relu_1` at `S = 6`, so try it on a chain without the skip connection.)
</details>

**E2.** Streamize `Seq(nn.Conv1d(2, 2, 1, stride=2))` on 7 frames, feed `[0:3]`, `[3:6]`, then `flush(x[..., 6:])`.
Predict the frames emitted per call and explain why the flush graph needs `min(consumed, L)`.

<details><summary>Answer</summary>

`k_eff = 1`, `k_fwd = 2`. Forward: 3 frames → `n_out = (3 − 2)//2 + 1 = 1`, state keeps `3 − 2 = 1`; next
`L = 4` → 2 frames, state 0. Flush: `L = 1`, `k_cnt = k_eff = 1` → `n_out = (1 − 1)//2 + 1 = 1`, but
`consumed = 2 > L`; without the clamp `narrow(buf, 2, −1)` would fail. The run prints `1, 2, 1` = 4 frames, equal
to the offline `Conv1d(k=1, s=2)` on 7 frames (`(7 − 1)//2 + 1 = 4`); the flush code contains `min_1 = min(mul, size)`.
</details>

**E3.** Why does the flush graph contain `c1__stream_1` but the same `gru` and `fc` as the forward graph?

<details><summary>Answer</summary>

Windows go through `new_module` (`builder.py:216-223`), which creates a fresh wrapper per graph and appends `_1`
when the name is taken, so each graph has its own `_StreamConv` (sharing `m` and its parameters). Pointwise
modules are stored under their original target by `_register_module_node` (`:291-297`) and `emit_rnn`
(`:439`), so the second build overwrites `root["gru"]` with the same object — one entry, two users.
</details>

**E4.** `s3_pool_fifo` has `init_value = -inf`. Find the three places in the code that make sure a `-inf` FIFO is
handled correctly by the generated graph.

<details><summary>Answer</summary>

(1) `init_state` fills the initial FIFO with `spec.init_value` (`temporal.py:170-171`); (2) `emit_window` passes
`v = spec.pad_value` to both `pad_time` calls (`builder.py:362, 365, 369`), which is why the generated
`pad_2 = F.pad(cat_3, [0, max_6], value = -inf)` carries the kwarg; (3) `_StreamPool` zeroes the time padding
(`:77`) so `max_pool1d` never adds its own zero padding on top. `tests/test_window.py:53-56` checks this with an
all-negative input.
</details>

## Next

[Chapter 13 — The builder II: RNN, transposed conv, upsample, crops](ch13_builder_rnn_convt_upsample_crop.md):
the emitters that need more than `cat → compute → narrow` — the empty-chunk gate of RNNs and the overlap-add
tail / drop / hold of transposed convolutions.
