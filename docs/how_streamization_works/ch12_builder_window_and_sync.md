# Chapter 12 — The builder I: machinery, windows and sync

[← Table of contents](table_of_content.md) · 中文版：[ch12_builder_window_and_sync_zh.md](ch12_builder_window_and_sync_zh.md) · Next: [Chapter 13 — The builder II: RNN, transposed conv, upsample, crop](ch13_builder_rnn_convt_upsample_crop.md)

## Goal

* First see exactly what the builder produces: a `GraphModule` with `forward(x, *states) -> (y, *new_states)`, and what each of its lines does.
* Understand the builder's overall strategy: **copy the original graph, and replace only the nodes that need memory across calls by a small subgraph**.
* Go through each mechanism in turn, with its *why* and its code: the four steps of `build()`, integer length arithmetic, the two fixes in `emit_copy`, `emit_window` (forward vs flush), the wrapper modules, `emit_sync`, and two graphs sharing one `root`.
* Map every line of the CRNN's generated forward code (`examples/output/crnn/report.txt:33-99`) back to the builder method that emitted it.

Prerequisites: [ch02](ch02_torch_fx_primer.md) (§1.5, §3.6: building a new graph with `node_copy` / `env`), [ch06](ch06_exact_fifo_semantics.md) (FIFO, `k_fwd`, flush semantics), [ch07](ch07_pipeline_and_data_structures.md) (`Kind`, `TemporalSpec`, `StateSpec`, `NodeInfo`), [ch11](ch11_analysis_counts_and_states.md) (which states each node owns, `needs_sync`).

This chapter covers only the two kinds of node with memory that most models have — windows and syncs; RNN, transposed conv, upsample and crop are chapter 13. All code in this chapter is in `streamization/builder.py`, and line numbers below refer to that file.

## 1. Concept

### 1.1 The goal: what the builder produces

Before looking at the builder, look at its product. Streamize the first layer of chapter 6's toy model — one `Conv1d(k=3, padding=1)`:

```python
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0, "examples")
import torch, torch.nn as nn, torch.fx as fx
from streamization import streamize
torch.manual_seed(0)
m = nn.Sequential(nn.Conv1d(1, 4, 3, padding=1)).eval()
x = torch.randn(1, 1, 12)
r = streamize(m, x)
print(r.forward_gm.code)
```

The generated `forward` (without the `x = None` assignments the code generator inserts to free variables), with comments added:

```python
def forward(self, input_1, s0__0_fifo):
    cat = torch.cat([s0__0_fifo, input_1], 2)       # ① buf = the FIFO followed by this call's new frames
    size = cat.size(2)                               # ② L = length of buf
    sub = size - 3                                   #    n_out = max(0, (L − 3) // 1 + 1)
    add = sub + 1                                    #    = the output frames fully determined this call
    max_1 = max(0, add)
    sub_1 = 3 - size                                 # ③ if buf is shorter than 3 frames, pad it to 3 so the conv can run
    max_2 = max(0, sub_1)
    pad = torch.nn.functional.pad(cat, [0, max_2])
    _0__stream = getattr(self, "0__stream")(pad)     # ④ run the conv (a version with the time padding removed)
    narrow = _0__stream.narrow(2, 0, max_1)          #    keep the first n_out frames → this call's output
    sub_2 = size - max_1                             # ⑤ n_out frames are consumed; the rest is the new FIFO
    narrow_1 = cat.narrow(2, max_1, sub_2)
    return (narrow, narrow_1)                        # (output, new state)
```

(`getattr(self, "0__stream")` is only because a module name starting with a digit cannot be written `self.0__stream`.) Call it chunk by chunk:

```python
print([(s.name, s.role, s.init_frames, s.init_value) for s in r.state_specs])
st = r.init_state()
outs = []
for a in range(0, 12, 3):
    y, *st = r.forward_gm(x[..., a:a+3], *st); outs.append(y)
    print("in 3 -> out", y.shape[-1], "| FIFO", st[0].shape[-1])
y, *st = r.flush_gm(x[..., 12:], *st); outs.append(y)
print("flush -> out", y.shape[-1])
print(torch.allclose(torch.cat(outs, -1), m(x), atol=1e-6))
```

```
[('s0__0_fifo', 'fifo', 1, 0.0)]
in 3 -> out 2 | FIFO 2
in 3 -> out 3 | FIFO 2
in 3 -> out 3 | FIFO 2
in 3 -> out 3 | FIFO 2
flush -> out 1
True
```

This is exactly chapter 6's FIFO semantics: the FIFO starts with `pl = 1` zero (the left padding); the first call has `L = 1 + 3 = 4` → 2 frames out, 2 kept; every later call has `L = 2 + 3 = 5` → 3 out, 2 kept; `flush` appends `pr = 1` zero, `L = 2 + 0 + 1 = 3` → the last frame. 12 frames in total, the same as offline.

The example also gives the **spec of the builder's product**:

* The signature is `forward(x, *states) -> (y, *new_states)`; the states come in the order of `r.state_specs`, and their initial values from `r.init_state()` (chapter 6). A runner only has to repeat `y, *st = forward(x, *st)`.
* `flush_gm` has the very same signature and is called once at the end (usually with an empty chunk); it differs in the ways listed in §1.6.
* Every "how many frames this time" is an integer node computed at run time from `size()` (chapter 2 §1.6), because lengths need not be the same from call to call.

The rest of this chapter explains how the builder generates such code automatically from the original graph.

### 1.2 Strategy: copy the graph, replace only the nodes that need memory

The builder's input is the original `GraphModule` plus the `Analysis` (chapters 10–11), which has a `NodeInfo` for every node: its `Kind`, its `TemporalSpec`, and the states it owns.

The key observation: **most nodes do the same thing to a chunk as they do to the whole sequence**. `relu`, `transpose`, `Linear`, adding two branches that are already aligned — they work frame by frame and need not remember the previous call, so they are simply copied. Only nodes whose output frame `j` needs input frames from *before or after* it need memory, and the builder replaces them by a small subgraph (like the one in §1.1). The builder's skeleton is therefore chapter 2 §3.6's copy loop: walk the original graph in topological order and emit each node according to its `Kind`:

| `Kind` | what the builder does | here |
|---|---|---|
| `CONST`, `POINTWISE`, `LAYOUT` | copy as is (`emit_copy`) | §1.5 |
| `SYNC` with `needs_sync == False` (branches already aligned) | copy as is (`emit_copy`) | §1.5 |
| `SYNC` with `needs_sync == True` | align the branches, then copy (`emit_sync`) | §1.8 |
| `WINDOW` (conv, pool, pad) | FIFO subgraph (`emit_window`) | §1.6–1.7 |
| `RNN`, `CONVT`, `UPSAMPLE`, `CROP_HEAD`, `CROP_TAIL` | their own emitters | chapter 13 |

One `_Builder` object builds *one* graph. What it carries (`wrappers.py:19-28`):

```python
# streamization/builder.py:31-42
class _Builder:
    def __init__(self, gm: GraphModule, an: Analysis, final: bool, root: dict):
        self.gm = gm
        self.an = an
        self.infos = an.infos
        self.final = final
        self.root = root
        self.g = Graph()
        self.env: dict = {}
        self.state_in: dict = {}     # state name -> placeholder node
        self.state_out: dict = {}    # state name -> new value node
        self.nodes = {n.name: n for n in gm.graph.nodes}
```

* `gm`, `an`, `infos`: the original graph and the analysis (read only).
* `final`: `False` builds the forward graph, `True` the flush graph (§1.6).
* `root`: the dict of submodules for the new `GraphModule`, shared by forward and flush (§1.9).
* `g`: the new graph being built.
* `env`: original node → new node, just like the `env` of chapter 2 §3.6.
* `state_in`: state name → the placeholder in the new graph that stands for "the state from the previous call".
* `state_out`: state name → the node that holds "the new state after this call"; emitters fill it in as they emit their subgraphs.

### 1.3 `build()`: four steps

```python
# streamization/builder.py:119-145
def build(self) -> Graph:
    g = self.g
    order = list(self.gm.graph.nodes)
    # placeholders first (original ones, then the states)
    for n in order:
        if n.op == "placeholder":
            self.env[n] = g.placeholder(n.name)
            self.env[n].meta = dict(n.meta)
    for st in self.an.state_specs:
        self.state_in[st.name] = g.placeholder(st.name)
    for n in order:
        if n.op == "placeholder":
            continue
        if n.op == "output":
            self.emit_output(n)
            continue
        before = set(g.nodes)
        self._emit(n)
        for new in g.nodes:
            if new not in before:
                new.meta["orig"] = n.name
    # a dequantize of the chunk whose only readers now decode the integer state instead
    for dq in self.decoded:
        copy_ = self.env.get(dq)
        if isinstance(copy_, Node) and not copy_.users:
            g.erase_node(copy_)
    return g
```

1. **The original inputs**: every original placeholder is copied (with its `meta`) and recorded in `env`.
2. **The state inputs**: one placeholder per state, in `state_specs` order, recorded in `state_in`. Steps 1 and 2 are what give the signature `forward(input_1, s0__0_fifo)`.
3. **Emit node by node**: every other node goes to `_emit` (below). Every new node created while emitting original node `n` is tagged `meta["orig"] = n.name` — one original node may turn into a dozen new ones (the conv of §1.1 became 12), and this tag lets the report attribute memory use back to the original node (chapter 14); it also helps debugging.
   Afterwards (`builder.py:140-144`), a copy of a chunk's `dequantize` whose readers all switched to an integer state (§1.6) has no users left and is erased, so the graph keeps one dequantize per consumer.
4. **The output**: `emit_output` turns the return value into `(original output, *new states)`, again in `state_specs` order:

```python
# streamization/builder.py:247-250
def emit_output(self, n: Node):
    out = map_arg(n.args[0], self.lookup)
    states = [self.state_out[st.name] for st in self.an.state_specs]
    self.g.output((out, *states))
```

`_emit` is the table of §1.2 in code:

```python
# streamization/builder.py:147-184
def _emit(self, n: Node) -> None:
    g = self.g
    if True:
        info = self.infos[n.name]
        spec = info.spec
        if n.op == "get_attr":
            self.root[n.target] = _get_attr(self.gm, n.target)
            self.env[n] = g.node_copy(n, self.lookup)
            return
        kind = spec.kind
        if n.meta.get(WRITES) and kind not in (Kind.CONST, Kind.POINTWISE, Kind.LAYOUT, Kind.SYNC):
            # the private clone covers a copy, not a buffer assembled from a FIFO
            raise UnsupportedOpError(n.name, f"writes in place, which a {kind.value} op cannot: it would edit its state")
        if n.op == "call_function" and n.target is operator.getitem and isinstance(self.env.get(n.args[0]), (tuple, list)):
            self.env[n] = self.env[n.args[0]][n.args[1]]
            return
        if kind in (Kind.CONST, Kind.POINTWISE, Kind.LAYOUT) or (kind is Kind.SYNC and not info.needs_sync):
            self.emit_copy(n, info)
        elif kind is Kind.SYNC:
            self.emit_sync(n, info)
        elif kind is Kind.WINDOW:
            self.emit_window(n, info)
        elif kind is Kind.RNN:
            self.emit_rnn(n, info)
        elif kind is Kind.CONVT:
            self.emit_convt(n, info)
        elif kind is Kind.UPSAMPLE:
            self.emit_upsample(n, info)
        elif kind is Kind.CROP_HEAD:
            self.emit_crop_head(n, info)
        elif kind is Kind.CROP_TAIL:
            self.emit_crop_tail(n, info)
        else:
            raise UnsupportedOpError(n.name, f"builder has no recipe for {kind}")
```

(The `if True:` is an indentation leftover with no effect.) The body is the final `if / elif` chain; the five emitters from `emit_rnn` on are in chapter 13. The special cases before it:

* `get_attr`: the model refers to a parameter or buffer directly (e.g. the `self.w` in `F.conv1d(x, self.w)`). The new `GraphModule`'s `root` is a brand-new dict, so that tensor is fetched from the original model (`_get_attr`, `builder.py:511-515`), put into `root`, and the node is copied.
* a node marked `WRITES` writes into the private clone that `inplace.out_of_place` put before it (chapter 7). That is safe for an op that is copied, but a window, scan or other op with a state computes on a buffer assembled here, and writing into that would edit the state: refused.
* `getitem` on a tuple: the RNN emitter stores a *tuple of new nodes* in `env`, and a later `y[0]` just picks the corresponding node at build time, emitting nothing. Chapter 13 uses this; it can be ignored here.

### 1.4 Length arithmetic: integer-valued nodes and constant folding

The integers of §1.1 (`size - 3`, `max(0, add)`) have to be computed at *run time*: during warm-up the FIFO is still growing, the user may cut chunks of any length, and flush is called with an empty chunk, so the same line has different values in different calls. But many operands are already known at build time (`k_eff = 3`, `s = 1`) and need not become nodes. The builder handles this with a few small helpers — if both operands are Python `int`s the result is computed as an `int`, otherwise a node is emitted:

```python
# streamization/builder.py:52-55, 71-81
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

def max_(self, a, b):
    if isinstance(a, int) and isinstance(b, int):
        return max(a, b)
    return self.g.call_function(max, (a, b))
```

`add / mul / min_` follow the same pattern (`builder.py:57-86`), and `add(a, 0)`, `mul(a, 1)`, `floordiv(a, 1)` return `a` itself. The effect: the stride-1 conv of §1.1 has no `floordiv` or `mul` node at all; only the stride-2 CRNN `c1` has them:

```python
sub = size - 5                 # L − k_fwd
floordiv = sub // 2            # // s        ← only because s = 2
add = floordiv + 1
max_1 = max(0, add)            # n_out
...
mul = max_1 * 2                # consumed = n_out · s   ← only because s = 2
sub_2 = size - mul
```

Three tensor helpers likewise avoid pointless nodes:

```python
# streamization/builder.py:93-107
def cat(self, xs: list, dim: int) -> Node:
    xs = [x for x in xs if x is not None]
    if len(xs) == 1:
        return xs[0]
    return self.g.call_function(torch.cat, (xs, dim))

def narrow(self, x: Node, dim: int, start, length) -> Node:
    return self.g.call_method("narrow", (x, dim, start, length))

def pad_time(self, x: Node, dim: int, rank: int, left, right, value: float = 0.0) -> Node:
    if isinstance(left, int) and isinstance(right, int) and left == 0 and right == 0:
        return x
    pad = [0, 0] * (rank - 1 - dim) + [left, right]
    kw = {} if value == 0.0 else {"value": value}
    return self.g.call_function(F.pad, (x, pad), kw)
```

`pad_time` pads `left / right` frames on the time dim `dim` only: `F.pad`'s pad list starts from the *last* dim, so `rank − 1 − dim` pairs of zeros go before the time entry (when time is the last dim it is just `[left, right]`, like the `[0, max_2]` of §1.1); the `value` kwarg is added only when the value is not 0 (the max-pool of §3.1).

### 1.5 `emit_copy`: copy as is, with two fixes

`emit_copy` moves the nodes that "need no memory" into the streaming graph: `CONST`, `POINTWISE`, `LAYOUT`, and `SYNC` nodes that are already aligned and need no delay line. By default it copies them as is, but two things break when streaming, so it fixes them first and then copies.

The flow: register the module first → rewrite the time length of a `view` / `reshape` if needed → everything else goes through `_copy_with`.

**Default: copy as is.** The last line:

```python
# streamization/builder.py:234
self.env[n] = self._copy_with(n, {})
```

copies this node of the original graph into the new one, with its arguments translated through `lookup` into their counterparts in the streaming graph, and records it in `env`. `relu`, `add`, `Linear` mostly go this way.

`_copy_with` copies the node with `node_copy`, looking each argument up in `local` first (`emit_sync` uses it to substitute the aligned branches, §1.8) and falling back to `lookup`; plain copies pass an empty dict:

```python
# streamization/builder.py:192-194
def _copy_with(self, n: Node, local: dict) -> Node:
    new = self.g.node_copy(n, lambda a: local[a] if a in local else self.lookup(a))
    return new
```

`lookup` is a lookup in `env`: original node → its counterpart in the streaming graph (a tuple found there raises an error; that is an RNN output, chapter 13):

```python
# streamization/builder.py:186-190
def lookup(self, n: Node):
    v = self.env[n]
    if isinstance(v, (tuple, list)):
        raise UnsupportedOpError(n.name, "tuple value used directly")
    return v
```

**Fix (a): in-place modules.**

```python
# streamization/builder.py:207
self._register_module_node(n)
```

`_register_module_node`:

```python
# streamization/builder.py:196-202
def _register_module_node(self, n: Node):
    if n.op == "call_module":
        m = self.gm.get_submodule(n.target)
        if getattr(m, "inplace", False):
            m = copy.copy(m)
            m.inplace = False
        self.root[n.target] = m
```

If this is a `call_module`, the submodule is put into the new graph's `root`. If it has `inplace=True` (e.g. `nn.ReLU(inplace=True)`), it is shallow-copied first and the copy's `inplace` is switched off. The original model is unchanged.

Why: many tensors in a streaming graph are views produced by `narrow` that share storage with a FIFO. An in-place op writes straight into that memory and could corrupt a state the next call still needs. Everything is switched to out-of-place: one extra tensor allocated, in exchange for safety.

Other in-place writes need no fix here: before the analysis, `inplace.out_of_place` (chapter 7) has already pointed the later readers at the write and kept it off other memory. `relu_`, `sigmoid_`, `tanh_` and `F.relu(y, inplace=True)` have become their out-of-place twins, which are exact. Anything else (`y.mul_(2)`, `out=y`) has a `clone` in front of it, so the copy stays in place — `y.clone().mul_(2)` — with exactly the semantics of the original, dtype included, while never touching a FIFO, the caller's chunk or a value computed earlier. Renaming it to `mul` would not be exact: `mul_` keeps `y`'s dtype, `mul` promotes, and some (`fill_`, `zero_`) have no out-of-place method at all.

**Fix (b): the time length of `view` / `reshape`.** The registry tags `view` / `reshape` with `rewrite_time_size` (chapter 9 §2.4). Offline, the `T` in the shape is the length of the whole network input; streaming, each call has only one chunk, and after a conv the number of output frames may even be smaller than the input's. Copying `view(B, 2, 2, 16)` as is would blow up in the warm-up call, which has only 4 frames.

So this part replaces the time entry of the shape by "how long this node's own input currently is":

```python
# streamization/builder.py:208-220
if spec.extra.get("rewrite_time_size") and spec.out_time_dim is not None:
    x = n.args[0]
    t_in = spec.time_dim
    shape = list(n.args[1:]) if len(n.args) > 2 or not isinstance(n.args[1], (tuple, list)) else list(n.args[1])
    as_tuple = len(n.args) == 2 and isinstance(n.args[1], (tuple, list))
    xn = self.lookup(x)
    shape = list(map_arg(shape, self.lookup))
    shape[spec.out_time_dim] = self.size(xn, t_in)
    args = (xn, tuple(shape)) if as_tuple else (xn, *shape)
    new = self.g.create_node(n.op, n.target, args, map_arg(n.kwargs, self.lookup), n.name)
    new.meta = dict(n.meta)
    self.env[n] = new
    return
```

Taken apart:

* `x` is the tensor being reshaped; `xn` is its counterpart node in the streaming graph.
* `shape` has to handle two spellings: `x.view(B, C, T)` → the arguments are spread out, use `n.args[1:]`; `x.view((B, C, T))` / `reshape(x, (B, C, T))` → the argument is one tuple, use `n.args[1]`.
* `map_arg(..., self.lookup)` translates whatever in the shape is still an FX node (e.g. the `B` taken out by a `getitem`) into a node of the new graph.
* `shape[out_time_dim] = size(xn, t_in)`: measure the input's actual length along time and write it into the time slot of the output shape. `t_in` is the input's time dim, `out_time_dim` the dim where the time axis sits after the view; a `LAYOUT` op may move the axis, so the two indices need not be equal.
* The node is rebuilt in its original calling form: a tuple stays a tuple, spread arguments stay spread.

**Summary.**

| order | when it sees | what it does |
|---|---|---|
| always | a `call_module` | registers it in `root`; with `inplace=True`, copies it and switches that off |
| then | a `view` / `reshape` tagged `rewrite_time_size` | replaces the time entry by `size(input, time dim)`, copies, done |
| otherwise | `relu`, `add`, `Linear`, ... | copies it as is with `_copy_with` |

### 1.6 `emit_window`: the FIFO as a graph

`emit_window` handles `WINDOW` nodes such as conv, pool and `F.pad`: it replaces them by a subgraph "FIFO → compute → keep only the determined frames → update the FIFO". The ①–⑤ marked in the code of §1.1 are these steps:

```
buf   = cat(state, x)                                   ① append the new frames to the FIFO
buf   = pad(buf, right = pr, value)       flush only    ①' the right padding past the end of the sequence
L     = size(buf, t)                                    ②
k_cnt = k_eff if flush else k_fwd
n_out = max(0, (L − k_cnt) // s + 1)                    ②  output frames fully determined this call
pb    = pad(buf, right = max(0, k_eff − L), value)      ③  let the compute step see at least k_eff frames
y     = narrow(compute(pb), t, 0, n_out)                ④  §1.7
consumed = n_out · s;   in flush consumed = min(consumed, L)
state'   = narrow(buf, t, consumed, L − consumed)       ⑤
```

```python
# streamization/builder.py:280-301
def emit_window(self, n: Node, info: NodeInfo):
    spec: TemporalSpec = info.spec
    t = spec.time_dim
    src = self._time_src(n, t)
    dec = spec.extra.get("int_state")         # buffer the dequantize's integer input instead
    x = self.lookup(dec.q if dec is not None else src)
    rank = len(self.infos[src.name].shape)
    st = info.states[0]
    v = spec.pad_value if dec is None else st.init_value
    buf = self.cat([self.state_in[st.name], x], t)
    if self.final and spec.pr > 0:
        buf = self.pad_time(buf, t, rank, 0, spec.pr, v)
    L = self.size(buf, t)
    k_cnt = spec.k_eff if self.final else spec.k_fwd
    n_out = self.max_(0, self.add(self.floordiv(self.sub(L, k_cnt), spec.s), 1))
    pb = self._decode(dec, self.pad_time(buf, t, rank, 0, self.max_(0, self.sub(spec.k_eff, L)), v))
    y_full = self.emit_window_compute(n, spec, pb)
    self.env[n] = self.narrow(y_full, t, 0, n_out)
    consumed = self.mul(n_out, spec.s)
    if self.final:                       # k < s may "consume" beyond the buffer during flush
        consumed = self.min_(consumed, L)
    self.state_out[st.name] = self.narrow(buf, t, consumed, self.sub(L, consumed))
```

| step | lines | what it does |
|---|---|---|
| setup | `builder.py:281-288` | the time-bearing input `x` (`_time_src`, `builder.py:318-323`), the layer's single `fifo` state `st`, the padding value `v` (`-inf` for max-pool, 0 otherwise) — for an integer state (below) `x` is the dequantize's integer input and `v` the integer padding |
| ① | `builder.py:276` | the frames left from last time, followed by the new frames (initially the state holds `pl` padding frames, chapter 6) |
| ①' | `builder.py:290-291` | flush only: append `pr` right-padding frames |
| ② | `builder.py:292-294` | the number of output frames fully determined this call, chapter 6's `N(T)` rule; forward counts with `k_fwd` so a layer with `k < s` never eats a block that has not fully arrived |
| ③ | `builder.py:295` | when `buf` is shorter than the kernel, pad it to `k_eff` frames so the conv does not fail; `n_out` is then necessarily 0 and the padded result is dropped in ④. For an integer state `_decode` then re-emits the dequantize on the padded buffer |
| ④ | `builder.py:296-297` | compute (§1.7), keep only the first `n_out` frames, and record them in `env` for downstream nodes |
| ⑤ | `builder.py:298-301` | drop the `n_out · s` frames that are used up; the rest becomes the new state, returned by `emit_output` (§1.3) |

**Integer state.** In a quantized graph (`docs/pt2e.md`) a conv's input is often `dequantize(q)`. Chapter 11 §1.5 then gives the FIFO `q`'s integer dtype and an integer padding value (`spec.extra["int_state"]`), and the only difference here is where the decode happens: `x` is `q` (line 258), `v` the integer padding (line 261), and `_decode` (`builder.py:303-308`) copies the original dequantize onto the padded buffer just before the compute (line 268). Dequantize is elementwise, so the compute sees the same values bit for bit; the state is a quarter of the bytes for int8, and the dequantize feeds the conv directly. Without a decoder `_decode` returns its input, which is the float path above.

**The flush graph (`final=True`) differs in three places** (chapter 6 §1.4):

1. **①' Right padding**: the sequence has ended, so the `pr` frames offline pads at the end appear only now; each layer adds its own.
2. **Count with `k_eff`**: no new frames will come, so everything computable is emitted. With `Conv1d(k=1, s=2)` holding 1 frame, forward waits for a second (`k_fwd = 2`), flush computes it right away (`k_eff = 1`).
3. **Clamp the consumption to `L`**: in the same example `n_out · s = 2` but buf holds 1 frame; without the clamp `narrow` fails (exercise E2).

### 1.7 The compute step: why wrapper modules

The `compute(pb)` of ④ cannot simply call the original conv: the original `Conv1d(padding=1)` would pad one frame at each end of the time axis by itself, but the left padding is already in the FIFO (the initial state) and the right padding is added by flush (①') — padding again would be wrong. On the other hand, the padding of a `Conv2d` on its *non-time* axis (e.g. frequency) must be kept. So the builder wraps it: **the original weights, with the time entry of the padding set to 0**.

```python
# streamization/wrappers.py:23-28
def zero_time(v, nd: int, ki: int) -> tuple:
    v = list(v) if isinstance(v, (tuple, list)) else [v] * nd
    if len(v) == 1 and nd > 1:
        v = v * nd
    v[ki] = 0
    return tuple(v)
```

`nd` is the number of spatial dims of the conv (1 or 2), `ki` is `TemporalSpec.kernel_index`: which entry of the padding tuple is time (chapter 7; 0 in 1-D). `padding=1` is first expanded to `[1] * nd`, then the time entry is set to 0: `(0,)` in 1-D, `(0, 1)` for a 2-D op whose time is the H axis.

```python
# streamization/wrappers.py:31-56
class StreamConv(nn.Module):
    """Conv with the time-axis padding removed (other spatial padding kept)."""

    def __init__(self, m: nn.Module, nd: int, ki: int):
        super().__init__()
        self.m = m
        self.nd, self.ki = nd, ki
        self.prepad = None
        if isinstance(m.padding, str):
            self.pad = (0,) * nd
            if m.padding == "same" and nd == 2:
                oi = 1 - ki
                total = m.dilation[oi] * (m.kernel_size[oi] - 1)
                l, r = total // 2, total - total // 2
                # F.pad order: last dim first
                self.prepad = [0, 0, 0, 0]
                pos = (nd - 1 - oi) * 2
                self.prepad[pos], self.prepad[pos + 1] = l, r
        else:
            self.pad = zero_time(m.padding, nd, ki)

    def forward(self, x):
        if self.prepad is not None:
            x = F.pad(x, self.prepad)
        m = self.m
        return _CONV[self.nd](x, m.weight, m.bias, m.stride, self.pad, m.dilation, m.groups)
```

* `self.m = m` stores **the original module**, not a copy: `forward` uses `m.weight` and `m.bias` directly, so the parameters are shared with the offline model (§1.9).
* In the usual case (`padding` is a number or a tuple) only the final `else` branch runs: `self.pad = zero_time(...)`.
* When `padding` is a string (`'valid'` / `'same'`), `F.conv`'s padding argument is all zeros; but a 2-D `'same'` still needs padding on the non-time axis, so the left/right amounts for that axis are computed (`prepad`) and applied with `F.pad` in `forward`. The time-axis padding of a 1-D `'same'` is, as in every other case, provided by the FIFO and flush.
* `forward` ends by calling `F.conv1d` / `F.conv2d` (`_CONV[nd]`) with the original module's stride, dilation and groups.

`StreamPool` (`wrappers.py:59-76`) is the same idea: time padding set to 0, `ceil_mode` always `False` (`ceil_mode` is dealt with in the registry, chapter 9). A max-pool's FIFO is padded with `-inf`, so padding frames can never be the maximum; with 0 an all-negative input would come out wrong (exercise E4).

Which computation ④ actually emits is decided by the note the registry left in
`spec.recipe_args["type"]` (chapter 7, chapter 9 §2.11). The code that reads that note is a
**recipe**, and the five built-in WINDOW recipes are in `registry/recipes/builtin.py`:

| `recipe_args["type"]` | emitted compute step |
|---|---|
| `conv_module` (`nn.Conv1d/2d`) | a `StreamConv` wrapper, called with `call_module` |
| `pool_module`, `pool_fn` (`nn.MaxPool1d`, `F.avg_pool1d`, ...) | a `StreamPool` wrapper |
| `conv_fn` (`F.conv1d(x, w, b, ...)`) | a call of the original function, with the padding argument passed through `zero_time` |
| `pad` (`F.pad`, `nn.ConstantPad1d`) | the original `F.pad` with the two time entries set to 0; if nothing is left, no node at all — `pb` is returned |

The last row deserves a remark: the registry treats `F.pad` as a window with `k = 1, s = 1` (chapter 9), whose time-axis padding frames are supplied by the FIFO (left) and flush (right), so the compute step is left with the non-time padding only.

Recipes live in the same registry as the handlers, keyed by `(Kind, recipe_args["type"])`.
`emit_window_compute` is that lookup; it wraps the prepared `pb` in an `EmitCtx` and hands it
to the recipe:

```python
# streamization/builder.py:310-316
def emit_window_compute(self, n: Node, spec: TemporalSpec, pb: Node) -> Node:
    """Hand the buffered, padded input to the op's registered recipe."""
    recipe = lookup_recipe(Kind.WINDOW, spec, n)
    return recipe(self._emit_ctx(n, spec, pb))

def _emit_ctx(self, n: Node, spec: TemporalSpec, x: Node, src: Node = None) -> EmitCtx:
    return EmitCtx(self, n, spec, x, src)
```

`EmitCtx` (`registry/recipes/emit.py:39-117`) is the `ec` of chapter 9 §2.11: **a recipe's workbench**.
The builder does not hand itself to the recipe; it wraps the small part a recipe is allowed to
use in this object — otherwise registering an op would mean first understanding `_Builder`'s
internal state.

| member | what for |
|---|---|
| `ec.x` | the prepared input, a node in the new graph. For WINDOW this is `pb`, the FIFO joined onto the chunk and padded if short; for CONVT / UPSAMPLE it is `x1`, padded to at least one frame (ch13) |
| `ec.node`, `ec.spec`, `ec.recipe_args` | the original node, its spec, and the note the handler left (the `spec.recipe_args` of ④ above -- one dict) |
| `ec.src` | the time-bearing input node of the original graph; `interpolate_fn` uses it for `copy_node({src: x})` |
| `ec.ki` | which entry of a padding tuple is time (`None` for the `pad` recipe, which has no time entry) |
| `ec.target`, `ec.name` | the original node's target and name, for building a wrapper's name |
| `ec.final` | is this the flush graph? |
| `ec.module()`, `ec.submodule(target)` | fetch a submodule from the *original* model |
| `ec.new_module(name, m)` | put a wrapper into `root`, uniquifying the name |
| `ec.keep_module(target)` | carry the original module over unchanged (`upsample_module` uses this) |
| `ec.lookup(n)`, `ec.value(v)` | original node → new node; a literal is left as it is (`conv_fn`'s bias may be `None`) |
| `ec.call_module`, `ec.call_function`, `ec.copy_node` | grow a node in the new graph |
| `ec.graph` | the new graph itself, for anything the above does not cover |
| `ec.err(reason)` | raise an `UnsupportedOpError` naming this node |

There is no `state_in` / `state_out` and no lengths: `emit_window` deals with those on either
side of the call (§1.6). A recipe therefore cannot see the FIFO, cannot see `n_out`, and does
not need to know which graph it is in — which is why one recipe serves both.

`root` is withheld too. Both graphs share one module dict (§1.9), so a recipe writing
`root["c1__stream"] = ...` would collide with the other graph's copy; it has to go through
`new_module`. For the same reason a recipe **must not modify a submodule of the original
model**: it runs twice, and one modification poisons the offline weights. To change the
padding, wrap it in a `StreamConv` — do not write `m.padding = 0`.

The `conv_module` recipe does exactly that:

```python
# streamization/registry/recipes/builtin.py:29-33
def conv_module(ec: EmitCtx):
    c = ec.recipe_args
    m = ec.submodule(c["target"])
    name = ec.new_module(f"{c['target']}__stream", StreamConv(m, c["nd"], ec.ki))
    return ec.call_module(name, (ec.x,))
```

An unregistered `recipe_args["type"]` raises `unknown window recipe <type>`, which is also what a third-party op gets if it declares a type but forgets the recipe.

A wrapper needs a name to be put into `root`; `new_module` picks one that is not taken yet:

```python
# streamization/builder.py:109-116
def new_module(self, name: str, m: nn.Module) -> str:
    name = name.replace(".", "_")
    base, i = name, 0
    while name in self.root:
        i += 1
        name = f"{base}_{i}"
    self.root[name] = m
    return name
```

`"c1__stream"`; dots in the original target (`"enc.conv"`) become underscores so that `GraphModule` does not read the name as a submodule path (chapter 2 §1.3); a taken name gets `_1`, `_2`, ... appended. That is why the wrapper of the same conv is called `c1__stream_1` in the flush graph (§1.9).

### 1.8 `emit_sync`: aligning branches

Multi-input ops (`add`, `cat`, `mul`, ...) are `SYNC`. As chapters 4 and 11 explained, two branches meeting at one op may deliver different numbers of frames per call. In the CRNN's residual `add = relu_1 + relu`, `relu_1` goes through one more layer `c2` (`pl = 1, k = 3`) and lags `relu` by one frame, so chapter 11 created a `sync` state `s2_add_sync_relu` for the `relu` branch, holding 1 frame in steady state.

What `emit_sync` does is straightforward:

1. For every time-bearing input: a branch with a sync state gets `buf = cat(state, x)`, one without uses `x`; record each length `L_i`.
2. `m = min(L_1, L_2, ...)`: the number of frames every branch has this time.
3. Each branch takes its first `m` frames; a branch with a state keeps the remaining `L_i − m` frames as its new state.
4. Copy the original op with the aligned inputs.

With the CRNN at hop 4 (`c1` emits 2 frames per call): in the first call `relu_1` still has 0 frames and `relu`'s buf has `0 + 1 = 1`, so `m = 0`, `add` outputs 0 frames and the state keeps 1; from then on `relu_1` has 2 frames and `relu`'s buf `1 + 2 = 3`, so `m = 2` and the state always keeps 1.

```python
# streamization/builder.py:253-277
def emit_sync(self, n: Node, info: NodeInfo):
    self._register_module_node(n)
    by_src = {st.name.split(f"_{n.name}_sync_", 1)[1]: st for st in info.states}
    local = {}
    bufs = []
    seen = set()
    for a in n.all_input_nodes:
        ia = self.infos[a.name]
        if a.name in seen or ia.spec is None or ia.spec.out_time_dim is None or ia.S is None:
            continue
        seen.add(a.name)
        t = ia.spec.out_time_dim
        st = by_src.get(a.name)
        dec = info.spec.extra.get("int_state", {}).get(a.name) if st is not None else None
        x = self.lookup(dec.q if dec is not None else a)
        buf = self.cat([self.state_in[st.name], x], t) if st is not None else x
        bufs.append((st, a, t, buf, self.size(buf, t), dec))
    m = None
    for *_, L, _ in bufs:
        m = L if m is None else self.min_(m, L)
    for st, a, t, buf, L, dec in bufs:
        local[a] = self._decode(dec, self.narrow(buf, t, 0, m))
        if st is not None:
            self.state_out[st.name] = self.narrow(buf, t, m, self.sub(L, m))
    self.env[n] = self._copy_with(n, local)
```

* `by_src`: finds which branch each state belongs to from its name. A sync state is named `s{i}_{node}_sync_{branch}` (chapter 11 §1.5), so splitting `s2_add_sync_relu` at `_add_sync_` gives `relu`.
* The loop skips three kinds of input: repeated ones (`x + x` is handled once), ones without a time axis (constants, integer nodes), and ones without a frame rate.
* The first `for` is step 1, the second step 2, the third step 3; the last line is step 4 — `_copy_with`'s `local` replaces the original input `relu` by `narrow(buf, 0, m)`, so the copied `add` adds the two aligned branches (§1.5).
* `dec`: when the branch is a dequantize and chapter 11 gave its delay line an integer state, `buf` holds the dequantize's integer input and `_decode` turns the aligned slice back into floats (as in §1.6).

A SYNC node with `needs_sync == False` (branches already in step) never gets here; it goes straight to `emit_copy` (§1.2).

### 1.9 Two graphs, one root

Finally, `build_graphs` puts it all together:

```python
# streamization/builder.py:518-529
def build_graphs(gm: GraphModule, an: Analysis) -> tuple:
    """Return (forward_gm, flush_gm) sharing one root dict of modules / parameters."""
    root: dict = {}
    fwd = _Builder(gm, an, final=False, root=root).build()
    fls = _Builder(gm, an, final=True, root=root).build()
    fwd.lint()
    fls.lint()
    fgm = GraphModule(root, fwd, class_name="StreamForward")
    lgm = GraphModule(root, fls, class_name="StreamFlush")
    fgm.eval()
    lgm.eval()
    return fgm, lgm
```

* Two `_Builder`s that differ only in `final`; each runs the whole `build()`, giving two independent graphs.
* Both share the same `root` dict. Each graph builds its own wrappers (`c1__stream` and `c1__stream_1`), but their `self.m` is the same original module; ordinary modules are registered under their original target (§1.5), and the second build merely overwrites `root["fc"]` with the same object. **Nothing is deep-copied**: the offline model, `forward_gm` and `flush_gm` share one set of parameters, and changing the original model's weights changes the streaming version too.
* `lint()` is the final well-formedness check (chapter 2 §1.5); then each graph is wrapped into a `GraphModule` (with a dict `root`, chapter 2 §1.3) and put in eval mode.

## 2. Where it lives in the code

| concept | code (`streamization/builder.py`) | here |
|---|---|---|
| what a builder carries | `builder.py:31-42` `_Builder.__init__` | §1.2 |
| the four steps | `builder.py:119-145` `build`, `builder.py:247-250` `emit_output` | §1.3 |
| dispatch by `Kind` | `builder.py:147-184` `_emit` (`get_attr` at `builder.py:152-155`, tuple `getitem` at `builder.py:160-162`) | §1.3 |
| integer arithmetic and constant folding | `builder.py:46-91` `size / sub / add / mul / floordiv / max_ / min_ / gt0` | §1.4 |
| tensor helpers | `builder.py:93-107` `cat / narrow / pad_time` | §1.4 |
| copying and the two fixes | `builder.py:186-194` `lookup / _copy_with`, `builder.py:196-202` `_register_module_node`, `builder.py:205-234` `emit_copy` | §1.5 |
| the window's FIFO subgraph | `builder.py:280-301` `emit_window`, `builder.py:318-323` `_time_src` | §1.6 |
| compute step and wrappers | `wrappers.py:23-28` `zero_time`, `wrappers.py:31-56` `StreamConv`, `wrappers.py:59-76` `StreamPool`, `builder.py:310-313` `emit_window_compute`, `registry/recipes/builtin.py` the recipes, `builder.py:109-116` `new_module` | §1.7 |
| aligning branches | `builder.py:253-277` `emit_sync` | §1.8 |
| two graphs, shared root | `builder.py:518-529` `build_graphs` | §1.9 |

## 3. Worked example

### 3.1 The generated CRNN forward, line by line

`examples/output/crnn/report.txt:33-99` is the CRNN's `result.forward_gm.code`. Its signature is the result of steps 1 and 2 of `build()`: the original placeholder, then chapter 11's five states:

```python
def forward(self, x, s0_c1_fifo, s1_c2_fifo, s2_add_sync_relu, s3_pool_fifo, s4_gru_h):
```

**The `c1` block** (`emit_window`, `k_eff = k_fwd = 5`, `s = 2`, time dim 2): the same five steps as §1.1, plus the `floordiv` and `mul` that stride 2 brings:

```python
cat = torch.cat([s0_c1_fifo, x], 2)        # ① buf = cat(state, x)                     §1.6
size = cat.size(2)                          # ② L
sub = size - 5                              #    L − k_fwd
floordiv = sub // 2                         #    // s                                    §1.4
add = floordiv + 1                          #    + 1
max_1 = max(0, add)                         #    n_out
sub_1 = 5 - size                            # ③ k_eff − L
max_2 = max(0, sub_1)                       #    pad so the conv sees at least k_eff frames
pad = torch.nn.functional.pad(cat, [0, max_2])                    # pad_time            §1.4
c1__stream = self.c1__stream(pad)           # ④ StreamConv: conv1d with padding=(0,)  §1.7
narrow = c1__stream.narrow(2, 0, max_1)     #    y = first n_out frames
mul = max_1 * 2                             # ⑤ consumed = n_out · s
sub_2 = size - mul                          #    L − consumed
narrow_1 = cat.narrow(2, mul, sub_2)        #    new FIFO state (returned as state #1)
```

**The `c2` block** (`k = 3`, `s = 1`): same structure, with `floordiv(…, 1)` and `mul(…, 1)` folded away (§1.4). Both relus are `emit_copy` (`relu = torch.relu(narrow)`).

**The `add` block** (`emit_sync`, §1.8): `relu_1` has no state, `relu` has `s2_add_sync_relu`:

```python
size_2 = relu_1.size(2)                                   # L of branch relu_1 (no state: buf is x)
cat_2 = torch.cat([s2_add_sync_relu, relu], 2)            # buf of branch relu = cat(state, x)
size_3 = cat_2.size(2)
min_1 = min(size_2, size_3)                               # m
narrow_4 = relu_1.narrow(2, 0, min_1)                     # branch 1 → first m frames
narrow_5 = cat_2.narrow(2, 0, min_1)                      # branch 2 → first m frames
sub_6 = size_3 - min_1
narrow_6 = cat_2.narrow(2, min_1, sub_6)                  # rest → new sync state
add_2 = narrow_4 + narrow_5                               # the original op, copied with local
```

**The `pool` block** (`emit_window` with `pad_value = -inf`): like `c1`, except that the pad carries `value = -inf` (`pad_time` adds `value` only when it is not 0, §1.4) and the compute is `StreamPool("max", …)` (§1.7):

```python
pad_2 = torch.nn.functional.pad(cat_3, [0, max_6], value = -inf)
pool__stream = self.pool__stream(pad_2)
```

The `transpose`, `gru`, `getitem`, `fc` lines belong to chapter 13 (`emit_rnn`) and to `emit_copy`; the final `return (fc, narrow_1, narrow_3, narrow_6, narrow_8, add_4)` is `emit_output`: the output followed by the five new states in `state_specs` order.

Checking §1.3's `meta["orig"]` and §1.9's sharing:

```python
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

Chapter 6's full toy model (Conv1d(1, 4, k=3, p=1) → ReLU → Conv1d(4, 1, k=3, p=1)) shows all three flush differences of §1.6:

```python
torch.manual_seed(0)
m = nn.Sequential(nn.Conv1d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv1d(4, 1, 3, padding=1)).eval()
r = streamize(m, torch.randn(1, 1, 12))
print(r.flush_gm.code)
```

The first layer only (the second has the same structure):

```python
def forward(self, input_1, s0__0_fifo, s1__2_fifo):
    cat = torch.cat([s0__0_fifo, input_1], 2)
    pad = torch.nn.functional.pad(cat, [0, 1])          # (1) inject the right padding pr = 1
    size = pad.size(2)
    sub = size - 3                                       # (2) k_cnt = k_eff = 3 (k_fwd is also 3 here)
    add = sub + 1
    max_1 = max(0, add)
    sub_1 = 3 - size
    max_2 = max(0, sub_1)
    pad_1 = torch.nn.functional.pad(pad, [0, max_2])
    _0__stream_1 = getattr(self, "0__stream_1")(pad_1)  # the wrapper's flush copy (§1.9)
    narrow = _0__stream_1.narrow(2, 0, max_1)
    min_1 = min(max_1, size)                             # (3) consumed = min(n_out·s, L)
    sub_2 = size - min_1
    narrow_1 = pad.narrow(2, min_1, sub_2)               # leftover state (narrowed from the padded buf)
    ...
```

The same block of the forward graph is `cat = …; size = cat.size(2); sub = size - 3; …; narrow_1 = cat.narrow(2, max_1, sub_2)`: no `pad(…, [0, 1])`, no `min`. After feeding 12 frames in chunks of 3, both FIFOs hold 2 frames (`[(1, 1, 2), (1, 4, 2)]`). At flush the first layer's buffer becomes `2 + 0 + 1 = 3` frames → 1 frame out; the second layer's becomes `2 + 1 + 1 = 4` frames → 2 frames out: the 2 tail frames reported in chapter 1.

## 4. Exercises

**E1.** In the CRNN code the `c2` block has no `floordiv` and no `mul` node, while `c1` has both. Which lines of §1.4 cause that? What would happen if `c2` had `stride=3`?

<details><summary>Answer</summary>

The `if isinstance(b, int) and b == 1: return a` in `floordiv` (`builder.py:74-75`) and the same `b == 1` branch in `mul` (`builder.py:67-68`), so with `s = 1` both nodes vanish; `add(…, 1)` still creates a node, because only adding 0 is skipped. With `stride=3` the block would contain `floordiv = sub_3 // 3` and `mul = max_3 * 3`, just like `c1` with `2` replaced by `3`. (In the CRNN itself this change would be rejected before the builder: the residual add would add `relu` at `S = 2` to `relu_1` at `S = 6`, so try it on a chain without a skip connection.)
</details>

**E2.** Streamize `nn.Sequential(nn.Conv1d(2, 2, 1, stride=2))` on a 7-frame input, feed `[0:3]`, `[3:6]`, then `flush(x[..., 6:])`. Predict the frames emitted per call and explain why the flush graph needs `min(consumed, L)`.

<details><summary>Answer</summary>

`k_eff = 1`, `k_fwd = 2`. Forward: 3 frames → `n_out = (3 − 2)//2 + 1 = 1`, state keeps `3 − 2 = 1`; then `L = 4` → 2 frames, state 0. Flush: `L = 1`, `k_cnt = k_eff = 1` → `n_out = (1 − 1)//2 + 1 = 1`, but `consumed = 2 > L`; without the clamp `narrow(buf, 2, −1)` would fail. In total `1 + 2 + 1 = 4` frames, the offline `Conv1d(k=1, s=2)` output for 7 frames (`(7 − 1)//2 + 1 = 4`).

```python
torch.manual_seed(0)
m = nn.Sequential(nn.Conv1d(2, 2, 1, stride=2)).eval()
x = torch.randn(1, 2, 7)
r = streamize(m, x)
st = r.init_state(); outs = []
for a, b in [(0, 3), (3, 6)]:
    y, *st = r.forward_gm(x[..., a:b], *st); outs.append(y)
    print("forward", b - a, "->", y.shape[-1], "| FIFO", st[0].shape[-1])
y, *st = r.flush_gm(x[..., 6:], *st); outs.append(y)
print("flush", x.shape[-1] - 6, "->", y.shape[-1])
print(torch.allclose(torch.cat(outs, -1), m(x), atol=1e-6), m(x).shape[-1])
print([l.strip() for l in r.flush_gm.code.split("\n") if "min(" in l])
```

```
forward 3 -> 1 | FIFO 1
forward 3 -> 2 | FIFO 0
flush 1 -> 1
True 4
['min_1 = min(mul, size);  mul = None']
```

The last line is the flush graph's `min(consumed, L)` (`mul` is `n_out · s`, `size` is `L`).
</details>

**E3.** Why does the flush graph have `c1__stream_1` but share the very same `fc` with the forward graph?

<details><summary>Answer</summary>

Wrappers are registered through `new_module` (§1.7): each graph builds a new `StreamConv`, and the name gets `_1` when taken, so each graph has its own wrapper (sharing `m` and its parameters). Ordinary modules are stored under their original target by `_register_module_node` (§1.5); the second build just overwrites `root["fc"]` with the same object — one entry, used by two graphs. (`gru` is registered under its original target as well, by chapter 13's `emit_rnn`.)
</details>

**E4.** `s3_pool_fifo` has `init_value = -inf`. Find the three places that make sure `-inf` is handled correctly.

<details><summary>Answer</summary>

(1) `init_state` fills the initial FIFO with `spec.init_value` (`temporal.py:196-197`, chapter 6); (2) `emit_window` passes `v = spec.pad_value` to both `pad_time` calls (§1.6), and `pad_time` adds the `value` kwarg when the value is not 0 (§1.4), hence `pad_2 = F.pad(cat_3, [0, max_6], value = -inf)`; (3) `StreamPool` zeroes the time padding (`wrappers.py:66`), so `max_pool1d` never pads with zeros itself. `tests/test_window.py:53-56` checks this with an all-negative input.
</details>

## Next

[Chapter 13 — The builder II: RNN, transposed conv, upsample, crop](ch13_builder_rnn_convt_upsample_crop.md): emitters that need more than `cat → compute → narrow` — the empty-chunk gate of RNNs, and the overlap-add tail / drop / hold of transposed convolutions.
