# Chapter 2 — A `torch.fx` primer (only what this repo needs)

[← Table of contents](table_of_content.md) · 中文版：[ch02_torch_fx_primer_zh.md](ch02_torch_fx_primer_zh.md) · Next: [Chapter 3 — Receptive field of a single-path network](ch03_receptive_field_single_path.md)

## Goal

* Read an `fx.Graph`: the six node `op`s, `target / args / kwargs / users / meta`, and topological order.
* Know the four `fx` mechanisms this repo builds on: `symbolic_trace`, `ShapeProp` / `Interpreter`,
  building a new `Graph` node by node (`node_copy`, `placeholder`, `call_*`, `output`, `lint`), and `map_arg`.
* Understand why a streaming graph is allowed to contain plain Python integers (`size`, `operator.sub`, `max`).

Prerequisites: [Chapter 1](ch01_overview.md). No prior `torch.fx` knowledge.

## 1. Concept

### 1.1 Tracing: from `nn.Module` to `Graph`

`fx.symbolic_trace(model)` runs `forward` once with a *proxy* instead of a tensor and records every operation
into a `Graph` of `Node`s. The result is a `GraphModule`: a real `nn.Module` whose `forward` is *generated*
from the graph (`gm.code`) and whose submodules / parameters are the original ones.

Every `Node` has

| attribute | meaning |
|---|---|
| `op` | one of `placeholder` (input), `get_attr` (parameter / buffer), `call_module` (`self.c1(x)`), `call_function` (`torch.relu`, `operator.add`), `call_method` (`x.transpose(1, 2)`), `output` |
| `target` | the submodule path (`"c1"`), the function object (`torch.relu`), the method name (`"transpose"`), or the input name |
| `args`, `kwargs` | the call arguments; other `Node`s appear *by reference*, constants (`1, 2`) as plain Python values |
| `all_input_nodes` | the `Node`s referenced anywhere in `args`/`kwargs` (deduplicated) |
| `users` | the nodes that consume this node's value |
| `name` | unique identifier (`c1`, `relu`, `relu_1`, `getitem`, ...) |
| `meta` | a free dict; `ShapeProp` writes `meta["tensor_meta"]`, this repo writes `meta["orig"]` |

`gm.graph.nodes` iterates in **topological order** (every node after all its inputs), which is why the analysis
passes of this repo are simple `for n in gm.graph.nodes` loops with no dependency bookkeeping.

### 1.2 `ShapeProp` and `Interpreter`

`fx.Interpreter(gm).run(*args)` executes a graph node by node in Python; overriding `run_node` lets you observe
or replace every node's result. `ShapeProp` is the stock subclass that records each node's output shape / dtype
into `n.meta["tensor_meta"]`. This repo uses both:

* `axis.py` runs `ShapeProp` three times (length `L`, `2L` / `L+d`, batch `B+1`) and takes "the unique dim whose
  size changes with `L`" as the time axis of every node (chapter 8);
* `report.py` runs an `Interpreter` subclass over the *streaming* graph to measure the working buffer (chapter 14).

### 1.3 Building a new graph

The builder never mutates the traced graph; it creates a fresh `fx.Graph` and fills it:

* `g.placeholder(name)`, `g.call_function(fn, args)`, `g.call_method("narrow", (x, dim, start, len))`,
  `g.call_module("c1__stream", (x,))`, `g.output(value)` — each returns the new `Node`;
* `g.node_copy(old_node, lookup)` copies a node from another graph, calling `lookup(old_arg_node)` to translate
  every `Node` argument into the new graph (the builder keeps an `env: old -> new` dict for that);
* `map_arg(obj, fn)` applies `fn` to every `Node` inside a nested `args` structure (tuples, lists, dicts) and
  leaves constants alone;
* `g.lint()` checks the graph is well formed (all args defined before use, topological);
* `GraphModule(root, g)` binds the graph to a module / dict of submodules and generates `forward`.

### 1.4 Why Python ints are allowed in the graph

The streaming `forward` needs *dynamic* lengths: during warm-up a FIFO grows, chunk lengths may vary, and the
number of emitted frames is `max(0, (L - k) // s + 1)` with `L = cat.size(2)`. In an `fx` graph these are just
nodes whose value is a Python `int`: `call_method size`, `call_function operator.sub / floordiv / max`. Because
`GraphModule.forward` is executed *eagerly* by the Python interpreter, an int-valued node is as legal as a
tensor-valued one. The registry classifies such nodes as `CONST` (no time axis), optionally tagged `dyn_time`
when the int depends on the sequence length (`registry.py:596-613`), so that a `view(B, T, C)` with `T` taken
from `x.size(1)` is accepted while a hard-coded `T` is not (chapter 8).

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| tracing | `streamization/__init__.py:27` `fx.symbolic_trace(model)` | only if you passed an `nn.Module` |
| `ShapeProp` subclass | `streamization/axis.py:28-56` `_Prop(ShapeProp)` | overrides `run_node`; names the failing node; records tuple outputs |
| three `ShapeProp` runs | `streamization/axis.py:129-158` `_propagate_all` | length `L`, then `2L` (or `L+d`), then batch `B+1` |
| "dim that varies with L" | `streamization/axis.py:90-100` `_varying_dim` | reads the recorded shapes |
| topological walks | `streamization/analysis.py:302-303, 335-336` | `for name in order: _pass_rf(...)` / `_pass_counts(...)` |
| the builder | `streamization/builder.py:139-149` `_Builder.__init__` | `self.g = Graph()`, `self.env`, `state_in`, `state_out` |
| int-node helpers | `streamization/builder.py:156-198` `size / sub / add / mul / floordiv / max_ / min_ / gt0` | fold constants, else emit `call_function` |
| main loop | `streamization/builder.py:226-247` `_Builder.build` | placeholders first, then `_emit` per node, tags `meta["orig"]` |
| dispatch by `Kind` | `streamization/builder.py:249-279` `_Builder._emit` | `emit_copy / emit_sync / emit_window / ...` |
| `node_copy` + lookup | `streamization/builder.py:281-289` `lookup`, `_copy_with` | translate old args to new nodes |
| `map_arg` | `streamization/builder.py:304, 324` | in `emit_copy` and `emit_output` |
| `graph.lint`, `GraphModule` | `streamization/builder.py:596-607` `build_graphs` | forward and flush graphs share one `root` dict |
| `Interpreter` subclass | `streamization/report.py:18-34` `_LiveTracker(fx.Interpreter)` | records the storages each node's output owns |
| int nodes in the registry | `streamization/registry.py:596-613` `_size`, `_int_arith` | `CONST`, `dyn_time` |

The `ShapeProp` subclass — it is `fx.Interpreter.run_node` plus metadata extraction:

```python
# streamization/axis.py:35-56
def run_node(self, n):
    try:
        result = fx.Interpreter.run_node(self, n)
    except (UnsupportedOpError, AxisTrackingError):
        raise
    except Exception as e:
        msg = str(e).split("\n")[0]
        raise AxisTrackingError(n.name, f"fails when the {self.what} ({type(e).__name__}: {msg})") from e
    ...
    meta = map_aggregate(result, extract)      # TensorMetadata for every tensor leaf (tuples too)
    if found:
        n.meta["tensor_meta"] = meta
    n.meta["type"] = type(result)
    return result
```

The builder's main loop — a new graph, original placeholders first, then one placeholder per state, then every
node re-emitted in topological order; every new node remembers which original node it came from:

```python
# streamization/builder.py:226-247
def build(self) -> Graph:
    g = self.g
    order = list(self.gm.graph.nodes)
    for n in order:
        if n.op == "placeholder":
            self.env[n] = g.placeholder(n.name)
            self.env[n].meta = dict(n.meta)
    for st in self.an.state_specs:
        self.state_in[st.name] = g.placeholder(st.name)
    for n in order:
        ...
        before = set(g.nodes)
        self._emit(n)
        for new in g.nodes:
            if new not in before:
                new.meta["orig"] = n.name
    return g
```

Copying an untouched node into the new graph is one `node_copy` with a lookup that consults `env`, with an
optional `local` override used by `emit_sync` to substitute the delayed inputs:

```python
# streamization/builder.py:281-289
def lookup(self, n: Node):
    v = self.env[n]
    if isinstance(v, (tuple, list)):
        raise UnsupportedOpError(n.name, "tuple value used directly")
    return v

def _copy_with(self, n: Node, local: dict) -> Node:
    new = self.g.node_copy(n, lambda a: local[a] if a in local else self.lookup(a))
    return new
```

Finally both graphs are linted and wrapped:

```python
# streamization/builder.py:596-607
def build_graphs(gm: GraphModule, an: Analysis) -> tuple:
    root: dict = {}
    fwd = _Builder(gm, an, final=False, root=root).build()
    fls = _Builder(gm, an, final=True, root=root).build()
    fwd.lint()
    fls.lint()
    fgm = GraphModule(root, fwd, class_name="StreamForward")
    lgm = GraphModule(root, fls, class_name="StreamFlush")
```

## 3. Worked example

### 3.1 The traced CRNN graph

```python
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0, "examples")
import torch, torch.fx as fx
from crnn import CRNN
gm = fx.symbolic_trace(CRNN().eval())
print(gm.graph)          # gm.graph.print_tabular() prints the same as a table but needs `pip install tabulate`
```

```
graph():
    %x : [num_users=1] = placeholder[target=x]
    %c1 : [num_users=1] = call_module[target=c1](args = (%x,), kwargs = {})
    %relu : [num_users=2] = call_function[target=torch.relu](args = (%c1,), kwargs = {})
    %c2 : [num_users=1] = call_module[target=c2](args = (%relu,), kwargs = {})
    %relu_1 : [num_users=1] = call_function[target=torch.relu](args = (%c2,), kwargs = {})
    %add : [num_users=1] = call_function[target=operator.add](args = (%relu_1, %relu), kwargs = {})
    %pool : [num_users=1] = call_module[target=pool](args = (%add,), kwargs = {})
    %transpose : [num_users=1] = call_method[target=transpose](args = (%pool, 1, 2), kwargs = {})
    %gru : [num_users=2] = call_module[target=gru](args = (%transpose,), kwargs = {})
    %getitem : [num_users=1] = call_function[target=operator.getitem](args = (%gru, 0), kwargs = {})
    %getitem_1 : [num_users=0] = call_function[target=operator.getitem](args = (%gru, 1), kwargs = {})
    %fc : [num_users=1] = call_module[target=fc](args = (%getitem,), kwargs = {})
    return fc
```

Things to notice: `relu` has two users (`c2` and `add`) — that fan-out is the residual branch chapter 4 will
have to align; `y, _ = self.gru(...)` became one `call_module` plus two `getitem`s (`getitem_1` is dead,
`num_users=0`); `transpose(1, 2)` carries its integer arguments inline. The same graph as generated code:

```python
print(gm.code)
```

```python
def forward(self, x):
    c1 = self.c1(x);  x = None
    relu = torch.relu(c1);  c1 = None
    c2 = self.c2(relu)
    relu_1 = torch.relu(c2);  c2 = None
    add = relu_1 + relu;  relu_1 = relu = None
    pool = self.pool(add);  add = None
    transpose = pool.transpose(1, 2);  pool = None
    gru = self.gru(transpose);  transpose = None
    getitem = gru[0]
    getitem_1 = gru[1];  gru = getitem_1 = None
    fc = self.fc(getitem);  getitem = None
    return fc
```

### 3.2 Node attributes and `ShapeProp`

```python
for n in gm.graph.nodes:
    print(f"{n.name:10s} op={n.op:14s} target={str(n.target):20s} args={n.args} users={[u.name for u in n.users]}")
```

```
x          op=placeholder    target=x                    args=() users=['c1']
c1         op=call_module    target=c1                   args=(x,) users=['relu']
relu       op=call_function  target=<built-in method relu of type object at 0x10d4a4a18> args=(c1,) users=['c2', 'add']
add        op=call_function  target=<built-in function add>        args=(relu_1, relu) users=['pool']
transpose  op=call_method    target=transpose            args=(pool, 1, 2) users=['gru']
gru        op=call_module    target=gru                  args=(transpose,) users=['getitem', 'getitem_1']
getitem_1  op=call_function  target=<built-in function getitem>    args=(gru, 1) users=[]
output     op=output         target=output               args=(fc,) users=[]
```

(abridged). After one `ShapeProp` run, every node knows its output shape — including the GRU's tuple output:

```python
from torch.fx.passes.shape_prop import ShapeProp
ShapeProp(gm).propagate(torch.randn(1, 1, 256))
for n in gm.graph.nodes:
    tm = n.meta.get("tensor_meta")
    print(n.name, tuple(tm.shape) if hasattr(tm, "shape") else [tuple(t.shape) for t in tm])
```

```
x (1, 1, 256)
c1 (1, 8, 128)
...
pool (1, 8, 64)
transpose (1, 64, 8)
gru [(1, 64, 16), (1, 1, 16)]
getitem (1, 64, 16)
fc (1, 64, 4)
```

Run it again with length 512 and the only dim that changes is dim 2 for `x..pool`, dim 1 for
`transpose..fc`, and `(dim 1, none)` for the GRU tuple — exactly the information `axis.py` needs to follow the
time axis through the `transpose`. That is the whole idea of chapter 8.

### 3.3 Building a graph by hand, and `node_copy`

```python
import operator, torch.nn as nn
g = fx.Graph()
p = g.placeholder("x")
s = g.call_method("size", (p, 2))               # a Python int node
sub = g.call_function(operator.sub, (s, 3))       # another int node
y = g.call_method("narrow", (p, 2, 0, sub))
g.output(y)
g.lint()
small = fx.GraphModule(nn.Module(), g)
print(small.code); print(small(torch.randn(1, 1, 10)).shape)
```

```python
def forward(self, x):
    size = x.size(2)
    sub = size - 3;  size = None
    narrow = x.narrow(2, 0, sub);  x = sub = None
    return narrow
torch.Size([1, 1, 7])
```

This is the shape of every window emitted by the builder: `cat(state, x)` → `size` → integer arithmetic →
compute → `narrow`. Copying a whole graph with `node_copy` and an `env` dict is a five-line loop:

```python
from torch.fx.node import map_arg
g2, env = fx.Graph(), {}
for n in gm.graph.nodes:
    if n.op == "output":
        g2.output(map_arg(n.args[0], lambda a: env[a])); break
    env[n] = g2.node_copy(n, lambda a: env[a])
g2.lint()
x = torch.randn(1, 1, 256)
print(torch.allclose(fx.GraphModule(gm, g2)(x), gm(x)))      # True
print(map_arg((1, [p, 2], {"k": p}), lambda n: "N"))         # (1, ['N', 2], {'k': 'N'})
```

`GraphModule(gm, g2)` reuses `gm` as the *root* so `call_module` targets like `"c1"` resolve to the original
submodules; the builder instead collects the modules it needs into a fresh `root` dict (`builder.py:216-223`
`new_module`, wrapping convs in `_StreamConv`, `builder.py:42`).

### 3.4 The generated streaming graph

`examples/output/crnn/report.txt:33-99` is `result.forward_gm.code`. Its signature adds one placeholder per
state, and the `c1` block is the hand-built pattern above with the padding and the FIFO update added:

```python
# examples/output/crnn/report.txt:33-47
def forward(self, x, s0_c1_fifo, s1_c2_fifo, s2_add_sync_relu, s3_pool_fifo, s4_gru_h):
    cat = torch.cat([s0_c1_fifo, x], 2);  s0_c1_fifo = x = None
    size = cat.size(2)
    sub = size - 5
    floordiv = sub // 2;  sub = None
    add = floordiv + 1;  floordiv = None
    max_1 = max(0, add);  add = None
    sub_1 = 5 - size
    max_2 = max(0, sub_1);  sub_1 = None
    pad = torch.nn.functional.pad(cat, [0, max_2]);  max_2 = None
    c1__stream = self.c1__stream(pad);  pad = None
    narrow = c1__stream.narrow(2, 0, max_1);  c1__stream = None
    mul = max_1 * 2;  max_1 = None
    sub_2 = size - mul;  size = None
    narrow_1 = cat.narrow(2, mul, sub_2);  cat = mul = sub_2 = None
```

and the last line returns the output *and* every new state (`report.txt:99`):

```python
    return (fc, narrow_1, narrow_3, narrow_6, narrow_8, add_4)
```

`max_1 = max(0, (L - 5) // 2 + 1)` is the number of frames `c1` can emit from an `L`-frame buffer; `narrow_1`
is the new FIFO (everything after the `2·max_1` consumed frames); `c1__stream` is the `_StreamConv` wrapper
that runs the conv with time padding set to 0. Chapter 12 reads the whole function line by line.

An `Interpreter` subclass that prints every node's shape while running is all `_LiveTracker` does, except that it
records storage pointers instead of shapes:

```python
class Tr(fx.Interpreter):
    def run_node(self, n):
        out = super().run_node(n)
        if isinstance(out, torch.Tensor): print(f"  {n.name:10s} {tuple(out.shape)}")
        return out
Tr(gm).run(x)      #   x (1, 1, 256) / c1 (1, 8, 128) / ... / fc (1, 64, 4)
```

## 4. Exercises

**E1.** In the traced CRNN graph, which node has `num_users=0`, and why does `streamize` not have to remove it?

<details><summary>Answer</summary>

`getitem_1` (`gru[1]`, the final hidden state that `forward` discards with `_`). Dead nodes are harmless: the
builder copies them (`emit_copy`), and the generated code simply assigns and drops them
(`getitem_1 = gru[1];  gru = getitem_1 = None`). In fact the builder *uses* `gru[1]`: `report.txt:92-97` reads
`getitem_1` to compute the new hidden state `add_4`.
</details>

**E2.** Trace `nn.Sequential(nn.Conv1d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv1d(4, 1, 3, padding=1))` and print
the graph. What are the node names and `target`s? Why does the placeholder have a different name than in the CRNN?

<details><summary>Answer</summary>

`input_1` (placeholder — `nn.Sequential.forward(self, input)` names its argument `input`, and `fx` appends a
suffix to avoid clashing with the builtin), then `_0`, `_1`, `_2` (`call_module` with targets `"0"`, `"1"`, `"2"`,
the `Sequential` child names), then `output`. This is why chapter 6's toy model has states called
`s0__0_fifo` and `s1__2_fifo`.
</details>

**E3.** Write an `fx.Interpreter` subclass that counts how many nodes of each `op` are executed in
`result.forward_gm` for the CRNN (one call at hop 4). How many `call_function` nodes are integer arithmetic?

<details><summary>Answer</summary>

```python
import collections
from streamization import streamize
res = streamize(gm, torch.randn(1, 1, 256))
class Count(fx.Interpreter):
    def __init__(self, gm): super().__init__(gm); self.c = collections.Counter()
    def run_node(self, n):
        out = super().run_node(n); self.c[(n.op, type(out).__name__)] += 1; return out
it = Count(res.forward_gm); it.run(torch.randn(1, 1, 4), *res.init_state())
print(it.c)
```

Running it prints 6 placeholders, 5 `call_module` (4 tensors + the GRU tuple), 16 tensor-valued `call_function`, and **26** `call_function`
nodes that return an `int` plus one `bool` (`gt`) — `sub`, `floordiv`, `add`, `max`, `min`, `mul`: more than a third of the
72-node graph is length bookkeeping (plus 6 int-valued `size` `call_method`s).
</details>

**E4.** Why can `_Prop.run_node` (`axis.py:35-56`) not simply call `super().run_node(n)`?

<details><summary>Answer</summary>

`ShapeProp.run_node` already wraps exceptions in its own `RuntimeError("ShapeProp error for: ...")` and
stores only tensor metadata; `_Prop` needs the *bare* exception to turn it into an `AxisTrackingError` naming
the node (without the interpreter's "While executing ..." traceback noise), and it needs `map_aggregate` so
tuple outputs (RNNs) get per-leaf `TensorMetadata`. So it calls `fx.Interpreter.run_node` directly and
re-implements the metadata part.
</details>

## Next

[Chapter 3 — Receptive field of a single-path network](ch03_receptive_field_single_path.md): the Distill
arithmetic and how it becomes the `S, a, b` columns of the report.
