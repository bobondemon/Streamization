# Chapter 2 — A `torch.fx` primer

[← Table of contents](table_of_content.md) · 中文版：[ch02_torch_fx_primer_zh.md](ch02_torch_fx_primer_zh.md) · Next: [Chapter 3 — Receptive field of a single-path network](ch03_receptive_field_single_path.md)

## Goal

* Know how `fx.symbolic_trace` turns an `nn.Module` into a `GraphModule`, and which `forward`s cannot be traced.
* Read an `fx.Graph`: the six node `op`s, `target / args / kwargs / users / meta`, topological order, tuple outputs
  and `getitem`.
* Understand that a `GraphModule` is graph + root + a `forward` generated from the graph, and why editing the graph
  needs `recompile()`.
* Use `fx.Interpreter` to execute a graph node by node, overriding `run_node` / `call_*` to observe or replace
  results; `ShapeProp` is exactly such a subclass.
* Know the two ways of changing a graph: editing it in place, and building a new one with
  `placeholder / call_* / create_node / node_copy / map_arg / output / lint`.
* Understand why a graph may contain nodes whose value is a plain Python `int`.

This chapter is about `torch.fx` itself. *How* this repo uses these tools — `ShapeProp` to find the time axis
(chapter 8), the builder that constructs the streaming graphs (chapters 12–13), an `Interpreter` that measures the
working buffer (chapter 14) — is left to those chapters; §2 is only a pointer table.

Prerequisites: [Chapter 1](ch01_overview.md). No prior `torch.fx` knowledge.

## 1. Concept

### 1.1 Tracing: from `nn.Module` to `GraphModule`

`fx.symbolic_trace(model)` calls `forward` once with a *proxy* in place of the tensor. A proxy has no value; every
operation applied to it — calling a submodule, a `torch` function, a tensor method, a Python operator — is not
computed but recorded as a `Node` in a `Graph`. The result is a `GraphModule` (§1.3).

**Leaf modules.** The default tracer treats the built-in `torch.nn` modules (`Conv1d`, `GRU`, `Linear`, ...) as
*leaves*: the whole call becomes a single `call_module` node and is not traced into. A custom `nn.Module` is
*inlined*: the tracer follows its `forward`, and its submodules show up under dotted paths (`"b.conv"`) (§3.1). So a
conv is always one node in the graph, never an unfold + matmul.

**Limits.** A proxy has no value, so Python control flow that depends on tensor *values* (`if x.sum() > 0:`)
cannot be traced and raises `TraceError`. Reading *shapes* is fine: `x.shape` and `x.size(2)` return proxies too,
and the integer arithmetic that follows becomes nodes (§1.6, §3.3). A model that does not trace can have its
`forward` rewritten, or be traced with your own `fx.Tracer` subclass; the resulting `GraphModule` can then be passed
to `streamize`.

### 1.2 `Graph` and `Node`

A `Graph` is a sequence of `Node`s. Every `Node` has

| attribute | meaning |
|---|---|
| `op` | one of `placeholder` (input), `get_attr` (parameter / buffer), `call_module` (`self.c1(x)`), `call_function` (`torch.relu`, `operator.add`), `call_method` (`x.transpose(1, 2)`), `output` (the return value) |
| `target` | the submodule path (`"c1"`), the function object (`torch.relu`), the method name (`"transpose"`), or the input name |
| `args`, `kwargs` | the call arguments; other `Node`s appear *by reference*, constants (`1, 2`) as plain Python values |
| `all_input_nodes` | the `Node`s referenced anywhere in `args`/`kwargs` (deduplicated) |
| `users` | the nodes that consume this node's value (`num_users` in `print(graph)` is `len(users)`) |
| `name` | unique identifier (`c1`, `relu`, `relu_1`, `getitem`, ...), also the variable name in the generated code |
| `meta` | a free dict; passes use it to hand information to each other (e.g. `ShapeProp` writes `meta["tensor_meta"]`) |

Points worth knowing:

* **Edges live in `args`.** There is no separate edge object: `add.args = (relu_1, relu)` *is* two edges. `users`
  is the reverse index, maintained by `fx` automatically (it updates when you assign `n.args`).
* **Topological order.** `graph.nodes` iterates in insertion order (the nodes form a doubly linked list,
  `n.prev` / `n.next`), and a valid graph guarantees every node comes after all of its inputs (`g.lint()` checks
  it). So "do something for every node, with its inputs already handled" is just a `for n in graph.nodes` loop.
* **Tuple outputs.** A module that returns a tuple (`GRU`, `LSTM`) is one `call_module` node whose value is the
  whole tuple; Python unpacking `y, _ = self.gru(...)` becomes one `operator.getitem` `call_function` per element.
  The unused one (`_`) stays in the graph as a dead node with `num_users=0` — `symbolic_trace` does no dead-code
  elimination.

### 1.3 `GraphModule`

`fx.GraphModule(root, graph)` is a real `nn.Module`:

* **`root`** supplies the targets of `call_module` / `get_attr`. It is either an `nn.Module` (the submodules /
  parameters the graph refers to are taken from it by path) or a dict `{"path": module}` (dots in a path create the
  intermediate `Module`s). **No deepcopy**: `symbolic_trace(model).c1 is model.c1`, the parameters are shared.
* **`forward` is generated.** A `GraphModule` turns its graph into Python source (`gm.code`) and `exec`s it as
  `forward`. Hence **editing `gm.graph` in place does not take effect by itself**: you must call `gm.recompile()`,
  otherwise the old code keeps running (§3.5). Building a new `GraphModule` from a new graph has no such issue.

### 1.4 `Interpreter` and `ShapeProp`

`fx.Interpreter(gm).run(*args)` does not use the generated code; it executes the nodes one by one in Python, in
topological order: fetch the inputs from `self.env` (a node → value dict), call `run_node(n)`, store the result in
`self.env[n]`. `run_node` dispatches on `n.op` to the method of the same name:
`placeholder / get_attr / call_function / call_method / call_module / output`. That gives two override points:

* **`run_node(n)`** sees every node — good for *observing*: printing shapes, recording storages, counting
  (§3.4, exercise E3);
* **`call_function(target, args, kwargs)`** and friends intercept one kind of op — good for *replacing*: e.g.
  running `F.gelu` wherever the graph says `torch.relu`, without touching the graph (§3.4).

`ShapeProp` (`torch.fx.passes.shape_prop`) is the stock subclass: `ShapeProp(gm).propagate(*args)` is `run`, and its
`run_node` stores each output's shape / dtype / stride as a `TensorMetadata` in `n.meta["tensor_meta"]`. Tuple
outputs are converted leaf by leaf with `map_aggregate`, so a GRU node's `tensor_meta` is a tuple of
`TensorMetadata`. One side effect to know about: on any exception it first `traceback.print_exc()`s the full
traceback, then raises a `RuntimeError("ShapeProp error for: node=...")` instead (exercise E4).

### 1.5 Changing a graph: in place vs. building a new one

**In place.** Nodes are mutable: assign `n.target`, `n.args`, call `n.replace_all_uses_with(new)`,
`g.erase_node(n)`, `g.eliminate_dead_code()`; insert new nodes at a given spot with `with g.inserting_after(n): ...`.
Then `gm.recompile()`. Fine for small edits.

**A new graph.** Start from an empty `g = fx.Graph()` and append nodes; every call returns the new `Node`, and putting
it into a later call's `args` is what draws an edge:

* `g.placeholder(name)` — a new input;
* `g.call_function(fn, args, kwargs)`, `g.call_method(name, args)`, `g.call_module(target, args)`,
  `g.get_attr(target)`, or the generic `g.create_node(op, target, args, kwargs, name)`;
* `g.node_copy(old_node, arg_transform)` — copies a node from *another* graph (`op`, `target`, constant arguments and
  `meta` as they are), passing every `Node` argument through `arg_transform(old_arg)` to get the corresponding node
  of the new graph; typically `arg_transform` looks up an `env: old node → new node` dict;
* `map_arg(obj, fn)` — applies `fn` to every `Node` in a nested `args` structure (tuples, lists, dicts) and leaves
  constants alone; `map_aggregate(obj, fn)` applies it to every leaf value (not only `Node`s);
* `g.output(value)` — the return value, possibly a tuple of nodes;
* `g.lint()` — checks the graph is well formed (every argument defined before use, a single `output`, ...);
* `fx.GraphModule(root, g)` — wraps it into a module.

What building a new graph buys you: the original graph is left untouched (and can serve as the reference), several
different graphs can be built from the same original, and you are free to add placeholders and outputs.

### 1.6 Why Python ints are allowed in the graph

`GraphModule.forward` is ordinary Python code executed *eagerly*, so a node's value may be any Python object, not
only a tensor. While tracing, `x.shape` becomes `getattr` + `getitem` nodes and `x.size(2)` a `call_method size`
node, and the `B * T` or `size - 3` that follows is an `int`-valued `call_function operator.mul / sub` node; in a
hand-built graph even a builtin such as `max(0, n)` can be a `call_function`. These integers are recomputed from the
actual input on *every call*, so the same graph works for inputs of length 10 and 25 (§3.6).

For streaming this is essential: chunk lengths and FIFO lengths may differ from call to call, so the length
bookkeeping has to be nodes in the graph, not constants burnt in at trace time. Conversely, if `forward` hard-codes
`view(1, 8, 256)`, that `256` is just a constant argument with no traceable link to the input length — chapter 8
shows how streamization tells the two cases apart.

## 2. Where this repo uses it

Apart from writing into `meta`, this repo never modifies the user's graph; whenever it needs a new graph it builds one.

| `torch.fx` tool | where this repo uses it | see |
|---|---|---|
| `symbolic_trace` | `streamization/__init__.py:27`: traces only if you passed an `nn.Module`, uses a `GraphModule` as is | chapter 7 |
| topological walk over `graph.nodes` | `streamization/analysis.py:302-303, 335-336`: one `for` loop per analysis pass | chapters 10–11 |
| dispatch on `op` / `target` | `streamization/registry.py:938-964`: `call_function` looks up `FUNCTION_TABLE[n.target]`, `call_method` `METHOD_TABLE[n.target]` | chapter 9 |
| `ShapeProp` subclass, `map_aggregate`, `meta` | `streamization/axis.py:28-56` `_Prop`; `axis.py:129-158` runs it three times | chapter 8 |
| `Interpreter` subclass | `streamization/report.py:18-34` `_LiveTracker`: records the storages each node's output owns | chapter 14 |
| building a new graph: `Graph`, `node_copy`, `create_node`, `map_arg`, `output`, `lint`, `GraphModule` with a dict root | `streamization/builder.py:256, 288` (`node_copy`), `:304, 317` (`create_node`), `:324` (`map_arg`), `:596-607` (`lint`, `GraphModule`) | chapters 12–13 |
| `int`-valued nodes | `streamization/registry.py:596-613` `_size`, `_int_arith`: classified `CONST`, tagged `dyn_time` when they depend on the sequence length | chapters 8–9 |

## 3. Worked example

The snippets below run in order in one Python session (from the repo root).

### 3.1 Tracing the CRNN

```python
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0, "examples")
import operator, torch, torch.nn as nn, torch.nn.functional as F, torch.fx as fx
from crnn import CRNN
torch.manual_seed(0)
model = CRNN().eval()
gm = fx.symbolic_trace(model)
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

Compare with `forward` in `examples/crnn.py`: `relu` has two users (`c2` and `add`) — that fan-out is the residual
branch chapter 4 will have to align; `y, _ = self.gru(...)` became one `call_module` plus two `getitem`s
(`getitem_1` is dead); `transpose(1, 2)` carries its integer arguments inline; all five `torch.nn` submodules are
leaves. The same graph as generated code, and evidence that the root is shared:

```python
print(gm.code)
print([name for name, _ in gm.named_children()], gm.c1 is model.c1)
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

```
['c1', 'c2', 'pool', 'gru', 'fc'] True
```

(The `x = None` assignments are inserted by the code generator to free tensors as soon as they are no longer
needed.) A custom module, on the other hand, is inlined:

```python
class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.conv = nn.Conv1d(4, 4, 3, padding=1)
    def forward(self, x):
        return torch.relu(self.conv(x)) + x
class Net(nn.Module):
    def __init__(self):
        super().__init__(); self.b = Block()
    def forward(self, x):
        return self.b(x)
print(fx.symbolic_trace(Net()).code)
```

```python
def forward(self, x):
    b_conv = self.b.conv(x)
    relu = torch.relu(b_conv);  b_conv = None
    add = relu + x;  relu = x = None
    return add
```

`self.b` is gone, `self.b.conv` is still there: `Block` was traced into, `Conv1d` is a leaf.

### 3.2 Node attributes

```python
for n in gm.graph.nodes:
    if n.name in ("relu", "add", "gru", "getitem_1"):
        tgt = getattr(n.target, "__name__", n.target)
        print(f"{n.name:9s} op={n.op:13s} target={tgt:8s} args={n.args} users={list(n.users)} prev={n.prev} next={n.next}")
```

```
relu      op=call_function target=relu     args=(c1,) users=[c2, add] prev=c1 next=c2
add       op=call_function target=add      args=(relu_1, relu) users=[pool] prev=relu_1 next=pool
gru       op=call_module   target=gru      args=(transpose,) users=[getitem, getitem_1] prev=transpose next=getitem
getitem_1 op=call_function target=getitem  args=(gru, 1) users=[] prev=getitem next=fc
```

A `call_function`'s `target` is the function object itself (`torch.relu`, `operator.add`), a `call_module`'s is a
string path; `c1` and `relu_1` in `args` are `Node` objects, `1` is a plain int.

### 3.3 What traces and what does not

```python
class Bad(nn.Module):
    def forward(self, x):
        return x if x.sum() > 0 else -x
try:
    fx.symbolic_trace(Bad())
except Exception as e:
    print(type(e).__name__, "-", str(e).split("\n")[0])

class Flatten(nn.Module):
    def forward(self, x):
        B, C, T = x.shape
        return x.view(B, C * T)
print(fx.symbolic_trace(Flatten()).code)
```

```
TraceError - symbolically traced variables cannot be used as inputs to control flow
```

```python
def forward(self, x):
    getattr_1 = x.shape
    getitem = getattr_1[0]
    getitem_1 = getattr_1[1]
    getitem_2 = getattr_1[2];  getattr_1 = None
    mul = getitem_1 * getitem_2;  getitem_1 = getitem_2 = None
    view = x.view(getitem, mul);  x = getitem = mul = None
    return view
```

`x.sum() > 0` is a proxy and Python's `if` needs a real `bool`, hence the failure. `x.shape`, on the other hand, is
recorded: `B, C, T` and `C * T` are `int`-valued nodes, and the shape given to `view` is computed from the actual
input on every call.

### 3.4 `Interpreter` and `ShapeProp`

Execute node by node and print every output — the result is identical to `gm(x)`:

```python
class Tr(fx.Interpreter):
    def run_node(self, n):
        out = super().run_node(n)
        shape = [tuple(t.shape) for t in out] if isinstance(out, tuple) else tuple(out.shape)
        print(f"  {n.op:14s} {n.name:10s} {shape}")
        return out
x = torch.randn(1, 1, 256)
print(torch.equal(Tr(gm).run(x), gm(x)))
```

```
  placeholder    x          (1, 1, 256)
  call_module    c1         (1, 8, 128)
  call_function  relu       (1, 8, 128)
  call_module    c2         (1, 8, 128)
  call_function  relu_1     (1, 8, 128)
  call_function  add        (1, 8, 128)
  call_module    pool       (1, 8, 64)
  call_method    transpose  (1, 64, 8)
  call_module    gru        [(1, 64, 16), (1, 1, 16)]
  call_function  getitem    (1, 64, 16)
  call_function  getitem_1  (1, 1, 16)
  call_module    fc         (1, 64, 4)
  output         output     (1, 64, 4)
True
```

Intercepting only `call_function` to run gelu instead of relu — the graph itself is untouched:

```python
class Swap(fx.Interpreter):
    def call_function(self, target, args, kwargs):
        if target is torch.relu:
            target = F.gelu
        return super().call_function(target, args, kwargs)
print(torch.allclose(Swap(gm).run(x), gm(x)))      # False: the output changed
```

`ShapeProp` leaves the result of the same walk in `meta`, where any later pass can read it:

```python
from torch.fx.passes.shape_prop import ShapeProp
ShapeProp(gm).propagate(torch.randn(1, 1, 256))
nodes = {n.name: n for n in gm.graph.nodes}
print(nodes["c1"].meta["tensor_meta"])
print([tuple(t.shape) for t in nodes["gru"].meta["tensor_meta"]])
```

```
TensorMetadata(shape=torch.Size([1, 8, 128]), dtype=torch.float32, requires_grad=True, stride=(1024, 128, 1), memory_format=torch.contiguous_format, is_quantized=False, qparams={})
[(1, 64, 16), (1, 1, 16)]
```

Run it again with length 512 and the only dim that changes is dim 2 for `x..pool`, dim 1 for `transpose..fc`, and
`(dim 1, none)` for the GRU tuple — comparing the two `tensor_meta`s is enough to follow the time axis through the
`transpose`. That is the whole idea of chapter 8.

### 3.5 Editing in place, and `recompile`

```python
gm2 = fx.symbolic_trace(CRNN().eval())
ref = gm2(x)
for n in gm2.graph.nodes:
    if n.op == "call_function" and n.target is torch.relu:
        n.target = F.gelu
print(torch.equal(gm2(x), ref))      # True: forward is still the old code
gm2.graph.eliminate_dead_code()       # also drop the dead getitem_1
gm2.recompile()
print(torch.equal(gm2(x), ref))      # False
print(gm2.code)
```

```python
def forward(self, x):
    c1 = self.c1(x);  x = None
    relu = torch._C._nn.gelu(c1);  c1 = None
    c2 = self.c2(relu)
    relu_1 = torch._C._nn.gelu(c2);  c2 = None
    add = relu_1 + relu;  relu_1 = relu = None
    pool = self.pool(add);  add = None
    transpose = pool.transpose(1, 2);  pool = None
    gru = self.gru(transpose);  transpose = None
    getitem = gru[0];  gru = None
    fc = self.fc(getitem);  getitem = None
    return fc
```

The node names did not change (still `relu`), but what they call is now gelu; the `getitem_1` line is gone.

### 3.6 Building a new graph

A hand-built graph with integer nodes in it:

```python
g = fx.Graph()
p = g.placeholder("x")
s = g.call_method("size", (p, 2))                  # a node whose value is a Python int
sub = g.call_function(operator.sub, (s, 3))        # another int node
y = g.call_method("narrow", (p, 2, 0, sub))
g.output(y)
g.lint()
small = fx.GraphModule(nn.Module(), g)
print(small.code)
print(small(torch.randn(1, 1, 10)).shape, small(torch.randn(1, 1, 25)).shape)
```

```python
def forward(self, x):
    size = x.size(2)
    sub = size - 3;  size = None
    narrow = x.narrow(2, 0, sub);  x = sub = None
    return narrow
torch.Size([1, 1, 7]) torch.Size([1, 1, 22])
```

A dict as `root`, and `create_node` to choose the node's name:

```python
g = fx.Graph()
p = g.placeholder("x")
c = g.call_module("enc.conv", (p,))
r = g.create_node("call_function", torch.relu, (c,), {}, name="act")
g.output(r)
conv = nn.Conv1d(1, 2, 3)
tiny = fx.GraphModule({"enc.conv": conv}, g, class_name="Tiny")
print(tiny.code)
print(tiny.enc.conv is conv, tiny(torch.randn(1, 1, 8)).shape)
```

```python
def forward(self, x):
    enc_conv = self.enc.conv(x);  x = None
    act = torch.relu(enc_conv);  enc_conv = None
    return act
True torch.Size([1, 2, 6])
```

`lint` catches an ill-formed graph, e.g. one where `relu`'s input is rewired to a node that comes after it:

```python
g = fx.Graph()
p = g.placeholder("x")
a = g.call_function(torch.relu, (p,))
b = g.call_function(torch.neg, (a,))
a.args = (b,)
try:
    g.lint()
except RuntimeError as e:
    print(str(e).split("\n")[0])
```

```
Argument 'neg' of Node 'relu' was used before it has been defined! Please check that Nodes in the graph are topologically ordered
```

Finally, copying the whole CRNN graph into a new one with `node_copy` and an `env` dict is a short loop; the
`output` argument may be a nested structure, hence `map_arg`:

```python
from torch.fx.node import map_arg
g2, env = fx.Graph(), {}
for n in gm.graph.nodes:
    if n.op == "output":
        g2.output(map_arg(n.args[0], lambda a: env[a]))
    else:
        env[n] = g2.node_copy(n, lambda a: env[a])
g2.lint()
print(torch.allclose(fx.GraphModule(gm, g2)(x), gm(x)))      # True
print(map_arg((1, [p, 2], {"k": p}), lambda n: "N"))         # (1, ['N', 2], {'k': 'N'})
```

`GraphModule(gm, g2)` reuses `gm` as the `root`, so targets like `"c1"` resolve to the original submodules. This
"copy node by node, swapping some nodes out where needed" loop is the skeleton of the chapter-12 builder.

## 4. Exercises

**E1.** In the traced CRNN graph, which node has `num_users=0`? Why does it exist, and does `streamize` have to
remove it?

<details><summary>Answer</summary>

`getitem_1` (`gru[1]`, the final hidden state that `forward` discards with `_`). It exists because the Python
unpacking `y, _ = ...` calls `getitem` for both elements and `symbolic_trace` does no dead-code elimination. It does
not have to be removed: a dead node is harmless, the generated code just assigns and drops it
(`getitem_1 = gru[1];  gru = getitem_1 = None`), and removing it would be one `gm.graph.eliminate_dead_code()` +
`recompile()` (§3.5). Chapter 13 shows that the streaming graph actually *needs* the RNN's final hidden state — it
is the state for the next call.
</details>

**E2.** Trace `nn.Sequential(nn.Conv1d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv1d(4, 1, 3, padding=1))` and print
the graph. What are the node names and `target`s? Why does the placeholder have a different name than in the CRNN?

<details><summary>Answer</summary>

`input_1` (placeholder, target `'input'` — `nn.Sequential.forward(self, input)` names its argument `input`, and `fx`
appends a suffix to avoid clashing with the builtin), then `_0`, `_1`, `_2` (`call_module` with targets `'0'`,
`'1'`, `'2'`, the `Sequential` child names; node names must be valid Python identifiers, hence the leading
underscore), then `output`. This is why chapter 6's toy model has states called `s0__0_fifo` and `s1__2_fifo`.
</details>

**E3.** Write an `fx.Interpreter` subclass that finds the nodes of the CRNN graph whose output *shares storage*
with one of its inputs (allocates no new memory). Why does code that measures memory use need to know this?

<details><summary>Answer</summary>

```python
class Share(fx.Interpreter):
    def run_node(self, n):
        out = super().run_node(n)
        def ptrs(v):
            vs = v if isinstance(v, (tuple, list)) else (v,)
            return {t.untyped_storage().data_ptr() for t in vs if isinstance(t, torch.Tensor)}
        ins = set().union(set(), *[ptrs(self.env[a]) for a in n.all_input_nodes])
        if ptrs(out) & ins:
            print(n.name, n.op)
        return out
Share(gm).run(x)
```

It prints `transpose`, `getitem`, `getitem_1`, `output`: `transpose` returns a view; `getitem` takes the very same
tensor object out of the tuple; `output` returns its input as is. Every other node (conv, relu, add, pool, gru, fc)
allocates fresh storage. Counting the working buffer per tensor would count those views twice, which is why
chapter 14's `_LiveTracker` records sets of `(storage pointer, size)` rather than tensors. (Reading `self.env[a]`
inside `run_node` is safe: `Interpreter` frees a value from `env` only *after* its last user has run.)
</details>

**E4.** This repo's `_Prop` (`streamization/axis.py:28-56`) subclasses `ShapeProp`, yet its `run_node` calls
`fx.Interpreter.run_node(self, n)` rather than `super().run_node(n)`. Why?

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

<details><summary>Answer</summary>

Because `ShapeProp.run_node`'s error handling (§1.4) does not fit: on any exception it first
`traceback.print_exc()`s the whole traceback, then raises `RuntimeError("ShapeProp error for: ...")` instead, losing
the original exception type. `_Prop` wants streamization's own exceptions to pass through unchanged and every other
exception turned into a one-line `AxisTrackingError` that names the node (e.g. "fails when the sequence length
changes"), printing nothing. So it skips `ShapeProp.run_node`, calls the grandparent `fx.Interpreter.run_node` to do
the actual execution, and re-implements the metadata part itself — `map_aggregate` + `_extract_tensor_metadata`, as
the stock version does, plus an extra `meta["type"]`.
</details>

## Next

[Chapter 3 — Receptive field of a single-path network](ch03_receptive_field_single_path.md): the Distill
arithmetic and how it becomes the `S, a, b` columns of the report.
