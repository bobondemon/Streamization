# 第 2 章 — `torch.fx` 入門（只講這個 repo 用到的部分）

[← 回大綱](table_of_content_zh.md) · English: [ch02_torch_fx_primer.md](ch02_torch_fx_primer.md) · 下一章：[第 3 章 — 單一路徑網路的 receptive field](ch03_receptive_field_single_path_zh.md)

## 目標

* 看懂 `fx.Graph`：六種 node `op`、`target / args / kwargs / users / meta`，以及拓撲順序。
* 認識本 repo 依賴的四個 `fx` 機制：`symbolic_trace`、`ShapeProp` / `Interpreter`、逐 node 建新 `Graph`
  （`node_copy`、`placeholder`、`call_*`、`output`、`lint`），以及 `map_arg`。
* 理解為什麼 streaming graph 裡可以出現純 Python 整數（`size`、`operator.sub`、`max`）。

先備知識：[第 1 章](ch01_overview_zh.md)。不需要先懂 `torch.fx`。

## 1. 觀念

### 1.1 Tracing：從 `nn.Module` 到 `Graph`

`fx.symbolic_trace(model)` 用一個 *proxy*（代理物件）代替 tensor 跑一次 `forward`，把每個運算記錄成 `Graph` 裡的
`Node`。結果是 `GraphModule`：一個真正的 `nn.Module`，它的 `forward` 是從 graph *產生* 出來的（`gm.code`），
子模組與參數則是原本那些。

每個 `Node` 有

| 屬性 | 意義 |
|---|---|
| `op` | 六種之一：`placeholder`（輸入）、`get_attr`（參數 / buffer）、`call_module`（`self.c1(x)`）、`call_function`（`torch.relu`、`operator.add`）、`call_method`（`x.transpose(1, 2)`）、`output` |
| `target` | 子模組路徑（`"c1"`）、函數物件（`torch.relu`）、方法名（`"transpose"`），或輸入名 |
| `args`、`kwargs` | 呼叫參數；其他 `Node` 以 *參照* 出現，常數（`1, 2`）是普通 Python 值 |
| `all_input_nodes` | `args`/`kwargs` 裡出現的所有 `Node`（去重） |
| `users` | 消費這個 node 的值的 node |
| `name` | 唯一識別名（`c1`、`relu`、`relu_1`、`getitem`、...） |
| `meta` | 自由使用的 dict；`ShapeProp` 寫入 `meta["tensor_meta"]`，本 repo 寫入 `meta["orig"]` |

`gm.graph.nodes` 以 **拓撲順序**（每個 node 都排在它所有輸入之後）迭代，所以本 repo 的分析 pass 都只是簡單的
`for n in gm.graph.nodes` 迴圈，不必自己管理相依性。

### 1.2 `ShapeProp` 與 `Interpreter`

`fx.Interpreter(gm).run(*args)` 用 Python 逐 node 執行一張 graph；覆寫 `run_node` 就能觀察或替換每個 node 的結果。
`ShapeProp` 是內建的子類別，把每個 node 的輸出 shape / dtype 記到 `n.meta["tensor_meta"]`。本 repo 兩者都用：

* `axis.py` 跑三次 `ShapeProp`（長度 `L`、`2L` / `L+d`、batch `B+1`），把「唯一隨 `L` 變的維度」當作每個 node
  的時間軸（第 8 章）；
* `report.py` 用一個 `Interpreter` 子類別跑 *streaming* graph 來量測 working buffer（第 14 章）。

### 1.3 建一張新 graph

Builder 從不修改 trace 出來的 graph；它建一張全新的 `fx.Graph` 再填入：

* `g.placeholder(name)`、`g.call_function(fn, args)`、`g.call_method("narrow", (x, dim, start, len))`、
  `g.call_module("c1__stream", (x,))`、`g.output(value)` — 每個都回傳新建的 `Node`；
* `g.node_copy(old_node, lookup)` 從另一張 graph 複製一個 node，對每個 `Node` 參數呼叫 `lookup(old_arg_node)`
  轉換成新 graph 裡的 node（builder 為此維護一個 `env: old -> new` dict）；
* `map_arg(obj, fn)` 對巢狀 `args` 結構（tuple、list、dict）裡的每個 `Node` 套用 `fn`，常數不動；
* `g.lint()` 檢查 graph 是否合法（所有參數在使用前已定義、拓撲順序正確）；
* `GraphModule(root, g)` 把 graph 綁到一個 module / 子模組 dict，並產生 `forward`。

### 1.4 為什麼 graph 裡可以有 Python 整數

Streaming `forward` 需要 *動態* 長度：warm-up 期間 FIFO 會長大、chunk 長度可能不同，而吐出的幀數是
`max(0, (L - k) // s + 1)`，其中 `L = cat.size(2)`。在 `fx` graph 裡這些只是值為 Python `int` 的 node：
`call_method size`、`call_function operator.sub / floordiv / max`。因為 `GraphModule.forward` 是由 Python
直譯器 *eager*（即時）執行的，整數值的 node 和 tensor 值的 node 一樣合法。Registry 把這類 node 分類為 `CONST`
（沒有時間軸），若該整數依賴序列長度則加上 `dyn_time` 標記（`registry.py:596-613`），因此 `T` 取自
`x.size(1)` 的 `view(B, T, C)` 可以接受，而寫死的 `T` 不行（第 8 章）。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| tracing | `streamization/__init__.py:27` `fx.symbolic_trace(model)` | 只在傳入 `nn.Module` 時 |
| `ShapeProp` 子類別 | `streamization/axis.py:28-56` `_Prop(ShapeProp)` | 覆寫 `run_node`；報錯時指名 node；記錄 tuple 輸出 |
| 三次 `ShapeProp` | `streamization/axis.py:129-158` `_propagate_all` | 長度 `L`，再 `2L`（或 `L+d`），再 batch `B+1` |
| 「隨 L 變的維度」 | `streamization/axis.py:90-100` `_varying_dim` | 讀取記錄下來的 shape |
| 拓撲走訪 | `streamization/analysis.py:302-303, 335-336` | `for name in order: _pass_rf(...)` / `_pass_counts(...)` |
| builder | `streamization/builder.py:139-149` `_Builder.__init__` | `self.g = Graph()`、`self.env`、`state_in`、`state_out` |
| 整數 node 輔助函數 | `streamization/builder.py:156-198` `size / sub / add / mul / floordiv / max_ / min_ / gt0` | 常數就直接折疊，否則發出 `call_function` |
| 主迴圈 | `streamization/builder.py:226-247` `_Builder.build` | 先 placeholder，再逐 node `_emit`，標上 `meta["orig"]` |
| 依 `Kind` 分派 | `streamization/builder.py:249-279` `_Builder._emit` | `emit_copy / emit_sync / emit_window / ...` |
| `node_copy` + lookup | `streamization/builder.py:281-289` `lookup`、`_copy_with` | 把舊參數翻譯成新 node |
| `map_arg` | `streamization/builder.py:304, 324` | 在 `emit_copy` 與 `emit_output` 裡 |
| `graph.lint`、`GraphModule` | `streamization/builder.py:596-607` `build_graphs` | forward 與 flush 兩張 graph 共用一個 `root` dict |
| `Interpreter` 子類別 | `streamization/report.py:18-34` `_LiveTracker(fx.Interpreter)` | 記錄每個 node 輸出所擁有的 storage |
| registry 裡的整數 node | `streamization/registry.py:596-613` `_size`、`_int_arith` | `CONST`、`dyn_time` |

`ShapeProp` 子類別 — 就是 `fx.Interpreter.run_node` 加上 metadata 擷取：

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
    meta = map_aggregate(result, extract)      # 每個 tensor leaf 一個 TensorMetadata（tuple 也可以）
    if found:
        n.meta["tensor_meta"] = meta
    n.meta["type"] = type(result)
    return result
```

Builder 的主迴圈 — 一張新 graph，先放原本的 placeholder，再每個 state 一個 placeholder，然後依拓撲順序重新發出
每個 node；每個新 node 都記得它來自哪個原始 node：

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

把一個不需改動的 node 複製到新 graph 只是一次 `node_copy`，lookup 查 `env`；`emit_sync` 會用 `local` 覆寫，
把輸入換成延遲後的版本：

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

最後兩張 graph 都做 lint 並包成 module：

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

## 3. 手算範例

### 3.1 Trace 出來的 CRNN graph

```python
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0, "examples")
import torch, torch.fx as fx
from crnn import CRNN
gm = fx.symbolic_trace(CRNN().eval())
print(gm.graph)          # gm.graph.print_tabular() 印的是同樣內容的表格，但需要 `pip install tabulate`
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

值得注意：`relu` 有兩個 user（`c2` 和 `add`）— 這個分岔就是第 4 章要對齊的 residual 分支；`y, _ = self.gru(...)`
變成一個 `call_module` 加兩個 `getitem`（`getitem_1` 是死節點，`num_users=0`）；`transpose(1, 2)` 的整數參數
直接內嵌。同一張 graph 產生的程式碼：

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

### 3.2 Node 屬性與 `ShapeProp`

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

（節錄）。跑一次 `ShapeProp` 之後，每個 node 都知道自己的輸出 shape — 包括 GRU 的 tuple 輸出：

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

用長度 512 再跑一次，唯一改變的維度是 `x..pool` 的 dim 2、`transpose..fc` 的 dim 1，以及 GRU tuple 的
`(dim 1, 無)` — 這正是 `axis.py` 追蹤時間軸穿過 `transpose` 所需的全部資訊。這就是第 8 章的核心想法。

### 3.3 手動建 graph，以及 `node_copy`

```python
import operator, torch.nn as nn
g = fx.Graph()
p = g.placeholder("x")
s = g.call_method("size", (p, 2))               # 一個 Python int node
sub = g.call_function(operator.sub, (s, 3))       # 另一個 int node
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

Builder 發出的每個 window 都是這個形狀：`cat(state, x)` → `size` → 整數算術 → 計算 → `narrow`。
用 `node_copy` 與一個 `env` dict 複製整張 graph只要五行：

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

`GraphModule(gm, g2)` 拿 `gm` 當 *root*，所以 `"c1"` 這類 `call_module` target 會解析到原本的子模組；builder
則把它需要的模組收集到一個全新的 `root` dict（`builder.py:216-223` `new_module`，並用 `_StreamConv` 包住 conv，
`builder.py:42`）。

### 3.4 產生的 streaming graph

`examples/output/crnn/report.txt:33-99` 就是 `result.forward_gm.code`。它的簽名每個 state 多一個 placeholder，
而 `c1` 區塊就是上面手建的樣式，加上 padding 與 FIFO 更新：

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

最後一行同時回傳輸出 *與* 所有新 state（`report.txt:99`）：

```python
    return (fc, narrow_1, narrow_3, narrow_6, narrow_8, add_4)
```

`max_1 = max(0, (L - 5) // 2 + 1)` 是 `c1` 從 `L` 幀的 buffer 能吐出的幀數；`narrow_1` 是新的 FIFO（消耗掉
`2·max_1` 幀之後剩下的全部）；`c1__stream` 是把時間軸 padding 設為 0 來跑 conv 的 `_StreamConv` 包裝。
第 12 章會逐行讀完整個函數。

一個邊跑邊印每個 node shape 的 `Interpreter` 子類別，就是 `_LiveTracker` 的全部 — 只差它記的是 storage
指標而不是 shape：

```python
class Tr(fx.Interpreter):
    def run_node(self, n):
        out = super().run_node(n)
        if isinstance(out, torch.Tensor): print(f"  {n.name:10s} {tuple(out.shape)}")
        return out
Tr(gm).run(x)      #   x (1, 1, 256) / c1 (1, 8, 128) / ... / fc (1, 64, 4)
```

## 4. 練習

**E1.** Trace 出來的 CRNN graph 裡，哪個 node 的 `num_users=0`？為什麼 `streamize` 不需要把它刪掉？

<details><summary>參考解答</summary>

`getitem_1`（`gru[1]`，`forward` 用 `_` 丟掉的最終 hidden state）。死節點無害：builder 照樣複製它（`emit_copy`），
產生的程式碼只是賦值再丟掉（`getitem_1 = gru[1];  gru = getitem_1 = None`）。事實上 builder 反而 *用到*
`gru[1]`：`report.txt:92-97` 讀 `getitem_1` 來算新的 hidden state `add_4`。
</details>

**E2.** Trace `nn.Sequential(nn.Conv1d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv1d(4, 1, 3, padding=1))` 並印出
graph。node 名稱與 `target` 是什麼？為什麼 placeholder 的名字和 CRNN 不一樣？

<details><summary>參考解答</summary>

`input_1`（placeholder — `nn.Sequential.forward(self, input)` 的參數叫 `input`，`fx` 加上後綴以避免和內建名
衝突），接著 `_0`、`_1`、`_2`（`call_module`，target 是 `"0"`、`"1"`、`"2"`，即 `Sequential` 的子模組名），最後
`output`。這就是為什麼第 6 章的玩具模型的 state 叫 `s0__0_fifo` 與 `s1__2_fifo`。
</details>

**E3.** 寫一個 `fx.Interpreter` 子類別，統計 CRNN 的 `result.forward_gm` 在一次呼叫（hop 4）中各種 `op` 執行
了幾個 node。其中有幾個 `call_function` 是整數算術？

<details><summary>參考解答</summary>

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

執行結果：6 個 placeholder、5 個 `call_module`（4 個 tensor + GRU 的 tuple）、16 個回傳 tensor 的
`call_function`，以及 **26** 個回傳 `int` 的 `call_function` 加 1 個 `bool`（`gt`）— `sub`、`floordiv`、`add`、
`max`、`min`、`mul`：這張 72 個 node 的 graph 有超過三分之一在做長度記帳（另外還有 6 個回傳 int 的 `size`
`call_method`）。
</details>

**E4.** 為什麼 `_Prop.run_node`（`axis.py:35-56`）不能直接呼叫 `super().run_node(n)`？

<details><summary>參考解答</summary>

`ShapeProp.run_node` 會把例外包成它自己的 `RuntimeError("ShapeProp error for: ...")`，而且只存 tensor 的
metadata；`_Prop` 需要 *原始* 例外才能轉成指名 node 的 `AxisTrackingError`（且不帶 interpreter 的
「While executing ...」traceback 雜訊），也需要 `map_aggregate` 讓 tuple 輸出（RNN）的每個 leaf 都有
`TensorMetadata`。所以它直接呼叫 `fx.Interpreter.run_node`，自己重做 metadata 的部分。
</details>

## 下一章

[第 3 章 — 單一路徑網路的 receptive field](ch03_receptive_field_single_path_zh.md)：Distill 的算術，以及它如何
變成報表裡的 `S, a, b` 三欄。
