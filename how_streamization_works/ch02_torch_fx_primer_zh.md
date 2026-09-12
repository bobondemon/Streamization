# 第 2 章 — `torch.fx` 入門

[← 回大綱](table_of_content_zh.md) · English: [ch02_torch_fx_primer.md](ch02_torch_fx_primer.md) · 下一章：[第 3 章 — 單一路徑網路的 receptive field](ch03_receptive_field_single_path_zh.md)

## 目標

* 知道 `fx.symbolic_trace` 怎麼把 `nn.Module` 變成 `GraphModule`，以及哪些 `forward` trace 不了。
* 讀懂 `fx.Graph`：六種 node `op`、`target / args / kwargs / users / meta`、拓撲順序、tuple 輸出與 `getitem`。
* 了解 `GraphModule` = graph + root + 從 graph 產生的 `forward`，以及改完 graph 為什麼要 `recompile()`。
* 會用 `fx.Interpreter` 逐 node 執行 graph，覆寫 `run_node` / `call_*` 來觀察或替換結果；`ShapeProp` 就是這樣的子類別。
* 會兩種改 graph 的方式：原地修改，以及用 `placeholder / call_* / create_node / node_copy / map_arg / output / lint`
  建一張新 graph。
* 理解為什麼 graph 裡可以有值為 Python `int` 的 node。

本章只講 `torch.fx` 本身。本 repo *怎麼* 用這些工具 — 用 `ShapeProp` 找時間軸（第 8 章）、builder 建出 streaming graph
（第 12–13 章）、用 `Interpreter` 量 working buffer（第 14 章）— 留到各自的章節，§2 只給一張對照表。

先備知識：[第 1 章](ch01_overview_zh.md)。不需要先懂 `torch.fx`。

## 1. 觀念

### 1.1 Tracing：從 `nn.Module` 到 `GraphModule`

`fx.symbolic_trace(model)` 用 *proxy*（代理物件）代替 tensor 呼叫一次 `forward`。proxy 沒有值；對它做的每個運算 —
呼叫子模組、呼叫 `torch` 函數、呼叫 tensor 方法、Python 運算子 — 都不會真的計算，而是被記成 `Graph` 裡的一個 `Node`。
結果是一個 `GraphModule`（§1.3）。

**Leaf module。** 預設的 tracer 把 `torch.nn` 內建模組（`Conv1d`、`GRU`、`Linear`…）當成 *leaf*：整個呼叫記成一個
`call_module` node，不往裡面追。自訂的 `nn.Module` 則會被「攤平」：tracer 追進它的 `forward`，裡面的子模組以帶點的路徑
（`"b.conv"`）出現（§3.1）。所以一個 conv 在 graph 裡永遠是一個 node，不會拆成 unfold + matmul。

**限制。** proxy 沒有值，所以依賴 tensor *值* 的 Python 控制流（`if x.sum() > 0:`）trace 不了，會丟 `TraceError`。
但讀 *shape* 可以：`x.shape`、`x.size(2)` 也回傳 proxy，後續的整數運算會變成 node（§1.6、§3.3）。trace 不了的模型可以先改寫
`forward`，或自己用 `fx.Tracer` 子類別 trace，再把得到的 `GraphModule` 交給 `streamize`。

### 1.2 `Graph` 與 `Node`

`Graph` 是一串 `Node`。每個 `Node` 有

| 屬性 | 意義 |
|---|---|
| `op` | 六種之一：`placeholder`（輸入）、`get_attr`（參數 / buffer）、`call_module`（`self.c1(x)`）、`call_function`（`torch.relu`、`operator.add`）、`call_method`（`x.transpose(1, 2)`）、`output`（回傳值） |
| `target` | 子模組路徑（`"c1"`）、函數物件（`torch.relu`）、方法名（`"transpose"`），或輸入名 |
| `args`、`kwargs` | 呼叫參數；其他 `Node` 以 *參照* 出現，常數（`1, 2`）是普通 Python 值 |
| `all_input_nodes` | `args`/`kwargs` 裡出現的所有 `Node`（去重） |
| `users` | 用到這個 node 的值的 node（`print(graph)` 裡的 `num_users` 就是 `len(users)`） |
| `name` | 唯一識別名（`c1`、`relu`、`relu_1`、`getitem`、...），也是產生的程式碼裡的變數名 |
| `meta` | 自由使用的 dict；pass 之間用它傳遞資訊（例如 `ShapeProp` 寫入 `meta["tensor_meta"]`） |

幾個要點：

* **邊藏在 `args` 裡。** 沒有獨立的 edge 物件：`add.args = (relu_1, relu)` 就是兩條邊。`users` 是反向索引，由 `fx`
  自動維護（改 `n.args` 時會更新）。
* **拓撲順序。** `graph.nodes` 依插入順序迭代（node 之間是雙向鏈結串列，`n.prev` / `n.next`），而合法的 graph
  保證每個 node 都排在它所有輸入之後（`g.lint()` 會檢查）。所以「對每個 node 做某事、且輸入一定已經處理過」就只是一個
  `for n in graph.nodes` 迴圈。
* **Tuple 輸出。** 回傳 tuple 的模組（`GRU`、`LSTM`）是一個 `call_module` node，值是整個 tuple；Python 的解包
  `y, _ = self.gru(...)` 變成一個個 `operator.getitem` 的 `call_function`。沒被用到的那個（`_`）仍然留在 graph 裡，
  是 `num_users=0` 的死節點 — `symbolic_trace` 不做 dead-code elimination。

### 1.3 `GraphModule`

`fx.GraphModule(root, graph)` 是一個真正的 `nn.Module`：

* **`root`** 提供 `call_module` / `get_attr` 的 target。它可以是一個 `nn.Module`（照 target 路徑把用到的子模組 / 參數拿過來），
  或一個 dict `{"路徑": module}`（路徑裡的點會自動建出中間層的 `Module`）。**不是 deepcopy**：`symbolic_trace(model).c1 is model.c1`，
  參數是共用的。
* **`forward` 是產生出來的。** `GraphModule` 把 graph 轉成 Python 原始碼（`gm.code`）再 `exec` 成 `forward`。這表示
  **原地修改 `gm.graph` 不會自動生效**，必須呼叫 `gm.recompile()`，否則跑的仍是舊程式碼（§3.5）。拿一張新 graph 建一個新的
  `GraphModule` 則沒有這個問題。

### 1.4 `Interpreter` 與 `ShapeProp`

`fx.Interpreter(gm).run(*args)` 不用產生的程式碼，而是在 Python 裡依拓撲順序一個一個執行 node：從 `self.env`（node → 值的 dict）
取出輸入，呼叫 `run_node(n)`，再把結果存回 `self.env[n]`。`run_node` 依 `n.op` 分派到同名方法：
`placeholder / get_attr / call_function / call_method / call_module / output`。因此有兩個覆寫點：

* **`run_node(n)`**：每個 node 都會經過，適合 *觀察* — 印 shape、記錄 storage、計數（§3.4、練習 E3）；
* **`call_function(target, args, kwargs)`** 等：只攔某一種 op，適合 *替換* — 例如在不改 graph 的情況下把 `torch.relu` 換成
  `F.gelu`（§3.4）。

`ShapeProp`（`torch.fx.passes.shape_prop`）是內建的子類別：`ShapeProp(gm).propagate(*args)` 就是 `run`，而它的 `run_node`
會把每個輸出的 shape / dtype / stride 存成 `TensorMetadata` 放進 `n.meta["tensor_meta"]`。輸出是 tuple 時用 `map_aggregate`
逐個 leaf 轉換，所以 GRU node 的 `tensor_meta` 是一個 `TensorMetadata` 的 tuple。它有一個副作用要知道：任何例外都會先
`traceback.print_exc()` 印出完整 traceback，再包成 `RuntimeError("ShapeProp error for: node=...")` 丟出（練習 E4）。

### 1.5 改 graph：原地修改 vs. 建一張新的

**原地修改。** node 是可變的：改 `n.target`、`n.args`，`n.replace_all_uses_with(new)`，`g.erase_node(n)`，
`g.eliminate_dead_code()`；要在某處插入新 node 用 `with g.inserting_after(n): ...`。改完 `gm.recompile()`。適合小改動。

**建新圖。** 從空的 `g = fx.Graph()` 開始依序加 node，每個呼叫都回傳新建的 `Node`；把它放進後面呼叫的 `args` 就是連一條邊：

* `g.placeholder(name)` — 新的輸入；
* `g.call_function(fn, args, kwargs)`、`g.call_method(name, args)`、`g.call_module(target, args)`、`g.get_attr(target)`，
  或通用的 `g.create_node(op, target, args, kwargs, name)`；
* `g.node_copy(old_node, arg_transform)` — 從 *另一張* graph 複製一個 node（`op`、`target`、常數參數、`meta` 照抄），其中每個
  `Node` 參數都經過 `arg_transform(old_arg)` 換成新 graph 裡的 node；通常 `arg_transform` 就是查一個 `env: 舊 node → 新 node` 的 dict；
* `map_arg(obj, fn)` — 對巢狀 `args` 結構（tuple、list、dict）裡的每個 `Node` 套用 `fn`，常數不動；
  `map_aggregate(obj, fn)` 則對每個 leaf 值都套用（不只 `Node`）；
* `g.output(value)` — 回傳值，可以是 node 的 tuple；
* `g.lint()` — 檢查 graph 合法（每個參數在使用前已定義、`output` 只有一個 …）；
* `fx.GraphModule(root, g)` — 包成 module。

建新圖的好處：原圖完全不動（還能拿來比對結果）、可以從同一張原圖建出好幾張不同的新圖、可以自由增加 placeholder 與輸出。

### 1.6 為什麼 graph 裡可以有 Python 整數

`GraphModule.forward` 是普通的 Python 程式、eager（即時）執行，所以 node 的值可以是任何 Python 物件，不一定是 tensor。
Trace 時 `x.shape` 變成 `getattr` + `getitem` node、`x.size(2)` 變成 `call_method size` node，後面的 `B * T`、`size - 3`
就是值為 `int` 的 `call_function operator.mul / sub` node；手建 graph 時連 `max(0, n)` 這種 builtin 也能當 `call_function`。
這些整數在 *每次呼叫* 時依實際輸入重新計算，所以同一張 graph 對長度 10 與 25 的輸入都成立（§3.6）。

這對串流很關鍵：每次呼叫的 chunk 長度、FIFO 長度都可能不同，長度記帳必須是 graph 裡的 node，而不是 trace 時燒死的常數。
反過來，若 `forward` 寫死了 `view(1, 8, 256)`，那個 `256` 只是常數參數，追不到它和輸入長度的關係 — 第 8 章會看到
streamization 如何區分這兩種情況。

## 2. 本 repo 在哪裡用到

除了往 `meta` 寫資料之外，本 repo 從不修改使用者的 graph；需要新 graph 時一律建新的。

| `torch.fx` 工具 | 本 repo 用在哪裡 | 詳見 |
|---|---|---|
| `symbolic_trace` | `streamization/__init__.py:27`：傳入 `nn.Module` 才 trace，已經是 `GraphModule` 就直接用 | 第 7 章 |
| 依拓撲順序走訪 `graph.nodes` | `streamization/analysis.py:302-303, 335-336`：兩個分析 pass 各一個 `for` 迴圈 | 第 10–11 章 |
| 依 `op` / `target` 分派 | `streamization/registry.py:938-964`：`call_function` 查 `FUNCTION_TABLE[n.target]`、`call_method` 查 `METHOD_TABLE[n.target]` | 第 9 章 |
| `ShapeProp` 子類別、`map_aggregate`、`meta` | `streamization/axis.py:28-56` `_Prop`；`axis.py:129-158` 用它跑三次 | 第 8 章 |
| `Interpreter` 子類別 | `streamization/report.py:18-34` `_LiveTracker`：記錄每個 node 輸出所占用的 storage | 第 14 章 |
| 建新圖：`Graph`、`node_copy`、`create_node`、`map_arg`、`output`、`lint`、以 dict 當 `root` 的 `GraphModule` | `streamization/builder.py:256, 288`（`node_copy`）、`:304, 317`（`create_node`）、`:324`（`map_arg`）、`:596-607`（`lint`、`GraphModule`） | 第 12–13 章 |
| 值為 `int` 的 node | `streamization/registry.py:596-613` `_size`、`_int_arith`：分類成 `CONST`，依賴序列長度時標上 `dyn_time` | 第 8–9 章 |

## 3. 手算範例

以下片段依序在同一個 Python session 裡執行（從 repo 根目錄）。

### 3.1 Trace CRNN

```python
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0, "examples")
import operator, torch, torch.nn as nn, torch.nn.functional as F, torch.fx as fx
from crnn import CRNN
torch.manual_seed(0)
model = CRNN().eval()
gm = fx.symbolic_trace(model)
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

對照 `examples/crnn.py` 的 `forward`：`relu` 有兩個 user（`c2` 和 `add`）— 這個分岔就是第 4 章要對齊的 residual 分支；
`y, _ = self.gru(...)` 變成一個 `call_module` 加兩個 `getitem`（`getitem_1` 是死節點）；`transpose(1, 2)` 的整數參數直接內嵌；
五個 `torch.nn` 子模組都是 leaf。同一張 graph 產生的程式碼，以及 `root` 共用的證據：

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

（`x = None` 這類賦值是產生器插入的，讓不再需要的 tensor 儘早釋放。）自訂模組則會被攤平：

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

`self.b` 不見了，`self.b.conv` 還在：`Block` 被追進去，`Conv1d` 是 leaf。

### 3.2 Node 的屬性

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

`call_function` 的 `target` 是函數物件本身（`torch.relu`、`operator.add`），`call_module` 的是字串路徑；`args` 裡的 `c1`、`relu_1`
是 `Node` 物件，`1` 是普通整數。

### 3.3 Trace 得了的與 trace 不了的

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

`x.sum() > 0` 是 proxy，Python 的 `if` 需要一個真正的 `bool`，所以失敗。`x.shape` 則被記錄下來：`B, C, T` 與 `C * T`
都是值為 `int` 的 node，`view` 的 shape 在每次呼叫時從實際輸入算出。

### 3.4 `Interpreter` 與 `ShapeProp`

逐 node 執行並印出每個輸出 — 結果和 `gm(x)` 完全相同：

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

只攔 `call_function`，在執行期把 relu 換成 gelu — graph 本身完全沒動：

```python
class Swap(fx.Interpreter):
    def call_function(self, target, args, kwargs):
        if target is torch.relu:
            target = F.gelu
        return super().call_function(target, args, kwargs)
print(torch.allclose(Swap(gm).run(x), gm(x)))      # False：輸出變了
```

`ShapeProp` 把同樣的走訪結果留在 `meta` 裡，之後任何 pass 都能讀：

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

用長度 512 再跑一次，唯一改變的維度是 `x..pool` 的 dim 2、`transpose..fc` 的 dim 1，以及 GRU tuple 的 `(dim 1, 無)` —
比較兩次的 `tensor_meta` 就能讓時間軸穿過 `transpose`。這就是第 8 章的核心想法。

### 3.5 原地修改與 `recompile`

```python
gm2 = fx.symbolic_trace(CRNN().eval())
ref = gm2(x)
for n in gm2.graph.nodes:
    if n.op == "call_function" and n.target is torch.relu:
        n.target = F.gelu
print(torch.equal(gm2(x), ref))      # True：forward 還是舊的程式碼
gm2.graph.eliminate_dead_code()       # 順便刪掉死節點 getitem_1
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

node 名稱沒變（還叫 `relu`），但呼叫的已經是 gelu；`getitem_1` 那一行消失了。

### 3.6 建一張新 graph

手建一張裡面有整數 node 的 graph：

```python
g = fx.Graph()
p = g.placeholder("x")
s = g.call_method("size", (p, 2))                  # 值是 Python int 的 node
sub = g.call_function(operator.sub, (s, 3))        # 另一個 int node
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

用 dict 當 `root`、用 `create_node` 指定名稱：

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

`lint` 會抓出不合法的 graph，例如把 `relu` 的輸入改成排在它後面的 node：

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

最後，用 `node_copy` 與一個 `env` dict 把整張 CRNN graph 複製到新 graph 只要一個短迴圈；`output` 的參數可能是巢狀結構，所以用
`map_arg`：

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

`GraphModule(gm, g2)` 拿 `gm` 當 `root`，所以 `"c1"` 這類 target 會解析到原本的子模組。這個「逐 node 複製、需要時換掉某些 node」
的迴圈，就是第 12 章 builder 的骨架。

## 4. 練習

**E1.** Trace 出來的 CRNN graph 裡，哪個 node 的 `num_users=0`？它為什麼存在？`streamize` 需要把它刪掉嗎？

<details><summary>參考解答</summary>

`getitem_1`（`gru[1]`，`forward` 用 `_` 丟掉的最終 hidden state）。它存在是因為 Python 的解包 `y, _ = ...` 會對兩個元素都呼叫
`getitem`，而 `symbolic_trace` 不做 dead-code elimination。不需要刪：死節點無害，產生的程式碼只是賦值再丟掉
（`getitem_1 = gru[1];  gru = getitem_1 = None`），要刪也只是一行 `gm.graph.eliminate_dead_code()` + `recompile()`（§3.5）。
第 13 章會看到 streaming graph 反而需要 RNN 的最終 hidden state — 它就是下一次呼叫的 state。
</details>

**E2.** Trace `nn.Sequential(nn.Conv1d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv1d(4, 1, 3, padding=1))` 並印出
graph。node 名稱與 `target` 是什麼？為什麼 placeholder 的名字和 CRNN 不一樣？

<details><summary>參考解答</summary>

`input_1`（placeholder，target `'input'` — `nn.Sequential.forward(self, input)` 的參數叫 `input`，`fx` 加上後綴以避免和內建名
衝突），接著 `_0`、`_1`、`_2`（`call_module`，target 是 `'0'`、`'1'`、`'2'`，即 `Sequential` 的子模組名；node 名稱是合法的
Python 識別字，所以前面加底線），最後 `output`。這就是為什麼第 6 章的玩具模型的 state 叫 `s0__0_fifo` 與 `s1__2_fifo`。
</details>

**E3.** 寫一個 `fx.Interpreter` 子類別，找出 CRNN graph 裡哪些 node 的輸出和它的某個輸入 *共用同一塊 storage*（沒有配置新記憶體）。
為什麼量測記憶體用量的程式需要知道這件事？

<details><summary>參考解答</summary>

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

印出 `transpose`、`getitem`、`getitem_1`、`output`：`transpose` 回傳 view；`getitem` 從 tuple 裡取出同一個 tensor 物件；
`output` 直接回傳它的輸入。其他 node（conv、relu、add、pool、gru、fc）都配置新的 storage。量測 working buffer 時若按 tensor
計算，這些 view 會被重複計入；所以第 14 章的 `_LiveTracker` 記的是 `(storage 指標, 大小)` 的集合，而不是 tensor。
（在 `run_node` 裡讀 `self.env[a]` 是安全的：`Interpreter` 要等到某個值的最後一個 user 執行 *完* 才把它從 `env` 釋放。）
</details>

**E4.** 本 repo 的 `_Prop`（`streamization/axis.py:28-56`）繼承 `ShapeProp`，但它的 `run_node` 呼叫的是
`fx.Interpreter.run_node(self, n)` 而不是 `super().run_node(n)`。為什麼？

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

<details><summary>參考解答</summary>

因為 `ShapeProp.run_node` 的錯誤處理（§1.4）不合用：它對任何例外都先 `traceback.print_exc()` 印出整段 traceback，再改丟
`RuntimeError("ShapeProp error for: ...")`，原本的例外型別就不見了。`_Prop` 想要的是：streamization 自己的例外原樣通過，其他例外
轉成一個指名 node、訊息只有一行的 `AxisTrackingError`（例如「sequence length changes 時在某 node 失敗」），而且不印任何東西。
所以它跳過 `ShapeProp.run_node`，直接呼叫祖父類別 `fx.Interpreter.run_node` 做實際執行，再自己補上 metadata 那一段 —
和內建版本一樣用 `map_aggregate` + `_extract_tensor_metadata`，另外多記一個 `meta["type"]`。
</details>

## 下一章

[第 3 章 — 單一路徑網路的 receptive field](ch03_receptive_field_single_path_zh.md)：Distill 的算術，以及它如何
變成報表裡的 `S, a, b` 三欄。
