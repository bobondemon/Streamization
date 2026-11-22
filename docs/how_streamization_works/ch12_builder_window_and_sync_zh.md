# 第 12 章 — Builder I：基礎機制、window 與 sync

[← 回大綱](table_of_content_zh.md) · English: [ch12_builder_window_and_sync.md](ch12_builder_window_and_sync.md) · 下一章：[第 13 章 — Builder II：RNN、transposed conv、upsample、crop](ch13_builder_rnn_convt_upsample_crop_zh.md)

## 目標

* 先看清楚 builder 要產生的是什麼：一個 `forward(x, *states) -> (y, *new_states)` 的 `GraphModule`，以及它的每一行在做什麼。
* 理解 builder 的整體策略：**複製原圖，只把需要跨呼叫記憶的 node 換成一小段子圖**。
* 依序看懂每個機制的「為什麼」與對應的程式碼：`build()` 的四個步驟、長度的整數算術、`emit_copy` 的兩個修正、`emit_window`（forward 與 flush 的差別）、wrapper module、`emit_sync`、兩張 graph 共用一個 `root`。
* 能把 CRNN 產生的 forward 程式碼（`examples/output/crnn/report.txt:33-99`）每一行對應回發出它的 builder 方法。

先備知識：[第 2 章](ch02_torch_fx_primer_zh.md)（§1.5、§3.6：用 `node_copy` / `env` 建新圖）、[第 6 章](ch06_exact_fifo_semantics_zh.md)（FIFO、`k_fwd`、flush 語意）、[第 7 章](ch07_pipeline_and_data_structures_zh.md)（`Kind`、`TemporalSpec`、`StateSpec`、`NodeInfo`）、[第 11 章](ch11_analysis_counts_and_states_zh.md)（每個 node 有哪些 state、`needs_sync`）。

本章只處理 window 與 sync 兩種會記憶的 node；RNN、transposed conv、upsample、crop 在第 13 章。本章所有程式碼都在 `streamization/builder.py`，以下行號都指這個檔案。

## 1. 觀念

### 1.1 目標：builder 要產生什麼

先不看 builder，直接看它的產物。拿第 6 章小模型的第一層 — 一個 `Conv1d(k=3, padding=1)` — 來 streamize：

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

產生的 `forward`（省略了產生器插入、用來釋放變數的 `x = None`），加上註解：

```python
def forward(self, input_1, s0__0_fifo):
    cat = torch.cat([s0__0_fifo, input_1], 2)       # ① buf = FIFO 接上這次的新幀
    size = cat.size(2)                               # ② L = buf 的長度
    sub = size - 3                                   #    n_out = max(0, (L − 3) // 1 + 1)
    add = sub + 1                                    #    = 這次能完全確定的輸出幀數
    max_1 = max(0, add)
    sub_1 = 3 - size                                 # ③ buf 不足 3 幀時補到 3 幀，conv 才跑得動
    max_2 = max(0, sub_1)
    pad = torch.nn.functional.pad(cat, [0, max_2])
    _0__stream = getattr(self, "0__stream")(pad)     # ④ 跑 conv（拿掉時間軸 padding 的版本）
    narrow = _0__stream.narrow(2, 0, max_1)          #    只留前 n_out 幀 → 這次的輸出
    sub_2 = size - max_1                             # ⑤ 消耗掉 n_out 幀，剩下的就是新的 FIFO
    narrow_1 = cat.narrow(2, max_1, sub_2)
    return (narrow, narrow_1)                        # (輸出, 新 state)
```

（`getattr(self, "0__stream")` 只是因為模組名以數字開頭，不能寫成 `self.0__stream`。）逐次呼叫看看：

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

完全就是第 6 章的 FIFO 語意：FIFO 一開始放 `pl = 1` 個 0（left padding）；第一次 `L = 1 + 3 = 4` → 吐 2 幀、留 2 幀；之後每次 `L = 2 + 3 = 5` → 吐 3 幀、留 2 幀；`flush` 補上 `pr = 1` 個 0，`L = 2 + 0 + 1 = 3` → 吐最後 1 幀。合計 12 幀，與 offline 相同。

從這個例子可以讀出 builder 的**產物規格**：

* 簽名是 `forward(x, *states) -> (y, *new_states)`；state 的順序就是 `r.state_specs` 的順序，初始值來自 `r.init_state()`（第 6 章）。runner 只需要反覆做 `y, *st = forward(x, *st)`。
* `flush_gm` 的簽名完全相同，只在最後呼叫一次（通常餵空 chunk），差別在 §1.6。
* 所有「這次有幾幀」都是執行期從 `size()` 算出來的整數 node（第 2 章 §1.6），因為每次呼叫的長度不一定一樣。

本章其餘部分就是在解釋：builder 如何從原圖自動產生這樣的程式碼。

### 1.2 策略：複製原圖，只換掉需要記憶的 node

builder 的輸入是原本的 `GraphModule` 與分析結果 `Analysis`（第 10–11 章），後者對每個 node 都有一個 `NodeInfo`：它的 `Kind`、`TemporalSpec`、以及它擁有的 state。

關鍵觀察：**大多數 node 對一個 chunk 做的事，和對整段序列做的事一樣**。`relu`、`transpose`、`Linear`、兩個已經對齊的分支相加 — 逐幀獨立、不需要記得上一次呼叫，所以直接複製就好。只有「輸出第 j 幀需要看到 *之前或之後* 的輸入幀」的 node 需要記憶，builder 把它們換成一小段子圖（像 §1.1 那樣）。因此 builder 的骨架就是第 2 章 §3.6 的複製迴圈：依拓撲順序走過原圖，每個 node 依 `Kind` 決定怎麼發出：

| `Kind` | builder 怎麼處理 | 本章 |
|---|---|---|
| `CONST`、`POINTWISE`、`LAYOUT` | 原樣複製（`emit_copy`） | §1.5 |
| `SYNC`，且 `needs_sync == False`（分支本來就對齊） | 原樣複製（`emit_copy`） | §1.5 |
| `SYNC`，`needs_sync == True` | 先把各分支對齊再複製（`emit_sync`） | §1.8 |
| `WINDOW`（conv、pool、pad） | FIFO 子圖（`emit_window`） | §1.6–1.7 |
| `RNN`、`CONVT`、`UPSAMPLE`、`CROP_HEAD`、`CROP_TAIL` | 各自的 emitter | 第 13 章 |

一個 `_Builder` 物件負責建 *一張* graph。它帶著的東西（`wrappers.py:19-28`）：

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

* `gm`、`an`、`infos`：原圖與分析結果（唯讀）。
* `final`：`False` 建 forward graph，`True` 建 flush graph（§1.6）。
* `root`：新 `GraphModule` 的子模組 dict，forward 與 flush 共用同一個（§1.9）。
* `g`：正在建的新 graph。
* `env`：原 node → 新 node，和第 2 章 §3.6 的 `env` 一樣。
* `state_in`：state 名稱 → 新 graph 裡代表「上一次的 state」的 placeholder。
* `state_out`：state 名稱 → 代表「這次結束後的新 state」的 node；emitter 在發出子圖時填入。

### 1.3 `build()`：四個步驟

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

1. **原本的輸入**：每個原 placeholder 複製一份（連同 `meta`），記進 `env`。
2. **state 輸入**：依 `state_specs` 的順序，每個 state 一個 placeholder，記進 `state_in`。步驟 1、2 決定了簽名 `forward(input_1, s0__0_fifo)`。
3. **逐 node 發出**：其他 node 交給 `_emit`（下面）。發出原 node `n` 的過程中新建的每個 node 都標上 `meta["orig"] = n.name` — 一個原 node 可能變成十幾個新 node（§1.1 的 conv 變成 12 個），這個標記讓 report 能把記憶體用量歸回原 node（第 14 章），也方便除錯。
   之後（`builder.py:140-144`），若某個 chunk 的 `dequantize` 副本的讀者全都改用整數 state（§1.6），它已沒有 user，會被刪掉，所以 graph 對每個消費者只保留一個 dequantize。
4. **輸出**：`emit_output` 把回傳值改成 `(原本的輸出, *新 state)`，順序同樣是 `state_specs`：

```python
# streamization/builder.py:247-250
def emit_output(self, n: Node):
    out = map_arg(n.args[0], self.lookup)
    states = [self.state_out[st.name] for st in self.an.state_specs]
    self.g.output((out, *states))
```

`_emit` 就是 §1.2 那張表的程式碼版：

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

（`if True:` 只是縮排的遺跡，沒有作用。）主體是最後那串 `if / elif`；`emit_rnn` 以下的五個 emitter 在第 13 章。前面的特例：

* `get_attr`：模型直接引用參數或 buffer（例如 `F.conv1d(x, self.w)` 的 `self.w`）。新 `GraphModule` 的 `root` 是一個全新的 dict，所以要把那個 tensor 從原模型取出（`_get_attr`，`builder.py:511-515`）放進 `root`，再複製 node。
* 標了 `WRITES` 的 node 會寫進 `inplace.out_of_place` 放在它前面的私有 clone（第 7 章）。對「原樣複製」的 op 這是安全的；但 window、scan 等有 state 的 op 是在這裡組出來的 buffer 上計算，寫進去會改壞 state，所以拒絕。
* 對 tuple 做 `getitem`：RNN 的 emitter 會在 `env` 裡存一個 *新 node 的 tuple*，之後的 `y[0]` 在建圖時直接取出對應的 node，不產生新 node。第 13 章會用到，本章可以忽略。

### 1.4 長度算術：值為整數的 node 與常數摺疊

§1.1 裡 `size - 3`、`max(0, add)` 這些整數必須在 *執行期* 計算：warm-up 期間 FIFO 還在長大、使用者可以用任意長度切塊、flush 時 chunk 是空的，所以同一行在不同呼叫裡得到不同的值。但其中很多運算元在建圖時就已知（`k_eff = 3`、`s = 1`），沒必要變成 node。builder 用一組小工具處理這件事 — 兩個運算元都是 Python `int` 就直接算出 `int`，否則才發出 node：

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

`add / mul / min_` 同樣的寫法（`builder.py:57-86`），另外 `add(a, 0)`、`mul(a, 1)`、`floordiv(a, 1)` 直接回傳 `a`。效果：stride 1 的 conv（§1.1）完全沒有 `floordiv` 與 `mul` node；stride 2 的 CRNN `c1` 才有：

```python
sub = size - 5                 # L − k_fwd
floordiv = sub // 2            # // s        ← s = 2 才出現
add = floordiv + 1
max_1 = max(0, add)            # n_out
...
mul = max_1 * 2                # consumed = n_out · s   ← s = 2 才出現
sub_2 = size - mul
```

三個 tensor 小工具也順手省掉多餘的 node：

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

`pad_time` 只在時間維 `dim` 補 `left / right` 幀：`F.pad` 的 pad list 從 *最後一維* 往前排，所以時間維前面要先放 `rank − 1 − dim` 對 0（時間是最後一維時就是 `[left, right]`，如 §1.1 的 `[0, max_2]`）；補的值不是 0 時才加 `value` kwarg（§3.1 的 max-pool）。

### 1.5 `emit_copy`：原樣複製，加兩個修正

`emit_copy` 負責把「不必記憶」的 node 搬進串流圖：`CONST`、`POINTWISE`、`LAYOUT`，以及已經對齊、不需要 delay line 的 `SYNC`。預設是原樣複製，但有兩處在串流時會壞掉，所以先修再複製。

流程是：先登記 module → 必要時改寫 `view` / `reshape` 的時間長度 → 其餘走 `_copy_with`。

**預設：原樣複製。** 最後一行：

```python
# streamization/builder.py:234
self.env[n] = self._copy_with(n, {})
```

就是把原圖這個 node 拷到新圖，引數經 `lookup` 換成串流圖裡對應的 node，再記入 `env`。`relu`、`add`、`Linear` 大多走這裡。

`_copy_with` 用 `node_copy` 複製 node，參數先查 `local`（`emit_sync` 用它換成對齊後的分支，§1.8），查不到才交給 `lookup`；一般複製傳空 dict：

```python
# streamization/builder.py:192-194
def _copy_with(self, n: Node, local: dict) -> Node:
    new = self.g.node_copy(n, lambda a: local[a] if a in local else self.lookup(a))
    return new
```

`lookup` 就是查 `env`：原圖的 node → 串流圖裡對應的 node（若查到的是 tuple 就報錯，那是 RNN 的輸出，第 13 章）：

```python
# streamization/builder.py:186-190
def lookup(self, n: Node):
    v = self.env[n]
    if isinstance(v, (tuple, list)):
        raise UnsupportedOpError(n.name, "tuple value used directly")
    return v
```

**修正 (a)：in-place module。**

```python
# streamization/builder.py:207
self._register_module_node(n)
```

`_register_module_node`：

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

若這是 `call_module`，把 submodule 放進新圖的 `root`。若它有 `inplace=True`（例如 `nn.ReLU(inplace=True)`），先淺拷貝再把副本的 `inplace` 關掉。原模型不變。

原因：串流圖裡很多 tensor 是 `narrow` 出來的 view，和 FIFO 共用同一塊 storage。in-place 會直接改那塊記憶體，可能把下一次還要用的 state 改壞。一律改成非 in-place，多配置一個 tensor，換安全性。

其他 in-place 寫入不必在這裡修：分析之前，`inplace.out_of_place`（第 7 章）已經把之後的讀取改接到那次寫入，也讓它碰不到別人的記憶體。`relu_`、`sigmoid_`、`tanh_` 與 `F.relu(y, inplace=True)` 已換成精確等價的 out-of-place 版本；其他的（`y.mul_(2)`、`out=y`）前面有一個 `clone`，所以複製出來的仍是 in-place — `y.clone().mul_(2)` — 語意和原本完全相同（連 dtype 在內），又碰不到 FIFO、呼叫端的 chunk 或先前算好的值。改名成 `mul` 反而不精確：`mul_` 保持 `y` 的 dtype，`mul` 會升型，還有些（`fill_`、`zero_`）根本沒有 out-of-place 的 method。

**修正 (b)：`view` / `reshape` 的時間長度。** registry 會給 `view` / `reshape` 標上 `rewrite_time_size`（第 9 章 §2.4）。offline 時 shape 裡的 `T` 是整段網路輸入的長度；串流時每次只有一個 chunk，而且經過 conv 之後輸出幀數還可能比輸入少。若原樣複製 `view(B, 2, 2, 16)`，warm-up 那一輪只有 4 幀就會炸掉。

所以這段把 shape 的時間項，換成「這個 node 自己輸入目前有多長」：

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

拆開看：

* `x` 是被 reshape 的 tensor；`xn` 是它在串流圖裡的對應 node。
* `shape` 要相容兩種寫法：`x.view(B, C, T)` → 引數是散開的，用 `n.args[1:]`；`x.view((B, C, T))` / `reshape(x, (B, C, T))` → 引數是一個 tuple，用 `n.args[1]`。
* `map_arg(..., self.lookup)` 把 shape 裡還是 FX node 的東西（例如 `getitem` 取出的 `B`）換成新圖的 node。
* `shape[out_time_dim] = size(xn, t_in)`：量輸入沿時間維的實際長度，寫進輸出 shape 的時間格。`t_in` 是輸入的時間維，`out_time_dim` 是 view 之後時間軸所在的維，`LAYOUT` 可能把軸搬走，所以兩個 index 不一定相同。
* 重建 node 時維持原本呼叫形式：本來傳 tuple 就仍傳 tuple，本來散開就仍散開。

**對照。**

| 順序 | 碰到什麼 | 做什麼 |
|---|---|---|
| 每次 | `call_module` | 登記進 `root`；`inplace=True` 就拷一份關掉 |
| 再來 | 帶 `rewrite_time_size` 的 `view` / `reshape` | 時間項改成 `size(輸入, 時間維)` 後複製，結束 |
| 否則 | `relu`、`add`、`Linear` … | `_copy_with` 原樣複製 |

### 1.6 `emit_window`：把 FIFO 寫成 graph

`emit_window` 處理 conv、pool、`F.pad` 這類 `WINDOW` node：把它們換成「FIFO → 計算 → 只留確定的幀 → 更新 FIFO」的子圖。§1.1 程式碼裡標的 ①–⑤ 就是這幾步：

```
buf   = cat(state, x)                                  ① FIFO 接上新幀
buf   = pad(buf, right = pr, value)       只在 flush   ①' 補上序列結尾之後的 right padding
L     = size(buf, t)                                   ②
k_cnt = k_eff if flush else k_fwd
n_out = max(0, (L − k_cnt) // s + 1)                   ②  這次能完全確定的輸出幀數
pb    = pad(buf, right = max(0, k_eff − L), value)     ③  讓計算步驟至少看到 k_eff 幀
y     = narrow(compute(pb), t, 0, n_out)               ④  §1.7
consumed = n_out · s;   flush 時 consumed = min(consumed, L)
state'   = narrow(buf, t, consumed, L − consumed)      ⑤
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

| 步驟 | 行 | 做什麼 |
|---|---|---|
| 準備 | `builder.py:281-288` | 帶時間軸的輸入 `x`（`_time_src`，`builder.py:318-323`）、這層唯一的 `fifo` state `st`、padding 值 `v`（max-pool 是 `-inf`，其他是 0）— 整數 state（見下）時 `x` 是 dequantize 的整數輸入，`v` 是整數的 padding 值 |
| ① | `builder.py:276` | 上次剩下的幀接上新幀（一開始 state 是 `pl` 個 padding 幀，第 6 章） |
| ①' | `builder.py:290-291` | 只在 flush：補上 `pr` 個 right padding 幀 |
| ② | `builder.py:292-294` | 這次能完全確定的輸出幀數，規則同第 6 章的 `N(T)`；forward 用 `k_fwd`，避免 `k < s` 的層吃掉還沒到齊的區塊 |
| ③ | `builder.py:295` | `buf` 比 kernel 短時補到 `k_eff` 幀，conv 才不會報錯；這時 `n_out` 一定是 0，補出來的結果會在 ④ 丟掉。整數 state 時接著由 `_decode` 在補好的 buffer 上重新發出 dequantize |
| ④ | `builder.py:296-297` | 計算（§1.7），只留前 `n_out` 幀，記進 `env` 給下游用 |
| ⑤ | `builder.py:298-301` | 丟掉用完的 `n_out · s` 幀，剩下的存成新 state，由 `emit_output` 回傳（§1.3） |

**整數 state。** 量化 graph（`docs/pt2e.md`）裡 conv 的輸入常是 `dequantize(q)`。這時第 11 章 §1.5 讓 FIFO 用 `q` 的整數 dtype 與整數 padding 值（`spec.extra["int_state"]`），這裡唯一的差別是 decode 的位置：`x` 是 `q`（第 258 行）、`v` 是整數 padding（第 261 行），`_decode`（`builder.py:303-308`）在 compute 之前把原本的 dequantize 複製到補好的 buffer 上（第 268 行）。dequantize 是逐元素運算，所以 compute 看到的值逐 bit 相同；int8 時 state 只有四分之一的 bytes，且 dequantize 直接餵 conv。沒有 decoder 時 `_decode` 原樣回傳輸入，也就是上面的 float 路徑。

**flush graph（`final=True`）的三處不同**（第 6 章 §1.4）：

1. **①' 補 right padding**：序列結束了，offline 補在尾端的 `pr` 幀現在才出現，每層補自己的。
2. **用 `k_eff` 計數**：不會再有新幀，能算的都要吐出。例如 `Conv1d(k=1, s=2)` 剩 1 幀時，forward 要等第 2 幀（`k_fwd = 2`），flush 直接算（`k_eff = 1`）。
3. **消耗量夾到 `L`**：承上例，`n_out · s = 2` 但 buf 只有 1 幀，不夾住的話 `narrow` 會失敗（練習 E2）。

### 1.7 計算步驟：為什麼需要 wrapper module

④ 的 `compute(pb)` 不能直接呼叫原本的 conv：原本的 `Conv1d(padding=1)` 會自己在時間軸兩端各補 1 幀，但左邊的 padding 已經在 FIFO 裡（初始 state），右邊的 padding 由 flush 補上（①'）— 再補一次就錯了。另一方面，`Conv2d` 在 *非時間軸*（例如頻率軸）的 padding 必須保留。所以 builder 包一層 wrapper：**用原本的權重，但把 padding 的時間項設成 0**。

```python
# streamization/wrappers.py:23-28
def zero_time(v, nd: int, ki: int) -> tuple:
    v = list(v) if isinstance(v, (tuple, list)) else [v] * nd
    if len(v) == 1 and nd > 1:
        v = v * nd
    v[ki] = 0
    return tuple(v)
```

`nd` 是 conv 的空間維數（1 或 2），`ki` 是 `TemporalSpec.kernel_index`：padding tuple 裡哪一項是時間（第 7 章；1-D 時是 0）。`padding=1` 先展開成 `[1] * nd`，再把時間那一項設 0：1-D 得到 `(0,)`，時間在 H 軸的 2-D 得到 `(0, 1)`。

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

* `self.m = m` 存的是 **原本那個 module**，不是副本：`forward` 直接用 `m.weight`、`m.bias`，所以參數和 offline 模型共用（§1.9）。
* 一般情況（`padding` 是數字或 tuple）只有最後一行 `else` 分支：`self.pad = zero_time(...)`。
* `padding` 是字串（`'valid'` / `'same'`）時，`F.conv` 的 padding 參數全部給 0；但 2-D `'same'` 在非時間軸還需要 padding，所以先算出那一軸的左右補多少（`prepad`），在 `forward` 裡用 `F.pad` 先補上。1-D `'same'` 的時間軸 padding 則和其他情況一樣，由 FIFO 與 flush 負責。
* `forward` 最後呼叫 `F.conv1d` / `F.conv2d`（`_CONV[nd]`），stride、dilation、groups 都照抄原 module。

`StreamPool`（`wrappers.py:59-76`）是同樣的想法：時間項 padding 設 0，`ceil_mode` 一律用 `False`（`ceil_mode` 的處理在 registry，第 9 章）。max-pool 的 FIFO 用 `-inf` 當 padding 值，padding 幀永遠不會成為最大值；如果用 0，輸入全為負數時就錯了（練習 E4）。

④ 實際產生哪一種計算，由 registry 事先放在 `spec.recipe_args["type"]` 的那張便條決定（第 7 章、第 9 章 §2.11）。負責讀便條的程式叫 **recipe**，五個 WINDOW 的內建 recipe 都在 `registry/recipes/builtin.py`：

| `recipe_args["type"]` | 產生的計算 |
|---|---|
| `conv_module`（`nn.Conv1d/2d`） | `StreamConv` wrapper，用 `call_module` 呼叫 |
| `pool_module`、`pool_fn`（`nn.MaxPool1d`、`F.avg_pool1d` …） | `StreamPool` wrapper |
| `conv_fn`（`F.conv1d(x, w, b, ...)`） | 直接呼叫原本的函數，padding 參數經過 `zero_time` |
| `pad`（`F.pad`、`nn.ConstantPad1d`） | 原本的 `F.pad`，但時間軸那兩項設 0；全部變 0 時就不產生 node，直接回傳 `pb` |

最後一列值得多說一句：`F.pad` 在 registry 裡被當成 `k = 1, s = 1` 的 window（第 9 章），它在時間軸補的幀由 FIFO（左）與 flush（右）提供，所以計算步驟只剩非時間軸的 padding。

recipe 和 handler 放在同一個 registry 裡，以 `(Kind, recipe_args["type"])` 為 key。`emit_window_compute` 就是那次查表，它把備妥的 `pb` 包成一個 `EmitCtx` 交給 recipe：

```python
# streamization/builder.py:310-316
def emit_window_compute(self, n: Node, spec: TemporalSpec, pb: Node) -> Node:
    """Hand the buffered, padded input to the op's registered recipe."""
    recipe = lookup_recipe(Kind.WINDOW, spec, n)
    return recipe(self._emit_ctx(n, spec, pb))

def _emit_ctx(self, n: Node, spec: TemporalSpec, x: Node, src: Node = None) -> EmitCtx:
    return EmitCtx(self, n, spec, x, src)
```

`EmitCtx`（`registry/recipes/emit.py:39-117`）就是第 9 章 §2.11 裡那個 `ec`：**recipe 的工作台**。builder 沒有把自己交給 recipe，而是把「recipe 准許用的那一小部分」包成這個物件 —— 否則第三方每註冊一個 op，都得先讀懂 `_Builder` 的內部狀態。

| 成員 | 用途 |
|---|---|
| `ec.x` | 備妥的輸入（新 graph 上的 node）。WINDOW 是接好 FIFO、必要時補過的 `pb`；CONVT / UPSAMPLE 則是補到至少 1 幀的 `x1`（第 13 章） |
| `ec.node`、`ec.spec`、`ec.recipe_args` | 原 node、它的 spec、handler 留的便條（就是上面 ④ 的 `spec.recipe_args`，同一個 dict） |
| `ec.src` | 原圖裡帶時間的那個輸入 node；`interpolate_fn` 用它做 `copy_node({src: x})` |
| `ec.ki` | padding tuple 裡哪一項是時間（`pad` recipe 沒有時間項，是 `None`） |
| `ec.target`、`ec.name` | 原 node 的 target 與名字，用來組 wrapper 的名字 |
| `ec.final` | 現在建的是 flush graph 嗎 |
| `ec.module()`、`ec.submodule(target)` | 從**原模型**取出 submodule |
| `ec.new_module(name, m)` | 把 wrapper 掛進 `root`，名字自動去重 |
| `ec.keep_module(target)` | 原 module 原樣搬過去（`upsample_module` 用） |
| `ec.lookup(n)`、`ec.value(v)` | 原圖 node → 新圖 node；literal 原樣留下（`conv_fn` 的 bias 可能是 `None`） |
| `ec.call_module`、`ec.call_function`、`ec.copy_node` | 在新 graph 上長出 node |
| `ec.graph` | 新 graph 本身，給上面沒涵蓋到的情況 |
| `ec.err(reason)` | 丟出指名這個 node 的 `UnsupportedOpError` |

裡面沒有 `state_in` / `state_out`，也沒有長度：那些由 `emit_window` 在呼叫前後處理掉了（§1.6），所以 recipe 看不到 FIFO、看不到 `n_out`，也不需要知道自己在哪張 graph 裡 —— 同一個 recipe 因此能服務兩張圖。

`root` 也刻意不給。兩張 graph 共用同一個 module dict（§1.9），recipe 若寫死 `root["c1__stream"] = ...` 會和另一張撞名，所以必須走 `new_module`。同樣地，recipe **不可以改原模型的 submodule**：它會跑兩次，改一次就污染了 offline 的權重。要改 padding 就包一層 `StreamConv`，不要寫 `m.padding = 0`。

`conv_module` 這個 recipe 正是這樣做的：

```python
# streamization/registry/recipes/builtin.py:29-33
def conv_module(ec: EmitCtx):
    c = ec.recipe_args
    m = ec.submodule(c["target"])
    name = ec.new_module(f"{c['target']}__stream", StreamConv(m, c["nd"], ec.ki))
    return ec.call_module(name, (ec.x,))
```

沒有註冊過的 `recipe_args["type"]` 會丟出 `unknown window recipe <type>`；第三方的 op 如果宣告了 type 卻忘了寫 recipe，拿到的也是這個錯誤。

wrapper 需要一個名字才能放進 `root`，`new_module` 負責取一個不重複的名字：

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

`"c1__stream"`；原 target 若有點（`"enc.conv"`）先換成底線，避免 `GraphModule` 把它當成子模組路徑（第 2 章 §1.3）；名字已被占用就加 `_1`、`_2`。所以 flush graph 裡同一個 conv 的 wrapper 叫 `c1__stream_1`（§1.9）。

### 1.8 `emit_sync`：讓分支對齊

多輸入的 op（`add`、`cat`、`mul` …）是 `SYNC`。第 4、11 章說明過：兩個分支到達同一個 op 時，每次呼叫的幀數可能不同。CRNN 的 residual `add = relu_1 + relu`：`relu_1` 多經過一層 `c2`（`pl = 1, k = 3`），比 `relu` 慢 1 幀，所以第 11 章為 `relu` 分支建了一個 `sync` state `s2_add_sync_relu`，steady state 時存 1 幀。

`emit_sync` 的做法很直接：

1. 對每個帶時間軸的輸入：有 sync state 的分支 `buf = cat(state, x)`，沒有的就是 `x`；記下各自的長度 `L_i`。
2. `m = min(L_1, L_2, …)`：這次各分支都有的幀數。
3. 每個分支取前 `m` 幀；有 state 的分支把剩下的 `L_i − m` 幀存成新 state。
4. 用對齊後的輸入複製原本的 op。

以 CRNN 的 hop 4 為例（每次呼叫 `c1` 吐 2 幀）：第一次呼叫 `relu_1` 還是 0 幀、`relu` 的 buf 是 `0 + 1 = 1` 幀，`m = 0`，`add` 輸出 0 幀、state 留 1 幀；之後每次 `relu_1` 有 2 幀、`relu` 的 buf 是 `1 + 2 = 3` 幀，`m = 2`，state 永遠留 1 幀。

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

* `by_src`：從 state 名稱反查它屬於哪個分支。sync state 的名稱是 `s{i}_{node}_sync_{分支}`（第 11 章 §1.5），例如 `s2_add_sync_relu` 以 `_add_sync_` 切開得到 `relu`。
* 迴圈跳過三種輸入：重複出現的（`x + x` 只處理一次）、沒有時間軸的（常數、整數 node）、以及不帶幀率的。
* 第一個 `for` 是步驟 1，第二個是步驟 2，第三個是步驟 3；最後一行是步驟 4 — `_copy_with` 的 `local` 把原本的輸入 `relu` 換成 `narrow(buf, 0, m)`，於是複製出來的 `add` 加的是對齊後的兩個分支（§1.5）。
* `dec`：分支是 dequantize、且第 11 章給它的 delay line 整數 state 時，`buf` 存的是 dequantize 的整數輸入，`_decode` 再把對齊後的片段轉回 float（同 §1.6）。

`needs_sync == False` 的 SYNC node（分支本來就同步）根本不會走到這裡，直接 `emit_copy`（§1.2）。

### 1.9 兩張 graph、一個 root

最後，`build_graphs` 把上面的一切組起來：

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

* 兩個 `_Builder`，唯一的差別是 `final`；兩次都走完整個 `build()`，得到兩張獨立的 graph。
* 兩者共用同一個 `root` dict。wrapper 每張 graph 各建一個（`c1__stream` 與 `c1__stream_1`），但它們的 `self.m` 是同一個原始 module；一般 module 以原 target 登記（§1.5），第二次建圖只是把 `root["fc"]` 覆寫成同一個物件。**整個過程沒有 deepcopy**：offline 模型、`forward_gm`、`flush_gm` 共用同一份參數，改動原模型的權重，串流版本也跟著變。
* `lint()` 做最後的合法性檢查（第 2 章 §1.5），再包成 `GraphModule`（`root` 是 dict，第 2 章 §1.3），並設成 eval 模式。

## 2. 程式碼在哪裡

| 觀念 | 程式碼（`streamization/builder.py`） | 本章 |
|---|---|---|
| builder 帶的狀態 | `builder.py:31-42` `_Builder.__init__` | §1.2 |
| 四個步驟 | `builder.py:119-145` `build`、`builder.py:247-250` `emit_output` | §1.3 |
| 依 `Kind` 分派 | `builder.py:147-184` `_emit`（`get_attr` 在 `builder.py:152-155`，tuple `getitem` 在 `builder.py:160-162`） | §1.3 |
| 整數算術與常數摺疊 | `builder.py:46-91` `size / sub / add / mul / floordiv / max_ / min_ / gt0` | §1.4 |
| tensor 小工具 | `builder.py:93-107` `cat / narrow / pad_time` | §1.4 |
| 複製與兩個修正 | `builder.py:186-194` `lookup / _copy_with`、`builder.py:196-202` `_register_module_node`、`builder.py:205-234` `emit_copy` | §1.5 |
| window 的 FIFO 子圖 | `builder.py:280-301` `emit_window`、`builder.py:318-323` `_time_src` | §1.6 |
| 計算步驟與 wrapper | `wrappers.py:23-28` `zero_time`、`wrappers.py:31-56` `StreamConv`、`wrappers.py:59-76` `StreamPool`、`builder.py:310-313` `emit_window_compute`, `registry/recipes/builtin.py` the recipes、`builder.py:109-116` `new_module` | §1.7 |
| 分支對齊 | `builder.py:253-277` `emit_sync` | §1.8 |
| 兩張 graph、共用 root | `builder.py:518-529` `build_graphs` | §1.9 |

## 3. 手算範例

### 3.1 逐行讀 CRNN 產生的 forward

`examples/output/crnn/report.txt:33-99` 就是 CRNN 的 `result.forward_gm.code`。簽名是 `build()` 步驟 1、2 的結果：原始 placeholder，接著第 11 章的五個 state：

```python
def forward(self, x, s0_c1_fifo, s1_c2_fifo, s2_add_sync_relu, s3_pool_fifo, s4_gru_h):
```

**`c1` 區塊**（`emit_window`，`k_eff = k_fwd = 5`、`s = 2`、時間維 2）：和 §1.1 同樣的五個步驟，只是 stride 2 多了 `floordiv` 與 `mul`：

```python
cat = torch.cat([s0_c1_fifo, x], 2)        # ① buf = cat(state, x)                     §1.6
size = cat.size(2)                          # ② L
sub = size - 5                              #    L − k_fwd
floordiv = sub // 2                         #    // s                                    §1.4
add = floordiv + 1                          #    + 1
max_1 = max(0, add)                         #    n_out
sub_1 = 5 - size                            # ③ k_eff − L
max_2 = max(0, sub_1)                       #    補到讓 conv 至少看到 k_eff 幀
pad = torch.nn.functional.pad(cat, [0, max_2])                    # pad_time            §1.4
c1__stream = self.c1__stream(pad)           # ④ StreamConv：padding=(0,) 的 conv1d    §1.7
narrow = c1__stream.narrow(2, 0, max_1)     #    y = 前 n_out 幀
mul = max_1 * 2                             # ⑤ consumed = n_out · s
sub_2 = size - mul                          #    L − consumed
narrow_1 = cat.narrow(2, mul, sub_2)        #    新的 FIFO state（當第 1 個 state 回傳）
```

**`c2` 區塊**（`k = 3`、`s = 1`）：結構相同，`floordiv(…, 1)` 與 `mul(…, 1)` 被摺疊掉（§1.4）。兩個 relu 都是 `emit_copy`（`relu = torch.relu(narrow)`）。

**`add` 區塊**（`emit_sync`，§1.8）：`relu_1` 沒有 state，`relu` 有 `s2_add_sync_relu`：

```python
size_2 = relu_1.size(2)                                   # 分支 relu_1 的 L（沒有 state，buf 就是 x）
cat_2 = torch.cat([s2_add_sync_relu, relu], 2)            # 分支 relu 的 buf = cat(state, x)
size_3 = cat_2.size(2)
min_1 = min(size_2, size_3)                               # m
narrow_4 = relu_1.narrow(2, 0, min_1)                     # 分支 1 → 前 m 幀
narrow_5 = cat_2.narrow(2, 0, min_1)                      # 分支 2 → 前 m 幀
sub_6 = size_3 - min_1
narrow_6 = cat_2.narrow(2, min_1, sub_6)                  # 剩餘 → 新的 sync state
add_2 = narrow_4 + narrow_5                               # 用 local 複製的原始 op
```

**`pool` 區塊**（`pad_value = -inf` 的 `emit_window`）：和 `c1` 一樣，只是 pad 帶著 `value = -inf`（`pad_time` 只在值不是 0 時加上 `value`，§1.4），計算用 `StreamPool("max", …)`（§1.7）：

```python
pad_2 = torch.nn.functional.pad(cat_3, [0, max_6], value = -inf)
pool__stream = self.pool__stream(pad_2)
```

`transpose`、`gru`、`getitem`、`fc` 幾行屬於第 13 章（`emit_rnn`）與 `emit_copy`；最後一行 `return (fc, narrow_1, narrow_3, narrow_6, narrow_8, add_4)` 是 `emit_output`：輸出之後接五個新 state，順序同 `state_specs`。

驗證 §1.3 的 `meta["orig"]` 與 §1.9 的共用：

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

### 3.2 兩層 conv 小模型的 forward 與 flush

第 6 章的完整小模型（Conv1d(1, 4, k=3, p=1) → ReLU → Conv1d(4, 1, k=3, p=1)）能同時看見 flush 的三個差異（§1.6）：

```python
torch.manual_seed(0)
m = nn.Sequential(nn.Conv1d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv1d(4, 1, 3, padding=1)).eval()
r = streamize(m, torch.randn(1, 1, 12))
print(r.flush_gm.code)
```

只截第一層（第二層結構相同）：

```python
def forward(self, input_1, s0__0_fifo, s1__2_fifo):
    cat = torch.cat([s0__0_fifo, input_1], 2)
    pad = torch.nn.functional.pad(cat, [0, 1])          # (1) 補上 right padding pr = 1
    size = pad.size(2)
    sub = size - 3                                       # (2) k_cnt = k_eff = 3（這一層 k_fwd 也是 3）
    add = sub + 1
    max_1 = max(0, add)
    sub_1 = 3 - size
    max_2 = max(0, sub_1)
    pad_1 = torch.nn.functional.pad(pad, [0, max_2])
    _0__stream_1 = getattr(self, "0__stream_1")(pad_1)  # wrapper 的 flush 副本（§1.9）
    narrow = _0__stream_1.narrow(2, 0, max_1)
    min_1 = min(max_1, size)                             # (3) consumed = min(n_out·s, L)
    sub_2 = size - min_1
    narrow_1 = pad.narrow(2, min_1, sub_2)               # 殘餘 state（從補過 padding 的 buf narrow 出來）
    ...
```

forward graph 的同一區塊是 `cat = …; size = cat.size(2); sub = size - 3; …; narrow_1 = cat.narrow(2, max_1, sub_2)`：沒有 `pad(…, [0, 1])`、沒有 `min`。以每次 3 幀餵完 12 幀後，兩個 FIFO 各剩 2 幀（`[(1, 1, 2), (1, 4, 2)]`）。flush 時第一層的 buffer 變成 `2 + 0 + 1 = 3` 幀 → 吐 1 幀；第二層的 buffer 變成 `2 + 1 + 1 = 4` 幀 → 吐 2 幀：就是第 1 章回報的 2 個 tail 幀。

## 4. 練習

**E1.** CRNN 程式碼裡 `c2` 區塊沒有 `floordiv` 也沒有 `mul` node，`c1` 兩者都有。是 §1.4 的哪幾行造成的？如果 `c2` 是 `stride=3` 會怎樣？

<details><summary>參考解答</summary>

`floordiv` 裡的 `if isinstance(b, int) and b == 1: return a`（`builder.py:74-75`），以及 `mul` 裡同樣的 `b == 1` 分支（`builder.py:67-68`），所以 `s = 1` 時兩個 node 都消失；`add(…, 1)` 仍會建 node，因為只有加 0 才省略。若 `stride=3`，區塊會變成 `floordiv = sub_3 // 3`、`mul = max_3 * 3`，和 `c1` 一樣只是 `2` 換成 `3`。（在 CRNN 本身這個改動會在 builder 之前就被拒絕：residual add 會把 `S = 2` 的 `relu` 和 `S = 6` 的 `relu_1` 加在一起，所以請在沒有 skip connection 的鏈上試。）
</details>

**E2.** 對 7 幀的輸入 streamize `nn.Sequential(nn.Conv1d(2, 2, 1, stride=2))`，餵 `[0:3]`、`[3:6]`，再 `flush(x[..., 6:])`。預測每次呼叫吐的幀數，並解釋為什麼 flush graph 需要 `min(consumed, L)`。

<details><summary>參考解答</summary>

`k_eff = 1`、`k_fwd = 2`。forward：3 幀 → `n_out = (3 − 2)//2 + 1 = 1`，state 留 `3 − 2 = 1`；接著 `L = 4` → 2 幀，state 0。flush：`L = 1`、`k_cnt = k_eff = 1` → `n_out = (1 − 1)//2 + 1 = 1`，但 `consumed = 2 > L`；沒有夾住的話 `narrow(buf, 2, −1)` 會失敗。合計 `1 + 2 + 1 = 4` 幀，等於 offline 的 `Conv1d(k=1, s=2)` 對 7 幀的輸出（`(7 − 1)//2 + 1 = 4`）。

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

最後一行就是 flush graph 裡的 `min(consumed, L)`（`mul` 是 `n_out · s`，`size` 是 `L`）。
</details>

**E3.** 為什麼 flush graph 有 `c1__stream_1`，卻和 forward graph 共用同一個 `fc`？

<details><summary>參考解答</summary>

wrapper 由 `new_module` 登記（§1.7）：每張 graph 都建一個新的 `StreamConv`，名稱被占用時加 `_1`，所以每張 graph 有自己的 wrapper（但共用 `m` 與它的參數）。一般 module 由 `_register_module_node` 以原始 target 存入（§1.5），第二次建圖只是用同一個物件覆寫 `root["fc"]` — 一個項目、兩張 graph 使用。（`gru` 也以原 target 登記，由第 13 章的 `emit_rnn` 負責。）
</details>

**E4.** `s3_pool_fifo` 的 `init_value = -inf`。找出確保 `-inf` 能被正確處理的三個地方。

<details><summary>參考解答</summary>

(1) `init_state` 用 `spec.init_value` 填初始 FIFO（`temporal.py:180-181`，第 6 章）；(2) `emit_window` 把 `v = spec.pad_value` 傳給兩個 `pad_time`（§1.6），而 `pad_time` 在值不是 0 時加上 `value` kwarg（§1.4），所以產生 `pad_2 = F.pad(cat_3, [0, max_6], value = -inf)`；(3) `StreamPool` 把時間軸 padding 歸零（`wrappers.py:66`），`max_pool1d` 不會再自己補 0。`tests/test_window.py:53-56` 用全負的輸入驗證這件事。
</details>

## 下一章

[第 13 章 — Builder II：RNN、transposed conv、upsample、crop](ch13_builder_rnn_convt_upsample_crop_zh.md)：需要的不只是 `cat → 計算 → narrow` 的 emitter — RNN 的空 chunk gate，以及 transposed convolution 的 overlap-add tail / drop / hold。
