# 第 8 章 — 時間軸追蹤

[← 回大綱](table_of_content_zh.md) · English: [ch08_axis_tracking.md](ch08_axis_tracking.md) · 下一章：[第 9 章 — Op registry](ch09_registry_op_handlers_zh.md)

## 目標

* 了解 `axis.py` 如何在完全不需要 per-op 知識的情況下找出「每個」node 的時間軸（與 batch 軸）：把模型跑三次，看哪一維在變。
* 從頭到尾跟一遍 `classify_graph`：三次 `ShapeProp`、「唯一隨長度改變的維度」規則、`length_step` 搜尋、延後報錯（deferred error）、各 Kind 的長度檢查、動態長度規則。
* 能讀懂一個 `AxisTrackingError`，並知道它來自哪一個丟出點。

先備知識：[第 2 章](ch02_torch_fx_primer_zh.md)（`ShapeProp`、`Interpreter`、`node.meta`）、[第 7 章](ch07_pipeline_and_data_structures_zh.md)（`NodeInfo`、`TemporalSpec.extra`）。

## 1. 觀念

### 1.1 用「擾動」找時間軸

要串流，得先知道每個 node 的哪一維是時間。`Conv1d` 的時間軸很好猜，但 `transpose`、`view(B, -1, T)`、`x[:, 0]` 或使用者自訂的 module 都會移動或改變維度；若要逐一為每種 op 寫 shape 推導規則，只要錯一個，整條串流就錯了。`axis.py` 用一個實驗避開這一切（`axis.py:3-6`）：

> 把模型跑三次 `ShapeProp` — 用範例輸入的長度 `L`、較長的長度（通常是 `2L`）、以及 batch `B + 1` — 對每個 node，取「唯一隨長度改變大小的那一維」當它的時間軸（隨 batch 改變的那一維當 batch 軸）。

每個 node 因此得到一筆 `ShapeRuns` 紀錄：長度 `L` 時的 shape（`base`）、較長長度時的（`longer`）、`B + 1` 時的（`batch`），以及推論出的 `time_dim` / `batch_dim`。比較 `base` 與 `longer` 有三種結果：

* 沒有任何一維改變 → 這個 node 沒有時間軸（`time_dim = None`：權重、`x.size(0)`、RNN 的最終 state）；
* 恰好一維改變 → 那就是時間軸；
* rank 改變，或超過一維在變 → 時間軸「糾纏」了（entangled；例如 `T × T` 的 attention 矩陣）→ `AxisTrackingError`。

### 1.2 為什麼是 2L，以及 `length_step` 搜尋

第二次跑把長度加倍，而不是多加幾幀，有兩個理由：

* 累積 stride 很大時（ResNet 的 `S = 32`），多加幾幀可能完全不改變深層的輸出長度，那些 node 會被誤判為沒有時間軸（練習 E2）。加倍一定會改變所有下游長度。
* 由 stride-`P` 的區塊加 skip connection 組成的模型（U-Net）只在 `L` 是 `P` 的倍數時能跑；若 `L` 本身能跑，`2L` 保留了整除性。

有些模型只接受 `L0 + k·P` 形式的長度（valid conv 加 skip，Demucs 的 `P = 256`，第 16 章），這種模型連 `2L` 也跑不動。`_propagate_all` 接著依序試 `L + d`，`d` 取自 *smooth numbers* `2^a 3^b 5^c`（`≤ 8192` 共 167 個，`axis.py:112-125`），直到有一個能跑，並警告你下次直接傳 `length_step=d`（§3.4）。

### 1.3 信任但要驗證：各 Kind 的長度檢查

找到時間軸之後，registry 的 handler（第 9 章）會從 module 或呼叫參數讀出 op 的參數（`k, s, pl, pr, …`），給出這個 node 的 `TemporalSpec`。三次 shape run 則是對同一個 op 的「獨立觀察」。`_check`（`axis.py:225-255`）把兩者比對：用 handler 給的 Kind 與參數，從參考輸入的長度 `L_in`「預測」輸出長度；若任一次 run 觀察到的 `L_out` 不同，就代表分類錯了，`AxisTrackingError` 會明說哪裡不符。讀錯的 `kernel_index`、綁錯的 functional 參數、或被誤分類為 `LAYOUT` 的 op（例如把時間軸合併掉的 flatten，第 7 章練習 E4）都會在這裡被抓到，不會默默產生錯的串流。

### 1.4 動態長度

在串流 graph 裡，`x.size(-1)` 或 `x.shape[-1]` 算出來的是「這次 chunk」的長度，不是整段序列的長度（第 2 章 §1.6）。所以代表時間長度的整數（標記為 `dyn_time`）只能流入「只是描述 shape」的 op（`view`、`reshape`、`expand`、`new_zeros` ……，builder 會把那一項換成實際長度，第 12 章 §1.5），或是本身也只產生整數的整數運算；`x * x.size(-1)` 或 `torch.arange(x.size(-1) + 1)` 用它當數值，串流時結果就不對了，所以會被拒絕。唯一能串流的數值用法是幀索引本身 — `torch.arange(T)` 與切到長度的表 `pe[:T]` — 它根本到不了這條規則：`streamization/positions.py` 已經先把它改寫成已送入幀數的累加（第 7 章 §2.1、第 18 章）。同理，RNN 的最終 hidden state（`y, h = gru(x)` 的 `h`）要到整段序列結束才是 offline 的值，串流中每次呼叫得到的只是中間值，所以只有 graph 的 `output`（或從 tuple 取值的 `getitem`）能使用它。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| 包裝過的 `ShapeProp` | `axis.py:27-55` `_Prop` | 點名失敗的 node（第 2 章練習 E4） |
| meta → shape / dtype 樹 | `axis.py:58-71` `_shape_tree`、`_dtype_tree` | tuple 輸出對應 tuple |
| 每個 node 的紀錄 | `axis.py:78-86` `ShapeRuns` | `base, longer, batch, dtype, time_dim, batch_dim, error` |
| 唯一變動維規則 | `axis.py:89-99` `_varying_dim` | 兩個 `AxisTrackingError` 丟出點（92、97） |
| tuple 輸出 | `axis.py:102-105` `_infer_tree` | 遞迴進入 `(y, h)` 的 shape |
| 加長輸入 | `axis.py:108-109` `_extend` | 把第 0 幀重複 `n` 次接在後面 |
| smooth numbers | `axis.py:112-125` `_candidate_steps` | `2^a 3^b 5^c ≤ 8192` |
| 三次 run | `axis.py:128-158` `_propagate_all` | `L`，再 `2L` 或搜尋，再 `B + 1` |
| 收集 run | `axis.py:161-203` `run_shape_props` | 推論 `time_dim` / `batch_dim`；延後錯誤 |
| 各 Kind 的長度規則 | `axis.py:211-223` `_expected_out_len` | |
| 一致性檢查 | `axis.py:225-255` `_check` | 三個丟出點（228、235、255） |
| 動態長度規則 | `axis.py:258-259, 275-284` | `_DYN_OK_METHODS`、`_DYN_OK_FUNCTIONS` |
| 最終 state 規則 | `axis.py:340-343` | |
| 主迴圈 | `axis.py:267-303` `classify_graph` | 先引數規則，再 handler，再延後錯誤，再 `_check` |

### 2.1 `_Prop`：會怪對 node 的 `ShapeProp`

```python
# streamization/axis.py:34-41
def run_node(self, n):
    try:
        result = fx.Interpreter.run_node(self, n)
    except (UnsupportedOpError, AxisTrackingError):
        raise
    except Exception as e:
        msg = str(e).split("\n")[0]
        raise AxisTrackingError(n.name, f"fails when the {self.what} ({type(e).__name__}: {msg})") from e
```

第 2 章練習 E4 說明過為什麼要自己寫 `run_node`：內建 `ShapeProp` 遇到例外會印出整段 traceback、再改丟 `RuntimeError`，`_Prop` 則把它轉成一行、指名 node 的 `AxisTrackingError`。`what` 是 `"example input is run"`、`"sequence length changes"`、`"batch size changes"` 之一，所以訊息會說「是哪一次 run」壞掉（§3.2）。接下來的第 41–53 行和內建版本一樣，用 `map_aggregate` 為每個 tensor 存 `TensorMetadata`（回傳 `(y, h)` 的 GRU 因此得到一個 tuple），另外多記一個 `meta["type"]`。`run_shape_props` 在 `registry/handlers/helpers.py:87-88` 用 `from None` 再丟一次錯誤，去掉 Interpreter 附加的「While executing …」雜訊。

### 2.2 規則本身

```python
# streamization/axis.py:89-99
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

`s0`、`s1` 是同一個 node 在兩次 run 的 shape；`diff` 是大小不同的那些維。三個分支就是 §1.1 的三種結果。當 node 的輸出是 tuple 時，`_infer_tree`（`:101-104`）對每個元素分別套用它，例如 GRU 得到 `(1, None)`。同一個函式也用來找 batch 軸（`what = "batch"`），但 batch 的失敗會被吞掉（`run_shape_props:195-200`）— batch 軸只是為了第 7 章的 `'B'` 符號，不是正確性的必要條件。

### 2.3 三次 run

```python
# streamization/axis.py:130-147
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

* `collect()` 把每個 node 的 `meta["tensor_meta"]` 轉成 shape 與 dtype 存下來。
* `_extend(x, t, d)` 沿時間軸 `t` 接上 `d` 份第 0 幀，所以第一個候選 `d = L` 正好就是 `2L`；之後才是 smooth numbers。若使用者傳了 `length_step`，就只試那一個。
* 全部候選都失敗（`for … else`）時，丟出第一次失敗的錯誤 — 那通常是最有意義的一個。

batch run（`registry/handlers/helpers.py:56-63`）是可選的：若失敗，警告會說「batch axis tracking disabled: node '…' …; pass batch_dim=None to silence」，所有 `batch_dim` 變成 `None`（§3.5）。第 156 行最後再用原本的輸入跑一次，讓 `node.meta` 停在 base shape 給後面的階段用。

### 2.4 一致性檢查

```python
# streamization/axis.py:211-223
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

這些就是第 3 章（conv）、第 5 章（transposed conv、upsample、crop）的 offline 輸出長度公式。`_check` 先處理幾種特例：輸出竟然隨長度改變的 `CONST`（`registry/handlers/window.py:28-29`，例如對動態長度做 `arange`）、時間軸變成 `None` 的非 `CONST`（`registry/handlers/window.py:35-36`，「time axis lost」），以及 placeholder、`output` node、tuple 輸出（直接略過）。然後找參考輸入（`registry/handlers/window.py:40-48`：第一個時間維等於 `spec.time_dim` 的輸入 node），對 base 與 longer 兩次 run 各比對一次：

```python
# streamization/axis.py:253-258
for run in ("base", "longer"):
    Lin = ctx.in_shape(ref, run)[spec.time_dim]
    Lout = getattr(ctx.runs, run)[spec.out_time_dim]
    exp = _expected_out_len(spec, Lin)
    if exp is not None and exp != Lout:
        raise AxisTrackingError(ctx.name, f"time length {Lin} -> {Lout} does not match the {spec.kind.value} rule (expected {exp})")
```

`ctx` 是 registry 給每個 node 的 `NodeCtx`（第 9 章）：`ctx.in_shape(ref, run)` 是某個輸入在某次 run 的 shape，`ctx.runs` 是這個 node 自己的 `ShapeRuns`。

### 2.5 主迴圈與延後錯誤

`classify_graph` 依拓撲順序處理每個 node。對每個 node 先檢查兩條引數規則（`registry/handlers/window.py:76-89`，§1.4）：標記 `dyn_time` 的輸入只能流入 `_DYN_OK_METHODS = {view, reshape, expand, new_zeros, new_ones, new_full, new_empty, size}`、`torch.reshape`、產生整數的算術、或 `output`；標記 `final_state` 的輸入只能流入 `output` 或 tuple 的 `getitem`。然後呼叫 handler：

```python
# streamization/axis.py:297-306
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

`registry.extract(ctx)` 找出這個 op 的 handler 並得到 `TemporalSpec`（第 9 章）。注意 `run_shape_props` 發現的多維糾纏錯誤是「存」在 `ShapeRuns.error` 裡，而不是立刻丟出：handler 先跑，因為它通常能給出更好懂的訊息。例如對 `nn.MultiheadAttention`，handler 直接丟出 `UnsupportedOpError("attention over the time axis is not streamable")`，原樣往上傳 — 比「more than one dim ([1, 2]) varies with the sequence length」好懂得多（§3.3）。只有 handler 成功（或它本身以 `AxisTrackingError` 失敗）時，才輪到延後的錯誤被丟出。最後 `_check` 做 §2.4 的一致性檢查。

## 3. 手算範例

以下片段依序在同一個 Python session 裡執行（從 repo 根目錄）。

### 3.1 CRNN 的 shape run

```python
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0, "examples")
import operator, torch, torch.nn as nn, torch.fx as fx
from streamization import AxisTrackingError, UnsupportedOpError
from streamization.axis import run_shape_props, classify_graph, _candidate_steps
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

看 `transpose`：`(1, 64, 8) → (1, 128, 8)`，第 1 維在變 — 時間軸從 2 移到 1，而沒有任何規則告訴我們 `transpose(1, 2)` 做了什麼。`gru` 回傳 tuple，所以它的 run 也是 tuple，`_infer_tree` 給出 `time_dim = (1, None)`：`y` 的時間在第 1 維，最終 state `h` 沒有時間軸，而它的 batch 是 `(1, B, 16)` 的第 1 維。`output` node 不做推論（`time_dim = None`）。最後一行是 167 個 smooth-number 候選的前 20 個。

### 3.2 來自 zoo 的兩個 `AxisTrackingError`

`model_zoo` 登記了許多模型，`by_name(名稱)` 取出其中一個：`.build()` 建立模型、`.example_input()` 產生範例輸入（第 15 章）。

```python
from model_zoo import by_name
for name in ("bad_flatten_time", "bad_linear_over_time"):
    e = by_name(name)
    try: classify_graph(fx.symbolic_trace(e.build()), e.example_input(), e.time_dim)
    except AxisTrackingError as ex: print(name, "| node =", ex.node, "| reason =", ex.reason)
```

```
bad_flatten_time | node = body_1 | reason = fails when the sequence length changes (RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x80 and 40x3))
bad_linear_over_time | node = body_0 | reason = fails when the sequence length changes (RuntimeError: mat1 and mat2 shapes cannot be multiplied (2x40 and 20x20))
```

兩者都來自 `_Prop.run_node`（`axis.py:41`），發生在第二次 run：`Flatten(1) → Linear(40, 3)` 與沿時間軸的 `Linear(20, 20)` 都把序列長度寫死在權重的 shape 裡，在 `2L` 根本跑不動。這種模型永遠過不了 shape run。（單獨一個 `x.flatten(1)` 在 `2L` 是「跑得動」的；它稍後才被 `_check` 抓到，見第 7 章練習 E4。）

### 3.3 延後錯誤：attention

```python
class Att(nn.Module):
    def __init__(self):
        super().__init__(); self.mha = nn.MultiheadAttention(4, 2, batch_first=True)
    def forward(self, x): return self.mha(x, x, x)[0]
gm = fx.symbolic_trace(Att())
r = run_shape_props(gm, torch.randn(1, 10, 4), time_dim=1)
print(r["mha"].error, "|", r["mha"].time_dim)
try: classify_graph(gm, torch.randn(1, 10, 4), time_dim=1)
except UnsupportedOpError as e: print(type(e).__name__, e)
```

```
node 'mha': more than one dim ([1, 2]) varies with the sequence length: time axis is entangled | None
UnsupportedOpError node 'mha': attention over the time axis is not streamable
```

`run_shape_props` 發現 `mha` 的結果（`(y, attention 權重)`，後者是 `(B, T, T)`）有兩維在變，並把這個錯誤「存起來」。但 `classify_graph` 先跑 handler（`_FORBIDDEN_MODULES`，`registry/handlers/names.py:82`），使用者看到的是它的 `UnsupportedOpError`。

### 3.4 `length_step` 搜尋與它的警告

一個只在 `L` 為 **奇數** 時能跑的模型：`Conv1d(k=3, stride=2)` 給 `(L − 3)//2 + 1` 幀，`Upsample(2)` 加倍，結果再加上 `x[..., 1:]`（長度 `L − 1`）。`L = 21`：`10 → 20 = 21 − 1` ✓；`2L = 42`：`20 → 40 ≠ 41` ✗。

```python
class OddOnly(nn.Module):
    def __init__(self):
        super().__init__(); self.c = nn.Conv1d(2, 2, 3, stride=2); self.u = nn.Upsample(scale_factor=2)
    def forward(self, x): return self.u(self.c(x)) + x[..., 1:]
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    infos = classify_graph(fx.symbolic_trace(OddOnly().eval()), torch.randn(1, 2, 21))
print([str(m.message) for m in w])
print({n: (i.spec.kind.value, i.spec.extra["runs"].base, i.spec.extra["runs"].longer) for n, i in infos.items()})
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    infos2 = classify_graph(fx.symbolic_trace(OddOnly().eval()), torch.randn(1, 2, 21), length_step=2)
print("with length_step=2:", [str(m.message) for m in w], infos2["x"].spec.extra["runs"].longer)
```

```
['the model only runs for some sequence lengths; used L+2 for the time-axis analysis (pass length_step=2 to streamize() to skip the search)']
{'x': ('pointwise', (1, 2, 21), (1, 2, 23)), 'c': ('window', (1, 2, 10), (1, 2, 11)), 'u': ('upsample', (1, 2, 20), (1, 2, 22)), 'getitem': ('crop_head', (1, 2, 20), (1, 2, 22)), 'add': ('sync', (1, 2, 20), (1, 2, 22)), 'output': ('layout', (1, 2, 20), (1, 2, 22))}
with length_step=2: [] (1, 2, 23)
```

試過的步長依序是 `L = 21`（→ 42，偶數，失敗）、`1`（→ 22，失敗）、`2`（→ 23，奇數，成功），所以 `longer` 是 `L + 2 = 23`，警告也指名 `length_step=2`。直接傳 `length_step=2` 就不用搜尋，也沒有警告。

### 3.5 batch 警告、`_check` 失敗、動態長度規則

把 batch 大小寫死的模型，batch 追蹤會被關掉，但分析照樣進行：

```python
class HardB(nn.Module):
    def forward(self, x): return x.reshape(1, 2, x.size(-1))      # 把 B = 1 寫死
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    infos = classify_graph(fx.symbolic_trace(HardB()), torch.randn(1, 2, 20))
print([str(m.message) for m in w])
print(infos["reshape"].batch_dim, infos["x"].batch_dim)
```

```
["batch axis tracking disabled: node 'reshape' fails when the batch size changes (RuntimeError: shape '[1, 2, 20]' is invalid for input of size 80); pass batch_dim=None to silence"]
None None
```

要看 `_check` 對「錯的 handler」發作，註冊一個故意說錯的 `getitem` handler：對 `x[..., 1:]` 回報 `crop = 2`（registry 依函式物件找 handler，第 9 章；`scoped` 離開時會把原本的放回去）：

```python
from streamization.registry import REGISTRY, register_handler, scoped
class Twice(nn.Module):
    def forward(self, x): return x[..., 1:]
orig = REGISTRY.lookup_function(operator.getitem)
def bad(ctx):
    s = orig(ctx); s.crop = 2; return s
with scoped():
    register_handler(operator.getitem, bad)
    try: classify_graph(fx.symbolic_trace(Twice()), torch.randn(1, 2, 20))
    except AxisTrackingError as e: print(type(e).__name__, e)
```

```
AxisTrackingError node 'getitem': time length 20 -> 19 does not match the crop_head rule (expected 18)
```

handler 說 crop 2 幀，所以預測 `20 → 18`；實際 run 觀察到 `20 → 19`，一致性檢查就抓到了。

最後是動態長度規則（`tests/test_axis.py:89-101`）：

```python
class Bad(nn.Module):
    def forward(self, x): return x * x.size(-1)
class Ok(nn.Module):
    def forward(self, x): return x.view(x.size(0), -1, x.size(-1))
try: classify_graph(fx.symbolic_trace(Bad()), torch.randn(1, 2, 20))
except UnsupportedOpError as e: print(type(e).__name__, e)
infos = classify_graph(fx.symbolic_trace(Ok()), torch.randn(1, 2, 20))
print({n: (i.spec.kind.value, {k: v for k, v in i.spec.extra.items() if k != "runs"}) for n, i in infos.items()})
```

```
UnsupportedOpError node 'mul': uses the dynamic time length from 'size' (only view/reshape/expand may)
{'x': ('pointwise', {'placeholder': True}), 'size': ('const', {'dyn_time': False}), 'size_1': ('const', {'dyn_time': True}), 'view': ('layout', {'rewrite_time_size': True}), 'output': ('layout', {'output': True})}
```

`x.size(0)` 是無害的整數（`dyn_time = False`），`x.size(-1)` 才是動態的；`view` 被允許使用它 — builder 稍後會把那一項換成 chunk 的實際大小（`rewrite_time_size`，第 12 章 §1.5）。

測試檔 `tests/test_axis.py` 涵蓋本章每一條規則：layout 鏈（`:10-27`）、被合併的軸（`registry/handlers/context.py:17-23`）、crop（`registry/handlers/context.py:26-50`）、沿時間變化的常數（`registry/handlers/context.py:63-72`）、動態長度（`registry/handlers/context.py:76-88`）、RNN tuple 輸出與最終 state 規則（`:104-123`）、batch 追蹤（`registry/handlers/helpers.py:34-40`）、失敗 node 的名字（`registry/handlers/helpers.py:44-54`）。

## 4. 練習

**E1.** 輸入 `(2, 3, 20)`，`forward = x.transpose(0, 2)`。預測 `infos["transpose"].out_time_dim` 與 `.batch_dim`，再驗證（`tests/test_axis.py:124-130`）。

<details><summary>參考解答</summary>

Base `(2, 3, 20)` → `(20, 3, 2)`；`2L` 時是 `(40, 3, 2)`，第 0 維變 → `out_time_dim = 0`；`B + 1` 時是 `(20, 3, 3)`，第 2 維變 → `batch_dim = 2`。不需要任何規則知道 `transpose(0, 2)` 做了什麼。驗證：

```python
class T02(nn.Module):
    def forward(self, x): return x.transpose(0, 2)
inf = classify_graph(fx.symbolic_trace(T02()), torch.randn(2, 3, 20))
print(inf["transpose"].out_time_dim, inf["transpose"].batch_dim)      # 0 2
```
</details>

**E2.** 對 `time_dim=2` 的 `resnet_v1_50`（累積 stride 32），為什麼第二次 run 如果只多加幾幀（例如 `L + 7`）會比 `2L` 差？

<details><summary>參考解答</summary>

深層的輸出長度大約是 `L/32`；多加 7 個輸入幀很可能讓它完全不變，`_varying_dim` 就找不到任何變動的維，把那些 node 當成沒有時間軸（或讓 `_check` 抱怨）。把 `L` 加倍必定改變所有下游長度，而且對需要 `L ≡ 0 (mod P)` 的 U-Net 類模型保留了整除性。
</details>

**E3.** `streamize(m, torch.randn(20), time_dim=-1)` — 1-D、沒有 batch 的輸入。`run_shape_props` 怎麼處理 batch 軸（`axis.py:167-170`）？

<details><summary>參考解答</summary>

`t = 0` 與 `b = 0`（預設 `batch_dim = 0`）重合，所以第 169-170 行把 `b` 設成 `None`：batch run 靜靜地跳過，每個 node 的 `batch` 與 `batch_dim` 都是 `None`，所有 state shape 用具體大小而不是 `'B'`。明確傳 `batch_dim=None` 可以直接表達這個意圖。
</details>

**E4.** `x + torch.arange(1, x.size(-1) + 1)` — 哪條規則先拒絕它？訊息是什麼？另外，為什麼 `x + torch.arange(x.size(-1))` 可以串流？兩個都試試（`model_zoo/positions.py:169-175`）。

<details><summary>參考解答</summary>

`arange` 在 registry 的禁止清單 `_FORBIDDEN_FNS` 裡（`registry/handlers/names.py:66`，「arange over a dynamic length」），但那個 handler 只在 node 有帶時間軸的 *tensor* 輸入時才丟錯（`registry/handlers/helpers.py:93-95`），而 `arange` 的引數是整數。更早一步，`axis.py:275-284` 的動態長度規則就看到 `arange` 使用了帶 `dyn_time` 的整數、又不在允許清單裡：`size` 的長度經過了 `+ 1`，而整數運算會保留這個標記（`_int_arith`）。所以訊息是 `node 'arange': uses the dynamic time length from 'add' (only view/reshape/expand may)`。

`arange(x.size(-1))` 則根本走不到這裡：在分析之前，`streamization/positions.py` 會把 `T` 是時間長度的 `arange(0, T, 1)` 改寫成 `cumsum(ones) - 1`，也就是已送入幀數的累加（一個 int64 accumulator 的 SCAN）。`arange(1, T + 1)` 的值只是多加了 1，但這個改寫只認精確的形式，其他的都交給本章的規則處理。
</details>

## 下一章

[第 9 章 — Op registry](ch09_registry_op_handlers_zh.md)：`classify_graph` 透過 `registry.extract` 呼叫的 handler，每個 op 家族一個，以及它們如何填出一個 `TemporalSpec`。
