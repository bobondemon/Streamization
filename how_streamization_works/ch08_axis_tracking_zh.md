# 第 8 章 — 時間軸追蹤

[← 回大綱](table_of_content_zh.md) · English: [ch08_axis_tracking.md](ch08_axis_tracking.md) · 下一章：[第 9 章 — Op registry](ch09_registry_op_handlers_zh.md)

## 目標

* 了解 `axis.py` 如何在完全不需要 per-op 知識的情況下找出「每個」node 的時間軸（與 batch 軸）：把模型跑三次，
  看哪一維在變。
* 從頭到尾跟一遍 `classify_graph`：三次 `ShapeProp`、「唯一隨 L 變的維度」規則、`length_step` 搜尋、延後報錯
  （deferred error）、各 Kind 的長度檢查、動態長度規則。
* 能讀懂一個 `AxisTrackingError`，並知道它來自七個丟出點中的哪一個。

先備知識：[第 2 章](ch02_torch_fx_primer_zh.md)（`ShapeProp`、`Interpreter`、`node.meta`）、
[第 7 章](ch07_pipeline_and_data_structures_zh.md)（`NodeInfo`、`TemporalSpec.extra`）。

## 1. 觀念

### 1.1 用「擾動」找時間軸

`Conv1d` 的 handler 可以從 module 參數算出輸出 shape，但 `transpose`、`view(B, -1, T)`、`x[:, 0]` 或使用者自訂的
module 各自都需要自己的 shape 邏輯——而且只要錯一個，整條串流就錯了。`axis.py` 用一個實驗避開這一切（`axis.py:3-6`）：

> 跑三次 ShapeProp——序列長度 L、2L、以及 batch B+1——對每個 node，取「唯一隨 L 改變大小的那一維」當它的時間軸
> （隨 B 改變的那一維當 batch 軸）。

每個 node 因此得到一筆 `ShapeRuns` 紀錄：長度 `L` 時的 shape（`base`）、較長長度時的（`longer`）、`B+1` 時的
（`batch`），以及推論出的 `time_dim` / `batch_dim`。三種情況：

* 沒有任何維隨 `L` 變 → 這個 node 沒有時間軸（`time_dim=None`：權重、`x.size(0)`、RNN 的 final state）；
* 恰好一維變 → 那就是時間軸；
* rank 改變，或超過一維在變 → 時間軸「糾纏」了（entangled；對 `(C, T)` 做 `flatten(1)`、`T×T` 的 attention 矩陣）
  → `AxisTrackingError`。

### 1.2 為什麼是 2L，以及 `length_step` 搜尋

第二次跑把長度加倍而不是多加幾幀，有兩個理由（PLAN「時間軸追蹤」）：累積 stride 很大時（ResNet 的 `S = 32`）多加
7 幀可能完全不改變輸出長度，輸出會被誤判為常數；而由 stride-`P` 區塊加 skip connection 組成的模型（U-Net）只在 `L`
是 `P` 的倍數時能跑——加倍保留了整除性。

有些模型只接受 `L0 + k·P` 形式的長度（valid conv 加 skip，Demucs 的 `P = 256`），這種模型 `2L` 也跑不動。
`_propagate_all` 接著依序試 `L + d`，`d` 取自 *smooth numbers* `2^a 3^b 5^c`（≤ 8192 共 167 個，`axis.py:113-126`），
直到有一個能跑，並警告你下次應該傳 `length_step=d`。

### 1.3 信任但要驗證：各 Kind 的長度檢查

registry handler（第 9 章）從 module 或呼叫參數讀出 op 的參數（`k, s, pl, pr, …`）。shape run 則是對同一個 op 的
「獨立觀察」。`_check`（`axis.py:227-257`）把兩者比對：對長度 `L_in` 的參考時間輸入，handler 的 Kind 與參數
「預測」一個輸出長度；若任一次 run 觀察到的 `L_out` 不同，分類就是錯的，`AxisTrackingError` 會明說。讀錯的
`kernel_index`、綁錯的 functional 參數、或被誤分類為 `LAYOUT` 的 op（把時間合併掉的 flatten）都會在這裡被抓到，
不會默默產生錯的串流。

### 1.4 動態長度

在串流 graph 裡 `x.size(-1)` 或 `x.shape[-1]` 算出來的是「chunk」長度，不是序列長度。所以被標記 `dyn_time` 的整數
只能流入保 shape 的 op（`view`、`reshape`、`expand`、`new_zeros`……）或本身也產生整數的整數運算；`x * x.size(-1)` 或
`torch.arange(x.size(-1))` 會被拒絕。同理，RNN 的 final hidden state（`y, h = gru(x)` 的 `h`）只在串流最末才正確，
所以只有 graph 的 `output`（或 tuple 的 `getitem`）能消費它。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| 包裝過的 `ShapeProp` | `axis.py:28-56` `_Prop` | 點名失敗的 node；為 tuple 結果記錄 `tensor_meta` |
| meta → shape/dtype 樹 | `axis.py:59-72` `_shape_tree`、`_dtype_tree` | tuple 輸出對應 tuple |
| 每個 node 的紀錄 | `axis.py:79-87` `ShapeRuns` | `base, longer, batch, dtype, time_dim, batch_dim, error` |
| 唯一變動維規則 | `axis.py:90-100` `_varying_dim` | 兩個 `AxisTrackingError` 丟出點（94、99） |
| tuple 輸出 | `axis.py:103-106` `_infer_tree` | 遞迴進入 `(y, h)` 的 shape |
| 加長輸入 | `axis.py:109-110` `_extend` | 把第 0 幀重複 `n` 次 |
| smooth numbers | `axis.py:113-126` `_candidate_steps` | `2^a 3^b 5^c ≤ 8192` |
| 三次 run | `axis.py:129-159` `_propagate_all` | `L`，再 `2L` 或搜尋，再 `B+1` |
| 收集 run | `axis.py:162-204` `run_shape_props` | 推論 `time_dim` / `batch_dim`；延後錯誤 |
| 各 Kind 的長度規則 | `axis.py:212-224` `_expected_out_len` | |
| 一致性檢查 | `axis.py:227-257` `_check` | 三個丟出點（230、237、257） |
| 動態長度規則 | `axis.py:260-261, 276-286` | `_DYN_OK_METHODS`、`_DYN_OK_FUNCTIONS` |
| final-state 規則 | `axis.py:287-290` | |
| 主迴圈 | `axis.py:269-305` `classify_graph` | 先 handler，再延後錯誤，再 `_check` |

### 2.1 `_Prop`：會怪對 node 的 `ShapeProp`

```python
# streamization/axis.py:35-42
def run_node(self, n):
    try:
        result = fx.Interpreter.run_node(self, n)
    except (UnsupportedOpError, AxisTrackingError):
        raise
    except Exception as e:
        msg = str(e).split("\n")[0]
        raise AxisTrackingError(n.name, f"fails when the {self.what} ({type(e).__name__}: {msg})") from e
```

`what` 是 `"example input is run"`、`"sequence length changes"`、`"batch size changes"` 之一，所以訊息會說
「哪一次 run」壞掉。第 43–55 行接著用 `map_aggregate` 儲存 `tensor_meta`，所以回傳 `(y, h)` 的 node 得到的是
`TensorMetadata` 的 tuple，而不是原版 `ShapeProp` 只會存的單一個——這就是 RNN node 能被追蹤的原因。
`run_shape_props:181-182` 用 `from None` 再丟一次錯誤，去掉 Interpreter 的「While executing …」traceback 雜訊。

### 2.2 規則本身

```python
# streamization/axis.py:90-100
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

當 `s0` 是 shape 的 tuple 時，`_infer_tree`（`:103-106`）逐葉套用它，例如 GRU 得到 `(1, None)`。同一個函式也用來
推 batch 軸（`what="batch"`），但 batch 的失敗會被吞掉（`run_shape_props:198-202`）——batch 軸只是為了 `'B'` 符號
的便利，不是正確性的必要條件。

### 2.3 三次 run

```python
# streamization/axis.py:131-148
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

`_extend(x, t, d)` 沿 `t` 接上 `d` 份第 0 幀，所以第一個步長 `d = L` 正好就是 `2L`。若使用者傳了 `length_step`，
就只試那一個步長。batch run（`:150-157`）是可選的：若失敗，警告會說「batch axis tracking disabled: node '…' …;
pass batch_dim=None to silence」，所有 `batch_dim` 變成 `None`。第 158 行再跑一次 base 輸入，讓 `node.meta` 留在
base shape 給 builder 用。

### 2.4 一致性檢查

```python
# streamization/axis.py:212-224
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

這些就是第 3 章（conv）、第 5 章（transposed conv、upsample、crop）的教科書輸出長度公式。`_check` 先處理特例——
輸出竟然隨 `L` 變的 `CONST`（`:229-230`，例如對動態長度做 `arange`）、時間軸為 `None` 的非 `CONST`（`:236-237`，
「time axis lost」）、placeholder、output node、tuple 輸出——然後找參考輸入（`:241-249`：第一個時間維等於
`spec.time_dim` 的引數 node），對兩次 run 各比對一次：

```python
# streamization/axis.py:252-257
for run in ("base", "longer"):
    Lin = ctx.in_shape(ref, run)[spec.time_dim]
    Lout = getattr(ctx.runs, run)[spec.out_time_dim]
    exp = _expected_out_len(spec, Lin)
    if exp is not None and exp != Lout:
        raise AxisTrackingError(ctx.name, f"time length {Lin} -> {Lout} does not match the {spec.kind.value} rule (expected {exp})")
```

### 2.5 主迴圈與延後錯誤

```python
# streamization/axis.py:291-300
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

`run_shape_props` 發現的多維糾纏錯誤是「存」在 `ShapeRuns.error` 裡，不是直接丟出。registry handler 先跑：對
`nn.MultiheadAttention` 它丟出 `UnsupportedOpError("attention over the time axis is not streamable")`，原樣往上傳——
比「more than one dim ([1, 2]) varies with the sequence length」好懂得多。只有 handler 成功（或它本身以
`AxisTrackingError` 失敗）時，延後的錯誤才會被丟出。

在 handler 之前，兩條引數規則先跑（`:277-290`）：標記 `dyn_time` 的輸入只能流入
`_DYN_OK_METHODS = {view, reshape, expand, new_zeros, new_ones, new_full, new_empty, size}`、`torch.reshape`、
產生整數的算術、或 `output`；標記 `final_state` 的輸入只能流入 `output` 或 tuple 的 `getitem`。

## 3. 手算範例

### 3.1 CRNN 的 shape run

```python
import sys, warnings; warnings.simplefilter("ignore")
sys.path.insert(0, "examples")
import torch, torch.fx as fx
from streamization.axis import run_shape_props, _candidate_steps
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

看 `transpose`：`(1, 64, 8) → (1, 128, 8)`，第 1 維在變——時間軸從 2 移到 1，沒有任何人告訴我們 `transpose(1, 2)`
做了什麼。`gru` 回傳 tuple，所以它的 run 也是 tuple，`_infer_tree` 給出 `time_dim=(1, None)`：`y` 的時間在第 1 維，
final state `h` 沒有時間軸，而其 batch 是 `(1, B, 16)` 的第 1 維。最後一行顯示 167 個 smooth-number 候選的前 20 個。

### 3.2 來自 zoo 的兩個 `AxisTrackingError`

```python
from model_zoo import by_name
from streamization.axis import classify_graph
for name in ("bad_flatten_time", "bad_linear_over_time"):
    e = by_name(name)
    try: classify_graph(fx.symbolic_trace(e.build()), e.example_input(), e.time_dim)
    except AxisTrackingError as ex: print(name, "->", "| node =", ex.node, "| reason =", ex.reason)
```

```
bad_flatten_time -> | node = body_1 | reason = fails when the sequence length changes (RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x80 and 40x3))
bad_linear_over_time -> | node = body_0 | reason = fails when the sequence length changes (RuntimeError: mat1 and mat2 shapes cannot be multiplied (2x40 and 20x20))
```

兩者都來自 `_Prop.run_node`（`axis.py:42`）、發生在「第二次」run：`Flatten(1) → Linear(40, 3)` 與 `Linear(20, 20)`
在 `2L` 根本跑不動。把序列長度寫死的模型永遠過不了 shape run。（單獨一個 `x.flatten(1)` 在 `2L` 是「跑得動」的；
它稍後才被 `_check` 抓到，見第 7 章 E4。）

### 3.3 延後錯誤：attention

```python
class Att(nn.Module):
    def __init__(self):
        super().__init__(); self.mha = nn.MultiheadAttention(4, 2, batch_first=True)
    def forward(self, x): return self.mha(x, x, x)[0]
gm = fx.symbolic_trace(Att())
r = run_shape_props(gm, torch.randn(1, 10, 4), time_dim=1)
print(r["mha"].error, "|", r["mha"].time_dim)
classify_graph(gm, torch.randn(1, 10, 4), time_dim=1)
```

```
node 'mha': more than one dim ([1, 2]) varies with the sequence length: time axis is entangled | None
UnsupportedOpError node 'mha': attention over the time axis is not streamable
```

`run_shape_props` 發現 attention 權重 `(B, T, T)` 有兩維在變，並把這個錯誤「存起來」。但 `classify_graph` 先跑
handler（`_FORBIDDEN_MODULES`，`registry.py:823`），使用者看到的是它的 `UnsupportedOpError`。

### 3.4 `length_step` 搜尋與它的警告

一個只在 `L` 為**奇數**時能跑的模型：`Conv1d(k=3, stride=2)` 給 `(L−3)//2 + 1` 幀，`Upsample(2)` 加倍，結果再加上
`x[..., 1:]`（長度 `L−1`）。`L = 21`：`10 → 20 = 21 − 1` ✓；`2L = 42`：`20 → 40 ≠ 41` ✗。

```python
warnings.simplefilter("default")
class OddOnly(nn.Module):
    def __init__(self):
        super().__init__(); self.c = nn.Conv1d(2, 2, 3, stride=2); self.u = nn.Upsample(scale_factor=2)
    def forward(self, x): return self.u(self.c(x)) + x[..., 1:]
mo = OddOnly().eval()
infos = classify_graph(fx.symbolic_trace(mo), torch.randn(1, 2, 21))
print({n: (i.spec.kind.value, i.spec.extra["runs"].base, i.spec.extra["runs"].longer) for n, i in infos.items()})
```

```
UserWarning: the model only runs for some sequence lengths; used L+2 for the time-axis analysis (pass length_step=2 to streamize() to skip the search)
{'x': ('pointwise', (1, 2, 21), (1, 2, 23)), 'c': ('window', (1, 2, 10), (1, 2, 11)), 'u': ('upsample', (1, 2, 20), (1, 2, 22)), 'getitem': ('crop_head', (1, 2, 20), (1, 2, 22)), 'add': ('sync', (1, 2, 20), (1, 2, 22)), 'output': ('layout', (1, 2, 20), (1, 2, 22))}
```

試過的步長依序是 `L = 21`（→ 42，失敗）、`1`（→ 22，偶數，失敗）、`2`（→ 23，奇數，成功），所以 `longer` 是
`L + 2 = 23`，警告也指名 `length_step=2`。改傳 `length_step=2` 得到相同的 `infos` 且沒有警告。

### 3.5 batch 警告、`_check` 失敗、動態長度規則

```python
class HardB(nn.Module):
    def forward(self, x): return x.reshape(1, 2, x.size(-1))      # 把 B = 1 寫死
infos = classify_graph(fx.symbolic_trace(HardB()), torch.randn(1, 2, 20))
print(infos["reshape"].batch_dim, infos["x"].batch_dim)
```

```
UserWarning: batch axis tracking disabled: node 'reshape' fails when the batch size changes (RuntimeError: shape '[1, 2, 20]' is invalid for input of size 80); pass batch_dim=None to silence
None None
```

要看 `_check` 對「錯的 handler」發作，把 `getitem` handler 包一層，讓它對 `x[..., 1:]` 回報 `crop=2`：

```python
from streamization import registry
orig = registry.FUNCTION_TABLE[operator.getitem]
def bad(ctx):
    s = orig(ctx); s.crop = 2; return s
registry.FUNCTION_TABLE[operator.getitem] = bad
classify_graph(fx.symbolic_trace(Twice()), torch.randn(1, 2, 20))     # Twice: return x[..., 1:]
```

```
AxisTrackingError node 'getitem': time length 20 -> 19 does not match the crop_head rule (expected 18)
```

以及動態長度規則（`tests/test_axis.py:89-101`）：

```python
class Bad(nn.Module):
    def forward(self, x): return x * x.size(-1)
class Ok(nn.Module):
    def forward(self, x): return x.view(x.size(0), -1, x.size(-1))
```

```
UnsupportedOpError node 'mul': uses the dynamic time length from 'size' (only view/reshape/expand may)
{'x': ('pointwise', {'placeholder': True}), 'size': ('const', {'dyn_time': False}), 'size_1': ('const', {'dyn_time': True}), 'view': ('layout', {'rewrite_time_size': True}), 'output': ('layout', {'output': True})}
```

`x.size(0)` 是無害的整數（`dyn_time=False`），`x.size(-1)` 才是動態的，而 `view` 被允許消費它——builder 稍後會把
那一項換成 chunk 的實際大小（`rewrite_time_size`）。

測試檔 `tests/test_axis.py` 涵蓋本章每一條規則：layout 鏈（`:10-27`）、被合併的軸（`:30-36`）、crop（`:39-63`）、
沿時間變化的常數（`:76-86`）、動態長度（`:89-101`）、RNN tuple 輸出與 final-state 規則（`:104-123`）、batch 追蹤
（`:126-132`）、失敗 node 的名字（`:135-146`）。

## 4. 練習

**E1.** 輸入 `(2, 3, 20)`，`forward = x.transpose(0, 2)`。預測 `infos["transpose"].out_time_dim` 與 `.batch_dim`，
再驗證（`tests/test_axis.py:126-132`）。

<details><summary>參考解答</summary>

Base `(2, 3, 20)` → `(20, 3, 2)`；`2L` 時：`(40, 3, 2)`，第 0 維變 → `out_time_dim = 0`；`B+1` 時：`(20, 3, 3)`，
第 2 維變 → `batch_dim = 2`。不需要任何 handler 知道 `transpose(0, 2)` 做了什麼。
</details>

**E2.** 對 `time_dim=2` 的 `resnet_v1_50`（累積 stride 32），為什麼第二次 run 用 `L + 7`（`axis.py:25` 的
`_EXTRA = 7` 與 `:82` 過時的註解仍看得到這個值）會比 `2L` 差？

<details><summary>參考解答</summary>

輸出長度大約是 `L/32`；多加 7 個輸入幀可能讓它完全不變，`_varying_dim` 就找不到任何變動的維，把網路輸出分類成
`CONST`（或者 `_check` 會抱怨）。把 `L` 加倍必定改變所有下游長度，而且對需要 `L ≡ 0 (mod P)` 的 U-Net 類模型
保留了整除性。
</details>

**E3.** `streamize(m, torch.randn(20), time_dim=-1)`——1-D、沒有 batch 的輸入。`run_shape_props` 怎麼處理 batch 軸
（`axis.py:168-171`）？

<details><summary>參考解答</summary>

`t = 0` 與 `b = 0`（預設 `batch_dim=0`）重合，所以第 171 行把 `b = None`：batch run 靜靜地跳過，每個 node 的
`batch` 都是 `None`，所有 state shape 用具體大小而不是 `'B'`。明確傳 `batch_dim=None` 可以表達這個意圖。
</details>

**E4.** `x + torch.arange(x.size(-1))`——哪條規則先拒絕它？訊息是什麼？動手試試（`model_zoo/unsupported.py:77-79`）。

<details><summary>參考解答</summary>

`arange` 在 `_FORBIDDEN_FNS` 裡（`registry.py:805`，「arange over a dynamic length」），但 `_forbidden` 只在 node 有
帶時間軸的「tensor」輸入時才丟錯（`registry.py:185-187`），而 `arange` 的引數是整數。在 handler 跑之前，
`axis.py:277-286` 的動態長度規則就看到 `arange` 消費了 `size` 的 `dyn_time` 整數、又不在 `_DYN_OK_FUNCTIONS` 裡，
所以訊息是 `node 'arange': uses the dynamic time length from 'size' (only view/reshape/expand may)`。
</details>

## 下一章

[第 9 章 — Op registry](ch09_registry_op_handlers_zh.md)：`classify_graph` 透過 `registry.extract` 呼叫的 handler，
每個 op 家族一個，以及它們如何填出一個 `TemporalSpec`。
