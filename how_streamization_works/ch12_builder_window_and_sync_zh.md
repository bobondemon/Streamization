# 第 12 章 — Builder I：基礎機制、window 與 sync

[← 回大綱](table_of_content_zh.md) · English: [ch12_builder_window_and_sync.md](ch12_builder_window_and_sync.md) · 下一章：[第 13 章 — Builder II：RNN、transposed conv、upsample、crop](ch13_builder_rnn_convt_upsample_crop_zh.md)

## 目標

* 了解 `_Builder` 如何把分析完的 graph 變成**兩張** `fx.Graph` — `forward` 與 `flush` — 而且共用同一組 module 與參數。
* 讀懂小型 emitter（`size / sub / add / … / pad_time / new_module`）以及讓長度算術保持為 Python int 的 constant-folding（常數摺疊）技巧。
* 讀懂 `emit_copy`、`emit_window`（forward 與 flush 的差別）、`emit_window_compute` 與它的 wrapper module，以及 `emit_sync`。
* 把 CRNN 產生的 forward 程式碼（`examples/output/crnn/report.txt:33-99`）每一行對應回發出它的 builder 方法。

先備知識：[第 2 章](ch02_torch_fx_primer_zh.md)（`Graph`、`Node`、`node_copy`、`meta`）、[第 6 章](ch06_exact_fifo_semantics_zh.md)、
[第 11 章](ch11_analysis_counts_and_states_zh.md)（state spec）。

## 1. 觀念

### 1.1 兩張 graph、一個 root

`build_graphs`（`builder.py:596-607`）建立一個空的 `root` dict，先用 `_Builder(..., final=False, root)` 建 forward graph、再用
`_Builder(..., final=True, root)` 建 flush graph，兩者都 lint 之後包成 `GraphModule(root, graph)`。**沒有 deepcopy**：像 `_StreamConv`
這種 wrapper module 直接持有原始 module（`self.m = m`），所以參數在 offline 模型、`forward_gm`、`flush_gm` 之間共用。Module 名稱由
`new_module` 產生並確保唯一（forward 是 `c1__stream`、flush 是 `c1__stream_1`）；pointwise module 則以原本的 target 登記
（`root[n.target] = m`），所以 `gru` 與 `fc` 只出現一次、兩張 graph 共用。

### 1.2 `_Builder` 帶著什麼

`_Builder.__init__`（`builder.py:139-150`）持有來源 `GraphModule`、`Analysis`、`final` 旗標與三個 dict：

* `env`：原始 `Node` → 新 `Node`（RNN 輸出則是新 node 的 *tuple*，第 13 章）；
* `state_in`：state 名稱 → 它在新 graph 中的 placeholder；
* `state_out`：state 名稱 → 持有它新值的 node。

`build()`（`builder.py:226-247`）先發出原始 placeholder，再依 `state_specs` 順序每個 `StateSpec` 一個 placeholder，然後依原始順序
用 `_emit` 走訪其他 node。發出原始 node `n` 期間建立的每個新 node 都標上 `meta["orig"] = n.name` — report 用它把 working-buffer
峰值歸屬到原始 node（第 14 章）。`output` node 變成 `(原始輸出, *new_states)`，順序同 `state_specs`（`emit_output`，`:323-326`）—
這就是 runner 依賴的 `forward(x, *states) -> (y, *new_states)` 約定。

`_emit`（`builder.py:249-279`）依 `spec.kind` 分派：CONST / POINTWISE / LAYOUT 與 `needs_sync == False` 的 sync node 走 `emit_copy`；
SYNC、WINDOW、RNN、CONVT、UPSAMPLE、CROP_HEAD、CROP_TAIL 各有自己的 emitter。前面還有兩個特例：`get_attr` node 直接複製並把 target 存進
`root`；對 `env` 中 tuple 值做的 `getitem` 在建圖時就解掉（`:259-261`，RNN 會用到）。

### 1.3 長度算術用 Python int

Warm-up 期間 chunk 長度會變，所以每個長度都在執行期從 `x.size(t)` 算出。小型 emitter（`builder.py:153-214`）讓這件事又便宜又好讀：
`sub / add / mul / floordiv / max_ / min_ / gt0` 在兩個運算元都是 int 時回傳 **Python int**（建圖時就摺疊掉），否則發出對
`operator.sub`、`max`、… 的 `call_function` node；`add(a, 0)`、`mul(a, 1)`、`floordiv(a, 1)` 直接回傳 `a`。`cat` 只有一個輸入時回傳它本身；
`pad_time` 遇到 `(0, 0)` 回傳輸入。因此產生的程式碼在分析已知的地方是常數、只有動態大小才是 node：`sub = size - 5`、`floordiv = sub // 2`，
但 stride 1 的 `c2` 完全沒有 `floordiv` 與 `mul`。

### 1.4 `emit_copy`

`emit_copy`（`builder.py:300-321`）就是用 `lookup`（`:281-285`，拒絕 tuple 值）做 `node_copy`，外加三個修正。`_register_module_node`
（`:291-297`）把 `call_module` 的 target 複製進 `root`，遇到 in-place module（`nn.ReLU(inplace=True)`）就淺拷貝並設 `inplace = False`。
In-place *method*（`x.relu_()`）改名成非 in-place 版本 — 輸入可能是某個 state 的 view，不能被改動。`view / reshape` node
（`rewrite_time_size`，由 `registry.py:618` 設定）的時間項換成 `size()` node，讓 view 對任何 chunk 長度都成立。

### 1.5 `emit_window`：forward 與 flush

`emit_window`（`builder.py:355-375`）就是第 6 章的 FIFO 寫成 graph：

```
buf   = cat(state, x)                                  # FIFO ++ 新的幀
buf   = pad(buf, right = pr, value)      只在 final    # flush 注入該層的 right padding
L     = size(buf, t)
k_cnt = k_eff if final else k_fwd
n_out = max(0, (L − k_cnt) // s + 1)                   # 已完全確定的輸出幀（第 11 章的規則）
pb    = pad(buf, right = max(0, k_eff − L), value)     # kernel 拒絕比 k_eff 短的輸入
y     = narrow(compute(pb), 0, n_out)
consumed = n_out · s ;  if final: consumed = min(consumed, L)
state' = narrow(buf, consumed, L − consumed)
```

flush graph 有三處不同：right padding 補一次；計數改用 `k_eff`（補完 padding 的 buffer 所能確定的每一幀都吐出，包含 `k < s` 的層
本來會等的那些）；消耗量夾到 `L` 以內，因為 `k_eff < s` 時 `n_out · s` 可能超出 buffer。

### 1.6 `emit_window_compute` 與 wrapper module

計算步驟（`builder.py:377-423`）看 `spec.compute["type"]`：

* `conv_module` → `_StreamConv(m, nd, ki)`（`:42-67`）：用原始 weight / bias / stride / dilation / groups 呼叫 `F.conv{1,2}d`，
  但把 **padding 的時間項歸零**（`_zero_time`）— FIFO 已經含有 padding 了。其他空間軸的 padding 保留；2d 的 `padding='same'`
  會用 `F.pad` 先補非時間軸。
* `pool_module` / `pool_fn` → `_StreamPool`（`:70-87`）：同樣的想法，`ceil_mode=False`，max-pool 直接作用在 FIFO 初始化用的 `-inf` padding 上。
* `conv_fn` → functional conv，padding 經過 `_zero_time`。
* `pad`（`F.pad` / `ConstantPad` node）→ 原始 pad tuple，但時間項 `pad[2e], pad[2e+1]` 歸零，`e = rank − 1 − t` 是時間軸到最後一維的距離
  （`registry.py:341-354`）；若什麼都不剩，這個 node 就是 identity。

### 1.7 `emit_sync`

`emit_sync`（`builder.py:329-352`）實作第 11 章的 `min` 規則。對 node 的每個帶時間軸輸入 `a`：若 `a` 有 sync state 則 `buf = cat(state, x)`，
否則就是 `x`；記下 `L = size(buf)`。接著 `m = min(L_1, L_2, …)`，每個分支 narrow 到前 `m` 幀，剩下的 `narrow(buf, m, L − m)` 成為該分支的新
state，最後用 `_copy_with(n, local)` 複製原始 op，`local` 把原始輸入對應到 narrow 後的版本。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| 兩張 graph、共用 root | `streamization/builder.py:596-607` `build_graphs` | `GraphModule(root, fwd)`、`GraphModule(root, fls)` |
| builder 的狀態 | `builder.py:139-150` `_Builder.__init__` | `env`、`state_in`、`state_out` |
| int-或-node 算術 | `builder.py:153-198` | `size / sub / add / mul / floordiv / max_ / min_ / gt0` |
| tensor 輔助 | `builder.py:200-214` | `cat`、`narrow`、`pad_time` |
| module 登記 | `builder.py:216-223` `new_module` | 名稱唯一化 |
| 主迴圈 | `builder.py:226-247` `build` | placeholder、state、`meta["orig"]` |
| 分派 | `builder.py:249-279` `_emit` | tuple `getitem` 在 `:259-261` |
| 複製 | `builder.py:281-321` | `lookup`、`_copy_with`、`_register_module_node`、`emit_copy` |
| 輸出 tuple | `builder.py:323-326` `emit_output` | `(out, *states)` |
| sync | `builder.py:329-352` `emit_sync` | 長度取 `min`，剩餘 → state |
| window | `builder.py:355-375` `emit_window` | `final` 的差異在 `:364`、`:367`、`:373-374` |
| window 計算 | `builder.py:377-423` `emit_window_compute` | `pad` 型別在 `:411-422` |
| wrapper | `builder.py:34-87` | `_zero_time`、`_StreamConv`、`_StreamPool` |

完整的 window emitter：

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

做常數摺疊的 emitter：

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

移除時間軸 padding 的 wrapper：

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

## 3. 手算範例

### 3.1 逐行讀 CRNN 產生的 forward

`examples/output/crnn/report.txt:33-99` 就是 `result.forward_gm.code`。它的簽名是 `build()` 的順序：原始 placeholder，接著第 11 章的五個 state：

```python
def forward(self, x, s0_c1_fifo, s1_c2_fifo, s2_add_sync_relu, s3_pool_fifo, s4_gru_h):
```

**`c1` 區塊**（`emit_window`，`k_eff = k_fwd = 5`、`s = 2`、時間維 2）：

```python
cat = torch.cat([s0_c1_fifo, x], 2)        # buf = cat(state, x)                      builder.py:363
size = cat.size(2)                          # L                                        :366
sub = size - 5                              # L − k_fwd                                sub()
floordiv = sub // 2                         # // s                                     floordiv()
add = floordiv + 1                          # + 1                                      add()
max_1 = max(0, add)                         # n_out                                    max_()   :368
sub_1 = 5 - size                            # k_eff − L
max_2 = max(0, sub_1)                       # 補到讓 conv 至少看到 k_eff 幀
pad = torch.nn.functional.pad(cat, [0, max_2])                    # pb                 pad_time :369
c1__stream = self.c1__stream(pad)           # _StreamConv：padding=(0,) 的 conv1d      :370, :381-384
narrow = c1__stream.narrow(2, 0, max_1)     # y = 前 n_out 幀                          :371
mul = max_1 * 2                             # consumed = n_out · s                     :372
sub_2 = size - mul                          # L − consumed
narrow_1 = cat.narrow(2, mul, sub_2)        # 新的 FIFO state（當第 1 個輸出回傳）      :375
```

**`c2` 區塊**（`k = 3`、`s = 1`）：結構相同，但 `floordiv(…, 1)` 與 `mul(…, 1)` 被摺疊掉了 — 比較 `add_1 = sub_3 + 1` 與
`narrow_3 = cat_1.narrow(2, max_3, sub_5)` 和 `c1` 區塊的差別。兩個 relu 都是 `emit_copy`（`relu = torch.relu(narrow)`）。

**`add` 區塊**（`emit_sync`）：`relu_1` 沒有 state（surplus 是 0），`relu` 有 `s2_add_sync_relu`：

```python
size_2 = relu_1.size(2)                                   # 分支 relu_1 的 L（沒有 state）     :343-344
cat_2 = torch.cat([s2_add_sync_relu, relu], 2)            # 分支 relu 的 buf = cat(state, x)
size_3 = cat_2.size(2)
min_1 = min(size_2, size_3)                               # m                                :346-347
narrow_4 = relu_1.narrow(2, 0, min_1)                     # 分支 1 → 前 m 幀                  :349
narrow_5 = cat_2.narrow(2, 0, min_1)                      # 分支 2 → 前 m 幀
sub_6 = size_3 - min_1
narrow_6 = cat_2.narrow(2, min_1, sub_6)                  # 剩餘 → 新的 sync state            :351
add_2 = narrow_4 + narrow_5                               # 複製的原始 op                     :352
```

**`pool` 區塊**（`pad_value = -inf` 的 `emit_window`）：和 `c1` 一樣，只是 pad 帶著 `value = -inf`（`pad_time` 只在 value 不是 0.0
時加上 `value` kwarg，`:213`），而計算用 `pool__stream`，一個 `pad = (0,)` 的 `_StreamPool("max", …)`：

```python
pad_2 = torch.nn.functional.pad(cat_3, [0, max_6], value = -inf)
pool__stream = self.pool__stream(pad_2)
```

`transpose`、`gru`、`getitem`、`fc` 幾行屬於第 13 章（`emit_rnn`）與 `emit_copy`；最後一行
`return (fc, narrow_1, narrow_3, narrow_6, narrow_8, add_4)` 是 `emit_output`：輸出之後接五個新 state，順序同 `state_specs`。

驗證共用與歸屬的說法：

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

### 3.2 兩層 conv 小模型的 forward 與 flush

第 1 章的模型（Conv1d(1,4,3,p1) → ReLU → Conv1d(4,1,3,p1)）能看見 flush 的三個差異：

```python
import torch.nn as nn
torch.manual_seed(0)
m = nn.Sequential(nn.Conv1d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv1d(4, 1, 3, padding=1)).eval()
r = streamize(m, torch.randn(1, 1, 12))
print(r.flush_gm.code)
```

只截第一層（第二層結構相同）：

```python
def forward(self, input_1, s0__0_fifo, s1__2_fifo):
    cat = torch.cat([s0__0_fifo, input_1], 2)
    pad = torch.nn.functional.pad(cat, [0, 1])          # (1) 補上 right padding pr = 1            :364-365
    size = pad.size(2)
    sub = size - 3                                       # (2) k_cnt = k_eff = 3（這裡 k_fwd 也是 3）
    add = sub + 1
    max_1 = max(0, add)
    sub_1 = 3 - size
    max_2 = max(0, sub_1)
    pad_1 = torch.nn.functional.pad(pad, [0, max_2])
    _0__stream_1 = getattr(self, "0__stream_1")(pad_1)  # wrapper module 的 flush 副本
    narrow = _0__stream_1.narrow(2, 0, max_1)
    min_1 = min(max_1, size)                             # (3) consumed = min(n_out·s, L)          :373-374
    sub_2 = size - min_1
    narrow_1 = pad.narrow(2, min_1, sub_2)               # 殘餘 state（從補過 padding 的 buf narrow 出來）
    ...
```

forward graph 的同一區塊是 `cat = …; size = cat.size(2); sub = size - 3; …; narrow_1 = cat.narrow(2, max_1, sub_2)`：
沒有 `pad(…, [0, 1])`、沒有 `min`。以每次 3 幀餵完 12 幀後，兩個 FIFO 各剩 2 幀（`[(1, 1, 2), (1, 4, 2)]`）。flush 時第一層的
buffer 變成 `2 + 0 + 1 = 3` 幀 → 吐 1 幀；第二層的 buffer 變成 `2 + 1 + 1 = 4` 幀 → 吐 2 幀：就是第 1 章回報的 2 個 tail 幀。

## 4. 練習

**E1.** CRNN 程式碼裡 `c2` 區塊沒有 `floordiv` 也沒有 `mul` node，`c1` 兩者都有。是 `builder.py` 的哪幾行造成的？如果 `c2` 是 `stride=3` 會怎樣？

<details><summary>參考解答</summary>

`floordiv(a, 1)` 回傳 `a`（`builder.py:181-182`）、`mul(a, 1)` 回傳 `a`（`:174-175`），所以 `s = 1` 時兩個 node 都消失；
`add(…, 1)` 仍會建 node，因為 `1 ≠ 0`。若 `stride=3`，區塊會變成 `floordiv = sub_3 // 3`、`mul = max_3 * 3`，和 `c1` 一樣只是
`2` 換成 `3`。（在 CRNN 本身這個改動會在 builder 之前就被拒絕：residual add 會把 `S = 2` 的 `relu` 和 `S = 6` 的 `relu_1`
加在一起，所以請在沒有 skip connection 的鏈上試。）
</details>

**E2.** 對 7 幀的輸入 streamize `Seq(nn.Conv1d(2, 2, 1, stride=2))`，餵 `[0:3]`、`[3:6]`，再 `flush(x[..., 6:])`。
預測每次呼叫吐的幀數，並解釋為什麼 flush graph 需要 `min(consumed, L)`。

<details><summary>參考解答</summary>

`k_eff = 1`、`k_fwd = 2`。forward：3 幀 → `n_out = (3 − 2)//2 + 1 = 1`，state 留 `3 − 2 = 1`；接著 `L = 4` → 2 幀，state 0。
flush：`L = 1`、`k_cnt = k_eff = 1` → `n_out = (1 − 1)//2 + 1 = 1`，但 `consumed = 2 > L`；沒有夾住的話 `narrow(buf, 2, −1)`
會失敗。實際印出 `1, 2, 1` = 4 幀，等於 offline 的 `Conv1d(k=1, s=2)` 對 7 幀的輸出（`(7 − 1)//2 + 1 = 4`）；flush 程式碼含
`min_1 = min(mul, size)`。
</details>

**E3.** 為什麼 flush graph 有 `c1__stream_1`，卻和 forward graph 共用同一個 `gru` 與 `fc`？

<details><summary>參考解答</summary>

Window 走 `new_module`（`builder.py:216-223`），每張 graph 都建一個新的 wrapper，名稱被占用時加 `_1`，所以每張 graph 有自己的
`_StreamConv`（共用 `m` 與它的參數）。Pointwise module 由 `_register_module_node`（`:291-297`）與 `emit_rnn`（`:439`）以原始
target 存入，第二次建圖只是用同一個物件覆寫 `root["gru"]` — 一個項目、兩個使用者。
</details>

**E4.** `s3_pool_fifo` 的 `init_value = -inf`。找出程式碼中確保 `-inf` FIFO 能被產生的 graph 正確處理的三個地方。

<details><summary>參考解答</summary>

(1) `init_state` 用 `spec.init_value` 填初始 FIFO（`temporal.py:170-171`）；(2) `emit_window` 把 `v = spec.pad_value` 傳給兩個
`pad_time`（`builder.py:362, 365, 369`），所以產生的 `pad_2 = F.pad(cat_3, [0, max_6], value = -inf)` 帶著這個 kwarg；
(3) `_StreamPool` 把時間軸 padding 歸零（`:77`），`max_pool1d` 不會再自己補零。`tests/test_window.py:53-56` 用全負的輸入驗證這件事。
</details>

## 下一章

[第 13 章 — Builder II：RNN、transposed conv、upsample、crop](ch13_builder_rnn_convt_upsample_crop_zh.md)：
需要的不只是 `cat → 計算 → narrow` 的 emitter — RNN 的空 chunk gate，以及 transposed convolution 的 overlap-add tail / drop / hold。
