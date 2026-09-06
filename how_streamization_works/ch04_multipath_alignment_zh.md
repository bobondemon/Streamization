# 第 4 章 — 多路徑網路與分支對齊

[← 回大綱](table_of_content_zh.md) · English: [ch04_multipath_alignment.md](ch04_multipath_alignment.md) · 下一章：[第 5 章 — 分數幀率與最小 hop](ch05_fractional_rates_and_min_hop_zh.md)

## 目標

* 掌握 Distill 對多路徑網路的對齊（alignment）準則（Eq. 11-12：相同 effective stride、相同 centre），以及為什麼
  只有在它成立時 `rf = max over paths` 才有意義。
* 看本 repo 如何處理合流 node：`SYNC` 分類（`registry._elementwise`）、`S` 不等時的 `AlignmentError`、
  `a = min / b = max`、由幀數模擬導出的每分支 delay line（延遲線），以及報表裡的 `MISALIGNED` 標記。
* 手算兩個例子：README 的 misaligned 網路，以及 CRNN 的 residual `add`（對齊了，但仍需要 1 幀的 delay line）。

先備知識：[第 3 章](ch03_receptive_field_single_path_zh.md)。

## 1. 觀念

### 1.1 Distill：兩條路徑何時可以合併？

在 DAG 裡一個 node 可能有多個輸入（residual add、concatenation、gating）。文章的演算法以 **反向拓撲順序**
走訪 graph，所以到達合流點時，從輸出往下到該 node 的每條路徑都已處理完，各路徑 `i` 帶著自己的
`S^{(i)}`、`P^{(i)}`、`r^{(i)}`。要讓合併有意義，對每一層與每一對路徑 `i, j`：

```
Eq.(11)   S^{(i)} = S^{(j)}                                            （相同 effective stride）
Eq.(12)   −P^{(i)} + (r^{(i)} − 1)/2  =  −P^{(j)} + (r^{(j)} − 1)/2     （相同 receptive-field centre）
```

Eq.(12) 就是拿掉 `u_L·S_0` 項的 Eq.(10)（Eq.(11) 成立後這一項兩條路徑相同）。兩者都成立時，合流 node 的
receptive field 是各路徑中 **最大** 的那個，`r = max_i r^{(i)}`，effective padding 則取最大那條路徑的；各區間
以同一個中心巢狀套疊。

為什麼重要？若 Eq.(11) 不成立，一條分支的輸出元素 `j` 對應輸入位置 `j·S1`、另一條對應 `j·S2`：逐元素合併
混合了不同輸入位置的特徵，而且混合的偏差隨 `j` *漂移*。若 Eq.(12) 不成立（例如只有一條分支用不對稱
padding），兩個視窗差一個常數偏移：合併後的 receptive field 仍是區間，但不再以錨點為中心，「真正」的依賴
也不再是單純意義下的 shift-invariant（平移不變）— 加總的元素 `j` 從一條分支看到 `[j·S − P1, ...]`，從另一條
看到一個平移過的視窗。文章建議檢查這兩個條件，並且只對對齊的網路報告「rf = max」。

### 1.2 本 repo：`SYNC` node

Repo 用 `(S, a, b)` *正向* 做同樣的記帳（第 3 章），所以到達合流 node 時每個輸入已帶著自己的三元組：

* **Eq.(11)** 變成：所有帶時間軸的輸入必須有相同的 `S`；否則 `AlignmentError`。實務上這個錯誤幾乎碰不到，
  因為 `S` 不同的兩條分支對同一個輸入會產生 *不同長度*，offline 模型本身就會在 `ShapeProp` 掛掉（第 8 章）
  — 除非某個依賴長度的 op（adaptive pooling、依資料的 slice）把它藏起來，而那些 op 會被 registry 拒絕。
  `_pass_rf` 裡的檢查是最後一道防線。
* **Eq.(12)** 變成：各中心 `(a_i + b_i)/2` 應該相等。若不相等，offline 模型仍是定義良好的函數，所以 repo
  **不** 拒絕它，而是在報表把該 node *標記* 為 `MISALIGNED`。兩種情況下合併後的偏移都是 `a = min_i a_i`、
  `b = max_i b_i` — 聯集區間 — 當中心一致時就退化成 Distill 的 `rf = max`。

### 1.3 Delay line

Streaming 帶來 offline 算術沒有的第二個問題。lookahead（`b`）不同的兩條分支，在不同 *時間* 吐出它們的幀：
餵入 `T` 個輸入幀後，分支 `i` 已吐出 `N_i(T)` 幀（第 6 章）。合流點只能在 **每一條** 分支都產出幀 `j` 後才能
合併它，所以它吐出 `N(T) = min_i N_i(T)` 幀，而每條分支把多出來的 `N_i(T) − N(T)` 幀存在一個小 FIFO 裡 —
這就是 **delay line**（`sync` state）。延遲以 *該分支* 的幀為單位，只要各 `b` 不同就會存在 — 即使中心相等
（CRNN 的 `add`：`[-4, 4]` 對 `[-2, 2]`，中心都是 0，較短的分支仍需 1 幀延遲）。所以 misalignment 與 delay
是兩回事：標記說的是 *offline* receptive field，delay line 說的是 *streaming 的先後順序*。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| `SYNC` 與 `POINTWISE` | `streamization/registry.py:142-170` `_elementwise` | 有 > 1 個不同的帶時間軸輸入才是 `SYNC` |
| 時間軸靠右對齊 | `registry.py:151-154` | 每個輸入的時間維度離右端的距離必須相同 |
| 廣播常數 | `registry.py:156-163` | 沒時間軸的 tensor 在時間方向必須是 size 1 |
| Eq.(11)：相同 `S` | `streamization/analysis.py:123-126` | `AlignmentError` |
| 聯集區間 | `streamization/analysis.py:127-129` | `a = min`、`b = max` |
| 中心與標記 | `streamization/analysis.py:55-71` `sync_details` | `centre = (a + b)/2`、`misaligned = len(centres) > 1`、`centre_spread` |
| 幀數與 surplus | `streamization/analysis.py:207-216` | `N = min`，每條 surplus > 0 的分支一個 `sync` state |
| 不需要時省略 | `streamization/builder.py:262` | `needs_sync == False` → 一般的 `emit_copy` |
| delay line 的 graph 程式碼 | `streamization/builder.py:329-352` `emit_sync` | `cat(state, x)`、長度取 `min`、`narrow` |
| 報表行 | `streamization/report.py:200-208` | `-> aligned` / `-> MISALIGNED centres (spread ...)` |
| `AlignmentError` | `streamization/errors.py:27-33` | 「inputs have incompatible frame rates」 |
| 測試 | `tests/test_sync.py:9-19, 22-32`、`tests/test_analysis.py:49-65, 77-112`、`tests/test_report.py:54-75` | |
| zoo 模型 | `model_zoo/residual.py:9-28` `ResBlock`（causal 與置中）、`:75-86` 有 stride 的分支 | |

分類 — 由 *不同的* 帶時間軸輸入的個數決定 kind：

```python
# streamization/registry.py:142-170（節錄）
def _elementwise(ctx, tensors=None, check_align=True):
    ta = ctx.time_args() if tensors is None else ...
    if not ta:
        return _const(ctx)
    out_t, out_rank = ctx.out_time_dim, ctx.out_rank
    for a, t in ta:                                   # 每個帶時間軸的輸入都必須在同一個
        r = _tensor_rank(ctx.in_shape(a))             # 靠右對齊的位置
        if check_align and r - t != out_rank - out_t:
            raise AxisTrackingError(ctx.name, f"input '{a.name}' time axis misaligned with output")
    ...                                               # 沒時間軸的輸入在時間方向必須可廣播（size 1）
    names = {a.name for a, _ in ta}
    kind = Kind.SYNC if len(names) > 1 else Kind.POINTWISE
    spec = TemporalSpec(kind, time_dim=ta[0][1], out_time_dim=out_t)
```

receptive-field 規則（Eq. 11 化為錯誤，其餘取聯集區間）：

```python
# streamization/analysis.py:123-129
if k is Kind.SYNC:
    for other, _ in ins[1:]:
        if other.S != S:
            raise AlignmentError(node.name, f"inputs have different frame rates ({src.name}: S={S}, {other.name}: S={other.S})")
    a = min(i.a for i, _ in ins)
    b = max(i.b for i, _ in ins)
    info.S, info.a, info.b = S, a, b
```

幀數規則與 delay-line state（`surplus` 是 `T = 0..T_max` 上的陣列）：

```python
# streamization/analysis.py:207-216
elif k is Kind.SYNC:
    N = np.minimum.reduce([i.counts for i, _ in ins])
    info.counts = N
    for i, t in ins:
        surplus = i.counts - N
        info.sync_surplus[i.name] = surplus
        if surplus.max() > 0:
            info.needs_sync = True
            states.append(_mk_state(sname("sync", f"_{i.name}"), node.name, "sync", i.shape, t, i.batch_dim, i.dtype,
                                    surplus, 0, 0.0, T_steady, _frame_numel(i.shape, t)))
```

中心與標記（Eq. 12）：

```python
# streamization/analysis.py:62-70
for src, surplus in info.sync_surplus.items():
    i = self.infos[src]
    centre = None if i.a == NEG_INF else (i.a + i.b) / 2
    branches.append({"input": src, "a": i.a, "b": i.b, "centre": centre,
                     "delay_steady": int(surplus[self.T_max]), "delay_max": int(surplus.max())})
centres = {b["centre"] for b in branches if b["centre"] is not None}
out.append({"node": name, "S": info.S, "branches": branches, "misaligned": len(centres) > 1,
            "centre_spread": (max(centres) - min(centres)) if centres else Fraction(0)})
```

以及產生的程式碼：把每條分支的 delay line 接在前面，把每條分支裁到最短長度 `m`，剩下的當新的 delay line：

```python
# streamization/builder.py:340-352
    buf = self.cat([self.state_in[st.name], x], t) if st is not None else x
    bufs.append((st, a, t, buf, self.size(buf, t)))
m = None
for _, _, _, _, L in bufs:
    m = L if m is None else self.min_(m, L)
for st, a, t, buf, L in bufs:
    local[a] = self.narrow(buf, t, 0, m)
    if st is not None:
        self.state_out[st.name] = self.narrow(buf, t, m, self.sub(L, m))
self.env[n] = self._copy_with(n, local)
```

## 3. 手算範例

### 3.1 README 的 misaligned 網路

```python
import warnings; warnings.simplefilter("ignore")
import torch, torch.nn as nn, torch.nn.functional as F
from streamization import streamize
torch.manual_seed(0)
class Mis(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Conv1d(2, 2, 3); self.b = nn.Conv1d(2, 2, 3, padding=1)
    def forward(self, x):
        return torch.relu(self.a(F.pad(x, (0, 2)))) + torch.relu(self.b(x)) + x
m = Mis().eval(); x = torch.randn(1, 2, 32)
res = streamize(m, x); print(res.analysis)
```

```
node   kind      k s pl pr S rate a  b rf lookahead in/call out/call state_frames keeping_bytes live_bytes
x      pointwise - - -  -  1 1    0  0 1  0         1       1        0            0             -
pad    window    1 1 0  2  1 1    0  0 1  0         1       1        fixed        0             112
a      window    3 1 0  0  1 1    0  2 3  2         1       1        2            16            128
relu   pointwise - - -  -  1 1    0  2 3  2         1       1        0            0             112
b      window    3 1 1  1  1 1    -1 1 3  1         1       1        2            16            136
relu_1 pointwise - - -  -  1 1    -1 1 3  1         1       1        0            0             120
add    sync      - - -  -  1 1    -1 2 4  2         1       1        1            8             128
add_1  sync      - - -  -  1 1    -1 2 4  2         1       1        2            16            128

min hop = 1 frames, hop = 1; S_out = 1; receptive field = 4 input frames; lookahead = 2 input frames
keeping buffer = 56 bytes (steady), 56 bytes (max during warm-up)
working buffer = 136 bytes (peak at node 'b__stream')

branch alignment (multi-input nodes; offsets in net-input frames, delay in frames of that branch):
  add: relu [0, 2] centre=1 delay=0 | relu_1 [-1, 1] centre=0 delay=1  -> MISALIGNED centres (spread 1; re-aligned by delay lines)
  add_1: add [-1, 2] centre=1/2 delay=0 | x [0, 0] centre=0 delay=2  -> MISALIGNED centres (spread 1/2; re-aligned by delay lines)
```

手算。分支 1：`F.pad(x, (0, 2))` 是一個 window `(k1, s1, pl0, pr2)` — `S=1, a=0, b=0`（右 padding 只在
`flush` 時有意義）；`a = Conv1d(k3)` 無 padding：`a = 0, b = 0 + (3 − 1 − 0) = 2`。分支 2：`b = Conv1d(k3, p1)`：
`a = −1, b = 1`。在 `add`：`S = 1` 相同（Eq. 11 成立），中心 `(0+2)/2 = 1` 對 `(−1+1)/2 = 0`（Eq. 12 不成立，
spread 1）→ `MISALIGNED`；聯集 `a = min(0, −1) = −1`、`b = max(2, 1) = 2`、`rf = 4`（Distill 的
`rf = max = 3` 在這裡是錯的：兩個錯開一格的 3 幀視窗，聯集是 4 幀）。在 `add_1`：`[−1, 2]`（中心 `1/2`）遇上
`x` 的 `[0, 0]`（中心 0）→ 又是 misaligned，spread `1/2`；`rf` 仍是 4，lookahead 2。
`tests/test_report.py:54-75` 斷言的正是這些中心、延遲與 spread。

Delay line 來自幀數（`sync_surplus`，`T` 上的陣列）：

```python
an = res.analysis.analysis
print({k: v[:9].tolist() for k, v in an.infos["add"].sync_surplus.items()})
print({k: v[:9].tolist() for k, v in an.infos["add_1"].sync_surplus.items()})
```

```
{'relu': [0, 0, 0, 0, 0, 0, 0, 0, 0], 'relu_1': [0, 0, 1, 1, 1, 1, 1, 1, 1]}
{'add':  [0, 0, 0, 0, 0, 0, 0, 0, 0], 'x':     [0, 1, 2, 2, 2, 2, 2, 2, 2]}
```

`relu` 的 lookahead 是 2，所以 `T` 幀後它吐出了 `T − 2` 幀；`relu_1`（lookahead 1）吐出了 `T − 1`：
領先一幀，存在 `s3_add_sync_relu_1`（steady 1）。`x` 已吐出全部 `T` 幀；`add` 只有 `T − 2`，所以 `x` 領先
2 幀：`s4_add_1_sync_x`（steady 2）。一次餵一幀可以看到 delay line 在前兩次呼叫填滿，之後固定不變：

```python
run = res.runner()
for i in range(4):
    y = run.feed(x[..., i:i+1]); print(y.shape[-1], [tuple(s.shape) for s in run.states])
```

```
0 [(1, 2, 0), (1, 2, 1), (1, 2, 2), (1, 2, 0), (1, 2, 1)]
0 [(1, 2, 0), (1, 2, 2), (1, 2, 2), (1, 2, 1), (1, 2, 2)]
1 [(1, 2, 0), (1, 2, 2), (1, 2, 2), (1, 2, 1), (1, 2, 2)]
1 [(1, 2, 0), (1, 2, 2), (1, 2, 2), (1, 2, 1), (1, 2, 2)]
```

（state 依序為 `pad_fifo, a_fifo, b_fifo, add_sync_relu_1, add_1_sync_x`）。結果仍然精確 — misalignment 是
*offline* 模型的性質，streaming graph 忠實重現它。

「misaligned」對 receptive field 的意義：拿同樣兩個 conv 但去掉 ReLU
（`self.a(F.pad(x, (0, 2))) + self.b(x) + x`），問 autograd 每個輸出幀讀哪些輸入幀：

```python
import sys; sys.path.insert(0, "tests")
from test_analysis import empirical_dependencies
deps = empirical_dependencies(m2, x, 2, 2)          # m2：去掉 torch.relu 的 Mis，權重相同
print([(j, sorted(deps[j])) for j in range(5)])
```

```
[(0, [0, 1, 2]), (1, [0, 1, 2, 3]), (2, [1, 2, 3, 4]), (3, [2, 3, 4, 5]), (4, [3, 4, 5, 6])]
```

逐分支看，有 padding 的分支輸出 `j` 讀 `[j, j + 2]`（中心 `j + 1`），對稱分支讀 `[j − 1, j + 1]`（中心 `j`）：
兩個錯開一格的 3 幀視窗，聯集 `[j − 1, j + 2]` 是 4 幀 — 就是報表的 `rf = 4`，*不是* Distill 的
`max(3, 3) = 3`。這就是 Eq.(12) 的實際內容：中心不同時，「rf = max」會低估，而且合併後的視窗不再以錨點為中心。
（保留 ReLU 時 autograd 對這個特定輸入會報較少的幀 — 有 padding 的分支在序列開頭剛好被截成 0 — 這也是為什麼
`tests/test_analysis.py:179` 只斷言 `d <= expected`，並只對沒有 gate 的模型檢查 tight。）

### 3.2 CRNN 的 `add`：對齊了，卻仍有延遲

`examples/output/crnn/report.txt:20`：

```
  add: relu_1 [-4, 4] centre=0 delay=0 | relu [-2, 2] centre=0 delay=1  -> aligned
```

兩條分支都是 `S = 2`、中心 0（Eq. 11 與 12 都成立），所以聯集 `[-4, 4]` 就是 Distill 的
`rf = max(9, 5) = 9`。但 `relu`（lookahead 2）比 `relu_1`（lookahead 4）*更早* 吐出一幀：

```
T           0 1 2 3 4 5 6 7 8 9 10 11 12
N_relu      0 0 0 1 1 2 2 3 3 4 4  5  5
N_relu_1    0 0 0 0 0 1 1 2 2 3 3  4  4
surplus     0 0 0 1 1 1 1 1 1 1 1  1  1
```

所以從 `T = 3` 起 `s2_add_sync_relu` 保存 1 幀的 `relu`（8 個 channel，`(B, 8, T)` → 32 bytes）— 就是 `add`
那列的 `state_frames = 1, keeping_bytes = 32`。產生的程式碼（`report.txt:62-70`）是 `emit_sync` 的樣式：
`cat_2 = cat([s2_add_sync_relu, relu])`、`min_1 = min(size_2, size_3)`、兩個 `narrow`，以及 `narrow_6`
（surplus）作為新 state 回傳。

### 3.3 `S` 不同：在分析之前就被抓到

```python
class Bad(nn.Module):
    def __init__(self):
        super().__init__(); self.c = nn.Conv1d(2, 2, 1, stride=2); self.u = nn.Upsample(scale_factor=2)
    def forward(self, x): return torch.cat([self.c(x), self.u(x)], 1)
try: streamize(Bad().eval(), torch.randn(1, 2, 40))
except Exception as e: print(type(e).__name__, e)
```

```
AxisTrackingError node 'cat': fails when the example input is run (RuntimeError: Sizes of tensors must match except in dimension 1. Expected size 20 but got size 80 for tensor number 1 in the list.)
```

一條分支 `S = 2`、另一條 `S = 1/2`，代表長度 20 對 80：offline 模型連跑都跑不起來，`ShapeProp` 以指名 `cat`
的 `AxisTrackingError` 回報。stride 一致時（`Conv1d(k2, s2)` + `AvgPool1d(2)`，`tests/test_analysis.py:89-99`）
合流點 `S = 2`，而且兩條分支的 `b = 1` 相同，完全不需要 delay line；同理兩個 `Conv1d(k3, p1)` 分支
（`tests/test_sync.py:22-32`）在 `sync_details` 有一筆延遲皆為 0 的紀錄且沒有 `sync` state — builder 發出
一般的 `add`。

## 4. 練習

**E1.** `model_zoo/residual.py:9-18` 的 `ResBlock(c, k, causal)` 在 causal 時 pad `(k − 1, 0)`，否則
`(k//2, k − 1 − k//2)`，然後加回輸入。取 `k = 4`、非 causal，算兩條分支的 `[a, b]`、centre spread 與
delay line。這個 node 會被標記嗎？

<details><summary>參考解答</summary>

Padding `(2, 1)`：conv 分支 `a = −2`、`b = 0 + (4 − 1 − 2) = 1`、中心 `−1/2`；identity 分支 `[0, 0]`、中心 0。
Spread `1/2` → 標記 `MISALIGNED`（偶數 kernel 永遠無法置中）。identity 分支領先 1 幀（`b = 0` 對 `1`）：
它上面有一個 1 幀的 `sync` state。跑 `residual_causal_and_noncausal`（`model_zoo/residual.py:26-28`，區塊為
`k3 causal → k4 → k7 causal`）會印出三個被標記的合流點：`add`（spread 1、delay 0）、`add_1`（`k4` 區塊：
`add [-2, 0] centre=-1 delay=1 | relu_1 [-4, 1] centre=-3/2`，spread `1/2`）與 `add_2`（spread 3、delay 0）。
只有 `k4` 區塊需要 delay line（`s4_add_1_sync_add`，1 幀）：causal 區塊兩條分支的 `b = 0`，所以它們在
*中心* 上 misaligned（`−(k−1)/2` 對 0）但在 *時間* 上從不。
</details>

**E2.** 為什麼報表用 `(a + b)/2` 算中心，而不是 Distill 的 `−P + (r − 1)/2`？

<details><summary>參考解答</summary>

兩者相等：`−P = a` 且 `r = b − a + 1`，所以 `−P + (r − 1)/2 = a + (b − a)/2 = (a + b)/2`。Repo 的形式對
合流 node 本身（聯集區間）也適用，而且在分數幀率的路徑上仍是 `Fraction`。
</details>

**E3.** 在 misaligned 例子裡，`add_1` 顯示 `x` 的 `delay=2`。若把運算元順序換成 `x + relu(...) + relu(...)`，
預測各延遲，再驗證。

<details><summary>參考解答</summary>

延遲只取決於 lookahead 的差，與運算元順序無關：第一個 `add`（`x + relu`）得到 `x` delay 2、`relu` delay 0；
第二個（`add + relu_1`）得到 `relu_1`（lookahead 1）delay 1。報表印出
`add: x [0, 0] centre=0 delay=2 | relu [0, 2] centre=1 delay=0` 與 `add_1: add [0, 2] centre=1 delay=0 |
relu_1 [-1, 1] centre=0 delay=1`；state 為 `s2_add_sync_x`（2 幀）與 `s4_add_1_sync_relu_1`（1 幀）—
同樣 3 幀的延遲，只是掛在不同 node 上。兩個 node 仍都被標記。
</details>

**E4.** `tests/test_sync.py:61-70` 做 `(B, C, T) * (B, 1, T) + (T,)`。`_elementwise` 的哪個檢查讓 `(T,)` tensor
可以被接受？而 `x + y[0][:, None]`（時間軸不靠右對齊）會丟出什麼？

<details><summary>參考解答</summary>

`registry.py:151-154`：每個帶時間軸的輸入，其時間維度離 *右端* 的距離必須等於輸出的（`r − t == out_rank − out_t`）；
`(T,)` 的 `r − t = 1`，和 `(B, C, T)` 一樣。把時間軸移離靠右對齊的位置會丟出
`AxisTrackingError("... time axis misaligned with output")` — 這是 *layout* 上的 misalignment，與 receptive
field 的那種無關。
</details>

## 下一章

[第 5 章 — 分數幀率與最小 hop](ch05_fractional_rates_and_min_hop_zh.md)：transposed convolution 與 upsampling
讓 `S` 變成分數；這對 `a, b`、hop 與 receptive-field 界限有什麼影響。
