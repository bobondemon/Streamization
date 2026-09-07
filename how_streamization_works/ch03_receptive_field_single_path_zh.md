# 第 3 章 — 單一路徑網路的 receptive field

[← 回大綱](table_of_content_zh.md) · English: [ch03_receptive_field_single_path.md](ch03_receptive_field_single_path.md) · 下一章：[第 4 章 — 多路徑網路與分支對齊](ch04_multipath_alignment_zh.md)

## 目標

* 掌握 Distill 文章（Araujo et al. 2019）對一串層（chain）的 receptive field（感受野）算術：大小的遞迴式與封閉式、
  區間 `[u0, v0]`、effective stride / padding（有效步幅 / 有效填充）、centre（中心）、dilation（膨脹）。
* 對應到本 repo 的詞彙：累積 stride `S`、偏移 `a, b`、`rf = b − a + 1`、`lookahead = max(b, 0)`，並看出
  repo 的 *forward*（正向）規則就是文章的 *backward*（反向）遞迴式反過來套。
* 手算重推 CRNN 報表的 `S, a, b` 三欄，並用 autograd 驗證。

先備知識：[第 1 章](ch01_overview_zh.md)（CRNN 報表）。這章不需要第 2 章。

## 1. 觀念

### 1.1 設定與記號（Distill）

單一路徑網路是 `L` 層串成的鏈。第 `l` 層有 kernel 大小 `k_l`、stride `s_l`、左 padding `p_l`、右 padding `q_l`；
其輸入 feature map 為 `f_{l−1}`、輸出為 `f_l`（`f_0` = 網路輸入，`f_L` = 輸出）。一個輸出元素的
**receptive field** 是所有能影響它的輸入元素集合；在鏈狀結構裡它永遠是連續區間，所以兩個數字就能描述：
大小 `r_0` 與位置。

### 1.2 大小：遞迴式與封閉式

看第 `l` 層的一個輸出元素，問它需要 `f_{l−1}` 的幾個元素：一個 `k_l` 的視窗。若需要的是 `f_l` 的 `r_l` 個連續
元素，它們在 `f_{l−1}` 中橫跨 `s_l·(r_l − 1) + k_l` 個元素。從 `r_L = 1` 開始 **反向** 走到輸入：

```
Eq.(1)   r_{l-1} = s_l · r_l + (k_l − s_l)
```

把遞迴展開得到封閉式

```
Eq.(2)   r_0 = Σ_{l=1..L} (k_l − 1) · Π_{i=1..l-1} s_i  + 1
```

Padding **不** 出現：它改變的是讀 *哪些* 輸入元素，而非讀幾個。Dilation 則有影響：膨脹後的 kernel 行為等同於
大小 `α·(k − 1) + 1` 的 kernel，所以把所有 `k_l` 換成它即可。

### 1.3 位置：區間 `[u, v]`

設第 `L` 層輸出中我們關心的元素索引為 `u_L .. v_L`（從 0 起算；單一元素即 `u_L = v_L`）。反向走時，第 `l` 層
元素 `u_l` 在 `f_{l−1}` 讀的視窗左端從 `−p_l + u_l·s_l` 開始，而 `v_l` 視窗的右端再往右 `k_l − 1`：

```
Eq.(3)   u_{l-1} = −p_l + u_l · s_l
Eq.(4)   v_{l-1} = −p_l + v_l · s_l + k_l − 1
```

封閉式為

```
Eq.(5)   u_0 = u_L · Π_{i=1..L} s_i − Σ_{l=1..L} p_l · Π_{i=1..l-1} s_i
Eq.(6)   v_0 = v_L · Π_{i=1..L} s_i − Σ_{l=1..L} (1 + p_l − k_l) · Π_{i=1..l-1} s_i
```

而 `r_0 = v_0 − u_0 + 1` 就回到 Eq.(2)。負索引代表「落在 padding 裡」。

### 1.4 Effective stride、effective padding、centre

定義 **effective stride** `S_l = Π_{i=l+1..L} s_i`（輸出走一步對應 `f_l` 的幾個元素）與 **effective padding**
`P_l = Σ_{m=l+1..L} p_m · Π_{i=l+1..m-1} s_i`。那麼單一輸出元素的 Eq.(5) 變成

```
Eq.(7)   u_0 = −P_0 + u_L · S_0
```

兩者都滿足反向遞迴（起點 `S_L = 1`、`P_L = 0`）：

```
Eq.(8)   S_{l-1} = s_l · S_l
Eq.(9)   P_{l-1} = s_l · P_l + p_l
```

輸出元素 `u_L` 的 receptive field 中心是

```
Eq.(10)  c_0 = u_L · S_0 − P_0 + (r_0 − 1) / 2
```

所以相鄰輸出元素的 receptive field 中心相距 `S_0`；在慣用的 `p_l = (k_l − 1) / 2`（`"same"` padding）下，
中心落在 `0, S_0, 2·S_0, ...`。

### 1.5 文章的表格，以及這些數字沒說的事

把上述套用到標準 backbone，文章列出（rf / effective stride / effective padding）：AlexNet-v2 195 / 32 / 64、
VGG-16 212 / 32 / 90、ResNet-50 483 / 32 / 239、Inception-v3 1311 / 32 / 618（還有更多；全部 `S = 32`）。
兩點補充：延伸部分處理 **upsampling**（視為一個 kernel 涵蓋所涉及的輸入數）、**separable convolution**
（用等效的完整 kernel）、**推論時的 batch-norm**（pointwise，不做事）；另外 *理論* receptive field 高估了
*有效*（effective）receptive field（Luo et al.）：輸入像素的影響力往視窗邊緣大致呈高斯狀衰減。本 repo 需要的是
理論值 — streaming buffer 必須保留每一個 *可能* 有影響的幀。

### 1.6 本 repo 的詞彙：`S, a, b`

Repo 給每個 node 一個累積 stride `S` 與兩個偏移 `a ≤ b`，使得

```
該 node 的輸出幀 j 讀取網路輸入幀  [ j·S + a ,  j·S + b ]
```

（`report.py:123-134`）。與 Distill 的對應是精確的：

| repo | Distill |
|---|---|
| `S` | effective stride `S_0`（Eq. 7-8） |
| `−a` | effective padding `P_0`（Eq. 7, 9） |
| `rf = b − a + 1` | `r_0`（Eq. 2） |
| `j·S + a`、`j·S + b` | `u_L = v_L = j` 時的 `u_0`、`v_0`（Eq. 5-6） |
| `(a + b) / 2` | `j = 0` 的 centre `c_0`（Eq. 10） |
| `lookahead = max(b, 0)` | 視窗在錨點 `j·S` *之後* 延伸多遠 — 文章裡沒有 |

Distill 從輸出 **反向** 走到輸入（Eq. 1、3-4、8-9 都是 `l → l−1`）。Repo 則依拓撲順序 **正向** 走，從輸入
（`S=1, a=b=0`）把 `(S, a, b)` 往外帶，因為 DAG 可能有很多輸出但只有一個帶時間軸的輸入。兩者是同一個計算：
若輸入已經讀 `[j·S + a, j·S + b]`，再接一個 window 層 `(k, s, pl)`，其輸出幀 `j` 讀輸入幀
`[j·s − pl, j·s − pl + k − 1]`，即網路輸入幀從 `(j·s − pl)·S + a` 到 `(j·s − pl + k − 1)·S + b`：

```
S' = S·s          a' = a − pl·S          b' = b + (k − 1 − pl)·S
```

對照 Eq.(8)-(9)：`S' = S·s` 就是正向讀的 Eq.(8)，而 `−a' = −a + pl·S` 就是 `P' = P + pl·S`，即 Eq.(9)
的正向形式（`P_{l−1} = s_l·P_l + p_l` 只是以另一個順序累加同樣的乘積）。大小
`rf' = b' − a' + 1 = rf + (k − 1)·S` 就是 Eq.(2) 的和，每層一項。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| `S, a, b` 欄位 | `streamization/temporal.py:119-121` `NodeInfo.S/a/b` | `Fraction`；RNN 的 `a = −inf` |
| `rf`、`lookahead` | `streamization/temporal.py:139-149` | `b − a + 1`；`max(b, 0)` |
| `k_eff`（dilation） | `streamization/temporal.py:33`、`registry.py:214-219` `_window_spec` | `k_eff = d·(k − 1) + 1` |
| conv 參數 | `streamization/registry.py:222-250` `_conv_module` | 時間軸上的 `k, s, d, pl, pr`；`"same"` 的拆法 |
| 輸入 node | `streamization/analysis.py:113-115` | `S = 1, a = b = 0` |
| pointwise / layout | `streamization/analysis.py:130-131` | 複製 `(S, a, b)` |
| **window 規則** | `streamization/analysis.py:132-135` | Eq. 8-9 的正向形式 |
| 輸出摘要 | `streamization/analysis.py:43-53` | 輸出 node 的 `S_out`、`receptive_field`、`lookahead` |
| 視野 span | `streamization/analysis.py:326-328` | 對每個 node 取 `b − a` 的 max，`a = −inf` 時用 `b` |
| 報表中的 Distill 名稱 | `streamization/report.py:119-134` `receptive_field / effective_stride / effective_padding` | `rf`、`S`、`−a` |
| 實證檢查 | `tests/test_analysis.py:119-129` `empirical_dependencies` | autograd 給出真正的依賴集合 |
| tight 與 superset | `tests/test_analysis.py:163-181` | 整數 stride 路徑上是 tight 的 |
| 外部參考 | `examples/rf_backbones.py`、`model_zoo/rf_backbones.py:41-42` `RF_REFERENCE` | 8 / 8 吻合，第 17 章 |

整個單一路徑算術只有四行：

```python
# streamization/analysis.py:113-115, 130-135
if spec.extra.get("placeholder"):
    info.S, info.a, info.b = Fraction(1), Fraction(0), Fraction(0)
    return
...
elif k in (Kind.POINTWISE, Kind.LAYOUT):
    info.S, info.a, info.b = S, a, b
elif k is Kind.WINDOW:
    info.S = S * spec.s
    info.a = a - spec.pl * S if a != NEG_INF else NEG_INF
    info.b = b + (spec.k_eff - 1 - spec.pl) * S
```

報表則以 Distill 的名稱曝露它們：

```python
# streamization/report.py:123-134
@property
def effective_stride(self):
    """Net-input frames per output frame (`S`); the 'effective stride' of the RF literature."""
    return self.analysis.S_out

@property
def effective_padding(self):
    """`-a` of the output: output frame `j` starts at input frame `j*S - effective_padding`."""
    infos = self.analysis.output_infos
    if not infos or infos[0].a is None or infos[0].a == NEG_INF:
        return None
    return -infos[0].a
```

實證檢查對每個輸出幀對輸入求導，收集梯度非零的幀：

```python
# tests/test_analysis.py:119-129
def empirical_dependencies(m, x, time_dim, out_time_dim):
    x = x.clone().requires_grad_(True)
    y = m(x)
    L_out = y.shape[out_time_dim]
    deps = {}
    for j in range(L_out):
        g, = torch.autograd.grad(y.narrow(out_time_dim, j, 1).sum(), x, retain_graph=True)
        mask = g.abs().movedim(time_dim, 0).flatten(1).sum(1) > 0
        deps[j] = set(torch.nonzero(mask).flatten().tolist())
    return deps
```

## 3. 手算範例：CRNN 鏈 `x → c1 → relu → c2 → relu_1 → add → pool`

主路徑上的層是 `c1 = (k5, s2, pl2)`、`c2 = (k3, s1, pl1)`、`pool = (k2, s2, pl0)`；ReLU 與（暫時）`add` 都
複製其輸入的 `(S, a, b)` — 第 4 章會解釋為何 `add` 可以這樣。

### 3.1 正向規則（`_pass_rf` 做的事）

```python
from fractions import Fraction as Fr
layers = [("c1", 5, 2, 2), ("c2", 3, 1, 1), ("pool", 2, 2, 0)]     # (name, k, s, pl)
S, a, b = Fr(1), Fr(0), Fr(0)
print("x", S, a, b, b - a + 1, max(b, 0))
for name, k, s, pl in layers:
    S, a, b = S * s, a - pl * S, b + (k - 1 - pl) * S
    print(name, S, a, b, b - a + 1, max(b, 0))
```

```
node S  a   b  rf lookahead
x    1  0   0  1  0
c1   2 -2   2  5  2
c2   2 -4   4  9  4
pool 4 -4   6 11  6
```

逐步：`c1`：`S = 1·2 = 2`、`a = 0 − 2·1 = −2`、`b = 0 + (5 − 1 − 2)·1 = 2`。`c2`：`S = 2·1 = 2`、
`a = −2 − 1·2 = −4`、`b = 2 + (3 − 1 − 1)·2 = 4`。`pool`：`S = 2·2 = 4`、`a = −4 − 0 = −4`、
`b = 4 + (2 − 1 − 0)·2 = 6`。這正是 `examples/output/crnn/report.txt:3-9` 的 `S, a, b, rf, lookahead` 欄
（`relu`、`relu_1`、`add` 重複其輸入那一列）。

### 3.2 同一條鏈上的 Distill 反向遞迴

從 `pool` 的輸出開始，`r = 1, S = 1, P = 0`，逐層反向套 Eq. (1)、(8)、(9)：

```python
r, S, P = 1, 1, 0
for name, k, s, pl in reversed(layers):
    r = s * r + (k - s); P = s * P + pl; S = s * S
    print(name, "r=", r, "S=", S, "P=", P)
```

```
pool r= 2 S= 2 P= 0
c2   r= 4 S= 2 P= 1
c1   r= 11 S= 4 P= 4
```

所以 `r_0 = 11`、`S_0 = 4`、`P_0 = 4` — 就是 repo 的 `rf = 11`、`S = 4`、`−a = 4`。封閉式也一致：
Eq.(2) `r_0 = (5−1)·1 + (3−1)·2 + (2−1)·2 + 1 = 4 + 4 + 2 + 1 = 11`；Eq.(5) 取 `u_L = 0`：
`u_0 = 0 − (2·1 + 1·2 + 0·2) = −4 = a`；Eq.(6) 取 `v_L = 0`：
`v_0 = 0 − ((1+2−5)·1 + (1+1−3)·2 + (1+0−2)·2) = −(−2 − 2 − 2) = 6 = b`；Eq.(10) 中心
`c_0 = −4 + (11 − 1)/2 = 1`，即 `(a + b)/2 = (−4 + 6)/2 = 1`。因此 `pool` 的輸出幀 `j` 讀輸入幀
`[4j − 4, 4j + 6]`：一個 11 幀的視窗，中心在錨點 `4j` 右邊 `1` 幀，因為 max-pool 沒有左 padding。

Library 在每個 node 上都一致：

```python
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0, "examples")
import torch, torch.fx as fx
from streamization import streamize
from crnn import CRNN
torch.manual_seed(0)
an = streamize(fx.symbolic_trace(CRNN().eval()), torch.randn(1, 1, 256)).analysis.analysis
for n in ("x", "c1", "relu", "c2", "relu_1", "add", "pool"):
    i = an.infos[n]; print(f"{n:7s} S={i.S} a={i.a} b={i.b} rf={i.rf} look={i.lookahead}")
```

```
x       S=1 a=0 b=0 rf=1.0 look=0.0
c1      S=2 a=-2 b=2 rf=5.0 look=2.0
relu    S=2 a=-2 b=2 rf=5.0 look=2.0
c2      S=2 a=-4 b=4 rf=9.0 look=4.0
relu_1  S=2 a=-4 b=4 rf=9.0 look=4.0
add     S=2 a=-4 b=4 rf=9.0 look=4.0
pool    S=4 a=-4 b=6 rf=11.0 look=6.0
```

### 3.3 用 autograd 實證

只取前兩個 conv（`tests/test_analysis.py:133` 的 `conv_stack`）有 `rf = 9, S = 2, P = 4`；autograd 回傳同一個
區間，只是被序列邊界裁掉：

```python
import sys; sys.path.insert(0, "tests")
from test_analysis import empirical_dependencies, Seq
import torch.nn as nn
m = Seq(nn.Conv1d(2, 3, 5, stride=2, padding=2), nn.Conv1d(3, 2, 3, padding=1)).eval()
x = torch.randn(1, 2, 48)
r = streamize(m, x)
print(r.analysis.receptive_field, r.analysis.effective_stride, r.analysis.effective_padding)   # 9.0 2 4
deps = empirical_dependencies(m, x, 2, 2); out = r.analysis.analysis.output_infos[0]
for j in (0, 1, 5, 23):
    print(f"j={j}: autograd [{min(deps[j])}, {max(deps[j])}]  formula [{j*out.S + out.a}, {j*out.S + out.b}]")
```

```
j=0: autograd [0, 4]    formula [-4, 4]
j=1: autograd [0, 6]    formula [-2, 6]
j=5: autograd [6, 14]   formula [6, 14]
j=23: autograd [42, 47] formula [42, 50]
```

在序列內部（`j = 5`）界限是 tight 的；在邊界上公式伸進 padding（`−4`、`50 > 47`），這正是「effective padding」
的意思。`test_empirical_rf_matches_analysis`（`tests/test_analysis.py:163-181`）對八個模型斷言的正是這件事。
Dilation 走 `k_eff`：`dilated` 模型 `Conv1d(k3, d2, p2) → Conv1d(k3, d4, p4)` 有 `k_eff = [5, 9]`、
`rf = 13`、`P = 6`。

### 3.4 外部交叉驗證

`examples/rf_backbones.py` 把參考實作 `google-research/receptive_field`（Distill 表格背後的程式碼）的 TF-slim
backbone 移植成 PyTorch 後 streamize，並把 `rf / S / −a` 與其公布的數字比對 — 8 個全部吻合（README
「Validation」、`model_zoo/rf_backbones.py:41` `RF_REFERENCE`；細節見[第 17 章](ch17_case_study_rf_backbones_zh.md)）。

## 4. 練習

**E1.** 把 CRNN 的 `c1` 改成 `Conv1d(1, 8, 5, stride=2, padding=0)`。用正向規則算 `c1`、`c2`、`pool` 的
`S, a, b`，再用反向遞迴算 `r_0, S_0, P_0`。現在 `pool` 的哪些輸出幀有純 *causal*（因果）的視窗（`b ≤ 0`）？

<details><summary>參考解答</summary>

`c1`：`S=2, a=0, b=4`；`c2`：`S=2, a=−2, b=6`；`pool`：`S=4, a=−2, b=8`。反向：`pool r=2,S=2,P=0`；
`c2 r=4,S=2,P=1`；`c1 r=11,S=4,P=2`。同樣的 `rf = 11` 與 `S = 4`（padding 永遠不改變它們），effective
padding `2 = −a`。沒有任何輸出幀是 causal 的：`b = 8 > 0`，lookahead 從 6 變成 8，因為拿掉左 padding 會把
整個視窗往右推。
</details>

**E2.** `n` 個 `k = 3, s = 1, p = 1` 的 conv 串成一鏈，把 `rf` 與 `lookahead` 寫成 `n` 的函數。用 `n = 2`
對照第 1 章的玩具模型（`rf 5, lookahead 2`）。

<details><summary>參考解答</summary>

`S` 維持 1，每層讓 `b` 加 `(k − 1 − pl)·S = 1`、讓 `a` 減 `pl·S = 1`：`a = −n`、`b = n`、`rf = 2n + 1`、
`lookahead = n`。Eq.(2) 也給 `Σ (3 − 1)·1 + 1 = 2n + 1`。`n = 2`：`rf 5`、`lookahead 2`。
</details>

**E3.** 為什麼 `lookahead = max(b, 0)` 而不是 `b`？舉一個 `b < 0` 的層。

<details><summary>參考解答</summary>

causal conv，例如 `F.pad(x, (k − 1, 0))` 接 `Conv1d(k)`：`pl = k − 1`，所以 `b = (k − 1) − (k − 1) = 0`；
左 padding *多於* `k − 1` 時（`tests/test_window.py:12`，`(3, 1, 2, 1)`）`b = 2 − 2 = 0`、`a = −2` — 再接一個
明確的 crop `x[..., c:]` 就會讓 `b` 變負（`analysis.py:144-147`，第 5 章）。`b` 為負代表輸出 `j` 在輸入 `j·S`
到達 *之前* 就已確定；FIFO 無法「提早」吐出，所以 lookahead 是 0，多出來的幀只是被扣住（`hold` / `drop` state）。
</details>

**E4.** 對 CRNN 的輸出（`fc`，時間在 dim 1）重做依賴檢查。`empirical_dependencies` 在 `j = 3` 回傳什麼？
為什麼它不等於 `[j·S + a, j·S + b]`？

<details><summary>參考解答</summary>

`deps[3] = {0, 1, ..., 18}`：所有直到 `4·3 + 6 = 18` 的輸入幀。下界是 0，因為 GRU 讓 `a = −inf`
（`analysis.py:150-151`）：receptive field 延伸到序列開頭，報表印 `rf = inf`。上界 `18` 就是 `j·S + b`、
`b = 6` — RNN 不改變 `b`。
</details>

## 下一章

[第 4 章 — 多路徑網路與分支對齊](ch04_multipath_alignment_zh.md)：兩條 `(a, b)` 不同的路徑在 `add` 相遇時
會發生什麼事。
