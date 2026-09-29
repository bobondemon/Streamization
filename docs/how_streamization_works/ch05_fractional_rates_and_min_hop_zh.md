# 第 5 章 — 分數幀率與最小 hop

[← 回大綱](table_of_content_zh.md) · English: [ch05_fractional_rates_and_min_hop.md](ch05_fractional_rates_and_min_hop.md) · 下一章：[第 6 章 — Exact FIFO 語意](ch06_exact_fifo_semantics_zh.md)

## 目標

* 把第 3 章的正向規則延伸到 Distill 文章之外的層：transposed convolution（轉置卷積）、nearest upsampling（最近鄰上採樣）、時間軸的 crop（裁切），以及 RNN。
* 理解為什麼 $S$ 是 `Fraction`（分數）、$\mathrm{rate} = 1/S$ 的意義，以及為什麼 **最小 hop** 是所有 $S$ 分子的 $\operatorname{lcm}$。
* 大致知道 transposed conv 串流時要多記住的三件事（`tail` / `drop` / `hold`，常數 $\tau, D, h$），細節留給第 11、13 章。
* 認識 transposed conv 的兩種算法 — overlap-add 與 sub-pixel — 以及為什麼前者串流時要帶部分和、後者只要帶輸入幀。
* 知道分數路徑唯一的注意事項：$[a, b]$ 界限是 superset（超集合）。

先備知識：[第 3 章](ch03_receptive_field_single_path_zh.md)（$S, a, b$ 與正向規則）。不需要第 4 章。

## 1. 觀念

### 1.1 `S` 是分數

第 3 章把 $S$ 定義為「輸出走 1 幀，對應網路輸入走幾幀」。stride 2 的 conv 讓 $S$ 加倍。反過來，stride 3 的 transposed conv 每個輸入幀產生 3 個輸出幀，把 $S$ *除以* 3。經過 `Conv1d(s=2) → ConvTranspose1d(s=3)` 後，輸出走 1 幀只對應輸入的 $2/3$ 幀。因此 repo 把 $S$（以及 $a$、$b$）存成 Python `Fraction`：精確的有理數算術、不四捨五入。

$\mathrm{rate} = 1/S$ 是同一件事的倒數：該 node 每個網路輸入幀吐出幾幀。第 1 章 CRNN 報表的 `rate` 欄是 $1, 1/2, 1/4$；上面的例子會出現 $3/2$（每 2 個輸入幀吐 3 幀）。

### 1.2 Transposed convolution

**它做什麼。** `ConvTranspose1d(k, s, p, op)`（dilation 照第 3 章換成 $k_{\mathrm{eff}} = d (k - 1) + 1$，程式碼裡叫 `k_eff`）是 **overlap-add**（重疊相加）：輸入幀 $i$ 乘上 kernel 後，加到「完整」輸出的位置 $i \cdot s, \dots, i \cdot s + k_{\mathrm{eff}} - 1$。以 $k_{\mathrm{eff}} = 4,\ s = 2$、4 個輸入幀為例：

```
完整輸出的位置     0 1 2 3 4 5 6 7 8 9
輸入幀 0          c c c c
輸入幀 1              c c c c
輸入幀 2                  c c c c
輸入幀 3                      c c c c
```

完整輸出有 $(L - 1) \cdot s + k_{\mathrm{eff}}$ 個位置。最後 offline 輸出再從 **兩端** 各裁掉 $p$ 個位置、右端多保留 $\mathrm{op}$ 個（output padding），所以長度是

$$L_{\mathrm{out}} = (L - 1) \cdot s - 2p + k_{\mathrm{eff}} + \mathrm{op}$$

（streamization 用這條式子檢查 trace 出來的長度，`axis.py:217-218`。）上圖若 $p = 1$，offline 輸出就是位置 $1, \dots, 8$。

**$S, a, b$ 規則。** offline 輸出的第 $m'$ 幀是完整輸出的位置 $m = m' + p$。受輸入幀 $i$ 影響的條件是 $i \cdot s \le m' + p \le i \cdot s + k_{\mathrm{eff}} - 1$，即

$$i \in \left[\, \frac{m' + p - k_{\mathrm{eff}} + 1}{s},\ \ \frac{m' + p}{s} \,\right]$$

若輸入幀 $i$ 讀網路輸入幀 $[\, i \cdot S + a,\ i \cdot S + b \,]$，輸出 $m'$ 就從 $\frac{m' + p - k_{\mathrm{eff}} + 1}{s} \cdot S + a$ 讀到 $\frac{m' + p}{s} \cdot S + b$。整理成 $m' \cdot \frac{S}{s} + \dots$ 的形式，令 $S' = S/s$：

$$S' = \frac{S}{s}, \qquad a' = a + \frac{p - k_{\mathrm{eff}} + 1}{s} \cdot S, \qquad b' = b + \frac{p}{s} \cdot S$$

偏移現在是分數。而且這個區間的端點是 *實數*，但 $i$ 只能是整數，所以真正依賴的幀可能比區間少一些（§1.7）。

**串流時要多記住的東西（預告）。** 對照上圖（$k_{\mathrm{eff}} = 4,\ s = 2,\ p = 1$：完整位置 $0, \dots, 9$，offline 保留 $1, \dots, 8$）：

* **tail**：輸入幀 3 到達時，位置 $0, \dots, 7$ 已經加完所有貢獻，但位置 8、9 還在等輸入幀 4。這 $\tau = \max(k_{\mathrm{eff}} - s, 0) = 2$ 個未完成的位置要帶到下一次呼叫，稱為 `tail` state（$\tau$ 在程式碼裡叫 `tau`）。
* **drop**：offline 丟掉開頭 $p$ 個位置，所以串流版在一開始把最前面 $p$ 個算好的位置丟掉（`drop` state 記得還剩幾個要丟）。
* **hold**：offline 在結尾也丟掉 $D = p + \max(0, s - k_{\mathrm{eff}})$ 個位置 — 右側裁切的 $p$ 個，加上 $k_{\mathrm{eff}} < s$ 時最後一個輸入幀後面那 $s - k_{\mathrm{eff}}$ 個必為 0 的空位（每個輸入幀後面都有這樣的空位，但最後一個不在 offline 輸出裡）。串流結束（`flush`）時，其中 $\tau$ 個還在 tail 裡、另有 $\mathrm{op}$ 個由 output padding 補回；剩下的 $h = \max(0, D - \tau - \mathrm{op})$ 個位置，forward 早就算完了 — 但在 flush 之前它不知道這幾個是不是最後幾個，只能先扣住不吐，這就是 `hold` state。上圖 $D = 1 \le \tau$，不用扣；若 $p = 3$，$D = 3$（位置 7、8、9），flush 時 8、9 在 tail 裡，已算完的位置 7 必須先扣住：$h = 1$。

三個常數整理起來：

$$\tau = \max(k_{\mathrm{eff}} - s,\ 0), \qquad D = p + \max(0,\ s - k_{\mathrm{eff}}), \qquad h = \max(0,\ D - \tau - \mathrm{op})$$

三個 state 的大小怎麼模擬出來在第 11 章 §1.4，產生它們的 graph 程式碼在第 13 章 §1.3；本章接下來只用到上面的 $S, a, b$ 規則。

#### 兩種算法：overlap-add 與 sub-pixel

同一個輸出可以用兩種方式算。兩者數值完全相同，差別在於串流時每次呼叫之間要帶著什麼。取 $k = 4,\ s = 2$（無 dilation、無 padding），把上圖 overlap-add 的前幾個輸出寫開：

```
y0 = x0·w0
y1 = x0·w1
y2 = x0·w2 + x1·w0
y3 = x0·w3 + x1·w1
y4 =         x1·w2 + x2·w0
y5 =         x1·w3 + x2·w1
```

**Overlap-add** 是一列一列、以*輸入*幀為單位讀這張表：$x_0$ 乘上 kernel 落在 $y_0 \dots y_3$，$x_1$ 乘上 kernel 落在 $y_2 \dots y_5$，被兩個輸入幀都碰到的位置就相加。這就是上圖，也是前面那些串流 state 的由來。一個 chunk 結束時，最後 $\tau$ 個位置只拿到部分的和（這裡 $y_4, y_5$ 還在等 $x_2$），所以 state 是輸出的 **部分和** 組成的 tail。這些是還沒算完的輸出端數值；在量化模型裡它們還不能量化，因為部分和不是一個輸出值。

**Sub-pixel**（多相分解，polyphase decomposition，多速率訊號處理的經典手法）則是以*輸出*幀為單位讀同一張表，並注意到偶數輸出只用到 $w_0, w_2$，奇數輸出只用到 $w_1, w_3$：

$$y_{2t} = x_t\, w_0 + x_{t-1}\, w_2, \qquad y_{2t+1} = x_t\, w_1 + x_{t-1}\, w_3$$

每一行都是對*輸入*做一個 2-tap kernel 的一般 stride-1 卷積。換個角度看原因：transposed conv 等於在輸入幀之間插入 $s - 1$ 個零（$x_0, 0, x_1, 0, x_2, \dots$）再做 stride-1 卷積。插入的零永遠對到同一組 tap，所以每個輸出相位只會用到 kernel 的其中一組。做法是：

1. **拆 kernel**：拆成 $s$ 個子 kernel，tap $m$ 分到相位 $r = m \bmod s$、輸入偏移 $\lfloor m/s \rfloor$（有 dilation $d$ 時：相位 $(m d) \bmod s$、偏移 $\lfloor m d / s \rfloor$）。
2. **一個一般的 conv** 一次算出所有相位：輸出 channel 變成 $s \cdot C_{\mathrm{out}}$，每個相位一組。（深度學習的 conv layer 算的是 cross-correlation，所以子 kernel 放進 weight 時是反轉的，例如 $[w_2, w_0]$，運算是一樣的。）
3. **交錯（interleave）**：沿時間交錯各相位，相位 $r$ 的第 $t$ 幀放到輸出位置 $t \cdot s + r$（2D 時每個空間軸各做一次，共 $s_1 s_2$ 個相位，即 "pixel shuffle"）。
4. **裁切**：兩端照 offline transposed conv 的方式裁掉（開頭 $p$ 幀，結尾扣掉 output padding 之外多出來的部分）。

串流時 sub-pixel 改變的是 state。$x_t$ 一到，輸出 $y_{2t}, y_{2t+1}$ 就算完了，不會有算到一半的和。要記住的只有最後 $Q = \lfloor d(k-1)/s \rfloor$ 個**輸入**幀，也就是一般 conv 的 FIFO（第 6 章）。交錯本身沒有 state，它和 nearest upsampling（§1.3）一樣只是改變 rate，輸出幀 $o$ 來自相位的第 $\lfloor o/s \rfloor$ 幀。裁切就是 §1.4 的頭尾裁切。既然是同一個函數，$S$、$a$、$b$、lookahead 與最小 hop 都完全相同。

| | overlap-add | sub-pixel |
|---|---|---|
| 呼叫之間的 state | $\tau$ 個輸出位置的**部分和** | $Q$ 個**輸入**幀，原樣保存 |
| 輸出幀何時算完 | 等後面的 chunk 把它的和補齊 | 對應的輸入幀一到就算完（lookahead 相同） |
| 量化模型中 | 部分和在呼叫之間只能是 float，沒有量化 kernel 能算「conv + 上一次的部分和」 | 一個一般的量化 conv，state 是整數 |
| 每個輸入幀的乘加數 | $k$ | $s \cdot (Q + 1)$ |

最後一列是 sub-pixel 唯一的代價。一個 conv 的所有相位只能共用一個 kernel 長度，所以各相位分到的 tap 數**不一樣**時，較短的要補零 tap。$k = 3,\ s = 2$ 時相位 0 分到 $\{w_0, w_2\}$，相位 1 只有 $\{w_1\}$，於是乘加數是 4 而不是 3。$d$ 與 $s$ 有公因數時，某些相位一個 tap 都沒有，它們的輸出只有 bias。兩者相等的條件恰好是每個相位分到一樣多的 tap：$k$ 是 $s$ 的倍數，且 $d$ 與 $s$ 互質。這也是避免 transposed conv 棋盤狀假影（checkerboard artifacts）的常見建議。

常見說法是 sub-pixel「省掉了乘以插入零的運算」。這只有對照真的插零的天真實作才成立，實際的 transposed conv kernel 不會那樣做。對串流而言，真正重要的差別是 state：一個是輸出的部分和，一個是輸入的幀。這個差別決定了量化模型的 transposed conv 能不能留在整數 kernel 裡。Streamization 對 float 的 transposed conv 用 overlap-add 串流，對量化的則預設用 sub-pixel 形式（`docs/pt2e.md`）。本章其餘內容兩種都適用。

### 1.3 Nearest upsampling

`Upsample(scale_factor=f, mode="nearest")` 把輸入幀 $i$ 重複成輸出幀 $f \cdot i, \dots, f \cdot i + f - 1$，所以輸出 $m$ 讀輸入 $\lfloor m/f \rfloor \in [\, (m - f + 1)/f,\ m/f \,]$：

$$S' = \frac{S}{f}, \qquad a' = a - \frac{f - 1}{f} \cdot S, \qquad b' = b$$

$b$ 不變（輸出 $m$ 永遠不需要 $m/f$ 之後的輸入），而 $a$ 往左移將近一個輸入幀。只接受整數倍率與 `nearest` / `nearest-exact`（`registry/handlers/resample.py:55-67`）；線性插值會被拒絕（`tests/test_upsample.py:19-21`），因為它的輸出依賴相鄰兩個輸入幀、而且權重不是固定的整數視窗。

### 1.4 Crop

時間軸上的 slice 不是視窗，而是延遲或扣住：

* `x[..., c:]`（**CROP_HEAD**）：輸出 $m$ 是輸入 $m + c$，所以 $a' = a + c \cdot S$、$b' = b + c \cdot S$、$S$ 不變。串流版在一開始把前 $c$ 幀 *丟掉*（一個很小的 `drop` state 記得還剩幾幀要丟）。
* `x[..., :-c]`（**CROP_TAIL**）：輸出 $m$ 就是輸入 $m$，$(S, a, b)$ 不變。但串流版在 flush 之前不知道哪些是最後 $c$ 幀，所以永遠 *扣住* 最新的 $c$ 幀（`hold` state），直到 flush 才把它們丟掉。

`x[..., :c]`（固定長度的前綴）與 `x[..., -c:]`（固定長度的後綴）不能串流，會被拒絕（`registry/handlers/shape.py:94-101`）：前者的輸出長度不隨輸入增長，後者要等到序列結束才知道從哪裡開始。

### 1.5 RNN

`nn.RNN / GRU / LSTM`（單向）的輸出依賴 *所有* 過去的輸入：$a = -\infty$、$b$ 不變、$S$ 不變（`analysis.py:150-151`）。$\mathrm{rf}$ 變成 $\infty$，但 lookahead 仍有限；中心沒有定義（第 4 章的 `sync_details` 跳過這種分支）。串流時它的記憶就是 hidden state 本身（GRU 的 `h`，LSTM 的 `h` 與 `c`），大小固定，不隨時間增長。

### 1.6 最小 hop

**hop** 是每次呼叫餵進網路的輸入幀數（第 1 章）。warm-up 結束後（steady state），累積 stride 為 $S$ 的 node 每次呼叫吐出 $\mathrm{hop}/S$ 幀。我們希望 **每個** node 每次吐出的幀數都是固定的整數，這樣每次呼叫的 tensor shape 都一樣。把 $S$ 寫成最簡分數 $\mathrm{num}/\mathrm{den}$：$\mathrm{hop}/S = \mathrm{hop} \cdot \mathrm{den}/\mathrm{num}$ 是整數，若且唯若 $\mathrm{num}$ 整除 $\mathrm{hop}$。所以最小 hop（記作 $H$，程式碼裡的 `min_hop`）是所有 node 的 $S$ 分子的最小公倍數：

$$H = \operatorname{lcm}_{n}\ \mathrm{num}(S_n)$$

（`analysis.py:397-401`）。例子：

* CRNN：$S = 1, 2, 4$ → 分子 $1, 2, 4$ → $H = 4$。
* README 的 `Conv1d(s=2) → ConvTranspose1d(s=3) → Conv1d(s=2)`：$S = 1, 2, 2/3, 4/3$ → 分子 $1, 2, 2, 4$ → $H = 4$；每次呼叫 $4 \to 2 \to 6 \to 3$ 幀（§3.1）。

使用者指定的 `hop` 若不是 `min_hop` 的倍數，只會觸發警告（`analysis.py:411-411`）：結果仍然 exact，只是每次呼叫的 shape 會週期性變化而不是固定（第 6 章）。

### 1.7 注意事項：分數路徑上的界限是 superset

一句話：公式給每個輸出幀的是 **同一種形狀** 的區間，但在分數路徑上，不同輸出幀真正讀的形狀不同，公式只能取它們的聯集，所以可能比實際大。

**例子：`Conv1d(k=2, s=2) → Upsample(2)`。**

* conv 的第 $c$ 幀讀輸入 $2c,\ 2c + 1$：$S = 2$、$a = 0$、$b = 1$。
* upsample 的第 $j$ 幀複製 conv 的第 $\lfloor j/2 \rfloor$ 幀。套 §1.3：$S = 1$、$a = 0 - \frac{1}{2} \cdot 2 = -1$、$b = 1$。

公式說輸出 $j$ 讀 $[\, j - 1,\ j + 1 \,]$，3 幀。實際上：

* $j$ 為偶數：conv 第 $j/2$ 幀，讀 $[\, j,\ j + 1 \,]$。
* $j$ 為奇數：conv 第 $(j - 1)/2$ 幀，讀 $[\, j - 1,\ j \,]$。

真正的依賴只有 2 幀，而且依 $j$ 的奇偶交替偏右或偏左。一組 $(a, b)$ 必須同時涵蓋兩者，只能取聯集 $[\, j - 1,\ j + 1 \,]$。用 autograd 驗證（`empirical_dependencies` 見第 3 章 §2）：

```python
import warnings; warnings.simplefilter("ignore")
import sys, math; sys.path.insert(0, "tests")
import torch, torch.nn as nn
from streamization import streamize
from test_analysis import empirical_dependencies
torch.manual_seed(0)
m = nn.Sequential(nn.Conv1d(2, 2, 2, stride=2), nn.Upsample(scale_factor=2)).eval()
x = torch.randn(1, 2, 32)
o = streamize(m, x).analysis.analysis.output_infos[0]; deps = empirical_dependencies(m, x, 2, 2)
for j in (4, 5, 6, 7):
    print(f"j={j}: formula [{math.ceil(j*o.S + o.a)},{math.floor(j*o.S + o.b)}] autograd {sorted(deps[j])}")
```

```
j=4: formula [3,5] autograd [4, 5]
j=5: formula [4,6] autograd [4, 5]
j=6: formula [5,7] autograd [6, 7]
j=7: formula [6,8] autograd [6, 7]
```

**為什麼整數 stride 不會這樣。** 整數 $S$ 時，輸出每走 1 幀，輸入窗就平移固定的 $S$ 幀，每個輸出幀讀的形狀都一樣，一個 $[a, b]$ 就精確描述它（第 3 章）。穿過 upsample 或 transposed conv 後 $S$ 變成分數（上例的 upsample 本身是 $S = 1/2$：兩個輸出幀對應一個 conv 幀），輸出幀依 $j$ 除以分母的餘數分成幾類，每類讀的形狀不同：upsample 是同一幀複製出的第幾份，transposed conv 是 kernel 的哪幾個 tap 打到哪個輸入幀（§3.3）。一個區間描述不了隨 $j$ 變化的形狀。

**Repo 的保證。** 分數路徑上 $j \cdot S + a$ 不一定是整數，而輸入幀編號只能是整數，所以左端往上取整、右端往下取整。Repo 保證真正的依賴集合包含在

$$[\, \lceil j \cdot S + a \rceil,\ \ \lfloor j \cdot S + b \rfloor \,]$$

之內（`tests/test_analysis.py:173-181`、README「Notes」）；精確的非區間集合在 roadmap 上。

**對串流的影響。** 串流結果不受影響：每個 state（`fifo`、`sync`、`tail` …）的大小都由 $N(T)$ 模擬決定（第 6、11 章），模擬是精確的，不用 $[a, b]$。$[a, b]$ 只用在報表的 `rf` 與 lookahead、第 4 章的中心比較，以及選模擬長度 `T_max`（`analysis.py:383-386`）。所以 superset 的代價只是報表的 `rf` 與 lookahead 可能偏大（保守的上界）：上例報告 lookahead 1 幀，但只有偶數的 $j$ 真的往右看 1 幀。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| `Fraction` 欄位 | `streamization/temporal.py:129-131`、`analysis.py:14` | `S, a, b` |
| `rate` | `streamization/temporal.py:145-147` | `1 / S` |
| convT 參數 | `streamization/temporal.py:40-41`、`registry/handlers/resample.py:13-18` `convt_spec` | `p`、`op`、`k_eff` |
| convT 長度規則 | `streamization/axis.py:217-218` | `(L − 1)·s − 2p + k_eff + op` |
| `tau, D, h` | `streamization/analysis.py:101-105` `_convt_consts` | |
| convT / upsample / crop / RNN 的 `S, a, b` | `streamization/analysis.py:136-151` | |
| upsample 的限制 | `streamization/registry/handlers/resample.py:55-67` `upsample_spec` | 整數 `f`、僅 nearest |
| crop 的分類與限制 | `streamization/registry/handlers/shape.py:90-101`（`_getitem` 內） | `CROP_HEAD` / `CROP_TAIL` |
| `NEG_INF` | `streamization/temporal.py:11` | RNN 的 `a` |
| min hop 與警告 | `streamization/analysis.py:397-404` | 分子的 `lcm`；非倍數 → 警告 |
| 每次呼叫的幀數 | `streamization/analysis.py:404-405` | `hop / S` |
| convT 的 state | `streamization/analysis.py:223-239` | `tail`（tau）、`drop`（p）、`hold`（h）；第 11 章 |
| 測試 | `tests/test_analysis.py:68-74`、`tests/test_upsample.py:24-28`、`tests/test_convtranspose.py:10-11` `GRID`、`:36-41` | |
| zoo | `model_zoo/upsample.py:19-27`（`convt_big_padding`、`convt_k_lt_s`）、`:61-64`、`:80-99` `unet_convt` | |

**Distill 之外的規則。** 第 3 章 `_pass_rf` 的其餘分支，逐一對應 §1.2–1.5（`spec` 是 node 的 `TemporalSpec`：`s`、`p`、`k_eff` 是 transposed conv 的參數，`f` 是 upsample 倍率，`crop` 是裁掉的幀數；`NEG_INF` 是 `−∞`）：

```python
# streamization/analysis.py:136-151
elif k is Kind.CONVT:
    info.S = S / spec.s
    info.a = a + Fraction(spec.p - spec.k_eff + 1, spec.s) * S if a != NEG_INF else NEG_INF
    info.b = b + Fraction(spec.p, spec.s) * S
elif k is Kind.UPSAMPLE:
    info.S = S / spec.f
    info.a = a - Fraction(spec.f - 1, spec.f) * S if a != NEG_INF else NEG_INF
    info.b = b
elif k is Kind.CROP_HEAD:
    info.S = S
    info.a = a + spec.crop * S if a != NEG_INF else NEG_INF
    info.b = b + spec.crop * S
elif k is Kind.CROP_TAIL:
    info.S, info.a, info.b = S, a, b
elif k is Kind.RNN:
    info.S, info.a, info.b = S, NEG_INF, b
```

`Fraction(p, q)` 就是分數 `p/q`，所以 `S / spec.s` 與 `Fraction(...) * S` 都保持精確。

**三個常數**，就是 §1.2 那三條式子：

```python
# streamization/analysis.py:101-105
def _convt_consts(spec: TemporalSpec) -> tuple:
    tau = max(spec.k_eff - spec.s, 0)
    D = spec.p + max(0, spec.s - spec.k_eff)
    h = max(0, D - tau - spec.op)
    return tau, D, h
```

**最小 hop。** `order` 是所有 node 的名稱（拓撲順序），`_lcm` 是兩個整數的最小公倍數；`hop` 是使用者傳給 `streamize` 的值（沒給就用 `min_hop`）：

```python
# streamization/analysis.py:397-404
H = 1
for name in order:
    S = infos[name].S
    if S is not None:
        H = _lcm(H, S.numerator)
if hop is None:
    hop = H
if hop % H != 0:
    import warnings
    warnings.warn(f"hop={hop} is not a multiple of the minimal hop {H}: per-call shapes will not be constant")
```

`Fraction` 永遠以最簡分數儲存，所以 `S.numerator` 就是 §1.6 的 $\mathrm{num}$。

**transposed conv 的測試。** grid 測試用 hop `1, 2, 5, 23` 串流每一組 PyTorch 接受的 `(k, s, p, op, d)`（`output_padding` 必須小於 stride 或 dilation 後的 kernel，否則 PyTorch 本身就拒絕）：

```python
# tests/test_convtranspose.py:10-11
GRID = [(k, s, p, op, d) for k, s, p, op, d in itertools.product([1, 2, 3, 4, 5], [1, 2, 3], [0, 1, 3], [0, 1, 2], [1, 2])
        if op < s and op < d * (k - 1) + 1 or op == 0]
```

## 3. 手算範例

### 3.1 README 的鏈 `Conv1d(k=4, s=2) → ConvTranspose1d(k=3, s=3) → Conv1d(k=2, s=2)`

```python
import warnings; warnings.simplefilter("ignore")
import torch, torch.nn as nn
from streamization import streamize
torch.manual_seed(0)
m = nn.Sequential(nn.Conv1d(2, 2, 4, stride=2), nn.ConvTranspose1d(2, 2, 3, stride=3), nn.Conv1d(2, 2, 2, stride=2)).eval()
r = streamize(m, torch.randn(1, 2, 60)); print(r.analysis)
```

```
node    kind      k s pl pr S   rate a    b    rf      lookahead in/call out/call state_frames keeping_bytes live_bytes
------- --------- - - -- -- --- ---- ---- ---- ------- --------- ------- -------- ------------ ------------- ----------
input_1 pointwise - - -  -  1   1    0    0    1       0         4       4        0            0             -
_0      window    4 2 0  0  2   1/2  0    3    4       3         4       2        2            16            184
_1      convt     3 3 0  -  2/3 3/2  -4/3 3    5.33333 3         2       6        fixed        0             248
_2      window    2 2 0  0  4/3 3/4  -4/3 11/3 6       3.66667   6       3        1            8             208

min hop = 4 frames, hop = 4; S_out = 4/3; receptive field = 6 input frames; lookahead = 3.66667 input frames
keeping buffer = 24 bytes (steady), 32 bytes (max during warm-up)
working buffer = 248 bytes (peak at node 'add_2')
```

（`tests/test_analysis.py:68-74` 用測試的包裝跑同一條鏈，node 名稱不同，數字完全相同。）手算：

* `_0 = Conv1d(k=4, s=2, p=0)`（第 3 章的正向規則）：$S = 2$、$a = 0$、$b = 0 + (4 - 1 - 0) \cdot 1 = 3$。
* `_1 = ConvTranspose1d(k=3, s=3, p=0)`（§1.2）：$S = 2/3$、$a = 0 + \frac{0 - 3 + 1}{3} \cdot 2 = -4/3$、$b = 3 + 0 = 3$；$\mathrm{rf} = 3 + 4/3 + 1 = 16/3 \approx 5.333$。$k = s$：沒有重疊（$\tau = 0$）、沒有裁切（$D = h = 0$），所以 `state_frames = fixed` 而大小是 0 bytes — 一個空的 `tail` state。
* `_2 = Conv1d(k=2, s=2, p=0)`：$S = \frac{2}{3} \cdot 2 = 4/3$、$a = -4/3$、$b = 3 + (2 - 1) \cdot \frac{2}{3} = 11/3$；$\mathrm{rf} = 6$、lookahead $= 11/3 \approx 3.667$。

`rate` 欄是 $1, 1/2, 3/2, 3/4$；$S$ 的分子 $1, 2, 2, 4$ → $H = 4$；每次呼叫 $\frac{4}{1}, \frac{4}{2}, \frac{4}{2/3}, \frac{4}{4/3} = 4, 2, 6, 3$ 幀（`out/call` 欄）。把 transposed conv 換成 `nn.Upsample(scale_factor=3)` 會得到同樣的 $S$ 鏈與 `min_hop == 4`（`tests/test_upsample.py:24-28`）。

### 3.2 各種 transposed conv 的 `tau, D, h`

用 PyTorch 驗證 §1.2 的長度公式，並算出三個常數。`TemporalSpec(Kind.CONVT, ...)` 是分析用的資料結構（第 7 章），這裡只填 `_convt_consts` 會用到的四個欄位：

```python
from streamization.analysis import _convt_consts
from streamization.temporal import TemporalSpec, Kind
for k, s, p, op in [(3, 3, 0, 0), (4, 2, 3, 0), (4, 2, 1, 0), (2, 3, 0, 0), (5, 3, 2, 2)]:
    L = 23; Lout = nn.ConvTranspose1d(1, 1, k, stride=s, padding=p, output_padding=op)(torch.zeros(1, 1, L)).shape[-1]
    print(f"k={k} s={s} p={p} op={op}: L=23 -> {Lout} = {(L-1)*s-2*p+k+op}; tau,D,h = {_convt_consts(TemporalSpec(Kind.CONVT, k_eff=k, s=s, p=p, op=op))}")
```

```
k=3 s=3 p=0 op=0: L=23 -> 69 = 69; tau,D,h = (0, 0, 0)
k=4 s=2 p=3 op=0: L=23 -> 42 = 42; tau,D,h = (2, 3, 1)
k=4 s=2 p=1 op=0: L=23 -> 46 = 46; tau,D,h = (2, 1, 0)
k=2 s=3 p=0 op=0: L=23 -> 68 = 68; tau,D,h = (0, 1, 1)
k=5 s=3 p=2 op=2: L=23 -> 69 = 69; tau,D,h = (2, 2, 0)
```

逐列對照 §1.2：

* 第 1 列 $k = s$：沒有重疊、沒有裁切，三個都是 0。
* 第 3 列就是 §1.2 的圖（$p = 1$）：$\tau = 2$；結尾丟掉 $D = 1$ 個位置，flush 時它還在 tail 裡，所以不用扣（$h = 0$）。
* 第 2 列是圖上的 $p = 3$：結尾丟掉 3 個位置，其中 2 個在 tail 裡，第 3 個 forward 已經算完，必須扣住（$h = 1$）。`tests/test_convtranspose.py:36-41` 斷言的正是 `tail 2, drop 3, hold 1`。
* 第 4 列 $k < s$（`model_zoo/upsample.py:26-27` 的 `convt_k_lt_s`）：沒有重疊（$\tau = 0$），但每個輸入幀後面留下 $s - k = 1$ 個空位；最後一個空位不在 offline 輸出裡，所以 $D = 1$，而 tail 是空的，只能扣住：$h = 1$。
* 第 5 列：$D = 2$ 個結尾位置正好都還在 tail 裡（$\tau = 2$），再加上 $\mathrm{op} = 2$，不用扣。

### 3.3 Superset 界限：autograd 下的 transposed conv 與 upsample

用第 3 章的 `empirical_dependencies` 問 autograd 每個輸出幀真正依賴哪些輸入幀，和公式區間 $[\, \lceil j \cdot S + a \rceil,\ \lfloor j \cdot S + b \rfloor \,]$ 比較：

```python
import sys, math; sys.path.insert(0, "tests")
from test_analysis import empirical_dependencies
x = torch.randn(1, 2, 48)
mt = nn.Sequential(nn.Conv1d(2, 2, 4, stride=2, padding=1), nn.ConvTranspose1d(2, 2, 4, stride=2, padding=1)).eval()
o = streamize(mt, x).analysis.analysis.output_infos[0]; deps = empirical_dependencies(mt, x, 2, 2)
print(o.S, o.a, o.b)
for j in (4, 5, 6, 7):
    print(f"j={j}: formula [{math.ceil(j*o.S + o.a)},{math.floor(j*o.S + o.b)}] autograd {sorted(deps[j])}")
```

```
1 -3 3
j=4: formula [1,7] autograd [1, 2, 3, 4, 5, 6]
j=5: formula [2,8] autograd [3, 4, 5, 6, 7, 8]
j=6: formula [3,9] autograd [3, 4, 5, 6, 7, 8]
j=7: formula [4,10] autograd [5, 6, 7, 8, 9, 10]
```

conv 有 $S = 2,\ a = -1,\ b = 2$，transposed conv 把 $S$ 帶回 1、$a = -3,\ b = 3$：一個 7 幀的區間。但真正的集合依 $j$ 的奇偶在兩個 6 幀視窗之間交替 — 這是 overlap-add「kernel 的哪幾個 tap 打到哪個輸入幀」的模式，區間算術描述不了。Nearest upsampling 更極端：

```python
mu = nn.Sequential(nn.Conv1d(2, 2, 3, stride=3), nn.Upsample(scale_factor=3), nn.Conv1d(2, 2, 2)).eval()
o = streamize(mu, x).analysis.analysis.output_infos[0]; deps = empirical_dependencies(mu, x, 2, 2)
print(o.S, o.a, o.b)
for j in (3, 4, 5, 6):
    print(f"j={j}: formula [{math.ceil(j*o.S + o.a)},{math.floor(j*o.S + o.b)}] autograd {sorted(deps[j])}")
```

```
1 -2 3
j=3: formula [1,6] autograd [3, 4, 5]
j=4: formula [2,7] autograd [3, 4, 5]
j=5: formula [3,8] autograd [3, 4, 5, 6, 7, 8]
j=6: formula [4,9] autograd [6, 7, 8]
```

`Conv1d(k=3, s=3)` 讀互不重疊的 3 幀區塊；upsample 把每個區塊的結果重複三次；最後的 `Conv1d(k=2)` 只在每第三個輸出跨越兩個區塊。區間 $[j - 2,\ j + 3]$ 涵蓋了所有情況，但大多數輸出只用到其中 3 幀。這就是為什麼 `tests/test_analysis.py:174` 只把 `conv_stack, asym_pad, crop, residual` 列為 tight，`convT`、`convT_big_pad`、`upsample`（還有 kernel 有洞的 `dilated`）只檢查 superset。

### 3.4 Crop 與 RNN

先是一個 conv 後面接兩個 crop：

```python
class Crop(nn.Module):
    def __init__(self): super().__init__(); self.c = nn.Conv1d(2, 2, 3, padding=2)
    def forward(self, x): return self.c(x)[..., 2:][..., :-1]
rc = streamize(Crop().eval(), x)
for n, i in rc.analysis.analysis.infos.items():
    if i.S is not None: print(f"{n:10s} {i.spec.kind.value:10s} crop={i.spec.crop} S={i.S} a={i.a} b={i.b}")
print([(s.name, s.role, s.init_frames, s.steady_frames) for s in rc.state_specs])
```

```
x          pointwise  crop=0 S=1 a=0 b=0
c          window     crop=0 S=1 a=-2 b=0
getitem    crop_head  crop=2 S=1 a=0 b=2
getitem_1  crop_tail  crop=1 S=1 a=0 b=2
[('s0_c_fifo', 'fifo', 2, 2), ('s1_getitem_drop', 'drop', 2, 0), ('s2_getitem_1_hold', 'hold', 0, 1)]
```

單獨的 `Conv1d(k=3, p=2)` 是 causal 的：$b = 3 - 1 - 2 = 0$、$a = -2$。丟掉前 2 個輸出幀（`[..., 2:]`）把視窗移到 $[0, 2]$ — 一個 crop 憑空生出 2 幀的 lookahead；`drop` state 一開始要丟 2 幀、丟完就是 0。尾端 crop 不改變 $(S, a, b)$，但多一個永遠扣住 1 幀的 `hold`。

再來是 conv 後面接 GRU：

```python
class ConvGRU(nn.Module):
    def __init__(self):
        super().__init__(); self.c = nn.Conv1d(2, 4, 3, padding=1); self.g = nn.GRU(4, 4, batch_first=True)
    def forward(self, x):
        y, _ = self.g(self.c(x).transpose(1, 2))
        return y
rr = streamize(ConvGRU().eval(), x)
for n in ("c", "transpose", "g", "getitem"):
    i = rr.analysis.analysis.infos[n]; print(f"{n:9s} S={i.S} a={i.a} b={i.b} rf={i.rf} look={i.lookahead}")
print([(s.name, s.role) for s in rr.state_specs])
```

```
c         S=1 a=-1 b=1 rf=3.0 look=1.0
transpose S=1 a=-1 b=1 rf=3.0 look=1.0
g         S=1 a=-inf b=1 rf=inf look=1.0
getitem   S=1 a=-inf b=1 rf=inf look=1.0
[('s0_c_fifo', 'fifo'), ('s1_g_h', 'h')]
```

GRU 讓 $a = -\infty$、$\mathrm{rf} = \infty$，但 lookahead 仍是 conv 帶來的 1 幀；它的記憶就是 hidden state `s1_g_h`。

## 4. 練習

**E1.** 手算 `Conv1d(k=4, s=2, p=1) → ConvTranspose1d(k=4, s=2, p=1)` 的 $S, a, b$，並與 §3.3 比對。$\tau, D, h$ 是多少？transposed conv 會得到哪些 state？

<details><summary>參考解答</summary>

Conv：$S = 2,\ a = -1,\ b = 2$。ConvT：$S = 2/2 = 1$、$a = -1 + \frac{1 - 4 + 1}{2} \cdot 2 = -3$、$b = 2 + \frac{1}{2} \cdot 2 = 3$ — 吻合。$\tau = 4 - 2 = 2$、$D = 1 + 0 = 1$、$h = \max(0, 1 - 2 - 0) = 0$：一個 2 幀的 `tail` 與一個開頭要丟 1 幀的 `drop`，沒有 `hold`（`analysis.py:232-239`）。`streamize(mt, x).state_specs` 印出 `s1__1_tail`（2 幀）與 `s2__1_drop`（一開始 1、之後 0）。
</details>

**E2.** 一個 U-Net：encoder `Conv1d(s=2) → Conv1d(s=2)`，接兩個 `ConvTranspose1d(s=2)` decoder（`model_zoo/upsample.py:80-99` `unet_convt`）。$S$ 鏈是什麼？最小 hop 是多少？為什麼加上 skip connection 不會改變它？

<details><summary>參考解答</summary>

$S = 1, 1, 2, 4, 2, 1, 1$（encoder 加倍兩次，decoder 減半兩次）；分子只有 $1, 2, 4$ → $H = 4$。Skip connection 連接的 tensor 本來就有相同的 $S$（`e2` 與 `d3` 都是 $S = 2$；`e1` 與 `d2` 都是 $S = 1$）— 否則就違反第 4 章的 Eq.(11) — 所以不會出現新的分子；它們只可能增加 `sync` delay line。
</details>

**E3.** 為什麼 `hop` 以 *網路輸入* 幀為單位，即使網路深處的 node 可能跑在 $S = 2/3$？§3.1 裡 `_1` 的 `in/call` 顯示多少？怎麼算的？

<details><summary>參考解答</summary>

每個「每次呼叫的幀數」都是相關 tensor 的 $\mathrm{hop}/S$（`analysis.py:404-405`）：`_1` 的 `in/call` 是它輸入的 $\mathrm{hop}/S = 4/2 = 2$ 幀，`out/call` 是 $4/(2/3) = 6$。所有 node 共用同一個 hop、各自除以自己的 $S$；以網路輸入為單位才能用一個數描述整張圖，而 `min_hop` 正是讓這些商全部是整數的最小值。
</details>

**E4.** 算 `Conv1d(s=3) → Upsample(f=2) → Conv1d(s=5)` 的 `min_hop`。再解釋為什麼 `min_hop` 永遠不會小於 graph 中最大的 *整數* $S$。

<details><summary>參考解答</summary>

$S = 1, 3, 3/2, 15/2$；分子 $1, 3, 3, 15$ → $H = 15$。整數 $S = n$ 的分子就是 $n$，所以 $n \mid H$，也就是 $H \ge n$。分數 node 可能把 $\operatorname{lcm}$ 推得更高（這裡 $15/2$ 貢獻 15），但永遠不會降低它。
</details>

## 下一章

[第 6 章 — Exact FIFO 語意](ch06_exact_fifo_semantics_zh.md)：餵入 $T$ 個輸入幀後一個 node 吐出了幾幀、為什麼前幾次呼叫吐得較少、`flush()` 注入什麼，以及 steady-state 定理。
