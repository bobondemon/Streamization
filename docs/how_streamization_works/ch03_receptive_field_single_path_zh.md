# 第 3 章 — 單一路徑網路的 receptive field

[← 回大綱](table_of_content_zh.md) · English: [ch03_receptive_field_single_path.md](ch03_receptive_field_single_path.md) · 下一章：[第 4 章 — 多路徑網路與分支對齊](ch04_multipath_alignment_zh.md)

## 目標

* 理解串流為什麼需要 receptive field（感受野）：它決定要保留多少過去的幀、要等多少未來的幀。
* 掌握 Distill 文章（Araujo et al. 2019）對一串層（chain）的 receptive field 算術：大小的遞迴式與封閉式、區間 $[u_0, v_0]$、effective stride / padding（有效步幅 / 有效填充）、centre（中心）、dilation（膨脹）。
* 對應到本 repo 的詞彙：累積 stride $S$、偏移 $a, b$、$\mathrm{rf} = b - a + 1$、$\mathrm{lookahead} = \max(b, 0)$，並看出 repo 的 *正向* 規則和文章的 *反向* 遞迴式算的是同一個東西。
* 手算重推 CRNN 報表的 `S, a, b` 三欄，並用 autograd 驗證。

先備知識：[第 1 章](ch01_overview_zh.md)（CRNN 報表裡的 `S`、`a`、`b`、`rf`、`lookahead` 欄）。這章不需要第 2 章。

## 1. 觀念

**為什麼串流需要這個。** 串流時每吐出一個輸出幀，都必須先確定它用到的輸入幀都已經到了、而且還留在記憶體裡。所以對每個輸出幀要知道兩件事：它 *最早* 用到哪一個輸入幀（決定要保留多少過去的幀），以及 *最晚* 用到哪一個（決定要等多少未來的幀）。這兩個端點圍出的區間就是 receptive field。

最簡單的例子是一個 $k = 3$、stride 1、padding 1 的 conv：輸出幀 $j$ 讀輸入幀 $j - 1, j, j + 1$，要保留 1 幀過去、等 1 幀未來。疊兩層，輸出幀 $j$ 讀第一層的 $j - 1, \dots, j + 1$，而它們各自又讀輸入的前後一幀，合起來是 $j - 2, \dots, j + 2$：

```
輸入幀      j−2  j−1   j   j+1  j+2
              \   |   /|\   |   /
第一層輸出      j−1    j    j+1
                  \    |    /
第二層輸出             j
```

5 幀的區間、2 幀的未來 — 就是第 1 章小模型報表的 `rf 5`、`lookahead 2`。本章把這個推理寫成一般公式：先用 Distill 文章的記號處理任意一串層（§1.1–1.5），再換成本 repo 的三個數字 $S, a, b$（§1.6）。

### 1.1 設定與記號（Distill）

單一路徑網路是 $L$ 層串成的鏈。第 $l$ 層有 kernel 大小 $k_l$、stride $s_l$、左 padding $p_l$；其輸入 feature map 為 $f_{l-1}$、輸出為 $f_l$（$f_0$ = 網路輸入，$f_L$ = 輸出）。索引都從 0 起算、指向 *沒有補 padding* 的 feature map，所以負的索引代表「落在左 padding 裡」。

一切都從一個事實推出：**第 $l$ 層的輸出元素 $u$ 讀 $f_{l-1}$ 的第 $u \cdot s_l - p_l$ 到第 $u \cdot s_l - p_l + k_l - 1$ 個元素**（視窗從 $u \cdot s_l$ 開始、往左移 $p_l$，寬 $k_l$）。

右 padding $q_l$ 不會出現在任何公式裡：它只決定序列 *結尾* 多吐幾個輸出，不改變某個輸出讀的是 *哪些* 輸入。

一個輸出元素的 **receptive field** 是所有能影響它的輸入元素集合。在鏈狀結構裡它永遠是連續區間，所以兩個數字就能描述：大小 $r_0$ 與位置。

### 1.2 大小：遞迴式與封閉式

若我們關心 $f_l$ 的 $r_l$ 個連續元素 $u, \dots, u + r_l - 1$，由上面的事實，它們在 $f_{l-1}$ 裡從 $u \cdot s_l - p_l$ 讀到 $(u + r_l - 1) \cdot s_l - p_l + k_l - 1$，共 $s_l (r_l - 1) + k_l$ 個元素。從輸出的一個元素（$r_L = 1$）開始 **反向** 走到輸入：

$$r_{l-1} = s_l \cdot r_l + (k_l - s_l) \tag{1}$$

把遞迴展開得到封閉式：

$$r_0 = \sum_{l=1}^{L} (k_l - 1) \prod_{i=1}^{l-1} s_i + 1 \tag{2}$$

直觀的讀法：第 $l$ 層的 kernel 比單一元素多涵蓋 $k_l - 1$ 個 $f_{l-1}$ 元素，而 $f_{l-1}$ 上相鄰兩個元素在輸入上相距 $\prod_{i=1}^{l-1} s_i$ 幀；每層貢獻一項，最後加上 1（中心那一幀）。兩層 $k = 3,\ s = 1$ 的例子：$r_0 = 2 \cdot 1 + 2 \cdot 1 + 1 = 5$。

Padding **不** 出現：它改變的是讀 *哪些* 輸入元素，而非讀幾個。Dilation 則有影響：膨脹率 $\alpha$ 的 kernel 涵蓋 $\alpha (k - 1) + 1$ 個元素，所以把所有 $k_l$ 換成它即可（本 repo 叫它 `k_eff`）。

### 1.3 位置：區間 `[u, v]`

設第 $L$ 層輸出中我們關心的元素索引為 $u_L, \dots, v_L$（單一元素即 $u_L = v_L$）。反向走時，$u_l$ 的視窗左端與 $v_l$ 的視窗右端就是 §1.1 那個事實的兩端：

$$u_{l-1} = -p_l + u_l \cdot s_l \tag{3}$$

$$v_{l-1} = -p_l + v_l \cdot s_l + k_l - 1 \tag{4}$$

同樣展開，得到封閉式：

$$u_0 = u_L \prod_{i=1}^{L} s_i - \sum_{l=1}^{L} p_l \prod_{i=1}^{l-1} s_i \tag{5}$$

$$v_0 = v_L \prod_{i=1}^{L} s_i - \sum_{l=1}^{L} (1 + p_l - k_l) \prod_{i=1}^{l-1} s_i \tag{6}$$

而 $r_0 = v_0 - u_0 + 1$ 就回到 Eq.(2)。兩層 $k = 3,\ s = 1,\ p = 1$ 的例子，取 $u_L = v_L = j$：$u_0 = j - (1 + 1) = j - 2$、$v_0 = j - \big((1 + 1 - 3) + (1 + 1 - 3)\big) = j + 2$，正是開頭圖上的區間。

### 1.4 Effective stride、effective padding、centre

Eq.(5) 裡的兩個量值得取名。定義 **effective stride** $S_l$ 與 **effective padding** $P_l$：

$$S_l = \prod_{i=l+1}^{L} s_i, \qquad P_l = \sum_{m=l+1}^{L} p_m \prod_{i=l+1}^{m-1} s_i$$

$S_l$ 是輸出走一步對應 $f_l$ 走幾個元素；$P_l$ 是所有 padding 換算成 $f_l$ 的元素數後的總和。那麼單一輸出元素的 Eq.(5) 變成

$$u_0 = -P_0 + u_L \cdot S_0 \tag{7}$$

讀法：輸出元素 $u_L$ 的 receptive field 從輸入的 $u_L \cdot S_0$ 往左 $P_0$ 幀開始。兩者都滿足反向遞迴（起點 $S_L = 1$、$P_L = 0$）：

$$S_{l-1} = s_l \cdot S_l \tag{8}$$

$$P_{l-1} = s_l \cdot P_l + p_l \tag{9}$$

輸出元素 $u_L$ 的 receptive field 中心是左端加上半個寬度：

$$c_0 = u_L \cdot S_0 - P_0 + \frac{r_0 - 1}{2} \tag{10}$$

所以相鄰輸出元素的 receptive field 中心相距 $S_0$。在慣用的 $p_l = (k_l - 1)/2$（`"same"` padding）下，把它代入 $P_0$ 的定義正好得到 $P_0 = (r_0 - 1)/2$（與 Eq.(2) 逐項相同），所以 $c_0 = u_L \cdot S_0$：中心落在 $0, S_0, 2 S_0, \dots$。

### 1.5 文章的表格，以及理論與實際的差別

文章把這些公式套用到標準影像 backbone，列出（rf / effective stride / effective padding），例如 AlexNet-v2 195 / 32 / 64、VGG-16 212 / 32 / 90、ResNet-v1-50 483 / 32 / 239、ResNet-v1-101 1027 / 32 / 511。本 repo 會在第 17 章用自己的分析重現這些數字。

要注意這些是 *理論* receptive field，它高估了 *有效*（effective）receptive field（Luo et al.）：輸入對輸出的影響力往視窗邊緣大致呈高斯狀衰減。但串流需要的正是理論值 — buffer 必須保留每一個 *可能* 有影響的幀，否則結果就不 exact。文章的延伸部分（upsampling 等非整數 stride 的層）對應到本 repo 的第 5 章。

### 1.6 本 repo 的詞彙：`S, a, b`

Repo 給每個 node 一個累積 stride $S$ 與兩個偏移 $a \le b$，定義為：該 node 的輸出幀 $j$ 讀取網路輸入幀

$$[\, j \cdot S + a,\ \ j \cdot S + b \,]$$

**錨點 $j \cdot S$。** 輸出每走 1 幀、輸入走 $S$ 幀，所以輸出幀 $j$ 在時間上對應輸入幀 $j \cdot S$，稱為它的 *錨點*。$a$ 與 $b$ 是相對錨點的偏移：視窗從錨點往前 $-a$ 幀開始、到錨點往後 $b$ 幀結束。開頭的兩層例子是 $S = 1,\ a = -2,\ b = 2$。由此得到報表的另外兩欄：

* $\mathrm{rf} = b - a + 1$：視窗的幀數。
* $\mathrm{lookahead} = \max(b, 0)$：要算出輸出 $j$，輸入必須到達 $j \cdot S + b$，也就是比錨點多等 $b$ 幀。$b$ 可以是負的（輸出只依賴錨點 *之前* 的輸入，練習 E3），那時完全不必等，所以取 0。

遞迴網路（GRU、LSTM）的輸出依賴 *整段* 過去，所以它讓 $a = -\infty$、$\mathrm{rf} = \infty$（第 5 章；練習 E4）；$b$ 則不受影響。

與 Distill 的對應是精確的：

| repo | Distill |
|---|---|
| $S$ | effective stride $S_0$（Eq. 7–8） |
| $-a$ | effective padding $P_0$（Eq. 7, 9） |
| $\mathrm{rf} = b - a + 1$ | $r_0$（Eq. 2） |
| $j \cdot S + a$、$j \cdot S + b$ | $u_L = v_L = j$ 時的 $u_0$、$v_0$（Eq. 5–6） |
| $(a + b)/2$ | $j = 0$ 的 centre $c_0$（Eq. 10） |
| $\mathrm{lookahead} = \max(b, 0)$ | 視窗在錨點 $j \cdot S$ *之後* 延伸多遠 — 文章裡沒有 |

**正向規則。** Distill 從輸出 **反向** 走到輸入（Eq. 1、3–4、8–9 都是 $l \to l - 1$）。Repo 則依拓撲順序 **正向** 走：從網路輸入出發，把 $(S, a, b)$ 一層一層往下帶。選正向的理由是：一個 graph 可能有很多輸出，但只有一個帶時間軸的輸入，所以正向走一次就能算出 *每個* node 的值，反向則要對每個輸出各走一次。起點是網路輸入本身：它的輸出幀 $j$ 就是輸入幀 $j$，所以

$$S = 1, \qquad a = b = 0$$

**一個 window 層怎麼改變 $(S, a, b)$。** 假設某個 node 已經有 $(S, a, b)$，也就是它的輸出幀 $i$ 讀網路輸入幀 $[\, i \cdot S + a,\ i \cdot S + b \,]$。後面接一個 window 層：kernel $k$（有 dilation 時換成 `k_eff`，§1.2）、stride $s$、左 padding $p$（程式碼裡叫 `pl`）。由 §1.1 的事實，新的輸出幀 $j$ 讀這個 node 的幀

$$i = j \cdot s - p,\ \ \dots,\ \ j \cdot s - p + k - 1$$

把最左的 $i$ 代入 $i \cdot S + a$、最右的 $i$ 代入 $i \cdot S + b$，就得到它讀的網路輸入幀的兩端；再整理成「$j \cdot$ 新 stride $+$ 偏移」的形式：

$$\begin{aligned} (j s - p) \cdot S + a &= j \cdot (S s) + (a - p S) \\ (j s - p + k - 1) \cdot S + b &= j \cdot (S s) + \big(b + (k - 1 - p) S\big) \end{aligned}$$

對照定義 $[\, j \cdot S' + a',\ j \cdot S' + b' \,]$，就讀出正向規則（右邊的 $S$ 都是 *更新前* 的值）：

$$S' = S \cdot s, \qquad a' = a - p \cdot S, \qquad b' = b + (k - 1 - p) \cdot S$$

**每一項的意思。** 三條式子都在做同一件事：把這一層的量（以這一層的輸入幀為單位）乘上 $S$，換算成網路輸入幀。

* $S' = S \cdot s$：這一層每走一步跳 $s$ 幀，而這一層的每一幀又等於 $S$ 個網路輸入幀。
* $a' = a - p \cdot S$：左 padding 讓視窗往錨點左邊多伸 $p$ 幀，也就是 $p \cdot S$ 個網路輸入幀。
* $b' = b + (k - 1 - p) \cdot S$：視窗從左端往右寬 $k - 1$ 幀，扣掉 padding 往左移的 $p$ 幀，右端比錨點多出 $k - 1 - p$ 幀。所以只補左邊 $p = k - 1$ 的層不增加 lookahead；對稱 padding $p = (k - 1)/2$ 則增加 $\frac{k - 1}{2} \cdot S$。
* 兩式相減得 $\mathrm{rf}' = \mathrm{rf} + (k - 1) \cdot S$：padding 不影響大小，和 §1.2 一致。

**和反向遞迴一致。** 正向走到第 $l$ 層時，目前的 $S$ 正好是 $\prod_{i=1}^{l-1} s_i$，所以（把 $k$、$p$ 寫回第 $l$ 層的 $k_l$、$p_l$）：

* $-a$ 每層加上 $p_l \prod_{i<l} s_i$ — 加完就是 Eq.(5) 的 $\sum_l p_l \prod_{i<l} s_i = P_0$。Eq.(9) 從輸出端用「乘以 $s_l$ 再加 $p_l$」累加的是同一個和，只是順序相反（就像用 Horner 法算多項式）。
* $\mathrm{rf}$ 每層加上 $(k_l - 1) \prod_{i<l} s_i$ — 正是 Eq.(2) 的第 $l$ 項。
* $b$ 每層加上 $(k_l - 1 - p_l) \prod_{i<l} s_i$ — 加完就是 Eq.(6) 的 $v_0$（取 $v_L = 0$）。

`relu` 這種逐幀的層（pointwise）不讀相鄰幀，直接沿用輸入的 $(S, a, b)$。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| `S, a, b` 欄位 | `streamization/temporal.py:131-133` `NodeInfo.S/a/b` | `Fraction`（第 5 章會出現分數 `S`）；RNN 的 `a = −inf` |
| `rf`、`lookahead` | `streamization/temporal.py:151-161` | `b − a + 1`（`a = −inf` 時為 `inf`）；`max(b, 0)` |
| `k_eff`（dilation） | `streamization/registry/handlers/window.py:15-20` `window_spec` | `k_eff = d·(k − 1) + 1` |
| 從 conv 讀出 `k, s, d, pl` | `streamization/registry/handlers/window.py:33-45`（`_conv_module` 內） | 取時間軸那一項；`"same"` 的拆法 |
| 輸入 node | `streamization/analysis.py:114-116` | `S = 1, a = b = 0` |
| pointwise / layout | `streamization/analysis.py:131-132` | 沿用 `(S, a, b)` |
| **window 規則** | `streamization/analysis.py:133-136` | §1.6 的正向規則 |
| 輸出摘要 | `streamization/analysis.py:44-54` | 輸出 node 的 `S_out`、`receptive_field`、`lookahead` |
| 報表中的 Distill 名稱 | `streamization/report.py:121-136` `receptive_field / effective_stride / effective_padding` | `rf`、`S`、`−a` |
| 實證檢查 | `tests/test_analysis.py:119-129` `empirical_dependencies` | autograd 給出真正的依賴集合 |
| tight 與 superset | `tests/test_analysis.py:163-181` | 整數 stride 路徑上是 tight 的 |
| 外部參考 | `examples/rf_backbones.py`、`model_zoo/rf_backbones.py:42-51` `RF_REFERENCE` | 8 / 8 吻合，第 17 章 |

**一個 conv 的 `k, s, pl` 從哪來。** 分析開始前，registry 為每個 node 讀出它沿時間軸的參數（第 9 章）。對 `nn.Conv1d` / `Conv2d`：

```python
# streamization/registry/handlers/window.py:33-45
k = m.kernel_size[ki]
s = m.stride[ki]
d = m.dilation[ki]
if isinstance(m.padding, str):
    if m.padding == "valid":
        pl = pr = 0
    else:  # same
        if s != 1:
            raise ctx.err("padding='same' with stride != 1")
        total = d * (k - 1)
        pl, pr = total // 2, total - total // 2
else:
    pl = pr = m.padding[ki]
```

`m` 是 conv module；`ki` 是時間軸在 kernel 參數裡的位置（1-D 永遠是 0，2-D 則挑出 H 或 W 那一項）。數字 padding 兩端相同（`pl = pr`）；`"same"` 把總量 `d·(k − 1)` 拆成左 `total // 2`、右其餘。這些值再和 dilation 一起放進 node 的 `TemporalSpec`（第 7 章），`k_eff` 就在這裡算出來：

```python
# streamization/registry/handlers/window.py:15-20
def window_spec(ctx, t, k, s, d, pl, pr, pad_value, ki, recipe_args) -> TemporalSpec:
    spec = TemporalSpec(Kind.WINDOW, time_dim=t, k_eff=d * (k - 1) + 1, s=s, pl=pl, pr=pr,
                        pad_value=pad_value, kernel_index=ki, out_time_dim=ctx.out_time_dim, recipe_args=recipe_args)
    spec.extra["k"] = k
    spec.extra["d"] = d
    return spec
```

本章只用到其中的 `k_eff`、`s`、`pl`；其他欄位在後面的章節才會用到。

**正向規則的程式碼。** `_pass_rf` 依拓撲順序對每個 node 呼叫一次。和本章有關的只有三個分支：

```python
# streamization/analysis.py:114-116, 131-136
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

* `info` 是這個 node 的 `NodeInfo`（結果寫在 `info.S / a / b`），`spec` 是上面那個 `TemporalSpec`，`S, a, b` 是它輸入 node 的值。
* 第一個分支是網路輸入（placeholder）：`S = 1, a = b = 0`。
* `k` 在這裡是 node 的類別 `Kind`（不是 kernel）：`POINTWISE`（逐幀，如 `relu`）與 `LAYOUT`（只搬動維度，如 `transpose`）沿用輸入的值；`WINDOW`（conv、pool、pad）就是 §1.6 的三行公式。完整的 `Kind` 列表在第 7 章。
* `NEG_INF` 是 RNN 留下的 `a = −∞`（§1.6）：它往下游傳時保持 `−∞`。
* 用 `Fraction` 而不是 `int`，是因為第 5 章的 transposed conv / upsample 會讓 `S` 變成分數。

`rf` 與 `lookahead` 是 `NodeInfo` 上由 `a, b` 算出的屬性：

```python
# streamization/temporal.py:151-161
@property
def rf(self) -> Optional[float]:
    if self.a is None or self.b is None:
        return None
    if self.a == NEG_INF:
        return float("inf")
    return float(self.b - self.a + 1)

@property
def lookahead(self) -> Optional[float]:
    return None if self.b is None else max(float(self.b), 0.0)
```

報表則以 Distill 的名稱曝露輸出 node 的值（`S_out` 是輸出 node 的 `S`，`output_infos` 是帶時間軸的輸出 node 列表）：

```python
# streamization/report.py:125-136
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

**實證檢查。** 公式對不對，可以直接問 autograd：對每個輸出幀求它對輸入的梯度，梯度非零的輸入幀就是它真正依賴的幀。

```python
# tests/test_analysis.py:119-129
def empirical_dependencies(m, x, time_dim, out_time_dim):
    """For each output frame j, the set of input frames it depends on (via autograd)."""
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

`y.narrow(out_time_dim, j, 1).sum()` 是輸出第 `j` 幀（所有 channel 加總）；`mask` 那一行把梯度的時間維搬到最前面、其他維攤平加總，得到「每個輸入幀有沒有影響」。

## 3. 手算範例：CRNN 鏈 `x → c1 → relu → c2 → relu_1 → add → pool`

主路徑上的層是 `c1 = (k=5, s=2, pl=2)`、`c2 = (k=3, s=1, pl=1)`、`pool = (k=2, s=2, pl=0)`；ReLU 與（暫時）`add` 都沿用其輸入的 $(S, a, b)$ — 第 4 章會解釋為何 `add` 可以這樣。

### 3.1 正向規則（`_pass_rf` 做的事）

```python
from fractions import Fraction as Fr
layers = [("c1", 5, 2, 2), ("c2", 3, 1, 1), ("pool", 2, 2, 0)]     # (name, k, s, pl)
S, a, b = Fr(1), Fr(0), Fr(0)
print(f"{'x':5s} S={S}  a={a}  b={b}  rf={b - a + 1}  lookahead={max(b, 0)}")
for name, k, s, pl in layers:
    S, a, b = S * s, a - pl * S, b + (k - 1 - pl) * S      # 右邊用的都是更新前的 S
    print(f"{name:5s} S={S}  a={a}  b={b}  rf={b - a + 1}  lookahead={max(b, 0)}")
```

```
x     S=1  a=0  b=0  rf=1  lookahead=0
c1    S=2  a=-2  b=2  rf=5  lookahead=2
c2    S=2  a=-4  b=4  rf=9  lookahead=4
pool  S=4  a=-4  b=6  rf=11  lookahead=6
```

逐步套 §1.6 的三條式子：

$$\begin{array}{llll} \texttt{c1}: & S = 1 \cdot 2 = 2, & a = 0 - 2 \cdot 1 = -2, & b = 0 + (5 - 1 - 2) \cdot 1 = 2 \\ \texttt{c2}: & S = 2 \cdot 1 = 2, & a = -2 - 1 \cdot 2 = -4, & b = 2 + (3 - 1 - 1) \cdot 2 = 4 \\ \texttt{pool}: & S = 2 \cdot 2 = 4, & a = -4 - 0 \cdot 2 = -4, & b = 4 + (2 - 1 - 0) \cdot 2 = 6 \end{array}$$

這正是 `examples/output/crnn/report.txt:3-9` 的 `S, a, b, rf, lookahead` 欄（`relu`、`relu_1`、`add` 重複其輸入那一列）。注意 `c2` 的 $k = 3$ 對 $b$ 的貢獻是 $1 \cdot 2 = 2$ 幀而不是 1 幀：`c2` 之前已經有 stride 2，它的一幀等於輸入的 2 幀。

### 3.2 同一條鏈上的 Distill 反向遞迴

從 `pool` 的輸出開始，$r = 1,\ S = 1,\ P = 0$，逐層反向套 Eq. (1)、(8)、(9)：

```python
r, S, P = 1, 1, 0
for name, k, s, pl in reversed(layers):
    r, S, P = s * r + (k - s), s * S, s * P + pl
    print(f"{name:5s} r={r}  S={S}  P={P}")
```

```
pool  r=2  S=2  P=0
c2    r=4  S=2  P=1
c1    r=11  S=4  P=4
```

所以 $r_0 = 11$、$S_0 = 4$、$P_0 = 4$ — 就是 repo 的 $\mathrm{rf} = 11$、$S = 4$、$-a = 4$。封閉式也一致：

$$\begin{aligned} r_0 &= (5 - 1) \cdot 1 + (3 - 1) \cdot 2 + (2 - 1) \cdot 2 + 1 = 4 + 4 + 2 + 1 = 11 && \text{Eq.(2)} \\ u_0 &= 0 - (2 \cdot 1 + 1 \cdot 2 + 0 \cdot 2) = -4 = a && \text{Eq.(5)},\ u_L = 0 \\ v_0 &= 0 - \big((1 + 2 - 5) \cdot 1 + (1 + 1 - 3) \cdot 2 + (1 + 0 - 2) \cdot 2\big) = -(-2 - 2 - 2) = 6 = b && \text{Eq.(6)},\ v_L = 0 \\ c_0 &= -4 + (11 - 1)/2 = 1 = (a + b)/2 && \text{Eq.(10)} \end{aligned}$$

因此 `pool` 的輸出幀 $j$ 讀輸入幀 $[4j - 4,\ 4j + 6]$：一個 11 幀的視窗，中心在錨點 $4j$ 右邊 1 幀 — 因為 max-pool 沒有左 padding，視窗偏向未來。

Library 在每個 node 上都得到相同的數字。`streamize` 回傳 `StreamizeResult`；它的 `.analysis` 是報表物件（`Report`），報表的 `.analysis` 才是分析結果（`Analysis`），其中 `infos[node 名稱]` 是每個 node 的 `NodeInfo`（第 7 章）：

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

（`rf` 與 `lookahead` 印成 float，是因為 `rf` 可能是 `inf`。）

### 3.3 用 autograd 實證

只取前兩個 conv（`tests/test_analysis.py:133` 的 `conv_stack`）有 $\mathrm{rf} = 9,\ S = 2,\ P = 4$；autograd 回傳同一個區間，只是被序列邊界裁掉：

```python
import sys; sys.path.insert(0, "tests")
from test_analysis import empirical_dependencies
import torch.nn as nn
torch.manual_seed(0)
m = nn.Sequential(nn.Conv1d(2, 3, 5, stride=2, padding=2), nn.Conv1d(3, 2, 3, padding=1)).eval()
x = torch.randn(1, 2, 48)
r = streamize(m, x)
print(r.analysis.receptive_field, r.analysis.effective_stride, r.analysis.effective_padding)
deps = empirical_dependencies(m, x, 2, 2); out = r.analysis.analysis.output_infos[0]
for j in (0, 1, 5, 23):
    print(f"j={j:2d}: autograd [{min(deps[j])}, {max(deps[j])}]   formula [{j*out.S + out.a}, {j*out.S + out.b}]")
```

```
9.0 2 4
j= 0: autograd [0, 4]   formula [-4, 4]
j= 1: autograd [0, 6]   formula [-2, 6]
j= 5: autograd [6, 14]   formula [6, 14]
j=23: autograd [42, 47]   formula [42, 50]
```

在序列內部（$j = 5$）兩者完全相同（tight）；在邊界上公式伸進 padding（$-4$、$50 > 47$），這正是「effective padding」的意思 — 那些位置在 offline 推論時是補出來的 0，不是真的輸入幀。`test_empirical_rf_matches_analysis`（`tests/test_analysis.py:163-181`）對八個模型斷言的正是這件事。Dilation 走 `k_eff`：`Conv1d(k=3, d=2, p=2) → Conv1d(k=3, d=4, p=4)` 的 `k_eff` 是 5 與 9，$\mathrm{rf} = 13$、$P = 6$。

### 3.4 外部交叉驗證

`examples/rf_backbones.py` 把參考實作 `google-research/receptive_field`（Distill 表格背後的程式碼）的 TF-slim backbone 移植成 PyTorch 後 streamize，並把 `rf / S / −a` 與其公布的數字比對 — 8 個全部吻合（README「Validation」、`model_zoo/rf_backbones.py:42-51` `RF_REFERENCE`；細節見[第 17 章](ch17_case_study_rf_backbones_zh.md)）。

## 4. 練習

**E1.** 把 CRNN 的 `c1` 改成 `Conv1d(1, 8, 5, stride=2, padding=0)`。用正向規則算 `c1`、`c2`、`pool` 的 $S, a, b$，再用反向遞迴算 $r_0, S_0, P_0$。現在 `pool` 的哪些輸出幀有純 *causal*（因果）的視窗（$b \le 0$）？

<details><summary>參考解答</summary>

`c1`：$S = 2,\ a = 0,\ b = 4$；`c2`：$S = 2,\ a = -2,\ b = 6$；`pool`：$S = 4,\ a = -2,\ b = 8$。反向：`pool` $r = 2,\ S = 2,\ P = 0$；`c2` $r = 4,\ S = 2,\ P = 1$；`c1` $r = 11,\ S = 4,\ P = 2$。同樣的 $\mathrm{rf} = 11$ 與 $S = 4$（padding 永遠不改變它們），effective padding $2 = -a$。沒有任何輸出幀是 causal 的：$b = 8 > 0$，lookahead 從 6 變成 8，因為拿掉左 padding 會把整個視窗往右推。
</details>

**E2.** $n$ 個 $k = 3,\ s = 1,\ p = 1$ 的 conv 串成一鏈，把 $\mathrm{rf}$ 與 $\mathrm{lookahead}$ 寫成 $n$ 的函數。用 $n = 2$ 對照第 1 章的小模型（`rf 5, lookahead 2`）。

<details><summary>參考解答</summary>

$S$ 維持 1，每層讓 $b$ 加 $(k - 1 - p) \cdot S = 1$、讓 $a$ 減 $p \cdot S = 1$：$a = -n$、$b = n$、$\mathrm{rf} = 2n + 1$、$\mathrm{lookahead} = n$。Eq.(2) 也給 $\sum_{l=1}^{n} (3 - 1) \cdot 1 + 1 = 2n + 1$。$n = 2$：`rf 5`、`lookahead 2`（也就是本章開頭的圖）。
</details>

**E3.** 為什麼 $\mathrm{lookahead} = \max(b, 0)$ 而不是 $b$？舉一個 $b < 0$ 的層，並用串流版本觀察它的行為。

<details><summary>參考解答</summary>

lookahead 的意思是「要算出輸出 $j$，比錨點 $j \cdot S$ 多等幾幀輸入」。$b < 0$ 表示輸出 $j$ 在錨點之前就已經確定，不需要等，所以是 0 而不是負數。最簡單的例子是純延遲 `F.pad(x, (2, 0))`：輸出幀 $j$ 就是輸入幀 $j - 2$（前兩幀是補的 0），$a = b = -2$：

```python
import torch.nn.functional as F
class Delay(nn.Module):
    def forward(self, x):
        return F.pad(x, (2, 0))
r = streamize(Delay(), torch.randn(1, 1, 20)); o = r.analysis.analysis.output_infos[0]
print(o.a, o.b, o.lookahead)
st = r.init_state(); outs = []
for t in range(4):
    y, *st = r.forward_gm(torch.randn(1, 1, 1), *st); outs.append(y.shape[-1])
print(outs)
```

```
-2 -2 0.0
[3, 1, 1, 1]
```

一幀一幀餵：第一次呼叫就吐出 3 幀（兩個補的 0，加上剛到的那一幀），之後每次 1 幀 — 輸出比錨點提早出現，完全不必等。另一個常見來源是左 padding 比 $k - 1$ 還多的 conv：由正向規則，$p > k - 1$ 時 $b = (k - 1 - p) \cdot S < 0$。
</details>

**E4.** 對 CRNN 的輸出（`fc`，時間在 dim 1）用 64 幀的輸入重做依賴檢查。`empirical_dependencies` 在 $j = 3$ 回傳什麼？為什麼它不等於 $[\, j \cdot S + a,\ j \cdot S + b \,]$？

<details><summary>參考解答</summary>

`deps[3] = {0, 1, ..., 18}`：所有直到 $4 \cdot 3 + 6 = 18$ 的輸入幀。下界是 0，因為 GRU 讓 $a = -\infty$（`analysis.py:151-152`，§1.6）：receptive field 延伸到序列開頭，報表印 `rf = inf`。上界 18 就是 $j \cdot S + b$、$b = 6$ — RNN 不改變 $b$。
</details>

## 下一章

[第 4 章 — 多路徑網路與分支對齊](ch04_multipath_alignment_zh.md)：兩條 $(a, b)$ 不同的路徑在 `add` 相遇時會發生什麼事。
