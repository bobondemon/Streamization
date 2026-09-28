# 第 4 章 — 多路徑網路與分支對齊

[← 回大綱](table_of_content_zh.md) · English: [ch04_multipath_alignment.md](ch04_multipath_alignment.md) · 下一章：[第 5 章 — 分數幀率與最小 hop](ch05_fractional_rates_and_min_hop_zh.md)

## 目標

* 掌握 Distill 對多路徑網路的對齊（alignment）準則（Eq. 11–12：相同 effective stride、相同 centre），以及為什麼只有在它成立時「$\mathrm{rf}$ = 各路徑取最大」才有意義。
* 看本 repo 如何處理合流 node：`SYNC` 分類、$S$ 不等時的 `AlignmentError`、$a = \min,\ b = \max$、報表裡的 `MISALIGNED` 標記。
* 理解串流才有的第二個問題：lookahead 不同的分支在不同時間吐出幀，合流點需要每分支一條 delay line（延遲線）。
* 手算兩個例子：README 的 misaligned 網路，以及 CRNN 的 residual `add`（對齊了，但仍需要 1 幀的 delay line）。

先備知識：[第 3 章](ch03_receptive_field_single_path_zh.md)（$S, a, b$、錨點、lookahead、Eq. 10 的 centre）。

## 1. 觀念

到目前為止網路都是一條鏈。但真實模型常有 **合流**：residual `y = f(x) + x`、channel 方向的 `cat([x, f(x)])`、gating `f(x) * g(x)`。合流 node 有好幾個帶時間軸的輸入，每個輸入都帶著自己的 $(S, a, b)$。本章回答兩個問題：合流 node 的 $(S, a, b)$ 是什麼（§1.1–1.2），以及串流時合流 node 要怎麼等齊各分支（§1.3–1.4）。

### 1.1 Distill：兩條路徑何時可以合併？

Distill 的演算法從輸出 **反向** 走（第 3 章），所以走到合流點時，每條路徑 $i$ 各自帶著算好的 effective stride $S^{(i)}$、effective padding $P^{(i)}$ 與大小 $r^{(i)}$。文章要求每一對路徑 $i, j$ 有相同的 effective stride，以及相同的 receptive-field centre：

$$S^{(i)} = S^{(j)} \tag{11}$$

$$-P^{(i)} + \frac{r^{(i)} - 1}{2} = -P^{(j)} + \frac{r^{(j)} - 1}{2} \tag{12}$$

Eq.(12) 就是第 3 章的 Eq.(10) 拿掉 $u_L \cdot S_0$ 那一項（Eq.(11) 成立時兩條路徑的這一項相同）。兩者都成立時，各路徑的 receptive field 以同一個中心套在一起，合流 node 的 receptive field 就是其中 **最大** 的那個：$r = \max_i r^{(i)}$。

兩個條件各自防止什麼：

* **Eq.(11) 不成立**：一條分支的輸出幀 $j$ 對應輸入位置 $j \cdot S_1$，另一條對應 $j \cdot S_2$。逐元素相加會把不同輸入位置的特徵加在一起，而且 $j$ 越大錯得越遠。這不是一個有意義的時間序列運算。
* **Eq.(12) 不成立**：兩條分支的視窗錯開一個固定距離。例如一條讀 $[j, j + 2]$、另一條讀 $[j - 1, j + 1]$：合併後的輸出依賴兩者的聯集 $[j - 1, j + 2]$，共 **4** 幀，而不是 $\max(3, 3) = 3$ 幀，而且這個視窗不再以錨點為中心。這樣的模型仍然是定義良好的函數，只是「$\mathrm{rf} = \max$」會低估它（§3.1 會用 autograd 看到）。

所以文章建議檢查這兩個條件，並且只對兩者都成立的網路報告「$\mathrm{rf} = \max$」。

### 1.2 本 repo：`SYNC` node

**哪些 node 是 `SYNC`。** 逐元素的 op（`add`、`mul`、`cat` 沿 channel 方向 …）若有 **兩個以上不同的** 帶時間軸輸入，就被分類為 `SYNC`；只有一個帶時間軸輸入的（例如 `x * 0.5`、`x + bias`）仍是 `POINTWISE`。

Repo 用 $(S, a, b)$ *正向* 做同樣的記帳（第 3 章），所以到達 `SYNC` node 時每個輸入已帶著自己的三元組：

* **Eq.(11)** 變成：所有帶時間軸的輸入必須有相同的 $S$，否則丟出 `AlignmentError`。實務上這個錯誤幾乎碰不到：$S$ 不同的兩條分支對同一個輸入會產生 *不同長度* 的輸出，offline 模型自己在逐元素運算時就會報錯（§3.3），streamization 在分析前試跑模型時就會抓到。`AlignmentError` 是最後一道防線。
* **Eq.(12)** 變成：各輸入的中心 $(a_i + b_i)/2$ 應該相等（第 3 章：$-P + (r - 1)/2 = (a + b)/2$）。若不相等，offline 模型仍是定義良好的函數，所以 repo **不** 拒絕它，而是在報表把該 node *標記* 為 `MISALIGNED`。
* 無論是否對齊，合流 node 的偏移都是 **聯集區間**：$a = \min_i a_i$、$b = \max_i b_i$。中心一致時它就退化成 Distill 的 $\mathrm{rf} = \max$；不一致時它比 $\max$ 大，正是 §1.1 的例子。

### 1.3 Delay line

串流帶來 offline 算術沒有的第二個問題：**各分支吐出幀的時間不同**。

第 3 章說過：一個 node 要算出輸出幀 $j$，輸入必須到達 $j \cdot S + b$。所以 $b$ 較大的分支要等比較久。用 $N_i(T)$ 表示「餵了 $T$ 個輸入幀後，分支 $i$ 已經吐出的幀數」。怎麼算：每種 node 由它輸入的幀數遞迴算出（網路輸入是 $T$，window、upsample、合流 … 各有一條規則），見[第 6 章 §1.2](ch06_exact_fifo_semantics_zh.md)；只有 window 鏈有閉式解 $N(T) = \max(0, \lfloor (T - 1 - b)/S \rfloor + 1)$。以 CRNN 的 residual `add = relu_1 + relu` 為例（兩者都是 $S = 2$）：

* `relu` 的 $b = 2$：它的第 $j$ 幀在輸入到達 $2j + 2$ 時就能算出來。
* `relu_1` 多經過一層 `c2`，$b = 4$：它的第 $j$ 幀要等輸入到達 $2j + 4$。

所以同樣餵了 $T$ 幀，`relu` 總是比 `relu_1` 多吐出 1 幀（$(4 - 2)/S = 1$）。但 `add` 的第 $j$ 幀需要 *兩個* 分支的第 $j$ 幀，只能跟著慢的那條走：

* 合流點吐出 $N(T) = \min_i N_i(T)$ 幀；
* 快的分支多出來的 $N_i(T) - N(T)$ 幀（稱為 **surplus**）先存在一個小 FIFO 裡，等慢的分支追上。這個 FIFO 就是 **delay line**，在 state 表裡的角色是 `sync`。

幾個要點：

* 延遲以 *該分支自己* 的幀為單位；steady state 時大約是 $(b_{\max} - b_i)/S$ 幀（整除時恰好是它）。Library 不用這個近似公式，而是對 $T = 0, 1, 2, \dots$ 逐一模擬 $N_i(T)$ 得到精確值（第 6、11 章會詳細說明模擬）。
* **Misalignment 與 delay 是兩回事。** 標記說的是 *offline* receptive field 的中心；delay line 說的是 *串流時的先後順序*，只取決於各 $b$。CRNN 的 `add` 兩條分支 $[-4, 4]$ 與 $[-2, 2]$ 中心都是 0（對齊），卻需要 1 幀延遲（§3.2）；反過來，兩條 $b$ 相同但中心不同的分支被標記 `MISALIGNED`，卻完全不需要 delay line（練習 E1 的 causal 區塊）。
* 若每個分支的第 $j$ 幀都在輸入到達 $j \cdot S + b$ 時立刻吐出（分支中途沒有 stride 或 upsample 時就是如此），$N_i(T)$ 只由 $S$ 與 $b$ 決定。合流點上 $S$ 必然相同（Eq. 11），所以此時 $b$ 相同就代表沒有任何 surplus，合流點就是一個普通的逐元素 op，不產生 state。但「到達 $j \cdot S + b$」只是必要條件：分支中途的 stride 或 upsample 會讓幀成批吐出。例如 `x + u(c(x))`，其中 `c = Conv1d(k=1, s=2)`、`u = Upsample(2)`：兩條分支都是 $S = 1$、$b = 0$，但 window 以 $k_{\mathrm{fwd}} = \max(k_{\mathrm{eff}}, s)$ 計數（第 6 章 §1.2），`c` 的 $k_{\mathrm{fwd}} = \max(1, 2) = 2$，要等 2 幀的區塊到齊才吐幀（$T = 1$ 時 $N = \lfloor (1 - 2)/2 \rfloor + 1 = 0$）；`u` 則是 $N = 2 \cdot N_{\mathrm{in}}$，一次吐 2 幀。所以 `x` 在奇數 $T$ 時領先 1 幀，仍然會有一條 warm-up 期間最多 1 幀的 `sync` state（steady 0）。這正是 library 逐一模擬 $N_i(T)$ 的原因。

### 1.4 串流 graph 在 sync node 做什麼

§1.3 算的是 delay line *要存多少幀*；這一節說每次呼叫時 *怎麼存、怎麼取*。

**每次呼叫拿到什麼。** 設上次呼叫結束時已餵了 $T'$ 個輸入幀，這次結束時是 $T$。分支 $i$ 這次送到合流點的 `new_i` 只有 *這次新算出的* 幀，也就是第 $N_i(T'), \dots, N_i(T) - 1$ 幀。各分支的新幀數不一定相同，第一幀的編號也不一定相同，所以不能直接把 `new_1 + new_2` 加起來。

**做法。** 合流點每次被呼叫時做四件事：

```
1. 對每個分支 i：  buf_i = cat(delay_i, new_i)      # 有 delay line 的分支把上次留下的幀接在前面；沒有的，buf_i 就是 new_i
2. m = min_i len(buf_i)                            # 這次每個分支都有的幀數
3. 對每個分支 i：  取 buf_i 的前 m 幀；
                  剩下的 len(buf_i) − m 幀成為新的 delay_i
4. 輸出 = 原本的 op（例如 +）作用在各分支的前 m 幀上
```

**為什麼「取前 m 幀」就對齊了。** 關鍵是一個不變量：每次呼叫開始時，每個 `buf_i` 的第一幀都是第 $N(T')$ 幀，也就是合流點下一個要輸出的幀。

* 沒有 delay line 的分支：它的 surplus 恆為 0，即 $N_i(T') = N(T')$，所以這次新算出的第一幀恰好是第 $N(T')$ 幀。
* 有 delay line 的分支：`delay_i` 存的是上次沒用掉的第 $N(T'), \dots, N_i(T') - 1$ 幀，新幀接在它後面（`cat` 把舊的放前面，是 FIFO 的順序）。

所以每個 `buf_i` 都存著第 $N(T'), \dots, N_i(T) - 1$ 幀，第 $k$ 個位置都是第 $N(T') + k$ 幀：*按位置* 取前 $m$ 幀，就等於 *按幀編號* 對齊。由此：

* $m = \min_i \mathrm{len}(\mathrm{buf}_i) = N(T) - N(T')$，正是合流點這次該吐的幀數。$m$ 不是常數：warm-up 時它會變，甚至是 0（這時 op 作用在長度 0 的 tensor 上，輸出 0 幀），所以產生的程式碼用 `size` 與 `min` 在執行時算。
* 分支 $i$ 剩下 $\mathrm{len}(\mathrm{buf}_i) - m = N_i(T) - N(T)$ 幀，恰好是 §1.3 的 surplus，而且剩下的第一幀是第 $N(T)$ 幀，所以下一次呼叫開始時不變量仍然成立。這也是分析能事先知道 delay line 大小的原因：它每一刻的幀數就是 `surplus` 陣列。

**CRNN 逐次呼叫。** CRNN 的 hop 是 4（每次呼叫餵 4 個輸入幀），看 `add = relu_1 + relu`。由 §3.2 的 `counts`，$T = 4, 8, 12$ 時 `relu` 累計吐出 1、3、5 幀，`relu_1` 累計 0、2、4 幀。把幀編號寫出來：

| 呼叫 | 輸入幀 | `relu` 新幀 | `buf_relu` | `relu_1` 新幀（= buf） | $m$ | `add` 輸出 | 新的 delay line |
|---|---|---|---|---|---|---|---|
| 1 | 0–3 | 0 | 0 | — | 0 | — | 0 |
| 2 | 4–7 | 1, 2 | 0, 1, 2 | 0, 1 | 2 | 0, 1 | 2 |
| 3 | 8–11 | 3, 4 | 2, 3, 4 | 2, 3 | 2 | 2, 3 | 4 |

（表中數字都是各自分支的幀編號。）第一次呼叫 `relu_1` 還沒有任何幀，$m = 0$，`relu` 的第 0 幀整個留進 delay line。之後每次 `relu` 的 buf 有 3 幀、`relu_1` 有 2 幀，兩者的前 2 幀編號相同，`add` 把它們加起來，`relu` 最新的那一幀留到下一次。實際一次餵 4 幀跑串流 graph，把每次呼叫後 `s2_add_sync_relu` 的內容和 offline 的 `relu` 比對，存的依序是第 0、2、4、6、8 幀，和表格一致。

**產生的程式碼。** CRNN 產生的串流程式碼（`examples/output/crnn/report.txt:62-70`，省略了釋放變數的 `= None`）就是上面四個步驟。`relu` 有一條 delay line `s2_add_sync_relu`，`relu_1` 沒有：

```python
size_2 = relu_1.size(2)                                   # 分支 relu_1：沒有 delay line，buf 就是它自己
cat_2 = torch.cat([s2_add_sync_relu, relu], 2)            # 分支 relu：buf = cat(delay line, 新的幀)
size_3 = cat_2.size(2)
min_1 = min(size_2, size_3)                               # m
narrow_4 = relu_1.narrow(2, 0, min_1)                     # 分支 relu_1 的前 m 幀
narrow_5 = cat_2.narrow(2, 0, min_1)                      # 分支 relu 的前 m 幀
sub_6 = size_3 - min_1
narrow_6 = cat_2.narrow(2, min_1, sub_6)                  # 剩下的 → 新的 delay line（回傳給下一次呼叫）
add_2 = narrow_4 + narrow_5                               # 原本的 add
```

注意 `relu_1` 沒有「剩下的幀成為新 delay line」那一步：它的 surplus 恆為 0，`size_2 - min_1` 一定是 0，所以 builder 只為有 delay line 的分支產生 `narrow_6` 這種取出剩餘幀的程式碼（`builder.py:134-135`）。產生這段程式碼的是 builder 的 `emit_sync`，第 12 章 §1.8 會逐行說明。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| `SYNC` 與 `POINTWISE` | `streamization/registry/handlers/helpers.py:50-78` `elementwise_spec`（分類在 `:166-167`） | 有 > 1 個不同的帶時間軸輸入才是 `SYNC` |
| 時間軸靠右對齊 | `registry/handlers/helpers.py:59-63` | 每個輸入的時間維度離右端的距離必須相同（練習 E4） |
| 沒時間軸的輸入 | `registry/handlers/helpers.py:64-73` | 在時間的位置上必須是 size 1（可廣播） |
| Eq.(11)：相同 `S` | `streamization/analysis.py:123-126` | `AlignmentError` |
| 聯集區間 | `streamization/analysis.py:127-129` | `a = min`、`b = max` |
| 幀數與 surplus | `streamization/analysis.py:207-216` | `N = min`，每條 surplus > 0 的分支一個 `sync` state |
| 中心與標記 | `streamization/analysis.py:55-71` `sync_details` | `centre = (a + b)/2`、`misaligned`、`centre_spread` |
| 報表行 | `streamization/report.py:200-208` | `-> aligned` / `-> MISALIGNED centres (spread ...)` |
| `AlignmentError` | `streamization/errors.py:27-33` | |
| 不需要 delay 時照常複製 | `streamization/builder.py:45` | `needs_sync == False` → 一般的 op（第 12 章） |
| delay line 的串流程式碼 | `streamization/builder.py:252-276` `emit_sync` | §1.4 的虛擬碼；第 12 章 §1.8 |
| 測試 | `tests/test_sync.py:9-19, 22-32, 61-70`、`tests/test_analysis.py:49-65, 77-112`、`tests/test_report.py:54-77` | |
| zoo 模型 | `model_zoo/residual.py:9-18` `ResBlock`、`:26-28` causal 與非 causal 混合、`:75-87` 有 stride 的分支 | |

**分類。** registry 為每個逐元素 op 呼叫 `elementwise_spec`。其中 `ta` 是「帶時間軸的輸入」列表（每項是 `(輸入 node, 它的時間維)`）。函數前半做兩個 layout 檢查（上表第 2、3 列），最後幾行決定 kind：

```python
# streamization/registry/handlers/helpers.py:74-78
names = {a.name for a, _ in ta}
kind = Kind.SYNC if len(names) > 1 else Kind.POINTWISE
spec = TemporalSpec(kind, time_dim=ta[0][1], out_time_dim=out_t)
spec.extra["time_inputs"] = [(a.name, t) for a, t in ta]
return spec
```

用 *名稱* 的集合計數，所以 `x + x` 只算一個輸入，仍是 `POINTWISE`。

**receptive-field 規則。** 在第 3 章看過的 `_pass_rf` 裡，`ins` 是這個 node 的帶時間軸輸入（每項是 `(NodeInfo, 時間維)`），`src` 是第一個，`S, a, b` 先取它的值：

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

前三行是 Eq.(11)，後三行是聯集區間。

**幀數與 delay line。** 分析的第二個 pass 為每個 node 算出 `counts`：`T = 0, 1, …, T_max` 時的 `N(T)`，是一個 numpy 陣列（第 11 章）。合流點的規則就是 §1.3：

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
            states.append(_mk_state(sname("sync", f"_{i.name}"), node.name, "sync", i.shape, t, i.batch_dim,
                                    i.dtype, surplus, 0, 0.0, T_steady, _frame_numel(i.shape, t)))
```

* `N` 是各分支 `counts` 逐元素取 min；`surplus` 是每個分支多出來的幀數（也是陣列），存在 `sync_surplus` 給報表用。
* 只有 surplus 曾經大於 0 的分支才需要 delay line：設 `needs_sync = True`，並用 `_mk_state` 登記一個角色為 `sync` 的 state。它的大小就是 `surplus` 陣列（steady state 與最大值由它算出），初始為 0 幀，數值 0.0。
* 沒有任何分支需要 delay line 時 `needs_sync` 保持 `False`，builder 就把它當普通 op 複製（`builder.py:45`）。

**中心與標記（Eq. 12）。** 報表的「branch alignment」段落來自 `sync_details`，對每個合流點的每個分支：

```python
# streamization/analysis.py:63-70
for src, surplus in info.sync_surplus.items():
    i = self.infos[src]
    centre = None if i.a == NEG_INF else (i.a + i.b) / 2
    branches.append({"input": src, "a": i.a, "b": i.b, "centre": centre,
                     "delay_steady": int(surplus[self.T_max]), "delay_max": int(surplus.max())})
centres = {b["centre"] for b in branches if b["centre"] is not None}
out.append({"node": name, "S": info.S, "branches": branches, "misaligned": len(centres) > 1,
            "centre_spread": (max(centres) - min(centres)) if centres else Fraction(0)})
```

* `centre = (a + b)/2`；RNN 之後 `a = −∞`，沒有中心，不參與比較。
* `delay_steady` 取模擬最後一刻（`T_max`，已進入 steady state）的 surplus，`delay_max` 取整段模擬的最大值。
* 中心不只一種就是 `misaligned`；`centre_spread` 是最大與最小中心的差。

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
------ --------- - - -- -- - ---- -- - -- --------- ------- -------- ------------ ------------- ----------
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

`a + b + x` 被 trace 成兩個二元 `add`：`add = relu + relu_1`、`add_1 = add + x`。手算（模組名稱 `a`、`b` 用程式碼字體，偏移 $a$、$b$ 用數學字體）：

* 分支 1：`F.pad(x, (0, 2))` 是一個 window `(k=1, s=1, pl=0, pr=2)`，$S = 1,\ a = 0,\ b = 0$（右 padding 不影響 receptive field，第 3 章 §1.1）；接著無 padding 的模組 `a = Conv1d(k=3)`：$a = 0$、$b = 0 + (3 - 1 - 0) = 2$。
* 分支 2：模組 `b = Conv1d(k=3, p=1)`：$a = -1$、$b = 1$。
* `add`：$S = 1$ 相同（Eq. 11 成立）；中心 $(0 + 2)/2 = 1$ 對 $(-1 + 1)/2 = 0$（Eq. 12 不成立，spread 1）→ `MISALIGNED`。聯集 $a = \min(0, -1) = -1$、$b = \max(2, 1) = 2$、$\mathrm{rf} = 4$（Distill 的 $\mathrm{rf} = \max = 3$ 在這裡是錯的，§1.1）。
* `add_1`：$[-1, 2]$（中心 $1/2$）遇上 `x` 的 $[0, 0]$（中心 0）→ 又是 misaligned，spread $1/2$；$\mathrm{rf}$ 仍是 4，lookahead 2。

`tests/test_report.py:54-77` 用一個等價的模型斷言的正是這些中心、延遲與 spread。

**Delay line 從哪來。** 看各分支的 `counts`（§2）：

```python
an = res.analysis.analysis
for n in ("x", "relu", "relu_1", "add"):
    print(f"{n:6s}", an.infos[n].counts[:9].tolist())
print({k: v[:9].tolist() for k, v in an.infos["add"].sync_surplus.items()})
print({k: v[:9].tolist() for k, v in an.infos["add_1"].sync_surplus.items()})
```

```
x      [0, 1, 2, 3, 4, 5, 6, 7, 8]
relu   [0, 0, 0, 1, 2, 3, 4, 5, 6]
relu_1 [0, 0, 1, 2, 3, 4, 5, 6, 7]
add    [0, 0, 0, 1, 2, 3, 4, 5, 6]
{'relu': [0, 0, 0, 0, 0, 0, 0, 0, 0], 'relu_1': [0, 0, 1, 1, 1, 1, 1, 1, 1]}
{'add': [0, 0, 0, 0, 0, 0, 0, 0, 0], 'x': [0, 1, 2, 2, 2, 2, 2, 2, 2]}
```

$S = 1$ 時第 $j$ 幀要等輸入到達 $j + b$，所以 $T$ 幀後吐出 $T - b$ 幀：`relu`（$b = 2$）是 $T - 2$，`relu_1`（$b = 1$）是 $T - 1$，領先一幀，存在 delay line `s3_add_sync_relu_1`（steady 1）。`x` 已吐出全部 $T$ 幀，`add` 只有 $T - 2$，所以 `x` 領先 2 幀：`s4_add_1_sync_x`（steady 2）。

實際一幀一幀餵，看 delay line 在前兩次呼叫填滿、之後固定不變。`res.runner()` 建立一個保存 state 的小物件，`feed(chunk)` 呼叫一次串流 forward 並更新 `run.states`（第 14 章）：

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

state 依序是 `s0_pad_fifo, s1_a_fifo, s2_b_fifo, s3_add_sync_relu_1, s4_add_1_sync_x`，形狀的最後一維是幀數：最後兩個就是 1 幀與 2 幀的 delay line。前兩次呼叫吐 0 幀（lookahead 2），之後每次 1 幀。結果仍然精確 — misalignment 是 *offline* 模型的性質，串流 graph 忠實重現它。

**「misaligned」對 receptive field 的意義。** 把同樣兩個 conv 去掉 ReLU（權重相同），問 autograd 每個輸出幀讀哪些輸入幀（`empirical_dependencies` 見第 3 章 §2）：

```python
import sys; sys.path.insert(0, "tests")
from test_analysis import empirical_dependencies
class Lin(Mis):
    def forward(self, x):
        return self.a(F.pad(x, (0, 2))) + self.b(x) + x
m2 = Lin().eval(); m2.load_state_dict(m.state_dict())
deps = empirical_dependencies(m2, x, 2, 2)
print([(j, sorted(deps[j])) for j in range(5)])
```

```
[(0, [0, 1, 2]), (1, [0, 1, 2, 3]), (2, [1, 2, 3, 4]), (3, [2, 3, 4, 5]), (4, [3, 4, 5, 6])]
```

內部的輸出（$j \ge 1$）都讀 $[j - 1, j + 2]$：有 padding 的分支讀 $[j, j + 2]$，對稱的分支讀 $[j - 1, j + 1]$，聯集 4 幀 — 就是報表的 $\mathrm{rf} = 4$，*不是* Distill 的 $\max(3, 3) = 3$（$j = 0$ 的左端被序列開頭截掉）。

為什麼要去掉 ReLU：ReLU 在輸入為負的地方梯度是 0，autograd 就會「看不到」那些依賴。對同一個 `x` 用原本的 `m`，$j = 0, \dots, 4$ 都少了最右邊那一幀。所以 `tests/test_analysis.py` 的實證檢查只用線性模型（`LINEAR_MODELS`），並且一律只斷言「實際依賴 ⊆ 公式區間」（`tests/test_analysis.py:179`）。

### 3.2 CRNN 的 `add`：對齊了，卻仍有延遲

`examples/output/crnn/report.txt:20`：

```
  add: relu_1 [-4, 4] centre=0 delay=0 | relu [-2, 2] centre=0 delay=1  -> aligned
```

兩條分支都是 $S = 2$、中心 0（Eq. 11 與 12 都成立），所以聯集 $[-4, 4]$ 就是 Distill 的 $\mathrm{rf} = \max(9, 5) = 9$。但 §1.3 說過 `relu`（$b = 2$）比 `relu_1`（$b = 4$）早吐出一幀：

```python
import sys; sys.path.insert(0, "examples")
import torch.fx as fx
from crnn import CRNN
torch.manual_seed(0)
ac = streamize(fx.symbolic_trace(CRNN().eval()), torch.randn(1, 1, 256)).analysis.analysis
for n in ("relu", "relu_1"):
    print(f"{n:7s}", ac.infos[n].counts[:13].tolist())
print("surplus", ac.infos["add"].sync_surplus["relu"][:13].tolist())
```

```
relu    [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
relu_1  [0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
surplus [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
```

手算驗證：`relu` 的第 $j$ 幀要等輸入到達 $2j + 2$，也就是 $T \ge 2j + 3$，所以 $T = 3$ 時吐出第 0 幀、$T = 5$ 時吐出第 1 幀 …；`relu_1` 要等 $2j + 4$，晚 2 個輸入幀，也就是晚它自己的 1 幀。所以從 $T = 3$ 起 `s2_add_sync_relu` 保存 1 幀的 `relu`（8 個 channel × 1 幀 × 4 bytes = 32 bytes）— 就是報表 `add` 那列的 `state_frames = 1, keeping_bytes = 32`。它產生的串流程式碼就是 §1.4 那段。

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

一條分支 $S = 2$、另一條 $S = 1/2$，長度分別是 20 與 80：offline 模型連跑都跑不起來。`streamize` 在分析前會先試跑模型（第 8 章），以指名 `cat` 的 `AxisTrackingError` 回報。

反過來，stride 一致的分支完全沒問題：`Conv1d(k=2, s=2)` + `AvgPool1d(2)`（`tests/test_analysis.py:89-99`）合流點 $S = 2$，兩條分支的 $b$ 相同，不需要 delay line；兩個 `Conv1d(k=3, p=1)` 分支（`tests/test_sync.py:22-32`）也一樣，沒有 `sync` state，串流 graph 裡就是一個普通的 `add`。

## 4. 練習

**E1.** `model_zoo/residual.py:9-18` 的 `ResBlock(c, k, causal)` 計算 `x + relu(bn(conv(pad(x))))`，causal 時 pad `(k − 1, 0)`，否則 `(k//2, k − 1 − k//2)`。取 $k = 4$、非 causal，算兩條分支的 $[a, b]$、centre spread 與 delay line。這個 node 會被標記嗎？

<details><summary>參考解答</summary>

Padding `(2, 1)`：conv 分支 $a = -2$、$b = 0 + (4 - 1 - 2) = 1$、中心 $-1/2$；identity 分支 $[0, 0]$、中心 0。Spread $1/2$ → 標記 `MISALIGNED`（偶數 kernel 永遠無法置中）。identity 分支的 $b = 0$ 比 conv 分支的 $1$ 小，領先 1 幀：它上面有一個 1 幀的 `sync` state（`streamize(ResBlock(4, 4).eval(), torch.randn(1, 4, 48))` 會得到 `s2_add_sync_x`，steady 1 幀）。

跑 `residual_causal_and_noncausal`（`model_zoo/residual.py:26-28`，區塊為 `k=3 causal → k=4 → k=7 causal`）會印出三個被標記的合流點：`add`（spread 1、delay 0）、`add_1`（`k=4` 區塊：`add [-2, 0] centre=-1 delay=1 | relu_1 [-4, 1] centre=-3/2`，spread $1/2$）與 `add_2`（spread 3、delay 0）。只有 `k=4` 區塊需要 delay line（`s4_add_1_sync_add`，1 幀）：causal 區塊兩條分支的 $b$ 相同，所以它們在 *中心* 上 misaligned（$-(k - 1)/2$ 對 0），但在 *時間* 上從不需要等待 — 這就是 §1.3 說的「misalignment 與 delay 是兩回事」。
</details>

**E2.** 為什麼報表用 $(a + b)/2$ 算中心，而不是 Distill 的 $-P + (r - 1)/2$？

<details><summary>參考解答</summary>

兩者相等：$-P = a$ 且 $r = b - a + 1$，所以

$$-P + \frac{r - 1}{2} = a + \frac{b - a}{2} = \frac{a + b}{2}$$

Repo 的形式對合流 node 本身（聯集區間）也適用，而且在分數幀率的路徑上仍是 `Fraction`。
</details>

**E3.** 在 misaligned 例子裡，`add_1` 顯示 `x` 的 `delay=2`。若把運算元順序換成 `x + relu(...) + relu(...)`，預測各延遲，再驗證。

<details><summary>參考解答</summary>

延遲只取決於 lookahead 的差，與運算元順序無關：第一個 `add`（`x + relu`）得到 `x` delay 2、`relu` delay 0；第二個（`add + relu_1`）得到 `relu_1`（$b = 1$）delay 1。報表印出 `add: x [0, 0] centre=0 delay=2 | relu [0, 2] centre=1 delay=0` 與 `add_1: add [0, 2] centre=1 delay=0 | relu_1 [-1, 1] centre=0 delay=1`；state 為 `s2_add_sync_x`（2 幀）與 `s4_add_1_sync_relu_1`（1 幀）— 同樣 3 幀的延遲，只是掛在不同 node 上。兩個 node 仍都被標記。
</details>

**E4.** `tests/test_sync.py:61-70` 計算 `x * y.unsqueeze(1) + y[0]`，其中 `x` 是 `(B, C, T)`、`y` 是 `(B, T)`，所以三個運算元的形狀是 `(B, C, T)`、`(B, 1, T)`、`(T,)`。(a) 最後的 `add` 是 `SYNC` 還是 `POINTWISE`？(b) `elementwise_spec` 怎麼確認 `(T,)` 的時間軸和其他運算元對得上？(c) 改成加一個固定長度的常數 `x + torch.ones(1, 1, 30)`（輸入長度也是 30）會怎樣？

<details><summary>參考解答</summary>

(a) `SYNC`：它的兩個輸入 `mul` 與 `getitem`（`y[0]`）都帶時間軸，而且是不同的 node。兩者的 $b$ 相同，所以不需要 delay line。

(b) `registry/handlers/helpers.py:59-63`：每個帶時間軸的輸入，其時間維度離 *右端* 的距離必須等於輸出的（`r − t == out_rank − out_t`）。`(T,)` 是 $1 - 0 = 1$，`(B, C, T)` 是 $3 - 2 = 1$，相同 — 這和 PyTorch 從右邊對齊的廣播規則一致。

(c) offline 在長度 30 時可以跑，但 streamize 用另一個長度試跑模型時就失敗了：

```
AxisTrackingError node 'add': fails when the sequence length changes (RuntimeError: The size of tensor a (60) must match the size of tensor b (30) at non-singleton dimension 2)
```

一個在時間方向有固定長度的常數，只對某一個序列長度有意義，無法串流。沒有時間軸的輸入在時間的位置上必須是 size 1（可廣播），例如 `x + torch.ones(1, 1, 1)`。
</details>

## 下一章

[第 5 章 — 分數幀率與最小 hop](ch05_fractional_rates_and_min_hop_zh.md)：transposed convolution 與 upsampling 讓 $S$ 變成分數；這對 $a, b$、hop 與 receptive-field 界限有什麼影響。
