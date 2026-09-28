# 第 6 章 — Exact FIFO 語意：lookahead、warm-up、flush、steady state

[← 回大綱](table_of_content_zh.md) · English: [ch06_exact_fifo_semantics.md](ch06_exact_fifo_semantics.md) · 下一章：[第 7 章 — Pipeline 與資料結構](ch07_pipeline_and_data_structures_zh.md)

## 目標

* 精確陳述本 repo 的串流契約：每個有記憶的 node 都是一個 FIFO，初始內容是它的 left padding，只吐出「已完全確定」的幀。
* 知道每種 `Kind` 在看過 `T` 個網路輸入幀後吐出的幀數 `N(T)`，以及 state 大小（init / steady / max）怎麼從 `N(T)` 算出來。
* 理解 lookahead（前瞻）與 warm-up（暖機）、為什麼 `flush()` 必須讓每一層補「自己的」right padding、為什麼結果與切塊方式無關，以及 steady-state（穩態）定理：hop 是 `min_hop` 的倍數時每次呼叫的 shape 固定。
* 分辨 **keeping** buffer（呼叫之間攜帶的）與 **working** buffer（單次呼叫中的峰值）。

先備知識：[第 3 章](ch03_receptive_field_single_path_zh.md)（`S, a, b`、錨點、lookahead）、[第 4 章](ch04_multipath_alignment_zh.md)（delay line）、[第 5 章](ch05_fractional_rates_and_min_hop_zh.md)（`min_hop`、transposed conv 與 crop 的 state）。

## 1. 觀念

### 1.1 契約（README "Semantics"）

所謂 **有記憶的 node**，是輸出需要用到「之前的呼叫送進來的幀」的 node：window（conv、pool、`F.pad`）、需要 delay line 的合流點、transposed conv、crop、RNN。每個這樣的 node 都保有一個 **輸入 FIFO**，初始內容是該層的 **left padding** — conv / average pool / `F.pad` 是 `pl` 幀的 0，max-pooling 是 `pl` 幀的 `−inf`（對全負的輸入，0 會是錯誤的最大值）。每次呼叫，它把新幀接在 FIFO 後面，吐出所有「由目前看到的內容就能 **完全確定**」的輸出幀，其餘的留到下一次。

「完全確定」就是第 3 章的條件：輸出幀 `j` 需要網路輸入到 `j·S + b`，這一幀到了，輸出幀 `j` 就能算出來，而且和 offline 算出來的完全一樣。沒有任何東西被重算，也沒有任何東西被猜測；這就是串流對任何切塊方式都 exact 的原因。

### 1.2 一個 node 吐了幾幀？`N(T)`

令 `T` 為目前總共餵入的網路輸入幀數，`N(T)` 為某個 node 到目前為止吐出的幀數，`N_in(T)` 為它的輸入 node 吐出的幀數。`analyze()` 函式的第二個 pass `_pass_counts`（`analysis.py:189-271`）對 `T = 0, 1, …, T_max` 逐一算出每個 node 的 `N(T)`，存成 NumPy 陣列；`T_max` 是模擬長度，用經驗公式選得夠長，通常已進入 steady state（第 11 章；它 **不保證** 如此，例外見 §2 的「`T_max` 不保證已進入 steady state」）。它依拓撲順序處理 node，每種 `Kind` 一條規則，由輸入的 `N_in` 算出自己的 `N`。

**表格第三欄：state 與 `frames(T)`。** 有記憶的 node（§1.1）要把「這次沒用完、下次還要用」的東西留到下一次呼叫，這些東西就是 **state**：一個 tensor，串流 graph 在呼叫結束時交出它、下一次呼叫時再收回來（`forward(x_chunk, *states) -> (y_chunk, *new_states)`，第 1 章）。window 的 FIFO 就是一種 state（角色 `fifo`），第 4 章的 delay line 是另一種（角色 `sync`）。除了 RNN 的 `h` / `c`（大小固定），state 都帶時間軸，存了幾幀會隨 `T` 改變。第三欄就是這個幀數：「餵了 `T` 個輸入幀之後，這個 state 存著幾幀」。程式碼把它對每個 `T` 算成一個陣列，叫 `frames`（`frames[T]`）；例如 window 的 `frames(T) = pl + N_in(T) − s·N(T)`。

| kind | `N(T)` | state 及其大小 |
|---|---|---|
| placeholder（網路輸入） | `T` | — |
| pointwise / layout | `N_in` | — |
| window `(k, s, pl)` | `max(0, (pl + N_in − k_fwd) // s + 1)`，`k_fwd = max(k_eff, s)` | `fifo`：`pl + N_in − s·N` 幀；init `pl` 幀 |
| sync | `min_i N_i` | `sync`：每個分支 `N_i − N` 幀（第 4 章） |
| convT `(k, s, p, op)` | `N1 = s·N_in`、`N2 = max(0, N1 − p)`、`N = max(0, N2 − h)` | `tail`（固定 `tau` 幀）、`drop`（還要丟 `max(0, p − N1)` 幀）、`hold`（`min(N2, h)` 幀）（第 5 章） |
| upsample `f` | `f · N_in` | — |
| crop head `c` | `max(0, N_in − c)` | `drop`：還要丟 `max(0, c − N_in)` 幀 |
| crop tail `c` | `max(0, N_in − c)` | `hold`：`min(N_in, c)` 幀 |
| rnn | `N_in` | `h`（LSTM 還有 `c`）：固定大小的 hidden state |

**window 那一列怎麼來的。** FIFO 裡現在有 `pl + N_in` 幀（`pl` 幀 padding，加上輸入到目前為止送來的幀）。套用 offline 的輸出長度公式 `(L − k) // s + 1`，就是能算出的輸出幀數；每吐一幀就消耗 `s` 幀，剩下的 `pl + N_in − s·N` 幀就是 FIFO 的大小。兩個細節：公式裡 **不含 right padding**（那是 `flush` 的工作，§1.4）；而且用 `k_fwd = max(k_eff, s)` 代替 `k_eff`，理由見練習 E3。

對一串 window 而言，模擬結果等於閉式解 `N(T) = max(0, ⌊(T − 1 − b)/S⌋ + 1)`（`tests/test_analysis.py:33-46`）：輸出幀 `j` 在 `T − 1 ≥ j·S + b`（它需要的最後一個輸入幀到了）時出現，這正是 §1.1 的條件。遇到合流、transposed conv 或 crop 時就沒有這麼簡單的閉式解，所以 library 一律用模擬。

**state 的三個大小**（`_mk_state`，`analysis.py:181-186`）：

* `init_frames`：第一次呼叫之前的幀數，也就是初始 state 要準備幾幀（window 是 `pl` 幀 padding；`drop` 是還要丟的 `p` / `c` 幀；其他是 0）。
* `steady_frames = frames[T_max]`：warm-up 之後，每次呼叫之間固定存幾幀（前提是 `T_max` 已進入 steady state，例外見 §2 的「`T_max` 不保證已進入 steady state」）。
* `max_frames = frames.max()`：任何一次呼叫結束時最多存著幾幀，warm-up 期間可能比 steady 大。它不算初始內容：`init_frames` 不一定等於 `frames[0]`，例如 `F.pad(x, (4, 0))` 在收到任何輸入之前就能吐出 4 幀 padding，所以 init 是 4 幀，`frames` 卻一直是 0。

bytes 就是幀數 × 每幀元素數 × dtype 大小（`temporal.py:77-91`）。

以 §3.1 小模型的第一層 `_0 = Conv1d(k=3, s=1, pl=1)` 為例。它的輸入是網路輸入，所以 `N_in = T`、`N = max(0, T − 1)`：

```
T          0  1  2  3  4 …
N_in(T)    0  1  2  3  4
N(T)       0  0  1  2  3
frames(T)  1  2  2  2  2     ← 1 + N_in − 1·N
```

init 是 `pl = 1` 幀，steady 是 `frames[T_max] = 2`，max 也是 2，正是 §3.1 印出的 `('s0__0_fifo', 'fifo', 1, 2, 2)`；runner 每次呼叫後這個 state 的 shape 是 `(1, 1, 2)`，最後一維就是這 2 幀。`max > steady` 的例子是 §3.3 CRNN 的 `pool` FIFO：`frames` 在 0 與 1 之間交替，steady 0、max 1。

### 1.3 Lookahead 與 warm-up

由 §1.2 的閉式解，網路輸出在餵了 `T` 幀後吐出 `⌊(T − 1 − b)/S⌋ + 1` 幀（`b` 是輸出 node 的 `b`）— 所以最前面 `b` 個輸入幀 **什麼都不會產生**，之後每 `S` 個輸入吐 1 幀。例如 CRNN 的 `b = 6`，第一次餵 4 幀時吐 0 幀。

這段起步期就是 **warm-up**：各 FIFO 從 `init` 大小長到 `steady` 大小。有些 state 在 warm-up 期間或 steady state 裡會週期性地比 steady 大（`max > steady`）：CRNN 的 `s3_pool_fifo`（`k = 2, s = 2`）在 `T ≡ 1, 2 (mod 4)` 時持有 1 幀、在 `T ≡ 3, 0 (mod 4)` 時是 0 幀（§3.3）。以 hop 4 餵時每次呼叫結束在 `T = 4m`，看到的都是 0，所以 `steady = 0`、`max = 1`。

`b` 是 graph 的性質，不是任務的性質：*實際* latency 還取決於每個輸出幀被訓練成描述哪個時間。把訓練 label 平移 `d` 幀，latency 就是 `b − d`；`d = b` 時模型就是 causal 的。[第 19 章](ch19_lookahead_vs_latency_label_shift_zh.md) 會完整推導。

### 1.4 `flush()`：逐層注入 right padding

串流結束時，最後 `b` 個輸出幀還沒出來：offline 模型是靠讀取序列尾端的 **right padding** 才算出它們的。所以 `streamize` 另外產生第二張 graph `flush_gm`，在最後呼叫一次（通常餵空 chunk）。它和 `forward_gm` 的差別：

* 每個 window 先把 **自己的** `pr` 個 padding 幀接到 FIFO 尾端，改用 `k_eff` 而不是 `k_fwd` 計數（已經不會再有新幀，能確定的全部吐出），並且消耗量不超過 FIFO 長度。
* transposed conv 把還在 tail 裡的幀（加上 `op` 個 output padding）放出來，但結尾那 `D` 個 offline 不要的位置 — 包括 `hold` 扣住的幀 — 直接丟掉（第 5 章）。
* crop tail 扣住的 `c` 幀正是 offline 會裁掉的最後 `c` 幀，所以直接丟掉。

這 **不等於** 在網路輸入後面補 `lookahead` 幀的 0、再多呼叫一次 `forward`。offline 模型每一層的 padding 都是 0；但把 0 餵進網路，經過 `conv1 + bias + ReLU` 之後，第二層看到的是 `relu(bias)` 這種非 0 的值，而不是 0 padding。所以每一層必須在 *自己的* buffer 上補 padding（`tests/test_window.py:30-38` 把所有 bias 設為 1，就是為了抓這個錯誤）。§3.2 會量出這個誤差。產生 flush graph 的程式碼在第 12 章 §1.6。

### 1.5 與切塊方式無關

每個 node 吐出幾幀、吐出什麼，只取決於「總共看過幾幀」，而不是這些幀怎麼被分批送來。所以 `torch.cat(outs + [flush])` 對任何切塊方式都是同一個 tensor — 包含長度為 0 的 chunk。改變的只有幀在各次呼叫之間的 *分佈*（每次呼叫吐出的幀數就是 `N(T)` 的差分）。測試用隨機切塊驗證這件事：`tests/conftest.py:42-49` 產生含 0 長度的隨機 chunk 序列；`tests/test_rnn.py:35-56` 連續餵 GRU 四個空 chunk，確認 hidden state 不受影響。

### 1.6 Steady-state 定理

**要證明什麼。** 令 $H$ = `min_hop`，每次呼叫餵 $H$ 個輸入幀，所以第 $m$ 次呼叫結束時 $T = mH$。定理說：warm-up 結束後，

1. 每個 node $n$ 每次呼叫吐出固定的 $H/S_n$ 幀；
2. 每個 state 在呼叫之間存的幀數固定；

所以每次呼叫裡所有 tensor 的 shape 都一樣。

**關鍵：$N_n(mH)$ 是 $m$ 的一次函數。** warm-up 之後，每個 node 都有一個整數 $c_n$ 使

$$N_n(mH) = \frac{H}{S_n}\, m + c_n$$

斜率 $H/S_n$ 是整數：把 $S_n$ 寫成最簡分數 $\mathrm{num}/\mathrm{den}$，$H/S_n = H \cdot \mathrm{den}/\mathrm{num}$，而 `min_hop` 的定義保證 $\mathrm{num} \mid H$（第 5 章 §1.6）。依拓撲順序，一個 node 一個 node 套 §1.2 表格的規則，就能看出每個 node 都是這個形式：

* **網路輸入**：$N = T = mH$，斜率 $H$（$S = 1$）。
* **pointwise / layout / RNN**：$N = N_{\mathrm{in}}$，照抄輸入。
* **window** $(k, s, \mathrm{pl})$：設輸入 $N_{\mathrm{in}} = \alpha m + \beta$，$\alpha = H/S_{\mathrm{in}}$。輸出的 $S = s \cdot S_{\mathrm{in}}$，所以 $\alpha/s = H/S$ 也是整數。整數倍的 $m$ 可以直接從 floor 裡提出來：

  $$N = \left\lfloor \frac{\mathrm{pl} + \alpha m + \beta - k_{\mathrm{fwd}}}{s} \right\rfloor + 1 = \frac{\alpha}{s}\, m + \left\lfloor \frac{\mathrm{pl} + \beta - k_{\mathrm{fwd}}}{s} \right\rfloor + 1$$

  這裡正是需要 $H$ 的地方：若 $\alpha/s$ 不是整數，floor 丟掉的小數部分會隨 $m$ 改變，$N$ 每次增加的量就會忽大忽小。
* **upsample** $f$：$N = f \cdot N_{\mathrm{in}}$，斜率 $f\alpha$。**transposed conv**：$N = s \cdot N_{\mathrm{in}} - p - h$，斜率 $s\alpha$。**crop**：$N = N_{\mathrm{in}} - c$，斜率不變。
* **sync**：$N = \min_i N_i$。各分支的 $S$ 相同（第 4 章 Eq. 11），所以斜率相同；斜率相同的直線取 min，就是截距最小的那條，仍是一次函數。

**warm-up 是什麼。** 上面省略了表格裡的 $\max(0, \cdot)$ 與 $\min(\cdot, h)$。$T$ 很小時它們會起作用：node 還沒吐出任何幀、`drop` 還沒丟完、`hold` 還沒裝滿。warm-up 就是這段期間；$T$ 夠大之後這些 $\max$ / $\min$ 都不再起作用，上面的一次式就成立。

**State 大小是常數。** 每個 state 的幀數都由這些計數組合而成，代入之後斜率互相抵消。以 window 的 FIFO 為例，設 $N = \frac{\alpha}{s} m + \gamma$：

$$\mathrm{pl} + N_{\mathrm{in}} - s N = \mathrm{pl} + (\alpha m + \beta) - s\left(\frac{\alpha}{s} m + \gamma\right) = \mathrm{pl} + \beta - s\gamma$$

與 $m$ 無關。其他 state 也一樣：`sync` $= N_i - N$ 是兩條同斜率的直線相減；transposed conv 的 `tail` 固定 $\tau$ 幀、`drop` $= \max(0, p - N_1)$ 最後變成 0、`hold` $= \min(N_2, h)$ 最後變成 $h$；crop 同理；RNN 的 `h` / `c` 本來就固定。

**每次呼叫的 shape 固定。** 第 $m + 1$ 次呼叫，node $n$ 吐出

$$N_n\big((m + 1)H\big) - N_n(mH) = \frac{H}{S_n}$$

幀，與 $m$ 無關；state 大小也不變，所以 `cat(state, x)` 之類的中間 tensor 長度也固定。這個 $H/S_n$ 就是報表的 `in/call` / `out/call` 欄（第 5 章練習 E3）。§3.3 用 CRNN 驗證：$H = 4$，$T = 4m$ 時 `c1`、`c2`、`pool` 的 $N$ 是 $2m - 1$、$2m - 2$、$m - 1$，斜率 $2, 2, 1 = 4/S$（$S = 2, 2, 4$），各 state 大小都是常數。

**hop 不是 $H$ 的倍數。** 每次餵 hop 幀，第 $m$ 次呼叫結束在 $T = m \cdot \mathrm{hop}$。令 $L = \operatorname{lcm}(\mathrm{hop}, H)$。每過 $L/\mathrm{hop}$ 次呼叫，$T$ 前進 $L$；$L$ 是 $H$ 的倍數，所以每個 $N_n$ 恰好增加整數 $L/S_n$，state 回到同樣的大小。因此大小以 $L/\mathrm{hop}$ 次呼叫為週期 **週期性變化**（實際週期可能更短）。但週期內每次呼叫吐出的幀數不可能固定：平均每次 $\mathrm{hop}/S_n$ 幀，不是整數時只能忽多忽少。例如 CRNN 用 $\mathrm{hop} = 3$：`pool` 的 $S = 4$，平均每次 $3/4$ 幀，只能在 0 與 1 之間輪流（§3.3）。結果仍然 exact，只是 shape 會變，所以 `analysis.py:406-406` 只發出警告。`tests/test_window.py:85-97` 斷言 hop 是 $H$ 的倍數時，warm-up 後 shape 固定。

### 1.7 Keeping 與 working buffer

* **keeping buffer** — 呼叫 *之間* 必須保存的 bytes：所有 state 的大小加總（`analysis.py:73-79`），同時報告 steady state 與 warm-up 期間的最大值。這是嵌入式部署時必須常駐的記憶體。
* **working buffer** — 一次 steady-state 呼叫 *期間*，同時存活的 tensor storage 的峰值 bytes。它是實際跑一次 `forward_gm` 量出來的（`report.py:37-75`，第 14 章）：先餵幾次讓 state 進入 steady state，再用一個 `fx.Interpreter` 子類別記錄每個 node 輸出占用的 storage；view 共用 storage，不重複計算。報表同時回報峰值發生在哪個 node（CRNN 是 `c2__stream`）。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| 每種 kind 的 `N(T)` | `streamization/analysis.py:189-271` `_pass_counts` | 每個 node 一個陣列 |
| placeholder / pointwise | `analysis.py:198-200, 209-210` | `T`、`N_in` |
| window 計數與 FIFO 大小 | `analysis.py:217-222` | `k_fwd`、`pl + N_in − s·N` |
| `k_fwd` | `streamization/temporal.py:48-51` | `max(k_eff, s)` |
| padding 值 | `streamization/temporal.py:37`、`registry/handlers/window.py:127, 152` | `NEG_INF if kind == "max" else 0.0` |
| convT / upsample / crop / rnn | `analysis.py:223-268` | `tail`、`drop`、`hold`、`h`/`c` |
| init / steady / max | `analysis.py:181-186` `_mk_state`、`temporal.py:73-76` | `frames[T_steady]`、`frames.max()` |
| bytes | `temporal.py:77-91` | 幀數 × 每幀元素數 × dtype 大小 |
| 初始 state | `streamization/temporal.py:172-186` `init_state` | `torch.full(shape, init_value)` |
| `T_max`、`T_steady` | `analysis.py:381-384` | 第 11 章 |
| hop 警告 | `analysis.py:406-406` | 非倍數 → 週期性 |
| forward 與 flush 的 window | `streamization/builder.py:266-287` `emit_window` | 第 12 章 §1.6 |
| keeping bytes | `analysis.py:73-79` | steady / max |
| working bytes | `streamization/report.py:37-75` `measure_working_buffer` | 先 warm-up，再量一次呼叫 |
| 測試 | `tests/test_analysis.py:33-46`、`tests/test_window.py:30-38, 53-56, 85-97`、`tests/test_rnn.py:35-56`、`tests/conftest.py:42-49` | |
| zoo | `model_zoo/pool.py:43-52` `maxpool_dilated_negative_input` | 全負輸入、`−inf` padding |

**window 的計數與 FIFO 大小。** 這幾行在 `_pass_counts(node, info, infos, T, T_steady, states)` 裡。`analyze()` 依拓撲順序對每個 node 呼叫它一次，一次處理一個 node：

* `info`：**目前這個 node** 的 `NodeInfo`。`NodeInfo` 是分析替每個 node 保存的一筆紀錄（`temporal.py`，第 7 章 §2.4），這裡用到的欄位有：`spec`（這個 node 的 `TemporalSpec`，存 `k_fwd`、`s`、`pl`、`pad_value`）、`shape` / `dtype`（用 example input 跑出來的 tensor 形狀與型別），以及 `counts`（這個 node 的 `N(T)`，就是這段程式碼要算出來填進去的）。
* `src`：**這個 node 的輸入** 的 `NodeInfo`。`_time_inputs(node, infos)` 列出 node 所有帶時間軸的輸入，每項是 `(NodeInfo, 時間維)`；window 只有一個輸入，`src, src_t = ins[0]` 就是它（`analysis.py:201-205`）。`N_in = src.counts` 就是輸入已經算好的 `N(T)` 陣列。
* `src_t`：`src` 的 tensor 中哪一維是時間軸，例如 `(B, C, T)` 的 layout 就是 2。
* `states`：整個 graph 共用的 state 清單，每個 node 把自己的 state 加進去。

以 §3.1 小模型的第二層 `_2 = Conv1d(4, 1, k=3, p=1)` 為例：`info` 是 `_2` 的紀錄（輸出 shape `(1, 1, 12)`）；`src` 是它的輸入，也就是 ReLU `_1` 的紀錄（shape `(1, 4, 12)`，`counts = [0, 0, 1, 2, 3, …]`）；`src_t = 2`。

`N_in` 是陣列（每個 `T` 一格），所以下面每一行都一次算完所有的 `T`：

```python
# streamization/analysis.py:217-222
elif k is Kind.WINDOW:
    N = np.maximum(0, (spec.pl + N_in - spec.k_fwd) // spec.s + 1)
    info.counts = N
    frames = spec.pl + N_in - spec.s * N
    states.append(_mk_state(sname("fifo"), node.name, "fifo", src.shape, src_t, src.batch_dim, src.dtype,
                            frames, spec.pl, spec.pad_value, T_steady, _frame_numel(src.shape, src_t)))
```

做了三件事，對應 §1.2 表格的 window 那一列：

1. `N = …`、`info.counts = N`：算出這個 node 的 `N(T)`，存進 `info`；下游 node 會把它當成自己的 `N_in`。
2. `frames = …`：FIFO 在每個 `T` 存幾幀，就是 `frames(T) = pl + N_in − s·N`。
3. `states.append(_mk_state(…))`：登記這個 FIFO。`_mk_state` 產生的是一個 `StateSpec`，**只是描述，不是 tensor**：名稱（`sname` 產生，如 `s0_c1_fifo`）、角色 `fifo`、符號 shape（時間維換成 `'T'`、batch 維換成 `'B'`）與 dtype、初始內容（`pl` 幀 `pad_value`），以及從 `frames` 讀出的三個大小（下面）。FIFO 存的是 *輸入* 的幀，所以 shape、dtype 與每幀元素數（`_frame_numel`）都取自 `src`，不是這個 node 的輸出：上例 `_2` 的 FIFO `s1__2_fifo` 是 `('B', 4, 'T')`，每幀 4 個元素（輸入 `_1` 的 4 個 channel），而不是輸出的 1 個。

真正的 tensor 要到執行時才建立：`init_state()` 依每個 `StateSpec` 用 `torch.full` 做出 `init_frames` 幀、值為 `init_value` 的初始 state（`temporal.py:172-186`），之後每次呼叫由串流 graph 更新。

**每個 state 的三個大小。** `_mk_state` 不自己算幀數：它收下呼叫者算好的 `frames` 陣列與 `init_frames`，在 `return` 的最後兩行讀出三個大小，其餘參數原封不動存進 `StateSpec`：

```python
# streamization/analysis.py:181-186
def _mk_state(name, owner, role, shape, time_dim, batch_dim, dtype, frames: np.ndarray, init_frames: int,
              init_value: float, T_steady: int, frame_numel: int) -> StateSpec:
    return StateSpec(name=name, owner=owner, role=role, time_dim=time_dim,
                     shape=_state_shape(shape, time_dim, batch_dim), dtype=dtype,
                     init_frames=int(init_frames), init_value=init_value,
                     steady_frames=int(frames[T_steady]), max_frames=int(frames.max()), frame_numel=frame_numel)
```

三個大小對應 `return` 裡的三個參數。以上面 window 的呼叫為例（`_mk_state(…, frames, spec.pl, spec.pad_value, T_steady, …)`）：

| `StateSpec` 欄位 | `_mk_state` 裡怎麼算 | window 的 fifo 傳進去的值 | 結果 |
|---|---|---|---|
| `init_frames` | `int(init_frames)`，照抄參數 | `init_frames = spec.pl` | `pl` |
| `steady_frames` | `int(frames[T_steady])`，取陣列在 `T_steady` 那一格 | `frames = pl + N_in − s·N`（整個陣列）、`T_steady` | `pl + N_in(T_max) − s·N(T_max)` |
| `max_frames` | `int(frames.max())`，取陣列的最大值 | 同一個 `frames` | 所有 `T` 中 `pl + N_in(T) − s·N(T)` 的最大值 |

只有 `init_frames` 是呼叫者直接指定的（window 是 `pl` 幀 padding）；另外兩個都從同一個 `frames` 陣列讀出，一個取 `T_steady` 那一格，一個取最大值。以 §1.2 的 `_0 = Conv1d(k=3, s=1, pl=1)` 為例：傳進 `init_frames = 1`、`frames = [1, 2, 2, 2, …]`，得到 init 1、steady 2、max 2。

`T_steady` 就是 `T_max`（`analysis.py:383`）。

**`T_max` 不保證已進入 steady state。** `T_max` 是一個經驗公式：`max(4·hop, 2·⌈span⌉ + 2·hop, 64)`，再往上取到 hop 的倍數，其中 `span` 是所有 node 中最大的 `b − a`（`analysis.py:378-382`）。它假設 warm-up 不會比這個長度久。大多數模型成立：`a ≤ 0` 時 `span ≥ b`，而 warm-up 通常由 lookahead `b` 決定。但有兩種 op 會讓 `a`、`b` 一起往右移，`span` 很小、warm-up 卻很長：

* **開頭裁切** `x[..., c:]`：`conv(x)[..., 100:]` 的 `span = 2`、`T_max = 64`，但 `drop` 要到 `T = 101` 才丟完。報表因此說 steady 是 37 幀（實際 0），steady keeping buffer 53 bytes（實際 16）。
* **padding 大於 `k − 1` 的 transposed conv**（PyTorch 接受）：`ConvTranspose1d(k=3, s=1, p=100)` 的 `T_max = 64`，但 `hold` 要到 `T = 100` 之後才開始裝，`T = 199` 才裝滿 98 幀。報表卻說 `hold` steady 0、max 0（`max_frames` 只看 `T ≤ T_max`），steady keeping buffer 52 bytes，實際是 800，**低估** 了常駐記憶體。

受影響的只有分析報出的 `steady_frames`、`max_frames` 與 keeping bytes。串流 graph 每次呼叫都在執行時用 `size` / `min` 算長度，不使用 `T_max`，所以輸出仍然 exact，state 的實際大小也正確。強迫模擬跑得更久（例如 `hop = 64`，使 `T_max = 256`），上面兩個例子的數字就都正確了。

**forward 與 flush 的差別。** 串流 graph 裡一個 window 每次呼叫做的事（第 12 章 §1.6 會對應到程式碼）：

```
buf   = cat(FIFO, 新的幀)
buf   = buf 後面接 pr 幀 padding           ← 只有 flush
L     = len(buf)
n_out = max(0, (L − k) // s + 1)           ← forward 用 k_fwd，flush 用 k_eff
輸出 = 計算結果的前 n_out 幀
consumed = n_out · s                       ← flush 時再夾到不超過 L
新 FIFO = buf 丟掉前 consumed 幀
```

## 3. 手算範例

### 3.1 兩層 conv 小模型：`N(T)`、FIFO 成長、與切塊無關

```python
import warnings; warnings.simplefilter("ignore")
import torch, torch.nn as nn
from streamization import streamize
torch.manual_seed(0)
m = nn.Sequential(nn.Conv1d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv1d(4, 1, 3, padding=1)).eval()
x = torch.randn(1, 1, 12)
r = streamize(m, x)
print([(s.name, s.role, s.init_frames, s.steady_frames, s.max_frames) for s in r.state_specs])
print([tuple(t.shape) for t in r.init_state()])
an = r.analysis.analysis
for n in an.order:
    i = an.infos[n]
    if i.counts is not None: print(f"N(T) {n:8s}", i.counts[:9].tolist())
```

```
[('s0__0_fifo', 'fifo', 1, 2, 2), ('s1__2_fifo', 'fifo', 1, 2, 2)]
[(1, 1, 1), (1, 4, 1)]
N(T) input_1  [0, 1, 2, 3, 4, 5, 6, 7, 8]
N(T) _0       [0, 0, 1, 2, 3, 4, 5, 6, 7]
N(T) _1       [0, 0, 1, 2, 3, 4, 5, 6, 7]
N(T) _2       [0, 0, 0, 1, 2, 3, 4, 5, 6]
```

手算 `_0`（`k=3, s=1, pl=1`）：`N = max(0, (1 + T − 3) // 1 + 1) = max(0, T − 1)`；FIFO `= 1 + T − N = 2`（`T ≥ 1`；init 是 1 幀 0 padding）。`_2` 看到 `N_in = T − 1`、吐出 `T − 2`：輸出落後 `b = 2` 幀，正如閉式解 `⌊(T − 1 − 2)/1⌋ + 1 = T − 2`。

用 runner 每次餵 3 幀。`r.runner()` 建立一個保存 state 的小物件；`feed(chunk)` 呼叫一次 `forward_gm` 並更新 `run.states`；`flush()` 呼叫 `flush_gm`，然後把 state 重設回初始值，準備處理下一段序列：

```python
run = r.runner()
for i in range(0, 12, 3):
    y = run.feed(x[..., i:i+3]); print(f"feed [{i}:{i+3}] -> out {y.shape[-1]} states {[tuple(s.shape) for s in run.states]}")
t = run.flush(); print("flush -> out", t.shape[-1], "states after reset", [tuple(s.shape) for s in run.states])
```

```
feed [0:3] -> out 1 states [(1, 1, 2), (1, 4, 2)]
feed [3:6] -> out 3 states [(1, 1, 2), (1, 4, 2)]
feed [6:9] -> out 3 states [(1, 1, 2), (1, 4, 2)]
feed [9:12] -> out 3 states [(1, 1, 2), (1, 4, 2)]
flush -> out 2 states after reset [(1, 1, 1), (1, 4, 1)]
```

`1 + 3 + 3 + 3 + 2 = 12` 幀。FIFO 在第一次呼叫後就到達 steady 的 2 幀，之後不再改變（`min_hop = 1`，任何 hop 都是倍數）。換一種切法，中間夾一個空 chunk：

```python
run = r.runner(); outs = [run.feed(x[..., a:b]) for a, b in [(0, 1), (1, 1), (1, 6), (6, 12)]]; tail = run.flush()
print([o.shape[-1] for o in outs], tail.shape[-1], torch.allclose(torch.cat(outs + [tail], -1), m(x), rtol=1e-5, atol=1e-6))
```

```
[0, 0, 4, 6] 2 True
```

累計餵了 `T = 1, 1, 6, 12` 幀，`N_out(T) = T − 2` 分別是 `0, 0, 4, 10`，所以每次呼叫吐 `0, 0, 4, 6` 幀，再由 `flush` 吐最後 2 幀：每次呼叫的數量就是 `N(T)` 的差分。

### 3.2 為什麼 `flush()` 不能用「輸入補零」取代

比較三種做法和 offline 結果的最大誤差：每個 chunk 各自跑 offline 模型（第 1 章的錯誤做法）、在輸入後面補 2 幀 0 來代替 flush，以及真正的串流（`runner().run(x)` = 逐 chunk `feed` 再 `flush`）：

```python
naive = torch.cat([m(x[..., i:i+3]) for i in range(0, 12, 3)], -1)
print((naive - m(x)).abs().max().item())
run = r.runner(); ys = [run.feed(x), run.feed(torch.zeros(1, 1, 2))]
print((torch.cat(ys, -1) - m(x)).abs().max().item())
print((r.runner().run(x) - m(x)).abs().max().item())
print("pad(cat, [0, 1])" in r.forward_gm.code, "pad(cat, [0, 1])" in r.flush_gm.code)
```

```
0.20094449818134308
0.12808318436145782
2.9802322387695312e-08
False True
```

補兩幀 0 確實產生了缺少的 2 幀，但錯了 `0.128`：第二層 conv 應該看到 0 padding，實際看到的卻是 `relu(conv1(0) + bias)`。真正的串流只有浮點誤差。最後一行確認：只有 flush graph 在第一層的 `cat` 之後補上本層的 right padding（`pad(cat, [0, 1])`）。

max-pooling 的 FIFO 用 `−inf` 起始：

```python
mp = nn.Sequential(nn.MaxPool1d(3, stride=2, padding=1)).eval()
rp = streamize(mp, -torch.rand(1, 2, 31) - 3.0)
print(rp.init_state()[0].tolist(), rp.state_specs[0].init_value)
```

```
[[[-inf], [-inf]]] -inf
```

（`tests/test_window.py:53-56` 與 `model_zoo/pool.py:43-52` 用全負的輸入串流，如果誤用 0 padding 就一定會出錯。）

### 3.3 CRNN：warm-up、steady state、keeping bytes

```python
import sys; sys.path.insert(0, "examples")
import torch.fx as fx
from crnn import CRNN
c = CRNN().eval(); xc = torch.randn(1, 1, 256); rc = streamize(fx.symbolic_trace(c), xc)
ac = rc.analysis.analysis; print(ac.T_max, ac.hop)
for n in ("x", "c1", "relu", "c2", "add", "pool", "gru"):
    print(f"N(T) {n:5s}", ac.infos[n].counts[:13].tolist())
print("pool FIFO", (ac.infos["add"].counts - 2 * ac.infos["pool"].counts)[:13].tolist())
```

```
64 4
N(T) x     [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
N(T) c1    [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
N(T) relu  [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
N(T) c2    [0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
N(T) add   [0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
N(T) pool  [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2]
N(T) gru   [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2]
pool FIFO [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0]
```

逐層手算：

* `c1`（`k=5, s=2, pl=2`）：`N = (2 + T − 5)//2 + 1 = (T − 3)//2 + 1`，第一幀在 `T = 3`（`b = 2`：第 0 幀需要輸入到 2）。
* `c2`（`k=3, pl=1`，輸入 `N_c1`）：`N = N_c1 − 1`，第一幀在 `T = 5`（`b = 4`）。`add` 跟著較慢的 `c2`（第 4 章）。
* `pool`（`k=2, s=2, pl=0`，輸入 `N_add`）：`N = N_add // 2`，第一幀在 `T = 7`（`b = 6`）。它的 FIFO 是 `N_add − 2·N_pool`，也就是 `N_add` 除以 2 的餘數：最後一行的 `0, 1, 1, 0, 0, 1, 1, …`。

在 `T = 4m` 時三者是 `2m − 1`、`2m − 2`、`m − 1` — `m` 的一次函數，斜率 `2, 2, 1 = 4/S`（§1.6）。`T = 4m` 的 state 大小：`c1` fifo `2 + 4m − 2(2m − 1) = 4`；`c2` fifo `1 + (2m − 1) − (2m − 2) = 2`；sync `(2m − 1) − (2m − 2) = 1`；`pool` fifo `(2m − 2) − 2(m − 1) = 0`（但其他 `T` 會是 1，所以 `max = 1`）。Bytes：`4·1·4 + 2·8·4 + 1·8·4 + 0 + 16·4 = 16 + 64 + 32 + 0 + 64 = 176` steady，加上 pool 在其他時刻多出的那 1 幀（`8·4 = 32`）是 `208` max — 就是 `report.txt:16` 的 `keeping buffer = 176 bytes (steady), 208 bytes (max during warm-up)`。用 runner 看：

```python
run = rc.runner(); print([tuple(s.shape) for s in run.states])
for k in range(3):
    y = run.feed(xc[..., 4*k:4*k+4]); print(f"call {k}: out {y.shape[1]} states {[tuple(s.shape) for s in run.states]}")
```

```
[(1, 1, 2), (1, 8, 1), (1, 8, 0), (1, 8, 0), (1, 1, 16)]
call 0: out 0 states [(1, 1, 4), (1, 8, 2), (1, 8, 1), (1, 8, 0), (1, 1, 16)]
call 1: out 1 states [(1, 1, 4), (1, 8, 2), (1, 8, 1), (1, 8, 0), (1, 1, 16)]
call 2: out 1 states [(1, 1, 4), (1, 8, 2), (1, 8, 1), (1, 8, 0), (1, 1, 16)]
```

初始 state 就是各層的 padding（`c1` 2 幀、`c2` 1 幀）、空的 sync 與 pool FIFO，以及 GRU 的 `(1, B, 16)` hidden state；一次呼叫後每個 FIFO 就到達 steady 大小，之後維持不變。

若 `hop = 3`（不是 4 的倍數），`streamize` 會警告，而每次呼叫的（輸出幀數、`c1` fifo、sync、pool fifo）以 `lcm(3, 4)/3 = 4` 次呼叫為週期：

```python
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    r3 = streamize(fx.symbolic_trace(c), xc, hop=3)
print([str(m.message) for m in w if "hop" in str(m.message)])
run = r3.runner(); out = []
for k in range(9):
    y = run.feed(xc[..., 3*k:3*k+3]); st = run.states
    out.append((y.shape[1], st[0].shape[-1], st[2].shape[-1], st[3].shape[-1]))
print(" ".join(f"({p},{q},{u},{v})" for p, q, u, v in out))
```

```
['hop=3 is not a multiple of the minimal hop 4: per-call shapes will not be constant']
(0,3,1,0) (0,4,1,1) (1,3,1,1) (1,4,1,0) (1,3,1,0) (0,4,1,1) (1,3,1,1) (1,4,1,0) (1,3,1,0)
```

結果仍然 exact，只是 shape 每 4 次呼叫（12 幀）重複一次。

## 4. 練習

**E1.** 對 CRNN，直接用閉式解 `max(0, ⌊(T − 1 − b)/S⌋ + 1)`（`pool` 的 `S = 4, b = 6`）算出 `T = 0..12` 的 `N_pool(T)`，並與 §3.3 的模擬比較。

<details><summary>參考解答</summary>

`⌊(T − 7)/4⌋ + 1`：`T ≤ 6 → 0`；`T = 7..10 → 1`；`T = 11, 12 → 2`。與模擬 `[0,0,0,0,0,0,0,1,1,1,1,2,2]` 完全相同。閉式解對一串 window 成立；遇到合流、transposed conv 與 crop 時需要 `_pass_counts`，因為那時 `N(T)` 裡有 `min` 或 `hold` / `drop` 項。
</details>

**E2.** 預測 CRNN 以 8 幀 chunk（是 4 的倍數）餵入時每次呼叫的輸出幀數，再預測 6 幀 chunk 的情況。用 `rc.runner()` 驗證。

<details><summary>參考解答</summary>

8 幀：`N_out(8m) = ⌊(8m − 7)/4⌋ + 1 = 2m − 1` → 每次 `1, 2, 2, 2, …`（第一次 1，之後每次 2）。6 幀：`N_out(6m) = ⌊(6m − 7)/4⌋ + 1 = 0, 2, 3, 5, 6, 8, …` → 每次 `0, 2, 1, 2, 1, 2, …`，以 2 次呼叫為週期（`lcm(6, 4)/6 = 2`）。runner 印出的正是 `[1, 2, 2, 2, 2, 2]` 與 `[0, 2, 1, 2, 1, 2]`。
</details>

**E3.** `k_fwd = max(k_eff, s)`（`temporal.py:48-51`）。以 `Conv1d(k=1, s=2)` 為例，FIFO 裡有 3 幀（第 0、1、2 幀）時，用 `k_eff = 1` 與用 `k_fwd = 2` 計數各吐幾幀？前者為什麼是錯的？

<details><summary>參考解答</summary>

用 `k_eff = 1`：`(3 − 1)//2 + 1 = 2` 幀（讀第 0、2 幀），然後要消耗 `2·2 = 4` 幀 — 但 FIFO 只有 3 幀，第 3 幀還沒到。消耗掉還沒到的幀，下一次呼叫送來的第 3 幀就會被當成新區塊的開頭，之後每一幀都錯位一格。用 `k_fwd = 2`：`(3 − 2)//2 + 1 = 1` 幀（讀第 0 幀），消耗 2 幀，FIFO 留下第 2 幀；下一次第 3 幀到了，`(2 − 2)//2 + 1 = 1`，讀第 2 幀，一切對齊。只有在 `flush` 時（不會再有新幀）才改用真正的 `k_eff`，並把消耗量夾到 FIFO 長度以內（第 12 章練習 E2；`tests/test_window.py:15` 的 `k < s` 設定）。
</details>

**E4.** 為什麼 working buffer 要在 warm-up *之後* 量（`report.py:48-55`），而不是在第一次呼叫時量？

<details><summary>參考解答</summary>

第一次呼叫時各 FIFO 只有 padding，好幾個 node 吐 0 幀，同時存活的 tensor 比 steady state 小，量出來會低估。`measure_working_buffer` 先餵 `min(64, ⌈(⌊lookahead⌋ + 1)/hop⌉ + 2)` 個 hop 大小的 chunk，讓每個 state 都到達 steady 大小，再追蹤一次有代表性的呼叫。相對地，keeping buffer 同時報告 steady 與最大值，因為某些 state 在 warm-up 或週期中可能 *更大*（`max_frames`，例如 CRNN 的 pool FIFO）。
</details>

## 下一章

[第 7 章 — Pipeline 與資料結構](ch07_pipeline_and_data_structures_zh.md)：Part II 開始依 pipeline 順序讀原始碼 — 逐步拆解 `streamize()`、`Kind`、`TemporalSpec`、`StateSpec`、`NodeInfo`、`StreamizeResult`。
