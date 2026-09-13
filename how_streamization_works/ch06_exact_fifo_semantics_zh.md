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

令 `T` 為目前總共餵入的網路輸入幀數，`N(T)` 為某個 node 到目前為止吐出的幀數，`N_in(T)` 為它的輸入 node 吐出的幀數。分析的第二個 pass `_pass_counts`（`analysis.py:189-271`）對 `T = 0, 1, …, T_max` 逐一算出每個 node 的 `N(T)`，存成 NumPy 陣列；`T_max` 是一個足夠長、保證已進入 steady state 的模擬長度（第 11 章）。它依拓撲順序處理 node，每種 `Kind` 一條規則，由輸入的 `N_in` 算出自己的 `N`：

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

**state 的三個大小**從這些陣列讀出（`_mk_state`，`analysis.py:181-186`）：`init_frames` 是呼叫開始前的幀數（window 是 `pl` 幀 padding；`drop` 是還要丟的 `p` / `c` 幀；其他是 0），`steady_frames = frames[T_max]`（已進入 steady state），`max_frames = frames.max()`（warm-up 期間可能比 steady 大）。bytes 就是幀數 × 每幀元素數 × dtype 大小（`temporal.py:77-91`）。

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

每個 node 吐出幾幀、吐出什麼，只取決於「總共看過幾幀」，而不是這些幀怎麼被分批送來。所以 `torch.cat(outs + [flush])` 對任何切塊方式都是同一個 tensor — 包含長度為 0 的 chunk。改變的只有幀在各次呼叫之間的 *分佈*（每次呼叫吐出的幀數就是 `N(T)` 的差分）。測試用隨機切塊驗證這件事：`tests/conftest.py:21-28` 產生含 0 長度的隨機 chunk 序列；`tests/test_rnn.py:35-56` 連續餵 GRU 四個空 chunk，確認 hidden state 不受影響。

### 1.6 Steady-state 定理

令 `H = min_hop`，每次餵 `H` 幀，也就是只看 `T = m·H`。過了 warm-up 之後，每個 node 的 `N(m·H)` 都是 `m` 的一次函數，斜率 `H / S_n` — 由 `min_hop` 的定義（第 5 章），這是整數。每個 state 的大小都是這類計數的差（`fifo = pl + N_in − s·N`、`sync = N_i − N`、`hold = min(N2, h)` …），斜率互相抵消，所以 **warm-up 之後 state 大小固定，每次呼叫的 shape 也固定**。

若 hop 不是 `H` 的倍數，大小會以 `lcm(hop, H) / hop` 次呼叫為週期 **週期性變化** — 結果仍然 exact，只是 shape 會變（`analysis.py:313-315` 只發出警告；§3.3 有 `hop = 3` 的例子）。`tests/test_window.py:85-97` 斷言 warm-up 後 shape 固定。

### 1.7 Keeping 與 working buffer

* **keeping buffer** — 呼叫 *之間* 必須保存的 bytes：所有 state 的大小加總（`analysis.py:73-79`），同時報告 steady state 與 warm-up 期間的最大值。這是嵌入式部署時必須常駐的記憶體。
* **working buffer** — 一次 steady-state 呼叫 *期間*，同時存活的 tensor storage 的峰值 bytes。它是實際跑一次 `forward_gm` 量出來的（`report.py:37-75`，第 14 章）：先餵幾次讓 state 進入 steady state，再用一個 `fx.Interpreter` 子類別記錄每個 node 輸出占用的 storage；view 共用 storage，不重複計算。報表同時回報峰值發生在哪個 node（CRNN 是 `c2__stream`）。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| 每種 kind 的 `N(T)` | `streamization/analysis.py:189-271` `_pass_counts` | 每個 node 一個陣列 |
| placeholder / pointwise | `analysis.py:194-196, 205-206` | `T`、`N_in` |
| window 計數與 FIFO 大小 | `analysis.py:217-222` | `k_fwd`、`pl + N_in − s·N` |
| `k_fwd` | `streamization/temporal.py:48-51` | `max(k_eff, s)` |
| padding 值 | `streamization/temporal.py:37`、`registry.py:310, 335` | `NEG_INF if kind == "max" else 0.0` |
| convT / upsample / crop / rnn | `analysis.py:223-268` | `tail`、`drop`、`hold`、`h`/`c` |
| init / steady / max | `analysis.py:181-186` `_mk_state`、`temporal.py:64-67` | `frames[T_steady]`、`frames.max()` |
| bytes | `temporal.py:77-91` | 幀數 × 每幀元素數 × dtype 大小 |
| 初始 state | `streamization/temporal.py:163-177` `init_state` | `torch.full(shape, init_value)` |
| `T_max`、`T_steady` | `analysis.py:329-332` | 第 11 章 |
| hop 警告 | `analysis.py:313-315` | 非倍數 → 週期性 |
| forward 與 flush 的 window | `streamization/builder.py:363-375` `emit_window` | 第 12 章 §1.6 |
| keeping bytes | `analysis.py:73-79` | steady / max |
| working bytes | `streamization/report.py:37-75` `measure_working_buffer` | 先 warm-up，再量一次呼叫 |
| 測試 | `tests/test_analysis.py:33-46`、`tests/test_window.py:30-38, 53-56, 85-97`、`tests/test_rnn.py:35-56`、`tests/conftest.py:21-28` | |
| zoo | `model_zoo/pool.py:43-52` `maxpool_dilated_negative_input` | 全負輸入、`−inf` padding |

**window 的計數與 FIFO 大小**，就是 §1.2 表格的 window 那一列。`N_in` 是輸入 node 的 `counts` 陣列，`spec` 是這個 node 的 `TemporalSpec`（`pl`、`s`、`k_fwd`、`pad_value`）；因為 `N_in` 是陣列，這幾行一次算完所有的 `T`：

```python
# streamization/analysis.py:217-222
elif k is Kind.WINDOW:
    N = np.maximum(0, (spec.pl + N_in - spec.k_fwd) // spec.s + 1)
    info.counts = N
    frames = spec.pl + N_in - spec.s * N
    states.append(_mk_state(sname("fifo"), node.name, "fifo", src.shape, src_t, src.batch_dim, src.dtype,
                            frames, spec.pl, spec.pad_value, T_steady, _frame_numel(src.shape, src_t)))
```

`frames` 是每個 `T` 的 FIFO 幀數；`_mk_state` 把它包成一個 `StateSpec`：名稱（`sname` 產生，如 `s0_c1_fifo`）、角色 `fifo`、tensor 的 shape 與 dtype、初始幀數 `pl`、初始值 `pad_value`，以及每幀的元素數（`_frame_numel`）。

**每個 state 的三個大小**：

```python
# streamization/analysis.py:181-186
def _mk_state(name, owner, role, shape, time_dim, batch_dim, dtype, frames: np.ndarray, init_frames: int,
              init_value: float, T_steady: int, frame_numel: int) -> StateSpec:
    return StateSpec(name=name, owner=owner, role=role, time_dim=time_dim,
                     shape=_state_shape(shape, time_dim, batch_dim), dtype=dtype,
                     init_frames=int(init_frames), init_value=init_value,
                     steady_frames=int(frames[T_steady]), max_frames=int(frames.max()), frame_numel=frame_numel)
```

`T_steady` 就是 `T_max`（`analysis.py:331`）。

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
