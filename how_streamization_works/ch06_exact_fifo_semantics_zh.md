# 第 6 章 — Exact FIFO 語意：lookahead、warm-up、flush、steady state

[← 回大綱](table_of_content_zh.md) · English: [ch06_exact_fifo_semantics.md](ch06_exact_fifo_semantics.md) · 下一章：[第 7 章 — Pipeline 與資料結構](ch07_pipeline_and_data_structures_zh.md)

## 目標

* 精確陳述本 repo 的串流契約：每個 temporal node 都是一個 FIFO，初始內容是它的 left padding，只吐出「已完全確定」的幀。
* 知道每種 `Kind` 在看過 `T` 個網路輸入幀後的吐出幀數 `N(T)`，以及 state 大小（init / steady / max）如何由它導出。
* 理解 lookahead（前瞻）與 warm-up（暖機），為何 `flush()` 必須注入每一層「自己的」right padding，為何結果與切塊方式無關，
  以及 steady-state（穩態）定理（在 `min_hop` 的倍數下 shape 固定）。
* 分辨 **keeping** buffer（呼叫之間攜帶的）與 **working** buffer（單次呼叫中的峰值）。

先備知識：[第 3 章](ch03_receptive_field_single_path_zh.md)（`S, a, b`）、[第 5 章](ch05_fractional_rates_and_min_hop_zh.md)（`min_hop`）。

## 1. 觀念

### 1.1 契約（README "Semantics"）

每個 temporal node 都保有一個 **input FIFO**，初始內容是該層的 **left padding** — conv / average pool / `F.pad` 是 `pl` 幀
的零，max-pooling 是 `pl` 幀的 `−inf`（對負數輸入而言，零會是錯誤的最大值）。每次呼叫它把新幀接在後面，吐出所有「由目前
看到的內容就能 **完全確定**」的輸出幀，其餘留著。沒有任何東西被重算，也沒有任何東西被猜測；這就是串流對任何切塊都精確的原因。

### 1.2 一個 node 吐了幾幀？`N(T)`

令 `T` 為目前餵入的網路輸入幀數，`N_in(T)` 為該 node 的輸入已產生的幀數。`_pass_counts`（`analysis.py:189-271`）以 NumPy
陣列模擬 `T = 0 .. T_max` 的 `N(T)`，每種 `Kind` 一條規則：

| kind | `N(T)` | state 及其大小 |
|---|---|---|
| placeholder | `T` | — |
| pointwise / layout | `N_in` | — |
| window `(k, s, pl)` | `max(0, (pl + N_in − k_fwd) // s + 1)`，`k_fwd = max(k_eff, s)` | `fifo`：`pl + N_in − s·N` 幀；init `pl` |
| sync | `min_i N_i` | `sync_<branch>`：`N_i − N` 幀（第 4 章） |
| convT `(k, s, p, op)` | `N1 = s·N_in`，`N2 = max(0, N1 − p)`，`N = max(0, N2 − h)` | `tail`（固定 `tau`）、`drop`（`max(0, p − N1)`，int8）、`hold`（`min(N2, h)`） |
| upsample `f` | `f · N_in` | — |
| crop head `c` | `max(0, N_in − c)` | `drop`：`max(0, c − N_in)` |
| crop tail `c` | `max(0, N_in − c)` | `hold`：`min(N_in, c)` |
| rnn | `N_in` | `h`（`c`）：固定大小的 hidden state |

window 的規則就是 offline 的輸出長度公式套在長度 `pl + N_in` 的 buffer 上，**不含 right padding**（那是 `flush` 的工作），
並以 `k_fwd` 取代 `k_eff`，使得 kernel 比 stride 小時不會消耗還沒完整看到的幀。對一串 window 而言，模擬結果與閉式解
`N(T) = max(0, ⌊(T − 1 − b) / S⌋ + 1)` 一致（`tests/test_analysis.py:39-46`）：輸出幀 `j` 一旦 `T − 1 ≥ j·S + b`
（它的最後一個輸入幀到了）就存在。

state 的大小從這些陣列讀出：`init_frames` 是 padding（`pl`，計數器類則是 `p` / `c`），`steady_frames = frames[T_max]`，
`max_frames = frames.max()`（`analysis.py:181-186`）。bytes 由每幀元素數與 dtype 算出（`temporal.py:77-82`）。

### 1.3 Lookahead 與 warm-up

輸出 node 的 lookahead 是 `b`：它的第 `j` 幀需要輸入到 `j·S + b`。餵了 `T` 幀後網路已吐出 `⌊(T − 1 − b)/S⌋ + 1` 幀 —
所以最前面 `b` 幀輸入 **什麼都不會產生**（CRNN 的第一次 4 幀呼叫吐 0 幀，因為 `b = 6`），之後每 `S` 個輸入吐 1 幀。
在這段 warm-up 裡各 FIFO 從 `init` 長到 `steady`；有些 state 會超過（`max > steady`，例如 CRNN 的 `s3_pool_fifo`
在 `T` 為奇數時持有 1 幀、偶數時 0 幀）。

`b` 是 graph 的性質，不是任務的性質：*實際* latency 還取決於每個輸出幀被訓練成描述哪個時間。把訓練 label 平移 `d` 幀，
latency 就是 `b − d`；`d = b` 時模型就是 causal 的。[第 19 章](ch19_lookahead_vs_latency_label_shift_zh.md) 會完整推導。

### 1.4 `flush()`：逐層注入 right padding

串流結尾時最後 `b` 個輸出幀還沒出來：offline 模型是靠讀取它的 **right padding** 產生的。`flush_gm` 是第二張圖，其中每個
window op 先把自己的 `pr` 個 padding 幀接到 buffer 尾端，並改用 `k_eff` 而非 `k_fwd` 計數（`builder.py:364-367`）；
transposed conv 釋放它的 tail；crop 釋放它的 `hold`。這 **不等於** 把網路輸入補 `lookahead` 幀的零再多呼叫一次
`forward`：較深層的 padding 必須是零，但經過 `conv1 + bias + ReLU` 後，補進來的輸入幀變成 `relu(bias) ≠ 0`
（`tests/test_window.py:30-38` 把所有 bias 設為 1 就是為了抓這個）。3.2 節會量這個誤差。

### 1.5 與切塊方式無關

因為每個 node 吐幀只取決於「看過幾幀」，而不是這些幀怎麼被送來，`torch.cat(outs + [flush])` 對任何切塊都是同一個 tensor —
包含空 chunk（`tests/conftest.py:23-29` 餵含零長度的隨機 chunk；`tests/test_rnn.py:35-56` 連續餵 GRU 四個空 chunk）。
改變的只有幀在各次呼叫之間的 *分佈*。

### 1.6 Steady-state 定理

在 `T = m·H`（`H = min_hop`）時，一旦過了 warm-up，每個 `N_n(T)` 都是 `m` 的仿射函數，斜率 `H / S_n` — 由 `H` 的定義
（第 5 章）它是整數。每個 state 的大小都是這類計數的差（`fifo = pl + N_in − s·N`、`sync = N_i − N`、`hold = min(N2, h)`…），
斜率互相抵消：warm-up 之後 state 大小 **固定**，每次呼叫的 shape 也固定。若 hop 不是 `H` 的倍數，大小會以
`lcm(hop, H) / hop` 次呼叫為週期 **週期性變化** — 仍然精確，只是 shape 會變（`analysis.py:313-315` 只發出警告）。
`tests/test_window.py:85-97` 斷言 shape 固定。

### 1.7 Keeping 與 working buffer

* **keeping buffer** — 呼叫 *之間* 攜帶的 bytes：所有 `StateSpec` 加總（`analysis.py:73-79`），同時報告 steady state 與
  warm-up 最大值。這是嵌入式部署必須保存的東西。
* **working buffer** — 一次 steady-state 呼叫 *期間* 同時存活的 tensor storage 峰值 bytes，以 `_LiveTracker` 跑 `forward_gm`
  量得（`report.py:37-75`）；view 共用 storage 不重複計算；並回報峰值發生的 node（CRNN 是 `c2__stream`）。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| 每種 kind 的 `N(T)` | `streamization/analysis.py:189-271` `_pass_counts` | 每個 node 一個陣列 |
| placeholder / pointwise | `analysis.py:194-196, 205-206` | `T`、`N_in` |
| window 計數與 FIFO 大小 | `analysis.py:217-222` | `k_fwd`、`pl + N_in − s·N` |
| `k_fwd` | `streamization/temporal.py:48-51` | `max(k_eff, s)` |
| padding 值 | `streamization/temporal.py:37`、`registry.py:310, 335` | `NEG_INF if kind == "max" else 0.0` |
| convT / upsample / crop / rnn | `analysis.py:223-268` | `tail`、`drop`、`hold`、`h`/`c` |
| init / steady / max | `analysis.py:181-186` `_mk_state`、`temporal.py:62-68` | `frames[T_steady]`、`frames.max()` |
| 初始 state | `streamization/temporal.py:163-177` `init_state` | `torch.full(shape, init_value)` |
| `T_max`、`T_steady` | `analysis.py:323-326` | |
| hop 警告 | `analysis.py:313-315` | 非倍數 → 週期性 |
| forward 與 flush 的 window | `streamization/builder.py:364-367, 372-375` `emit_window` | 只有 `final` 時 `pad pr` 與 `k_eff` |
| keeping bytes | `analysis.py:73-79`、`temporal.py:77-91` | steady / max |
| working bytes | `streamization/report.py:37-75` `measure_working_buffer` | `_LiveTracker`，先 warm-up |
| 測試 | `tests/test_analysis.py:33-46`、`tests/test_window.py:30-38, 53-56, 85-97`、`tests/test_rnn.py:35-56`、`tests/conftest.py:20-29` | |
| zoo | `model_zoo/pool.py:43-51` `maxpool_dilated_negative_input` | 全負輸入、`−inf` padding |

window 的計數與 FIFO 大小：

```python
# streamization/analysis.py:217-222
elif k is Kind.WINDOW:
    N = np.maximum(0, (spec.pl + N_in - spec.k_fwd) // spec.s + 1)
    info.counts = N
    frames = spec.pl + N_in - spec.s * N
    states.append(_mk_state(sname("fifo"), node.name, "fifo", src.shape, src_t, src.batch_dim, src.dtype,
                            frames, spec.pl, spec.pad_value, T_steady, _frame_numel(src.shape, src_t)))
```

每個 state 的三個大小：

```python
# streamization/analysis.py:181-186
def _mk_state(name, owner, role, shape, time_dim, batch_dim, dtype, frames: np.ndarray, init_frames: int,
              init_value: float, T_steady: int, frame_numel: int) -> StateSpec:
    return StateSpec(name=name, owner=owner, role=role, time_dim=time_dim,
                     shape=_state_shape(shape, time_dim, batch_dim), dtype=dtype,
                     init_frames=int(init_frames), init_value=init_value,
                     steady_frames=int(frames[T_steady]), max_frames=int(frames.max()), frame_numel=frame_numel)
```

forward 與 flush 的 window 只差這幾行（builder 其餘部分見第 12 章）：

```python
# streamization/builder.py:363-368, 372-375
buf = self.cat([self.state_in[st.name], x], t)
if self.final and spec.pr > 0:
    buf = self.pad_time(buf, t, rank, 0, spec.pr, v)          # flush：接上本層的 right padding
L = self.size(buf, t)
k_cnt = spec.k_eff if self.final else spec.k_fwd              # flush：用真正的 kernel 計數
n_out = self.max_(0, self.add(self.floordiv(self.sub(L, k_cnt), spec.s), 1))
...
consumed = self.mul(n_out, spec.s)
if self.final:                       # k < s 時 flush 可能「消耗」超過 buffer
    consumed = self.min_(consumed, L)
self.state_out[st.name] = self.narrow(buf, t, consumed, self.sub(L, consumed))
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

手算 `_0`（`k3, s1, pl1`）：`N = max(0, (1 + T − 3) // 1 + 1) = max(0, T − 1)`；FIFO `= 1 + T − N = 2`（`T ≥ 1`，
init 1 = 那一幀零 padding）。`_2` 看到 `N_in = T − 1`、吐出 `T − 2`：輸出落後 `b = 2`，正如閉式解
`⌊(T − 1 − 2)/1⌋ + 1 = T − 2`。餵 3 幀的 chunk：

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

`1 + 3 + 3 + 3 + 2 = 12` 幀。FIFO 在第一次呼叫後就到達穩態的 2 幀且不再改變（`min_hop = 1`，任何 hop 都是倍數）。
換一種切法，中間夾一個空 chunk：

```python
run = r.runner(); outs = [run.feed(x[..., a:b]) for a, b in [(0, 1), (1, 1), (1, 6), (6, 12)]]; tail = run.flush()
print([o.shape[-1] for o in outs], tail.shape[-1], torch.allclose(torch.cat(outs + [tail], -1), m(x), rtol=1e-5, atol=1e-6))
```

```
[0, 0, 4, 6] 2 True
```

`N(1) = 0, N(1) = 0, N(6) = 4, N(12) = 10 → 新增 6`，再由 `flush` 吐 2：每次呼叫的數量就是 `N(T)` 的差分。

### 3.2 為什麼 `flush()` 不能用「輸入補零」取代

```python
naive = torch.cat([m(x[..., i:i+3]) for i in range(0, 12, 3)], -1)
print((naive - m(x)).abs().max().item())                                     # 0.2009  （第 1 章）
run = r.runner(); ys = [run.feed(x), run.feed(torch.zeros(1, 1, 2))]         # 用「輸入補零」來 "flush"
print((torch.cat(ys, -1) - m(x)).abs().max().item())                         # 0.1281
print((torch.cat([r.runner().run(x)], -1) - m(x)).abs().max().item())        # 精確（runner.run = 多次 feed + flush）
```

餵兩幀零確實會產生缺少的 2 幀，但錯了 `0.128`：第二層 conv 應該看到兩幀 *零* padding，實際上卻看到
`relu(conv1(0) + bias)`。`flush_gm` 改為對每一層自己的 buffer 補 padding（`flush_gm.code` 在 `cat` 之後緊接著
`pad = torch.nn.functional.pad(cat, [0, 1])`，而 `forward_gm.code` 直接進到 `size`）。Max-pooling 用 `−inf` 補：

```python
mp = nn.Sequential(nn.MaxPool1d(3, stride=2, padding=1)).eval()
rp = streamize(mp, -torch.rand(1, 2, 31) - 3.0)
print(rp.init_state()[0].tolist(), rp.state_specs[0].init_value)             # [[[-inf], [-inf]]] -inf
```

（`tests/test_window.py:53-56` 與 `model_zoo/pool.py:43-51` 用全負輸入串流，讓補零必定失敗。）

### 3.3 CRNN：warm-up、steady state、keeping bytes

```python
import sys; sys.path.insert(0, "examples")
import torch.fx as fx
from crnn import CRNN
c = CRNN().eval(); xc = torch.randn(1, 1, 256); rc = streamize(fx.symbolic_trace(c), xc)
ac = rc.analysis.analysis; print(ac.T_max, ac.hop)                           # 64 4
for n in ("x", "c1", "relu", "c2", "add", "pool", "gru"):
    print(f"N(T) {n:5s}", ac.infos[n].counts[:13].tolist())
```

```
N(T) x     [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
N(T) c1    [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
N(T) c2    [0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
N(T) add   [0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
N(T) pool  [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2]
N(T) gru   [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2]
```

`c1`（`k5, s2, pl2`）：`N = (2 + T − 5)//2 + 1 = (T − 3)//2 + 1`，第一幀在 `T = 3`（`b = 2`：第 0 幀需要輸入到 2）。
`c2`（`k3, pl1`，輸入 `N_c1`）：`N = N_c1 − 1`，第一幀在 `T = 5`（`b = 4`）。`pool`（`k2, s2`）：`N = N_add // 2`，
第一幀在 `T = 7`（`b = 6`）。在 `T = 4m` 時它們是 `2m − 1`、`2m − 2`、`m − 1` — `m` 的仿射函數，斜率 `2, 2, 1 = 4/S`。
`T = 4m` 的 state 大小：`c1` fifo `2 + 4m − 2(2m − 1) = 4`；`c2` fifo `1 + (2m − 1) − (2m − 2) = 2`；
sync `(2m − 1) − (2m − 2) = 1`；`pool` fifo `(2m − 2) − 2(m − 1) = 0`（但 `T` 為奇數時是 1：`max = 1`）。
Bytes：`4·1·4 + 2·8·4 + 1·8·4 + 0 + 16·4 = 16 + 64 + 32 + 0 + 64 = 176` steady，pool 在 warm-up 多的那一幀 `+ 32`
`= 208` max — `report.txt:16`。runner 可以看到：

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

初始 state 就是各層的 padding（`2` 與 `1` 幀、GRU 的 `(1, B, 16)` 零）；一次呼叫後每個 FIFO 就到達穩態大小並維持不變。
若 `hop=3`（不是 4 的倍數），`streamize` 會警告
`hop=3 is not a multiple of the minimal hop 4: per-call shapes will not be constant`，而每次呼叫的
`(輸出幀, c1 fifo, sync, pool fifo)` 會以 4 次呼叫為週期（= 12 幀 = `lcm(3, 4)`）：

```
(0,3,1,0) (0,4,1,1) (1,3,1,1) (1,4,1,0) (1,3,1,0) (0,4,1,1) (1,3,1,1) (1,4,1,0) (1,3,1,0)
```

## 4. 練習

**E1.** 對 CRNN，直接用閉式解 `max(0, ⌊(T − 1 − b)/S⌋ + 1)`（`pool` 的 `S = 4, b = 6`）算出 `T = 0..12` 的 `N_pool(T)`，
並與上面的模擬列比較。

<details><summary>參考解答</summary>

`⌊(T − 7)/4⌋ + 1`：`T ≤ 6 → 0`；`T = 7..10 → 1`；`T = 11, 12 → 2`。與模擬 `[0,0,0,0,0,0,0,1,1,1,1,2,2]` 完全相同。
閉式解對一串 window 成立；遇到合併、transposed conv 與 crop 時需要 `_pass_counts`，因為那時 `N(T)` 是 `min`
或含有 `hold`/`drop` 項。
</details>

**E2.** 預測 CRNN 以 8 幀 chunk（`hop = 8`，是 4 的倍數）餵入時每次呼叫的輸出幀數，再預測 6 幀 chunk 的情況。
用 `result.runner()` 驗證。

<details><summary>參考解答</summary>

`hop = 8`：`N_out(8m) = ⌊(8m − 7)/4⌋ + 1 = 2m − 1` → `[1, 2, 2, 2, ...]`（第一次 1，之後每次 2）。
`hop = 6`：`N_out(6m) = ⌊(6m − 7)/4⌋ + 1` = `0, 2, 3, 5, 6, 8, ...` → 每次 `[0, 2, 1, 2, 1, 2, ...]`，
以 2 次呼叫為週期（`lcm(6, 4)/6 = 2`）。
</details>

**E3.** `k_fwd = max(k_eff, s)`（`temporal.py:48-51`）。以 `Conv1d(k1, s2)` 為例：3 幀的 buffer 在 forward 用 `k_eff = 1`
與用 `k_fwd = 2` 各吐幾幀？前者為什麼是錯的？

<details><summary>參考解答</summary>

用 `k_eff = 1`：`(3 − 1)//2 + 1 = 2` 幀，消耗 `2·2 = 4 > 3` 幀 — FIFO 會變負（第二個輸出讀第 2 幀，它存在，
但 *下一個* 輸出的錨點第 4 幀在到達前就被消耗掉了）。用 `k_fwd = 2`：`(3 − 2)//2 + 1 = 1` 幀，消耗 2，FIFO 留 1。
在 `flush` 用真正的 `k_eff`，並以 `consumed = min(consumed, L)` 保護 buffer（`builder.py:373-374`；
`tests/test_window.py:15` 的 `k < s`）。
</details>

**E4.** 為什麼 working buffer 要在 warm-up *之後* 量（`report.py:48-53`），而不是在第一次呼叫時量？

<details><summary>參考解答</summary>

第一次呼叫時各 FIFO 只有 padding，好幾個 node 吐 0 幀，存活的 tensor 比穩態小；`measure_working_buffer` 先餵
`⌈(⌊lookahead⌋ + 1)/hop⌉ + 2` 個 hop 大小的 chunk，讓每個 state 都到達穩態大小，再追蹤一次有代表性的呼叫。相對地，
keeping buffer 同時報告穩態與 warm-up 最大值，因為某些 state 在 warm-up 期間可能 *更大*（`max_frames`）。
</details>

## 下一章

[第 7 章 — Pipeline 與資料結構](ch07_pipeline_and_data_structures_zh.md)：Part II 開始依 pipeline 順序讀原始碼 —
逐步拆解 `streamize()`、`Kind`、`TemporalSpec`、`StateSpec`、`NodeInfo`、`StreamizeResult`。
