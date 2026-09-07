# 第 11 章 — 分析 pass 2：幀數模擬與 state 大小

[← 回大綱](table_of_content_zh.md) · English: [ch11_analysis_counts_and_states.md](ch11_analysis_counts_and_states.md) · 下一章：[第 12 章 — Builder I：基礎機制、window 與 sync](ch12_builder_window_and_sync_zh.md)

## 目標

* 了解第二個分析 pass 對每個 node 跑的幀數模擬（frame-count simulation）`N(T)`，以及為什麼它是「對一整個 `T` 向量做模擬」而不是閉式解。
* 從這個模擬推導出每一個攜帶的 state — 角色 `fifo / sync / tail / drop / hold / h / c` — 以及它們的 `init / steady / max` 幀數。
* 手算重現 CRNN 的 state 表（`examples/output/crnn/report.txt:22-27`）與 `convt_big_padding` 的 transposed-conv state，並用 `state_specs` 驗證。

先備知識：[第 6 章](ch06_exact_fifo_semantics_zh.md)（FIFO 語意、`N(T)`、steady state）與
[第 10 章](ch10_analysis_rf_pass_zh.md)（`S`、`a`、`b`、最小 hop `H`、`T_max`）。

## 1. 觀念

### 1.1 用模擬，不用解方程式

Pass 1 算出了閉式解（`S`、`a`、`b`）。Pass 2 回答另一個問題：*網路看過 `T` 個輸入幀之後，node `n` 已經吐出幾幀？* — 也就是 `N_n(T)`。
單一條 window 鏈有閉式解（`tests/test_analysis.py:45` 驗證 `N(T) = max(0, floor((T − 1 − b) / S) + 1)`），但一旦 sync node、
transposed convolution、crop、RNN 混在一起，最乾淨又精確的做法是**模擬**：取向量 `T = 0, 1, …, T_max`，把每個 node 的規則寫成 NumPy
的向量運算。之後 builder 與 report 需要的每個數字都是這些向量的函數：

| 量 | 公式（對 `T` 的向量） |
|---|---|
| window 的 FIFO 內容 | `pl + N_in − s·N` |
| sync 分支的 delay line | `N_branch − min_i N_i` |
| transposed conv 還要丟掉的幀數 | `max(0, p − s·N_in)` |
| 每個 state 的 `init / steady / max` | `T = 0` 的值（規則直接給）、`T_steady` 的值、對 `T` 取 `max()` |

### 1.2 模擬向量

`analyze()`（`analysis.py:329-332`）選定 `T_max` — 是 `hop` 的倍數，且至少是 `4·hop`、`2·ceil(span) + 2·hop` 與 `64` —
並設 `T_steady = T_max`、`T = arange(T_max + 1)`。兩個細節很重要：

* `T` 含**每一個整數**，不只是 hop 的倍數。所以 `max_frames` 涵蓋任意切塊（任何長度、含空 chunk）造成的參差，而不只是 steady-state 的排程。
* `T_max` 是 hop 的倍數，所以 `frames[T_max]` 就是 steady-state 大小（第 6 章的 steady-state 定理：warm-up 結束後，在 `H` 的倍數處大小固定）。

`_mk_state`（`analysis.py:181-186`）把一個幀數向量包成 `StateSpec`：`steady_frames = frames[T_steady]`、`max_frames = frames.max()`，
再加上規則給定的 `init_frames` / `init_value`。`_state_shape` 把範例 shape 的時間維換成 `'T'`、batch 維換成 `'B'`；`_frame_numel`
是一幀的元素個數（以範例 batch 計）。

### 1.3 各 Kind 的規則

`_pass_counts`（`analysis.py:189-271`）收到 node、它的 `NodeInfo`、`T`、`T_steady` 與全域 `states` list。`N_in` 是第一個帶時間軸輸入的幀數向量。

| kind | `N` | 建立的 state |
|---|---|---|
| POINTWISE / LAYOUT | `N_in`（複製） | 無 |
| SYNC | 對所有帶時間軸輸入取 `min_i N_i` | 每個分支 `surplus_i = N_i − N`；**只有** `surplus_i.max() > 0` 才建 `sync` state（init 0），同時設 `needs_sync`；所有 surplus 都存進 `sync_surplus` 給 report 用 |
| WINDOW | `max(0, (pl + N_in − k_fwd) // s + 1)` | `fifo`：幀數 `pl + N_in − s·N`，init 為 `pl` 幀的 `pad_value` |
| CONVT | `N1 = s·N_in`、`N2 = max(0, N1 − p)`、`N = max(0, N2 − h)` | `tail` 固定 `tau` 幀；`drop`（若 `p > 0`）幀數 `max(0, p − N1)`，init `p`，`int8`；`hold`（若 `h > 0`）幀數 `min(N2, h)`，init 0 |
| UPSAMPLE | `f·N_in` | 無 |
| CROP_HEAD | `max(0, N_in − c)` | `drop`：`max(0, c − N_in)`，init `c`，`int8` |
| CROP_TAIL | `max(0, N_in − c)` | `hold`：`min(N_in, c)`，init 0 |
| RNN | `N_in`（複製） | `h`（LSTM 再加 `c`）：固定 shape，`time_dim=None`；若模型有傳常數 `h0`，`init_tensor` 就是它 |

**為什麼 window 用 `k_fwd` 而不是 `k_eff`。** `k_fwd = max(k_eff, s)`（`temporal.py:48-51`）。window 的輸出幀 `j` 讀 FIFO 位置
`[j·s, j·s + k_eff − 1]`。若 `k_eff < s`，幀 `j` 在它那個 stride 區塊的 `s` 幀還沒到齊時就已經確定 — 但吐出它就代表 FIFO
必須丟掉整個區塊，包含還沒到的幀。forward 呼叫用 `k_fwd` 計數，就會等整個區塊到齊；flush graph 則改用 `k_eff` 計數並把消耗量夾住（第 12 章）。

**為什麼 surplus 為正才建 sync state。** 兩個分支 lookahead 相同的 residual add（`tests/test_sync.py:22`）不需要 delay line；
builder 會把這種 node 當成普通複製（`needs_sync == False`）。

### 1.4 Transposed conv 的常數 `tau`、`D`、`h`

`_convt_consts`（`analysis.py:101-105`）從 `k_eff`、`s`、`p`（時間軸 padding）、`op`（output padding）算出三個整數：

```
tau = max(k_eff − s, 0)              # 相鄰兩個貢獻的重疊量
D   = p + max(0, s − k_eff)          # 整條串流「尾端」要移除的幀數
h   = max(0, D − tau − op)           # forward 路徑必須扣住的幀數
```

想像 `k_eff = 4`、`s = 2` 的 transposed conv 做 **overlap-add（重疊相加）**。每個輸入幀 `i` 在輸出位置 `i·s` 開始加上一段寬 `k_eff`
的貢獻；相鄰貢獻重疊 `tau = k_eff − s = 2` 幀：

```
input frame 0 :  [c c c c]
input frame 1 :      [c c c c]
input frame 2 :          [c c c c]
accumulator   :  ─────────────── n 個輸入後有 (n−1)·s + k_eff = n·s + tau 幀
                                  ^^ 最後 tau 幀還在等第 n 個輸入幀
```

所以每次呼叫之後，累加器最後 `tau` 幀是**未完成的**：它們就是 `tail` state（固定大小 `tau`，儲存時*不含 bias* — 第 13 章解釋原因）。
Offline 的 `padding=p` 會從*兩端*各移除 `p` 幀，`output_padding=op` 則在最尾端補 `op` 幀：`L_out = (n − 1)·s − 2p + k_eff + op`。
串流版用下面的方式重現：

* `drop`：最前面的 `p` 幀只丟一次；state 記住*還剩幾幀要丟*（`max(0, p − s·N_in)`），存法是一個 shape `('T',)` 的 `int8` 假 tensor 的長度；
* 累加過的所有幀之中，最後 `D = p + max(0, s − k_eff)` 幀永遠不會輸出（`p` 是右側 padding，另外 kernel 比 stride 短時還有 `s − k_eff`
  個結構上必為零的格子）。任何時刻其中 `tau` 幀還在 tail 裡、`op` 幀要到 flush 才會產生，所以 forward 路徑必須另外**扣住**
  `h = max(0, D − tau − op)` 幀 — 這就是 `hold` state（`min(N2, h)` 幀，warm-up 期間逐漸填滿）。

### 1.5 命名、bytes、每次呼叫的幀數

* State 名稱是 `s{idx}_{node}_{role}`（`analysis.py:203`），`idx` 是在全域 list 中的位置；sync state 再加 `_{branch}` 後綴 — 例如 `s2_add_sync_relu`。
* `StateSpec.bytes_steady / bytes_max`（`temporal.py:76-91`）：時間 state 為 `frames × frame_numel × itemsize`；固定 shape 的 RNN state
  則是整數維度的乘積，`'B'` 以 `example_batch` 代入。`example_batch` 由 `analyze()` 填入（`analysis.py:345-348`）。
* `in_frames_per_call = hop / S_in`、`out_frames_per_call = hop / S`（`analysis.py:338-343`）：就是報表的 `in/call` 與 `out/call` 欄。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| 模擬向量 | `streamization/analysis.py:329-332` | `T_max`、`T_steady = T_max`、`T = arange(T_max + 1)` |
| pass-2 主迴圈 | `analysis.py:334-336` | topological order，共用一個 `states` list |
| 符號化 state shape | `analysis.py:161-170` `_state_shape` | `'T'` / `'B'` |
| 一幀的 numel | `analysis.py:173-178` `_frame_numel` | 以範例 batch 計 |
| 幀數向量 → `StateSpec` | `analysis.py:181-186` `_mk_state` | `steady = frames[T_steady]`、`max = frames.max()` |
| 各 Kind 規則 | `analysis.py:189-271` `_pass_counts` | POINTWISE `:205`、SYNC `:207`、WINDOW `:217`、CONVT `:223`、UPSAMPLE `:240`、CROP `:242/:246`、RNN `:250` |
| transposed-conv 常數 | `analysis.py:101-105` `_convt_consts` | `tau, D, h` |
| 常數 `h0` | `analysis.py:274-281` `_rnn_h0`，在 `:296-300` 解析 | `init_tensor` |
| 每次呼叫的幀數 | `analysis.py:338-343` | `hop / S` |
| state bytes | `streamization/temporal.py:76-91` | `bytes_steady`、`bytes_max`、`_fixed_bytes` |
| keeping buffer 總和 | `analysis.py:73-79` | 對 `state_specs` 加總 |

Window 規則與它的 FIFO：

```python
# streamization/analysis.py:217-222
elif k is Kind.WINDOW:
    N = np.maximum(0, (spec.pl + N_in - spec.k_fwd) // spec.s + 1)
    info.counts = N
    frames = spec.pl + N_in - spec.s * N
    states.append(_mk_state(sname("fifo"), node.name, "fifo", src.shape, src_t, src.batch_dim, src.dtype,
                            frames, spec.pl, spec.pad_value, T_steady, _frame_numel(src.shape, src_t)))
```

Sync 規則保留每個 surplus，但只在需要時建 state：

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

Transposed-conv 規則與它的三個 state：

```python
# streamization/analysis.py:223-239
elif k is Kind.CONVT:
    tau, D, h = _convt_consts(spec)
    N1 = spec.s * N_in
    N2 = np.maximum(0, N1 - spec.p)
    N = np.maximum(0, N2 - h)
    info.counts = N
    ...
    states.append(_mk_state(sname("tail"), ..., np.full_like(T, tau), tau, 0.0, ...))       # 固定 tau 幀
    if spec.p > 0:
        states.append(_mk_state(sname("drop"), node.name, "drop", ("T",), 0, None, torch.int8,
                                np.maximum(0, spec.p - N1), spec.p, 0.0, T_steady, 1))
    if h > 0:
        states.append(_mk_state(sname("hold"), ..., np.minimum(N2, h), 0, 0.0, ...))
```

## 3. 手算範例

### 3.1 手算 CRNN 的 state 表

CRNN（`examples/crnn.py:17-31`）：`c1` = Conv1d(k5, s2, p2) → relu → `c2` = Conv1d(k3, p1) → relu_1 → `add`
（與 relu 的 residual）→ `pool` = MaxPool1d(2) → GRU。`hop = H = 4`；GRU 讓 `a = −inf`，所以 `T_max` 裡的 `rf` 項是 0，
`T_max = max(16, 8, 64) = 64`。

* **c1**（`pl=2, k_fwd=5, s=2`）：`N_c1(T) = max(0, (2 + T − 5)//2 + 1) = max(0, (T − 3)//2 + 1)`。
  `T=3 → 1`、`T=4 → 1`、`T=5 → 2`、`T=8 → 3`。FIFO 幀數 `2 + T − 2·N_c1`：`T=0 → 2`（left padding）、
  `T=3 → 3`、`T=4 → 4`、`T=5 → 3`、`T=64 → 2 + 64 − 62 = 4`。所以 **init 2、steady 4、max 4**。
* **c2**（`pl=1, k_fwd=3, s=1`），輸入幀數 `N_c1`：`N_c2 = max(0, N_c1 − 1)`。FIFO 幀數
  `1 + N_c1 − N_c2`：`N_c1 = 0` 時是 `1`，之後是 `2`。**init 1、steady 2、max 2**。
* **add**（分支 `relu_1 = N_c2` 與 `relu = N_c1`）：`N_add = min = N_c2`。`relu` 的 surplus 在 `N_c1 ≥ 1` 起就是
  `N_c1 − N_c2 = 1` → state `s2_add_sync_relu`，**steady 1、max 1**；`relu_1` 的 surplus 恆為 0 → 不建 state
  （但仍會出現在報表的 `branch alignment` 區塊，`delay=0`）。
* **pool**（`pl=0, k_fwd=2, s=2`），輸入 `N_c2`：`N_pool = N_c2 // 2`，FIFO 幀數 `N_c2 mod 2`。`T=64` 時
  `N_c1 = 31`、`N_c2 = 30` → 0 幀；`T=6` 時 `N_c1 = 2`、`N_c2 = 1` → 1 幀。**init 0、steady 0、max 1**，
  init value `−inf`（max-pool 的 padding）。
* **gru**：固定 shape 的 `h`，shape `(1, 'B', 16)`（`num_layers=1`、hidden 16），沒有 `h0` → 全零。

驗證（把 `examples/` 放進 `sys.path` 才拿得到 `CRNN` 類別）：

```python
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0, "examples")
import torch, torch.fx as fx, numpy as np
from streamization import streamize
from crnn import CRNN
torch.manual_seed(0)
r = streamize(fx.symbolic_trace(CRNN().eval()), torch.randn(1, 1, 256))
an = r.analysis.analysis                       # Report 背後的 Analysis
print("T_max =", an.T_max)
for n in ("x", "c1", "c2", "add", "pool", "fc"):
    print(f"{n:5s} counts[:12] = {an.infos[n].counts[:12].tolist()}")
for s in r.state_specs:
    print(f"{s.name:18s} {s.role:5s} shape={s.shape} init={s.init_frames} ({s.init_value}) steady={s.steady_frames} max={s.max_frames}")
for k, v in an.infos["add"].sync_surplus.items():
    print("surplus", k, v[:8].tolist())
```

```
T_max = 64
x     counts[:12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
c1    counts[:12] = [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5]
c2    counts[:12] = [0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4]
add   counts[:12] = [0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4]
pool  counts[:12] = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2]
fc    counts[:12] = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2]
s0_c1_fifo         fifo  shape=('B', 1, 'T') init=2 (0.0) steady=4 max=4
s1_c2_fifo         fifo  shape=('B', 8, 'T') init=1 (0.0) steady=2 max=2
s2_add_sync_relu   sync  shape=('B', 8, 'T') init=0 (0.0) steady=1 max=1
s3_pool_fifo       fifo  shape=('B', 8, 'T') init=0 (-inf) steady=0 max=1
s4_gru_h           h     shape=(1, 'B', 16) init=0 (0.0) steady=0 max=0
surplus relu_1 [0, 0, 0, 0, 0, 0, 0, 0]
surplus relu [0, 0, 0, 1, 1, 1, 1, 1]
```

每個數字都和手算與 `report.txt:23-27` 一致。直接算 FIFO 向量（`2 + T − 2·N_c1` 等）得到
`c1: [2, 3, 4, 3, 4, 3, 4, …]`、`c2: [1, 1, 1, 2, 2, …]`、`pool: [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, …]` —
`max` 欄是對*所有* `T` 取的，所以 pool 的 FIFO 雖然在每個 4 的倍數都是空的，仍回報 `max 1`。

### 3.2 用數字看 steady-state 定理

在 `H = 4` 的倍數處，warm-up 之後每個幀數都是呼叫次數的仿射函數、斜率固定：

```python
H = an.min_hop
for n in ("c1", "c2", "pool", "fc"):
    c = an.infos[n].counts[::H]
    print(f"{n:4s} at multiples of {H}: {c[:8].tolist()}  diffs {np.diff(c)[:7].tolist()}")
```

```
c1   at multiples of 4: [0, 1, 3, 5, 7, 9, 11, 13]  diffs [1, 2, 2, 2, 2, 2, 2]
c2   at multiples of 4: [0, 0, 2, 4, 6, 8, 10, 12]  diffs [0, 2, 2, 2, 2, 2, 2]
pool at multiples of 4: [0, 0, 1, 2, 3, 4, 5, 6]  diffs [0, 1, 1, 1, 1, 1, 1]
fc   at multiples of 4: [0, 0, 1, 2, 3, 4, 5, 6]  diffs [0, 1, 1, 1, 1, 1, 1]
```

差分正好是 `out/call` 欄（`2, 2, 1, 1`）；而每個 state 的大小都是這類幀數的差（§1.1），所以從第二次呼叫起大小就固定 — 這就是第 6 章的 steady state。

### 3.3 Transposed-conv 的 state：`convt_big_padding`

`model_zoo/upsample.py:19-22` 是 ConvTranspose1d(k4, s2, p3) → ReLU → ConvTranspose1d(k3, s2, p4, op1)。常數：

* 第 1 層：`tau = 4 − 2 = 2`、`D = 3 + 0 = 3`、`h = 3 − 2 − 0 = 1`；
* 第 2 層：`tau = 3 − 2 = 1`、`D = 4 + 0 = 4`、`h = 4 − 1 − 1 = 2`。

第 1 層：`N1 = 2T`、`N2 = max(0, 2T − 3)`、`N = max(0, N2 − 1)`：`T=1 → (2, 0, 0)`、`T=2 → (4, 1, 0)`、`T=3 → (6, 3, 2)`。
還要丟的幀數 `max(0, 3 − 2T) = 3, 1, 0, …`；hold `min(N2, 1) = 0, 0, 1, 1, …`。

```python
from model_zoo import by_name
from streamization.analysis import _convt_consts
e = by_name("convt_big_padding"); r = streamize(e.build(), e.example_input())
an = r.analysis.analysis
for n in ("body_0", "body_2"):
    print(n, "tau,D,h =", _convt_consts(an.infos[n].spec))
print("body_0 counts[:6] =", an.infos["body_0"].counts[:6].tolist())
for s in r.state_specs:
    print(f"{s.name:16s} {s.role:5s} shape={s.shape} dtype={s.dtype} init={s.init_frames} steady={s.steady_frames} max={s.max_frames}")
```

```
body_0 tau,D,h = (2, 3, 1)
body_2 tau,D,h = (1, 4, 2)
body_0 counts[:6] = [0, 0, 0, 2, 4, 6]
s0_body_0_tail   tail  shape=('B', 2, 'T') dtype=torch.float32 init=2 steady=2 max=2
s1_body_0_drop   drop  shape=('T',) dtype=torch.int8 init=3 steady=0 max=3
s2_body_0_hold   hold  shape=('B', 2, 'T') dtype=torch.float32 init=0 steady=1 max=1
s3_body_2_tail   tail  shape=('B', 1, 'T') dtype=torch.float32 init=1 steady=1 max=1
s4_body_2_drop   drop  shape=('T',) dtype=torch.int8 init=4 steady=0 max=4
s5_body_2_hold   hold  shape=('B', 1, 'T') dtype=torch.float32 init=0 steady=2 max=2
```

這正是 `tests/test_convtranspose.py:36-41` 對單獨第 1 層所斷言的（`tail.steady == 2`、`drop.init == 3`、`hold.steady == 1`）。
注意 `drop` state：`dtype=int8`、shape `('T',)`、`frame_numel = 1` — 純粹的長度計數器，每個待丟的幀花 1 byte，steady state 時 0 byte。

### 3.4 分數幀率鏈的每次呼叫幀數

Conv1d(k4, s2) → ConvTranspose1d(k3, s3) → Conv1d(k2, s2)（`tests/test_analysis.py:68-74`），`x` 的 shape 是 `(1, 2, 60)`：
`S = 1, 2, 2/3, 4/3`，`H = lcm(1, 2, 2, 4) = 4`。

```python
import torch.nn as nn
from model_zoo import Seq
m = Seq(nn.Conv1d(2, 2, 4, stride=2), nn.ConvTranspose1d(2, 2, 3, stride=3), nn.Conv1d(2, 2, 2, stride=2)).eval()
r = streamize(m, torch.randn(1, 2, 60)); an = r.analysis.analysis
for n in ("x", "body_0", "body_1", "body_2"):
    i = an.infos[n]; print(f"{n:7s} S={i.S} in/call={i.in_frames_per_call} out/call={i.out_frames_per_call} counts[::4][:6]={i.counts[::4][:6].tolist()}")
```

```
x       S=1 in/call=4 out/call=4 counts[::4][:6]=[0, 4, 8, 12, 16, 20]
body_0  S=2 in/call=4 out/call=2 counts[::4][:6]=[0, 1, 3, 5, 7, 9]
body_1  S=2/3 in/call=2 out/call=6 counts[::4][:6]=[0, 3, 9, 15, 21, 27]
body_2  S=4/3 in/call=6 out/call=3 counts[::4][:6]=[0, 1, 4, 7, 10, 13]
```

`out/call = hop / S`：4、2、6、3 — 就是 README 說的「4 → 2 → 6 → 3 frames per call」，也是 warm-up 後幀數向量的斜率。

## 4. 練習

**E1.** 對 CRNN 寫出 `c1` 的 FIFO 在 `T = 0 … 6` 的內容，並解釋為什麼 `max_frames = 4` 只在偶數 `T` 達到，而 `steady_frames` 也是 4。

<details><summary>參考解答</summary>

`frames = 2 + T − 2·N_c1(T)`，`N_c1 = max(0, (T − 3)//2 + 1)`：`T = 0..6 → 2, 3, 4, 3, 4, 3, 4`。stride 是 2，FIFO 一次只能縮 2 幀，
所以在 3 與 4 之間交替；偶數 `T`（特別是每個 hop 4 的倍數，包含 `T_steady = 64`）時是 4。這裡 `steady = frames[T_max] = 4` 與
`max = frames.max() = 4` 剛好相同；pool 的 FIFO 就不同（`0` 與 `1`）。
</details>

**E2.** pool 的 FIFO 到底什麼時候會保存那 1 幀？為什麼從來不在 4 的倍數？

<details><summary>參考解答</summary>

`frames_pool = N_c2 mod 2`，而 `N_c2 = max(0, N_c1 − 1)`、`N_c1 = max(0, (T − 3)//2 + 1)`。`N_c2` 在 `T ∈ {5, 6, 9, 10, 13, 14, …}`
即 `T ≡ 1, 2 (mod 4)` 時是奇數。在 `T = 4m` 時 `N_c1 = 2m − 1`、`N_c2 = 2m − 2` 是偶數，pool 會把輸入吃光。這正是 steady-state 定理：
在 `H` 的倍數處每個幀數都是斜率 `hop / S` 的仿射函數，而 pool 輸入端的 `hop / S = 2` 幀恰好是一整個 pool 視窗。
</details>

**E3.** 算出 `convt_output_padding`（`model_zoo/upsample.py:14-16`：ConvTranspose1d(k5, s3, p2, op2) 接 ConvTranspose1d(k4, s2, p1, op1)）
兩層的 `tau, D, h`，並預測每層會有哪些 state。

<details><summary>參考解答</summary>

第 1 層：`tau = 5 − 3 = 2`、`D = 2 + 0 = 2`、`h = max(0, 2 − 2 − 2) = 0`。第 2 層：`tau = 4 − 2 = 2`、`D = 1`、
`h = max(0, 1 − 2 − 1) = 0`。兩層都有 `tail`（2 幀）與 `drop`（init 2 與 1），但**沒有** `hold`（`h = 0` → `analysis.py:237` 的
`if h > 0` 分支被跳過）。實際跑印出
`[('s0_body_0_tail', 'tail', 2, 2), ('s1_body_0_drop', 'drop', 2, 0), ('s2_body_2_tail', 'tail', 2, 2), ('s3_body_2_drop', 'drop', 1, 0)]`
（`name, role, init, steady`）。
</details>

**E4.** `tests/test_analysis.py:45` 對 window 鏈用閉式解 `N(T) = max(0, floor((T − 1 − b)/S) + 1)`。證明對單獨的 `c1` 它與模擬規則相同，並說明它從哪裡來。

<details><summary>參考解答</summary>

對 `c1`，`b = 2`、`S = 2`：`floor((T − 3)/2) + 1`，與 `(2 + T − 5)//2 + 1` 完全相同。原因：輸出幀 `j` 讀到網路輸入幀 `j·S + b`
為止（第 3 章），所以在 `T ≥ j·S + b + 1` 時才完全確定，即所有 `j ≤ (T − 1 − b)/S`；幀數就是這種 `j ≥ 0` 的個數。模擬在整數 stride
的鏈上重現這個閉式解，並額外處理沒有寫下閉式解的情況（sync、hold、crop）。
</details>

## 下一章

[第 12 章 — Builder I：基礎機制、window 與 sync](ch12_builder_window_and_sync_zh.md)：本章的 state spec 與幀數規則如何變成
`forward_gm` 與 `flush_gm` 裡的 `cat → 計算 → narrow` 子圖。
