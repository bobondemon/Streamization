# 第 10 章 — 分析 pass 1：`S`、`a`、`b` 與最小 hop

[← 回大綱](table_of_content_zh.md) · English: [ch10_analysis_rf_pass.md](ch10_analysis_rf_pass.md) · 下一章：[第 11 章 — 分析 pass 2](ch11_analysis_counts_and_states_zh.md)

## 目標

* 看懂 `analyze()`（`analysis.py:351-415`）如何把前面幾章的規則串起來：解析 RNN 的 `h0`、用 pass 1（`_pass_rf`）算出每個 node 的 `S, a, b`、算最小 hop、選定模擬長度 `T_max`、交給 pass 2（第 11 章），最後填入每次呼叫的幀數。
* 逐行讀 `_pass_rf`：它怎麼挑輸入、怎麼跳過沒有時間軸的 node、怎麼在 `SYNC` 檢查幀率。各 `Kind` 的公式在第 3、4、5 章已經推導過，這裡只做總整理。
* 理解 `T_max` 的公式：為什麼取所有 node 的 span、為什麼 RNN 之後改用 `b`、為什麼要向上取到 `hop` 的倍數。

先備知識：[第 3 章](ch03_receptive_field_single_path_zh.md)（`S, a, b`、錨點、window 的正向規則）、[第 4 章](ch04_multipath_alignment_zh.md)（`SYNC` 的聯集規則）、[第 5 章](ch05_fractional_rates_and_min_hop_zh.md)（分數 `S`、transposed conv / upsample / crop / RNN 的規則、最小 hop）、[第 6 章](ch06_exact_fifo_semantics_zh.md)（`N(T)`、warm-up、steady-state 定理）、[第 7 章](ch07_pipeline_and_data_structures_zh.md)（`NodeInfo`、`TemporalSpec`）。

## 1. 觀念

### 1.1 Pass 1 做什麼

第 3 章為每個帶時間軸的 node 定義了三個數：輸出幀 `j` 讀取網路輸入幀 `[j·S + a, j·S + b]`。第 3–5 章對每一種 `Kind` 推導出「由輸入 node 的 `(S, a, b)` 得到本 node 的 `(S, a, b)`」的規則。Pass 1 就是把這些規則套到整張 graph 上：依拓撲順序（每個 node 都排在它的輸入之後）走過每個 node 一次，讀出輸入已經算好的 `(S, a, b)`，套上本 node 的規則，把結果寫進本 node 的 `NodeInfo.S / a / b`。graph 只有一個帶時間軸的輸入（placeholder，`S = 1, a = b = 0`），從它出發正向走一次，就能算出每個 node 的值（第 3 章 §1.6）。

每條規則都是同一個代換：若本 node 的輸出幀 `j` 讀取輸入 node 的幀 `lo(j) … hi(j)`，而輸入 node 的幀 `i` 讀取網路輸入 `[i·S + a, i·S + b]`，則輸出幀 `j` 讀取網路輸入 `[lo(j)·S + a, hi(j)·S + b]`；把它整理成 `j·S' + a'` 與 `j·S' + b'` 的形式，就得到新的 `(S', a', b')`。

### 1.2 每種 `Kind` 的規則

| `Kind` | `lo(j), hi(j)`（輸入 node 的幀） | `S'` | `a'` | `b'` | 推導 |
|---|---|---|---|---|---|
| placeholder | — | `1` | `0` | `0` | 第 3 章 §1.6 |
| `POINTWISE`、`LAYOUT` | `j, j` | `S` | `a` | `b` | 第 3 章 §1.6 |
| `WINDOW`（`k_eff, s, pl`） | `j·s − pl`、`j·s − pl + k_eff − 1` | `S·s` | `a − pl·S` | `b + (k_eff − 1 − pl)·S` | 第 3 章 §1.6 |
| `SYNC` | 每個輸入各自的 `j, j` | `S`（全部相等） | `min aᵢ` | `max bᵢ` | 第 4 章 §1.2 |
| `CONVT`（`k_eff, s, p`） | `(j + p − k_eff + 1)/s`、`(j + p)/s` | `S/s` | `a + (p − k_eff + 1)/s · S` | `b + p/s · S` | 第 5 章 §1.2 |
| `UPSAMPLE`（`f`） | `(j − f + 1)/f`、`j/f` | `S/f` | `a − (f − 1)/f · S` | `b` | 第 5 章 §1.3 |
| `CROP_HEAD`（`c`） | `j + c`、`j + c` | `S` | `a + c·S` | `b + c·S` | 第 5 章 §1.4 |
| `CROP_TAIL` | `j, j` | `S` | `a` | `b` | 第 5 章 §1.4 |
| `RNN` | 所有過去的幀、`j` | `S` | `−inf` | `b` | 第 5 章 §1.5 |
| `CONST`、`output` | 沒有時間軸，不計算 | | | | |

幾點補充：

* 右邊的 `S, a, b` 都是輸入 node 的值。
* `WINDOW` 的規則裡只有 `pl`，沒有 `pr`：right padding 接在序列結束之後，只有最後幾個輸出幀會讀到它，而那些幀要到 `flush` 才產生（第 6 章 §1.4）。它不改變任何輸出幀讀取的網路輸入幀（練習 E2）。
* `a = −inf` 一旦出現（RNN），就一路往下游保持 `−inf`；`b` 永遠是有限的，所以 lookahead `max(b, 0)` 永遠有限（第 3 章 §1.6）。

### 1.3 最小 hop 與 `T_max`

**最小 hop** 是第 5 章 §1.6 的結果：`min_hop = lcm(所有 S 的分子)`，也就是讓每個 node 每次呼叫都吐出整數幀的最小 hop。`analyze` 在 pass 1 之後立刻算出它；使用者給的 `hop` 不是它的倍數時只發出警告（§3.2）。

**`T_max`** 是本章新的東西。Pass 2（第 11 章）要逐一模擬 `T = 0, 1, …, T_max`，算出每個 node 的 `N(T)` 與每個 state 的幀數，並在 `T_steady = T_max` 讀出 state 的 steady-state 大小（第 6 章 §1.2）。所以 `T_max` 要滿足兩件事：

1. **warm-up 已經結束。** 第 6 章 §1.3：網路要先看過 `b` 幀才吐出第一幀，而各 FIFO 與 delay line 要長到 steady 大小，所需的輸入幀數大約是視窗的跨度。`analyze` 用每個 node 的 **span** 來估計：`span = b − a`；若 `a = −inf`（RNN 之後）就改用 `b`。取所有 node 的最大值，而不是只看輸出 node，因為中間的 node 可能跨得更遠：CRNN 的輸出在 GRU 之後，span 只剩 `b = 6`，但 GRU 之前的 `pool` span 是 `6 − (−4) = 10`。
2. **在 `hop` 的倍數上讀取。** 每次呼叫結束時，看過的輸入幀數 `T` 都是 `hop` 的倍數，呼叫之間保存的 state 就是那些時刻的大小。第 6 章 §1.6 的 steady-state 定理保證這些大小在 warm-up 之後固定（`hop` 是最小 hop 的倍數時），但在兩次呼叫之間的 `T` 上可能不同（練習 E3）。所以 `T_max` 要向上取到 `hop` 的倍數。

合起來：

```
span  = 所有 node 的 (b − a) 的最大值；a = −inf 的 node 用 b
T_max = max(4·hop, 2·⌈span⌉ + 2·hop, 64)，再向上取到 hop 的倍數
```

`2·⌈span⌉ + 2·hop` 是兩倍的 span 再加兩個 hop，用來涵蓋第 1 點；`4·hop` 保證至少模擬四次呼叫；`64` 是下限，讓小模型也模擬足夠長。這是寬鬆的估計，不是精確的 warm-up 長度；多模擬幾幀只是多花一點時間。

**RNN 之後為什麼改用 `b`。** RNN 讓 `a = −inf`，span 變成無限大，不能直接用。若把這些 node 的 span 當成 0，RNN 之後的東西就不會延長模擬；但 RNN 之後仍然可能有需要很長 warm-up 的結構，例如兩條 lookahead 相差很多的分支合流：它的 delay line（第 4 章 §1.3）要一直長到長分支吐出第一幀為止。這種 warm-up 由 `b` 決定，而 `b` 永遠有限，所以用 `b` 代替（`analysis.py:383-387` 的註解）。§3.4 用 `tests/test_rnn.py:71` 的模型示範：若把 span 當成 0，回報的 delay line 會比實際需要的少。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| 階段 2 的結果 | `analysis.py:29-80` `Analysis` | `infos, order, input_name, output_node, min_hop, hop, T_max, state_specs, output_infos, example_batch` |
| 輸出摘要 | `analysis.py:44-54` `S_out`、`lookahead`、`receptive_field` | 都讀 `output_infos[0]` |
| 分支對齊報表 | `analysis.py:56-72` `sync_details` | 第 4 章 |
| keeping buffer | `analysis.py:74-80` `keeping_bytes_steady/max` | 第 6 章 §1.7 |
| 帶時間軸的輸入 | `analysis.py:88-99` `_time_inputs` | 去重、依引數順序；第一個是參考輸入 |
| transposed-conv 常數 | `analysis.py:102-106` `_convt_consts` | `τ, D, h`，pass 2 使用（第 5、11 章） |
| pass 1 | `analysis.py:109-154` `_pass_rf` | 每種 `Kind` 一個分支 |
| 進入點 | `analysis.py:351-415` `analyze` | `h0`、pass 1、最小 hop、摘要、`T_max`、pass 2、每次呼叫的幀數 |
| 屬性查找 | `analysis.py:418-421` `getattr_recursive` | `"g.h0"` → tensor |

### 2.1 `_time_inputs`：哪些輸入算數，哪一個是參考

Pass 1、pass 2 與每次呼叫的幀數，都要先知道一個 node 有哪些帶時間軸的輸入：

```python
# streamization/analysis.py:88-99
def _time_inputs(node: Node, infos: dict) -> list:
    """[(NodeInfo, time_dim)] of time-bearing tensor inputs of `node` (deduplicated, arg order)."""
    from torch.utils._pytree import tree_flatten
    leaves, _ = tree_flatten((node.args, node.kwargs))
    out, seen = [], set()
    for l in leaves:
        if isinstance(l, Node) and l.name not in seen:
            info = infos[l.name]
            if info.spec is not None and info.spec.out_time_dim is not None and info.S is not None:
                out.append((info, info.spec.out_time_dim))
                seen.add(l.name)
    return out
```

* `tree_flatten` 把 `node.args` 與 `node.kwargs` 攤平成一串 leaf（`torch.cat([a, b], 1)` 裡的 list 也會展開），再從中挑出 node。
* 一個輸入要帶時間軸（`out_time_dim` 不是 `None`），而且已經算出 `S`，才算數。pass 1 依拓撲順序處理，輸入的 `S` 一定已經算好；沒有 `S` 的是 `CONST` 這類沒有時間軸的 node。
* `seen` 去掉重複：`x * x` 或 `torch.cat([x, x], 1)` 只列出 `x` 一次。
* 順序就是引數順序。第一項 `ins[0]` 是 **參考輸入**：只有一個輸入的 Kind 用它的 `(S, a, b)`；`SYNC` 拿它的 `S` 和其他輸入比較；每次呼叫吃進的幀數也由它算出（§2.3）。

### 2.2 `_pass_rf`

```python
# streamization/analysis.py:109-154
def _pass_rf(node: Node, info: NodeInfo, infos: dict) -> None:
    spec = info.spec
    k = spec.kind
    if k is Kind.CONST or spec.extra.get("output"):
        return
    if spec.extra.get("placeholder"):
        info.S, info.a, info.b = Fraction(1), Fraction(0), Fraction(0)
        return
    ins = _time_inputs(node, infos)
    if not ins:
        return
    if spec.extra.get("outputs") is not None:     # RNN module node: treat like its y output
        pass
    src, _ = ins[0]
    S, a, b = src.S, src.a, src.b
    if k is Kind.SYNC:
        for other, _ in ins[1:]:
            if other.S != S:
                raise AlignmentError(node.name, f"inputs have different frame rates ({src.name}: S={S}, {other.name}: S={other.S})")
        a = min(i.a for i, _ in ins)
        b = max(i.b for i, _ in ins)
        info.S, info.a, info.b = S, a, b
    elif k in (Kind.POINTWISE, Kind.LAYOUT):
        info.S, info.a, info.b = S, a, b
    elif k is Kind.WINDOW:
        info.S = S * spec.s
        info.a = a - spec.pl * S if a != NEG_INF else NEG_INF
        info.b = b + (spec.k_eff - 1 - spec.pl) * S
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
    else:
        raise UnsupportedOpError(node.name, f"no receptive-field rule for kind {k}")
```

第 3 章 §2 與第 5 章 §2 各讀過其中幾個分支；這裡看整個函式的流程：

* 第 112-113 行：`CONST` 與 `output` node 沒有時間軸，直接返回，`S, a, b` 留在 `None`。報表只列出有 `S` 的 node（`report.py:154-155`），所以它們不會出現在報表裡。
* 第 114-116 行：placeholder 是起點，`S = 1, a = b = 0`。`Fraction` 讓之後的分數 `S` 保持精確（第 5 章 §1.1）。
* 第 117-119 行：沒有帶時間軸輸入的 node 也直接返回。這種 node 通常在第 9 章就被分成 `CONST`，這裡是保險。
* 第 120-121 行什麼也不做（`pass`）。註解說 RNN node 的 tuple 值「當作它的 `y`」處理，而下面的 `RNN` 分支本來就只算 `y` 的 `(S, a, b)`，所以這兩行沒有作用。
* 第 122-123 行：取參考輸入的 `(S, a, b)`。
* 第 124-130 行：`SYNC` 先確認所有輸入的 `S` 相同，不同就丟 `AlignmentError`；再取聯集 `[min a, max b]`。`min` 碰到 `−inf` 也得到 `−inf`。實際上幀率不同的分支長度也不同，通常在第 8 章的 shape run 就先失敗了（第 4 章 §3.3），這個檢查是後盾。
* 第 131-152 行：§1.2 表格的逐行翻譯。會移動 `a` 的分支都寫成 `... if a != NEG_INF else NEG_INF`，讓 `−inf` 一路保持。最後一個分支（第 151-152 行）由 `RNN` 與 `SCAN`（沿時間的累加，見第 18 章 E3）共用：之前的每一幀都會影響幀 `j`，所以 `a = −inf`，lookahead `b` 沿用輸入的。
* 第 153-154 行：沒有規則的 `Kind` 丟錯。十一種 `Kind` 都有對應（`CONST` 在最前面處理），所以正常不會走到這裡。

### 2.3 `analyze`：從 pass 1 到每次呼叫的幀數

```python
# streamization/analysis.py:351-365
def analyze(gm, infos: dict, hop: Optional[int] = None, time_dim: int = -1, int_state: bool = True) -> Analysis:
    order = [n.name for n in gm.graph.nodes]
    nodes = {n.name: n for n in gm.graph.nodes}
    input_name = next(n for n in order if infos[n].spec.extra.get("placeholder"))
    output_node = next(n for n in order if nodes[n].op == "output")

    # resolve RNN constant h0 values
    for name in order:
        spec = infos[name].spec
        if spec.kind is Kind.RNN and spec.extra.get("h0") is not None:
            from torch.utils._pytree import tree_map
            spec.extra["h0_value"] = tree_map(lambda n: getattr_recursive(gm, n.target), spec.extra["h0"])     # live

    for name in order:
        _pass_rf(nodes[name], infos[name], infos)
```

* `order` 是所有 node 名稱，`gm.graph.nodes` 本來就是拓撲順序（第 2 章）。`input_name` 是帶 `extra["placeholder"]` 的 node（第 9 章 §2.10），`output_node` 是 `output` node。`time_dim` 參數沒有被用到：時間軸在第 8 章就已經記在每個 node 的 spec 裡了。
* 第 357-362 行：RNN 的初始 state 若是模型的屬性，第 9 章 §2.7 在 `extra["h0"]` 記下了它的 `get_attr` node。這裡用 `getattr_recursive`（`:418-421`，把 `"g.h0"` 按點切開、逐層 `getattr`）取出 tensor 本身（不是副本），存成 `extra["h0_value"]`；`init_state` 在每次串流開始時才複製，所以 `streamize` 之後更新的 h0 也跟得上。`tree_map` 讓 LSTM 的 `(h0, c0)` 一次處理完。
* 第 364-365 行：pass 1。

接著第 367-377 行算最小 hop 並檢查 `hop`，程式碼在第 5 章 §2 讀過。然後是輸出摘要與 `T_max`：

```python
# streamization/analysis.py:379-394
# output summary
out_infos = []
for info, _ in _time_inputs(nodes[output_node], infos):
    out_infos.append(info)
# How long the frame-count simulation below must run to reach steady state. Downstream of an RNN
# `a` is -inf and the receptive field is unbounded, but what has to saturate is the branch warm-up
# (sync delay lines, FIFO fills), which is governed by the always-finite lookahead `b`; falling back
# to `b` there keeps the horizon finite without truncating the counts. Taken over every node, not
# just the outputs, because `b` shrinks across a window whose left padding exceeds `k_eff - 1`.
spans = [float(i.b - i.a) if i.a != NEG_INF else float(i.b)
         for i in infos.values() if i.a is not None and i.b is not None]
span = max(spans + [0.0])
T_max = int(max(4 * hop, 2 * math.ceil(span) + 2 * hop, 64))
T_max = ((T_max + hop - 1) // hop) * hop
T_steady = T_max
T = np.arange(T_max + 1, dtype=np.int64)
```

* 第 380-382 行：`output_infos` 是 graph 回傳的帶時間軸 tensor，用 `_time_inputs` 從 `output` node 的引數挑出來。`Analysis` 的三個摘要屬性 `S_out`、`lookahead`、`receptive_field` 都只讀第一個（`:44-54`，練習 E4）。
* 第 388-392 行：§1.3 的 span 與 `T_max`。`i.a is not None` 排除沒有 `S` 的 node；`((T_max + hop − 1) // hop) * hop` 是整數的向上取整。
* 第 393-394 行：`T_steady` 就是 `T_max`；`T` 是 `0 … T_max` 的陣列，pass 2 用它一次算出所有 `T` 的幀數（第 6 章 §2）。

第 396-402 行跑 pass 2（第 11 章）。它拿到 `batch`，也就是範例輸入在 batch 軸上的大小（第 8 章找到的 batch 軸；找不到時是 `None`），這樣 batch 與其他維度合併的 state — 例如逐頻率 RNN 的 `(B·F, T, C)` 輸入 — 會把那一維記成 `'B*F'` 而不是 `'B'`（`_state_shape`，第 11 章）。最後：

```python
# streamization/analysis.py:404-415
for name in order:
    info = infos[name]
    if info.S is not None:
        ins = _time_inputs(nodes[name], infos)
        info.in_frames_per_call = (hop / ins[0][0].S) if ins else Fraction(hop)
        info.out_frames_per_call = hop / info.S

for st in states:
    st.example_batch = batch
an = Analysis(infos=infos, order=order, input_name=input_name, output_node=output_node, min_hop=H, hop=hop,
              T_max=T_max, state_specs=states, output_infos=out_infos, example_batch=batch)
return an
```

* 第 404-409 行：每個有 `S` 的 node 填入每次呼叫的幀數。以 `hop` 個網路輸入幀呼叫一次，累積 stride 為 `S` 的 node 吐出 `hop / S` 幀（第 5 章 §1.6）；它吃進的是參考輸入吐出的 `hop / S_in` 幀；placeholder 沒有輸入，吃進的就是 `hop`。這是 steady state 下的每次呼叫幀數；`hop` 不是最小 hop 的倍數時可能不是整數（§3.2）。
* 第 411-412 行：這個 `batch` 以 `example_batch` 抄進每個 `StateSpec`：state 的 shape 裡 batch 那一維記成 `'B'`（或 `'B*k'`，每個 batch 項目 k 個 row；第 7 章 §1.3），計算 bytes 時就用這個數字代入（`temporal.py:92-93`）。
* 第 413-415 行：打包成 `Analysis`（`:29-42`）。`H` 是最小 hop，`hop` 是實際使用的 hop。

## 3. 手算範例

以下程式碼依序在同一個 Python session 裡執行（從 repo 根目錄）。

### 3.1 CRNN

```python
import sys, math, warnings
sys.path.insert(0, "tests"); sys.path.insert(0, "examples")
import numpy as np
import torch, torch.nn as nn
from streamization.analysis import analyze
from helpers import classify
from crnn import CRNN

class Seq(nn.Module):                 # 和 tests/test_analysis.py:20-26 相同
    def __init__(self, *mods):
        super().__init__()
        self.body = nn.Sequential(*mods)
    def forward(self, x):
        return self.body(x)

def table(an):                        # 每個有 S 的 node 一列，最後一行是摘要
    for n in an.order:
        i = an.infos[n]
        if i.S is None:
            continue
        print(f"{n:10s} {i.spec.kind.value:9s} S={str(i.S):4s} a={str(i.a):5s} b={str(i.b):5s} rf={i.rf} look={i.lookahead} "
              f"in/call={i.in_frames_per_call} out/call={i.out_frames_per_call}")
    print("min_hop", an.min_hop, "hop", an.hop, "T_max", an.T_max, "S_out", an.S_out, "rf", an.receptive_field, "look", an.lookahead)

torch.manual_seed(0)
gm, infos = classify(CRNN().eval(), torch.randn(1, 1, 256))
table(analyze(gm, infos))
```

```
x          pointwise S=1    a=0     b=0     rf=1.0 look=0.0 in/call=4 out/call=4
c1         window    S=2    a=-2    b=2     rf=5.0 look=2.0 in/call=4 out/call=2
relu       pointwise S=2    a=-2    b=2     rf=5.0 look=2.0 in/call=2 out/call=2
c2         window    S=2    a=-4    b=4     rf=9.0 look=4.0 in/call=2 out/call=2
relu_1     pointwise S=2    a=-4    b=4     rf=9.0 look=4.0 in/call=2 out/call=2
add        sync      S=2    a=-4    b=4     rf=9.0 look=4.0 in/call=2 out/call=2
pool       window    S=4    a=-4    b=6     rf=11.0 look=6.0 in/call=2 out/call=1
transpose  layout    S=4    a=-4    b=6     rf=11.0 look=6.0 in/call=1 out/call=1
gru        rnn       S=4    a=-inf  b=6     rf=inf look=6.0 in/call=1 out/call=1
getitem    layout    S=4    a=-inf  b=6     rf=inf look=6.0 in/call=1 out/call=1
fc         pointwise S=4    a=-inf  b=6     rf=inf look=6.0 in/call=1 out/call=1
min_hop 4 hop 4 T_max 64 S_out 4 rf inf look 6.0
```

* `c1`、`c2`、`pool` 的 `(S, a, b)` 在第 3 章 §3.1 手算過。`relu`、`relu_1`、`transpose`、`getitem`、`fc` 沿用輸入的值。
* `add` 是 `SYNC`：輸入 `relu_1`（`a = −4, b = 4`）與 `relu`（`a = −2, b = 2`）的 `S` 都是 2，聯集是 `[−4, 4]`。
* `gru` 讓 `a = −inf`、`rf = inf`，`b = 6` 不變。
* 最小 hop：`S` 的分子是 `1, 2, 4` → `lcm = 4`，沒有指定 `hop`，所以 `hop = 4`。`in/call` 與 `out/call` 就是 `4 / S_in` 與 `4 / S`，例如 `pool` 吃 `4/2 = 2` 幀、吐 `4/4 = 1` 幀。
* `T_max`：GRU 之後的 node span 退回 `b = 6`，最大的 span 是 `pool` 的 `6 − (−4) = 10`，所以 `max(4·4, 2·10 + 2·4, 64) = 64`，已經是 4 的倍數。
* 最後一行的 `S_out`、`rf`、`look` 是輸出 node `fc` 的值。

### 3.2 分數幀率與不是倍數的 hop

第 5 章 §3.1 手算過這條鏈（`tests/test_analysis.py:68-74`）：

```python
mk = lambda: Seq(nn.Conv1d(2, 2, 4, stride=2), nn.ConvTranspose1d(2, 2, 3, stride=3), nn.Conv1d(2, 2, 2, stride=2)).eval()
gm, infos = classify(mk(), torch.randn(1, 2, 60))
table(analyze(gm, infos))
```

```
x          pointwise S=1    a=0     b=0     rf=1.0 look=0.0 in/call=4 out/call=4
body_0     window    S=2    a=0     b=3     rf=4.0 look=3.0 in/call=4 out/call=2
body_1     convt     S=2/3  a=-4/3  b=3     rf=5.333333333333333 look=3.0 in/call=2 out/call=6
body_2     window    S=4/3  a=-4/3  b=11/3  rf=6.0 look=3.6666666666666665 in/call=6 out/call=3
min_hop 4 hop 4 T_max 64 S_out 4/3 rf 6.0 look 3.6666666666666665
```

分子 `1, 2, 2, 4` → 最小 hop 4，每次呼叫的幀數都是整數。改用 `hop=6`：

```python
gm, infos = classify(mk(), torch.randn(1, 2, 60))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    an6 = analyze(gm, infos, hop=6)
print([str(w.message) for w in caught])
table(an6)
print(np.diff(an6.infos["body_2"].counts[::6]).tolist())
```

```
['hop=6 is not a multiple of the minimal hop 4: per-call shapes will not be constant']
x          pointwise S=1    a=0     b=0     rf=1.0 look=0.0 in/call=6 out/call=6
body_0     window    S=2    a=0     b=3     rf=4.0 look=3.0 in/call=6 out/call=3
body_1     convt     S=2/3  a=-4/3  b=3     rf=5.333333333333333 look=3.0 in/call=3 out/call=9
body_2     window    S=4/3  a=-4/3  b=11/3  rf=6.0 look=3.6666666666666665 in/call=9 out/call=9/2
min_hop 4 hop 6 T_max 66 S_out 4/3 rf 6.0 look 3.6666666666666665
[3, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5]
```

`body_2` 每次呼叫平均吐 `6 / (4/3) = 9/2` 幀。最後一行是 pass 2 算出的 `N(T)` 在 `T = 0, 6, 12, …` 的差，也就是每次呼叫實際吐出的幀數：第一次呼叫還在 warm-up，只吐 3 幀，之後 4 與 5 交替，這就是第 6 章 §1.6 說的「shape 週期性變化」。`T_max` 是 66 而不是 64，因為要取到 6 的倍數（§3.3）。

### 3.3 `T_max` 的幾個例子

用和 `analyze` 相同的算式印出 span 與取整前的值：

```python
def horizon(an):
    spans = [float(i.b - i.a) if i.a != float("-inf") else float(i.b) for i in an.infos.values() if i.a is not None]
    span = max(spans + [0.0])
    raw = int(max(4 * an.hop, 2 * math.ceil(span) + 2 * an.hop, 64))
    print(f"span={span} hop={an.hop} raw={raw} T_max={an.T_max}")

gm, infos = classify(nn.Sequential(nn.Conv1d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv1d(4, 1, 3, padding=1)).eval(), torch.randn(1, 1, 20))
horizon(analyze(gm, infos))
gm, infos = classify(Seq(nn.Conv1d(1, 1, 65, padding=32, stride=3)), torch.randn(1, 1, 300))
horizon(analyze(gm, infos))
horizon(an6)
```

```
span=4.0 hop=1 raw=64 T_max=64
span=64.0 hop=3 raw=134 T_max=135
span=5.0 hop=6 raw=64 T_max=66
```

* 第 1 章的兩層 conv 小模型：span `2 − (−2) = 4`，`max(4, 8 + 2, 64)` 落在下限 64。
* `Conv1d(k=65, p=32, s=3)`：span `32 − (−32) = 64`，`2·64 + 2·3 = 134` 超過下限；134 不是 3 的倍數，向上取到 135。
* §3.2 的 `hop=6`：span 是 `body_2` 的 `11/3 − (−4/3) = 5`，取整前是 64，向上取到 6 的倍數 66。

### 3.4 RNN 之後的 horizon

`tests/test_rnn.py:71` 的模型：GRU 之後分成兩條 conv，一條 lookahead 100 幀、一條 1 幀，再相加。

```python
class RnnBranches(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.GRU(4, 4, batch_first=True)
        self.big = nn.Conv1d(4, 4, 201, padding=100)     # lookahead 100
        self.small = nn.Conv1d(4, 4, 3, padding=1)       # lookahead 1
    def forward(self, x):                                # (B, 4, T)
        h, _ = self.rnn(x.transpose(1, 2))
        h = h.transpose(1, 2)
        return self.big(h) + self.small(h)

torch.manual_seed(0)
gm, infos = classify(RnnBranches().eval(), torch.randn(1, 4, 600))
anr = analyze(gm, infos)
for n in ("big", "small", "add"):
    i = anr.infos[n]
    print(n, i.spec.kind.value, i.a, i.b)
horizon(anr)
print([(s.name, s.role, s.steady_frames) for s in anr.state_specs])
print(anr.infos["add"].sync_surplus["small"][64])
```

```
big window -inf 100
small window -inf 1
add sync -inf 100
span=100.0 hop=1 raw=202 T_max=202
[('s0_rnn_h', 'h', 0), ('s1_big_fifo', 'fifo', 200), ('s2_small_fifo', 'fifo', 2), ('s3_add_sync_small', 'sync', 99)]
63
```

GRU 之後每個 node 的 `a` 都是 `−inf`，span 改用 `b`：`big` 是 `0 + (201 − 1 − 100) = 100`，所以 `T_max = 2·100 + 2 = 202`。`add` 要替 `small` 分支存一條 99 幀的 delay line（`100 − 1`，第 4 章 §1.3），這條 delay line 要到 `big` 吐出第一幀（`T = 101`）才停止成長。最後一行是 `T = 64` 時 delay line 的長度：若把 RNN 之後的 span 當成 0，`T_max` 會落在下限 64，回報的 delay line 就只有 63 幀，比串流時真正需要的 99 幀少。

## 4. 練習

**E1.** 手算 `ConstantPad1d((4, 0)) → Conv1d(2, 2, 5) → AvgPool1d(3, stride=2, padding=1)`（`tests/test_analysis.py:135` 的 `asym_pad` 模型）每個 node 的 `(S, a, b)`，再用 `analyze` 驗證。

<details><summary>參考解答</summary>

Pad 是 `k_eff = s = 1, pl = 4, pr = 0` 的 `WINDOW`：`S = 1, a = 0 − 4 = −4, b = 0 + (1 − 1 − 4) = −4`，就是純粹延遲 4 幀（`b < 0`，第 3 章練習 E3）。Conv `k=5 p=0`：`S = 1, a = −4, b = −4 + 4 = 0`。AvgPool `k=3 s=2 pl=1`：`S = 2, a = −4 − 1 = −5, b = 0 + (3 − 1 − 1)·1 = 1`。輸出 `rf = 1 − (−5) + 1 = 7`、lookahead 1、最小 hop 2。

```python
gm, infos = classify(Seq(nn.ConstantPad1d((4, 0), 0.0), nn.Conv1d(2, 2, 5), nn.AvgPool1d(3, stride=2, padding=1)).eval(), torch.randn(1, 2, 40))
table(analyze(gm, infos))
```

```
x          pointwise S=1    a=0     b=0     rf=1.0 look=0.0 in/call=2 out/call=2
body_0     window    S=1    a=-4    b=-4    rf=1.0 look=0.0 in/call=2 out/call=2
body_1     window    S=1    a=-4    b=0     rf=5.0 look=0.0 in/call=2 out/call=2
body_2     window    S=2    a=-5    b=1     rf=7.0 look=1.0 in/call=2 out/call=1
min_hop 2 hop 2 T_max 64 S_out 2 rf 7.0 look 1.0
```
</details>

**E2.** 把 E1 的 pad 改到右邊：`ConstantPad1d((0, 4)) → Conv1d(2, 2, 5)`。預測每個 node 的 `(S, a, b)`。為什麼 pass 1 的規則裡沒有 `pr`？

<details><summary>參考解答</summary>

Pad 的 `pl = 0`：`a = b = 0`，`pr = 4` 不影響。Conv：`a = 0`、`b = 0 + (5 − 1 − 0) = 4`，和沒有 pad 的 conv 一樣。

```python
gm, infos = classify(Seq(nn.ConstantPad1d((0, 4), 0.0), nn.Conv1d(2, 2, 5)).eval(), torch.randn(1, 2, 40))
table(analyze(gm, infos))
```

```
x          pointwise S=1    a=0     b=0     rf=1.0 look=0.0 in/call=1 out/call=1
body_0     window    S=1    a=0     b=0     rf=1.0 look=0.0 in/call=1 out/call=1
body_1     window    S=1    a=0     b=4     rf=5.0 look=4.0 in/call=1 out/call=1
min_hop 1 hop 1 T_max 64 S_out 1 rf 5.0 look 4.0
```

`[j·S + a, j·S + b]` 描述的是輸出幀 `j` 讀取哪些 *網路輸入* 幀。right padding 接在序列最後面，不是網路輸入；它只讓 offline 輸出多出最後幾幀，而串流時這幾幀由 `flush` 在自己的 FIFO 尾端補上 `pr` 幀之後才算出來（第 6 章 §1.4）。所以 `pr` 只影響輸出長度（第 8 章的 `_check`）與 flush，不影響 `a`、`b`。
</details>

**E3.** 為什麼 `analyze` 要把 `T_max` 向上取到 `hop` 的倍數（`analysis.py:392`）？用 CRNN 的 `pool` FIFO 說明，如果在不是 4 的倍數的 `T` 讀取 steady 大小會發生什麼事。

<details><summary>參考解答</summary>

`T_steady = T_max` 是 pass 2 讀取每個 state 的 `steady_frames` 的位置，而呼叫之間保存的 state 是 `T` 為 `hop` 的倍數時的大小。CRNN 的 `pool`（`k = 2, s = 2, pl = 0`）的 FIFO 幀數是 `pl + N_in − s·N`（第 6 章 §1.2），在兩次呼叫之間會變動：

```python
gm, infos = classify(CRNN().eval(), torch.randn(1, 1, 256))
an = analyze(gm, infos)
fifo = 0 + an.infos["add"].counts - 2 * an.infos["pool"].counts
print(fifo[58:65].tolist(), an.T_max)
```

```
[1, 0, 0, 1, 1, 0, 0] 64
```

這是 `T = 58 … 64` 的 FIFO 幀數：`T` 除以 4 餘 1 或 2 時是 1 幀，是 4 的倍數時是 0。在 `T_max = 64` 讀到 0，這是每次呼叫結束時真正保存的大小。若 `T_max` 是 66 這種不是 4 的倍數的值，就會讀到 1 幀，高估 keeping buffer（第 6 章 §1.3 的 `steady = 0`、`max = 1`）。
</details>

**E4.** 給 CRNN 加第二個輸出：回傳 `(self.fc(y), p)`，其中 `p` 是 `pool` 的輸出。`Analysis.S_out`、`.lookahead`、`.receptive_field` 會回報什麼？為什麼這是一個限制？

<details><summary>參考解答</summary>

```python
class CRNN2(CRNN):
    def forward(self, x):
        y = torch.relu(self.c1(x))
        y = torch.relu(self.c2(y)) + y
        p = self.pool(y)
        y, _ = self.gru(p.transpose(1, 2))
        return self.fc(y), p

gm, infos = classify(CRNN2().eval(), torch.randn(1, 1, 256))
an = analyze(gm, infos)
print([i.name for i in an.output_infos], an.S_out, an.lookahead, an.receptive_field, an.infos["pool"].rf)
```

```
['fc', 'pool'] 4 6.0 inf 11.0
```

三個摘要屬性只讀 `output_infos[0]`（`analysis.py:44-54`），也就是第一個帶時間軸的輸出 `fc`。`pool` 輸出的 `rf = 11` 只能從它自己那一列看到；兩個輸出的 lookahead 或 `S` 不同時，摘要只反映第一個。`T_max` 不受影響：它對每個 node 取 span，已經涵蓋 `pool`。
</details>

## 下一章

[第 11 章 — 分析 pass 2：幀數模擬與 state 大小](ch11_analysis_counts_and_states_zh.md)：有了 `S, a, b` 與 `T_max`，`_pass_counts` 逐 node 模擬 `N(T)` 並導出每個 `StateSpec`。
