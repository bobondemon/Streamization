# 第 10 章 — 分析 pass 1：`S`、`a`、`b` 與最小 hop

[← 回大綱](table_of_content_zh.md) · English: [ch10_analysis_rf_pass.md](ch10_analysis_rf_pass.md) · 下一章：[第 11 章 — 分析 pass 2](ch11_analysis_counts_and_states_zh.md)

## 目標

* 對每一種 `Kind`，推導「由輸入的 `(S, a, b)` 得到本 node 的 `(S, a, b)`」的規則，並逐行對照 `_pass_rf`。
* 讀懂 `analyze()` 直到幀數模擬之前的部分：`h0` 解析、最小 hop、hop 警告、輸出摘要、`T_max`、
  `in/out_frames_per_call`、`example_batch`。
* 手算 CRNN 鏈與一條分數幀率鏈，並以 `analyze` 驗證。

先備知識：[ch03](ch03_receptive_field_single_path_zh.md)（`[j·S + a, j·S + b]`）、[ch04](ch04_multipath_alignment_zh.md)
（`SYNC`）、[ch05](ch05_fractional_rates_and_min_hop_zh.md)（分數 `S`、`min_hop = lcm`）、[ch07](ch07_pipeline_and_data_structures_zh.md)
（`NodeInfo`、`TemporalSpec`）。Pass 2（`_pass_counts`、state 大小）在 [ch11](ch11_analysis_counts_and_states_zh.md)。

## 1. 觀念

### 1.1 不變量

對每個帶時間軸的 node，輸出幀 `j` 依賴網路輸入幀 `[j·S + a, j·S + b]`（ch03）。`S` 是累積 stride（一個 `Fraction`），
純 conv 堆疊時 `a ≤ 0 ≤ b`（`−a` 是 Distill 的 effective padding），經過 RNN 後 `a = −inf`。Pass 1 依 topological
順序走過整張圖，對每個 node 把 *它輸入的* `(S, a, b)` 與它自己的 `TemporalSpec` 結合。下面所有規則都是同一個代換的實例：
若本 node 的輸出 `j` 讀取 *它的輸入* 幀 `i ∈ [lo(j), hi(j)]`，而輸入幀 `i` 讀取網路輸入 `[i·S + a, i·S + b]`，
則輸出 `j` 讀取網路輸入 `[lo(j)·S + a, hi(j)·S + b]`。

### 1.2 每種 `Kind` 的規則

| `Kind` | `lo(j), hi(j)`（輸入幀） | `S'` | `a'` | `b'` |
|---|---|---|---|---|
| placeholder | — | `1` | `0` | `0` |
| `POINTWISE`、`LAYOUT`、`CROP_TAIL` | `j, j` | `S` | `a` | `b` |
| `WINDOW`（`k_eff, s, pl`） | `j·s − pl`、`j·s − pl + k_eff − 1` | `S·s` | `a − pl·S` | `b + (k_eff − 1 − pl)·S` |
| `CONVT`（`k_eff, s, p`） | `(j + p − k_eff + 1)/s`、`(j + p)/s` | `S/s` | `a + (p − k_eff + 1)/s · S` | `b + p/s · S` |
| `UPSAMPLE`（`f`） | `(j − f + 1)/f`、`j/f`（即 `⌊j/f⌋`） | `S/f` | `a − (f − 1)/f · S` | `b` |
| `CROP_HEAD`（`c`） | `j + c`、`j + c` | `S` | `a + c·S` | `b + c·S` |
| `RNN` | `−∞`、`j` | `S` | `−inf` | `b` |
| `SYNC` | 所有輸入 | `S`（全部相等） | `min aᵢ` | `max bᵢ` |

推導：

* **WINDOW** 就是 Distill 式 3–5 改寫成相對於錨點 `j·S'`：視窗從 `j·s` 往前 `pl` 個輸入幀開始，所以錨點位移 `−pl·S`；
  結束於 `k_eff − 1` 幀之後。
* **CONVT**：transposed conv（stride `s`、padding `p`）的輸入幀 `i` 貢獻到輸出 `[i·s − p, i·s − p + k_eff − 1]`；
  反過來，輸出 `j` 讀取 `i ∈ [(j + p − k_eff + 1)/s, (j + p)/s]`。錨點是 `j·S/s`，因此得到那兩個偏移。只有這個實數區間裡的
  *整數* `i` 真的有貢獻，所以這個界限是超集合（README "Notes / limitations"、`tests/test_analysis.py:173-174`）。
* **UPSAMPLE**：輸出 `j` 複製輸入 `⌊j/f⌋ ∈ [(j − f + 1)/f, j/f]`。
* **CROP_HEAD** 把每一幀位移 `c`；**CROP_TAIL** 只移除尾端的幀，所以 `j` 仍讀 `j`。
* **RNN**（單向）依賴過去的一切：`a = −inf`；未來界限 `b` 直接繼承。
* **SYNC**（ch04）：所有輸入的 `S` 必須相同（否則 `AlignmentError`）；區間的聯集是 `[min a, max b]`。
  每條規則遇到傳入的 `a = −inf` 都保持 `−inf`。

### 1.3 最小 hop 與 `T_max`

以每次 `H` 個輸入幀的 hop 呼叫時，累積 stride `S = n/d` 的 node 每次吐 `H/S = H·d/n` 幀；要讓每個 node 都是整數，
若且唯若每個分子 `n` 都整除 `H`，因此 `min_hop = lcm(n)`（ch05）。任何 `hop` 都接受；不是倍數的 hop 只會觸發警告，
因為那時 shape 會逐次變動。

`T_max` 是 ch11 幀數模擬的視野：`N(T)` 在 `T = 0 … T_max` 上計算，state 大小在 `T_steady = T_max` 讀取。它必須涵蓋
warm-up（網路進入穩態前需要 `b` 幀 lookahead 與 `b − a` 幀 context），再加上至少一整個 hop 的餘裕，所以 `analyze` 取
`max(4·hop, 2·⌈span⌉ + 2·hop, 64)` 並 *向上* 取整到 `hop` 的倍數 — 穩態只存在於 hop 的倍數（README "A steady state
always exists"）。這裡用的 span 是 `b − a`（不是 `b − a + 1`），且對 *每個* node 取 max 而非只看輸出，因為左 padding
超過 `k_eff − 1` 的 window 會讓 `b` 變小。`a = −inf` 時退回用 lookahead `b`：RNN 之後 receptive field 無界，但模擬要
追上的是分支 warm-up，而那由 `b` 界定。若在此用 `0`，視野會塌回 `64` 幀的下限，並低估所有還沒飽和的 state
（`tests/test_rnn.py`）。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| 階段 2 的結果 | `analysis.py:29-79` `Analysis` | `infos, order, input_name, output_node, min_hop, hop, T_max, state_specs, output_infos, example_batch` |
| 輸出摘要 | `analysis.py:43-53` `S_out`、`lookahead`、`receptive_field` | 都讀 `output_infos[0]` |
| 分支對齊報表 | `analysis.py:55-71` `sync_details` | centre、delay、`misaligned` 旗標（ch04、ch14） |
| keeping buffer | `analysis.py:73-79` `keeping_bytes_steady/max` | `StateSpec.bytes_*` 的總和 |
| 帶時間軸的輸入 | `analysis.py:87-98` `_time_inputs` | 去重、依 arg 順序；第一個是參考 |
| transposed-conv 常數 | `analysis.py:101-105` `_convt_consts` | `τ, D, h` — pass 2 使用（ch11） |
| pass 1 | `analysis.py:108-153` `_pass_rf` | 每種 `Kind` 一個分支 |
| 進入點 | `analysis.py:289-352` `analyze` | `h0`、pass 1、最小 hop、摘要、`T_max`、pass 2、每次呼叫的幀數 |
| 屬性查找 | `analysis.py:355-358` `getattr_recursive` | `"g.h0"` → tensor |

### 2.1 `_time_inputs`：哪些輸入算數，哪一個是參考

```python
# streamization/analysis.py:87-98
def _time_inputs(node: Node, infos: dict) -> list:
    """[(NodeInfo, time_dim)] of time-bearing tensor inputs of `node` (deduplicated, arg order)."""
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

一個輸入只有在帶時間軸 *且* 已經有 `S`（也就是位於 placeholder 下游）時才算數。`x + x` 只列出 `x` 一次。
單輸入的 kind 以第一項為 *那個* 輸入；`SYNC` 以第一項為參考，其他輸入的 `S` 都必須與它相同，
`in_frames_per_call` 也由它算出（`:336`）。

### 2.2 `_pass_rf`

```python
# streamization/analysis.py:121-151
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
```

這正是 §1.2 的表格逐字翻譯。`min(−inf, …)` 保持 `−inf`，所以接在 RNN 分支之後的 `SYNC` 也是無限的。
兩個提前 return（`:111-118`）跳過 `CONST` / `output` node 與 placeholder（`S = 1, a = b = 0`）；
沒有時間輸入的 node（常數運算式）就留著 `S = None`，永遠不會出現在報表裡（`report.py:154-155`）。

### 2.3 `analyze` 到幀數模擬之前

```python
# streamization/analysis.py:296-315
for name in order:                                            # 解析 RNN 的常數 h0
    spec = infos[name].spec
    if spec.kind is Kind.RNN and spec.extra.get("h0") is not None:
        spec.extra["h0_value"] = tree_map(lambda n: getattr_recursive(gm, n.target).detach().clone(), spec.extra["h0"])
for name in order:
    _pass_rf(nodes[name], infos[name], infos)
H = 1                                                         # 最小 hop
for name in order:
    S = infos[name].S
    if S is not None:
        H = _lcm(H, S.numerator)
if hop is None:
    hop = H
if hop % H != 0:
    warnings.warn(f"hop={hop} is not a multiple of the minimal hop {H}: per-call shapes will not be constant")
```

RNN 的 `h0` 是一個 `get_attr` node（ch09）；`getattr_recursive(gm, "g.h0")` 取出 tensor，讓 pass 2 能把它存成
`StateSpec.init_tensor`。接著是輸出摘要與視野：

```python
# streamization/analysis.py:318-332
out_infos = [info for info, _ in _time_inputs(nodes[output_node], infos)]
spans = [float(i.b - i.a) if i.a != NEG_INF else float(i.b)
         for i in infos.values() if i.a is not None and i.b is not None]
span = max(spans + [0.0])
T_max = int(max(4 * hop, 2 * math.ceil(span) + 2 * hop, 64))
T_max = ((T_max + hop - 1) // hop) * hop
T_steady = T_max
T = np.arange(T_max + 1, dtype=np.int64)
```

`output_infos` 是圖回傳的帶時間軸 tensor（`Analysis.S_out`、`.lookahead`、`.receptive_field` 讀第一個）。
Pass 2（ch11）之後，每個有 `S` 的 node 會填入每次呼叫的幀數（`:338-343`）：`in_frames_per_call = hop / 第一個輸入的 S`、
`out_frames_per_call = hop / S`，而 `example_batch` 是範例輸入的 batch 大小（`:345-351`），並複製到每個 `StateSpec`。

## 3. 手算範例

### 3.1 手算 CRNN 鏈

用 §1.2 的表格走過 `x → c1 → relu → c2 → relu_1 → add → pool → transpose → gru → getitem → fc`：

| node | 規則 | `S` | `a` | `b` |
|---|---|---|---|---|
| `x` | placeholder | 1 | 0 | 0 |
| `c1`（`k5 s2 pl2`） | WINDOW | `1·2 = 2` | `0 − 2·1 = −2` | `0 + (5−1−2)·1 = 2` |
| `relu` | POINTWISE | 2 | −2 | 2 |
| `c2`（`k3 s1 pl1`） | WINDOW | `2·1 = 2` | `−2 − 1·2 = −4` | `2 + (3−1−1)·2 = 4` |
| `relu_1` | POINTWISE | 2 | −4 | 4 |
| `add`（`relu_1`、`relu`） | SYNC | 2 | `min(−4, −2) = −4` | `max(4, 2) = 4` |
| `pool`（`k2 s2 pl0`） | WINDOW | `2·2 = 4` | `−4 − 0 = −4` | `4 + (2−1−0)·2 = 6` |
| `transpose` | LAYOUT | 4 | −4 | 6 |
| `gru` | RNN | 4 | `−inf` | 6 |
| `getitem`、`fc` | LAYOUT、POINTWISE | 4 | `−inf` | 6 |

最小 hop：分子 `1, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4` → `lcm = 4`。`T_max`：輸出的 `a = −inf`，所以它自己的 span 退回
`b = 6`，但 `pool` 的 span 是 `6 − (−4) = 10`，而視野對每個 node 取 max，因此
`T_max = max(16, 20 + 8, 64) = 64`，已是 4 的倍數。驗證：

```python
import sys, warnings; warnings.simplefilter("ignore")
sys.path.insert(0, "tests"); sys.path.insert(0, "examples")
import torch, torch.nn as nn
from streamization.analysis import analyze
from helpers import classify
from crnn import CRNN
torch.manual_seed(0)
gm, infos = classify(CRNN().eval(), torch.randn(1, 1, 256))
an = analyze(gm, infos)
for n in an.order:
    i = an.infos[n]
    if i.S is None: continue
    print(f"{n:10s} {i.spec.kind.value:9s} S={str(i.S):4s} a={str(i.a):5s} b={str(i.b):3s} rf={i.rf} look={i.lookahead} "
          f"in/call={i.in_frames_per_call} out/call={i.out_frames_per_call}")
print("min_hop", an.min_hop, "hop", an.hop, "T_max", an.T_max, "S_out", an.S_out, "rf", an.receptive_field, "look", an.lookahead)
print(an.sync_details())
```

```
x          pointwise S=1    a=0     b=0   rf=1.0 look=0.0 in/call=4 out/call=4
c1         window    S=2    a=-2    b=2   rf=5.0 look=2.0 in/call=4 out/call=2
relu       pointwise S=2    a=-2    b=2   rf=5.0 look=2.0 in/call=2 out/call=2
c2         window    S=2    a=-4    b=4   rf=9.0 look=4.0 in/call=2 out/call=2
relu_1     pointwise S=2    a=-4    b=4   rf=9.0 look=4.0 in/call=2 out/call=2
add        sync      S=2    a=-4    b=4   rf=9.0 look=4.0 in/call=2 out/call=2
pool       window    S=4    a=-4    b=6   rf=11.0 look=6.0 in/call=2 out/call=1
transpose  layout    S=4    a=-4    b=6   rf=11.0 look=6.0 in/call=1 out/call=1
gru        rnn       S=4    a=-inf  b=6   rf=inf look=6.0 in/call=1 out/call=1
getitem    layout    S=4    a=-inf  b=6   rf=inf look=6.0 in/call=1 out/call=1
fc         pointwise S=4    a=-inf  b=6   rf=inf look=6.0 in/call=1 out/call=1
min_hop 4 hop 4 T_max 64 S_out 4 rf inf look 6.0
[{'node': 'add', 'S': Fraction(2, 1), 'branches': [{'input': 'relu_1', 'a': Fraction(-4, 1), 'b': Fraction(4, 1), 'centre': Fraction(0, 1), 'delay_steady': 0, 'delay_max': 0}, {'input': 'relu', 'a': Fraction(-2, 1), 'b': Fraction(2, 1), 'centre': Fraction(0, 1), 'delay_steady': 1, 'delay_max': 1}], 'misaligned': False, 'centre_spread': Fraction(0, 1)}]
```

ch01 報表的每一欄（`S rate a b rf lookahead in/call out/call`）都被重現。`sync_details` 顯示 `add` 的兩個分支
centre 都是 0（對齊）但 `b` 不同，這就是 `relu` 分支需要 1 幀 delay line 的原因（ch11）。

### 3.2 手算一條分數幀率鏈

`Conv1d(2, 2, 4, s=2) → ConvTranspose1d(2, 2, 3, s=3) → Conv1d(2, 2, 2, s=2)`（`tests/test_analysis.py:68-74`）：

| node | 規則 | `S` | `a` | `b` |
|---|---|---|---|---|
| `x` | placeholder | 1 | 0 | 0 |
| `body_0`（`k4 s2 p0`） | WINDOW | 2 | `0 − 0 = 0` | `0 + (4−1−0)·1 = 3` |
| `body_1`（`k3 s3 p0`） | CONVT | `2/3` | `0 + (0−3+1)/3 · 2 = −4/3` | `3 + 0/3 · 2 = 3` |
| `body_2`（`k2 s2 p0`） | WINDOW | `2/3 · 2 = 4/3` | `−4/3 − 0 = −4/3` | `3 + (2−1−0)·2/3 = 11/3` |

分子 `1, 2, 2, 4` → `min_hop = 4`；每次呼叫：`4/1, 4/2, 4/(2/3), 4/(4/3) = 4, 2, 6, 3`。

```python
mf = Seq(nn.Conv1d(2, 2, 4, stride=2), nn.ConvTranspose1d(2, 2, 3, stride=3), nn.Conv1d(2, 2, 2, stride=2)).eval()
gm, infos = classify(mf, torch.randn(1, 2, 60)); an = analyze(gm, infos)
```

```
x        pointwise S=1    a=0     b=0     rf=1.0 look=0.0 in/call=4 out/call=4
body_0   window  S=2    a=0     b=3     rf=4.0 look=3.0 in/call=4 out/call=2
body_1   convt   S=2/3  a=-4/3  b=3     rf=5.333333333333333 look=3.0 in/call=2 out/call=6
body_2   window  S=4/3  a=-4/3  b=11/3  rf=6.0 look=3.6666666666666665 in/call=6 out/call=3
min_hop 4 hop 4 T_max 64 rf 6.0 look 3.6666666666666665
```

若 `hop=6`（不是 4 的倍數）：

```
UserWarning: hop=6 is not a multiple of the minimal hop 4: per-call shapes will not be constant
hop 6 min_hop 4 out/call [Fraction(6, 1), Fraction(3, 1), Fraction(9, 1), Fraction(9, 2)]
```

`body_2` 會「每次吐 4.5 幀」：實際上是 4 與 5 交替。

### 3.3 Upsample、crop 與 `T_max`

`Conv1d(k3, s3) → Upsample(3) → Conv1d(k2) → [..., 2:] → [..., :-1]`：

```
x          pointwise S=1    a=0     b=0     rf=1.0 look=0.0
c          window    S=3    a=0     b=2     rf=3.0 look=2.0
u          upsample  S=1    a=-2    b=2     rf=5.0 look=2.0
d          window    S=1    a=-2    b=3     rf=6.0 look=3.0
getitem    crop_head S=1    a=0     b=5     rf=6.0 look=5.0
getitem_1  crop_tail S=1    a=0     b=5     rf=6.0 look=5.0
```

`u`：`S = 3/3 = 1`，`a = 0 − (2/3)·3 = −2`。`getitem`（crop 2）：兩個偏移都 `+2·1`。tail crop 不改變任何東西。
再看兩個 `T_max`：ch01 的兩層 conv 小模型（`span = b − a = 4`、`hop = 1`）得到 `max(4, 8 + 2, 64) = 64`；
`Conv1d(1, 1, 65, padding=32, stride=3)`（`b − a = 64`、`hop = 3`）得到 `max(12, 128 + 6, 64) = 134`，
向上取整到 3 的倍數：**135**。

## 4. 練習

**E1.** 手算 `ConstantPad1d((4, 0)) → Conv1d(2, 2, 5) → AvgPool1d(3, stride=2, padding=1)`
（`tests/test_analysis.py:135` 的 `asym_pad` 模型）每個 node 的 `(S, a, b)`，再跑 `analyze`。

<details><summary>參考解答</summary>

Pad 是 `k_eff = s = 1, pl = 4, pr = 0` 的 `WINDOW`：`S = 1, a = 0 − 4 = −4, b = 0 + (1−1−4) = −4`
（純粹延遲 4 幀）。Conv `k5 p0`：`S = 1, a = −4, b = −4 + 4 = 0`。AvgPool `k3 s2 pl1`：
`S = 2, a = −4 − 1 = −5, b = 0 + (3−1−1)·1 = 1`。輸出：`rf = 7`、lookahead 1、`min_hop = 2`。`analyze`
印出 `body_2 window S=2 a=-5 b=1 rf=7.0 look=1.0`。
</details>

**E2.** 在分數鏈裡，`body_1` 對輸出 `j = 1` 報告的區間是 `[1·2/3 − 4/3, 1·2/3 + 3] = [−2/3, 11/3]`，即輸入幀 0…3。
用 autograd 找出輸出 1 *實際* 依賴的輸入幀，並解釋差異（`tests/test_analysis.py:173-174`）。

<details><summary>參考解答</summary>

Autograd 對輸出 0、1、2 都給 `{0, 1, 2, 3}`，對輸出 3 給 `{2, 3, 4, 5}`。這裡 `j = 1` 的區間剛好精確，但一般而言這條規則
只是超集合：transposed conv 的輸出讀取一個寬 `(k_eff − 1)/s` 的實數區間裡的 *整數* `i`，而同一個 stride 格子裡不同的 `j`
讀到相同的 `i`，所以逐 `j` 的界限 `[j·S + a, j·S + b]` 無法對所有 `j` 同時緊。這就是為什麼經驗測試對 `convT` / `upsample`
只斷言 `d <= expected`，只對整數 stride 的模型要求相等。
</details>

**E3.** 為什麼 `analyze` 把 `T_max` *向上* 取整到 `hop` 的倍數（`analysis.py:330`），而不是直接取一個大常數？

<details><summary>參考解答</summary>

`T_steady = T_max` 是 pass 2 讀取每個 state 的 `steady_frames` 的位置。穩態只保證在 hop 的倍數存在（README：warm-up 後
state 大小在 `min_hop` 的倍數固定，否則週期變化）；在非倍數處讀取可能回報週期中途的大小。這個公式也隨 `rf` 與 `hop`
縮放，所以 receptive field 1000 幀的網路也會被模擬到足以完成 warm-up 的長度。
</details>

**E4.** 給 CRNN 加第二個輸出 — 回傳 `(self.fc(y), y_pool)`，其中 `y_pool = self.pool(...)`。`Analysis.S_out`、`.lookahead`、
`.receptive_field` 會報什麼？為什麼這是一個限制？

<details><summary>參考解答</summary>

它們只讀 `output_infos[0]`（`analysis.py:43-53`）：第一個帶時間軸的輸出 `fc`，所以 `S_out = 4`、lookahead 6、`rf = inf`。
`pool` 輸出（`rf = 11`）只能透過它自己的 `NodeInfo` 列看到。模擬視野（`:326-329`）不受影響：它對每個 node 取 span
而非只看輸出，所以已經涵蓋 `pool`。
</details>

## 下一章

[第 11 章 — 分析 pass 2：幀數模擬與 state 大小](ch11_analysis_counts_and_states_zh.md)：有了 `S, a, b` 與 `T_max`，
`_pass_counts` 逐 node 模擬 `N(T)` 並導出每個 `StateSpec`。
