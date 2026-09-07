# 第 5 章 — 分數幀率與最小 hop

[← 回大綱](table_of_content_zh.md) · English: [ch05_fractional_rates_and_min_hop.md](ch05_fractional_rates_and_min_hop.md) · 下一章：[第 6 章 — Exact FIFO 語意](ch06_exact_fifo_semantics_zh.md)

## 目標

* 把第 3 章的 receptive-field 算術延伸到 Distill 文章之外：transposed convolution（轉置卷積）、nearest
  upsampling（最近鄰上採樣）、時間軸的 crop（裁切），以及 RNN。
* 理解為什麼 `S` 是 `Fraction`（分數）、`rate = 1/S` 的意義，以及為什麼 **最小 hop** 是所有 `S` 分子的 `lcm`。
* 把 transposed conv 的三個常數 `tau, D, h` 讀成「overlap-add 的尾巴 / 被 padding 移除的幀 / 必須扣住的幀」，
  並知道分數路徑唯一的注意事項：`[a, b]` 界限是 superset（超集合）。

先備知識：[第 3 章](ch03_receptive_field_single_path_zh.md)。不需要第 4 章。

## 1. 觀念

### 1.1 `S` 是分數

第 3 章把 `S` 定義為「每個輸出幀對應幾個網路輸入幀」。stride 2 的 conv 讓 `S` 加倍；stride 3 的 transposed
conv 每個輸入幀產生 3 個輸出幀，把 `S` *除以* 3。經過 `Conv1d(s=2) → ConvTranspose1d(s=3)` 後，一個輸出幀對應
`2/3` 個輸入幀。因此 repo 把 `S`（以及 `a`、`b`）存成 Python `Fraction`：精確算術、不四捨五入，而 `rate = 1/S`
是該 node 每個網路輸入幀吐出的幀數（`1, 1/2, 3/2, ...`）。

### 1.2 Transposed convolution

`ConvTranspose1d(k, s, p, op)`，`k_eff = d·(k − 1) + 1`，把 `L` 個輸入幀映射到

```
L_out = (L − 1)·s − 2p + k_eff + op
```

（`axis.py:216-217` 用它驗證 trace 出來的長度）。機制上它是 **overlap-add**（重疊相加）：輸入幀 `i` 乘上 kernel
後加到「完整」輸出的位置 `i·s .. i·s + k_eff − 1`；然後兩端各裁掉 `p` 個位置，右端再多保留 `op` 個。所以完整輸出
的位置 `m = m' + p`（`m'` 是最終索引）受輸入幀 `i` 影響，條件為 `i·s ≤ m' + p ≤ i·s + k_eff − 1`，即
`i ∈ [(m' + p − k_eff + 1)/s, (m' + p)/s]`。若輸入已經讀網路輸入幀 `[i·S + a, i·S + b]`，輸出 `m'` 就從
`(m' + p − k_eff + 1)/s·S + a` 讀到 `(m' + p)/s·S + b`。令 `S' = S/s`：

```
S' = S / s        a' = a + (p − k_eff + 1)/s · S        b' = b + (p/s) · S
```

偏移現在是分數，而且界限是 *實數值*：`i` 必須是整數，所以真正的依賴集合可能比區間小（見 1.6）。

三個整數描述一個 transposed conv 的 streaming 行為（`analysis.py:101-105`）：

* `tau = max(k_eff − s, 0)` — **overlap-add 的尾巴**：輸入幀 `i` 加完後，它貢獻的最後 `tau` 個位置還在等
  *下一個* 輸入幀；它們以 `tail` state（不含 bias、固定大小 `tau`）在呼叫之間攜帶。
* `D = p + max(0, s − k_eff)` — 在 **開頭** 被左側裁切 `p` 移除的幀，加上當 `k_eff < s` 時每個輸入幀留下的
  `s − k_eff` 個空位（最後一個輸入幀的空位會被 offline 輸出長度切掉，所以也要算進去）。
* `h = max(0, D − tau − op)` — forward 必須 **扣住** 的幀：串流結尾時右側裁切 `p` 可能移除的比 `flush` 補上的
  （`tau + op`）還多，所以最後 `h` 個吐出的幀是暫定的，改存在 `hold` state 而不吐出。

### 1.3 Nearest upsampling

`Upsample(scale_factor=f, mode="nearest")` 把輸入幀 `i` 重複成輸出幀 `f·i .. f·i + f − 1`，所以輸出 `m` 讀輸入
`⌊m/f⌋ ∈ [(m − f + 1)/f, m/f]`：

```
S' = S / f        a' = a − (f − 1)/f · S        b' = b
```

`b` 不變（輸出 `m` 永遠不需要 `m/f` 之後的輸入），而 `a` 往左移將近一個輸入幀。只接受整數倍率與
`nearest` / `nearest-exact`（`registry.py:423-435`）；線性插值會被拒絕（`tests/test_upsample.py:19-21`）。

### 1.4 Crop

時間軸上的 slice 是延遲或扣住，不是視窗：

* `x[..., c:]`（**CROP_HEAD**）：輸出 `m` 是輸入 `m + c`，所以 `a' = a + c·S`、`b' = b + c·S`、`S` 不變；
  streaming graph *丟掉* 前 `c` 幀（一個很小的 `int8` 計數 state `drop`）。
* `x[..., :-c]`（**CROP_TAIL**）：輸出 `m` 是輸入 `m`：`(S, a, b)` 不變；streaming graph *扣住* 最後 `c` 幀
  （state `hold`），因為在 `flush` 之前它無法知道哪些幀是最後 `c` 幀。

`x[..., :c]`（固定前綴）與 `x[..., -c:]`（固定後綴）不可 streaming，會被拒絕（`registry.py:572-579`）。

### 1.5 RNN

`nn.RNN / GRU / LSTM`（單向）讀取所有過去的輸入：`a = −inf`、`b` 不變、`S` 不變（`analysis.py:150-151`）。
`rf` 變成 `inf`，`lookahead` 仍有限，中心無定義（`sync_details` 跳過這種分支）。hidden state 以固定大小的
state（`h`、`c`）攜帶。

### 1.6 最小 hop

Steady state 時，累積 stride 為 `S` 的 node 每次呼叫吐出 `hop / S` 幀。要讓 **每個** node 的這個數都是整數，
`hop` 必須是每個 `S` 分子的倍數（最簡分數下：`hop·den/num` 為整數若且唯若 `num | hop`）。因此

```
min_hop = lcm( numerator(S_n)  for all nodes n )
```

（`analysis.py:305-310`）。README 的例子：`Conv1d(s=2) → ConvTranspose1d(s=3) → Conv1d(s=2)` 的
`S = 1, 2, 2/3, 4/3`，分子 `1, 2, 2, 4`，`lcm = 4`；每次呼叫 `4 → 2 → 6 → 3` 幀。CRNN 的 `S = 1, 2, 4` →
`lcm = 4`。使用者指定的 `hop` 若不是倍數只會觸發警告（`analysis.py:313-315`）：每次呼叫的 shape 變成週期性而非
固定（第 6 章）。模擬範圍 `T_max = max(4·hop, 2·⌈span⌉ + 2·hop, 64)` 向上取到 hop 的倍數
（`analysis.py:329-330`），steady-state 的大小就在那裡讀取。

### 1.7 注意事項：分數路徑上的界限是 superset

在整數 stride 的路徑上 `[j·S + a, j·S + b]` 就是精確的依賴集合（第 3 章）。穿過 transposed conv 或 upsample
後，區間算術保留 *實數* 端點，而真正的集合 — 依 `j mod s` 而定 — 可能嚴格更小。Repo 保證
`true ⊆ [⌈j·S + a⌉, ⌊j·S + b⌋]`（`tests/test_analysis.py:173-181`、README「Notes」）；精確的非區間集合在
roadmap 上。對 streaming 而言這無害：superset 只代表 buffer 永遠不會太小。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| `Fraction` 欄位 | `streamization/temporal.py:119-121`、`analysis.py:14` | `S, a, b` |
| `rate` | `streamization/temporal.py:135-137` | `1 / S` |
| convT 參數 | `streamization/temporal.py:39-40`、`registry.py:381-386` `_convt_spec` | `p`、`op`、`k_eff` |
| convT 長度規則 | `streamization/axis.py:216-217` | `(L − 1)·s − 2p + k_eff + op` |
| `tau, D, h` | `streamization/analysis.py:101-105` `_convt_consts` | |
| convT 的 `S, a, b` | `streamization/analysis.py:136-139` | |
| upsample 的 `S, a, b` | `streamization/analysis.py:140-143`、`registry.py:423-435` `_upsample_spec` | 整數 `f`、僅 nearest |
| crop 的 `S, a, b` | `streamization/analysis.py:144-149`、`registry.py:568-579`（`_getitem`） | `CROP_HEAD` / `CROP_TAIL` |
| RNN `a = −inf` | `streamization/analysis.py:150-151`、`temporal.py:11` `NEG_INF` | |
| min hop | `streamization/analysis.py:305-310` | 分子的 `lcm` |
| hop 警告 | `streamization/analysis.py:313-315` | 非倍數 → 週期性 shape |
| `T_max` | `streamization/analysis.py:329-330` | |
| 每次呼叫的幀數 | `streamization/analysis.py:342-343` | `hop / S` |
| convT 的 state | `streamization/analysis.py:223-239` | `tail`（tau）、`drop`（p）、`hold`（h） |
| 測試 | `tests/test_analysis.py:68-74`、`tests/test_upsample.py:24-28`、`tests/test_convtranspose.py:10-11` `GRID`、`:36-40` | |
| zoo | `model_zoo/upsample.py:20-27`（`convt_big_padding`、`convt_k_lt_s`）、`:62-64`、`:81-99` `unet_convt` | |

Distill 之外的規則，完整版：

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

三個常數與最小 hop：

```python
# streamization/analysis.py:101-105
def _convt_consts(spec: TemporalSpec) -> tuple:
    tau = max(spec.k_eff - spec.s, 0)
    D = spec.p + max(0, spec.s - spec.k_eff)
    h = max(0, D - tau - spec.op)
    return tau, D, h
```

```python
# streamization/analysis.py:305-315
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

convT 的 grid 測試用 hop `1, 2, 5, 23` 串流 PyTorch 接受的每一組 `(k, s, p, op, d)`：

```python
# tests/test_convtranspose.py:10-11
GRID = [(k, s, p, op, d) for k, s, p, op, d in itertools.product([1, 2, 3, 4, 5], [1, 2, 3], [0, 1, 3], [0, 1, 2], [1, 2])
        if op < s and op < d * (k - 1) + 1 or op == 0]
```

## 3. 手算範例

### 3.1 README 的鏈 `Conv1d(4, s2) → ConvTranspose1d(3, s3) → Conv1d(2, s2)`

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
input_1 pointwise - - -  -  1   1    0    0    1       0         4       4        0            0             -
_0      window    4 2 0  0  2   1/2  0    3    4       3         4       2        2            16            184
_1      convt     3 3 0  -  2/3 3/2  -4/3 3    5.33333 3         2       6        fixed        0             248
_2      window    2 2 0  0  4/3 3/4  -4/3 11/3 6       3.66667   6       3        1            8             208

min hop = 4 frames, hop = 4; S_out = 4/3; receptive field = 6 input frames; lookahead = 3.66667 input frames
keeping buffer = 24 bytes (steady), 32 bytes (max during warm-up)
working buffer = 248 bytes (peak at node 'add_2')
```

（`tests/test_analysis.py:68-74` 用測試的 `Seq` 包裝跑同一條鏈，node 名為 `x, body_0, body_1, body_2`；數字完全
相同）。手算：

* `_0 = Conv1d(k4, s2, p0)`：`S = 2`、`a = 0`、`b = 0 + (4 − 1 − 0)·1 = 3`。
* `_1 = ConvTranspose1d(k3, s3, p0)`：`S = 2/3`、`a = 0 + (0 − 3 + 1)/3 · 2 = −4/3`、`b = 3 + 0 = 3`；
  `rf = 3 + 4/3 + 1 = 16/3 = 5.333`。`tau = max(3 − 3, 0) = 0`、`D = 0`、`h = 0`：沒有尾巴，沒有丟棄或扣住
  — `state_frames = fixed` 但 0 bytes，就是空的 `tail` state。
* `_2 = Conv1d(k2, s2, p0)`：`S = 2/3 · 2 = 4/3`、`a = −4/3`、`b = 3 + (2 − 1)·(2/3) = 11/3`；`rf = 6`、
  `lookahead = 11/3 = 3.667`。

rate `1, 1/2, 3/2, 3/4`；`S` 的分子 `1, 2, 2, 4` → `min hop = 4`；每次呼叫 `4/1, 4/2, 4/(2/3), 4/(4/3)`
= `4, 2, 6, 3` 幀（`out/call` 欄；`tests/test_analysis.py:68-74`）。把 transposed conv 換成
`nn.Upsample(scale_factor=3)` 會得到同樣的 `S` 鏈與 `min_hop == 4`（`tests/test_upsample.py:24-28`）。

### 3.2 Grid 上的 convT 常數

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

第 2 列就是 `tests/test_convtranspose.py:36-40`（`tail 2, drop 3, hold 1`）：kernel 4、stride 2 與下一幀重疊
`tau = 2`；左側裁切移除 `D = 3` 幀；因為 `3 > tau + op = 2`，forward 呼叫必須扣住一幀（`h = 1`），讓右側裁切
能在結尾移除它。第 4 列（`k < s`，`model_zoo/upsample.py:26`）：沒有重疊，但每個輸入幀留下 1 幀空位，所以
`D = 1`、`h = 1`。

### 3.3 Superset 界限：autograd 下的 transposed conv 與 upsample

```python
import sys, math; sys.path.insert(0, "tests")
from test_analysis import empirical_dependencies, Seq
x = torch.randn(1, 2, 48)
mt = Seq(nn.Conv1d(2, 2, 4, stride=2, padding=1), nn.ConvTranspose1d(2, 2, 4, stride=2, padding=1)).eval()
o = streamize(mt, x).analysis.analysis.output_infos[0]; deps = empirical_dependencies(mt, x, 2, 2)
for j in (4, 5, 6, 7):
    print(f"j={j}: formula [{math.ceil(j*o.S + o.a)},{math.floor(j*o.S + o.b)}] autograd {sorted(deps[j])}")
```

```
j=4: formula [1,7] autograd [1, 2, 3, 4, 5, 6]
j=5: formula [2,8] autograd [3, 4, 5, 6, 7, 8]
j=6: formula [3,9] autograd [3, 4, 5, 6, 7, 8]
j=7: formula [4,10] autograd [5, 6, 7, 8, 9, 10]
```

這裡 `_0` 有 `S=2, a=−1, b=2`，transposed conv 把 `S` 帶回 1、`a=−3, b=3`：一個 7 幀的區間，但真正的集合依
`j mod 2` 在兩個 6 幀視窗之間交替 — 這是 overlap-add「哪些 tap 打到哪個輸入幀」的模式。Nearest upsampling
更極端：

```python
mu = Seq(nn.Conv1d(2, 2, 3, stride=3), nn.Upsample(scale_factor=3), nn.Conv1d(2, 2, 2)).eval()
o = streamize(mu, x).analysis.analysis.output_infos[0]; deps = empirical_dependencies(mu, x, 2, 2)
for j in (3, 4, 5, 6):
    print(f"j={j}: formula [{math.ceil(j*o.S + o.a)},{math.floor(j*o.S + o.b)}] autograd {sorted(deps[j])}")
```

```
j=3: formula [1,6] autograd [3, 4, 5]
j=4: formula [2,7] autograd [3, 4, 5]
j=5: formula [3,8] autograd [3, 4, 5, 6, 7, 8]
j=6: formula [4,9] autograd [6, 7, 8]
```

`Conv1d(k3, s3)` 讀互不重疊的 3 幀區塊；upsample 把每個區塊重複三次，最後的 `Conv1d(k2)` 只在每第三個輸出跨越
兩個區塊。區間 `[j − 2, j + 3]`（來自 `S = 1, a = −2, b = 3`）涵蓋所有情況；`tests/test_analysis.py:174` 只把
`conv_stack, asym_pad, crop, residual` 列為 tight — `convT`、`convT_big_pad`、`upsample`，還有 `dilated`
（有洞的 kernel），都是 superset。

### 3.4 Crop 與 RNN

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

單獨的 `Conv1d(k3, p2)` 是 causal 的：`b = 3 − 1 − 2 = 0`、`a = −2`。丟掉 2 個輸出幀（`[..., 2:]`）把視窗移到
`[0, 2]` — 一個 crop 憑空生出 2 幀的 lookahead；尾端 crop 不改變 `(S, a, b)`，但多一個 1 幀的 `hold`。
conv 之後接 RNN：

```
c        S=1 a=-1   b=1 rf=3.0 look=1.0
g        S=1 a=-inf b=1 rf=inf look=1.0
```

## 4. 練習

**E1.** 手算 `Conv1d(k4, s2, p1) → ConvTranspose1d(k4, s2, p1)` 的 `S, a, b`，並與 3.3 比對。`tau, D, h`
是多少？transposed conv 會得到哪些 state？

<details><summary>參考解答</summary>

Conv：`S=2, a=−1, b=2`。ConvT：`S = 2/2 = 1`、`a = −1 + (1 − 4 + 1)/2·2 = −3`、`b = 2 + (1/2)·2 = 3` — 吻合。
`tau = 4 − 2 = 2`、`D = 1 + 0 = 1`、`h = max(0, 1 − 2 − 0) = 0`：一個 2 幀的 `tail` 與一個 1 幀的 `drop`
計數器，沒有 `hold`（`analysis.py:232-239`）。
</details>

**E2.** 一個 U-Net：encoder `Conv1d(s2) → Conv1d(s2)`，接兩個 `ConvTranspose1d(s2)` decoder
（`model_zoo/upsample.py:81-99` `unet_convt`）。`S` 鏈是什麼？最小 hop 是多少？為什麼加上 skip connection 不會
改變它？

<details><summary>參考解答</summary>

`S = 1, 1, 2, 4, 2, 1, 1`（encoder 加倍兩次，decoder 減半兩次）；分子 `{1, 2, 4}` → `min_hop = 4`。
Skip connection 連接的 tensor 本來就有相同的 `S`（`e2` 與 `d3` 都是 `S=2`；`e1` 與 `d2` 都是 `S=1`）— 第 4 章
的 Eq.(11) — 所以不會出現新的分子；它們只會增加 `sync` delay line。
</details>

**E3.** 為什麼 `hop` 以 *網路輸入* 幀為單位，即使網路深處的 node 可能跑在 `S = 2/3`？3.1 裡 `_1` 的 `in/call`
顯示多少？怎麼算的？

<details><summary>參考解答</summary>

每個每次呼叫的數量都是相關 tensor 的 `hop / S`（`analysis.py:342-343`）：`_1` 的 `in/call` 是
`hop / S_input = 4 / 2 = 2` 幀，`out/call` 是 `4 / (2/3) = 6`。在輸入端量 hop 是唯一能讓這些數同時都是整數的
選擇 — 這正是 `min_hop` 的定義。
</details>

**E4.** 算 `Conv1d(s=3) → Upsample(f=2) → Conv1d(s=5)` 的 `min_hop`。再解釋為什麼 `min_hop` 永遠不會小於
graph 中最大的 *整數* `S`。

<details><summary>參考解答</summary>

`S = 1, 3, 3/2, 15/2`；分子 `1, 3, 3, 15` → `min_hop = 15`。整數 `S = n` 的分子就是 `n`，所以 `n | min_hop`；
特別是最深的純 stride node 迫使 `min_hop ≥ n`。分數 node 可能把 `lcm` 推得更高（這裡 `15/2` 貢獻 15），
但永遠不會降低它。
</details>

## 下一章

[第 6 章 — Exact FIFO 語意](ch06_exact_fifo_semantics_zh.md)：餵入 `T` 個輸入幀後一個 node 吐出了幾幀、為什麼
前幾次呼叫吐得較少、`flush()` 注入什麼，以及 steady-state 定理。
