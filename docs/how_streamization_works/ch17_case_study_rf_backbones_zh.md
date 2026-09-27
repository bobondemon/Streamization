# 第 17 章 — 案例：影像 backbone 對照 `google-research/receptive_field`

[← 回大綱](table_of_content_zh.md) · English: [ch17_case_study_rf_backbones.md](ch17_case_study_rf_backbones.md) · 下一章：[第 18 章 — 限制、roadmap 與擴充方式](ch18_limitations_roadmap_and_extending_zh.md)

## 目標

* 為第 3/10 章的 receptive-field 算術找一個 **外部參考**：`google-research/receptive_field`（同一篇 Distill 文章的官方實作）公布的表格。
* 對照兩套詞彙（receptive field / effective stride / effective padding ↔ `rf = b − a + 1` / `S` / `−a`）。
* 忠實重現兩種「SAME」padding 慣例 —— TF `padding='SAME'` 與 slim `conv2d_same` —— 並看到它們改變 effective padding 但不改變 receptive field。
* 把 `NCHW` 影像的 `H` 軸當「時間」，逐層手算 `alexnet_v2`。

先備知識：[第 3 章](ch03_receptive_field_single_path_zh.md)（Distill 式 1–10）、[第 10 章](ch10_analysis_rf_pass_zh.md)（`_pass_rf` 規則）、[第 14 章](ch14_runner_and_report_zh.md)（`Report` 的屬性與 `rows()`）、[第 15 章](ch15_model_zoo_and_tests_zh.md)（zoo 註冊）。

## 1. 觀念

### 1.1 為什麼影像 CNN 是串流 library 的有效測試

Receptive-field 算術不在乎那個軸代表什麼。kernel `(kH, kW)`、stride `(sH, sW)` 的 2-d conv 沿 `H` 看就是 `k = kH, s = sH` 的 window op —— 正是第 10 章 WINDOW 規則透過 `kernel_index`（第 9 章）處理的東西。參考表裡的 backbone 在 `H` 與 `W` 上對稱，所以只分析 `H` 軸（`NCHW` 的 `time_dim=2`）就得到公布的數字。而因為它們註冊在 zoo 裡，同一批模型也會被逐 row *串流*（`hops=[32, 64]`），這是對 builder 在深且有分支的 graph 上（ResNet-200 有 66 個 bottleneck）很強的端到端檢查。

### 1.2 詞彙對照

參考實作把輸出 `j` 描述成讀取輸入 `[j·S − padding, j·S − padding + rf − 1]`；本 repo 說的是 `[j·S + a, j·S + b]`。因此（README「Validation against google-research/receptive_field」、`rf_backbones.py:9-14`）：

| 參考實作 | streamization | `Report` 屬性 |
|---|---|---|
| receptive field | `rf = b − a + 1` | `Report.receptive_field` |
| effective stride | `S` | `Report.effective_stride` |
| effective padding | `−a` | `Report.effective_padding` |

且 `b = −padding + rf − 1`、`lookahead = b`（`test_receptive_field_reference.py:36-42`）。

### 1.3 兩種「SAME」慣例

兩種慣例都讓輸出長度為 `ceil(L / s)`，但 padding 的拆法不同，而*左側*那部分決定 `a`（第 3 章：`a' = a − pl·S`）：

* **TF `padding='SAME'`**（alexnet、vgg、mobilenet）：`pad_total = max(k − s, 0)`、`pad_left = pad_total // 2`。3×3 stride-2 的層 `pad_total = 1` → `(pad_left, pad_right) = (0, 1)`。
* **slim `resnet_utils.conv2d_same`**（resnet_v1）：`pad_total = k − 1`，*與 stride 無關*，`pad_beg = pad_total // 2`，然後做 VALID conv。同樣的 3×3 stride-2 層得到 `(1, 1)`；7×7 stride-2 的 stem 得到 `(3, 3)`。

Receptive field 只依賴 `k, s, d`（Distill 式 2），所以兩者 `rf` 相同；effective padding `−a = Σ pl·S` 不同。`slim.max_pool2d` 預設 `VALID` —— 完全不 padding。

### 1.4 移植必須做對的細節

slim graph 有三個細節會影響數字，也很容易弄錯：

1. `resnet_v1` 的 block stride 落在每個 block 的 **最後一個** unit（`block_stride if i == n − 1 else 1`）。
2. slim 的 `subsample()` 是 `max_pool2d([1, 1], stride)`：`k = 1` 帶 stride、無 padding 的視窗。用 strided slice `x[:, :, ::2]` 會被 registry 拒絕（第 18 章），而 `MaxPool2d(1, stride)` 本來就是同一個視窗（`rf_backbones.py:200-203`）。
3. Channel 寬度不影響 `rf / S / a`，所以每個模型都以 `1/WIDTH_DIV = 1/16` 的寬度建構（`_w`），讓 `test_model_zoo` 跑得快。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| 參考 + 詞彙 | `model_zoo/rf_backbones.py:1-32`（docstring） | 兩種 SAME 慣例在 `:19-28` |
| 公布的表格 | `model_zoo/rf_backbones.py:41-50` `RF_REFERENCE` | `(rf, effective stride, effective padding)` |
| 範例輸入 | `model_zoo/rf_backbones.py:54-63` `EXAMPLE_INPUT` | `W` 是總 stride 32 的倍數 |
| 寬度縮放 | `model_zoo/rf_backbones.py:65`、`:69-70` `WIDTH_DIV`、`_w` | `max(1, round(c·mult) // 16)` |
| TF SAME | `model_zoo/rf_backbones.py:73-76` `same_pad`、`:79-83` `_pad4`、`:86-102` `SameConv2d` | `total = max(k − s, 0)` |
| slim conv2d_same | `model_zoo/rf_backbones.py:105-121` `Conv2dSame` | `total = k − 1` |
| mobilenet block | `model_zoo/rf_backbones.py:158-184` `SeparableConv`、`mobilenet_v1` | depthwise 3×3 SAME + pointwise 1×1 |
| resnet bottleneck | `model_zoo/rf_backbones.py:191-208` `Bottleneck` | stride 在 `conv2`；shortcut 用 `MaxPool2d(1, stride)` |
| resnet 堆疊 | `model_zoo/rf_backbones.py:211-224` `resnet_v1`、`_RESNET_UNITS` | stride 在每個 block 最後一個 unit |
| 註冊 | `model_zoo/rf_backbones.py:266-274` `_register_all` | `time_dim=2`、`hops=[32, 64]`、tags `rf2d/conv/image` |
| 範例 | `examples/rf_backbones.py:44-68` | 逐一 streamize、比較、印 `resnet_v1_50` 的表 |
| 存檔報表 | `examples/output/rf_backbones/report.txt:11-22` | 8/8 表格 |
| 測試 | `tests/test_receptive_field_reference.py:29`、`:36`、`:45`、`:54` | 表格、偏移量、`Report` 屬性、autograd row |
| report 屬性 | `streamization/report.py:120-134` | `receptive_field`、`effective_stride`、`effective_padding` |

兩種慣例並排：

```python
# model_zoo/rf_backbones.py:73-76
def same_pad(k: int, s: int):
    """TF 'SAME' padding for an input length that is a multiple of the stride."""
    total = max(k - s, 0)
    return total // 2, total - total // 2
```

```python
# model_zoo/rf_backbones.py:105-113
class Conv2dSame(nn.Module):
    """slim `resnet_utils.conv2d_same`: pad_total = k - 1 (independent of the stride), then VALID."""

    def __init__(self, ci, co, k, stride=1, bn=True, relu=True):
        super().__init__()
        total = k - 1
        beg = total // 2
        self.pad = (beg, total - beg, beg, total - beg)
        self.conv = nn.Conv2d(ci, co, k, stride=stride, bias=not bn)
```

兩個 module 都明確呼叫 `F.pad` 再做 VALID conv，所以 trace 出來的 graph 裡每個 conv 前面都有一個 `pad` WINDOW node（`k = 1, s = 1, pl, pr`）—— 這就是 `resnet_v1_50` 的報表裡 `pad_i` 與 `_i_conv` 列交錯出現的原因。

Bottleneck 與 shortcut 的選擇：

```python
# model_zoo/rf_backbones.py:194-208
def __init__(self, ci, base, stride):
    super().__init__()
    depth = base * 4
    self.conv1 = SameConv2d(ci, base, 1, bn=True)
    self.conv2 = Conv2dSame(base, base, 3, stride=stride)
    self.conv3 = SameConv2d(base, depth, 1, bn=True, relu=False)
    if ci == depth:
        # slim's subsample() is max_pool2d([1, 1], stride); a strided slice would be rejected
        # by streamization and is anyway the same window (k=1, s=stride, no padding).
        self.shortcut = nn.MaxPool2d(1, stride=stride) if stride > 1 else nn.Identity()
    else:
        self.shortcut = SameConv2d(ci, depth, 1, stride=stride, bn=True, relu=False)

def forward(self, x):
    return F.relu(self.shortcut(x) + self.conv3(self.conv2(self.conv1(x))))
```

參考表與註冊：

```python
# model_zoo/rf_backbones.py:41-50
RF_REFERENCE = {
    "alexnet_v2": (195, 32, 64),
    "vgg_16": (212, 32, 90),
    "mobilenet_v1": (315, 32, 126),
    "mobilenet_v1_075": (315, 32, 126),
    "resnet_v1_50": (483, 32, 239),
    "resnet_v1_101": (1027, 32, 511),
    "resnet_v1_152": (1507, 32, 751),
    "resnet_v1_200": (1763, 32, 879),
}
```

```python
# model_zoo/rf_backbones.py:266-274
def _register_all():
    for name, build in BUILDERS.items():
        # min_hop is 32 for all of them (effective stride 32); pin the hops to keep the test cheap
        register(name, randn(*EXAMPLE_INPUT[name]), time_dim=TIME_DIM,
                 tags={"rf2d", "conv", "image"}, hops=[32, 64])(build)


_register_all()
```

四個測試中的第一、二個（`_analyze(name)` 在 `:22-25`，就是對 zoo 模型做 `classify` 加 `analyze`）：

```python
# tests/test_receptive_field_reference.py:28-42
@pytest.mark.parametrize("name,expected", sorted(RF_REFERENCE.items()))
def test_matches_google_receptive_field_table(name, expected):
    """(receptive field, effective stride, effective padding) must match the published table exactly."""
    out = _analyze(name).output_infos[0]
    assert (int(out.rf), out.S, -out.a) == expected


@pytest.mark.parametrize("name", sorted(RF_REFERENCE))
def test_offsets_are_consistent_with_the_table(name):
    """`a`/`b` are the interval the table describes: output j reads input [j*S - pad, ... + rf - 1]."""
    rf, stride, pad = RF_REFERENCE[name]
    out = _analyze(name).output_infos[0]
    assert out.a == -pad
    assert out.b == -pad + rf - 1
    assert out.lookahead == float(out.b)
```

第三個（`:45-51`）確認 `Report` 的三個屬性回報的也是這組數字；第四個是 `resnet_v1_50` 的 autograd 檢查，核心是：

```python
# tests/test_receptive_field_reference.py:60-69
S, a, b = int(out.S), int(out.a), int(out.b)

# long enough that some output row has its whole receptive field inside the input
H = 2 * (b - a + 1) + 4 * S
x = torch.randn(1, 3, H, 8, requires_grad=True)
y = model(x)
j = y.shape[TIME_DIM] // 2
y[:, :, j].abs().sum().backward()
rows = (x.grad.abs().sum(dim=(0, 1, 3)) > 0).nonzero().flatten().tolist()
assert (min(rows), max(rows)) == (j * S + a, j * S + b)
```

最後一個是整個套件裡最強的敘述：對 `resnet_v1_50`，autograd 找到的中間輸出 row 所依賴的輸入 row *恰好*是 `[j·S + a, j·S + b]` —— 不是 superset，因為所有路徑都是整數 stride。

## 3. 手算範例

### 3.1 8/8 表格

`examples/output/rf_backbones/report.txt`（第 11-22 行）：

```
model             input             ours (rf/stride/pad)    reference               stream err
------------------------------------------------------------------------------------------------
alexnet_v2        (1, 3, 224, 96)   195 / 32 / 64           195 / 32 / 64           6.7e-08     OK
vgg_16            (1, 3, 128, 32)   212 / 32 / 90           212 / 32 / 90           2.2e-08     OK
mobilenet_v1      (1, 3, 128, 32)   315 / 32 / 126          315 / 32 / 126          7.6e-19     OK
mobilenet_v1_075  (1, 3, 128, 32)   315 / 32 / 126          315 / 32 / 126          2.2e-19     OK
resnet_v1_50      (1, 3, 128, 8)    483 / 32 / 239          483 / 32 / 239          1.7e-08     OK
resnet_v1_101     (1, 3, 128, 8)    1027 / 32 / 511         1027 / 32 / 511         3e-08       OK
resnet_v1_152     (1, 3, 128, 8)    1507 / 32 / 751         1507 / 32 / 751         1.7e-08     OK
resnet_v1_200     (1, 3, 128, 8)    1763 / 32 / 879         1763 / 32 / 879         2.2e-08     OK

8/8 models match the reference table; worst streaming error vs the offline model: 6.7e-08
```

"stream err" 是沿 `H` 以 hop `[32, 64]` 跑 `verify_equivalence` —— 影像一次餵 32 個 row，串流出的 feature map 與 offline 相等。（mobilenet 的誤差只有 `1e-19`，是因為這個 1/16 寬度、隨機初始權重的模型輸出本身就只有 `1e-12` 左右（`mobilenet_v1` 的 `y.abs().max()` 約 `1.8e-12`）；換算成相對誤差約 `4e-7`，和其他模型同一量級。比較用的仍是 `allclose`。）

### 3.2 手算 `alexnet_v2`

移植的定義（`rf_backbones.py:128-140`）：`Conv2d(k=11, s=4)` VALID → `MaxPool(k=3, s=2)` → `SameConv2d(5)` → `MaxPool(k=3, s=2)` → 三個 `SameConv2d(3)` → `MaxPool(k=3, s=2)`。每個 `SameConv2d` trace 成一個 `pad` node 加一個 VALID conv。從 placeholder `(S, a, b) = (1, 0, 0)` 起套第 10 章的 WINDOW 規則 `S' = S·s, a' = a − pl·S, b' = b + (k − 1 − pl)·S`：

| node | op | `S` | `a` | `b` | `rf` |
|---|---|---|---|---|---|
| `_0` | conv k=11, s=4, pl=0 | 4 | 0 | 0 + 10·1 = 10 | 11 |
| `_2` | pool k=3, s=2 | 8 | 0 | 10 + 2·4 = 18 | 19 |
| `pad` | `same_pad(5, 1) = (2, 2)` | 8 | 0 − 2·8 = −16 | 18 + (0 − 2)·8 = 2 | 19 |
| `_3_conv` | conv k=5, s=1 | 8 | −16 | 2 + 4·8 = 34 | 51 |
| `_4` | pool k=3, s=2 | 16 | −16 | 34 + 2·8 = 50 | 67 |
| `pad_1` | (1, 1) | 16 | −32 | 50 − 16 = 34 | 67 |
| `_5_conv` | conv k=3 | 16 | −32 | 34 + 2·16 = 66 | 99 |
| `pad_2` / `_6_conv` | (1, 1) / conv k=3 | 16 | −48 | 50 / 82 | 99 / 131 |
| `pad_3` / `_7_conv` | (1, 1) / conv k=3 | 16 | −64 | 66 / 98 | 131 / 163 |
| `_8` | pool k=3, s=2 | 32 | −64 | 98 + 2·16 = 130 | 195 |

`rf = 130 − (−64) + 1 = 195`、`S = 32`、`−a = 64` —— 正是參考表那一列。用 `streamize` 驗證：印出報表 `rows()`（第 14 章 §1.4）中和本章有關的欄位，數字用報表的 `_fmt`（`report.py:78-89`）轉成字串（以下程式碼依序在同一個 Python session 裡執行，從 repo 根目錄）：

```python
import torch, torch.nn as nn, torch.fx as fx
from streamization import streamize
from streamization.report import _fmt
from model_zoo import by_name
e = by_name("alexnet_v2")
r = streamize(fx.symbolic_trace(e.build()), e.example_input(), time_dim=e.time_dim)
cols = ["node", "kind", "k", "s", "pl", "pr", "S", "a", "b", "rf"]
table = [[_fmt(row[c]) for c in cols] for row in r.analysis.rows()]
w = [max(len(c), *(len(row[i]) for row in table)) for i, c in enumerate(cols)]
print(" ".join(c.ljust(n) for c, n in zip(cols, w)).rstrip())
for row in table:
    print(" ".join(v.ljust(n) for v, n in zip(row, w)).rstrip())
print("summary:", r.analysis.receptive_field, r.analysis.effective_stride, r.analysis.effective_padding)
```

```
node    kind      k  s pl pr S  a   b   rf
input_1 pointwise -  - -  -  1  0   0   1
_0      window    11 4 0  0  4  0   10  11
_1      pointwise -  - -  -  4  0   10  11
_2      window    3  2 0  0  8  0   18  19
pad     window    1  1 2  2  8  -16 2   19
_3_conv window    5  1 0  0  8  -16 34  51
relu    pointwise -  - -  -  8  -16 34  51
_4      window    3  2 0  0  16 -16 50  67
pad_1   window    1  1 1  1  16 -32 34  67
_5_conv window    3  1 0  0  16 -32 66  99
relu_1  pointwise -  - -  -  16 -32 66  99
pad_2   window    1  1 1  1  16 -48 50  99
_6_conv window    3  1 0  0  16 -48 82  131
relu_2  pointwise -  - -  -  16 -48 82  131
pad_3   window    1  1 1  1  16 -64 66  131
_7_conv window    3  1 0  0  16 -64 98  163
relu_3  pointwise -  - -  -  16 -64 98  163
_8      window    3  2 0  0  32 -64 130 195
summary: 195.0 32 64
```

`pad` 列是 `k = 1` 的視窗（`F.pad` 在 registry 裡就是這樣分類的，第 9 章 §2.5）。`k` 欄是 `k_eff`；這些層沒有 dilation，所以就是 kernel 大小。

注意 `pad` node 會*降低* `b`（它把錨點往後移 `pl` 幀但不加寬視窗），接下來的 VALID conv 再把它抬高 `(k − 1)·S`；兩者合起來就是第 3 章的「帶 padding 的 conv」。

### 3.3 兩層小模型上的 TF SAME 與 `conv2d_same`

接著在同一個 session 裡比較兩個兩層的小模型，`time_dim=2`，輸入 `(1, 1, 32, 8)`：

```python
from model_zoo.rf_backbones import SameConv2d, Conv2dSame, same_pad
x = torch.randn(1, 1, 32, 8)
print("same_pad(3, 2) =", same_pad(3, 2), "  same_pad(5, 1) =", same_pad(5, 1), "  same_pad(11, 4) =", same_pad(11, 4))
for name, m in [("TF SAME", nn.Sequential(SameConv2d(1, 2, 3, stride=2, bn=True), SameConv2d(2, 1, 3, bn=True))),
                ("conv2d_same", nn.Sequential(Conv2dSame(1, 2, 3, stride=2), Conv2dSame(2, 1, 3)))]:
    r = streamize(fx.symbolic_trace(m.eval()), x, time_dim=2).analysis
    print(f"{name:12s} first layer pad (l,r,t,b) = {m[0].pad}  ->  rf={int(r.receptive_field)}  S={r.effective_stride}"
          f"  eff.padding(-a)={r.effective_padding}  b={r.analysis.output_infos[0].b}")
```

```
same_pad(3, 2) = (0, 1)   same_pad(5, 1) = (2, 2)   same_pad(11, 4) = (3, 4)
TF SAME      first layer pad (l,r,t,b) = (0, 1, 0, 1)  ->  rf=7  S=2  eff.padding(-a)=2  b=4
conv2d_same  first layer pad (l,r,t,b) = (1, 1, 1, 1)  ->  rf=7  S=2  eff.padding(-a)=3  b=3
```

手算 —— TF SAME：第 1 層 `pl = 0`：`a = 0, b = 2, S = 2`；第 2 層 `pl = 1`：`a = −2, b = 2 + 1·2 = 4`。`conv2d_same`：第 1 層 `pl = 1`：`a = −1, b = 1`；第 2 層：`a = −3, b = 3`。同樣 `rf = 7`、`S = 2`，effective padding 2 對 3，而 —— 串流上的後果 —— lookahead 4 對 3：TF 慣例把視窗往未來推了一個 row。這就是 `alexnet_v2` 的 64 與 `k − 1` 慣例會給出的數字之間的全部差別。

### 3.4 讀 `resnet_v1_50` 的列

範例印出 `resnet_v1_50` 完整的逐 node 表（報表第 25-264 行）。幾列展示 §1.4 的兩個特例：

```
_0_conv           window    7 2 0  0  2  1/2  -3   3   7   3   ...      # 7x7 s=2 stem after pad (3, 3)
_1                window    3 2 0  0  4  1/4  -3   7   11  7   ...      # slim max_pool2d VALID
_4_shortcut       window    1 2 0  0  8  1/8  -11  15  27  15  ...      # MaxPool2d(1, stride=2) = subsample()
_4_conv2_conv     window    3 2 0  0  8  1/8  -15  19  35  19  ...      # the block stride, on the last unit
add_2             sync      - - -  -  8  1/8  -15  19  35  19  ...      # residual merge: a = min, b = max
```

以及摘要 `min hop = 32 frames ... receptive field = 483 input frames; lookahead = 243`（第 266 行）—— `243 = −239 + 483 − 1`，即第二個測試 assert 的 `b = −pad + rf − 1`。

## 4. 練習

**E1.** `vgg_16` 是五個 stage 的 `SameConv2d(3)`（各 2、2、3、3、3 個），每個 stage 後接 `MaxPool2d(2, 2)`。用閉式解算它的 `rf`、`S` 與 effective padding，對照 `(212, 32, 90)`。

<details><summary>參考解答</summary>

每個 3×3 stride-1 SAME conv 有 `pl = 1`；每個 pool 是 `k = s = 2, pl = 0`。`S` 在每個 pool 後加倍（五個 stage 期間為 1、2、4、8、16）：`rf − 1 = Σ (k − 1)·S = 2·(2·1 + 2·2 + 3·4 + 3·8 + 3·16) + 1·(1 + 2 + 4 + 8 + 16) = 2·90 + 31 = 211` → `rf = 212`；`S = 32`；`−a = Σ pl·S = 2·1 + 2·2 + 3·4 + 3·8 + 3·16 = 90`。
</details>

**E2.** 為什麼 `EXAMPLE_INPUT` 裡 `W` 選成 32 的倍數，而 `H`（「時間」軸）只需要夠大？

<details><summary>參考解答</summary>

`same_pad` 推導的是「長度為 stride 倍數」時的 TF SAME padding（`rf_backbones.py:52-53`）；沿 `W` 移植版套用的是這個固定 padding，所以 `W` 在每個 stage 都必須滿足假設（總 stride 32 對應 `96 = 3·32`、`32`、`8`）。沿 `H` 的 padding 也是固定的，但分析只需要模型能在 `H` 與 `2H` 跑（第 8 章）—— 任何大約 `H ≥ rf` 的值都行，而串流測試一次餵 32 個 row。
</details>

**E3.** 在 `Bottleneck` 的暫存副本裡把 shortcut `nn.MaxPool2d(1, stride=stride)` 換成 `x[:, :, ::stride, ::stride]`。`streamize` 會說什麼？參考數字會變嗎？

<details><summary>參考解答</summary>

`UnsupportedOpError("getitem", "strided slicing on the time axis is not supported")`（`registry/handlers/shape.py:86-87`，第 18 章）。數字不會變：strided slice 就是同一個視窗（`k = 1`、stride `s`、無 padding），這正是移植版改用等價的 `MaxPool2d(1, stride)` 的原因。不必改 `Bottleneck`，單獨一個 strided slice 就能看到這個錯誤：

```python
from streamization.errors import UnsupportedOpError
class Sub(nn.Module):
    def forward(self, x):
        return x[:, :, ::2, ::2]

try:
    streamize(Sub(), torch.randn(1, 4, 32, 8), time_dim=2)
except UnsupportedOpError as err:
    print("UnsupportedOpError:", err)
```

```
UnsupportedOpError: node 'getitem': strided slicing on the time axis is not supported
```
</details>

## 下一章

[第 18 章 — 限制、roadmap 與擴充方式](ch18_limitations_roadmap_and_extending_zh.md)：為什麼每個被拒絕的 op 會破壞串流、roadmap 各項需要什麼，以及如何新增 handler 或 `Kind`。
