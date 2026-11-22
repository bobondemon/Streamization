# Chapter 17 — Case study: image backbones vs `google-research/receptive_field`

[← Table of contents](table_of_content.md) · 中文版：[ch17_case_study_rf_backbones_zh.md](ch17_case_study_rf_backbones_zh.md) · Next: [Chapter 18 — Limitations, roadmap, and extending the library](ch18_limitations_roadmap_and_extending.md)

## Goal

* Use an **external reference** for the receptive-field arithmetic of ch03/ch10: the table published by `google-research/receptive_field`, the official implementation of the same Distill article.
* Map the two vocabularies (receptive field / effective stride / effective padding ↔ `rf = b − a + 1` / `S` / `−a`).
* Reproduce two "SAME" padding conventions faithfully — TF `padding='SAME'` vs slim `conv2d_same` — and see that they change the effective padding but not the receptive field.
* Treat the `H` axis of an `NCHW` image as "time" and hand-compute `alexnet_v2` layer by layer.

Prerequisites: [ch03](ch03_receptive_field_single_path.md) (Distill Eqs. 1–10), [ch10](ch10_analysis_rf_pass.md) (`_pass_rf` rules), [ch14](ch14_runner_and_report.md) (the `Report` properties and `rows()`), [ch15](ch15_model_zoo_and_tests.md) (zoo registration).

## 1. Concept

### 1.1 Why an image CNN is a valid test of a streaming library

The receptive-field arithmetic does not care what the axis means. A 2-d conv with kernel `(kH, kW)` and stride `(sH, sW)` is, along `H`, a window op with `k = kH, s = sH` — exactly what ch10's WINDOW rule handles via `kernel_index` (ch09). The backbones of the reference table are symmetric in `H` and `W`, so analysing the single `H` axis (`time_dim=2` of `NCHW`) yields the published number. And because they are registered in the zoo, the same models are also *streamed* row by row (`hops=[32, 64]`), which is a strong end-to-end check of the builder on deep, branching graphs (ResNet-200 has 66 bottlenecks).

### 1.2 Vocabulary mapping

The reference describes output `j` as reading input `[j·S − padding, j·S − padding + rf − 1]`; this repo says `[j·S + a, j·S + b]`. Hence (README "Validation against google-research/receptive_field", `rf_backbones.py:9-14`):

| reference | streamization | `Report` property |
|---|---|---|
| receptive field | `rf = b − a + 1` | `Report.receptive_field` |
| effective stride | `S` | `Report.effective_stride` |
| effective padding | `−a` | `Report.effective_padding` |

and `b = −padding + rf − 1`, `lookahead = b` (`test_receptive_field_reference.py:36-42`).

### 1.3 Two "SAME" conventions

Both conventions pad so that the output length is `ceil(L / s)`, but they split the padding differently, and the *left* part is what sets `a` (ch03: `a' = a − pl·S`):

* **TF `padding='SAME'`** (alexnet, vgg, mobilenet): `pad_total = max(k − s, 0)`, `pad_left = pad_total // 2`. A 3×3 stride-2 layer has `pad_total = 1` → `(pad_left, pad_right) = (0, 1)`.
* **slim `resnet_utils.conv2d_same`** (resnet_v1): `pad_total = k − 1` *regardless of the stride*, `pad_beg = pad_total // 2`, then a VALID conv. The same 3×3 stride-2 layer gets `(1, 1)`; the 7×7 stride-2 stem gets `(3, 3)`.

The receptive field only depends on `k, s, d` (Distill Eq. 2), so both give the same `rf`; the effective padding `−a = Σ pl·S` differs. `slim.max_pool2d` defaults to `VALID` — no padding at all.

### 1.4 What the port must get right

Three details of the slim graphs matter for the numbers and are easy to get wrong:

1. In `resnet_v1` the block stride sits on the **last** unit of each block (`block_stride if i == n − 1 else 1`).
2. slim's `subsample()` is `max_pool2d([1, 1], stride)`: a `k = 1` window with stride, no padding. A strided slice `x[:, :, ::2]` would be rejected by the registry (ch18), and `MaxPool2d(1, stride)` is the same window anyway (`rf_backbones.py:200-203`).
3. Channel widths do not affect `rf / S / a`, so every model is built at `1/WIDTH_DIV = 1/16` of its width (`_w`), which keeps `test_model_zoo` cheap.

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| reference + vocabulary | `model_zoo/rf_backbones.py:1-32` (docstring) | the two SAME conventions at `:19-28` |
| the published table | `model_zoo/rf_backbones.py:41-50` `RF_REFERENCE` | `(rf, effective stride, effective padding)` |
| example inputs | `model_zoo/rf_backbones.py:54-63` `EXAMPLE_INPUT` | `W` a multiple of the total stride 32 |
| width scaling | `model_zoo/rf_backbones.py:65`, `:69-70` `WIDTH_DIV`, `_w` | `max(1, round(c·mult) // 16)` |
| TF SAME | `model_zoo/rf_backbones.py:73-76` `same_pad`, `:79-83` `_pad4`, `:86-102` `SameConv2d` | `total = max(k − s, 0)` |
| slim conv2d_same | `model_zoo/rf_backbones.py:105-121` `Conv2dSame` | `total = k − 1` |
| mobilenet blocks | `model_zoo/rf_backbones.py:158-184` `SeparableConv`, `mobilenet_v1` | depthwise 3×3 SAME + pointwise 1×1 |
| resnet bottleneck | `model_zoo/rf_backbones.py:191-208` `Bottleneck` | stride on `conv2`; shortcut `MaxPool2d(1, stride)` |
| resnet stack | `model_zoo/rf_backbones.py:211-224` `resnet_v1`, `_RESNET_UNITS` | stride on the last unit of each block |
| registration | `model_zoo/rf_backbones.py:266-274` `_register_all` | `time_dim=2`, `hops=[32, 64]`, tags `rf2d/conv/image` |
| the example | `examples/rf_backbones.py:44-68` | streamize each, compare, print `resnet_v1_50`'s table |
| saved report | `examples/output/rf_backbones/report.txt:11-22` | the 8/8 table |
| tests | `tests/test_receptive_field_reference.py:29`, `:36`, `:45`, `:54` | table, offsets, `Report` properties, autograd rows |
| report properties | `streamization/report.py:122-136` | `receptive_field`, `effective_stride`, `effective_padding` |

The two conventions side by side:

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

Both modules apply `F.pad` explicitly and then a VALID conv, so in the traced graph every conv is preceded by a `pad` WINDOW node (`k = 1, s = 1, pl, pr`) — that is why the report of `resnet_v1_50` alternates `pad_i` and `_i_conv` rows.

The bottleneck with the shortcut choice:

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

The reference table and the registration:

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

The first two of the four tests (`_analyze(name)` at `:22-25` is `classify` plus `analyze` on the zoo model):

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

The third (`:45-51`) checks that the three `Report` properties report the same numbers; the fourth is the autograd check on `resnet_v1_50`, whose core is:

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

The last one is the strongest statement in the suite: for `resnet_v1_50` the input rows that autograd finds for a middle output row are *exactly* `[j·S + a, j·S + b]` — not a superset, because all paths have integer stride.

## 3. Worked example

### 3.1 The 8/8 table

`examples/output/rf_backbones/report.txt` (lines 11-22):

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

"stream err" is `verify_equivalence` at hops `[32, 64]` along `H` — the image is fed 32 rows at a time and the streamed feature map equals the offline one. (The mobilenet errors are only `1e-19` because this 1/16-width, randomly initialised model outputs values of only about `1e-12` itself (`y.abs().max()` of `mobilenet_v1` is about `1.8e-12`); as a relative error that is about `4e-7`, the same order as the other models. The comparison is still `allclose`.)

### 3.2 `alexnet_v2` by hand

The ported definition (`rf_backbones.py:128-140`): `Conv2d(k=11, s=4)` VALID → `MaxPool(k=3, s=2)` → `SameConv2d(5)` → `MaxPool(k=3, s=2)` → three `SameConv2d(3)` → `MaxPool(k=3, s=2)`. Each `SameConv2d` traces as a `pad` node plus a VALID conv. Apply ch10's WINDOW rule `S' = S·s, a' = a − pl·S, b' = b + (k − 1 − pl)·S` from the placeholder `(S, a, b) = (1, 0, 0)`:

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

`rf = 130 − (−64) + 1 = 195`, `S = 32`, `−a = 64` — the reference row. Verify it with `streamize`: print the columns of the report's `rows()` (ch14 §1.4) that matter here, with the numbers formatted by the report's `_fmt` (`report.py:80-91`) (the snippets below run in order in one Python session, from the repo root):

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

The `pad` rows are `k = 1` windows (that is how the registry classifies `F.pad`, ch09 §2.5). The `k` column is `k_eff`; these layers have no dilation, so it is just the kernel size.

Notice how a `pad` node *lowers* `b` (it shifts the anchor by `pl` frames without widening the window) and the following VALID conv raises it again by `(k − 1)·S`; together they are the padded conv of ch03.

### 3.3 TF SAME vs `conv2d_same` on a two-layer model

Next, in the same session, compare two small two-layer models with `time_dim=2` and input `(1, 1, 32, 8)`:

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

By hand — TF SAME: layer 1 `pl = 0`: `a = 0, b = 2, S = 2`; layer 2 `pl = 1`: `a = −2, b = 2 + 1·2 = 4`. `conv2d_same`: layer 1 `pl = 1`: `a = −1, b = 1`; layer 2: `a = −3, b = 3`. Same `rf = 7` and `S = 2`, effective padding 2 vs 3, and — the streaming consequence — lookahead 4 vs 3: the TF convention pushes the window one row into the future. That is the whole difference between `alexnet_v2`'s 64 and what a `k − 1` convention would give.

### 3.4 Reading the `resnet_v1_50` rows

The example prints the full per-node table of `resnet_v1_50` (report lines 25-264). A few rows show the two special cases of §1.4:

```
_0_conv           window    7 2 0  0  2  1/2  -3   3   7   3   ...      # 7x7 s=2 stem after pad (3, 3)
_1                window    3 2 0  0  4  1/4  -3   7   11  7   ...      # slim max_pool2d VALID
_4_shortcut       window    1 2 0  0  8  1/8  -11  15  27  15  ...      # MaxPool2d(1, stride=2) = subsample()
_4_conv2_conv     window    3 2 0  0  8  1/8  -15  19  35  19  ...      # the block stride, on the last unit
add_2             sync      - - -  -  8  1/8  -15  19  35  19  ...      # residual merge: a = min, b = max
```

and the summary `min hop = 32 frames ... receptive field = 483 input frames; lookahead = 243` (line 266) — `243 = −239 + 483 − 1`, i.e. `b = −pad + rf − 1` as the second test asserts.

## 4. Exercises

**E1.** `vgg_16` is five stages of `SameConv2d(3)` (2, 2, 3, 3, 3 of them) each followed by `MaxPool2d(2, 2)`. Compute its `rf`, `S` and effective padding with the closed forms and check against `(212, 32, 90)`.

<details><summary>Answer</summary>

Every 3×3 stride-1 SAME conv has `pl = 1`; every pool has `k = s = 2, pl = 0`. With `S` doubling after each pool (1, 2, 4, 8, 16 during the five stages): `rf − 1 = Σ (k − 1)·S = 2·(2·1 + 2·2 + 3·4 + 3·8 + 3·16) + 1·(1 + 2 + 4 + 8 + 16) = 2·90 + 31 = 211` → `rf = 212`; `S = 32`; `−a = Σ pl·S = 2·1 + 2·2 + 3·4 + 3·8 + 3·16 = 90`.
</details>

**E2.** Why is `W` chosen as a multiple of 32 in `EXAMPLE_INPUT`, while `H` (the "time" axis) only needs to be large enough?

<details><summary>Answer</summary>

`same_pad` derives TF SAME padding for lengths that are multiples of the stride (`rf_backbones.py:52-53`); along `W` the port applies that fixed padding, so `W` must satisfy the assumption at every stage (`96 = 3·32`, `32`, `8` for the total stride 32). Along `H` the padding is fixed too, but the analysis only needs the model to run at `H` and at `2H` (ch08) — any `H ≥ rf`-ish works, and the stream test feeds 32 rows at a time.
</details>

**E3.** Replace the shortcut `nn.MaxPool2d(1, stride=stride)` by `x[:, :, ::stride, ::stride]` in a scratch copy of `Bottleneck`. What does `streamize` say, and would the reference numbers change?

<details><summary>Answer</summary>

`UnsupportedOpError("getitem", "strided slicing on the time axis is not supported")` (`registry/handlers/shape.py:86-87`, ch18). The numbers would not change: a strided slice is the same window (`k = 1`, stride `s`, no padding), which is why the port uses the equivalent `MaxPool2d(1, stride)`. You do not need to edit `Bottleneck` to see the error; a single strided slice is enough:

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

## Next

[Chapter 18 — Limitations, roadmap, and extending the library](ch18_limitations_roadmap_and_extending.md): why each rejected op breaks streaming, what the roadmap items would take, and how to add a handler or a `Kind`.
