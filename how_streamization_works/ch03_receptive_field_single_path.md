# Chapter 3 — Receptive field of a single-path network

[← Table of contents](table_of_content.md) · 中文版：[ch03_receptive_field_single_path_zh.md](ch03_receptive_field_single_path_zh.md) · Next: [Chapter 4 — Multi-path networks and branch alignment](ch04_multipath_alignment.md)

## Goal

* Know the receptive-field arithmetic of the Distill article (Araujo et al. 2019) for a chain of layers:
  the recurrence and closed form for the size, the region `[u0, v0]`, effective stride / padding, the centre,
  and dilation.
* Map it onto this repo's vocabulary: cumulative stride `S`, offsets `a, b`, `rf = b − a + 1`,
  `lookahead = max(b, 0)`, and see that the repo's *forward* rule is the article's *backward* recurrence
  applied in the other direction.
* Re-derive the `S, a, b` columns of the CRNN report by hand and confirm them with autograd.

Prerequisites: [Chapter 1](ch01_overview.md) (the CRNN report). Chapter 2 is not needed here.

## 1. Concept

### 1.1 Setting and notation (Distill)

A single-path network is a chain of `L` layers. Layer `l` has kernel size `k_l`, stride `s_l`, left padding
`p_l` and right padding `q_l`; its input feature map is `f_{l−1}` and its output `f_l` (`f_0` = the network
input, `f_L` = the output). The **receptive field** of one output element is the set of input elements that can
influence it; for a chain it is always a contiguous interval, so two numbers describe it: its size `r_0` and its
position.

### 1.2 Size: recurrence and closed form

Look at one output element of layer `l` and ask how many elements of `f_{l−1}` it needs: a window of `k_l`.
If instead `r_l` consecutive elements of `f_l` are needed, they span `s_l·(r_l − 1) + k_l` elements of
`f_{l−1}`. Starting from `r_L = 1` and walking **backward** to the input:

```
Eq.(1)   r_{l-1} = s_l · r_l + (k_l − s_l)
```

Unrolling the recurrence gives the closed form

```
Eq.(2)   r_0 = Σ_{l=1..L} (k_l − 1) · Π_{i=1..l-1} s_i  + 1
```

Padding does **not** appear: it changes *which* input elements are read, not how many. Dilation does: a
dilated kernel behaves like a kernel of size `α·(k − 1) + 1`, so replace `k_l` by that everywhere.

### 1.3 Position: the region `[u, v]`

Let output element index `u_L .. v_L` (zero-based) of layer `L` be the elements of interest (a single element
means `u_L = v_L`). Walking backward, the left end of the window that element `u_l` of layer `l` reads in
`f_{l−1}` starts at `−p_l + u_l·s_l`, and the right end of `v_l`'s window is `k_l − 1` further:

```
Eq.(3)   u_{l-1} = −p_l + u_l · s_l
Eq.(4)   v_{l-1} = −p_l + v_l · s_l + k_l − 1
```

with closed forms

```
Eq.(5)   u_0 = u_L · Π_{i=1..L} s_i − Σ_{l=1..L} p_l · Π_{i=1..l-1} s_i
Eq.(6)   v_0 = v_L · Π_{i=1..L} s_i − Σ_{l=1..L} (1 + p_l − k_l) · Π_{i=1..l-1} s_i
```

and `r_0 = v_0 − u_0 + 1` recovers Eq.(2). Negative indices mean "in the padding".

### 1.4 Effective stride, effective padding, centre

Define the **effective stride** `S_l = Π_{i=l+1..L} s_i` (how many elements of `f_l` one step of the output
corresponds to) and the **effective padding** `P_l = Σ_{m=l+1..L} p_m · Π_{i=l+1..m-1} s_i`. Then Eq.(5) for a
single output element reads

```
Eq.(7)   u_0 = −P_0 + u_L · S_0
```

Both satisfy a backward recurrence (start `S_L = 1`, `P_L = 0`):

```
Eq.(8)   S_{l-1} = s_l · S_l
Eq.(9)   P_{l-1} = s_l · P_l + p_l
```

The centre of the receptive field of output element `u_L` is

```
Eq.(10)  c_0 = u_L · S_0 − P_0 + (r_0 − 1) / 2
```

so consecutive output elements have receptive-field centres `S_0` apart, and with the usual
`p_l = (k_l − 1) / 2` (`"same"` padding) the centres sit at `0, S_0, 2·S_0, ...`.

### 1.5 The article's table, and what the numbers do not say

Applying this to standard backbones the article tabulates (rf / effective stride / effective padding):
AlexNet-v2 195 / 32 / 64, VGG-16 212 / 32 / 90, ResNet-50 483 / 32 / 239, Inception-v3 1311 / 32 / 618 (and
more; all with `S = 32`). Two remarks: extensions handle **upsampling** (treat it as a kernel spanning the number
of inputs involved), **separable convolutions** (use the equivalent full kernel) and **batch-norm at inference**
(pointwise, does nothing); and the *theoretical* receptive field over-states the *effective* one (Luo et al.):
the influence of input pixels decays, roughly Gaussian-like, towards the border of the window. This repo needs
the theoretical one — a streaming buffer must hold every frame that *can* matter.

### 1.6 This repo's vocabulary: `S, a, b`

The repo assigns every node a cumulative stride `S` and two offsets `a ≤ b` such that

```
output frame j of the node reads net-input frames  [ j·S + a ,  j·S + b ]
```

(`report.py:123-134`). The translation to Distill is exact:

| repo | Distill |
|---|---|
| `S` | effective stride `S_0` (Eq. 7-8) |
| `−a` | effective padding `P_0` (Eq. 7, 9) |
| `rf = b − a + 1` | `r_0` (Eq. 2) |
| `j·S + a`, `j·S + b` | `u_0`, `v_0` for `u_L = v_L = j` (Eq. 5-6) |
| `(a + b) / 2` | centre `c_0` for `j = 0` (Eq. 10) |
| `lookahead = max(b, 0)` | how far *after* the anchor `j·S` the window ends — not in the article |

Distill walks from the output **backward** to the input (Eqs. 1, 3-4, 8-9 all go `l → l−1`). The repo walks
**forward** in topological order, carrying `(S, a, b)` from the input (`S=1, a=b=0`) outward, because a DAG has
many outputs but one time-bearing input. The two are the same computation: if the input already reads
`[j·S + a, j·S + b]` and we append a window layer `(k, s, pl)`, its output frame `j` reads input frames
`[j·s − pl, j·s − pl + k − 1]`, i.e. net-input frames from `(j·s − pl)·S + a` to `(j·s − pl + k − 1)·S + b`:

```
S' = S·s          a' = a − pl·S          b' = b + (k − 1 − pl)·S
```

Compare with Eqs. (8)-(9): `S' = S·s` is Eq.(8) read forward, and `−a' = −a + pl·S` is `P' = P + pl·S`, the
forward form of Eq.(9) (`P_{l−1} = s_l·P_l + p_l` accumulates the same products in the other order). The size
`rf' = b' − a' + 1 = rf + (k − 1)·S` is Eq.(2)'s sum, one term per layer.

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| `S, a, b` fields | `streamization/temporal.py:119-121` `NodeInfo.S/a/b` | `Fraction`; `a = −inf` for RNN |
| `rf`, `lookahead` | `streamization/temporal.py:139-149` | `b − a + 1`; `max(b, 0)` |
| `k_eff` (dilation) | `streamization/temporal.py:33`, `registry.py:214-219` `_window_spec` | `k_eff = d·(k − 1) + 1` |
| conv parameters | `streamization/registry.py:222-250` `_conv_module` | `k, s, d, pl, pr` along the time axis; `"same"` split |
| input node | `streamization/analysis.py:113-115` | `S = 1, a = b = 0` |
| pointwise / layout | `streamization/analysis.py:130-131` | copies `(S, a, b)` |
| **window rule** | `streamization/analysis.py:132-135` | the forward form of Eqs. 8-9 |
| output summary | `streamization/analysis.py:43-53` | `S_out`, `receptive_field`, `lookahead` of the output node |
| horizon span | `streamization/analysis.py:326-328` | `max` over every node of `b − a`, or `b` when `a = −inf` |
| Distill names in the report | `streamization/report.py:119-134` `receptive_field / effective_stride / effective_padding` | `rf`, `S`, `−a` |
| empirical check | `tests/test_analysis.py:119-129` `empirical_dependencies` | autograd gives the true dependency set |
| tight vs superset | `tests/test_analysis.py:163-181` | tight on integer-stride paths |
| external reference | `examples/rf_backbones.py`, `model_zoo/rf_backbones.py:41-42` `RF_REFERENCE` | 8 / 8 match, chapter 17 |

The whole single-path arithmetic is four lines:

```python
# streamization/analysis.py:113-115, 130-135
if spec.extra.get("placeholder"):
    info.S, info.a, info.b = Fraction(1), Fraction(0), Fraction(0)
    return
...
elif k in (Kind.POINTWISE, Kind.LAYOUT):
    info.S, info.a, info.b = S, a, b
elif k is Kind.WINDOW:
    info.S = S * spec.s
    info.a = a - spec.pl * S if a != NEG_INF else NEG_INF
    info.b = b + (spec.k_eff - 1 - spec.pl) * S
```

and the report exposes the Distill names:

```python
# streamization/report.py:123-134
@property
def effective_stride(self):
    """Net-input frames per output frame (`S`); the 'effective stride' of the RF literature."""
    return self.analysis.S_out

@property
def effective_padding(self):
    """`-a` of the output: output frame `j` starts at input frame `j*S - effective_padding`."""
    infos = self.analysis.output_infos
    if not infos or infos[0].a is None or infos[0].a == NEG_INF:
        return None
    return -infos[0].a
```

The empirical check differentiates each output frame with respect to the input and collects the frames with a
non-zero gradient:

```python
# tests/test_analysis.py:119-129
def empirical_dependencies(m, x, time_dim, out_time_dim):
    x = x.clone().requires_grad_(True)
    y = m(x)
    L_out = y.shape[out_time_dim]
    deps = {}
    for j in range(L_out):
        g, = torch.autograd.grad(y.narrow(out_time_dim, j, 1).sum(), x, retain_graph=True)
        mask = g.abs().movedim(time_dim, 0).flatten(1).sum(1) > 0
        deps[j] = set(torch.nonzero(mask).flatten().tolist())
    return deps
```

## 3. Worked example: the CRNN chain `x → c1 → relu → c2 → relu_1 → add → pool`

Along the main path the layers are `c1 = (k5, s2, pl2)`, `c2 = (k3, s1, pl1)`, `pool = (k2, s2, pl0)`; the
ReLUs and (for now) the `add` copy their input's `(S, a, b)` — chapter 4 shows why `add` is allowed to.

### 3.1 Forward rule (what `_pass_rf` does)

```python
from fractions import Fraction as Fr
layers = [("c1", 5, 2, 2), ("c2", 3, 1, 1), ("pool", 2, 2, 0)]     # (name, k, s, pl)
S, a, b = Fr(1), Fr(0), Fr(0)
print("x", S, a, b, b - a + 1, max(b, 0))
for name, k, s, pl in layers:
    S, a, b = S * s, a - pl * S, b + (k - 1 - pl) * S
    print(name, S, a, b, b - a + 1, max(b, 0))
```

```
node S  a   b  rf lookahead
x    1  0   0  1  0
c1   2 -2   2  5  2
c2   2 -4   4  9  4
pool 4 -4   6 11  6
```

Step by step: `c1`: `S = 1·2 = 2`, `a = 0 − 2·1 = −2`, `b = 0 + (5 − 1 − 2)·1 = 2`. `c2`: `S = 2·1 = 2`,
`a = −2 − 1·2 = −4`, `b = 2 + (3 − 1 − 1)·2 = 4`. `pool`: `S = 2·2 = 4`, `a = −4 − 0 = −4`,
`b = 4 + (2 − 1 − 0)·2 = 6`. These are exactly the `S, a, b, rf, lookahead` columns of
`examples/output/crnn/report.txt:3-9` (`relu`, `relu_1`, `add` repeat their input's row).

### 3.2 Distill's backward recurrence on the same chain

Start at the output of `pool` with `r = 1, S = 1, P = 0` and apply Eqs. (1), (8), (9) layer by layer backwards:

```python
r, S, P = 1, 1, 0
for name, k, s, pl in reversed(layers):
    r = s * r + (k - s); P = s * P + pl; S = s * S
    print(name, "r=", r, "S=", S, "P=", P)
```

```
pool r= 2 S= 2 P= 0
c2   r= 4 S= 2 P= 1
c1   r= 11 S= 4 P= 4
```

So `r_0 = 11`, `S_0 = 4`, `P_0 = 4` — the repo's `rf = 11`, `S = 4`, `−a = 4`. The closed forms agree:
Eq.(2) `r_0 = (5−1)·1 + (3−1)·2 + (2−1)·2 + 1 = 4 + 4 + 2 + 1 = 11`; Eq.(5) with `u_L = 0`:
`u_0 = 0 − (2·1 + 1·2 + 0·2) = −4 = a`; Eq.(6) with `v_L = 0`:
`v_0 = 0 − ((1+2−5)·1 + (1+1−3)·2 + (1+0−2)·2) = −(−2 − 2 − 2) = 6 = b`; Eq.(10) centre
`c_0 = −4 + (11 − 1)/2 = 1`, i.e. `(a + b)/2 = (−4 + 6)/2 = 1`. Output frame `j` of `pool` therefore reads
input frames `[4j − 4, 4j + 6]`: an 11-frame window centred `1` frame to the right of the anchor `4j`, because
the max-pool has no left padding.

The library agrees on every node:

```python
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0, "examples")
import torch, torch.fx as fx
from streamization import streamize
from crnn import CRNN
torch.manual_seed(0)
an = streamize(fx.symbolic_trace(CRNN().eval()), torch.randn(1, 1, 256)).analysis.analysis
for n in ("x", "c1", "relu", "c2", "relu_1", "add", "pool"):
    i = an.infos[n]; print(f"{n:7s} S={i.S} a={i.a} b={i.b} rf={i.rf} look={i.lookahead}")
```

```
x       S=1 a=0 b=0 rf=1.0 look=0.0
c1      S=2 a=-2 b=2 rf=5.0 look=2.0
relu    S=2 a=-2 b=2 rf=5.0 look=2.0
c2      S=2 a=-4 b=4 rf=9.0 look=4.0
relu_1  S=2 a=-4 b=4 rf=9.0 look=4.0
add     S=2 a=-4 b=4 rf=9.0 look=4.0
pool    S=4 a=-4 b=6 rf=11.0 look=6.0
```

### 3.3 Empirical confirmation with autograd

The first two convs alone (`conv_stack` of `tests/test_analysis.py:133`) have `rf = 9, S = 2, P = 4`; autograd
returns the same interval, clipped to the sequence:

```python
import sys; sys.path.insert(0, "tests")
from test_analysis import empirical_dependencies, Seq
import torch.nn as nn
m = Seq(nn.Conv1d(2, 3, 5, stride=2, padding=2), nn.Conv1d(3, 2, 3, padding=1)).eval()
x = torch.randn(1, 2, 48)
r = streamize(m, x)
print(r.analysis.receptive_field, r.analysis.effective_stride, r.analysis.effective_padding)   # 9.0 2 4
deps = empirical_dependencies(m, x, 2, 2); out = r.analysis.analysis.output_infos[0]
for j in (0, 1, 5, 23):
    print(f"j={j}: autograd [{min(deps[j])}, {max(deps[j])}]  formula [{j*out.S + out.a}, {j*out.S + out.b}]")
```

```
j=0: autograd [0, 4]    formula [-4, 4]
j=1: autograd [0, 6]    formula [-2, 6]
j=5: autograd [6, 14]   formula [6, 14]
j=23: autograd [42, 47] formula [42, 50]
```

Inside the sequence (`j = 5`) the bounds are tight; at the borders the formula reaches into the padding
(`−4`, `50 > 47`), which is what "effective padding" means. `test_empirical_rf_matches_analysis`
(`tests/test_analysis.py:163-181`) asserts exactly this for eight models. Dilation goes through `k_eff`: the
`dilated` model `Conv1d(k3, d2, p2) → Conv1d(k3, d4, p4)` has `k_eff = [5, 9]`, `rf = 13`, `P = 6`.

### 3.4 External cross-check

`examples/rf_backbones.py` streamizes PyTorch ports of the TF-slim backbones of the reference implementation
`google-research/receptive_field` (the code behind the Distill table) and compares `rf / S / −a` with its
published numbers — all 8 match (README "Validation", `model_zoo/rf_backbones.py:41` `RF_REFERENCE`; details in
[Chapter 17](ch17_case_study_rf_backbones.md)).

## 4. Exercises

**E1.** Change `c1` of the CRNN to `Conv1d(1, 8, 5, stride=2, padding=0)`. Compute `S, a, b` of `c1`, `c2` and
`pool` by the forward rule, then `r_0, S_0, P_0` by the backward recurrence. Which output frames of `pool` now
have a purely *causal* window (`b ≤ 0`)? 

<details><summary>Answer</summary>

`c1`: `S=2, a=0, b=4`; `c2`: `S=2, a=−2, b=6`; `pool`: `S=4, a=−2, b=8`. Backward: `pool r=2,S=2,P=0`;
`c2 r=4,S=2,P=1`; `c1 r=11,S=4,P=2`. Same `rf = 11` and `S = 4` (padding never changes them), effective
padding `2 = −a`. No output frame is causal: `b = 8 > 0`, the lookahead grew from 6 to 8 because removing left
padding shifts the whole window to the right.
</details>

**E2.** For a chain of `n` convs with `k = 3, s = 1, p = 1`, write `rf` and `lookahead` as functions of `n`. Check
`n = 2` against chapter 1's toy model (`rf 5, lookahead 2`).

<details><summary>Answer</summary>

`S` stays 1, each layer adds `(k − 1 − pl)·S = 1` to `b` and subtracts `pl·S = 1` from `a`: `a = −n`, `b = n`,
`rf = 2n + 1`, `lookahead = n`. Eq.(2) gives the same `Σ (3 − 1)·1 + 1 = 2n + 1`. For `n = 2`: `rf 5`,
`lookahead 2`.
</details>

**E3.** Why is `lookahead = max(b, 0)` rather than `b`? Give a layer whose `b < 0`.

<details><summary>Answer</summary>

A causal conv, e.g. `F.pad(x, (k − 1, 0))` followed by `Conv1d(k)`: `pl = k − 1`, so `b = (k − 1) − (k − 1) = 0`;
with *more* left padding than `k − 1` (`tests/test_window.py:12`, `(3, 1, 2, 1)`) `b = 2 − 2 = 0` and `a = −2`
— and an explicit crop `x[..., c:]` after it moves `b` negative (`analysis.py:144-147`, chapter 5). A negative `b`
means output `j` is already determined *before* input `j·S` arrives; the FIFO cannot emit "early", so the
lookahead is 0 and the extra frames are simply held (`hold` / `drop` states).
</details>

**E4.** Reproduce the dependency check for the CRNN output (`fc`, time on dim 1). What does `empirical_dependencies`
return for `j = 3`, and why does it not match `[j·S + a, j·S + b]`?

<details><summary>Answer</summary>

`deps[3] = {0, 1, ..., 18}`: every input frame up to `4·3 + 6 = 18`. The lower bound is 0 because the GRU makes
`a = −inf` (`analysis.py:150-151`): the receptive field extends to the beginning of the sequence, the report
prints `rf = inf`. The upper bound `18` is `j·S + b` with `b = 6` — the RNN does not change `b`.
</details>

## Next

[Chapter 4 — Multi-path networks and branch alignment](ch04_multipath_alignment.md): what happens when two
paths with different `(a, b)` meet at an `add`.
