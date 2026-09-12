# Chapter 3 — Receptive field of a single-path network

[← Table of contents](table_of_content.md) · 中文版：[ch03_receptive_field_single_path_zh.md](ch03_receptive_field_single_path_zh.md) · Next: [Chapter 4 — Multi-path networks and branch alignment](ch04_multipath_alignment.md)

## Goal

* Understand why streaming needs the receptive field: it decides how many past frames must be kept and how many
  future frames must be waited for.
* Master the Distill article's (Araujo et al. 2019) receptive-field arithmetic for a chain of layers: the size
  recurrence and closed form, the interval `[u0, v0]`, effective stride / padding, the centre, dilation.
* Map it onto this repo's vocabulary — cumulative stride `S`, offsets `a, b`, `rf = b − a + 1`,
  `lookahead = max(b, 0)` — and see that the repo's *forward* rule and the article's *backward* recurrence compute
  the same thing.
* Re-derive the `S, a, b` columns of the CRNN report by hand, and verify them with autograd.

Prerequisites: [Chapter 1](ch01_overview.md) (the `S`, `a`, `b`, `rf`, `lookahead` columns of the CRNN report).
Chapter 2 is not needed here.

## 1. Concept

**Why streaming needs this.** Before a stream can emit an output frame, every input frame that frame uses must
already have arrived and must still be in memory. So for every output frame we need two things: the *earliest* input
frame it uses (which decides how many past frames to keep) and the *latest* one (which decides how many future frames
to wait for). The interval between those two ends is the receptive field.

The simplest example is one conv with `k = 3, stride 1, padding 1`: output frame `j` reads input frames
`j − 1, j, j + 1`, so it needs 1 past frame and 1 future frame. Stack two such layers: output frame `j` reads frames
`j − 1 .. j + 1` of the first layer, each of which reads one input frame on either side, `j − 2 .. j + 2` in total:

```
input frames      j−2  j−1   j   j+1  j+2
                    \   |   /|\   |   /
layer-1 output        j−1    j    j+1
                        \    |    /
layer-2 output               j
```

A 5-frame interval with 2 future frames — the `rf 5`, `lookahead 2` of chapter 1's toy-model report. This chapter
turns that reasoning into general formulas: first for an arbitrary chain of layers in the Distill article's
notation (§1.1–1.5), then in this repo's three numbers `S, a, b` (§1.6).

### 1.1 Setting and notation (Distill)

A single-path network is a chain of `L` layers. Layer `l` has kernel size `k_l`, stride `s_l` and left padding `p_l`;
its input feature map is `f_{l−1}` and its output `f_l` (`f_0` = the network input, `f_L` = the output). Indices
start at 0 and point into the *unpadded* feature map, so a negative index means "inside the left padding".

Everything follows from one fact: **output element `u` of layer `l` reads elements `u·s_l − p_l` through
`u·s_l − p_l + k_l − 1` of `f_{l−1}`** (the window starts at `u·s_l`, shifted left by `p_l`, and is `k_l` wide).

The right padding `q_l` appears in none of the formulas: it only decides how many extra outputs come out at the
*end* of the sequence, not *which* inputs a given output reads.

The **receptive field** of an output element is the set of input elements that can affect it. In a chain it is
always a contiguous interval, so two numbers describe it: its size `r_0` and its position.

### 1.2 Size: recurrence and closed form

If we care about `r_l` consecutive elements `u .. u + r_l − 1` of `f_l`, then by the fact above they read
`f_{l−1}` from `u·s_l − p_l` to `(u + r_l − 1)·s_l − p_l + k_l − 1`, i.e. `s_l·(r_l − 1) + k_l` elements. Starting
from one output element (`r_L = 1`) and walking **backwards** to the input:

```
Eq.(1)   r_{l-1} = s_l · r_l + (k_l − s_l)
```

Unrolling the recurrence gives the closed form

```
Eq.(2)   r_0 = Σ_{l=1..L} (k_l − 1) · Π_{i=1..l-1} s_i  + 1
```

The intuitive reading: layer `l`'s kernel covers `k_l − 1` elements of `f_{l−1}` beyond a single one, and two
neighbouring elements of `f_{l−1}` are `Π_{i=1..l-1} s_i` frames apart in the input; each layer contributes one
term, plus 1 for the centre frame. The two-layer `k = 3, s = 1` example: `r_0 = 2·1 + 2·1 + 1 = 5`.

Padding does **not** appear: it changes *which* input elements are read, not how many. Dilation does: a kernel with
dilation rate `α` spans `α·(k − 1) + 1` elements, so replace every `k_l` by that (this repo calls it `k_eff`).

### 1.3 Position: the interval `[u, v]`

Let the output elements of interest in layer `L` be `u_L .. v_L` (a single element: `u_L = v_L`). Walking
backwards, the left end of `u_l`'s window and the right end of `v_l`'s window are the two ends of the fact of §1.1:

```
Eq.(3)   u_{l-1} = −p_l + u_l · s_l
Eq.(4)   v_{l-1} = −p_l + v_l · s_l + k_l − 1
```

Unrolled the same way:

```
Eq.(5)   u_0 = u_L · Π_{i=1..L} s_i − Σ_{l=1..L} p_l · Π_{i=1..l-1} s_i
Eq.(6)   v_0 = v_L · Π_{i=1..L} s_i − Σ_{l=1..L} (1 + p_l − k_l) · Π_{i=1..l-1} s_i
```

and `r_0 = v_0 − u_0 + 1` gives back Eq.(2). The two-layer `k = 3, s = 1, p = 1` example with `u_L = v_L = j`:
`u_0 = j − (1 + 1) = j − 2`, `v_0 = j − ((1 + 1 − 3) + (1 + 1 − 3)) = j + 2` — the interval of the opening picture.

### 1.4 Effective stride, effective padding, centre

The two quantities in Eq.(5) deserve names. Define the **effective stride** `S_l = Π_{i=l+1..L} s_i` (how many
elements of `f_l` one output step corresponds to) and the **effective padding**
`P_l = Σ_{m=l+1..L} p_m · Π_{i=l+1..m-1} s_i` (all the padding, converted into elements of `f_l`, added up). Then
Eq.(5) for a single output element becomes

```
Eq.(7)   u_0 = −P_0 + u_L · S_0
```

Read it as: output element `u_L`'s receptive field starts `P_0` frames to the left of input `u_L · S_0`. Both
satisfy a backward recurrence (starting from `S_L = 1`, `P_L = 0`):

```
Eq.(8)   S_{l-1} = s_l · S_l
Eq.(9)   P_{l-1} = s_l · P_l + p_l
```

The centre of output element `u_L`'s receptive field is its left end plus half its width:

```
Eq.(10)  c_0 = u_L · S_0 − P_0 + (r_0 − 1) / 2
```

So the receptive-field centres of neighbouring output elements are `S_0` apart. With the customary
`p_l = (k_l − 1) / 2` (`"same"` padding), substituting into the definition of `P_0` gives exactly
`P_0 = (r_0 − 1)/2` (term by term the same as Eq.(2)), so `c_0 = u_L · S_0`: the centres sit at `0, S_0, 2·S_0, ...`.

### 1.5 The article's table, and theory vs practice

Applied to standard image backbones, the article lists (rf / effective stride / effective padding), e.g.
AlexNet-v2 195 / 32 / 64, VGG-16 212 / 32 / 90, ResNet-v1-50 483 / 32 / 239, ResNet-v1-101 1027 / 32 / 511.
Chapter 17 reproduces these numbers with this repo's own analysis.

Note that these are *theoretical* receptive fields, which overestimate the *effective* receptive field
(Luo et al.): an input's influence on the output decays roughly like a Gaussian towards the edges of the window.
Streaming, however, needs exactly the theoretical value — the buffer must keep every frame that *could* matter, or
the result is not exact. The article's extensions (layers with non-integer stride such as upsampling) correspond to
this repo's chapter 5.

### 1.6 This repo's vocabulary: `S, a, b`

The repo gives every node a cumulative stride `S` and two offsets `a ≤ b`, defined by

```
output frame j of the node reads network-input frames  [ j·S + a ,  j·S + b ]
```

**The anchor `j·S`.** One output step is `S` input steps, so output frame `j` corresponds in time to input frame
`j·S`, called its *anchor*. `a` and `b` are offsets from the anchor: the window starts `−a` frames before the anchor
and ends `b` frames after it. The two-layer example of the opening has `S = 1, a = −2, b = 2`. The report's two other
columns follow:

* `rf = b − a + 1`: the number of frames in the window.
* `lookahead = max(b, 0)`: to compute output `j`, the input must have reached `j·S + b`, i.e. `b` frames past the
  anchor. `b` can be negative (the output depends only on inputs *before* the anchor, exercise E3), and then there is
  nothing to wait for, hence 0.

A recurrent network (GRU, LSTM) makes its output depend on the *whole* past, so it sets `a = −∞`, `rf = inf`
(chapter 5; exercise E4); `b` is unaffected.

The correspondence with Distill is exact:

| repo | Distill |
|---|---|
| `S` | effective stride `S_0` (Eq. 7-8) |
| `−a` | effective padding `P_0` (Eq. 7, 9) |
| `rf = b − a + 1` | `r_0` (Eq. 2) |
| `j·S + a`, `j·S + b` | `u_0`, `v_0` with `u_L = v_L = j` (Eq. 5-6) |
| `(a + b) / 2` | the centre `c_0` for `j = 0` (Eq. 10) |
| `lookahead = max(b, 0)` | how far the window reaches *past* the anchor `j·S` — not in the article |

**The forward rule.** Distill walks **backwards** from the output to the input (Eq. 1, 3-4, 8-9 all go `l → l−1`).
The repo walks **forwards** in topological order, starting from the input (`S = 1, a = b = 0`: output frame `j` is
input frame `j`) and carrying `(S, a, b)` down layer by layer — a graph may have many outputs but has a single
time-bearing input, so one forward walk yields every node's values. The derivation is one step: if a node's output
frame `i` reads network input `[i·S + a, i·S + b]` and a window layer `(k, s, pl)` follows, then by the fact of §1.1
the new output frame `j` reads that node's frames `i = j·s − pl` through `i = j·s − pl + k − 1`, i.e. network-input
frames from `(j·s − pl)·S + a` to `(j·s − pl + k − 1)·S + b`. Written in the form `j·(S·s) + …`:

```
S' = S·s          a' = a − pl·S          b' = b + (k − 1 − pl)·S
```

(`S` is always the value *before* the update.) Why this agrees with the backward recurrence: when the forward walk
reaches layer `l`, the current `S` is exactly `Π_{i=1..l-1} s_i`, so

* `−a` grows by `p_l · Π_{i<l} s_i` per layer — summed up, that is Eq.(5)'s `Σ p_l · Π_{i<l} s_i = P_0`. Eq.(9)
  accumulates the same sum from the output end by "multiply by `s_l`, then add `p_l`", just in the opposite order
  (like evaluating a polynomial by Horner's rule).
* `rf` grows by `(k_l − 1) · Π_{i<l} s_i` per layer — exactly the `l`-th term of Eq.(2).
* `b` grows by `(k_l − 1 − p_l) · Π_{i<l} s_i` per layer — summed up, Eq.(6)'s `v_0` (with `v_L = 0`).

A frame-by-frame (pointwise) layer such as `relu` reads no neighbouring frames and simply keeps its input's
`(S, a, b)`.

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| `S, a, b` fields | `streamization/temporal.py:119-121` `NodeInfo.S/a/b` | `Fraction` (fractional `S` appears in chapter 5); `a = −inf` for RNNs |
| `rf`, `lookahead` | `streamization/temporal.py:139-149` | `b − a + 1` (`inf` when `a = −inf`); `max(b, 0)` |
| `k_eff` (dilation) | `streamization/registry.py:214-219` `_window_spec` | `k_eff = d·(k − 1) + 1` |
| reading `k, s, d, pl` off a conv | `streamization/registry.py:232-244` (inside `_conv_module`) | the time-axis entry; how `"same"` is split |
| input node | `streamization/analysis.py:113-115` | `S = 1, a = b = 0` |
| pointwise / layout | `streamization/analysis.py:130-131` | keep `(S, a, b)` |
| **window rule** | `streamization/analysis.py:132-135` | the forward rule of §1.6 |
| output summary | `streamization/analysis.py:43-53` | `S_out`, `receptive_field`, `lookahead` of the output node |
| Distill names in the report | `streamization/report.py:119-134` `receptive_field / effective_stride / effective_padding` | `rf`, `S`, `−a` |
| empirical check | `tests/test_analysis.py:119-129` `empirical_dependencies` | autograd gives the true dependency set |
| tight vs superset | `tests/test_analysis.py:163-181` | tight along integer-stride paths |
| external reference | `examples/rf_backbones.py`, `model_zoo/rf_backbones.py:42-51` `RF_REFERENCE` | 8 / 8 match, chapter 17 |

**Where a conv's `k, s, pl` come from.** Before the analysis, the registry reads every node's time-axis parameters
(chapter 9). For `nn.Conv1d` / `Conv2d`:

```python
# streamization/registry.py:232-244
k = m.kernel_size[ki]
s = m.stride[ki]
d = m.dilation[ki]
if isinstance(m.padding, str):
    if m.padding == "valid":
        pl = pr = 0
    else:  # same
        if s != 1:
            raise ctx.err("padding='same' with stride != 1")
        total = d * (k - 1)
        pl, pr = total // 2, total - total // 2
else:
    pl = pr = m.padding[ki]
```

`m` is the conv module; `ki` is the position of the time axis among the kernel parameters (always 0 in 1-D; in 2-D
it picks the H or the W entry). Numeric padding is the same at both ends (`pl = pr`); `"same"` splits the total
`d·(k − 1)` into `total // 2` on the left and the rest on the right. These values, together with the dilation, go
into the node's `TemporalSpec` (chapter 7), which is where `k_eff` is computed:

```python
# streamization/registry.py:214-219
def _window_spec(ctx, t, k, s, d, pl, pr, pad_value, ki, compute) -> TemporalSpec:
    spec = TemporalSpec(Kind.WINDOW, time_dim=t, k_eff=d * (k - 1) + 1, s=s, pl=pl, pr=pr,
                        pad_value=pad_value, kernel_index=ki, out_time_dim=ctx.out_time_dim, compute=compute)
    spec.extra["k"] = k
    spec.extra["d"] = d
    return spec
```

This chapter only uses `k_eff`, `s` and `pl`; the other fields come into play in later chapters.

**The forward rule in code.** `_pass_rf` is called once per node in topological order. Only three of its branches
matter here:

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

* `info` is the node's `NodeInfo` (the results go into `info.S / a / b`), `spec` is the `TemporalSpec` above, and
  `S, a, b` are the values of its input node.
* The first branch is the network input (the placeholder): `S = 1, a = b = 0`.
* `k` here is the node's category `Kind` (not a kernel size): `POINTWISE` (frame by frame, like `relu`) and `LAYOUT`
  (only moves dims around, like `transpose`) keep the input's values; `WINDOW` (conv, pool, pad) is the three-line
  rule of §1.6. The full list of `Kind`s is in chapter 7.
* `NEG_INF` is the `a = −∞` left behind by an RNN (§1.6); it stays `−∞` downstream.
* `Fraction` rather than `int` because chapter 5's transposed convs / upsampling make `S` fractional.

`rf` and `lookahead` are properties of `NodeInfo` computed from `a, b`:

```python
# streamization/temporal.py:139-149
@property
def rf(self) -> Optional[float]:
    if self.a is None or self.b is None:
        return None
    if self.a == NEG_INF:
        return float("inf")
    return float(self.b - self.a + 1)

@property
def lookahead(self) -> Optional[float]:
    return None if self.b is None else max(float(self.b), 0.0)
```

The report exposes the output node's values under the Distill names (`S_out` is the output node's `S`,
`output_infos` the list of time-bearing output nodes):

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

**The empirical check.** Whether the formula is right can be asked of autograd directly: take the gradient of each
output frame with respect to the input; the input frames with a non-zero gradient are the ones it truly depends on.

```python
# tests/test_analysis.py:119-129
def empirical_dependencies(m, x, time_dim, out_time_dim):
    """For each output frame j, the set of input frames it depends on (via autograd)."""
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

`y.narrow(out_time_dim, j, 1).sum()` is output frame `j` (summed over channels); the `mask` line moves the gradient's
time dim to the front and sums over everything else, giving "did this input frame matter at all".

## 3. Worked example: the CRNN chain `x → c1 → relu → c2 → relu_1 → add → pool`

The layers on the main path are `c1 = (k5, s2, pl2)`, `c2 = (k3, s1, pl1)`, `pool = (k2, s2, pl0)`; the ReLUs and
(for now) `add` keep their input's `(S, a, b)` — chapter 4 explains why `add` may do so.

### 3.1 The forward rule (what `_pass_rf` does)

```python
from fractions import Fraction as Fr
layers = [("c1", 5, 2, 2), ("c2", 3, 1, 1), ("pool", 2, 2, 0)]     # (name, k, s, pl)
S, a, b = Fr(1), Fr(0), Fr(0)
print(f"{'x':5s} S={S}  a={a}  b={b}  rf={b - a + 1}  lookahead={max(b, 0)}")
for name, k, s, pl in layers:
    S, a, b = S * s, a - pl * S, b + (k - 1 - pl) * S      # the right-hand side uses the old S
    print(f"{name:5s} S={S}  a={a}  b={b}  rf={b - a + 1}  lookahead={max(b, 0)}")
```

```
x     S=1  a=0  b=0  rf=1  lookahead=0
c1    S=2  a=-2  b=2  rf=5  lookahead=2
c2    S=2  a=-4  b=4  rf=9  lookahead=4
pool  S=4  a=-4  b=6  rf=11  lookahead=6
```

Step by step: `c1`: `S = 1·2 = 2`, `a = 0 − 2·1 = −2`, `b = 0 + (5 − 1 − 2)·1 = 2`. `c2`: `S = 2·1 = 2`,
`a = −2 − 1·2 = −4`, `b = 2 + (3 − 1 − 1)·2 = 4`. `pool`: `S = 2·2 = 4`, `a = −4 − 0 = −4`,
`b = 4 + (2 − 1 − 0)·2 = 6`. These are exactly the `S, a, b, rf, lookahead` columns of
`examples/output/crnn/report.txt:3-9` (`relu`, `relu_1`, `add` repeat their input's row). Note that `c2`'s `k = 3`
adds `1·2 = 2` frames to `b`, not 1: after `c1`'s stride 2, one frame of `c2` is 2 input frames.

### 3.2 The Distill backward recurrence on the same chain

Start at `pool`'s output with `r = 1, S = 1, P = 0` and apply Eq. (1), (8), (9) layer by layer backwards:

```python
r, S, P = 1, 1, 0
for name, k, s, pl in reversed(layers):
    r, S, P = s * r + (k - s), s * S, s * P + pl
    print(f"{name:5s} r={r}  S={S}  P={P}")
```

```
pool  r=2  S=2  P=0
c2    r=4  S=2  P=1
c1    r=11  S=4  P=4
```

So `r_0 = 11`, `S_0 = 4`, `P_0 = 4` — the repo's `rf = 11`, `S = 4`, `−a = 4`. The closed forms agree:
Eq.(2) `r_0 = (5−1)·1 + (3−1)·2 + (2−1)·2 + 1 = 4 + 4 + 2 + 1 = 11`; Eq.(5) with `u_L = 0`:
`u_0 = 0 − (2·1 + 1·2 + 0·2) = −4 = a`; Eq.(6) with `v_L = 0`:
`v_0 = 0 − ((1+2−5)·1 + (1+1−3)·2 + (1+0−2)·2) = −(−2 − 2 − 2) = 6 = b`; Eq.(10) centre
`c_0 = −4 + (11 − 1)/2 = 1`, i.e. `(a + b)/2 = (−4 + 6)/2 = 1`. So output frame `j` of `pool` reads input frames
`[4j − 4, 4j + 6]`: an 11-frame window centred `1` frame to the right of the anchor `4j` — the max-pool has no left
padding, so the window leans towards the future.

The library gets the same numbers at every node. `streamize` returns a `StreamizeResult`; its `.analysis` is the
report object (`Report`), and the report's `.analysis` is the analysis result (`Analysis`), whose
`infos[node name]` is each node's `NodeInfo` (chapter 7):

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

(`rf` and `lookahead` print as floats because `rf` may be `inf`.)

### 3.3 Checking with autograd

The first two convs alone (`conv_stack`, `tests/test_analysis.py:133`) have `rf = 9, S = 2, P = 4`; autograd returns
the same interval, clipped by the sequence boundary:

```python
import sys; sys.path.insert(0, "tests")
from test_analysis import empirical_dependencies
import torch.nn as nn
torch.manual_seed(0)
m = nn.Sequential(nn.Conv1d(2, 3, 5, stride=2, padding=2), nn.Conv1d(3, 2, 3, padding=1)).eval()
x = torch.randn(1, 2, 48)
r = streamize(m, x)
print(r.analysis.receptive_field, r.analysis.effective_stride, r.analysis.effective_padding)
deps = empirical_dependencies(m, x, 2, 2); out = r.analysis.analysis.output_infos[0]
for j in (0, 1, 5, 23):
    print(f"j={j:2d}: autograd [{min(deps[j])}, {max(deps[j])}]   formula [{j*out.S + out.a}, {j*out.S + out.b}]")
```

```
9.0 2 4
j= 0: autograd [0, 4]   formula [-4, 4]
j= 1: autograd [0, 6]   formula [-2, 6]
j= 5: autograd [6, 14]   formula [6, 14]
j=23: autograd [42, 47]   formula [42, 50]
```

Inside the sequence (`j = 5`) the two are identical (tight); at the boundaries the formula reaches into the padding
(`−4`, `50 > 47`), which is exactly what "effective padding" means — offline, those positions are padded zeros, not
real input frames. `test_empirical_rf_matches_analysis` (`tests/test_analysis.py:163-181`) asserts precisely this
for eight models. Dilation goes through `k_eff`: `Conv1d(k3, d2, p2) → Conv1d(k3, d4, p4)` has `k_eff = [5, 9]`,
`rf = 13`, `P = 6`.

### 3.4 External cross-check

`examples/rf_backbones.py` ports the TF-slim backbones of the reference implementation
`google-research/receptive_field` (the code behind the Distill tables) to PyTorch, streamizes them and compares
`rf / S / −a` with the published numbers — all 8 match (README "Validation", `model_zoo/rf_backbones.py:42-51`
`RF_REFERENCE`; details in [chapter 17](ch17_case_study_rf_backbones.md)).

## 4. Exercises

**E1.** Change the CRNN's `c1` to `Conv1d(1, 8, 5, stride=2, padding=0)`. Use the forward rule to get `S, a, b` for
`c1`, `c2`, `pool`, then the backward recurrence for `r_0, S_0, P_0`. Which output frames of `pool` now have a purely
*causal* window (`b ≤ 0`)?

<details><summary>Answer</summary>

`c1`: `S=2, a=0, b=4`; `c2`: `S=2, a=−2, b=6`; `pool`: `S=4, a=−2, b=8`. Backwards: `pool r=2,S=2,P=0`;
`c2 r=4,S=2,P=1`; `c1 r=11,S=4,P=2`. The same `rf = 11` and `S = 4` (padding never changes them), effective padding
`2 = −a`. No output frame is causal: `b = 8 > 0`, and the lookahead went from 6 to 8, because removing left padding
pushes the whole window to the right.
</details>

**E2.** Chain `n` convs with `k = 3, s = 1, p = 1`; write `rf` and `lookahead` as functions of `n`. Check `n = 2`
against chapter 1's toy model (`rf 5, lookahead 2`).

<details><summary>Answer</summary>

`S` stays 1, and every layer adds `(k − 1 − pl)·S = 1` to `b` and subtracts `pl·S = 1` from `a`: `a = −n`, `b = n`,
`rf = 2n + 1`, `lookahead = n`. Eq.(2) also gives `Σ (3 − 1)·1 + 1 = 2n + 1`. `n = 2`: `rf 5`, `lookahead 2` (the
picture at the start of this chapter).
</details>

**E3.** Why is `lookahead = max(b, 0)` rather than `b`? Give a layer with `b < 0` and watch how its streaming version
behaves.

<details><summary>Answer</summary>

The lookahead means "how many input frames past the anchor `j·S` must be waited for to compute output `j`". `b < 0`
means output `j` is already determined before the anchor, so there is nothing to wait for: 0, not a negative number.
The simplest example is a pure delay `F.pad(x, (2, 0))`: output frame `j` is input frame `j − 2` (the first two are
padded zeros), `a = b = −2`:

```python
import torch.nn.functional as F
class Delay(nn.Module):
    def forward(self, x):
        return F.pad(x, (2, 0))
r = streamize(Delay(), torch.randn(1, 1, 20)); o = r.analysis.analysis.output_infos[0]
print(o.a, o.b, o.lookahead)
st = r.init_state(); outs = []
for t in range(4):
    y, *st = r.forward_gm(torch.randn(1, 1, 1), *st); outs.append(y.shape[-1])
print(outs)
```

```
-2 -2 0.0
[3, 1, 1, 1]
```

Feeding one frame at a time, the first call already emits 3 frames (the two padded zeros plus the frame that just
arrived) and every later call 1 — the output appears ahead of the anchor, with no waiting at all. Another common
source is a conv with more left padding than `k − 1`: by the forward rule, `pl > k − 1` gives
`b = (k − 1 − pl)·S < 0`.
</details>

**E4.** Redo the dependency check on the CRNN's output (`fc`, time in dim 1) with a 64-frame input. What does
`empirical_dependencies` return for `j = 3`? Why is it not `[j·S + a, j·S + b]`?

<details><summary>Answer</summary>

`deps[3] = {0, 1, ..., 18}`: every input frame up to `4·3 + 6 = 18`. The lower bound is 0 because the GRU makes
`a = −inf` (`analysis.py:150-151`, §1.6): the receptive field extends to the start of the sequence and the report
prints `rf = inf`. The upper bound `18` is exactly `j·S + b` with `b = 6` — an RNN does not change `b`.
</details>

## Next

[Chapter 4 — Multi-path networks and branch alignment](ch04_multipath_alignment.md): what happens when two paths with
different `(a, b)` meet at an `add`.
