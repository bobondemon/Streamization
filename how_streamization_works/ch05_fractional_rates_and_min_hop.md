# Chapter 5 — Fractional frame rates and the minimal hop

[← Table of contents](table_of_content.md) · 中文版：[ch05_fractional_rates_and_min_hop_zh.md](ch05_fractional_rates_and_min_hop_zh.md) · Next: [Chapter 6 — Exact FIFO semantics](ch06_exact_fifo_semantics.md)

## Goal

* Extend the receptive-field arithmetic of chapter 3 beyond the Distill article: transposed convolution,
  nearest upsampling, time-axis crops, and RNNs.
* Understand why `S` is a `Fraction`, what `rate = 1/S` means, and why the **minimal hop** is the `lcm` of the
  numerators of all `S`.
* Read the three transposed-conv constants `tau, D, h` as "overlap-add tail / frames removed by padding /
  frames to hold back", and know the one caveat of fractional paths: the `[a, b]` bounds are a superset.

Prerequisites: [Chapter 3](ch03_receptive_field_single_path.md). Chapter 4 is not required.

## 1. Concept

### 1.1 `S` as a fraction

Chapter 3 defined `S` as "net-input frames per output frame". A conv with stride 2 doubles `S`; a transposed
conv with stride 3 produces 3 output frames per input frame and *divides* `S` by 3. After
`Conv1d(s=2) → ConvTranspose1d(s=3)` one output frame corresponds to `2/3` of an input frame. The repo therefore
keeps `S` (and `a`, `b`) as Python `Fraction`s: exact arithmetic, no rounding, and `rate = 1/S` is the number
of frames the node emits per net-input frame (`1, 1/2, 3/2, ...`).

### 1.2 Transposed convolution

`ConvTranspose1d(k, s, p, op)` with `k_eff = d·(k − 1) + 1` maps `L` input frames to

```
L_out = (L − 1)·s − 2p + k_eff + op
```

(`axis.py:216-217` uses this to verify the traced lengths). Mechanically it is **overlap-add**: input frame `i`
is multiplied by the kernel and added to output positions `i·s .. i·s + k_eff − 1` of a "full" output; then `p`
positions are cropped on both ends and `op` extra positions kept on the right. So full-output position
`m = m' + p` (with `m'` the final index) is influenced by the input frames `i` with `i·s ≤ m' + p ≤ i·s + k_eff − 1`,
i.e. `i ∈ [(m' + p − k_eff + 1)/s, (m' + p)/s]`. If the input already reads net-input frames `[i·S + a, i·S + b]`,
output `m'` reads from `(m' + p − k_eff + 1)/s·S + a` to `(m' + p)/s·S + b`. Writing `S' = S/s`:

```
S' = S / s        a' = a + (p − k_eff + 1)/s · S        b' = b + (p/s) · S
```

The offsets are fractions now, and the bounds are *real-valued*: `i` must be an integer, so the true
dependency set can be smaller than the interval (see 1.6).

Three integers describe the streaming behaviour of one transposed conv (`analysis.py:101-105`):

* `tau = max(k_eff − s, 0)` — the **overlap-add tail**: after input frame `i` has been added, the last `tau`
  positions of its contribution still await the *next* input frame; they are carried between calls as the
  `tail` state (bias-free, fixed size `tau`).
* `D = p + max(0, s − k_eff)` — frames removed at the **start** by the left crop `p`, plus, when `k_eff < s`,
  the gap of `s − k_eff` positions each input frame leaves empty (the last input frame's gap is cut off by
  the offline output length, so it must be accounted for too).
* `h = max(0, D − tau − op)` — frames the forward pass must **hold back**: at the end of the stream the right
  crop `p` may remove more than what `flush` adds (`tau + op`), so the last `h` emitted frames are provisional
  and are kept in the `hold` state instead of being emitted.

### 1.3 Nearest upsampling

`Upsample(scale_factor=f, mode="nearest")` repeats input frame `i` as output frames `f·i .. f·i + f − 1`, so
output `m` reads input `⌊m/f⌋ ∈ [(m − f + 1)/f, m/f]`:

```
S' = S / f        a' = a − (f − 1)/f · S        b' = b
```

`b` is unchanged (output `m` never needs input beyond `m/f`), while `a` moves left by almost one input frame.
Only integer factors and `nearest` / `nearest-exact` are accepted (`registry.py:423-435`); linear interpolation is
rejected (`tests/test_upsample.py:19-21`).

### 1.4 Crops

A slice on the time axis is a delay or a hold, not a window:

* `x[..., c:]` (**CROP_HEAD**): output `m` is input `m + c`, so `a' = a + c·S`, `b' = b + c·S`, `S` unchanged;
  the streaming graph *drops* the first `c` frames (a tiny `int8` counter state `drop`).
* `x[..., :-c]` (**CROP_TAIL**): output `m` is input `m`: `(S, a, b)` unchanged; the streaming graph *holds back*
  the last `c` frames (state `hold`), because it cannot know which frames are the last `c` until `flush`.

`x[..., :c]` (fixed prefix) and `x[..., -c:]` (fixed suffix) are not streamable and are rejected
(`registry.py:572-579`).

### 1.5 RNN

`nn.RNN / GRU / LSTM` (unidirectional) read all past input: `a = −inf`, `b` unchanged, `S` unchanged
(`analysis.py:150-151`). `rf` becomes `inf`, `lookahead` stays finite, and the centre is undefined
(`sync_details` skips such branches). The hidden state is carried as a fixed-size state (`h`, `c`).

### 1.6 The minimal hop

At steady state a node with cumulative stride `S` emits `hop / S` frames per call. For this to be an integer
for **every** node, `hop` must be a multiple of the numerator of every `S` (in lowest terms: `hop·den/num` is an
integer iff `num | hop`). Hence

```
min_hop = lcm( numerator(S_n)  for all nodes n )
```

(`analysis.py:305-310`). README example: `Conv1d(s=2) → ConvTranspose1d(s=3) → Conv1d(s=2)` has
`S = 1, 2, 2/3, 4/3`, numerators `1, 2, 2, 4`, `lcm = 4`; per call `4 → 2 → 6 → 3` frames. For the CRNN
`S = 1, 2, 4` → `lcm = 4`. A user-chosen `hop` that is not a multiple only triggers a warning
(`analysis.py:313-315`): per-call shapes are then periodic, not constant (chapter 6). The simulation horizon
`T_max = max(4·hop, 2·⌈span⌉ + 2·hop, 64)` rounded up to a hop multiple (`analysis.py:329-330`) is where the
steady-state sizes are read off.

### 1.7 The caveat: bounds on fractional paths are a superset

On integer-stride paths `[j·S + a, j·S + b]` is exactly the dependency set (chapter 3). Across a transposed conv
or an upsample the interval arithmetic keeps *real* endpoints, and the true set — which depends on `j mod s` —
can be strictly smaller. The repo guarantees `true ⊆ [⌈j·S + a⌉, ⌊j·S + b⌋]` (`tests/test_analysis.py:173-181`,
README "Notes"); an exact non-interval set is on the roadmap. For streaming this is harmless: a superset only
means a buffer that is never too small.

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| `Fraction` fields | `streamization/temporal.py:119-121`, `analysis.py:14` | `S, a, b` |
| `rate` | `streamization/temporal.py:135-137` | `1 / S` |
| convT parameters | `streamization/temporal.py:39-40`, `registry.py:381-386` `_convt_spec` | `p`, `op`, `k_eff` |
| convT length rule | `streamization/axis.py:216-217` | `(L − 1)·s − 2p + k_eff + op` |
| `tau, D, h` | `streamization/analysis.py:101-105` `_convt_consts` | |
| convT `S, a, b` | `streamization/analysis.py:136-139` | |
| upsample `S, a, b` | `streamization/analysis.py:140-143`, `registry.py:423-435` `_upsample_spec` | integer `f`, nearest only |
| crops `S, a, b` | `streamization/analysis.py:144-149`, `registry.py:568-579` (`_getitem`) | `CROP_HEAD` / `CROP_TAIL` |
| RNN `a = −inf` | `streamization/analysis.py:150-151`, `temporal.py:11` `NEG_INF` | |
| min hop | `streamization/analysis.py:305-310` | `lcm` of numerators |
| hop warning | `streamization/analysis.py:313-315` | non-multiple → periodic shapes |
| `T_max` | `streamization/analysis.py:329-330` | |
| per-call frames | `streamization/analysis.py:342-343` | `hop / S` |
| convT states | `streamization/analysis.py:223-239` | `tail` (tau), `drop` (p), `hold` (h) |
| tests | `tests/test_analysis.py:68-74`, `tests/test_upsample.py:24-28`, `tests/test_convtranspose.py:10-11` `GRID`, `:36-40` | |
| zoo | `model_zoo/upsample.py:20-27` (`convt_big_padding`, `convt_k_lt_s`), `:62-64`, `:81-99` `unet_convt` | |

The rules beyond Distill, in full:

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

The three constants and the minimal hop:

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

The convT grid test streams every `(k, s, p, op, d)` combination PyTorch accepts, with hops `1, 2, 5, 23`:

```python
# tests/test_convtranspose.py:10-11
GRID = [(k, s, p, op, d) for k, s, p, op, d in itertools.product([1, 2, 3, 4, 5], [1, 2, 3], [0, 1, 3], [0, 1, 2], [1, 2])
        if op < s and op < d * (k - 1) + 1 or op == 0]
```

## 3. Worked example

### 3.1 The README chain `Conv1d(4, s2) → ConvTranspose1d(3, s3) → Conv1d(2, s2)`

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

(`tests/test_analysis.py:68-74` runs the same chain through the test's `Seq` wrapper, whose nodes are named
`x, body_0, body_1, body_2`; the numbers are identical). By hand:

* `_0 = Conv1d(k4, s2, p0)`: `S = 2`, `a = 0`, `b = 0 + (4 − 1 − 0)·1 = 3`.
* `_1 = ConvTranspose1d(k3, s3, p0)`: `S = 2/3`, `a = 0 + (0 − 3 + 1)/3 · 2 = −4/3`, `b = 3 + 0 = 3`;
  `rf = 3 + 4/3 + 1 = 16/3 = 5.333`. `tau = max(3 − 3, 0) = 0`, `D = 0`, `h = 0`: no tail, nothing dropped or
  held — the `state_frames = fixed` with 0 bytes is the empty `tail` state.
* `_2 = Conv1d(k2, s2, p0)`: `S = 2/3 · 2 = 4/3`, `a = −4/3`, `b = 3 + (2 − 1)·(2/3) = 11/3`; `rf = 6`,
  `lookahead = 11/3 = 3.667`.

Rates `1, 1/2, 3/2, 3/4`; numerators of `S` `1, 2, 2, 4` → `min hop = 4`; per call `4/1, 4/2, 4/(2/3), 4/(4/3)`
= `4, 2, 6, 3` frames (`out/call` column; `tests/test_analysis.py:68-74`). Replacing the transposed conv by
`nn.Upsample(scale_factor=3)` gives the same `S` chain and `min_hop == 4` (`tests/test_upsample.py:24-28`).

### 3.2 The convT constants on the grid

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

Row 2 is `tests/test_convtranspose.py:36-40` (`tail 2, drop 3, hold 1`): kernel 4 with stride 2 overlaps the next
frame by `tau = 2`; the left crop removes `D = 3` frames; since `3 > tau + op = 2`, one frame (`h = 1`) must be
held back in forward calls so the right crop can remove it at the end. Row 4 (`k < s`, `model_zoo/upsample.py:26`):
no overlap, but each input frame leaves a 1-frame gap, so `D = 1` and `h = 1`.

### 3.3 Superset bounds: transposed conv and upsample under autograd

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

Here `_0` has `S=2, a=−1, b=2` and the transposed conv brings `S` back to 1 with `a=−3, b=3`: a 7-frame interval,
but the true set alternates between two 6-frame windows depending on `j mod 2` — the "which taps hit which
input frame" pattern of overlap-add. Nearest upsampling is more extreme:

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

`Conv1d(k3, s3)` reads disjoint 3-frame blocks; the upsample repeats each block three times, and the final
`Conv1d(k2)` only straddles two blocks at every third output. The interval `[j − 2, j + 3]` (from
`S = 1, a = −2, b = 3`) covers every case; `tests/test_analysis.py:174` lists only `conv_stack, asym_pad, crop,
residual` as tight — `convT`, `convT_big_pad`, `upsample`, and also `dilated` (a kernel with holes), are supersets.

### 3.4 Crops and RNN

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

`Conv1d(k3, p2)` alone is causal: `b = 3 − 1 − 2 = 0`, `a = −2`. Dropping 2 output frames
(`[..., 2:]`) shifts the window to `[0, 2]` — a lookahead of 2 appears out of a crop; the tail crop changes nothing
in `(S, a, b)` but adds a 1-frame `hold`. An RNN after a conv:

```
c        S=1 a=-1   b=1 rf=3.0 look=1.0
g        S=1 a=-inf b=1 rf=inf look=1.0
```

## 4. Exercises

**E1.** Compute `S, a, b` of `Conv1d(k4, s2, p1) → ConvTranspose1d(k4, s2, p1)` by hand and compare with 3.3.
What are `tau, D, h`, and which states does the transposed conv get?

<details><summary>Answer</summary>

Conv: `S=2, a=−1, b=2`. ConvT: `S = 2/2 = 1`, `a = −1 + (1 − 4 + 1)/2·2 = −3`, `b = 2 + (1/2)·2 = 3` — matches.
`tau = 4 − 2 = 2`, `D = 1 + 0 = 1`, `h = max(0, 1 − 2 − 0) = 0`: a 2-frame `tail` and a 1-frame `drop`
counter, no `hold` (`analysis.py:232-239`).
</details>

**E2.** A U-Net encoder `Conv1d(s2) → Conv1d(s2)` followed by two `ConvTranspose1d(s2)` decoders
(`model_zoo/upsample.py:81-99` `unet_convt`). What is the `S` chain, and what is the minimal hop? Why does adding
skip connections not change it?

<details><summary>Answer</summary>

`S = 1, 1, 2, 4, 2, 1, 1` (encoder doubles twice, decoder halves twice); numerators `{1, 2, 4}` → `min_hop = 4`.
Skip connections join tensors that already have equal `S` (`e2` with `d3`, both `S=2`; `e1` with `d2`, both
`S=1`) — chapter 4's Eq.(11) — so no new numerator appears; they only add `sync` delay lines.
</details>

**E3.** Why is `hop` measured in *net-input* frames even though a node deep in the network may run at
`S = 2/3`? What does `in/call` show for `_1` in 3.1, and how is it computed?

<details><summary>Answer</summary>

Every per-call count is `hop / S` of the relevant tensor (`analysis.py:342-343`): `in/call` of `_1` is
`hop / S_input = 4 / 2 = 2` frames, `out/call` is `4 / (2/3) = 6`. Measuring the hop at the input is the only
choice that makes all of these integers simultaneously — that is the definition of `min_hop`.
</details>

**E4.** Compute `min_hop` for `Conv1d(s=3) → Upsample(f=2) → Conv1d(s=5)`. Then explain why `min_hop` can never
be smaller than the largest *integer* `S` in the graph.

<details><summary>Answer</summary>

`S = 1, 3, 3/2, 15/2`; numerators `1, 3, 3, 15` → `min_hop = 15`. An integer `S = n` has numerator `n`, so
`n | min_hop`; in particular the deepest stride-only node forces `min_hop ≥ n`. Fractional nodes can raise the
`lcm` further (here `15/2` contributes 15) but never lower it.
</details>

## Next

[Chapter 6 — Exact FIFO semantics](ch06_exact_fifo_semantics.md): how many frames a node has emitted after
`T` input frames, why the first calls emit fewer, what `flush()` injects, and the steady-state theorem.
