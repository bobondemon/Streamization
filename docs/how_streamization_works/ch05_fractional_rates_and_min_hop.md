# Chapter 5 — Fractional frame rates and the minimal hop

[← Table of contents](table_of_content.md) · 中文版：[ch05_fractional_rates_and_min_hop_zh.md](ch05_fractional_rates_and_min_hop_zh.md) · Next: [Chapter 6 — Exact FIFO semantics](ch06_exact_fifo_semantics.md)

## Goal

* Extend chapter 3's forward rule beyond the layers in the Distill article: transposed convolution, nearest upsampling, cropping along time, and RNNs.
* Understand why $S$ is a `Fraction`, what $\mathrm{rate} = 1/S$ means, and why the **minimal hop** is the $\operatorname{lcm}$ of the numerators of all $S$.
* Get the gist of the three extra things a transposed conv has to remember when streaming (`tail` / `drop` / `hold`, constants $\tau, D, h$); the details are in chapters 11 and 13.
* See the two ways to compute a transposed conv — overlap-add and sub-pixel — and why a stream carries partial sums with the first and only input frames with the second.
* Know the one caveat of fractional paths: the $[a, b]$ bounds are a superset.

Prerequisites: [Chapter 3](ch03_receptive_field_single_path.md) ($S, a, b$ and the forward rule). Chapter 4 is not needed.

## 1. Concept

### 1.1 `S` is a fraction

Chapter 3 defined $S$ as "how many network-input frames one output step corresponds to". A stride-2 conv doubles $S$. Conversely, a stride-3 transposed conv produces 3 output frames per input frame and *divides* $S$ by 3. After `Conv1d(s=2) → ConvTranspose1d(s=3)`, one output step corresponds to only $2/3$ of an input frame. So the repo stores $S$ (and $a$, $b$) as Python `Fraction`s: exact rational arithmetic, no rounding.

$\mathrm{rate} = 1/S$ is the same thing inverted: how many frames the node emits per network-input frame. The `rate` column of chapter 1's CRNN report is $1, 1/2, 1/4$; the example above has $3/2$ (3 frames per 2 input frames).

### 1.2 Transposed convolution

**What it does.** `ConvTranspose1d(k, s, p, op)` (with dilation folded into $k_{\mathrm{eff}} = d (k - 1) + 1$ as in chapter 3, `k_eff` in the code) is an **overlap-add**: input frame $i$, multiplied by the kernel, is added onto positions $i \cdot s, \dots, i \cdot s + k_{\mathrm{eff}} - 1$ of a "full" output. With $k_{\mathrm{eff}} = 4,\ s = 2$ and 4 input frames:

```
full output position   0 1 2 3 4 5 6 7 8 9
input frame 0          c c c c
input frame 1              c c c c
input frame 2                  c c c c
input frame 3                      c c c c
```

The full output has $(L - 1) \cdot s + k_{\mathrm{eff}}$ positions. The offline output then crops $p$ positions off **both ends** and keeps $\mathrm{op}$ extra at the right end (output padding), so its length is

$$L_{\mathrm{out}} = (L - 1) \cdot s - 2p + k_{\mathrm{eff}} + \mathrm{op}$$

(streamization uses this formula to check traced lengths, `axis.py:217-218`.) With $p = 1$ in the picture, the offline output is positions $1, \dots, 8$.

**The $S, a, b$ rule.** Offline output frame $m'$ is full-output position $m = m' + p$. Input frame $i$ affects it when $i \cdot s \le m' + p \le i \cdot s + k_{\mathrm{eff}} - 1$, i.e.

$$i \in \left[\, \frac{m' + p - k_{\mathrm{eff}} + 1}{s},\ \ \frac{m' + p}{s} \,\right]$$

If input frame $i$ reads network-input frames $[\, i \cdot S + a,\ i \cdot S + b \,]$, output $m'$ reads from $\frac{m' + p - k_{\mathrm{eff}} + 1}{s} \cdot S + a$ to $\frac{m' + p}{s} \cdot S + b$. Written in the form $m' \cdot \frac{S}{s} + \dots$, with $S' = S/s$:

$$S' = \frac{S}{s}, \qquad a' = a + \frac{p - k_{\mathrm{eff}} + 1}{s} \cdot S, \qquad b' = b + \frac{p}{s} \cdot S$$

The offsets are now fractional. Moreover, the ends of this interval are *real-valued* while $i$ can only be an integer, so the frames truly depended on may be somewhat fewer than the interval (§1.7).

**What streaming has to remember in addition (preview).** Back to the picture ($k_{\mathrm{eff}} = 4,\ s = 2,\ p = 1$: full positions $0, \dots, 9$, offline keeps $1, \dots, 8$):

* **tail**: when input frame 3 arrives, positions $0, \dots, 7$ have received all their contributions, but positions 8 and 9 are still waiting for input frame 4. These $\tau = \max(k_{\mathrm{eff}} - s, 0) = 2$ unfinished positions are carried to the next call as the `tail` state ($\tau$ is `tau` in the code).
* **drop**: offline drops the first $p$ positions, so the stream discards the first $p$ positions it computes (the `drop` state remembers how many are still to be discarded).
* **hold**: offline also drops $D = p + \max(0, s - k_{\mathrm{eff}})$ positions at the end — the $p$ of the right crop, plus, when $k_{\mathrm{eff}} < s$, the $s - k_{\mathrm{eff}}$ structurally-zero gap after the last input frame (every input frame leaves such a gap, but the last one is not part of the offline output). At the end of the stream (`flush`), $\tau$ of those are still in the tail and $\mathrm{op}$ positions are added back by the output padding; the remaining $h = \max(0, D - \tau - \mathrm{op})$ positions were computed by forward long ago — but before flush it cannot know they are the last ones, so it has to hold them back instead of emitting them: the `hold` state. In the picture $D = 1 \le \tau$, nothing to hold; with $p = 3$, $D = 3$ (positions 7, 8, 9), at flush 8 and 9 are in the tail, and the already-computed position 7 has to be held: $h = 1$.

The three constants together:

$$\tau = \max(k_{\mathrm{eff}} - s,\ 0), \qquad D = p + \max(0,\ s - k_{\mathrm{eff}}), \qquad h = \max(0,\ D - \tau - \mathrm{op})$$

How the sizes of these three states are simulated is in chapter 11 §1.4, the graph code that implements them in chapter 13 §1.3; the rest of this chapter only uses the $S, a, b$ rule above.

#### Two ways to compute it: overlap-add and sub-pixel

The same output can be computed in two ways. They give identical numbers, but they differ in what a stream has to carry from one call to the next. Take $k = 4,\ s = 2$ (no dilation, no padding) and write out the first outputs of the overlap-add picture above:

```
y0 = x0·w0
y1 = x0·w1
y2 = x0·w2 + x1·w0
y3 = x0·w3 + x1·w1
y4 =         x1·w2 + x2·w0
y5 =         x1·w3 + x2·w1
```

**Overlap-add** reads this table row by row, by *input* frame: $x_0$ times the kernel lands on $y_0 \dots y_3$, $x_1$ times the kernel on $y_2 \dots y_5$, and positions reached by two input frames add up. That is what the picture shows, and what the streaming states above follow from. When a chunk ends, the last $\tau$ positions have received only part of their sum (here $y_4, y_5$ wait for $x_2$). The state is therefore a tail of **partial sums** of the output. Those are output-side values that are not finished yet, and in a quantized model they cannot be quantized yet, because a partial sum is not an output value.

**Sub-pixel** (polyphase decomposition, a classic of multirate signal processing) reads the same table by *output* frame and notices that the even outputs only ever use $w_0, w_2$ and the odd ones only $w_1, w_3$:

$$y_{2t} = x_t\, w_0 + x_{t-1}\, w_2, \qquad y_{2t+1} = x_t\, w_1 + x_{t-1}\, w_3$$

Each line is an ordinary stride-1 convolution of the *input* with a two-tap kernel. Another way to see why: a transposed conv equals inserting $s - 1$ zeros between input frames ($x_0, 0, x_1, 0, x_2, \dots$) and running a stride-1 convolution. The inserted zeros always meet the same taps, so each output phase only ever touches one subset of the kernel. The recipe is:

1. **Split the kernel** into $s$ sub-kernels: tap $m$ goes to phase $r = m \bmod s$, at input offset $\lfloor m/s \rfloor$ (with dilation $d$: phase $(m d) \bmod s$, offset $\lfloor m d / s \rfloor$).
2. **One ordinary conv** computes all phases at once: its output channels are $s \cdot C_{\mathrm{out}}$, one block per phase. (Deep-learning conv layers compute cross-correlation, so the sub-kernels appear reversed as weights, e.g. $[w_2, w_0]$. It is the same arithmetic.)
3. **Interleave** the phases along time: frame $t$ of phase $r$ becomes output position $t \cdot s + r$ (in 2D the same along each spatial axis, $s_1 s_2$ phases, the "pixel shuffle").
4. **Crop** the ends exactly as the offline transposed conv does ($p$ at the head, and the surplus at the tail beyond the output padding).

In a stream, sub-pixel changes the state. Output $y_{2t}, y_{2t+1}$ is finished as soon as $x_t$ has arrived, so nothing is ever half-summed. What has to be remembered is only the last $Q = \lfloor d(k-1)/s \rfloor$ **input** frames: an ordinary conv FIFO (chapter 6). The interleave has no state at all. It is a rate change like nearest upsampling (§1.3), since output frame $o$ comes from phase frame $\lfloor o/s \rfloor$. The crops become the head / tail crops of §1.4. Because it is the same function, $S$, $a$, $b$, the lookahead and the minimal hop are identical.

| | overlap-add | sub-pixel |
|---|---|---|
| state between calls | $\tau$ output positions, **partial sums** | $Q$ **input** frames, as they arrived |
| an output frame is final | when a later chunk completes its sum | as soon as its input frame arrives (same lookahead) |
| in a quantized model | the partial sums stay float between calls, and no quantized kernel computes "conv + the previous call's partial sums" | an ordinary quantized conv, with an integer state |
| multiply-adds per input frame | $k$ | $s \cdot (Q + 1)$ |

The last row shows the one cost of sub-pixel. One conv needs a single kernel length for all phases, so when the phases receive **unequal** numbers of taps, the short ones are padded with zero taps. With $k = 3,\ s = 2$, phase 0 gets $\{w_0, w_2\}$ and phase 1 only $\{w_1\}$, so there are 4 multiply-adds instead of 3. When $d$ shares a factor with $s$, some phase gets no tap at all and its outputs are bias only. The two counts are equal exactly when every phase gets the same number of taps: $k$ a multiple of $s$ and $d$ coprime to $s$. This is also the usual advice for avoiding checkerboard artifacts in transposed convs.

A common claim is that sub-pixel "avoids multiplying by the inserted zeros". That is true only against a naive transposed conv that literally inserts them; real transposed-conv kernels don't. For streaming, the difference that matters is the state: partial sums of the output versus frames of the input. That difference decides whether a quantized model can keep its transposed convs in integer kernels. Streamization streams a float transposed conv with overlap-add and, by default, a quantized one in sub-pixel form (`docs/pt2e.md`). Everything else in this chapter holds for both.

### 1.3 Nearest upsampling

`Upsample(scale_factor=f, mode="nearest")` repeats input frame $i$ as output frames $f \cdot i, \dots, f \cdot i + f - 1$, so output $m$ reads input $\lfloor m/f \rfloor \in [\, (m - f + 1)/f,\ m/f \,]$:

$$S' = \frac{S}{f}, \qquad a' = a - \frac{f - 1}{f} \cdot S, \qquad b' = b$$

$b$ is unchanged (output $m$ never needs input past $m/f$), while $a$ moves left by almost one input frame. Only integer factors and `nearest` / `nearest-exact` are accepted (`registry/handlers/resample.py:55-67`); linear interpolation is rejected (`tests/test_upsample.py:19-21`), because its output depends on two neighbouring input frames with weights that are not a fixed integer window.

### 1.4 Cropping

A slice along time is not a window but a delay or a hold-back:

* `x[..., c:]` (**CROP_HEAD**): output $m$ is input $m + c$, so $a' = a + c \cdot S$, $b' = b + c \cdot S$, $S$ unchanged. The stream *drops* the first $c$ frames at the start (a tiny `drop` state remembers how many are still to go).
* `x[..., :-c]` (**CROP_TAIL**): output $m$ is input $m$, $(S, a, b)$ unchanged. But before flush the stream cannot know which frames are the last $c$, so it always *holds back* the newest $c$ frames (`hold` state) and drops them at flush.

`x[..., :c]` (a fixed-length prefix) and `x[..., -c:]` (a fixed-length suffix) cannot be streamed and are rejected (`registry/handlers/shape.py:94-101`): the former's output length does not grow with the input, and the latter cannot know where it starts until the sequence has ended.

### 1.5 RNNs

The output of a (unidirectional) `nn.RNN / GRU / LSTM` depends on *all* past inputs: $a = -\infty$, $b$ unchanged, $S$ unchanged (`analysis.py:150-151`). $\mathrm{rf}$ becomes $\infty$ while the lookahead stays finite; the centre is undefined (chapter 4's `sync_details` skips such branches). When streaming, its memory is simply the hidden state (`h` for a GRU, `h` and `c` for an LSTM), of fixed size, not growing with time.

### 1.6 The minimal hop

The **hop** is the number of input frames fed per call (chapter 1). After warm-up (in steady state), a node with cumulative stride $S$ emits $\mathrm{hop}/S$ frames per call. We want **every** node to emit a fixed integer number of frames per call, so that every call has the same tensor shapes. Write $S$ in lowest terms as $\mathrm{num}/\mathrm{den}$: $\mathrm{hop}/S = \mathrm{hop} \cdot \mathrm{den}/\mathrm{num}$ is an integer if and only if $\mathrm{num}$ divides $\mathrm{hop}$. Hence the minimal hop (written $H$; `min_hop` in the code) is the least common multiple of the numerators of every node's $S$:

$$H = \operatorname{lcm}_{n}\ \mathrm{num}(S_n)$$

(`analysis.py:392-396`). Examples:

* The CRNN: $S = 1, 2, 4$ → numerators $1, 2, 4$ → $H = 4$.
* The README's `Conv1d(s=2) → ConvTranspose1d(s=3) → Conv1d(s=2)`: $S = 1, 2, 2/3, 4/3$ → numerators $1, 2, 2, 4$ → $H = 4$; per call $4 \to 2 \to 6 \to 3$ frames (§3.1).

A user-supplied `hop` that is not a multiple of `min_hop` only triggers a warning (`analysis.py:406-406`): the result is still exact, but the per-call shapes vary periodically instead of being constant (chapter 6).

### 1.7 Caveat: bounds are a superset on fractional paths

In one sentence: the formula gives every output frame an interval of the **same shape**, but on a fractional path different output frames truly read different shapes, so the formula can only take their union, which may be larger than reality.

**Example: `Conv1d(k=2, s=2) → Upsample(2)`.**

* conv frame $c$ reads inputs $2c,\ 2c + 1$: $S = 2$, $a = 0$, $b = 1$.
* upsample frame $j$ copies conv frame $\lfloor j/2 \rfloor$. By §1.3: $S = 1$, $a = 0 - \frac{1}{2} \cdot 2 = -1$, $b = 1$.

The formula says output $j$ reads $[\, j - 1,\ j + 1 \,]$, 3 frames. In reality:

* $j$ even: conv frame $j/2$, which reads $[\, j,\ j + 1 \,]$.
* $j$ odd: conv frame $(j - 1)/2$, which reads $[\, j - 1,\ j \,]$.

The true dependency is only 2 frames, leaning right or left depending on whether $j$ is even or odd. A single $(a, b)$ must cover both, so it can only take the union $[\, j - 1,\ j + 1 \,]$. Checked with autograd (`empirical_dependencies`, chapter 3 §2):

```python
import warnings; warnings.simplefilter("ignore")
import sys, math; sys.path.insert(0, "tests")
import torch, torch.nn as nn
from streamization import streamize
from test_analysis import empirical_dependencies
torch.manual_seed(0)
m = nn.Sequential(nn.Conv1d(2, 2, 2, stride=2), nn.Upsample(scale_factor=2)).eval()
x = torch.randn(1, 2, 32)
o = streamize(m, x).analysis.analysis.output_infos[0]; deps = empirical_dependencies(m, x, 2, 2)
for j in (4, 5, 6, 7):
    print(f"j={j}: formula [{math.ceil(j*o.S + o.a)},{math.floor(j*o.S + o.b)}] autograd {sorted(deps[j])}")
```

```
j=4: formula [3,5] autograd [4, 5]
j=5: formula [4,6] autograd [4, 5]
j=6: formula [5,7] autograd [6, 7]
j=7: formula [6,8] autograd [6, 7]
```

**Why integer strides don't do this.** With an integer $S$, each step of the output shifts the input window by a fixed $S$ frames, so every output frame reads the same shape and one $[a, b]$ describes it exactly (chapter 3). Through an upsample or transposed conv $S$ becomes fractional (the upsample above has $S = 1/2$ on its own: two output frames per conv frame), and output frames fall into classes by the remainder of $j$ modulo the denominator, each reading a different shape: for an upsample, which copy of a frame it is; for a transposed conv, which kernel taps hit which input frame (§3.3). One interval cannot describe a shape that changes with $j$.

**The repo's guarantee.** On a fractional path $j \cdot S + a$ need not be an integer, while input frame indices are integers, so the left end is rounded up and the right end down. The repo guarantees that the true dependency set is contained in

$$[\, \lceil j \cdot S + a \rceil,\ \ \lfloor j \cdot S + b \rfloor \,]$$

(`tests/test_analysis.py:173-181`, README "Notes"); exact non-interval sets are on the roadmap.

**What it means for streaming.** The streaming result is unaffected: the size of every state (`fifo`, `sync`, `tail` …) comes from the $N(T)$ simulation (chapters 6 and 11), which is exact and does not use $[a, b]$. $[a, b]$ is used only for the report's `rf` and lookahead, chapter 4's centre comparison, and choosing the simulation length `T_max` (`analysis.py:378-381`). So the only cost of the superset is that the report's `rf` and lookahead may be too large (a conservative upper bound): the example reports a lookahead of 1 frame, but only even $j$ truly look 1 frame ahead.

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| `Fraction` fields | `streamization/temporal.py:128-130`, `analysis.py:14` | `S, a, b` |
| `rate` | `streamization/temporal.py:144-146` | `1 / S` |
| convT parameters | `streamization/temporal.py:39-40`, `registry/handlers/resample.py:13-18` `convt_spec` | `p`, `op`, `k_eff` |
| convT length rule | `streamization/axis.py:217-218` | `(L − 1)·s − 2p + k_eff + op` |
| `tau, D, h` | `streamization/analysis.py:101-105` `_convt_consts` | |
| `S, a, b` of convT / upsample / crop / RNN | `streamization/analysis.py:136-151` | |
| upsample restrictions | `streamization/registry/handlers/resample.py:55-67` `upsample_spec` | integer `f`, nearest only |
| crop classification and restrictions | `streamization/registry/handlers/shape.py:90-101` (inside `_getitem`) | `CROP_HEAD` / `CROP_TAIL` |
| `NEG_INF` | `streamization/temporal.py:11` | the RNN's `a` |
| min hop and warning | `streamization/analysis.py:392-399` | `lcm` of numerators; non-multiple → warning |
| per-call frames | `streamization/analysis.py:399-400` | `hop / S` |
| convT states | `streamization/analysis.py:223-239` | `tail` (tau), `drop` (p), `hold` (h); chapter 11 |
| tests | `tests/test_analysis.py:68-74`, `tests/test_upsample.py:24-28`, `tests/test_convtranspose.py:10-11` `GRID`, `:36-41` | |
| zoo | `model_zoo/upsample.py:19-27` (`convt_big_padding`, `convt_k_lt_s`), `:61-64`, `:80-99` `unet_convt` | |

**The rules beyond Distill.** The remaining branches of chapter 3's `_pass_rf`, one per section §1.2–1.5 (`spec` is the node's `TemporalSpec`: `s`, `p`, `k_eff` are the transposed conv's parameters, `f` the upsample factor, `crop` the number of cropped frames; `NEG_INF` is `−∞`):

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

`Fraction(p, q)` is the fraction `p/q`, so both `S / spec.s` and `Fraction(...) * S` stay exact.

**The three constants**, exactly the three formulas of §1.2:

```python
# streamization/analysis.py:101-105
def _convt_consts(spec: TemporalSpec) -> tuple:
    tau = max(spec.k_eff - spec.s, 0)
    D = spec.p + max(0, spec.s - spec.k_eff)
    h = max(0, D - tau - spec.op)
    return tau, D, h
```

**The minimal hop.** `order` is the list of all node names (topological order), `_lcm` the least common multiple of two integers; `hop` is the value passed to `streamize` (`min_hop` when none is given):

```python
# streamization/analysis.py:392-399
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

A `Fraction` is always stored in lowest terms, so `S.numerator` is the $\mathrm{num}$ of §1.6.

**Testing transposed convs.** The grid test streams, with hops `1, 2, 5, 23`, every `(k, s, p, op, d)` that PyTorch accepts (`output_padding` must be smaller than the stride or the dilated kernel, or PyTorch itself refuses):

```python
# tests/test_convtranspose.py:10-11
GRID = [(k, s, p, op, d) for k, s, p, op, d in itertools.product([1, 2, 3, 4, 5], [1, 2, 3], [0, 1, 3], [0, 1, 2], [1, 2])
        if op < s and op < d * (k - 1) + 1 or op == 0]
```

## 3. Worked example

### 3.1 The README chain `Conv1d(k=4, s=2) → ConvTranspose1d(k=3, s=3) → Conv1d(k=2, s=2)`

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
------- --------- - - -- -- --- ---- ---- ---- ------- --------- ------- -------- ------------ ------------- ----------
input_1 pointwise - - -  -  1   1    0    0    1       0         4       4        0            0             -
_0      window    4 2 0  0  2   1/2  0    3    4       3         4       2        2            16            184
_1      convt     3 3 0  -  2/3 3/2  -4/3 3    5.33333 3         2       6        fixed        0             248
_2      window    2 2 0  0  4/3 3/4  -4/3 11/3 6       3.66667   6       3        1            8             208

min hop = 4 frames, hop = 4; S_out = 4/3; receptive field = 6 input frames; lookahead = 3.66667 input frames
keeping buffer = 24 bytes (steady), 32 bytes (max during warm-up)
working buffer = 248 bytes (peak at node 'add_2')
```

(`tests/test_analysis.py:68-74` runs the same chain through the tests' wrapper; the node names differ, the numbers are identical.) By hand:

* `_0 = Conv1d(k=4, s=2, p=0)` (chapter 3's forward rule): $S = 2$, $a = 0$, $b = 0 + (4 - 1 - 0) \cdot 1 = 3$.
* `_1 = ConvTranspose1d(k=3, s=3, p=0)` (§1.2): $S = 2/3$, $a = 0 + \frac{0 - 3 + 1}{3} \cdot 2 = -4/3$, $b = 3 + 0 = 3$; $\mathrm{rf} = 3 + 4/3 + 1 = 16/3 \approx 5.333$. $k = s$: no overlap ($\tau = 0$) and no crop ($D = h = 0$), hence `state_frames = fixed` with 0 bytes — an empty `tail` state.
* `_2 = Conv1d(k=2, s=2, p=0)`: $S = \frac{2}{3} \cdot 2 = 4/3$, $a = -4/3$, $b = 3 + (2 - 1) \cdot \frac{2}{3} = 11/3$; $\mathrm{rf} = 6$, lookahead $= 11/3 \approx 3.667$.

The `rate` column is $1, 1/2, 3/2, 3/4$; the numerators of $S$ are $1, 2, 2, 4$ → $H = 4$; per call $\frac{4}{1}, \frac{4}{2}, \frac{4}{2/3}, \frac{4}{4/3} = 4, 2, 6, 3$ frames (the `out/call` column). Replacing the transposed conv by `nn.Upsample(scale_factor=3)` gives the same $S$ chain and `min_hop == 4` (`tests/test_upsample.py:24-28`).

### 3.2 `tau, D, h` for various transposed convs

Check §1.2's length formula against PyTorch and compute the three constants. `TemporalSpec(Kind.CONVT, ...)` is the analysis' data structure (chapter 7); only the four fields `_convt_consts` uses are filled in:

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

Row by row against §1.2:

* Row 1, $k = s$: no overlap, no crop, all three are 0.
* Row 3 is the picture of §1.2 ($p = 1$): $\tau = 2$; $D = 1$ position is dropped at the end, still in the tail at flush, so nothing to hold ($h = 0$).
* Row 2 is the picture with $p = 3$: 3 positions are dropped at the end, 2 of them in the tail; the third was already computed by forward and must be held ($h = 1$). `tests/test_convtranspose.py:36-41` asserts exactly `tail 2, drop 3, hold 1`.
* Row 4, $k < s$ (`convt_k_lt_s`, `model_zoo/upsample.py:26-27`): no overlap ($\tau = 0$), but every input frame leaves an $s - k = 1$ gap after it; the last gap is not in the offline output, so $D = 1$, and with an empty tail it has to be held: $h = 1$.
* Row 5: the $D = 2$ end positions are both still in the tail ($\tau = 2$), plus $\mathrm{op} = 2$: nothing to hold.

### 3.3 Superset bounds: transposed conv and upsample under autograd

Use chapter 3's `empirical_dependencies` to ask autograd which input frames each output frame really depends on, and compare with the formula's interval $[\, \lceil j \cdot S + a \rceil,\ \lfloor j \cdot S + b \rfloor \,]$:

```python
import sys, math; sys.path.insert(0, "tests")
from test_analysis import empirical_dependencies
x = torch.randn(1, 2, 48)
mt = nn.Sequential(nn.Conv1d(2, 2, 4, stride=2, padding=1), nn.ConvTranspose1d(2, 2, 4, stride=2, padding=1)).eval()
o = streamize(mt, x).analysis.analysis.output_infos[0]; deps = empirical_dependencies(mt, x, 2, 2)
print(o.S, o.a, o.b)
for j in (4, 5, 6, 7):
    print(f"j={j}: formula [{math.ceil(j*o.S + o.a)},{math.floor(j*o.S + o.b)}] autograd {sorted(deps[j])}")
```

```
1 -3 3
j=4: formula [1,7] autograd [1, 2, 3, 4, 5, 6]
j=5: formula [2,8] autograd [3, 4, 5, 6, 7, 8]
j=6: formula [3,9] autograd [3, 4, 5, 6, 7, 8]
j=7: formula [4,10] autograd [5, 6, 7, 8, 9, 10]
```

The conv has $S = 2,\ a = -1,\ b = 2$, and the transposed conv brings $S$ back to 1 with $a = -3,\ b = 3$: a 7-frame interval. But the true set alternates between two 6-frame windows depending on whether $j$ is odd or even — the pattern of "which taps of the kernel hit which input frame" in the overlap-add, which interval arithmetic cannot express. Nearest upsampling is more extreme:

```python
mu = nn.Sequential(nn.Conv1d(2, 2, 3, stride=3), nn.Upsample(scale_factor=3), nn.Conv1d(2, 2, 2)).eval()
o = streamize(mu, x).analysis.analysis.output_infos[0]; deps = empirical_dependencies(mu, x, 2, 2)
print(o.S, o.a, o.b)
for j in (3, 4, 5, 6):
    print(f"j={j}: formula [{math.ceil(j*o.S + o.a)},{math.floor(j*o.S + o.b)}] autograd {sorted(deps[j])}")
```

```
1 -2 3
j=3: formula [1,6] autograd [3, 4, 5]
j=4: formula [2,7] autograd [3, 4, 5]
j=5: formula [3,8] autograd [3, 4, 5, 6, 7, 8]
j=6: formula [4,9] autograd [6, 7, 8]
```

`Conv1d(k=3, s=3)` reads non-overlapping 3-frame blocks; the upsample repeats each block's result three times; the final `Conv1d(k=2)` straddles two blocks only for every third output. The interval $[j - 2,\ j + 3]$ covers every case, but most outputs use only 3 of its frames. That is why `tests/test_analysis.py:174` lists only `conv_stack, asym_pad, crop, residual` as tight, and checks `convT`, `convT_big_pad`, `upsample` (and `dilated`, whose kernel has holes) only for a superset.

### 3.4 Crops and RNNs

First a conv followed by two crops:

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

The `Conv1d(k=3, p=2)` alone is causal: $b = 3 - 1 - 2 = 0$, $a = -2$. Dropping its first 2 output frames (`[..., 2:]`) moves the window to $[0, 2]$ — a crop that conjures up 2 frames of lookahead; the `drop` state starts with 2 frames to drop and is 0 once they are gone. The tail crop leaves $(S, a, b)$ alone but adds a `hold` that always keeps back 1 frame.

Then a conv followed by a GRU:

```python
class ConvGRU(nn.Module):
    def __init__(self):
        super().__init__(); self.c = nn.Conv1d(2, 4, 3, padding=1); self.g = nn.GRU(4, 4, batch_first=True)
    def forward(self, x):
        y, _ = self.g(self.c(x).transpose(1, 2))
        return y
rr = streamize(ConvGRU().eval(), x)
for n in ("c", "transpose", "g", "getitem"):
    i = rr.analysis.analysis.infos[n]; print(f"{n:9s} S={i.S} a={i.a} b={i.b} rf={i.rf} look={i.lookahead}")
print([(s.name, s.role) for s in rr.state_specs])
```

```
c         S=1 a=-1 b=1 rf=3.0 look=1.0
transpose S=1 a=-1 b=1 rf=3.0 look=1.0
g         S=1 a=-inf b=1 rf=inf look=1.0
getitem   S=1 a=-inf b=1 rf=inf look=1.0
[('s0_c_fifo', 'fifo'), ('s1_g_h', 'h')]
```

The GRU makes $a = -\infty$ and $\mathrm{rf} = \infty$, but the lookahead is still the 1 frame the conv brings; its memory is the hidden state `s1_g_h`.

## 4. Exercises

**E1.** Compute $S, a, b$ for `Conv1d(k=4, s=2, p=1) → ConvTranspose1d(k=4, s=2, p=1)` by hand and compare with §3.3. What are $\tau, D, h$, and which states does the transposed conv get?

<details><summary>Answer</summary>

Conv: $S = 2,\ a = -1,\ b = 2$. ConvT: $S = 2/2 = 1$, $a = -1 + \frac{1 - 4 + 1}{2} \cdot 2 = -3$, $b = 2 + \frac{1}{2} \cdot 2 = 3$ — a match. $\tau = 4 - 2 = 2$, $D = 1 + 0 = 1$, $h = \max(0, 1 - 2 - 0) = 0$: a 2-frame `tail` and a `drop` with 1 frame to drop at the start, no `hold` (`analysis.py:232-239`). `streamize(mt, x).state_specs` lists `s1__1_tail` (2 frames) and `s2__1_drop` (1 at first, 0 afterwards).
</details>

**E2.** A U-Net: encoder `Conv1d(s=2) → Conv1d(s=2)`, followed by two `ConvTranspose1d(s=2)` decoders (`model_zoo/upsample.py:80-99` `unet_convt`). What is the $S$ chain? The minimal hop? Why do the skip connections not change it?

<details><summary>Answer</summary>

$S = 1, 1, 2, 4, 2, 1, 1$ (the encoder doubles twice, the decoder halves twice); the only numerators are $1, 2, 4$ → $H = 4$. The skip connections join tensors that already have the same $S$ (`e2` and `d3` are both at $S = 2$; `e1` and `d2` at $S = 1$) — otherwise chapter 4's Eq.(11) would be violated — so no new numerator appears; they can only add `sync` delay lines.
</details>

**E3.** Why is `hop` counted in *network-input* frames, even though nodes deep in the network may run at $S = 2/3$? What does §3.1 show as `_1`'s `in/call`, and how is it computed?

<details><summary>Answer</summary>

Every per-call frame count is $\mathrm{hop}/S$ of the tensor concerned (`analysis.py:399-400`): `_1`'s `in/call` is its input's $\mathrm{hop}/S = 4/2 = 2$ frames, its `out/call` $4/(2/3) = 6$. All nodes share one hop and each divides it by its own $S$; counting in network-input frames is what lets one number describe the whole graph, and `min_hop` is the smallest value that makes all those quotients integers.
</details>

**E4.** Compute `min_hop` for `Conv1d(s=3) → Upsample(f=2) → Conv1d(s=5)`. Then explain why `min_hop` is never smaller than the largest *integer* $S$ in the graph.

<details><summary>Answer</summary>

$S = 1, 3, 3/2, 15/2$; numerators $1, 3, 3, 15$ → $H = 15$. An integer $S = n$ has numerator $n$, so $n \mid H$, i.e. $H \ge n$. Fractional nodes can push the $\operatorname{lcm}$ higher ($15/2$ contributes 15 here) but never lower it.
</details>

## Next

[Chapter 6 — Exact FIFO semantics](ch06_exact_fifo_semantics.md): how many frames a node has emitted after $T$ input frames, why the first calls emit fewer, what `flush()` injects, and the steady-state theorem.
