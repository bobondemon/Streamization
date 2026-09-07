# Chapter 10 — Analysis pass 1: `S`, `a`, `b` and the minimal hop

[← Table of contents](table_of_content.md) · 中文版：[ch10_analysis_rf_pass_zh.md](ch10_analysis_rf_pass_zh.md) · Next: [Chapter 11 — Analysis pass 2](ch11_analysis_counts_and_states.md)

## Goal

* Derive, for every `Kind`, the rule that turns an input's `(S, a, b)` into the node's `(S, a, b)`, and match it
  line by line with `_pass_rf`.
* Read `analyze()` up to the frame-count simulation: `h0` resolution, the minimal hop, the hop warning, the
  output summary, `T_max`, `in/out_frames_per_call`, `example_batch`.
* Hand-compute the CRNN chain and a fractional-rate chain, and confirm both by running `analyze`.

Prerequisites: [ch03](ch03_receptive_field_single_path.md) (`[j·S + a, j·S + b]`), [ch04](ch04_multipath_alignment.md)
(`SYNC`), [ch05](ch05_fractional_rates_and_min_hop.md) (fractional `S`, `min_hop = lcm`), [ch07](ch07_pipeline_and_data_structures.md)
(`NodeInfo`, `TemporalSpec`). Pass 2 (`_pass_counts`, state sizes) is [ch11](ch11_analysis_counts_and_states.md).

## 1. Concept

### 1.1 The invariant

For every time-bearing node, output frame `j` depends on net-input frames `[j·S + a, j·S + b]` (ch03). `S` is
the cumulative stride (a `Fraction`), `a ≤ 0 ≤ b` for a plain conv stack (`−a` is Distill's effective padding),
`a = −inf` after an RNN. Pass 1 walks the graph in topological order and, for each node, combines its *input's*
`(S, a, b)` with its own `TemporalSpec`. The rules below are all instances of one substitution: if the node's
output `j` reads *its input's* frames `i ∈ [lo(j), hi(j)]`, and input frame `i` reads net-input
`[i·S + a, i·S + b]`, then output `j` reads net-input `[lo(j)·S + a, hi(j)·S + b]`.

### 1.2 The rule per `Kind`

| `Kind` | `lo(j), hi(j)` in input frames | `S'` | `a'` | `b'` |
|---|---|---|---|---|
| placeholder | — | `1` | `0` | `0` |
| `POINTWISE`, `LAYOUT`, `CROP_TAIL` | `j, j` | `S` | `a` | `b` |
| `WINDOW` (`k_eff, s, pl`) | `j·s − pl`, `j·s − pl + k_eff − 1` | `S·s` | `a − pl·S` | `b + (k_eff − 1 − pl)·S` |
| `CONVT` (`k_eff, s, p`) | `(j + p − k_eff + 1)/s`, `(j + p)/s` | `S/s` | `a + (p − k_eff + 1)/s · S` | `b + p/s · S` |
| `UPSAMPLE` (`f`) | `(j − f + 1)/f`, `j/f` (i.e. `⌊j/f⌋`) | `S/f` | `a − (f − 1)/f · S` | `b` |
| `CROP_HEAD` (`c`) | `j + c`, `j + c` | `S` | `a + c·S` | `b + c·S` |
| `RNN` | `−∞`, `j` | `S` | `−inf` | `b` |
| `SYNC` | all inputs | `S` (all equal) | `min aᵢ` | `max bᵢ` |

Derivations:

* **WINDOW** is Distill Eqs. 3–5 written relative to the anchor `j·S'`: the window starts `pl` input frames
  before `j·s`, so the anchor shifts by `−pl·S`; it ends `k_eff − 1` later.
* **CONVT**: input frame `i` of a transposed conv (stride `s`, padding `p`) contributes to outputs
  `[i·s − p, i·s − p + k_eff − 1]`; inverting, output `j` reads `i ∈ [(j + p − k_eff + 1)/s, (j + p)/s]`. The
  anchor is `j·S/s`, hence the two offsets. Only *integer* `i` in that real interval actually contribute, so
  the bound is a superset (README "Notes / limitations", `tests/test_analysis.py:173-174`).
* **UPSAMPLE**: output `j` copies input `⌊j/f⌋ ∈ [(j − f + 1)/f, j/f]`.
* **CROP_HEAD** shifts every frame by `c`; **CROP_TAIL** only removes frames at the end, so `j` still reads `j`.
* **RNN** (unidirectional) depends on everything in the past: `a = −inf`; the future bound `b` is inherited.
* **SYNC** (ch04): all inputs must have the same `S` (else `AlignmentError`); the union of their intervals is
  `[min a, max b]`. Every rule keeps `a = −inf` if it comes in as `−inf`.

### 1.3 Minimal hop and `T_max`

At a hop of `H` input frames per call, a node with cumulative stride `S = n/d` emits `H/S = H·d/n` frames per
call; that is an integer for every node iff every numerator `n` divides `H`, hence `min_hop = lcm(n)` (ch05).
Any `hop` is accepted; one that is not a multiple only triggers a warning, because shapes then vary per call.

`T_max` is the horizon of the frame-count simulation of ch11: `N(T)` is computed for `T = 0 … T_max` and the
state sizes are read at `T_steady = T_max`. It must cover warm-up (the network needs `b` frames of lookahead
and `b − a` frames of context before it is in steady state) plus at least one full hop of margin, so
`analyze` takes `max(4·hop, 2·⌈span⌉ + 2·hop, 64)` and rounds it *up* to a multiple of `hop` — the steady state
only exists at multiples of the hop (README "A steady state always exists"). The span used here is `b − a`
(not `b − a + 1`), and it is taken over *every* node, not just the outputs, because `b` shrinks across a window
whose left padding exceeds `k_eff − 1`. When `a = −inf` it falls back to the lookahead `b`: downstream of an RNN
the receptive field is unbounded, but what the simulation has to outrun is the branch warm-up, and `b` bounds
that. Using `0` there would collapse the horizon to the `64`-frame floor and understate every state that has not
saturated by then (`tests/test_rnn.py`).

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| result of stage 2 | `analysis.py:29-79` `Analysis` | `infos, order, input_name, output_node, min_hop, hop, T_max, state_specs, output_infos, example_batch` |
| output summary | `analysis.py:43-53` `S_out`, `lookahead`, `receptive_field` | all read `output_infos[0]` |
| branch alignment report | `analysis.py:55-71` `sync_details` | centres, delays, `misaligned` flag (ch04, ch14) |
| keeping buffer | `analysis.py:73-79` `keeping_bytes_steady/max` | sums of `StateSpec.bytes_*` |
| time-bearing inputs | `analysis.py:87-98` `_time_inputs` | dedup, arg order; the first is the reference |
| transposed-conv constants | `analysis.py:101-105` `_convt_consts` | `τ, D, h` — used by pass 2 (ch11) |
| pass 1 | `analysis.py:108-153` `_pass_rf` | one branch per `Kind` |
| entry | `analysis.py:289-352` `analyze` | `h0`, pass 1, min hop, summary, `T_max`, pass 2, per-call counts |
| attribute lookup | `analysis.py:355-358` `getattr_recursive` | `"g.h0"` → tensor |

### 2.1 `_time_inputs`: which inputs matter, and which one is the reference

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

An input counts only if it carries a time axis *and* already has an `S` (i.e. is downstream of the
placeholder). `x + x` lists `x` once. For single-input kinds the first entry is *the* input; for `SYNC` the first
entry is the reference whose `S` all others must match, and `in_frames_per_call` is computed from it
(`:336`).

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

This is the table of §1.2 verbatim. `min(−inf, …)` keeps `−inf`, so a `SYNC` after an RNN branch is infinite
too. The two early returns (`:111-118`) skip `CONST` / `output` nodes and the placeholder (`S = 1, a = b = 0`);
a node with no time inputs (a constant expression) is simply left with `S = None` and never appears in the
report (`report.py:154-155`).

### 2.3 `analyze` up to the counts

```python
# streamization/analysis.py:296-315
for name in order:                                            # resolve RNN constant h0 values
    spec = infos[name].spec
    if spec.kind is Kind.RNN and spec.extra.get("h0") is not None:
        spec.extra["h0_value"] = tree_map(lambda n: getattr_recursive(gm, n.target).detach().clone(), spec.extra["h0"])
for name in order:
    _pass_rf(nodes[name], infos[name], infos)
H = 1                                                         # min hop
for name in order:
    S = infos[name].S
    if S is not None:
        H = _lcm(H, S.numerator)
if hop is None:
    hop = H
if hop % H != 0:
    warnings.warn(f"hop={hop} is not a multiple of the minimal hop {H}: per-call shapes will not be constant")
```

The `h0` of an RNN is a `get_attr` node (ch09); `getattr_recursive(gm, "g.h0")` fetches the tensor so that
pass 2 can store it as `StateSpec.init_tensor`. Then the output summary and the horizon:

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

`output_infos` are the time-bearing tensors the graph returns (`Analysis.S_out`, `.lookahead`,
`.receptive_field` read the first). After pass 2 (ch11) the per-call counts are filled for every node with an
`S` (`:338-343`): `in_frames_per_call = hop / S_of_first_input`, `out_frames_per_call = hop / S`, and
`example_batch` is the batch size of the example input (`:345-351`), copied into every `StateSpec`.

## 3. Worked example

### 3.1 The CRNN chain by hand

Walk `x → c1 → relu → c2 → relu_1 → add → pool → transpose → gru → getitem → fc` with the table of §1.2:

| node | rule | `S` | `a` | `b` |
|---|---|---|---|---|
| `x` | placeholder | 1 | 0 | 0 |
| `c1` (`k5 s2 pl2`) | WINDOW | `1·2 = 2` | `0 − 2·1 = −2` | `0 + (5−1−2)·1 = 2` |
| `relu` | POINTWISE | 2 | −2 | 2 |
| `c2` (`k3 s1 pl1`) | WINDOW | `2·1 = 2` | `−2 − 1·2 = −4` | `2 + (3−1−1)·2 = 4` |
| `relu_1` | POINTWISE | 2 | −4 | 4 |
| `add` (`relu_1`, `relu`) | SYNC | 2 | `min(−4, −2) = −4` | `max(4, 2) = 4` |
| `pool` (`k2 s2 pl0`) | WINDOW | `2·2 = 4` | `−4 − 0 = −4` | `4 + (2−1−0)·2 = 6` |
| `transpose` | LAYOUT | 4 | −4 | 6 |
| `gru` | RNN | 4 | `−inf` | 6 |
| `getitem`, `fc` | LAYOUT, POINTWISE | 4 | `−inf` | 6 |

Minimal hop: numerators `1, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4` → `lcm = 4`. `T_max`: the output's `a = −inf`, so its
own span falls back to `b = 6`, but `pool` spans `6 − (−4) = 10` and the horizon takes the `max` over every node,
giving `T_max = max(16, 20 + 8, 64) = 64`, already a multiple of 4. Confirm:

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

Every column of the ch01 report (`S rate a b rf lookahead in/call out/call`) is reproduced. `sync_details`
shows the two branches of `add` with equal centres 0 (aligned) but different `b`, which is why the `relu`
branch needs a 1-frame delay line (ch11).

### 3.2 A fractional chain by hand

`Conv1d(2, 2, 4, s=2) → ConvTranspose1d(2, 2, 3, s=3) → Conv1d(2, 2, 2, s=2)` (`tests/test_analysis.py:68-74`):

| node | rule | `S` | `a` | `b` |
|---|---|---|---|---|
| `x` | placeholder | 1 | 0 | 0 |
| `body_0` (`k4 s2 p0`) | WINDOW | 2 | `0 − 0 = 0` | `0 + (4−1−0)·1 = 3` |
| `body_1` (`k3 s3 p0`) | CONVT | `2/3` | `0 + (0−3+1)/3 · 2 = −4/3` | `3 + 0/3 · 2 = 3` |
| `body_2` (`k2 s2 p0`) | WINDOW | `2/3 · 2 = 4/3` | `−4/3 − 0 = −4/3` | `3 + (2−1−0)·2/3 = 11/3` |

Numerators `1, 2, 2, 4` → `min_hop = 4`; per call: `4/1, 4/2, 4/(2/3), 4/(4/3) = 4, 2, 6, 3`.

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

With `hop=6` (not a multiple of 4):

```
UserWarning: hop=6 is not a multiple of the minimal hop 4: per-call shapes will not be constant
hop 6 min_hop 4 out/call [Fraction(6, 1), Fraction(3, 1), Fraction(9, 1), Fraction(9, 2)]
```

`body_2` would emit "4.5 frames per call": alternately 4 and 5.

### 3.3 Upsample, crops, and `T_max`

`Conv1d(k3, s3) → Upsample(3) → Conv1d(k2) → [..., 2:] → [..., :-1]`:

```
x          pointwise S=1    a=0     b=0     rf=1.0 look=0.0
c          window    S=3    a=0     b=2     rf=3.0 look=2.0
u          upsample  S=1    a=-2    b=2     rf=5.0 look=2.0
d          window    S=1    a=-2    b=3     rf=6.0 look=3.0
getitem    crop_head S=1    a=0     b=5     rf=6.0 look=5.0
getitem_1  crop_tail S=1    a=0     b=5     rf=6.0 look=5.0
```

`u`: `S = 3/3 = 1`, `a = 0 − (2/3)·3 = −2`. `getitem` (crop 2): both offsets `+2·1`. The tail crop changes
nothing. And two `T_max` values: the two-conv toy of ch01 (`span = b − a = 4`, `hop = 1`) gives
`max(4, 8 + 2, 64) = 64`; `Conv1d(1, 1, 65, padding=32, stride=3)` (`b − a = 64`, `hop = 3`) gives
`max(12, 128 + 6, 64) = 134`, rounded up to the multiple of 3: **135**.

## 4. Exercises

**E1.** Hand-compute `(S, a, b)` of every node of `ConstantPad1d((4, 0)) → Conv1d(2, 2, 5) → AvgPool1d(3, stride=2, padding=1)`
(the `asym_pad` model of `tests/test_analysis.py:135`), then run `analyze`.

<details><summary>Answer</summary>

Pad is a `WINDOW` with `k_eff = s = 1, pl = 4, pr = 0`: `S = 1, a = 0 − 4 = −4, b = 0 + (1−1−4) = −4`
(a pure delay of 4 frames). Conv `k5 p0`: `S = 1, a = −4, b = −4 + 4 = 0`. AvgPool `k3 s2 pl1`:
`S = 2, a = −4 − 1 = −5, b = 0 + (3−1−1)·1 = 1`. Output: `rf = 7`, lookahead 1, `min_hop = 2`. `analyze`
prints `body_2 window S=2 a=-5 b=1 rf=7.0 look=1.0`.
</details>

**E2.** In the fractional chain, `body_1`'s reported interval for output `j = 1` is
`[1·2/3 − 4/3, 1·2/3 + 3] = [−2/3, 11/3]`, i.e. input frames 0…3. Use autograd to find the *actual* input
frames output 1 depends on, and explain the difference (`tests/test_analysis.py:173-174`).

<details><summary>Answer</summary>

Autograd gives `{0, 1, 2, 3}` for outputs 0, 1, 2 and `{2, 3, 4, 5}` for output 3. Here the interval happens to
be exact for `j = 1`, but the rule is only a superset in general: a transposed conv output reads the *integer*
`i` inside a real interval of width `(k_eff − 1)/s`, and different `j` in the same stride cell read the same
`i`, so the per-`j` bound `[j·S + a, j·S + b]` cannot be tight for all `j` at once. That is why the empirical
test asserts `d <= expected` for `convT` / `upsample` and equality only for integer-stride models.
</details>

**E3.** Why does `analyze` round `T_max` *up* to a multiple of `hop` (`analysis.py:330`) rather than simply
taking a large constant?

<details><summary>Answer</summary>

`T_steady = T_max` is where pass 2 reads every state's `steady_frames`. Steady state is only guaranteed at
multiples of the hop (README: state sizes are constant after warm-up at multiples of `min_hop`, and periodic
otherwise); reading at a non-multiple could report a mid-cycle size. The formula also scales with `rf` and
`hop`, so a network with a 1000-frame receptive field is simulated long enough to finish its warm-up.
</details>

**E4.** Add a second output to the CRNN — return `(self.fc(y), y_pool)` where `y_pool = self.pool(...)`. What
do `Analysis.S_out`, `.lookahead` and `.receptive_field` report, and why is that a limitation?

<details><summary>Answer</summary>

They read `output_infos[0]` only (`analysis.py:43-53`): the first time-bearing output, `fc`, so `S_out = 4`,
lookahead 6, `rf = inf`. The `pool` output (`rf = 11`) is only visible through its own `NodeInfo` row. The
simulation horizon (`:326-329`) is unaffected: it spans every node, not just the outputs, so it already covers
`pool`.
</details>

## Next

[Chapter 11 — Analysis pass 2: frame counts and state sizes](ch11_analysis_counts_and_states.md): with `S, a, b`
and `T_max` in hand, `_pass_counts` simulates `N(T)` per node and derives every `StateSpec`.
