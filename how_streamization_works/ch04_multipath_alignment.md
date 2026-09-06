# Chapter 4 — Multi-path networks and branch alignment

[← Table of contents](table_of_content.md) · 中文版：[ch04_multipath_alignment_zh.md](ch04_multipath_alignment_zh.md) · Next: [Chapter 5 — Fractional frame rates and the minimal hop](ch05_fractional_rates_and_min_hop.md)

## Goal

* Know Distill's alignment criterion for multi-path networks (Eqs. 11-12: equal effective stride, equal centre)
  and why `rf = max over paths` only makes sense when it holds.
* See how this repo handles a merge node: `SYNC` classification (`registry._elementwise`), the `AlignmentError`
  on unequal `S`, `a = min / b = max`, per-branch delay lines derived from the frame-count simulation, and the
  `MISALIGNED` flag in the report.
* Work two examples by hand: the README's misaligned network, and the CRNN's residual `add` (aligned, but still
  needing a 1-frame delay line).

Prerequisites: [Chapter 3](ch03_receptive_field_single_path.md).

## 1. Concept

### 1.1 Distill: when can two paths be combined?

In a DAG a node may have several inputs (residual add, concatenation, gating). The article's algorithm walks
the graph in **reverse topological order**, so that when it reaches a merge every path from the output down
to that node has already been processed, and each path `i` carries its own `S^{(i)}`, `P^{(i)}`, `r^{(i)}`.
For the merge to be meaningful, for every layer and every pair of paths `i, j`:

```
Eq.(11)   S^{(i)} = S^{(j)}                                            (same effective stride)
Eq.(12)   −P^{(i)} + (r^{(i)} − 1)/2  =  −P^{(j)} + (r^{(j)} − 1)/2     (same receptive-field centre)
```

Eq.(12) is Eq.(10) with the `u_L·S_0` term dropped (it is common to both paths once Eq.(11) holds). When both
hold, the receptive field of the merged node is the **largest** over the paths, `r = max_i r^{(i)}`, and the
effective padding is the one belonging to that largest path; the intervals are nested around one centre.

Why does it matter? If Eq.(11) fails, output element `j` of one branch corresponds to input position `j·S1`
and of the other to `j·S2`: the elementwise combination mixes features of different input positions, and the
mixing *drifts* with `j`. If Eq.(12) fails (e.g. asymmetric padding on one branch only), the two windows are
offset by a constant: the combined receptive field is still an interval, but it is not centred on the anchor,
and the "true" dependence is no longer shift-invariant in the simple sense — element `j` of the sum sees
`[j·S − P1, ...]` from one branch and a shifted window from the other. The article recommends checking both
conditions and reports "rf = max" only for aligned networks.

### 1.2 This repo: `SYNC` nodes

The repo does the same bookkeeping *forward* with `(S, a, b)` (chapter 3), so at a merge node each input
already carries its own triple:

* **Eq.(11)** becomes: all time-bearing inputs must have the same `S`; otherwise `AlignmentError`. In practice
  this error is almost unreachable, because two branches with different `S` produce *different lengths* for
  the same input and the offline model itself fails in `ShapeProp` (chapter 8) — unless something
  length-dependent (adaptive pooling, a data-dependent slice) hides it, and those ops are rejected by the
  registry. The check in `_pass_rf` is the last line of defence.
* **Eq.(12)** becomes: the centres `(a_i + b_i)/2` should be equal. If not, the offline model is still a
  perfectly well-defined function, so the repo does **not** reject it; it *flags* the node `MISALIGNED` in the
  report. In both cases the merged offsets are `a = min_i a_i`, `b = max_i b_i` — the union interval — which
  reduces to Distill's `rf = max` when the centres coincide.

### 1.3 Delay lines

Streaming adds a second problem that the offline arithmetic does not have. Two branches with different
lookahead (`b`) emit their frames at different *times*: after `T` input frames, branch `i` has emitted
`N_i(T)` frames (chapter 6). The merge can only combine frame `j` once **every** branch has produced it, so it
emits `N(T) = min_i N_i(T)` frames and each branch keeps its surplus `N_i(T) − N(T)` in a small FIFO — the
**delay line** (`sync` state). The delay is measured in frames *of that branch*, and it exists whenever the
`b`s differ — even when the centres are equal (the CRNN `add`: `[-4, 4]` vs `[-2, 2]`, both centred at 0, still
needs a 1-frame delay on the shorter branch). Misalignment and delay are therefore different things: the flag is
about the *offline* receptive field, the delay line about *streaming order*.

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| `SYNC` vs `POINTWISE` | `streamization/registry.py:142-170` `_elementwise` | `SYNC` iff > 1 distinct time-bearing input |
| right-aligned time axis | `registry.py:151-154` | every input's time dim must sit at the same position from the right |
| broadcast constants | `registry.py:156-163` | a tensor without time axis must be size 1 along time |
| Eq.(11): equal `S` | `streamization/analysis.py:123-126` | `AlignmentError` |
| union interval | `streamization/analysis.py:127-129` | `a = min`, `b = max` |
| centres and flag | `streamization/analysis.py:55-71` `sync_details` | `centre = (a + b)/2`, `misaligned = len(centres) > 1`, `centre_spread` |
| frame counts and surplus | `streamization/analysis.py:207-216` | `N = min`, one `sync` state per branch with surplus > 0 |
| elided when not needed | `streamization/builder.py:262` | `needs_sync == False` → plain `emit_copy` |
| delay-line graph code | `streamization/builder.py:329-352` `emit_sync` | `cat(state, x)`, `min` of lengths, `narrow` |
| report line | `streamization/report.py:200-208` | `-> aligned` / `-> MISALIGNED centres (spread ...)` |
| `AlignmentError` | `streamization/errors.py:27-33` | "inputs have incompatible frame rates" |
| tests | `tests/test_sync.py:9-19, 22-32`, `tests/test_analysis.py:49-65, 77-112`, `tests/test_report.py:54-75` | |
| zoo models | `model_zoo/residual.py:9-28` `ResBlock` (causal vs centred), `:75-86` strided branches | |

Classification — the number of *distinct* time-bearing inputs decides the kind:

```python
# streamization/registry.py:142-170 (abridged)
def _elementwise(ctx, tensors=None, check_align=True):
    ta = ctx.time_args() if tensors is None else ...
    if not ta:
        return _const(ctx)
    out_t, out_rank = ctx.out_time_dim, ctx.out_rank
    for a, t in ta:                                   # every time-bearing input must sit at the same
        r = _tensor_rank(ctx.in_shape(a))             # right-aligned position
        if check_align and r - t != out_rank - out_t:
            raise AxisTrackingError(ctx.name, f"input '{a.name}' time axis misaligned with output")
    ...                                               # non-time inputs must broadcast (size 1) along time
    names = {a.name for a, _ in ta}
    kind = Kind.SYNC if len(names) > 1 else Kind.POINTWISE
    spec = TemporalSpec(kind, time_dim=ta[0][1], out_time_dim=out_t)
```

The receptive-field rule (Eq. 11 as an error, union interval otherwise):

```python
# streamization/analysis.py:123-129
if k is Kind.SYNC:
    for other, _ in ins[1:]:
        if other.S != S:
            raise AlignmentError(node.name, f"inputs have different frame rates ({src.name}: S={S}, {other.name}: S={other.S})")
    a = min(i.a for i, _ in ins)
    b = max(i.b for i, _ in ins)
    info.S, info.a, info.b = S, a, b
```

The frame-count rule and the delay-line states (`surplus` is an array over `T = 0..T_max`):

```python
# streamization/analysis.py:207-216
elif k is Kind.SYNC:
    N = np.minimum.reduce([i.counts for i, _ in ins])
    info.counts = N
    for i, t in ins:
        surplus = i.counts - N
        info.sync_surplus[i.name] = surplus
        if surplus.max() > 0:
            info.needs_sync = True
            states.append(_mk_state(sname("sync", f"_{i.name}"), node.name, "sync", i.shape, t, i.batch_dim, i.dtype,
                                    surplus, 0, 0.0, T_steady, _frame_numel(i.shape, t)))
```

Centres and the flag (Eq. 12):

```python
# streamization/analysis.py:62-70
for src, surplus in info.sync_surplus.items():
    i = self.infos[src]
    centre = None if i.a == NEG_INF else (i.a + i.b) / 2
    branches.append({"input": src, "a": i.a, "b": i.b, "centre": centre,
                     "delay_steady": int(surplus[self.T_max]), "delay_max": int(surplus.max())})
centres = {b["centre"] for b in branches if b["centre"] is not None}
out.append({"node": name, "S": info.S, "branches": branches, "misaligned": len(centres) > 1,
            "centre_spread": (max(centres) - min(centres)) if centres else Fraction(0)})
```

And the generated code: prepend each branch's delay line, cut every branch to the shortest length `m`, keep the
rest as the new delay line:

```python
# streamization/builder.py:340-352
    buf = self.cat([self.state_in[st.name], x], t) if st is not None else x
    bufs.append((st, a, t, buf, self.size(buf, t)))
m = None
for _, _, _, _, L in bufs:
    m = L if m is None else self.min_(m, L)
for st, a, t, buf, L in bufs:
    local[a] = self.narrow(buf, t, 0, m)
    if st is not None:
        self.state_out[st.name] = self.narrow(buf, t, m, self.sub(L, m))
self.env[n] = self._copy_with(n, local)
```

## 3. Worked example

### 3.1 The README's misaligned network

```python
import warnings; warnings.simplefilter("ignore")
import torch, torch.nn as nn, torch.nn.functional as F
from streamization import streamize
torch.manual_seed(0)
class Mis(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Conv1d(2, 2, 3); self.b = nn.Conv1d(2, 2, 3, padding=1)
    def forward(self, x):
        return torch.relu(self.a(F.pad(x, (0, 2)))) + torch.relu(self.b(x)) + x
m = Mis().eval(); x = torch.randn(1, 2, 32)
res = streamize(m, x); print(res.analysis)
```

```
node   kind      k s pl pr S rate a  b rf lookahead in/call out/call state_frames keeping_bytes live_bytes
x      pointwise - - -  -  1 1    0  0 1  0         1       1        0            0             -
pad    window    1 1 0  2  1 1    0  0 1  0         1       1        fixed        0             112
a      window    3 1 0  0  1 1    0  2 3  2         1       1        2            16            128
relu   pointwise - - -  -  1 1    0  2 3  2         1       1        0            0             112
b      window    3 1 1  1  1 1    -1 1 3  1         1       1        2            16            136
relu_1 pointwise - - -  -  1 1    -1 1 3  1         1       1        0            0             120
add    sync      - - -  -  1 1    -1 2 4  2         1       1        1            8             128
add_1  sync      - - -  -  1 1    -1 2 4  2         1       1        2            16            128

min hop = 1 frames, hop = 1; S_out = 1; receptive field = 4 input frames; lookahead = 2 input frames
keeping buffer = 56 bytes (steady), 56 bytes (max during warm-up)
working buffer = 136 bytes (peak at node 'b__stream')

branch alignment (multi-input nodes; offsets in net-input frames, delay in frames of that branch):
  add: relu [0, 2] centre=1 delay=0 | relu_1 [-1, 1] centre=0 delay=1  -> MISALIGNED centres (spread 1; re-aligned by delay lines)
  add_1: add [-1, 2] centre=1/2 delay=0 | x [0, 0] centre=0 delay=2  -> MISALIGNED centres (spread 1/2; re-aligned by delay lines)
```

By hand. Branch 1: `F.pad(x, (0, 2))` is a window `(k1, s1, pl0, pr2)` — `S=1, a=0, b=0` (the right padding
only matters for `flush`); `a = Conv1d(k3)` with no padding: `a = 0, b = 0 + (3 − 1 − 0) = 2`. Branch 2:
`b = Conv1d(k3, p1)`: `a = −1, b = 1`. At `add`: same `S = 1` (Eq. 11 holds), centres `(0+2)/2 = 1` vs
`(−1+1)/2 = 0` (Eq. 12 fails, spread 1) → `MISALIGNED`; union `a = min(0, −1) = −1`, `b = max(2, 1) = 2`,
`rf = 4` (Distill's `rf = max = 3` would be wrong here: the union of two 3-frame windows offset by one is 4
frames). At `add_1`: `[−1, 2]` (centre `1/2`) meets `x` `[0, 0]` (centre 0) → misaligned again, spread `1/2`;
`rf` stays 4, lookahead 2. `tests/test_report.py:54-75` asserts exactly these centres, delays and spreads.

The delay lines come from the frame counts (`sync_surplus`, arrays over `T`):

```python
an = res.analysis.analysis
print({k: v[:9].tolist() for k, v in an.infos["add"].sync_surplus.items()})
print({k: v[:9].tolist() for k, v in an.infos["add_1"].sync_surplus.items()})
```

```
{'relu': [0, 0, 0, 0, 0, 0, 0, 0, 0], 'relu_1': [0, 0, 1, 1, 1, 1, 1, 1, 1]}
{'add':  [0, 0, 0, 0, 0, 0, 0, 0, 0], 'x':     [0, 1, 2, 2, 2, 2, 2, 2, 2]}
```

`relu` has lookahead 2, so after `T` frames it has emitted `T − 2`; `relu_1` (lookahead 1) has emitted
`T − 1`: one frame ahead, held in `s3_add_sync_relu_1` (steady 1). `x` has emitted all `T`; `add` only
`T − 2`, so `x` is 2 frames ahead: `s4_add_1_sync_x` (steady 2). Feeding one frame at a time shows the delay
lines fill during the first two calls and then stay constant:

```python
run = res.runner()
for i in range(4):
    y = run.feed(x[..., i:i+1]); print(y.shape[-1], [tuple(s.shape) for s in run.states])
```

```
0 [(1, 2, 0), (1, 2, 1), (1, 2, 2), (1, 2, 0), (1, 2, 1)]
0 [(1, 2, 0), (1, 2, 2), (1, 2, 2), (1, 2, 1), (1, 2, 2)]
1 [(1, 2, 0), (1, 2, 2), (1, 2, 2), (1, 2, 1), (1, 2, 2)]
1 [(1, 2, 0), (1, 2, 2), (1, 2, 2), (1, 2, 1), (1, 2, 2)]
```

(states in order `pad_fifo, a_fifo, b_fifo, add_sync_relu_1, add_1_sync_x`). The result stays exact — the
misalignment is a property of the *offline* model, which the streaming graph reproduces faithfully.

What "misaligned" means for the receptive field: take the same two convs without the ReLUs
(`self.a(F.pad(x, (0, 2))) + self.b(x) + x`) and ask autograd which input frames each output frame reads:

```python
import sys; sys.path.insert(0, "tests")
from test_analysis import empirical_dependencies
deps = empirical_dependencies(m2, x, 2, 2)          # m2: Mis without torch.relu, same weights
print([(j, sorted(deps[j])) for j in range(5)])
```

```
[(0, [0, 1, 2]), (1, [0, 1, 2, 3]), (2, [1, 2, 3, 4]), (3, [2, 3, 4, 5]), (4, [3, 4, 5, 6])]
```

Per branch, output `j` of the padded branch reads `[j, j + 2]` (centre `j + 1`) and the symmetric branch
`[j − 1, j + 1]` (centre `j`): two 3-frame windows offset by one, whose union `[j − 1, j + 2]` is 4 frames —
the `rf = 4` of the report, *not* Distill's `max(3, 3) = 3`. That is the practical content of Eq.(12): when the
centres differ, "rf = max" under-counts and the merged window is no longer centred on the anchor. (With the
ReLUs in place autograd reports fewer frames for this particular input — the padded branch happens to be
clipped to 0 at the start of the sequence — which is why `tests/test_analysis.py:179` only asserts
`d <= expected` and checks tightness on gate-free models.)

### 3.2 The CRNN `add`: aligned, yet delayed

`examples/output/crnn/report.txt:20`:

```
  add: relu_1 [-4, 4] centre=0 delay=0 | relu [-2, 2] centre=0 delay=1  -> aligned
```

Both branches have `S = 2` and centre 0 (Eqs. 11 and 12 hold), so the union `[-4, 4]` is Distill's
`rf = max(9, 5) = 9`. But `relu` (lookahead 2) emits a frame *earlier* than `relu_1` (lookahead 4):

```
T           0 1 2 3 4 5 6 7 8 9 10 11 12
N_relu      0 0 0 1 1 2 2 3 3 4 4  5  5
N_relu_1    0 0 0 0 0 1 1 2 2 3 3  4  4
surplus     0 0 0 1 1 1 1 1 1 1 1  1  1
```

so `s2_add_sync_relu` holds 1 frame of `relu` (8 channels, `(B, 8, T)` → 32 bytes) from `T = 3` on — the
`state_frames = 1, keeping_bytes = 32` of the `add` row. The generated code (`report.txt:62-70`) is the
`emit_sync` pattern: `cat_2 = cat([s2_add_sync_relu, relu])`, `min_1 = min(size_2, size_3)`, two `narrow`s, and
`narrow_6` (the surplus) returned as the new state.

### 3.3 Different `S`: caught before analysis

```python
class Bad(nn.Module):
    def __init__(self):
        super().__init__(); self.c = nn.Conv1d(2, 2, 1, stride=2); self.u = nn.Upsample(scale_factor=2)
    def forward(self, x): return torch.cat([self.c(x), self.u(x)], 1)
try: streamize(Bad().eval(), torch.randn(1, 2, 40))
except Exception as e: print(type(e).__name__, e)
```

```
AxisTrackingError node 'cat': fails when the example input is run (RuntimeError: Sizes of tensors must match except in dimension 1. Expected size 20 but got size 80 for tensor number 1 in the list.)
```

`S = 2` on one branch and `S = 1/2` on the other means lengths 20 vs 80: the offline model cannot even run, and
`ShapeProp` reports it as an `AxisTrackingError` naming `cat`. When the strides agree (`Conv1d(k2, s2)` +
`AvgPool1d(2)`, `tests/test_analysis.py:89-99`) the merge has `S = 2` and, because both branches have
`b = 1`, needs no delay line at all; likewise two `Conv1d(k3, p1)` branches (`tests/test_sync.py:22-32`)
produce a `sync_details` entry with both delays 0 and no `sync` state — the builder emits a plain `add`.

## 4. Exercises

**E1.** `model_zoo/residual.py:9-18` `ResBlock(c, k, causal)` pads `(k − 1, 0)` when causal and
`(k//2, k − 1 − k//2)` otherwise, then adds the input. For `k = 4`, non-causal, compute both branches'
`[a, b]`, the centre spread, and the delay line. Is the node flagged?

<details><summary>Answer</summary>

Padding `(2, 1)`: conv branch `a = −2`, `b = 0 + (4 − 1 − 2) = 1`, centre `−1/2`; identity branch `[0, 0]`,
centre 0. Spread `1/2` → flagged `MISALIGNED` (an even kernel can never be centred). The identity branch is
1 frame ahead (`b = 0` vs `1`): a 1-frame `sync` state on it. Running `residual_causal_and_noncausal`
(`model_zoo/residual.py:26-28`, blocks `k3 causal → k4 → k7 causal`) prints three flagged merges:
`add` (spread 1, delay 0), `add_1` (the `k4` block: `add [-2, 0] centre=-1 delay=1 | relu_1 [-4, 1]
centre=-3/2`, spread `1/2`) and `add_2` (spread 3, delay 0). Only the `k4` block needs a delay line
(`s4_add_1_sync_add`, 1 frame): the causal blocks have `b = 0` on both branches, so they are misaligned in
centre (`−(k−1)/2` vs 0) but never in *time*.
</details>

**E2.** Why does the report compute the centre as `(a + b)/2` rather than Distill's `−P + (r − 1)/2`?

<details><summary>Answer</summary>

They are equal: `−P = a` and `r = b − a + 1`, so `−P + (r − 1)/2 = a + (b − a)/2 = (a + b)/2`. The repo form
also works for the merged node itself (union interval) and stays a `Fraction` on fractional-rate paths.
</details>

**E3.** In the misaligned example, `add_1` shows `x` with `delay=2`. Predict the delays if you swap the operand
order to `x + relu(...) + relu(...)`, and check.

<details><summary>Answer</summary>

Delays depend only on lookahead differences, not on operand order: the first `add` (`x + relu`) gets
`x` delay 2, `relu` delay 0; the second (`add + relu_1`) gets `relu_1` (lookahead 1) delay 1. The report prints
`add: x [0, 0] centre=0 delay=2 | relu [0, 2] centre=1 delay=0` and `add_1: add [0, 2] centre=1 delay=0 |
relu_1 [-1, 1] centre=0 delay=1`; the states are `s2_add_sync_x` (2 frames) and `s4_add_1_sync_relu_1`
(1 frame) — the same 3 frames of delay, now attached to different nodes. Both nodes are still flagged.
</details>

**E4.** `tests/test_sync.py:61-70` adds `(B, C, T) * (B, 1, T) + (T,)`. Which check in `_elementwise` makes a
`(T,)` tensor acceptable, and what would `x + y[0][:, None]` (time not right-aligned) raise?

<details><summary>Answer</summary>

`registry.py:151-154`: for each time-bearing input the distance of its time dim from the *right* must equal
the output's (`r − t == out_rank − out_t`); `(T,)` has `r − t = 1`, like `(B, C, T)`. Moving time away from the
right-aligned slot raises `AxisTrackingError("... time axis misaligned with output")` — a *layout* misalignment,
unrelated to the receptive-field one.
</details>

## Next

[Chapter 5 — Fractional frame rates and the minimal hop](ch05_fractional_rates_and_min_hop.md): transposed
convolutions and upsampling make `S` a fraction; what that does to `a, b`, the hop, and the receptive-field bounds.
