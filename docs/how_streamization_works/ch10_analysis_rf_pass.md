# Chapter 10 — Analysis pass 1: `S`, `a`, `b` and the minimal hop

[← Table of contents](table_of_content.md) · 中文版：[ch10_analysis_rf_pass_zh.md](ch10_analysis_rf_pass_zh.md) · Next: [Chapter 11 — Analysis pass 2](ch11_analysis_counts_and_states.md)

## Goal

* See how `analyze()` (`analysis.py:351-415`) strings the rules of the earlier chapters together: resolve an RNN's `h0`, compute every node's `S, a, b` with pass 1 (`_pass_rf`), compute the minimal hop, choose the simulation length `T_max`, hand over to pass 2 (ch11), and finally fill in the per-call frame counts.
* Read `_pass_rf` line by line: how it picks inputs, how it skips nodes without a time axis, and how it checks frame rates at a `SYNC`. The per-`Kind` formulas were derived in ch03, ch04 and ch05; here we only collect them.
* Understand the `T_max` formula: why it takes the span of every node, why it falls back to `b` downstream of an RNN, and why it is rounded up to a multiple of `hop`.

Prerequisites: [ch03](ch03_receptive_field_single_path.md) (`S, a, b`, the anchor, the forward rule for windows), [ch04](ch04_multipath_alignment.md) (the union rule of `SYNC`), [ch05](ch05_fractional_rates_and_min_hop.md) (fractional `S`, the rules for transposed conv / upsample / crop / RNN, the minimal hop), [ch06](ch06_exact_fifo_semantics.md) (`N(T)`, warm-up, the steady-state theorem), [ch07](ch07_pipeline_and_data_structures.md) (`NodeInfo`, `TemporalSpec`).

## 1. Concept

### 1.1 What pass 1 does

ch03 gave every time-bearing node three numbers: output frame `j` reads net-input frames `[j·S + a, j·S + b]`. ch03–ch05 derived, for every `Kind`, the rule that turns the input node's `(S, a, b)` into this node's `(S, a, b)`. Pass 1 applies those rules to the whole graph: it visits every node once in topological order (each node after its inputs), reads the inputs' already computed `(S, a, b)`, applies the node's rule, and writes the result into the node's `NodeInfo.S / a / b`. The graph has a single time-bearing input (the placeholder, `S = 1, a = b = 0`), so one forward walk from it computes every node (ch03 §1.6).

Every rule is the same substitution: if this node's output frame `j` reads the input node's frames `lo(j) … hi(j)`, and the input node's frame `i` reads net-input `[i·S + a, i·S + b]`, then output frame `j` reads net-input `[lo(j)·S + a, hi(j)·S + b]`; rewriting that as `j·S' + a'` and `j·S' + b'` gives the new `(S', a', b')`.

### 1.2 The rule per `Kind`

| `Kind` | `lo(j), hi(j)` (frames of the input node) | `S'` | `a'` | `b'` | Derived in |
|---|---|---|---|---|---|
| placeholder | — | `1` | `0` | `0` | ch03 §1.6 |
| `POINTWISE`, `LAYOUT` | `j, j` | `S` | `a` | `b` | ch03 §1.6 |
| `WINDOW` (`k_eff, s, pl`) | `j·s − pl`, `j·s − pl + k_eff − 1` | `S·s` | `a − pl·S` | `b + (k_eff − 1 − pl)·S` | ch03 §1.6 |
| `SYNC` | `j, j` of each input | `S` (all equal) | `min aᵢ` | `max bᵢ` | ch04 §1.2 |
| `CONVT` (`k_eff, s, p`) | `(j + p − k_eff + 1)/s`, `(j + p)/s` | `S/s` | `a + (p − k_eff + 1)/s · S` | `b + p/s · S` | ch05 §1.2 |
| `UPSAMPLE` (`f`) | `(j − f + 1)/f`, `j/f` | `S/f` | `a − (f − 1)/f · S` | `b` | ch05 §1.3 |
| `CROP_HEAD` (`c`) | `j + c`, `j + c` | `S` | `a + c·S` | `b + c·S` | ch05 §1.4 |
| `CROP_TAIL` | `j, j` | `S` | `a` | `b` | ch05 §1.4 |
| `RNN` | all past frames, `j` | `S` | `−inf` | `b` | ch05 §1.5 |
| `CONST`, `output` | no time axis, not computed | | | | |

A few remarks:

* The `S, a, b` on the right-hand sides are the input node's values.
* The `WINDOW` rule contains `pl` but not `pr`: right padding sits after the end of the sequence, only the last few output frames read it, and those frames are produced by `flush` (ch06 §1.4). It does not change which net-input frames any output frame reads (exercise E2).
* Once `a = −inf` appears (an RNN), it stays `−inf` all the way downstream; `b` is always finite, so the lookahead `max(b, 0)` is always finite (ch03 §1.6).

### 1.3 Minimal hop and `T_max`

The **minimal hop** is the result of ch05 §1.6: `min_hop = lcm(numerators of all S)`, the smallest hop for which every node emits a whole number of frames per call. `analyze` computes it right after pass 1; a user `hop` that is not a multiple of it only triggers a warning (§3.2).

**`T_max`** is new in this chapter. Pass 2 (ch11) simulates `T = 0, 1, …, T_max` one by one, computing every node's `N(T)` and every state's frame count, and reads the steady-state size of each state at `T_steady = T_max` (ch06 §1.2). So `T_max` must satisfy two things:

1. **Warm-up is over.** ch06 §1.3: the network must see `b` frames before its first output, and the FIFOs and delay lines need about the extent of the windows to grow to their steady size. `analyze` estimates this with each node's **span**: `span = b − a`, or `b` when `a = −inf` (downstream of an RNN). It takes the maximum over all nodes rather than only the output node, because an intermediate node can reach further: CRNN's output is after the GRU and its span is only `b = 6`, while `pool` before the GRU has span `6 − (−4) = 10`.
2. **Read at a multiple of `hop`.** At the end of every call the number of input frames seen, `T`, is a multiple of `hop`, and the states kept between calls have the sizes at those moments. ch06 §1.6's steady-state theorem guarantees those sizes are constant after warm-up (when `hop` is a multiple of the minimal hop), but at a `T` between two calls they may differ (exercise E3). So `T_max` is rounded up to a multiple of `hop`.

Together:

```
span  = max over all nodes of (b − a); use b for nodes with a = −inf
T_max = max(4·hop, 2·⌈span⌉ + 2·hop, 64), rounded up to a multiple of hop
```

`2·⌈span⌉ + 2·hop` is twice the span plus two hops, to cover point 1; `4·hop` ensures at least four calls are simulated; `64` is a floor so that small models are simulated long enough too. This is a generous estimate, not the exact warm-up length; simulating a few extra frames only costs a little time.

**Why fall back to `b` after an RNN.** An RNN makes `a = −inf`, so the span is infinite and cannot be used as is. If those nodes counted as span 0, nothing after the RNN would lengthen the simulation; yet there can still be structures with a long warm-up after an RNN, for example two branches with very different lookahead meeting at a sum: its delay line (ch04 §1.3) keeps growing until the long branch emits its first frame. That warm-up is governed by `b`, which is always finite, so `b` is used instead (the comment at `analysis.py:383-387`). §3.4 shows the model of `tests/test_rnn.py:71`: with span 0, the reported delay line would be shorter than needed.

## 2. Where it lives in the code

| Concept | Code | Notes |
|---|---|---|
| stage-2 result | `analysis.py:29-80` `Analysis` | `infos, order, input_name, output_node, min_hop, hop, T_max, state_specs, output_infos, example_batch` |
| output summary | `analysis.py:44-54` `S_out`, `lookahead`, `receptive_field` | all read `output_infos[0]` |
| branch-alignment report | `analysis.py:56-72` `sync_details` | ch04 |
| keeping buffer | `analysis.py:74-80` `keeping_bytes_steady/max` | ch06 §1.7 |
| time-bearing inputs | `analysis.py:88-99` `_time_inputs` | deduplicated, argument order; the first is the reference input |
| transposed-conv constants | `analysis.py:102-106` `_convt_consts` | `τ, D, h`, used by pass 2 (ch05, ch11) |
| pass 1 | `analysis.py:109-154` `_pass_rf` | one branch per `Kind` |
| entry point | `analysis.py:351-415` `analyze` | `h0`, pass 1, minimal hop, summary, `T_max`, pass 2, per-call frame counts |
| attribute lookup | `analysis.py:418-421` `getattr_recursive` | `"g.h0"` → tensor |

### 2.1 `_time_inputs`: which inputs matter, and which one is the reference

Pass 1, pass 2 and the per-call frame counts all start by asking which inputs of a node carry time:

```python
# streamization/analysis.py:88-99
def _time_inputs(node: Node, infos: dict) -> list:
    """[(NodeInfo, time_dim)] of time-bearing tensor inputs of `node` (deduplicated, arg order)."""
    from torch.utils._pytree import tree_flatten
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

* `tree_flatten` flattens `node.args` and `node.kwargs` into a list of leaves (the list inside `torch.cat([a, b], 1)` is expanded too), and the nodes are picked out of it.
* An input counts only if it carries time (`out_time_dim` is not `None`) and already has an `S`. Pass 1 goes in topological order, so an input's `S` is always computed first; the ones without `S` are time-less nodes such as `CONST`.
* `seen` removes duplicates: `x * x` or `torch.cat([x, x], 1)` lists `x` once.
* The order is argument order. The first entry `ins[0]` is the **reference input**: single-input kinds use its `(S, a, b)`; `SYNC` compares the other inputs' `S` with it; and the frames a node takes in per call are computed from it (§2.3).

### 2.2 `_pass_rf`

```python
# streamization/analysis.py:109-154
def _pass_rf(node: Node, info: NodeInfo, infos: dict) -> None:
    spec = info.spec
    k = spec.kind
    if k is Kind.CONST or spec.extra.get("output"):
        return
    if spec.extra.get("placeholder"):
        info.S, info.a, info.b = Fraction(1), Fraction(0), Fraction(0)
        return
    ins = _time_inputs(node, infos)
    if not ins:
        return
    if spec.extra.get("outputs") is not None:     # RNN module node: treat like its y output
        pass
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
    else:
        raise UnsupportedOpError(node.name, f"no receptive-field rule for kind {k}")
```

ch03 §2 and ch05 §2 each read some of these branches; here we follow the function as a whole:

* Lines 112-113: `CONST` and `output` nodes have no time axis and return at once, leaving `S, a, b` at `None`. The report lists only nodes with an `S` (`report.py:154-155`), so they never appear in it.
* Lines 114-116: the placeholder is the starting point, `S = 1, a = b = 0`. `Fraction` keeps later fractional `S` exact (ch05 §1.1).
* Lines 117-119: a node without time-bearing inputs also returns. Such a node is normally classified `CONST` already in ch09; this is a safety net.
* Lines 120-121 do nothing (`pass`). The comment says an RNN node's tuple value is "treated like its `y`", and the `RNN` branch below only computes `y`'s `(S, a, b)` anyway, so these two lines have no effect.
* Lines 122-123: take the reference input's `(S, a, b)`.
* Lines 124-130: `SYNC` first checks that all inputs have the same `S`, raising `AlignmentError` otherwise; then it takes the union `[min a, max b]`. `min` with a `−inf` gives `−inf`. In practice branches with different frame rates also have different lengths and usually already fail in ch08's shape runs (ch04 §3.3); this check is a backstop.
* Lines 131-152: a line-by-line translation of the table in §1.2. Every branch that moves `a` is written `... if a != NEG_INF else NEG_INF`, so `−inf` is kept all the way. The last branch (lines 151-152) is shared by `RNN` and `SCAN` (a running sum, ch18 E3): every earlier frame feeds frame `j`, so `a = −inf`, and the lookahead `b` is the input's.
* Lines 153-154: a `Kind` without a rule raises. All eleven `Kind`s are covered (`CONST` is handled at the top), so this is never reached normally.

### 2.3 `analyze`: from pass 1 to the per-call frame counts

```python
# streamization/analysis.py:351-365
def analyze(gm, infos: dict, hop: Optional[int] = None, time_dim: int = -1, int_state: bool = True) -> Analysis:
    order = [n.name for n in gm.graph.nodes]
    nodes = {n.name: n for n in gm.graph.nodes}
    input_name = next(n for n in order if infos[n].spec.extra.get("placeholder"))
    output_node = next(n for n in order if nodes[n].op == "output")

    # resolve RNN constant h0 values
    for name in order:
        spec = infos[name].spec
        if spec.kind is Kind.RNN and spec.extra.get("h0") is not None:
            from torch.utils._pytree import tree_map
            spec.extra["h0_value"] = tree_map(lambda n: getattr_recursive(gm, n.target), spec.extra["h0"])     # live

    for name in order:
        _pass_rf(nodes[name], infos[name], infos)
```

* `order` holds all node names; `gm.graph.nodes` is already in topological order (ch02). `input_name` is the node carrying `extra["placeholder"]` (ch09 §2.10) and `output_node` is the `output` node. The `time_dim` parameter is unused: the time axis was recorded in every node's spec back in ch08.
* Lines 357-362: if an RNN's initial state is an attribute of the model, ch09 §2.7 recorded its `get_attr` node in `extra["h0"]`. Here `getattr_recursive` (`:418-421`, which splits `"g.h0"` at the dots and applies `getattr` level by level) fetches the tensor itself and stores it, not a copy, as `extra["h0_value"]`; `init_state` copies it whenever a stream starts, so an h0 updated after `streamize` is followed. `tree_map` lets an LSTM's `(h0, c0)` be handled in one go.
* Lines 364-365: pass 1.

Lines 367-377 then compute the minimal hop and check `hop`; that code was read in ch05 §2. Next come the output summary and `T_max`:

```python
# streamization/analysis.py:379-394
# output summary
out_infos = []
for info, _ in _time_inputs(nodes[output_node], infos):
    out_infos.append(info)
# How long the frame-count simulation below must run to reach steady state. Downstream of an RNN
# `a` is -inf and the receptive field is unbounded, but what has to saturate is the branch warm-up
# (sync delay lines, FIFO fills), which is governed by the always-finite lookahead `b`; falling back
# to `b` there keeps the horizon finite without truncating the counts. Taken over every node, not
# just the outputs, because `b` shrinks across a window whose left padding exceeds `k_eff - 1`.
spans = [float(i.b - i.a) if i.a != NEG_INF else float(i.b)
         for i in infos.values() if i.a is not None and i.b is not None]
span = max(spans + [0.0])
T_max = int(max(4 * hop, 2 * math.ceil(span) + 2 * hop, 64))
T_max = ((T_max + hop - 1) // hop) * hop
T_steady = T_max
T = np.arange(T_max + 1, dtype=np.int64)
```

* Lines 380-382: `output_infos` are the time-bearing tensors the graph returns, picked out of the `output` node's arguments with `_time_inputs`. The three summary properties of `Analysis`, `S_out`, `lookahead` and `receptive_field`, read only the first one (`:44-54`, exercise E4).
* Lines 388-392: the span and `T_max` of §1.3. `i.a is not None` excludes nodes without an `S`; `((T_max + hop − 1) // hop) * hop` is integer rounding up.
* Lines 393-394: `T_steady` is `T_max`; `T` is the array `0 … T_max`, with which pass 2 computes the frame counts for all `T` at once (ch06 §2).

Lines 396-402 run pass 2 (ch11). It is handed `batch`, the example input's size along the batch axis (found in ch08; `None` if none was found), so that a state whose batch is merged with another dim -- the `(B·F, T, C)` input of a per-frequency RNN -- records that dim as `'B*F'` rather than `'B'` (`_state_shape`, ch11). Finally:

```python
# streamization/analysis.py:404-415
for name in order:
    info = infos[name]
    if info.S is not None:
        ins = _time_inputs(nodes[name], infos)
        info.in_frames_per_call = (hop / ins[0][0].S) if ins else Fraction(hop)
        info.out_frames_per_call = hop / info.S

for st in states:
    st.example_batch = batch
an = Analysis(infos=infos, order=order, input_name=input_name, output_node=output_node, min_hop=H, hop=hop,
              T_max=T_max, state_specs=states, output_infos=out_infos, example_batch=batch)
return an
```

* Lines 404-409: every node with an `S` gets its per-call frame counts. One call feeds `hop` net-input frames, and a node with cumulative stride `S` emits `hop / S` frames (ch05 §1.6); it takes in the `hop / S_in` frames its reference input emits; the placeholder has no input and takes in `hop`. These are the per-call counts in steady state; when `hop` is not a multiple of the minimal hop they may be fractional (§3.2).
* Lines 411-412: that `batch` is copied into every `StateSpec` as `example_batch`: a state's shape records its batch dim as `'B'` (or `'B*k'`, k rows per batch item; ch07 §1.3), and this number is substituted when bytes are computed (`temporal.py:92-93`).
* Lines 413-415: everything is packed into an `Analysis` (`:29-42`). `H` is the minimal hop, `hop` the hop actually used.

## 3. Worked examples

The snippets below run in order in one Python session (from the repo root).

### 3.1 CRNN

```python
import sys, math, warnings
sys.path.insert(0, "tests"); sys.path.insert(0, "examples")
import numpy as np
import torch, torch.nn as nn
from streamization.analysis import analyze
from helpers import classify
from crnn import CRNN

class Seq(nn.Module):                 # same as tests/test_analysis.py:20-26
    def __init__(self, *mods):
        super().__init__()
        self.body = nn.Sequential(*mods)
    def forward(self, x):
        return self.body(x)

def table(an):                        # one row per node with an S, then a summary line
    for n in an.order:
        i = an.infos[n]
        if i.S is None:
            continue
        print(f"{n:10s} {i.spec.kind.value:9s} S={str(i.S):4s} a={str(i.a):5s} b={str(i.b):5s} rf={i.rf} look={i.lookahead} "
              f"in/call={i.in_frames_per_call} out/call={i.out_frames_per_call}")
    print("min_hop", an.min_hop, "hop", an.hop, "T_max", an.T_max, "S_out", an.S_out, "rf", an.receptive_field, "look", an.lookahead)

torch.manual_seed(0)
gm, infos = classify(CRNN().eval(), torch.randn(1, 1, 256))
table(analyze(gm, infos))
```

```
x          pointwise S=1    a=0     b=0     rf=1.0 look=0.0 in/call=4 out/call=4
c1         window    S=2    a=-2    b=2     rf=5.0 look=2.0 in/call=4 out/call=2
relu       pointwise S=2    a=-2    b=2     rf=5.0 look=2.0 in/call=2 out/call=2
c2         window    S=2    a=-4    b=4     rf=9.0 look=4.0 in/call=2 out/call=2
relu_1     pointwise S=2    a=-4    b=4     rf=9.0 look=4.0 in/call=2 out/call=2
add        sync      S=2    a=-4    b=4     rf=9.0 look=4.0 in/call=2 out/call=2
pool       window    S=4    a=-4    b=6     rf=11.0 look=6.0 in/call=2 out/call=1
transpose  layout    S=4    a=-4    b=6     rf=11.0 look=6.0 in/call=1 out/call=1
gru        rnn       S=4    a=-inf  b=6     rf=inf look=6.0 in/call=1 out/call=1
getitem    layout    S=4    a=-inf  b=6     rf=inf look=6.0 in/call=1 out/call=1
fc         pointwise S=4    a=-inf  b=6     rf=inf look=6.0 in/call=1 out/call=1
min_hop 4 hop 4 T_max 64 S_out 4 rf inf look 6.0
```

* The `(S, a, b)` of `c1`, `c2` and `pool` were computed by hand in ch03 §3.1. `relu`, `relu_1`, `transpose`, `getitem` and `fc` copy their input.
* `add` is a `SYNC`: its inputs `relu_1` (`a = −4, b = 4`) and `relu` (`a = −2, b = 2`) both have `S = 2`, and the union is `[−4, 4]`.
* `gru` makes `a = −inf`, `rf = inf`, and leaves `b = 6`.
* Minimal hop: the numerators of `S` are `1, 2, 4` → `lcm = 4`; no `hop` was given, so `hop = 4`. `in/call` and `out/call` are `4 / S_in` and `4 / S`; `pool`, for example, takes `4/2 = 2` frames and emits `4/4 = 1`.
* `T_max`: after the GRU the span falls back to `b = 6`; the largest span is `pool`'s `6 − (−4) = 10`, so `max(4·4, 2·10 + 2·4, 64) = 64`, already a multiple of 4.
* The `S_out`, `rf` and `look` of the last line are the values of the output node `fc`.

### 3.2 Fractional rates and a hop that is not a multiple

ch05 §3.1 worked through this chain by hand (`tests/test_analysis.py:68-74`):

```python
mk = lambda: Seq(nn.Conv1d(2, 2, 4, stride=2), nn.ConvTranspose1d(2, 2, 3, stride=3), nn.Conv1d(2, 2, 2, stride=2)).eval()
gm, infos = classify(mk(), torch.randn(1, 2, 60))
table(analyze(gm, infos))
```

```
x          pointwise S=1    a=0     b=0     rf=1.0 look=0.0 in/call=4 out/call=4
body_0     window    S=2    a=0     b=3     rf=4.0 look=3.0 in/call=4 out/call=2
body_1     convt     S=2/3  a=-4/3  b=3     rf=5.333333333333333 look=3.0 in/call=2 out/call=6
body_2     window    S=4/3  a=-4/3  b=11/3  rf=6.0 look=3.6666666666666665 in/call=6 out/call=3
min_hop 4 hop 4 T_max 64 S_out 4/3 rf 6.0 look 3.6666666666666665
```

Numerators `1, 2, 2, 4` → minimal hop 4, and every per-call count is an integer. Now with `hop=6`:

```python
gm, infos = classify(mk(), torch.randn(1, 2, 60))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    an6 = analyze(gm, infos, hop=6)
print([str(w.message) for w in caught])
table(an6)
print(np.diff(an6.infos["body_2"].counts[::6]).tolist())
```

```
['hop=6 is not a multiple of the minimal hop 4: per-call shapes will not be constant']
x          pointwise S=1    a=0     b=0     rf=1.0 look=0.0 in/call=6 out/call=6
body_0     window    S=2    a=0     b=3     rf=4.0 look=3.0 in/call=6 out/call=3
body_1     convt     S=2/3  a=-4/3  b=3     rf=5.333333333333333 look=3.0 in/call=3 out/call=9
body_2     window    S=4/3  a=-4/3  b=11/3  rf=6.0 look=3.6666666666666665 in/call=9 out/call=9/2
min_hop 4 hop 6 T_max 66 S_out 4/3 rf 6.0 look 3.6666666666666665
[3, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5]
```

On average `body_2` emits `6 / (4/3) = 9/2` frames per call. The last line is the difference of pass 2's `N(T)` at `T = 0, 6, 12, …`, i.e. the frames actually emitted per call: the first call is still in warm-up and emits 3, after which 4 and 5 alternate — the "periodically varying shapes" of ch06 §1.6. `T_max` is 66 rather than 64 because it is rounded to a multiple of 6 (§3.3).

### 3.3 A few `T_max` examples

Print the span and the value before rounding, using the same expressions as `analyze`:

```python
def horizon(an):
    spans = [float(i.b - i.a) if i.a != float("-inf") else float(i.b) for i in an.infos.values() if i.a is not None]
    span = max(spans + [0.0])
    raw = int(max(4 * an.hop, 2 * math.ceil(span) + 2 * an.hop, 64))
    print(f"span={span} hop={an.hop} raw={raw} T_max={an.T_max}")

gm, infos = classify(nn.Sequential(nn.Conv1d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv1d(4, 1, 3, padding=1)).eval(), torch.randn(1, 1, 20))
horizon(analyze(gm, infos))
gm, infos = classify(Seq(nn.Conv1d(1, 1, 65, padding=32, stride=3)), torch.randn(1, 1, 300))
horizon(analyze(gm, infos))
horizon(an6)
```

```
span=4.0 hop=1 raw=64 T_max=64
span=64.0 hop=3 raw=134 T_max=135
span=5.0 hop=6 raw=64 T_max=66
```

* ch01's small two-conv model: span `2 − (−2) = 4`, and `max(4, 8 + 2, 64)` lands on the floor 64.
* `Conv1d(k=65, p=32, s=3)`: span `32 − (−32) = 64`, and `2·64 + 2·3 = 134` exceeds the floor; 134 is not a multiple of 3, so it is rounded up to 135.
* The `hop=6` run of §3.2: the span is `body_2`'s `11/3 − (−4/3) = 5`, the value before rounding is 64, rounded up to the multiple of 6 that is 66.

### 3.4 The horizon downstream of an RNN

The model of `tests/test_rnn.py:71`: after a GRU, two conv branches, one with 100 frames of lookahead and one with 1, added together.

```python
class RnnBranches(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.GRU(4, 4, batch_first=True)
        self.big = nn.Conv1d(4, 4, 201, padding=100)     # lookahead 100
        self.small = nn.Conv1d(4, 4, 3, padding=1)       # lookahead 1
    def forward(self, x):                                # (B, 4, T)
        h, _ = self.rnn(x.transpose(1, 2))
        h = h.transpose(1, 2)
        return self.big(h) + self.small(h)

torch.manual_seed(0)
gm, infos = classify(RnnBranches().eval(), torch.randn(1, 4, 600))
anr = analyze(gm, infos)
for n in ("big", "small", "add"):
    i = anr.infos[n]
    print(n, i.spec.kind.value, i.a, i.b)
horizon(anr)
print([(s.name, s.role, s.steady_frames) for s in anr.state_specs])
print(anr.infos["add"].sync_surplus["small"][64])
```

```
big window -inf 100
small window -inf 1
add sync -inf 100
span=100.0 hop=1 raw=202 T_max=202
[('s0_rnn_h', 'h', 0), ('s1_big_fifo', 'fifo', 200), ('s2_small_fifo', 'fifo', 2), ('s3_add_sync_small', 'sync', 99)]
63
```

After the GRU every node has `a = −inf` and the span falls back to `b`: `big` has `0 + (201 − 1 − 100) = 100`, so `T_max = 2·100 + 2 = 202`. `add` must keep a 99-frame delay line for the `small` branch (`100 − 1`, ch04 §1.3), and that delay line only stops growing when `big` emits its first frame (at `T = 101`). The last line is the delay line's length at `T = 64`: had the span after the RNN counted as 0, `T_max` would have landed on the floor 64 and the reported delay line would have been only 63 frames, fewer than the 99 that streaming really needs.

## 4. Exercises

**E1.** By hand, compute every node's `(S, a, b)` for `ConstantPad1d((4, 0)) → Conv1d(2, 2, 5) → AvgPool1d(3, stride=2, padding=1)` (the `asym_pad` model at `tests/test_analysis.py:135`), then check with `analyze`.

<details><summary>Answer</summary>

The pad is a `WINDOW` with `k_eff = s = 1, pl = 4, pr = 0`: `S = 1, a = 0 − 4 = −4, b = 0 + (1 − 1 − 4) = −4`, a pure 4-frame delay (`b < 0`, ch03 exercise E3). Conv `k=5 p=0`: `S = 1, a = −4, b = −4 + 4 = 0`. AvgPool `k=3 s=2 pl=1`: `S = 2, a = −4 − 1 = −5, b = 0 + (3 − 1 − 1)·1 = 1`. Output `rf = 1 − (−5) + 1 = 7`, lookahead 1, minimal hop 2.

```python
gm, infos = classify(Seq(nn.ConstantPad1d((4, 0), 0.0), nn.Conv1d(2, 2, 5), nn.AvgPool1d(3, stride=2, padding=1)).eval(), torch.randn(1, 2, 40))
table(analyze(gm, infos))
```

```
x          pointwise S=1    a=0     b=0     rf=1.0 look=0.0 in/call=2 out/call=2
body_0     window    S=1    a=-4    b=-4    rf=1.0 look=0.0 in/call=2 out/call=2
body_1     window    S=1    a=-4    b=0     rf=5.0 look=0.0 in/call=2 out/call=2
body_2     window    S=2    a=-5    b=1     rf=7.0 look=1.0 in/call=2 out/call=1
min_hop 2 hop 2 T_max 64 S_out 2 rf 7.0 look 1.0
```
</details>

**E2.** Move E1's pad to the right: `ConstantPad1d((0, 4)) → Conv1d(2, 2, 5)`. Predict every node's `(S, a, b)`. Why does pass 1's rule not contain `pr`?

<details><summary>Answer</summary>

The pad has `pl = 0`: `a = b = 0`, and `pr = 4` has no effect. Conv: `a = 0`, `b = 0 + (5 − 1 − 0) = 4`, the same as a conv without the pad.

```python
gm, infos = classify(Seq(nn.ConstantPad1d((0, 4), 0.0), nn.Conv1d(2, 2, 5)).eval(), torch.randn(1, 2, 40))
table(analyze(gm, infos))
```

```
x          pointwise S=1    a=0     b=0     rf=1.0 look=0.0 in/call=1 out/call=1
body_0     window    S=1    a=0     b=0     rf=1.0 look=0.0 in/call=1 out/call=1
body_1     window    S=1    a=0     b=4     rf=5.0 look=4.0 in/call=1 out/call=1
min_hop 1 hop 1 T_max 64 S_out 1 rf 5.0 look 4.0
```

`[j·S + a, j·S + b]` describes which *net-input* frames output frame `j` reads. Right padding comes after the end of the sequence and is not net input; it only adds the last few frames of the offline output, and in streaming those frames are computed by `flush` after appending `pr` frames to its own FIFO (ch06 §1.4). So `pr` affects only the output length (ch08's `_check`) and flush, not `a` or `b`.
</details>

**E3.** Why does `analyze` round `T_max` up to a multiple of `hop` (`analysis.py:392`)? Use CRNN's `pool` FIFO to show what happens if the steady size is read at a `T` that is not a multiple of 4.

<details><summary>Answer</summary>

`T_steady = T_max` is where pass 2 reads each state's `steady_frames`, while the states kept between calls have their sizes at `T` that are multiples of `hop`. CRNN's `pool` (`k = 2, s = 2, pl = 0`) has a FIFO of `pl + N_in − s·N` frames (ch06 §1.2), which varies between calls:

```python
gm, infos = classify(CRNN().eval(), torch.randn(1, 1, 256))
an = analyze(gm, infos)
fifo = 0 + an.infos["add"].counts - 2 * an.infos["pool"].counts
print(fifo[58:65].tolist(), an.T_max)
```

```
[1, 0, 0, 1, 1, 0, 0] 64
```

These are the FIFO sizes at `T = 58 … 64`: 1 frame when `T` leaves remainder 1 or 2 modulo 4, and 0 at multiples of 4. At `T_max = 64` it reads 0, the size actually kept at the end of each call. With a `T_max` such as 66, not a multiple of 4, it would read 1 frame and overstate the keeping buffer (ch06 §1.3's `steady = 0`, `max = 1`).
</details>

**E4.** Give CRNN a second output: return `(self.fc(y), p)`, where `p` is `pool`'s output. What do `Analysis.S_out`, `.lookahead` and `.receptive_field` report? Why is that a limitation?

<details><summary>Answer</summary>

```python
class CRNN2(CRNN):
    def forward(self, x):
        y = torch.relu(self.c1(x))
        y = torch.relu(self.c2(y)) + y
        p = self.pool(y)
        y, _ = self.gru(p.transpose(1, 2))
        return self.fc(y), p

gm, infos = classify(CRNN2().eval(), torch.randn(1, 1, 256))
an = analyze(gm, infos)
print([i.name for i in an.output_infos], an.S_out, an.lookahead, an.receptive_field, an.infos["pool"].rf)
```

```
['fc', 'pool'] 4 6.0 inf 11.0
```

The three summary properties read only `output_infos[0]` (`analysis.py:44-54`), the first time-bearing output `fc`. The `rf = 11` of the `pool` output is visible only in its own row; when two outputs differ in lookahead or `S`, the summary reflects only the first. `T_max` is unaffected: it takes the span of every node, which already covers `pool`.
</details>

## Next

[Chapter 11 — Analysis pass 2: frame-count simulation and state sizes](ch11_analysis_counts_and_states.md): with `S, a, b` and `T_max` in hand, `_pass_counts` simulates `N(T)` node by node and derives every `StateSpec`.
