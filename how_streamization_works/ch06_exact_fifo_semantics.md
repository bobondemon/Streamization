# Chapter 6 — Exact FIFO semantics: lookahead, warm-up, flush, steady state

[← Table of contents](table_of_content.md) · 中文版：[ch06_exact_fifo_semantics_zh.md](ch06_exact_fifo_semantics_zh.md) · Next: [Chapter 7 — The pipeline and its data structures](ch07_pipeline_and_data_structures.md)

## Goal

* State the streaming contract of this repo precisely: every temporal node is a FIFO whose initial content is
  its left padding, which emits only fully determined frames.
* Know the emitted-frame count `N(T)` of every `Kind` after `T` net-input frames, and how state sizes
  (init / steady / max) fall out of it.
* Understand lookahead and warm-up, why `flush()` must inject each layer's *own* right padding, why results are
  independent of the chunking, and the steady-state theorem (constant shapes at multiples of `min_hop`).
* Distinguish the **keeping** buffer (carried between calls) from the **working** buffer (peak during one call).

Prerequisites: [Chapter 3](ch03_receptive_field_single_path.md) (`S, a, b`), [Chapter 5](ch05_fractional_rates_and_min_hop.md) (`min_hop`).

## 1. Concept

### 1.1 The contract (README "Semantics")

Every temporal node keeps an **input FIFO** whose initial content is that layer's **left padding** — `pl` frames
of zeros for convs / average pools / `F.pad`, `pl` frames of `−inf` for max-pooling (a zero would be a wrong
maximum for negative inputs). On each call it appends the new frames, emits every output frame that is
**fully determined** by what it has seen, and keeps the remainder. Nothing is ever recomputed and nothing is
ever guessed; that is what makes the stream exact for any chunking.

### 1.2 How many frames has a node emitted? `N(T)`

Let `T` be the number of net-input frames fed so far and `N_in(T)` the frames the node's input has produced.
`_pass_counts` (`analysis.py:189-271`) simulates `N(T)` for `T = 0 .. T_max` as NumPy arrays, one rule per `Kind`:

| kind | `N(T)` | state and its size |
|---|---|---|
| placeholder | `T` | — |
| pointwise / layout | `N_in` | — |
| window `(k, s, pl)` | `max(0, (pl + N_in − k_fwd) // s + 1)`, `k_fwd = max(k_eff, s)` | `fifo`: `pl + N_in − s·N` frames; init `pl` |
| sync | `min_i N_i` | `sync_<branch>`: `N_i − N` frames (chapter 4) |
| convT `(k, s, p, op)` | `N1 = s·N_in`, `N2 = max(0, N1 − p)`, `N = max(0, N2 − h)` | `tail` (fixed `tau`), `drop` (`max(0, p − N1)`, int8), `hold` (`min(N2, h)`) |
| upsample `f` | `f · N_in` | — |
| crop head `c` | `max(0, N_in − c)` | `drop`: `max(0, c − N_in)` |
| crop tail `c` | `max(0, N_in − c)` | `hold`: `min(N_in, c)` |
| rnn | `N_in` | `h` (`c`): fixed hidden state |

The window rule is the offline output-length formula applied to the buffer `pl + N_in` frames long, with
**no right padding** (that is `flush`'s job) and `k_fwd` instead of `k_eff` so that a kernel smaller than its
stride does not consume frames it has not fully seen. For a chain of windows the simulation agrees with the
closed form `N(T) = max(0, ⌊(T − 1 − b) / S⌋ + 1)` (`tests/test_analysis.py:39-46`): output frame `j` exists as
soon as `T − 1 ≥ j·S + b`, i.e. its last input frame has arrived.

A state's size is read from these arrays: `init_frames` is the padding (`pl`, or `p` / `c` for counters),
`steady_frames = frames[T_max]`, `max_frames = frames.max()` (`analysis.py:181-186`). Bytes follow from the
frame numel and dtype (`temporal.py:77-82`).

### 1.3 Lookahead and warm-up

The output node has lookahead `b`: its frame `j` needs input up to `j·S + b`. With `T` frames fed the network
has emitted `⌊(T − 1 − b)/S⌋ + 1` frames — so the first `b` frames of input produce **nothing** (the CRNN's
first 4-frame call emits 0 frames because `b = 6`), and thereafter one frame per `S` inputs. During this
warm-up the FIFOs grow from `init` towards `steady`; some states overshoot (`max > steady`, e.g. the CRNN's
`s3_pool_fifo` holds 1 frame at odd `T` and 0 at even `T`).

`b` is a property of the graph, not of the task: the *real* latency also depends on which time each output frame
is trained to describe. Shifting the training labels by `d` frames gives latency `b − d`, and `d = b` makes the
model causal. [Chapter 19](ch19_lookahead_vs_latency_label_shift.md) works this out.

### 1.4 `flush()`: per-layer right padding

At the end of the stream the last `b` output frames are still missing: the offline model produced them by
reading its **right padding**. `flush_gm` is a second graph in which every window op first appends its own
`pr` padding frames to its buffer and counts with `k_eff` instead of `k_fwd` (`builder.py:364-367`); the
transposed convs release their tails; crops release their `hold`s. It is *not* equivalent to zero-padding the
network input by `lookahead` frames and calling `forward` once more: a deeper layer's padding must be zeros,
but after `conv1 + bias + ReLU` the padded input frames are `relu(bias) ≠ 0`
(`tests/test_window.py:30-38` sets every bias to 1 to catch exactly this). Section 3.2 measures the error.

### 1.5 Chunking independence

Because each node's emission depends only on *how many* frames it has seen, not on how they were delivered,
`torch.cat(outs + [flush])` is the same tensor for every chunking — including empty chunks (`tests/conftest.py:23-29`
feeds random chunk sizes with zeros; `tests/test_rnn.py:35-56` feeds a GRU four empty chunks in a row). Only the
*distribution* of frames over calls changes.

### 1.6 The steady-state theorem

At `T = m·H` (`H = min_hop`) every `N_n(T)` is an affine function of `m` with slope `H / S_n` — integer by the
definition of `H` (chapter 5) — once `T` is past the warm-up. Every state size is a difference of such counts
(`fifo = pl + N_in − s·N`, `sync = N_i − N`, `hold = min(N2, h)`, ...), and the slopes cancel: state sizes are
**constant** after warm-up and every per-call shape is fixed. With a hop that is not a multiple of `H` the
sizes are **periodic** with period `lcm(hop, H) / hop` calls — still exact, only the shapes vary
(`analysis.py:313-315` merely warns). `tests/test_window.py:85-97` asserts the constant shapes.

### 1.7 Keeping vs working buffer

* **keeping buffer** — the bytes carried *between* calls: all `StateSpec`s summed (`analysis.py:73-79`), reported
  at steady state and at the warm-up maximum. This is what an embedded deployment must persist.
* **working buffer** — the peak bytes of *simultaneously live* tensor storage *during* one steady-state call,
  measured by running `forward_gm` under `_LiveTracker` (`report.py:37-75`); views share storage and are not
  double-counted; the node at which the peak occurs is reported (`c2__stream` for the CRNN).

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| `N(T)` per kind | `streamization/analysis.py:189-271` `_pass_counts` | one array per node |
| placeholder / pointwise | `analysis.py:194-196, 205-206` | `T`, `N_in` |
| window count and FIFO size | `analysis.py:217-222` | `k_fwd`, `pl + N_in − s·N` |
| `k_fwd` | `streamization/temporal.py:48-51` | `max(k_eff, s)` |
| padding value | `streamization/temporal.py:37`, `registry.py:310, 335` | `NEG_INF if kind == "max" else 0.0` |
| convT / upsample / crops / rnn | `analysis.py:223-268` | `tail`, `drop`, `hold`, `h`/`c` |
| init / steady / max | `analysis.py:181-186` `_mk_state`, `temporal.py:62-68` | `frames[T_steady]`, `frames.max()` |
| initial states | `streamization/temporal.py:163-177` `init_state` | `torch.full(shape, init_value)` |
| `T_max`, `T_steady` | `analysis.py:323-326` | |
| hop warning | `analysis.py:313-315` | non-multiple → periodic |
| forward vs flush window | `streamization/builder.py:364-367, 372-375` `emit_window` | `pad pr` and `k_eff` only when `final` |
| keeping bytes | `analysis.py:73-79`, `temporal.py:77-91` | steady / max |
| working bytes | `streamization/report.py:37-75` `measure_working_buffer` | `_LiveTracker`, warm-up first |
| tests | `tests/test_analysis.py:33-46`, `tests/test_window.py:30-38, 53-56, 85-97`, `tests/test_rnn.py:35-56`, `tests/conftest.py:20-29` | |
| zoo | `model_zoo/pool.py:43-51` `maxpool_dilated_negative_input` | all-negative input, `−inf` padding |

The window count and FIFO size:

```python
# streamization/analysis.py:217-222
elif k is Kind.WINDOW:
    N = np.maximum(0, (spec.pl + N_in - spec.k_fwd) // spec.s + 1)
    info.counts = N
    frames = spec.pl + N_in - spec.s * N
    states.append(_mk_state(sname("fifo"), node.name, "fifo", src.shape, src_t, src.batch_dim, src.dtype,
                            frames, spec.pl, spec.pad_value, T_steady, _frame_numel(src.shape, src_t)))
```

The size triple of every state:

```python
# streamization/analysis.py:181-186
def _mk_state(name, owner, role, shape, time_dim, batch_dim, dtype, frames: np.ndarray, init_frames: int,
              init_value: float, T_steady: int, frame_numel: int) -> StateSpec:
    return StateSpec(name=name, owner=owner, role=role, time_dim=time_dim,
                     shape=_state_shape(shape, time_dim, batch_dim), dtype=dtype,
                     init_frames=int(init_frames), init_value=init_value,
                     steady_frames=int(frames[T_steady]), max_frames=int(frames.max()), frame_numel=frame_numel)
```

The only differences between the forward and the flush window (the rest of the builder is chapter 12):

```python
# streamization/builder.py:363-368, 372-375
buf = self.cat([self.state_in[st.name], x], t)
if self.final and spec.pr > 0:
    buf = self.pad_time(buf, t, rank, 0, spec.pr, v)          # flush: append this layer's right padding
L = self.size(buf, t)
k_cnt = spec.k_eff if self.final else spec.k_fwd              # flush: count with the true kernel
n_out = self.max_(0, self.add(self.floordiv(self.sub(L, k_cnt), spec.s), 1))
...
consumed = self.mul(n_out, spec.s)
if self.final:                       # k < s may "consume" beyond the buffer during flush
    consumed = self.min_(consumed, L)
self.state_out[st.name] = self.narrow(buf, t, consumed, self.sub(L, consumed))
```

## 3. Worked example

### 3.1 The two-conv toy: `N(T)`, FIFO growth, chunking independence

```python
import warnings; warnings.simplefilter("ignore")
import torch, torch.nn as nn
from streamization import streamize
torch.manual_seed(0)
m = nn.Sequential(nn.Conv1d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv1d(4, 1, 3, padding=1)).eval()
x = torch.randn(1, 1, 12)
r = streamize(m, x)
print([(s.name, s.role, s.init_frames, s.steady_frames, s.max_frames) for s in r.state_specs])
print([tuple(t.shape) for t in r.init_state()])
an = r.analysis.analysis
for n in an.order:
    i = an.infos[n]
    if i.counts is not None: print(f"N(T) {n:8s}", i.counts[:9].tolist())
```

```
[('s0__0_fifo', 'fifo', 1, 2, 2), ('s1__2_fifo', 'fifo', 1, 2, 2)]
[(1, 1, 1), (1, 4, 1)]
N(T) input_1  [0, 1, 2, 3, 4, 5, 6, 7, 8]
N(T) _0       [0, 0, 1, 2, 3, 4, 5, 6, 7]
N(T) _1       [0, 0, 1, 2, 3, 4, 5, 6, 7]
N(T) _2       [0, 0, 0, 1, 2, 3, 4, 5, 6]
```

By hand for `_0` (`k3, s1, pl1`): `N = max(0, (1 + T − 3) // 1 + 1) = max(0, T − 1)`; FIFO
`= 1 + T − N = 2` for `T ≥ 1` (init 1 = the zero padding frame). `_2` sees `N_in = T − 1` and emits `T − 2`:
the output lags by `b = 2`, as the closed form `⌊(T − 1 − 2)/1⌋ + 1 = T − 2` says. Feeding 3-frame chunks:

```python
run = r.runner()
for i in range(0, 12, 3):
    y = run.feed(x[..., i:i+3]); print(f"feed [{i}:{i+3}] -> out {y.shape[-1]} states {[tuple(s.shape) for s in run.states]}")
t = run.flush(); print("flush -> out", t.shape[-1], "states after reset", [tuple(s.shape) for s in run.states])
```

```
feed [0:3] -> out 1 states [(1, 1, 2), (1, 4, 2)]
feed [3:6] -> out 3 states [(1, 1, 2), (1, 4, 2)]
feed [6:9] -> out 3 states [(1, 1, 2), (1, 4, 2)]
feed [9:12] -> out 3 states [(1, 1, 2), (1, 4, 2)]
flush -> out 2 states after reset [(1, 1, 1), (1, 4, 1)]
```

`1 + 3 + 3 + 3 + 2 = 12` frames. The FIFOs reach their steady 2 frames after the first call and never change
(`min_hop = 1`, so every hop is a multiple). A different chunking, with an empty chunk in the middle:

```python
run = r.runner(); outs = [run.feed(x[..., a:b]) for a, b in [(0, 1), (1, 1), (1, 6), (6, 12)]]; tail = run.flush()
print([o.shape[-1] for o in outs], tail.shape[-1], torch.allclose(torch.cat(outs + [tail], -1), m(x), rtol=1e-5, atol=1e-6))
```

```
[0, 0, 4, 6] 2 True
```

`N(1) = 0, N(1) = 0, N(6) = 4, N(12) = 10 → 6 new`, then 2 from `flush`: the per-call counts are just
differences of `N(T)`.

### 3.2 Why `flush()` cannot be replaced by zero-padding the input

```python
naive = torch.cat([m(x[..., i:i+3]) for i in range(0, 12, 3)], -1)
print((naive - m(x)).abs().max().item())                                     # 0.2009  (chapter 1)
run = r.runner(); ys = [run.feed(x), run.feed(torch.zeros(1, 1, 2))]         # "flush" by zero-padding the input
print((torch.cat(ys, -1) - m(x)).abs().max().item())                         # 0.1281
print((torch.cat([r.runner().run(x)], -1) - m(x)).abs().max().item())        # exact (runner.run = feeds + flush)
```

Feeding two zero frames does produce the missing 2 frames, but they are wrong by `0.128`: the second conv
should see two *zero* frames of padding, whereas it sees `relu(conv1(0) + bias)`. `flush_gm` pads each layer's
own buffer instead (`flush_gm.code` starts with `pad = torch.nn.functional.pad(cat, [0, 1])` right after the
`cat`, while `forward_gm.code` goes straight to `size`). Max-pooling pads with `−inf`:

```python
mp = nn.Sequential(nn.MaxPool1d(3, stride=2, padding=1)).eval()
rp = streamize(mp, -torch.rand(1, 2, 31) - 3.0)
print(rp.init_state()[0].tolist(), rp.state_specs[0].init_value)             # [[[-inf], [-inf]]] -inf
```

(`tests/test_window.py:53-56` and `model_zoo/pool.py:43-51` stream all-negative inputs to make a zero padding fail.)

### 3.3 The CRNN: warm-up, steady state, keeping bytes

```python
import sys; sys.path.insert(0, "examples")
import torch.fx as fx
from crnn import CRNN
c = CRNN().eval(); xc = torch.randn(1, 1, 256); rc = streamize(fx.symbolic_trace(c), xc)
ac = rc.analysis.analysis; print(ac.T_max, ac.hop)                           # 64 4
for n in ("x", "c1", "relu", "c2", "add", "pool", "gru"):
    print(f"N(T) {n:5s}", ac.infos[n].counts[:13].tolist())
```

```
N(T) x     [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
N(T) c1    [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
N(T) c2    [0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
N(T) add   [0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
N(T) pool  [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2]
N(T) gru   [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2]
```

`c1` (`k5, s2, pl2`): `N = (2 + T − 5)//2 + 1 = (T − 3)//2 + 1`, first frame at `T = 3` (`b = 2`: frame 0 needs
input up to 2). `c2` (`k3, pl1`, input `N_c1`): `N = N_c1 − 1`, first frame at `T = 5` (`b = 4`). `pool`
(`k2, s2`): `N = N_add // 2`, first frame at `T = 7` (`b = 6`). At `T = 4m` these are `2m − 1`, `2m − 2`,
`m − 1` — affine in `m` with slopes `2, 2, 1 = 4/S`. State sizes at `T = 4m`: `c1` fifo `2 + 4m − 2(2m − 1) = 4`;
`c2` fifo `1 + (2m − 1) − (2m − 2) = 2`; sync `(2m − 1) − (2m − 2) = 1`; `pool` fifo `(2m − 2) − 2(m − 1) = 0`
(but 1 at odd `T`: `max = 1`). Bytes: `4·1·4 + 2·8·4 + 1·8·4 + 0 + 16·4 = 16 + 64 + 32 + 0 + 64 = 176`
steady, `+ 32` for the pool's warm-up frame `= 208` max — `report.txt:16`. The runner shows it:

```python
run = rc.runner(); print([tuple(s.shape) for s in run.states])
for k in range(3):
    y = run.feed(xc[..., 4*k:4*k+4]); print(f"call {k}: out {y.shape[1]} states {[tuple(s.shape) for s in run.states]}")
```

```
[(1, 1, 2), (1, 8, 1), (1, 8, 0), (1, 8, 0), (1, 1, 16)]
call 0: out 0 states [(1, 1, 4), (1, 8, 2), (1, 8, 1), (1, 8, 0), (1, 1, 16)]
call 1: out 1 states [(1, 1, 4), (1, 8, 2), (1, 8, 1), (1, 8, 0), (1, 1, 16)]
call 2: out 1 states [(1, 1, 4), (1, 8, 2), (1, 8, 1), (1, 8, 0), (1, 1, 16)]
```

Initial states are the paddings (`2` and `1` frames, the GRU's `(1, B, 16)` zeros); after one call every FIFO
is at its steady size and stays there. With `hop=3` (not a multiple of 4) `streamize` warns
`hop=3 is not a multiple of the minimal hop 4: per-call shapes will not be constant` and the tuple
`(out frames, c1 fifo, sync, pool fifo)` per call becomes periodic with period 4 calls (= 12 frames = `lcm(3, 4)`):

```
(0,3,1,0) (0,4,1,1) (1,3,1,1) (1,4,1,0) (1,3,1,0) (0,4,1,1) (1,3,1,1) (1,4,1,0) (1,3,1,0)
```

## 4. Exercises

**E1.** For the CRNN, compute `N_pool(T)` for `T = 0..12` directly from the closed form
`max(0, ⌊(T − 1 − b)/S⌋ + 1)` with `pool`'s `S = 4, b = 6`, and compare with the simulated row above.

<details><summary>Answer</summary>

`⌊(T − 7)/4⌋ + 1`: `T ≤ 6 → 0`; `T = 7..10 → 1`; `T = 11, 12 → 2`. Identical to the simulation
`[0,0,0,0,0,0,0,1,1,1,1,2,2]`. The closed form holds for chains of windows; `_pass_counts` is needed for
merges, transposed convs and crops, where `N(T)` is a `min` or has `hold`/`drop` terms.
</details>

**E2.** Predict the per-call output frames of the CRNN when fed 8-frame chunks (`hop = 8`, a multiple of 4), then
6-frame chunks. Check with `result.runner()`.

<details><summary>Answer</summary>

`hop = 8`: `N_out(8m) = ⌊(8m − 7)/4⌋ + 1 = 2m − 1` → `[1, 2, 2, 2, ...]` (first call 1, then 2 per call).
`hop = 6`: `N_out(6m) = ⌊(6m − 7)/4⌋ + 1` = `0, 2, 3, 5, 6, 8, ...` → per-call `[0, 2, 1, 2, 1, 2, ...]`,
periodic with period 2 calls (`lcm(6, 4)/6 = 2`).
</details>

**E3.** `k_fwd = max(k_eff, s)` (`temporal.py:48-51`). Take `Conv1d(k1, s2)`: how many frames does a 3-frame buffer
emit in forward with `k_eff = 1` versus `k_fwd = 2`, and why would the former be wrong?

<details><summary>Answer</summary>

With `k_eff = 1`: `(3 − 1)//2 + 1 = 2` frames, consuming `2·2 = 4 > 3` frames — the FIFO would go negative
(the second output reads frame 2, which exists, but the *next* output's anchor, frame 4, is consumed before it
arrives). With `k_fwd = 2`: `(3 − 2)//2 + 1 = 1` frame, consuming 2, leaving 1 in the FIFO. In `flush` the true
`k_eff` is used and `consumed = min(consumed, L)` guards the buffer (`builder.py:373-374`;
`tests/test_window.py:15` `k < s`).
</details>

**E4.** Why is the working buffer measured *after* a warm-up (`report.py:48-53`) rather than on the first call?

<details><summary>Answer</summary>

On the first call the FIFOs hold only their padding and several nodes emit 0 frames, so the live tensors are
smaller than in steady state; `measure_working_buffer` feeds `⌈(⌊lookahead⌋ + 1)/hop⌉ + 2` hop-sized chunks
first so that every state has reached its steady size, then traces one representative call. The keeping
buffer, by contrast, is reported both at steady state and at its warm-up maximum because a state can be
*larger* during warm-up (`max_frames`).
</details>

## Next

[Chapter 7 — The pipeline and its data structures](ch07_pipeline_and_data_structures.md): Part II starts
walking the source in pipeline order — `streamize()` step by step, `Kind`, `TemporalSpec`, `StateSpec`,
`NodeInfo`, `StreamizeResult`.
