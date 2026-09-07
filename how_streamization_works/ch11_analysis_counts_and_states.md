# Chapter 11 — Analysis pass 2: frame counts and state sizes

[← Table of contents](table_of_content.md) · 中文版：[ch11_analysis_counts_and_states_zh.md](ch11_analysis_counts_and_states_zh.md) · Next: [Chapter 12 — The builder I: machinery, windows and sync](ch12_builder_window_and_sync.md)

## Goal

* Understand the frame-count simulation `N(T)` that the second analysis pass runs for every node, and why it is a
  simulation over a vector of `T` values rather than a closed form.
* Derive every carried state — roles `fifo / sync / tail / drop / hold / h / c` — together with its
  `init / steady / max` frame counts from that simulation.
* Reproduce the CRNN state table (`examples/output/crnn/report.txt:22-27`) and the transposed-conv states of
  `convt_big_padding` by hand, and check them against `state_specs`.

Prerequisites: [ch06](ch06_exact_fifo_semantics.md) (FIFO semantics, `N(T)`, steady state) and
[ch10](ch10_analysis_rf_pass.md) (`S`, `a`, `b`, the minimal hop `H`, `T_max`).

## 1. Concept

### 1.1 Simulate, don't solve

Pass 1 produced closed forms (`S`, `a`, `b`). Pass 2 answers a different question: *after the network has seen
`T` input frames, how many frames has node `n` emitted?* — `N_n(T)`. For a single chain of windows there is a
closed form (`tests/test_analysis.py:45` checks `N(T) = max(0, floor((T − 1 − b) / S) + 1)`), but once sync
nodes, transposed convolutions, crops and RNNs mix, the cleanest exact answer is to **simulate**: take the vector
`T = 0, 1, …, T_max` and apply each node's rule as NumPy vector arithmetic. Everything the builder and the report
need is then a function of these vectors:

| quantity | formula (vector over `T`) |
|---|---|
| FIFO content of a window | `pl + N_in − s·N` |
| delay line of a sync branch | `N_branch − min_i N_i` |
| frames still to drop after a transposed conv | `max(0, p − s·N_in)` |
| per-state `init / steady / max` | value at `T = 0` (given analytically), value at `T_steady`, `max()` over `T` |

### 1.2 The simulation vector

`analyze()` (`analysis.py:329-332`) chooses `T_max` — a multiple of `hop`, at least `4·hop`, `2·ceil(span) + 2·hop`
and `64` — and sets `T_steady = T_max`, `T = arange(T_max + 1)`. Two details matter:

* `T` contains **every integer**, not only multiples of the hop. So `max_frames` covers the raggedness of arbitrary
  chunkings (chunks of any length, including empty ones), not just the steady-state schedule.
* `T_max` is a multiple of the hop, so `frames[T_max]` is the steady-state size (the steady-state theorem of
  ch06 says the sizes are constant at multiples of `H` once warm-up is over).

`_mk_state` (`analysis.py:181-186`) packs a frame vector into a `StateSpec`: `steady_frames = frames[T_steady]`,
`max_frames = frames.max()`, plus `init_frames` / `init_value` given by the rule. `_state_shape` replaces the time
dim by `'T'` and the batch dim by `'B'` in the example shape; `_frame_numel` is the number of elements of one frame
(with the example batch).

### 1.3 The rules, kind by kind

`_pass_counts` (`analysis.py:189-271`) receives the node, its `NodeInfo`, `T`, `T_steady` and the global `states`
list. `N_in` is the count vector of the first time-bearing input.

| kind | `N` | states created |
|---|---|---|
| POINTWISE / LAYOUT | `N_in` (copy) | none |
| SYNC | `min_i N_i` over all time-bearing inputs | per branch `surplus_i = N_i − N`; a `sync` state (init 0) **only if** `surplus_i.max() > 0`, which also sets `needs_sync`; all surpluses are kept in `sync_surplus` for the report |
| WINDOW | `max(0, (pl + N_in − k_fwd) // s + 1)` | `fifo`: frames `pl + N_in − s·N`, init `pl` frames of `pad_value` |
| CONVT | `N1 = s·N_in`, `N2 = max(0, N1 − p)`, `N = max(0, N2 − h)` | `tail` fixed `tau`; `drop` (if `p > 0`) frames `max(0, p − N1)`, init `p`, `int8`; `hold` (if `h > 0`) frames `min(N2, h)`, init 0 |
| UPSAMPLE | `f·N_in` | none |
| CROP_HEAD | `max(0, N_in − c)` | `drop`: `max(0, c − N_in)`, init `c`, `int8` |
| CROP_TAIL | `max(0, N_in − c)` | `hold`: `min(N_in, c)`, init 0 |
| RNN | `N_in` (copy) | `h` (and `c` for LSTM): fixed shape, `time_dim=None`, `init_tensor` from a constant `h0` if the model passed one |

**Why `k_fwd` and not `k_eff` for windows.** `k_fwd = max(k_eff, s)` (`temporal.py:48-51`). Output frame `j` of a
window reads FIFO positions `[j·s, j·s + k_eff − 1]`. If `k_eff < s`, frame `j` is determined before all `s`
frames of its stride block have arrived — but emitting it means the FIFO must drop the whole block, including
frames that have not arrived yet. Counting with `k_fwd` in forward calls waits for the full block; the flush graph
counts with `k_eff` instead and clamps the consumption (ch12).

**Why the sync state exists only when the surplus is positive.** A residual add where both branches have the same
lookahead (`tests/test_sync.py:22`) needs no delay line; the builder then treats the node as a plain copy
(`needs_sync == False`).

### 1.4 The transposed-conv constants `tau`, `D`, `h`

`_convt_consts` (`analysis.py:101-105`) computes three integers from `k_eff`, `s`, `p` (time padding) and `op`
(output padding):

```
tau = max(k_eff − s, 0)              # overlap between consecutive contributions
D   = p + max(0, s − k_eff)          # frames removed from the END of the whole stream
h   = max(0, D − tau − op)           # frames the forward path must hold back
```

Picture the **overlap-add** of a transposed conv with `k_eff = 4`, `s = 2`. Each input frame `i` adds a
`k_eff`-wide contribution starting at output position `i·s`; consecutive contributions overlap by
`tau = k_eff − s = 2`:

```
input frame 0 :  [c c c c]
input frame 1 :      [c c c c]
input frame 2 :          [c c c c]
accumulator   :  ─────────────── (n−1)·s + k_eff = n·s + tau frames after n inputs
                                  ^^ the last tau frames still wait for frame n
```

So after every call the last `tau` frames of the accumulator are **incomplete**: they are the `tail` state (fixed
size `tau`, stored *without bias* — ch13 explains why). Offline, `padding=p` removes `p` frames from *both* ends
and `output_padding=op` appends `op` frames at the very end: `L_out = (n − 1)·s − 2p + k_eff + op`. Streaming
reproduces this with

* `drop`: the first `p` frames are discarded once; the state remembers *how many remain to be dropped*
  (`max(0, p − s·N_in)`) as the length of a dummy `int8` tensor of shape `('T',)`;
* the last `D = p + max(0, s − k_eff)` frames of everything ever accumulated are never output (`p` for the right
  padding, plus the `s − k_eff` structurally-zero slots when the kernel is shorter than the stride). At any moment
  `tau` of those frames are still sitting in the tail and `op` of them will only be created at flush, so the
  forward path must additionally **hold back** `h = max(0, D − tau − op)` frames — the `hold` state (`min(N2, h)`
  frames, filling up during warm-up).

### 1.5 Naming, bytes, per-call frames

* State names are `s{idx}_{node}_{role}` (`analysis.py:203`), with `idx` the position in the global list and, for
  sync states, a `_{branch}` suffix — e.g. `s2_add_sync_relu`.
* `StateSpec.bytes_steady / bytes_max` (`temporal.py:76-91`) = `frames × frame_numel × itemsize` for time states;
  for fixed-shape RNN states the product of the integer dims times `example_batch` for `'B'`. `example_batch` is
  filled in by `analyze()` (`analysis.py:345-348`).
* `in_frames_per_call = hop / S_in`, `out_frames_per_call = hop / S` (`analysis.py:338-343`): the `in/call` and
  `out/call` columns of the report.

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| simulation vector | `streamization/analysis.py:329-332` | `T_max`, `T_steady = T_max`, `T = arange(T_max + 1)` |
| pass-2 driver loop | `analysis.py:334-336` | topological order, one shared `states` list |
| symbolic state shape | `analysis.py:161-170` `_state_shape` | `'T'` / `'B'` |
| one frame's numel | `analysis.py:173-178` `_frame_numel` | with the example batch |
| frame vector → `StateSpec` | `analysis.py:181-186` `_mk_state` | `steady = frames[T_steady]`, `max = frames.max()` |
| per-kind rules | `analysis.py:189-271` `_pass_counts` | POINTWISE `:205`, SYNC `:207`, WINDOW `:217`, CONVT `:223`, UPSAMPLE `:240`, CROP `:242/:246`, RNN `:250` |
| transposed-conv constants | `analysis.py:101-105` `_convt_consts` | `tau, D, h` |
| constant `h0` | `analysis.py:274-281` `_rnn_h0`, resolved at `:296-300` | `init_tensor` |
| per-call frames | `analysis.py:338-343` | `hop / S` |
| state bytes | `streamization/temporal.py:76-91` | `bytes_steady`, `bytes_max`, `_fixed_bytes` |
| keeping buffer totals | `analysis.py:73-79` | sums over `state_specs` |

The window rule and its FIFO:

```python
# streamization/analysis.py:217-222
elif k is Kind.WINDOW:
    N = np.maximum(0, (spec.pl + N_in - spec.k_fwd) // spec.s + 1)
    info.counts = N
    frames = spec.pl + N_in - spec.s * N
    states.append(_mk_state(sname("fifo"), node.name, "fifo", src.shape, src_t, src.batch_dim, src.dtype,
                            frames, spec.pl, spec.pad_value, T_steady, _frame_numel(src.shape, src_t)))
```

The sync rule keeps every surplus but creates a state only when needed:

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

The transposed-conv rule with its three states:

```python
# streamization/analysis.py:223-239
elif k is Kind.CONVT:
    tau, D, h = _convt_consts(spec)
    N1 = spec.s * N_in
    N2 = np.maximum(0, N1 - spec.p)
    N = np.maximum(0, N2 - h)
    info.counts = N
    ...
    states.append(_mk_state(sname("tail"), ..., np.full_like(T, tau), tau, 0.0, ...))       # fixed tau frames
    if spec.p > 0:
        states.append(_mk_state(sname("drop"), node.name, "drop", ("T",), 0, None, torch.int8,
                                np.maximum(0, spec.p - N1), spec.p, 0.0, T_steady, 1))
    if h > 0:
        states.append(_mk_state(sname("hold"), ..., np.minimum(N2, h), 0, 0.0, ...))
```

## 3. Worked example

### 3.1 The CRNN state table by hand

CRNN (`examples/crnn.py:17-31`): `c1` = Conv1d(k5, s2, p2) → relu → `c2` = Conv1d(k3, p1) → relu_1 → `add`
(residual with relu) → `pool` = MaxPool1d(2) → GRU. `hop = H = 4`, and since the GRU makes `a = −inf` the
`rf` term of `T_max` is 0, so `T_max = max(16, 8, 64) = 64`.

* **c1** (`pl=2, k_fwd=5, s=2`): `N_c1(T) = max(0, (2 + T − 5)//2 + 1) = max(0, (T − 3)//2 + 1)`.
  `T=3 → 1`, `T=4 → 1`, `T=5 → 2`, `T=8 → 3`. FIFO frames `2 + T − 2·N_c1`: `T=0 → 2` (the left padding),
  `T=3 → 3`, `T=4 → 4`, `T=5 → 3`, `T=64 → 2 + 64 − 62 = 4`. So **init 2, steady 4, max 4**.
* **c2** (`pl=1, k_fwd=3, s=1`), input count `N_c1`: `N_c2 = max(0, N_c1 − 1)`. FIFO frames
  `1 + N_c1 − N_c2 = 1` while `N_c1 = 0`, then `2`. **init 1, steady 2, max 2**.
* **add** (branches `relu_1 = N_c2` and `relu = N_c1`): `N_add = min = N_c2`. Surplus of `relu` is
  `N_c1 − N_c2 = 1` as soon as `N_c1 ≥ 1` → state `s2_add_sync_relu`, **steady 1, max 1**; surplus of `relu_1` is
  identically 0 → no state (but it is still listed in the report's `branch alignment` block with `delay=0`).
* **pool** (`pl=0, k_fwd=2, s=2`), input `N_c2`: `N_pool = N_c2 // 2`, FIFO frames `N_c2 mod 2`. At `T=64`
  `N_c1 = 31`, `N_c2 = 30` → 0 frames; at `T=6` `N_c1 = 2`, `N_c2 = 1` → 1 frame. **init 0, steady 0, max 1**,
  init value `−inf` (max-pool padding).
* **gru**: fixed-shape `h` of shape `(1, 'B', 16)` (`num_layers=1`, hidden 16), no `h0` → zeros.

Check it (`examples/` on `sys.path` gives the `CRNN` class):

```python
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0, "examples")
import torch, torch.fx as fx, numpy as np
from streamization import streamize
from crnn import CRNN
torch.manual_seed(0)
r = streamize(fx.symbolic_trace(CRNN().eval()), torch.randn(1, 1, 256))
an = r.analysis.analysis                       # the Analysis behind the Report
print("T_max =", an.T_max)
for n in ("x", "c1", "c2", "add", "pool", "fc"):
    print(f"{n:5s} counts[:12] = {an.infos[n].counts[:12].tolist()}")
for s in r.state_specs:
    print(f"{s.name:18s} {s.role:5s} shape={s.shape} init={s.init_frames} ({s.init_value}) steady={s.steady_frames} max={s.max_frames}")
for k, v in an.infos["add"].sync_surplus.items():
    print("surplus", k, v[:8].tolist())
```

```
T_max = 64
x     counts[:12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
c1    counts[:12] = [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5]
c2    counts[:12] = [0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4]
add   counts[:12] = [0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4]
pool  counts[:12] = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2]
fc    counts[:12] = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2]
s0_c1_fifo         fifo  shape=('B', 1, 'T') init=2 (0.0) steady=4 max=4
s1_c2_fifo         fifo  shape=('B', 8, 'T') init=1 (0.0) steady=2 max=2
s2_add_sync_relu   sync  shape=('B', 8, 'T') init=0 (0.0) steady=1 max=1
s3_pool_fifo       fifo  shape=('B', 8, 'T') init=0 (-inf) steady=0 max=1
s4_gru_h           h     shape=(1, 'B', 16) init=0 (0.0) steady=0 max=0
surplus relu_1 [0, 0, 0, 0, 0, 0, 0, 0]
surplus relu [0, 0, 0, 1, 1, 1, 1, 1]
```

Every number matches the hand derivation and `report.txt:23-27`. Evaluating the FIFO vectors directly
(`2 + T − 2·N_c1` etc.) gives `c1: [2, 3, 4, 3, 4, 3, 4, …]`, `c2: [1, 1, 1, 2, 2, …]`,
`pool: [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, …]` — the `max` column is taken over *all* `T`, which is why the pool
FIFO reports `max 1` although it is empty at every multiple of 4.

### 3.2 The steady-state claim, numerically

At multiples of `H = 4` every count is affine in the call index with a constant slope after warm-up:

```python
H = an.min_hop
for n in ("c1", "c2", "pool", "fc"):
    c = an.infos[n].counts[::H]
    print(f"{n:4s} at multiples of {H}: {c[:8].tolist()}  diffs {np.diff(c)[:7].tolist()}")
```

```
c1   at multiples of 4: [0, 1, 3, 5, 7, 9, 11, 13]  diffs [1, 2, 2, 2, 2, 2, 2]
c2   at multiples of 4: [0, 0, 2, 4, 6, 8, 10, 12]  diffs [0, 2, 2, 2, 2, 2, 2]
pool at multiples of 4: [0, 0, 1, 2, 3, 4, 5, 6]  diffs [0, 1, 1, 1, 1, 1, 1]
fc   at multiples of 4: [0, 0, 1, 2, 3, 4, 5, 6]  diffs [0, 1, 1, 1, 1, 1, 1]
```

The diffs are exactly the `out/call` column (`2, 2, 1, 1`), and since every state size is a difference of such
counts (§1.1), the sizes are constant from the second call on — the steady state of ch06.

### 3.3 Transposed-conv states: `convt_big_padding`

`model_zoo/upsample.py:19-22` is ConvTranspose1d(k4, s2, p3) → ReLU → ConvTranspose1d(k3, s2, p4, op1). The
constants:

* layer 1: `tau = 4 − 2 = 2`, `D = 3 + 0 = 3`, `h = 3 − 2 − 0 = 1`;
* layer 2: `tau = 3 − 2 = 1`, `D = 4 + 0 = 4`, `h = 4 − 1 − 1 = 2`.

For layer 1, `N1 = 2T`, `N2 = max(0, 2T − 3)`, `N = max(0, N2 − 1)`: `T=1 → (2, 0, 0)`, `T=2 → (4, 1, 0)`,
`T=3 → (6, 3, 2)`. Frames to drop `max(0, 3 − 2T) = 3, 1, 0, …`; hold `min(N2, 1) = 0, 0, 1, 1, …`.

```python
from model_zoo import by_name
from streamization.analysis import _convt_consts
e = by_name("convt_big_padding"); r = streamize(e.build(), e.example_input())
an = r.analysis.analysis
for n in ("body_0", "body_2"):
    print(n, "tau,D,h =", _convt_consts(an.infos[n].spec))
print("body_0 counts[:6] =", an.infos["body_0"].counts[:6].tolist())
for s in r.state_specs:
    print(f"{s.name:16s} {s.role:5s} shape={s.shape} dtype={s.dtype} init={s.init_frames} steady={s.steady_frames} max={s.max_frames}")
```

```
body_0 tau,D,h = (2, 3, 1)
body_2 tau,D,h = (1, 4, 2)
body_0 counts[:6] = [0, 0, 0, 2, 4, 6]
s0_body_0_tail   tail  shape=('B', 2, 'T') dtype=torch.float32 init=2 steady=2 max=2
s1_body_0_drop   drop  shape=('T',) dtype=torch.int8 init=3 steady=0 max=3
s2_body_0_hold   hold  shape=('B', 2, 'T') dtype=torch.float32 init=0 steady=1 max=1
s3_body_2_tail   tail  shape=('B', 1, 'T') dtype=torch.float32 init=1 steady=1 max=1
s4_body_2_drop   drop  shape=('T',) dtype=torch.int8 init=4 steady=0 max=4
s5_body_2_hold   hold  shape=('B', 1, 'T') dtype=torch.float32 init=0 steady=2 max=2
```

This is what `tests/test_convtranspose.py:36-41` asserts for the first layer alone
(`tail.steady == 2`, `drop.init == 3`, `hold.steady == 1`). Note the `drop` state: `dtype=int8`, shape `('T',)`,
`frame_numel = 1` — a pure length counter that costs 1 byte per remaining frame and 0 bytes at steady state.

### 3.4 Per-call frames on a fractional chain

Conv1d(k4, s2) → ConvTranspose1d(k3, s3) → Conv1d(k2, s2) (`tests/test_analysis.py:68-74`), `x` of shape
`(1, 2, 60)`: `S = 1, 2, 2/3, 4/3`, `H = lcm(1, 2, 2, 4) = 4`.

```python
import torch.nn as nn
from model_zoo import Seq
m = Seq(nn.Conv1d(2, 2, 4, stride=2), nn.ConvTranspose1d(2, 2, 3, stride=3), nn.Conv1d(2, 2, 2, stride=2)).eval()
r = streamize(m, torch.randn(1, 2, 60)); an = r.analysis.analysis
for n in ("x", "body_0", "body_1", "body_2"):
    i = an.infos[n]; print(f"{n:7s} S={i.S} in/call={i.in_frames_per_call} out/call={i.out_frames_per_call} counts[::4][:6]={i.counts[::4][:6].tolist()}")
```

```
x       S=1 in/call=4 out/call=4 counts[::4][:6]=[0, 4, 8, 12, 16, 20]
body_0  S=2 in/call=4 out/call=2 counts[::4][:6]=[0, 1, 3, 5, 7, 9]
body_1  S=2/3 in/call=2 out/call=6 counts[::4][:6]=[0, 3, 9, 15, 21, 27]
body_2  S=4/3 in/call=6 out/call=3 counts[::4][:6]=[0, 1, 4, 7, 10, 13]
```

`out/call = hop / S`: 4, 2, 6, 3 — the numbers of the README ("4 → 2 → 6 → 3 frames per call") and the slopes of
the count vectors after warm-up.

## 4. Exercises

**E1.** For the CRNN, write down the `c1` FIFO content for `T = 0 … 6` and explain why `max_frames = 4` is
reached only at even `T` while `steady_frames` is also 4.

<details><summary>Answer</summary>

`frames = 2 + T − 2·N_c1(T)` with `N_c1 = max(0, (T − 3)//2 + 1)`: `T = 0..6 → 2, 3, 4, 3, 4, 3, 4`. With
stride 2 the FIFO can only shrink by 2 at a time, so it alternates between 3 and 4; at even `T` (in particular at
every multiple of the hop 4, including `T_steady = 64`) it holds 4. `steady = frames[T_max] = 4` and
`max = frames.max() = 4` coincide here; for the pool FIFO they do not (`0` vs `1`).
</details>

**E2.** When exactly does the pool FIFO hold its single frame, and why is that never at a multiple of 4?

<details><summary>Answer</summary>

`frames_pool = N_c2 mod 2`, and `N_c2 = max(0, N_c1 − 1)` with `N_c1 = max(0, (T − 3)//2 + 1)`. `N_c2` is odd
for `T ∈ {5, 6, 9, 10, 13, 14, …}`, i.e. `T ≡ 1, 2 (mod 4)`. At `T = 4m`, `N_c1 = 2m − 1` and `N_c2 = 2m − 2` is
even, so the pool consumes its whole input. That is exactly the steady-state theorem: at multiples of `H` every
count is affine with slope `hop / S`, and `hop / S_pool-input = 2` frames are always a whole pool window.
</details>

**E3.** Compute `tau, D, h` for both layers of `convt_output_padding` (`model_zoo/upsample.py:14-16`:
ConvTranspose1d(k5, s3, p2, op2) then ConvTranspose1d(k4, s2, p1, op1)) and predict which states each layer gets.

<details><summary>Answer</summary>

Layer 1: `tau = 5 − 3 = 2`, `D = 2 + 0 = 2`, `h = max(0, 2 − 2 − 2) = 0`. Layer 2: `tau = 4 − 2 = 2`,
`D = 1`, `h = max(0, 1 − 2 − 1) = 0`. Both get a `tail` (2 frames) and a `drop` (init 2 and 1) but **no** `hold`
(`h = 0` → the `if h > 0` branch at `analysis.py:237` is skipped). Running it prints
`[('s0_body_0_tail', 'tail', 2, 2), ('s1_body_0_drop', 'drop', 2, 0), ('s2_body_2_tail', 'tail', 2, 2), ('s3_body_2_drop', 'drop', 1, 0)]`
(`name, role, init, steady`).
</details>

**E4.** `tests/test_analysis.py:45` uses the closed form `N(T) = max(0, floor((T − 1 − b)/S) + 1)` for a window
chain. Show that for `c1` alone it equals the simulation rule, and explain where it comes from.

<details><summary>Answer</summary>

For `c1`, `b = 2`, `S = 2`: `floor((T − 3)/2) + 1`, identical to `(2 + T − 5)//2 + 1`. Reason: output frame `j`
reads net-input frames up to `j·S + b` (ch03), so it is fully determined once `T ≥ j·S + b + 1`, i.e. for all
`j ≤ (T − 1 − b)/S`; the count is the number of such `j ≥ 0`. The simulation reproduces this closed form for
integer-stride chains and additionally handles the cases where no closed form is written down (sync, hold, crop).
</details>

## Next

[Chapter 12 — The builder I: machinery, windows and sync](ch12_builder_window_and_sync.md): how the state
specs and count rules of this chapter become the `cat → compute → narrow` sub-graphs of `forward_gm` and
`flush_gm`.
