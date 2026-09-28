# Chapter 11 — Analysis pass 2: frame-count simulation and state sizes

[← Table of contents](table_of_content.md) · 中文版：[ch11_analysis_counts_and_states_zh.md](ch11_analysis_counts_and_states_zh.md) · Next: [Chapter 12 — The builder I: machinery, windows and sync](ch12_builder_window_and_sync.md)

## Goal

* Read `_pass_counts` (`analysis.py:189-271`) piece by piece: over the whole vector `T = 0 … T_max` it computes every node's `N(T)` and builds a `StateSpec` for every node that needs memory.
* Know where each field of a `StateSpec` comes from: name, role, shape symbols, `init / steady / max` frames, `frame_numel`, bytes.
* See how a transposed conv's `tail / drop / hold` and an RNN's `h / c` are derived from the frame-count vectors or the shape runs.

Prerequisites: [ch05](ch05_fractional_rates_and_min_hop.md) (the transposed-conv constants `tau, D, h`, crops), [ch06](ch06_exact_fifo_semantics.md) (FIFO semantics, the per-Kind `N(T)` rules, the steady-state theorem), [ch07](ch07_pipeline_and_data_structures.md) (`StateSpec`, the `'B'` / `'T'` symbols), [ch10](ch10_analysis_rf_pass.md) (`analyze`, `_time_inputs`, `T_max`).

## 1. Concept

### 1.1 What pass 2 produces

ch06 §1.2 already listed each `Kind`'s `N(T)` rule and the state it keeps: `N(T)` is the number of frames a node has emitted after the network has seen `T` input frames, and a state's size is a difference of a few `N`s (a window's FIFO, for example, is `pl + N_in − s·N`). Pass 2 turns those rules into code: `analyze` calls `_pass_counts` once per node in topological order (`analysis.py:379-381`), and each call produces

* `info.counts`: the node's `N(T)`, a NumPy array of length `T_max + 1`;
* zero to three `StateSpec`s, appended to the global `states` list and also recorded in `info.states`;
* for a `SYNC` node, the surplus frames of each branch in `info.sync_surplus` and the flag `info.needs_sync`.

`N(T)` has a closed form only for a plain window chain (ch06 §1.2); merges take a `min`, transposed convs and crops have `max(0, …)` terms, and a general graph has no simple formula, so the library always simulates.

### 1.2 The simulation vector

`T = arange(T_max + 1)` and `T_steady = T_max` (`analysis.py:383-384`; how `T_max` is chosen is ch10 §1.3). Every node's rule is a NumPy operation on the whole array, computing all `T` at once. Two details:

* `T` contains **every integer**, not only multiples of the hop. As ch06 §1.5 showed, how many frames a node has emitted depends only on how many frames it has seen in total, so whatever the chunking, the state at the end of each call is the state at one of the `T` in this array. Taking `max()` over all `T` gives the largest size a state can reach under any chunking.
* `T_max` is a multiple of the hop, so `frames[T_steady]` is the size at the end of a call, i.e. the steady size kept between calls after warm-up (ch10 §1.3, exercise E3).

### 1.3 The rule per Kind

`N_in` is the frame-count array of the reference input (ch10 §2.1). Each state is determined by three things: its frame-count array `frames` (how many frames it holds at each `T`), its initial content (`init_frames` frames of value `init_value`), and the tensor its per-frame shape is taken from:

| Kind | `N(T)` | state | `frames` | initial content | shape from |
|---|---|---|---|---|---|
| placeholder | `T` | — | | | |
| `POINTWISE`, `LAYOUT` | `N_in` | — | | | |
| `SYNC` | `min_i N_i` | `sync_<branch>` (only if that branch has `surplus.max() > 0`) | `N_i − N` | 0 frames | that branch |
| `WINDOW` | `max(0, (pl + N_in − k_fwd) // s + 1)` | `fifo` | `pl + N_in − s·N` | `pl` frames of `pad_value` | input |
| `CONVT` | `N1 = s·N_in`, `N2 = max(0, N1 − p)`, `N = max(0, N2 − h)` | `tail` | fixed `tau` | `tau` frames of 0 | output |
| | | `drop` (if `p > 0`) | `max(0, p − N1)` | `p` | `('T',)`, `int8` |
| | | `hold` (if `h > 0`) | `min(N2, h)` | 0 frames | output |
| `UPSAMPLE` | `f·N_in` | — | | | |
| `CROP_HEAD` | `max(0, N_in − c)` | `drop` | `max(0, c − N_in)` | `c` | `('T',)`, `int8` |
| `CROP_TAIL` | `max(0, N_in − c)` | `hold` | `min(N_in, c)` | 0 frames | input |
| `RNN` | `N_in` | `h` (plus `c` for LSTM) | does not change with `T` | zeros, or a constant `h0` | the second output of the shape runs |

Three remarks:

* **Shape from the input or the output.** `fifo`, `sync` and a crop's `hold` keep "input frames not yet processed", so their per-frame shape comes from the input; a transposed conv's `tail` and `hold` keep output positions after overlap-add (§1.4), so theirs comes from the output.
* **`drop` records a single number.** How many frames are still to be discarded is just an integer, but a state of the streaming graph must be a tensor, so it is recorded as the **length** of a tensor of shape `('T',)` and dtype `int8` (ch13). Each frame has one element, so it costs 1 byte.
* **Why a `sync` state only when the surplus is positive.** A branch whose `surplus = N_i − N` is always 0 is never ahead and needs no delay line (exercise E2); but every branch's surplus is stored in `sync_surplus`, so that ch04's `sync_details` can report each branch's delay.

Why a window counts with `k_fwd = max(k_eff, s)` rather than `k_eff` is ch06 exercise E3.

### 1.4 Transposed conv: frame counts and the three states

ch05 §1.2 explained why a transposed conv needs `tail`, `drop` and `hold`, and the three constants

```
tau = max(k_eff − s, 0)              # how many positions two neighbouring input frames' contributions overlap
D   = p + max(0, s − k_eff)          # how many positions offline drops at the end
h   = max(0, D − tau − op)           # how many positions forward must hold back
```

Here we see how pass 2 uses them to count frames. Take `k_eff = 4`, `s = 2`: input frame `i`'s contribution is added to accumulator positions `i·s … i·s + k_eff − 1`:

```
input frame 0 :  [c c c c]
input frame 1 :      [c c c c]
input frame 2 :          [c c c c]
accumulator   :  ─────────────── after n inputs: (n−1)·s + k_eff = n·s + tau positions
                                  ^^ the last tau positions still wait for input frame n
```

After `N_in` input frames the accumulator has `s·N_in + tau` positions; the first `N1 = s·N_in` have received all their contributions, and the last `tau` still wait for the next input frame and live in the `tail` state (always `tau` in size; it starts as `tau` zeros, and the first input frame's contribution is simply added to them). Of the `N1` complete positions, the offline output does not want the first `p`, so the streaming version discards them first, leaving `N2 = max(0, N1 − p)`; the `drop` state records "how many are still to be discarded", i.e. `max(0, p − N1)`. Finally, the newest `h` of these `N2` positions may belong to the `D` positions offline drops at the end, which is known only at `flush`, so they are held back in the `hold` state (`min(N2, h)` of them), and the node emits `N = max(0, N2 − h)`. §3.2 checks this frame by frame on `convt_big_padding`.

### 1.5 Names, shapes and bytes

* **Name**: `s{i}_{node}_{role}`, where `i` is the state's position in the global `states` list; a `sync` state also gets the branch name, e.g. `s2_add_sync_relu` (`analysis.py:206-207`).
* **Shape**: `_state_shape` replaces the time dim of an example shape with `'T'` and the batch dim with `'B'`, e.g. `('B', 8, 'T')` (ch07 §1.3).
* **`frame_numel`**: the number of elements in one frame, i.e. the product of every dim of the example shape except time — **including the example batch size** (exercise E3). An RNN state has no time dim and `frame_numel = 0`.
* **Bytes** (`temporal.py:76-91`): for a state with a time dim, `frames × frame_numel × itemsize`; for an RNN state, the product of the integer dims of its shape, with `'B'` replaced by `example_batch` (ch10 §2.3), times `itemsize`. The sum over all states is the keeping buffer (`analysis.py:73-79`, ch06 §1.7).
* **Integer frames** (`analysis.py:302-338` `_assign_int_states`, run right after the main loop at `analysis.py:393`): in a quantized graph a FIFO, a delay line or a crop hold whose input is a `dequantize` gets that dequantize's integer dtype, and its `init_value` becomes the padding value in the integer domain — the zero point for 0, `quant_min` for max-pool's `-inf` (`Decoder.encode`, `registry/handlers/quant.py`; `docs/pt2e.md` has the table). The frame counts are untouched — a dequantize keeps every frame — so only `dtype`, `init_value` and therefore the bytes change: a quarter for int8. The spec records the decoder in `extra["int_state"]` for the builder (ch12 §1.6). When the padding value has no exact integer form the state stays float.

## 2. Where it lives in the code

| Concept | Code | Notes |
|---|---|---|
| simulation vector | `analysis.py:383-384` | `T_steady = T_max`, `T = arange(T_max + 1)` |
| pass-2 main loop | `analysis.py:379-381` | topological order, one shared `states` list |
| state shape symbols | `analysis.py:161-170` `_state_shape` | `'T'` / `'B'` |
| elements per frame | `analysis.py:176-181` `_frame_numel` | example batch included |
| frame-count array → `StateSpec` | `analysis.py:181-186` `_mk_state` | `steady = frames[T_steady]`, `max = frames.max()` |
| per-Kind rules | `analysis.py:189-271` `_pass_counts` | POINTWISE `:205`, SYNC `:207`, WINDOW `:217`, CONVT `:223`, UPSAMPLE `:240`, CROP `:242`, `:246`, RNN `:250` |
| transposed-conv constants | `analysis.py:101-105` `_convt_consts` | ch05 §2 |
| constant `h0` | `analysis.py:287-294` `_rnn_h0` | `h0_value` fetched in ch10 §2.3 |
| state bytes | `temporal.py:76-91` | `bytes_steady`, `bytes_max`, `_fixed_bytes` |
| keeping-buffer total | `analysis.py:73-79` | sum over `state_specs` |

### 2.1 Three small helpers

```python
# streamization/analysis.py:161-186
def _state_shape(shape: tuple, time_dim: Optional[int], batch_dim: Optional[int]) -> tuple:
    out = []
    for i, d in enumerate(shape):
        if i == time_dim:
            out.append("T")
        elif batch_dim is not None and i == batch_dim:
            out.append("B")
        else:
            out.append(int(d))
    return tuple(out)


def _frame_numel(shape: tuple, time_dim: int) -> int:
    n = 1
    for i, d in enumerate(shape):
        if i != time_dim:
            n *= int(d)
    return n


def _mk_state(name, owner, role, shape, time_dim, batch_dim, dtype, frames: np.ndarray, init_frames: int,
              init_value: float, T_steady: int, frame_numel: int) -> StateSpec:
    return StateSpec(name=name, owner=owner, role=role, time_dim=time_dim,
                     shape=_state_shape(shape, time_dim, batch_dim), dtype=dtype,
                     init_frames=int(init_frames), init_value=init_value,
                     steady_frames=int(frames[T_steady]), max_frames=int(frames.max()), frame_numel=frame_numel)
```

* `_state_shape`'s `shape` is some node's shape in ch08's base run (`NodeInfo.shape`), and `time_dim`, `batch_dim` are that node's time and batch dims.
* `_frame_numel` multiplies every dim except time; the batch dim is not skipped, so the example input's batch size is used.
* `_mk_state` packs the three things of §1.3 into a `StateSpec`: of the `frames` array only two numbers are kept, `steady_frames = frames[T_steady]` and `max_frames = frames.max()`; `init_frames` and `init_value` are given by the rule directly.

### 2.2 The start of `_pass_counts`

```python
# streamization/analysis.py:189-203
def _pass_counts(node: Node, info: NodeInfo, infos: dict, T: np.ndarray, T_steady: int, states: list) -> None:
    spec = info.spec
    k = spec.kind
    if k is Kind.CONST or spec.extra.get("output"):
        return
    if spec.extra.get("placeholder"):
        info.counts = T.copy()
        return
    ins = _time_inputs(node, infos)
    if not ins:
        return
    src, src_t = ins[0]
    N_in = src.counts
    idx = len(states)
    sname = lambda role, extra="": f"s{idx + len([s for s in states if s.owner == node.name])}_{node.name}_{role}{extra}"
```

* The first lines mirror pass 1 (ch10 §2.2): skip `CONST` and `output`; the placeholder has emitted `T` frames after seeing `T`; nodes without time-bearing inputs are skipped too, and their `counts` stay `None`.
* `src` is the reference input's `NodeInfo`, `src_t` its time dim, and `N_in` its frame-count array.
* `sname` builds state names: `idx` is the length of the list before this node was processed, plus the number of states this node has already created, so the number is exactly the new state's position in the list.

### 2.3 Pointwise, sync, window

```python
# streamization/analysis.py:205-222
if k in (Kind.POINTWISE, Kind.LAYOUT):
    info.counts = N_in.copy()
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
elif k is Kind.WINDOW:
    N = np.maximum(0, (spec.pl + N_in - spec.k_fwd) // spec.s + 1)
    info.counts = N
    frames = spec.pl + N_in - spec.s * N
    states.append(_mk_state(sname("fifo"), node.name, "fifo", src.shape, src_t, src.batch_dim, src.dtype,
                            frames, spec.pl, spec.pad_value, T_steady, _frame_numel(src.shape, src_t)))
```

* `SYNC`: `np.minimum.reduce` takes the element-wise minimum over all branches — the merge point can only emit frames that every branch has already delivered (ch04 §1.4). Every branch's surplus is stored, and only branches that actually run ahead get a `sync` state; its shape and dtype come from that branch (`i`), and it starts with 0 frames.
* `WINDOW`: exactly the row of the table in §1.3. The FIFO's shape and dtype come from the input `src`, and it starts with `pl` frames of `pad_value` (`−inf` for max pooling).

### 2.4 Transposed conv, upsample, crops

```python
# streamization/analysis.py:223-249
elif k is Kind.CONVT:
    tau, D, h = _convt_consts(spec)
    N1 = spec.s * N_in
    N2 = np.maximum(0, N1 - spec.p)
    N = np.maximum(0, N2 - h)
    info.counts = N
    out_t = spec.out_time_dim
    out_shape = info.shape
    # tail: fixed tau frames of the (bias-free) output
    states.append(_mk_state(sname("tail"), node.name, "tail", out_shape, out_t, info.batch_dim, info.dtype,
                            np.full_like(T, tau), tau, 0.0, T_steady, _frame_numel(out_shape, out_t)))
    if spec.p > 0:
        states.append(_mk_state(sname("drop"), node.name, "drop", ("T",), 0, None, torch.int8,
                                np.maximum(0, spec.p - N1), spec.p, 0.0, T_steady, 1))
    if h > 0:
        states.append(_mk_state(sname("hold"), node.name, "hold", out_shape, out_t, info.batch_dim, info.dtype,
                                np.minimum(N2, h), 0, 0.0, T_steady, _frame_numel(out_shape, out_t)))
elif k is Kind.UPSAMPLE:
    info.counts = spec.f * N_in
elif k is Kind.CROP_HEAD:
    info.counts = np.maximum(0, N_in - spec.crop)
    states.append(_mk_state(sname("drop"), node.name, "drop", ("T",), 0, None, torch.int8,
                            np.maximum(0, spec.crop - N_in), spec.crop, 0.0, T_steady, 1))
elif k is Kind.CROP_TAIL:
    info.counts = np.maximum(0, N_in - spec.crop)
    states.append(_mk_state(sname("hold"), node.name, "hold", src.shape, src_t, src.batch_dim, src.dtype,
                            np.minimum(N_in, spec.crop), 0, 0.0, T_steady, _frame_numel(src.shape, src_t)))
```

* `CONVT`: lines 232-234 are the `N1, N2, N` of §1.4. The `tail` is always created, even when `tau = 0` (a 0-frame state then); its shape comes from this node's output (`info.shape`, `out_t`). The comment says the tail holds the **bias-free** partial sums, for reasons given in ch13. `drop` is created only when `p > 0`, `hold` only when `h > 0`.
* `drop`'s shape is written directly as `("T",)`, with time dim 0, no batch dim, dtype `int8` and `frame_numel = 1`: it is just a length counter (§1.3).
* `UPSAMPLE`: each input frame becomes `f` output frames; no state.
* `CROP_HEAD` uses a `drop` to discard the first `c` frames; `CROP_TAIL` uses a `hold` to keep back the newest `c` frames until `flush` discards them (ch05 §1.4).

### 2.5 RNN

```python
# streamization/analysis.py:250-277
elif k is Kind.RNN:
    info.counts = N_in.copy()
    # hidden state(s): shape from the module's second output
    runs = spec.extra["runs"]
    if spec.extra.get("flat_outputs"):       # ATen: (out, h[, c]) instead of (out, h | (h, c))
        h_shape, h_dtype = runs.base[1:], runs.dtype[1:]
        h_bdim = runs.batch_dim[1:] if isinstance(runs.batch_dim, tuple) else None
        if len(h_shape) == 1:
            h_shape, h_dtype, h_bdim = h_shape[0], h_dtype[0], (h_bdim[0] if h_bdim else None)
    else:
        h_shape = runs.base[1]
        h_dtype = runs.dtype[1]
        h_bdim = runs.batch_dim[1] if isinstance(runs.batch_dim, tuple) else None
    if spec.recipe_args.get("lstm"):
        for i, role in enumerate(("h", "c")):
            st = StateSpec(name=sname(role), owner=node.name, role=role, time_dim=None,
                           shape=_state_shape(h_shape[i], None, h_bdim[i] if isinstance(h_bdim, tuple) else None),
                           dtype=h_dtype[i], frame_numel=0)
            st.init_tensor = _rnn_h0(spec, i)
            states.append(st)
    else:
        st = StateSpec(name=sname("h"), owner=node.name, role="h", time_dim=None,
                       shape=_state_shape(h_shape, None, h_bdim), dtype=h_dtype, frame_numel=0)
        st.init_tensor = _rnn_h0(spec, None)
        states.append(st)
else:
    raise UnsupportedOpError(node.name, f"no count rule for kind {k}")
info.states = [s for s in states if s.owner == node.name]
```

* An RNN emits one output frame per input frame, so its `counts` is `N_in`.
* The hidden state's size does not change with `T`, so `_mk_state` is not used and the `StateSpec` is built directly: `time_dim=None`, `frame_numel=0`, and the frame-count fields stay at their default 0.
* Where does the shape come from? An RNN node's value is a tuple `(y, h)` (`(y, (h, c))` for an LSTM), and ch08's shape runs recorded shape, dtype and batch dim separately for each tuple element (so `ShapeRuns`'s `base`, `dtype` and `batch_dim` are tuples too). Lines 260-262 take the second element, i.e. the part for `h` or `(h, c)`. The ATen form of an RNN (`aten.lstm.input` from `torch.export`, or the `streamization::lstm` op with the same schema that `export_for_streaming` writes; see `docs/pt2e.md`) returns the flat `(y, h, c)` instead, and says so with `extra["flat_outputs"]`; lines 254-258 then take everything after `y`, which gives the same `h` or `(h, c)`. The LSTM branch creates one state each for `h` and `c`.
* `init_tensor`: if the model supplies a constant initial state, `_rnn_h0` (`:280-287`) takes the matching tensor from `extra["h0_value"]` stored in ch10 §2.3 (index 0 and 1 give an LSTM's `h0` and `c0`); otherwise it is `None`, meaning the state starts at zeros.
* The last line records the states this node owns in `info.states`, for the builder and the report.

### 2.6 Bytes

```python
# streamization/temporal.py:76-91
@property
def bytes_steady(self) -> int:
    return self.steady_frames * self.frame_numel * self.itemsize if self.time_dim is not None else self._fixed_bytes()

@property
def bytes_max(self) -> int:
    return self.max_frames * self.frame_numel * self.itemsize if self.time_dim is not None else self._fixed_bytes()

def _fixed_bytes(self) -> int:
    n = 1
    for d in self.shape:
        if isinstance(d, int):
            n *= d
        elif d == "B" and self.example_batch is not None:
            n *= self.example_batch
    return n * self.itemsize
```

`itemsize` is the number of bytes of one element of the dtype (4 for `float32`, 1 for `int8`). A state with a time dim multiplies its frame count by `frame_numel`; an RNN state (`time_dim is None`) uses `_fixed_bytes`, the same for steady and max.

## 3. Worked examples

The snippets below run in order in one Python session (from the repo root).

### 3.1 CRNN's `StateSpec`s

```python
import sys, warnings
sys.path.insert(0, "tests"); sys.path.insert(0, "examples")
import numpy as np
import torch, torch.nn as nn
from streamization.analysis import analyze, _convt_consts
from helpers import classify
from crnn import CRNN
from model_zoo import by_name

torch.manual_seed(0)
gm, infos = classify(CRNN().eval(), torch.randn(1, 1, 256))
an = analyze(gm, infos)
for s in an.state_specs:
    print(f"{s.name:17s} {s.role:4s} owner={s.owner:4s} time_dim={s.time_dim} shape={s.shape} init={s.init_frames}({s.init_value}) "
          f"steady={s.steady_frames} max={s.max_frames} numel={s.frame_numel} bytes={s.bytes_steady}/{s.bytes_max}")
print(an.keeping_bytes_steady, an.keeping_bytes_max)
print(an.infos["add"].needs_sync, {k: v[:8].tolist() for k, v in an.infos["add"].sync_surplus.items()})
```

```
s0_c1_fifo        fifo owner=c1   time_dim=2 shape=('B', 1, 'T') init=2(0.0) steady=4 max=4 numel=1 bytes=16/16
s1_c2_fifo        fifo owner=c2   time_dim=2 shape=('B', 8, 'T') init=1(0.0) steady=2 max=2 numel=8 bytes=64/64
s2_add_sync_relu  sync owner=add  time_dim=2 shape=('B', 8, 'T') init=0(0.0) steady=1 max=1 numel=8 bytes=32/32
s3_pool_fifo      fifo owner=pool time_dim=2 shape=('B', 8, 'T') init=0(-inf) steady=0 max=1 numel=8 bytes=0/32
s4_gru_h          h    owner=gru  time_dim=None shape=(1, 'B', 16) init=0(0.0) steady=0 max=0 numel=0 bytes=64/64
176 208
True {'relu_1': [0, 0, 0, 0, 0, 0, 0, 0], 'relu': [0, 0, 0, 1, 1, 1, 1, 1]}
```

The frame counts (`init / steady / max`) were worked out layer by layer in ch06 §3.3; here we look at where the other fields come from:

* **Names**: `c1` and `c2` each have a FIFO (`s0`, `s1`); when `add` is processed the list has length 2, so its sync state is `s2_add_sync_relu`.
* **Shape and `frame_numel`**: `c1`'s FIFO keeps frames of the input `x`, which is `(1, 1, 256)`, so its shape is `('B', 1, 'T')` and a frame has `1 × 1 = 1` element. The FIFOs of `c2` and `pool` and the sync state keep 8-channel frames, 8 elements each.
* **Sync**: `relu_1`'s surplus is always 0, while `relu` runs 1 frame ahead from `T = 3` on, so only the `relu` branch has a state and `needs_sync` is `True`.
* **GRU**: `h`'s shape is the GRU's second output `(num_layers, B, hidden) = (1, 1, 16)` with the batch dim replaced by `'B'`; its bytes are `1 × 1 × 16 × 4 = 64`, the same for steady and max.
* **Bytes**: `4·1·4 = 16`, `2·8·4 = 64`, `1·8·4 = 32`, pool's steady `0` and max `1·8·4 = 32`, the GRU's `64`. The steady total `176` and max total `208` are the keeping buffer of `examples/output/crnn/report.txt:16`.

### 3.2 Transposed conv: `convt_big_padding`

`model_zoo/upsample.py:19-22`: `ConvTranspose1d(k=4, s=2, p=3) → ReLU → ConvTranspose1d(k=3, s=2, p=4, op=1)`. First layer `tau = 4 − 2 = 2`, `D = 3`, `h = 3 − 2 − 0 = 1`; second layer `tau = 1`, `D = 4`, `h = 4 − 1 − 1 = 2`. First the first layer's counts at `T = 0 … 5` by hand, with the formulas of §1.4:

| `T` | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| `N1 = 2T` | 0 | 2 | 4 | 6 | 8 | 10 |
| `N2 = max(0, N1 − 3)` | 0 | 0 | 1 | 3 | 5 | 7 |
| `N = max(0, N2 − 1)` | 0 | 0 | 0 | 2 | 4 | 6 |
| `drop = max(0, 3 − N1)` | 3 | 1 | 0 | 0 | 0 | 0 |
| `hold = min(N2, 1)` | 0 | 0 | 1 | 1 | 1 | 1 |

```python
e = by_name("convt_big_padding")
gm, infos = classify(e.build().eval(), e.example_input())
an = analyze(gm, infos)
for n in ("body_0", "body_2"):
    print(n, "tau,D,h =", _convt_consts(an.infos[n].spec))
print("body_0 counts[:6] =", an.infos["body_0"].counts[:6].tolist())
for s in an.state_specs:
    print(f"{s.name:16s} {s.role:5s} shape={s.shape} dtype={s.dtype} init={s.init_frames} steady={s.steady_frames} max={s.max_frames} numel={s.frame_numel}")
```

```
body_0 tau,D,h = (2, 3, 1)
body_2 tau,D,h = (1, 4, 2)
body_0 counts[:6] = [0, 0, 0, 2, 4, 6]
s0_body_0_tail   tail  shape=('B', 2, 'T') dtype=torch.float32 init=2 steady=2 max=2 numel=2
s1_body_0_drop   drop  shape=('T',) dtype=torch.int8 init=3 steady=0 max=3 numel=1
s2_body_0_hold   hold  shape=('B', 2, 'T') dtype=torch.float32 init=0 steady=1 max=1 numel=2
s3_body_2_tail   tail  shape=('B', 1, 'T') dtype=torch.float32 init=1 steady=1 max=1 numel=1
s4_body_2_drop   drop  shape=('T',) dtype=torch.int8 init=4 steady=0 max=4 numel=1
s5_body_2_hold   hold  shape=('B', 1, 'T') dtype=torch.float32 init=0 steady=2 max=2 numel=1
```

`counts` matches the `N` row of the table; `drop` falls from 3 to 0 (`init 3, steady 0, max 3`), and `hold` stays at 1 frame from `T = 2` on. The first layer's three numbers are exactly what `tests/test_convtranspose.py:36-41` asserts: `tail 2, drop 3, hold 1`. The shapes of `tail` and `hold` come from the conv's **output**: the first layer outputs 2 channels and the second 1, so their `numel` are 2 and 1.

### 3.3 An LSTM's constant initial state

`lstm_constant_h0` of `model_zoo/rnn.py:60-72`: an LSTM whose initial state `(self.h0, self.c0)` is a pair of buffers of the model.

```python
e = by_name("lstm_constant_h0")
m = e.build().eval()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    gm, infos = classify(m, e.example_input(), e.time_dim)
an = analyze(gm, infos)
print(str(caught[0].message)[:51])
for s in an.state_specs:
    print(s.name, s.role, s.shape, s.time_dim, s.frame_numel, tuple(s.init_tensor.shape), s.bytes_steady)
print(torch.equal(an.state_specs[0].init_tensor, m.h0), torch.equal(an.state_specs[1].init_tensor, m.c0))
```

```
batch axis tracking disabled: node 'rnn' fails when
s0_rnn_h h (1, 2, 4) None 0 (1, 2, 4) 32
s1_rnn_c c (1, 2, 4) None 0 (1, 2, 4) 32
True True
```

* The LSTM gets two states, `h` and `c`, whose `init_tensor`s are the model's `h0` and `c0`.
* `h0` has a fixed batch size of 2, so ch08's `B + 1` run fails and batch-axis tracking is turned off (the warning of ch08 §3.5); the shape has no `'B'` and is the concrete `(1, 2, 4)`. The bytes are `1 × 2 × 4 × 4 = 32`.

## 4. Exercises

**E1.** `convt_output_padding` (`model_zoo/upsample.py:14-16`) is `ConvTranspose1d(k=5, s=3, p=2, op=2) → Tanh → ConvTranspose1d(k=4, s=2, p=1, op=1)`. Compute both layers' `tau, D, h` and predict each layer's states and their `init / steady / max`.

<details><summary>Answer</summary>

First layer: `tau = 5 − 3 = 2`, `D = 2 + 0 = 2`, `h = max(0, 2 − 2 − 2) = 0`. Second layer: `tau = 4 − 2 = 2`, `D = 1`, `h = max(0, 1 − 2 − 1) = 0`. Both layers have a `tail` (fixed 2 frames) and a `drop` (`init` `p = 2` and `1` respectively, 0 once discarded); `h = 0`, so there is no `hold` (the `if h > 0` at `analysis.py:244` is skipped).

```python
e = by_name("convt_output_padding")
gm, infos = classify(e.build().eval(), e.example_input())
an = analyze(gm, infos)
print([(s.name, s.role, s.init_frames, s.steady_frames, s.max_frames) for s in an.state_specs])
```

```
[('s0_body_0_tail', 'tail', 2, 2, 2), ('s1_body_0_drop', 'drop', 2, 0, 2), ('s2_body_2_tail', 'tail', 2, 2, 2), ('s3_body_2_drop', 'drop', 1, 0, 1)]
```
</details>

**E2.** Two identical `Conv1d(2, 2, 3, padding=1)` branches are added (`tests/test_sync.py:22-32`). Does `add` get a `sync` state? What are `needs_sync` and `sync_surplus`?

<details><summary>Answer</summary>

Both branches have `b = 1` and emit the same number of frames at every `T`, so `N_a = N_b = N` and both surpluses are always 0: no `sync` state, `needs_sync` is `False`; but `sync_surplus` still holds two all-zero arrays. The builder copies such an `add` as an ordinary op (ch12).

```python
class Two(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Conv1d(2, 2, 3, padding=1)
        self.b = nn.Conv1d(2, 2, 3, padding=1)
    def forward(self, x):
        return self.a(x) + self.b(x)

gm, infos = classify(Two().eval(), torch.randn(1, 2, 30))
an = analyze(gm, infos)
print(an.infos["add"].needs_sync, {k: int(v.max()) for k, v in an.infos["add"].sync_surplus.items()}, [s.name for s in an.state_specs])
```

```
False {'a': 0, 'b': 0} ['s0_a_fifo', 's1_b_fifo']
```
</details>

**E3.** Analyse CRNN with a batch-3 example input `torch.randn(3, 1, 256)`. What do each state's `frame_numel` and steady bytes become? And the keeping buffer?

<details><summary>Answer</summary>

`frame_numel` includes the example batch (§1.5), so everything is multiplied by 3: `c1`'s FIFO `1 × 3 = 3`, the other time-bearing states `8 × 3 = 24`. Steady bytes: `4·3·4 = 48`, `2·24·4 = 192`, `1·24·4 = 96`, pool `0`; the GRU's `h` substitutes `example_batch = 3` for `'B'`: `1·3·16·4 = 192`. Total `528`; the max adds pool's one frame, `24·4 = 96`, giving `624`.

```python
gm, infos = classify(CRNN().eval(), torch.randn(3, 1, 256))
an = analyze(gm, infos)
print([(s.name, s.frame_numel, s.bytes_steady) for s in an.state_specs], an.keeping_bytes_steady, an.keeping_bytes_max)
```

```
[('s0_c1_fifo', 3, 48), ('s1_c2_fifo', 24, 192), ('s2_add_sync_relu', 24, 96), ('s3_pool_fifo', 24, 0), ('s4_gru_h', 0, 192)] 528 624
```

The state shapes are still symbolic `('B', …)`; the reported bytes are just a number computed at the example batch, and at run time the states can be created for another batch size (`tests/test_rnn.py:59`).
</details>

**E4.** `convt_k_lt_s` (`model_zoo/upsample.py:25-27`) is `ConvTranspose1d(k=2, s=3) → ReLU → ConvTranspose1d(k=1, s=2)`, with no padding in either layer. Predict both layers' states.

<details><summary>Answer</summary>

Both layers have `k < s`: first layer `tau = 0`, `D = 0 + (3 − 2) = 1`, `h = 1`; second layer `tau = 0`, `D = 0 + (2 − 1) = 1`, `h = 1`. Each layer has a 0-frame `tail` (always created) and a 1-frame `hold` (keeping back the gap after the last input frame that offline does not output, ch05 §1.2); `p = 0`, so there is no `drop`.

```python
e = by_name("convt_k_lt_s")
gm, infos = classify(e.build().eval(), e.example_input())
an = analyze(gm, infos)
print([(s.name, s.role, s.init_frames, s.steady_frames, s.max_frames) for s in an.state_specs])
```

```
[('s0_body_0_tail', 'tail', 0, 0, 0), ('s1_body_0_hold', 'hold', 0, 1, 1), ('s2_body_2_tail', 'tail', 0, 0, 0), ('s3_body_2_hold', 'hold', 0, 1, 1)]
```
</details>

## Next

[Chapter 12 — The builder I: machinery, windows and sync](ch12_builder_window_and_sync.md): how this chapter's state specs and counting rules become the `cat → compute → narrow` subgraphs of `forward_gm` and `flush_gm`.
